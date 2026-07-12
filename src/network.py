"""
`network.py`（v1）

一个最小可用的多头网络：

- 输入 X：Magpie 132 维组成指纹（来自 preprocess）
- 输出 Y（多头）：
  1) method_logits        : [B, 2]
  2) additive_present_logit: [B]
  3) additive_logits      : [B, C_add]
  4) thermal              : [B, 2]  (T_1, T_2)
  5) raw_logits           : [B, Kmax]  (raw selection head; mask/pad 由 Dataset/Collate 提供)

raw selection head 的核心思路：
- 全局 raw_table（大小 N_raw）对应一个可学习 embedding 表
- 每条样本给出候选 raw_candidates_idx（[B,Kmax]，pad=-1）
- 用材料表示 h 与候选 embedding 做打分，输出每个候选的 logits
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class ModelConfig:
    """模型超参数配置（v1 最小可用）。"""

    in_dim: int = 132
    hidden_dim: int = 256
    dropout: float = 0.1

    # 固定分类头类别数
    n_method: int = 2
    n_strategy: int = 6  # deprecated (kept for checkpoint/config compatibility)

    # 来自数据集统计：additive_label 的最大值 + 1
    n_additive: int = 17

    # 全局 raw_table 大小（来自 lib/*/raw_table.json）
    n_raw_table: int = 447

    # raw embedding 维度（可以等于 hidden_dim，也可以更小）
    raw_emb_dim: int = 256


class MLPBackbone(nn.Module):
    """简单 MLP，把 Magpie 向量映射到共享表示 h。"""

    def __init__(self, in_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CrystalGrowthMultiHeadNet(nn.Module):
    """
    多头网络（v1）。

    forward 输入：
    - x: [B, 132]
    - raw_candidates_idx: [B, Kmax]（LongTensor，pad=-1）
    - raw_mask: [B, Kmax]（BoolTensor，True 表示有效候选）

    forward 输出 dict：见文件头注释。
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

        # shared representation
        self.backbone = MLPBackbone(cfg.in_dim, cfg.hidden_dim, cfg.dropout)

        # fixed heads
        self.method_head = nn.Linear(cfg.hidden_dim, cfg.n_method)
        self.additive_present_head = nn.Linear(cfg.hidden_dim, 1)
        self.additive_head = nn.Linear(cfg.hidden_dim, cfg.n_additive)
        self.thermal_head = nn.Linear(cfg.hidden_dim, 2)

        # raw selection head
        # embedding table: raw_table index -> embedding
        self.raw_emb = nn.Embedding(cfg.n_raw_table, cfg.raw_emb_dim)
        self.h_proj = nn.Linear(cfg.hidden_dim, cfg.raw_emb_dim, bias=False)

        # optional: a small scorer MLP (kept minimal; dot-product after projection)
        # score = (proj(h) * raw_emb).sum(-1)

    def forward(
        self,
        x: torch.Tensor,
        raw_candidates_idx: torch.Tensor,
        raw_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        # backbone
        h = self.backbone(x)  # [B, H]

        # fixed heads
        method_logits = self.method_head(h)  # [B, 2]
        additive_present_logit = self.additive_present_head(h).squeeze(-1)  # [B]
        additive_logits = self.additive_head(h)  # [B, C_add]
        thermal = self.thermal_head(h)  # [B, 2]

        # raw selection head
        # replace pad=-1 with 0 for embedding lookup; we will mask later
        idx = raw_candidates_idx.clone()
        idx = torch.where(idx < 0, torch.zeros_like(idx), idx)

        e = self.raw_emb(idx)  # [B, Kmax, E]
        q = self.h_proj(h).unsqueeze(1)  # [B, 1, E]
        raw_logits = (e * q).sum(dim=-1)  # [B, Kmax]

        # mask out padded positions so they never get selected
        raw_logits = raw_logits.masked_fill(~raw_mask, float("-inf"))

        return {
            "method_logits": method_logits,
            "additive_present_logit": additive_present_logit,
            "additive_logits": additive_logits,
            "thermal": thermal,
            "raw_logits": raw_logits,
        }


def compute_losses(
    outputs: Dict[str, torch.Tensor],
    batch: Dict[str, Any],
    *,
    # 默认权重按照“对长出好单晶的重要性”排序
    w_method: float = 2.0,             # 生长方法：Flux / CVT
    w_additive_present: float = 1.0,   # 是否有添加剂
    w_additive_cls: float = 0.8,       # 主添加剂种类（仅在 present=1 时监督）
    w_thermal: float = 0.01,           # 温度条件：T_1 / T_2
    w_raw: float = 1.0,                # 原料选择头：在候选子库上选 raw
) -> Dict[str, torch.Tensor]:
    """
    一个最小可用的损失计算函数，方便 train.py 直接调用。
    - 分类：CrossEntropy
    - 回归：SmoothL1
    - raw selection：BCEWithLogits（仅在 raw_mask=True 的位置计算）
    """
    y = batch["y"]
    losses: Dict[str, torch.Tensor] = {}

    losses["method"] = F.cross_entropy(outputs["method_logits"], y["method"]) * w_method

    add_present_target = y["additive_present"].to(dtype=torch.float32)
    losses["additive_present"] = F.binary_cross_entropy_with_logits(
        outputs["additive_present_logit"],
        add_present_target,
    ) * w_additive_present

    # 主添加剂类别仅在存在添加剂样本上监督。
    add_cls_err = F.cross_entropy(
        outputs["additive_logits"],
        y["additive_cls"],
        reduction="none",
    )
    add_cls_mask = add_present_target.to(add_cls_err.device).to(dtype=torch.float32)
    add_cls_denom = add_cls_mask.sum().clamp_min(1.0)
    losses["additive_cls"] = ((add_cls_err * add_cls_mask).sum() / add_cls_denom) * w_additive_cls

    thermal_err = F.smooth_l1_loss(
        outputs["thermal"],
        y["thermal"],
        reduction="none",
    )
    thermal_mask = y.get("thermal_mask")
    if thermal_mask is None:
        thermal_mask = torch.ones_like(thermal_err, dtype=torch.float32)
    else:
        thermal_mask = thermal_mask.to(thermal_err.device).to(dtype=torch.float32)
    thermal_denom = thermal_mask.sum().clamp_min(1.0)
    losses["thermal"] = ((thermal_err * thermal_mask).sum() / thermal_denom) * w_thermal

    # raw selection head loss
    raw_logits = outputs["raw_logits"]  # [B, Kmax]
    raw_labels = batch["raw_labels"]  # [B, Kmax] float 0/1
    raw_mask = batch["raw_mask"]  # [B, Kmax] bool

    # BCEWithLogitsLoss doesn't support mask directly; compute elementwise then mask+mean
    bce = F.binary_cross_entropy_with_logits(raw_logits, raw_labels, reduction="none")
    bce = bce.masked_fill(~raw_mask, 0.0)
    denom = raw_mask.sum().clamp_min(1)
    losses["raw"] = (bce.sum() / denom) * w_raw

    losses["total"] = sum(v for k, v in losses.items() if k != "total")
    return losses


__all__ = ["ModelConfig", "CrystalGrowthMultiHeadNet", "compute_losses"]
