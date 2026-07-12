"""
`dataset.py` 的职责（v1）

该模块把预处理后的表格数据（`features/*.pkl`）封装为 PyTorch Dataset，供训练脚本使用。

## X 端（输入）
- 仅使用由 `preprocess.py` 从 `formula` 生成的 **Magpie 132 维组成指纹**（数值向量）。

## Y 端（多头监督信号）
- `method_label`（分类：flux/CVT）
- `additive_present`（分类：是否有添加剂，0/1）
- `additive_label`（分类：主添加剂种类；无添加剂时会有固定兜底类）
- `T_1`, `T_2`（回归：生长温度对，不假设高低方向）
- `raw selection head`（结构化监督信号）：在由 `raw_table.json` 筛出的候选原料子集上生成 0/1 标签向量（长度可变；batch 训练需 padding + mask，见 `collate_crystal_growth_batch`）
"""

import json
import os
from typing import List, Optional, Dict, Any, Tuple

import joblib
import numpy as np
import torch
from torch.utils.data import Dataset


# ==========
# 列名约定
# ==========
# 明确 Y 端各个任务对应的列名，方便后续 network/train 直接引用。
METHOD_COL = "method_label"
ADDITIVE_PRESENT_COL = "additive_present"
ADDITIVE_LABEL_COL = "additive_label"
THERMAL_COLS = ["T_1", "T_2"]
THERMAL_MASK_COLS = ["T_1_mask", "T_2_mask"]

# Legacy labels kept for compatibility with older code paths.
STRATEGY_COL = "strategy_label"
ADDITIVE_RATIO_COL = "additive_ratio"
ADDITIVE_RATIO_MASK_COL = "additive_ratio_mask"

# 兼容旧特征文件时，仅用于排除“非输入特征”列。
LEGACY_LABEL_COLS = [
    "strategy_label",
    "additive_ratio",
    "additive_ratio_mask",
    "T_high",
    "T_low",
    "Duration",
    "T_high_mask",
    "T_low_mask",
    "Duration_mask",
]

# 这些列是字符串元信息：不作为输入特征 X；也不直接作为数值监督信号。
STRING_META_COLS = ["sample_id", "additive_main"]


def load_features(pkl_path: str):
    """
    从 preprocess.py 生成的 .pkl 中加载特征 DataFrame。

    预期这个 DataFrame 至少包含：
    - `sample_id`（用于与原始 jsonl 对齐）
    - Magpie 数值特征列（X）
    - 各个 Y 端列（method/additive/thermal）
    """
    if not os.path.exists(pkl_path):
        raise FileNotFoundError(f"features file not found: {pkl_path}")
    df = joblib.load(pkl_path)
    return df


class CrystalGrowthDataset(Dataset):
    """
    最小可用的 PyTorch Dataset（v1）。

    - X: 132 维 Magpie 特征（以及未来可能新增的数值特征，只要不在 Y 列表里）
    - Y: 多头标签：
        * method_label      (int 分类)
        * additive_present  (float 分类：是否有添加剂，0/1)
        * additive_label    (int 分类：主添加剂种类；无添加剂时使用固定兜底类)
        * thermal targets   (float 回归：T_1, T_2)
        * raw selection head（结构化监督信号）
          - raw_candidates_idx: 候选原料在全局 raw_table 中的 index 序列（长度可变）
          - raw_labels: 与候选对齐的 0/1 标签（长度可变）
          - batch 训练需用 `collate_crystal_growth_batch` 做 padding + mask
    """

    def __init__(
        self,
        pkl_path: str,
        feature_cols: Optional[List[str]] = None,
        jsonl_path: str = "data/dammyData/test.jsonl",
        raw_table_path: str = "lib/dammyLib/raw_table.json",
    ) -> None:
        super().__init__()
        df = load_features(pkl_path)

        label_cols = [METHOD_COL, ADDITIVE_PRESENT_COL, ADDITIVE_LABEL_COL] + THERMAL_COLS + THERMAL_MASK_COLS
        excluded_cols = label_cols + LEGACY_LABEL_COLS

        if feature_cols is None:
            # 默认特征列：
            # - 排除所有 Y 列（label_cols）
            # - 排除字符串元数据列（sample_id/additive_main）
            # 因此 v1 中基本等价于 “所有 Magpie 数值列”
            feature_cols = [
                c
                for c in df.columns
                if c not in excluded_cols and c not in STRING_META_COLS
            ]

        self.feature_cols = feature_cols
        self.label_cols = label_cols

        # ======================
        # 原料选择头的数据准备
        # ======================
        # 1) 全局原料库 raw_table（字符串列表）：
        #    - 由 `src/library.py` 生成，通常是去重+标准化后的原料化学式集合
        #    - 在 Dataset 中我们进一步预解析元素集合，以加速样本级筛选
        #
        # 2) 样本级的结构信息（formula/reactants）：
        #    - 从原始 jsonl 读取，并按 sample_id 建立映射
        #    - 用于为每条样本构造候选子集与 0/1 标签
        # 这里不在核心类里实现候选/标签逻辑，而是委托给类外组件 `RawCandidateLabeler`。
        # 为了让读代码时更快抓住核心类功能，RawCandidateLabeler 定义在文件后半部分。
        self.raw_labeler = RawCandidateLabeler(
            raw_table_path=raw_table_path,
            jsonl_path=jsonl_path,
        )

        # ==============
        # 数值特征与标签
        # ==============
        # 缓存为 numpy，便于 __getitem__ 快速访问；__getitem__ 里再转 torch.Tensor
        self.X = df[self.feature_cols].to_numpy(dtype=np.float32)
        self.y_method = df[METHOD_COL].to_numpy(dtype=np.int64)
        if ADDITIVE_PRESENT_COL in df.columns:
            self.y_add_present = df[ADDITIVE_PRESENT_COL].to_numpy(dtype=np.float32)
        elif "additive_main" in df.columns:
            self.y_add_present = (
                (df["additive_main"].astype(str) != "__NONE__")
                & (df["additive_main"].astype(str) != "")
            ).to_numpy(dtype=np.float32)
        else:
            self.y_add_present = np.ones((len(df),), dtype=np.float32)
        self.y_add_cls = df[ADDITIVE_LABEL_COL].to_numpy(dtype=np.int64)
        # Thermal targets: prefer new T_1/T_2; fallback to old T_high/T_low.
        if all(c in df.columns for c in THERMAL_COLS):
            self.y_thermal = df[THERMAL_COLS].to_numpy(dtype=np.float32)
        elif all(c in df.columns for c in ("T_high", "T_low")):
            self.y_thermal = df[["T_high", "T_low"]].to_numpy(dtype=np.float32)
        else:
            raise ValueError("features file missing thermal targets: expected T_1/T_2 or T_high/T_low")

        # Thermal masks: prefer new T_1_mask/T_2_mask; fallback to old masks; otherwise all ones.
        if all(c in df.columns for c in THERMAL_MASK_COLS):
            self.y_thermal_mask = df[THERMAL_MASK_COLS].to_numpy(dtype=np.float32)
        elif all(c in df.columns for c in ("T_high_mask", "T_low_mask")):
            self.y_thermal_mask = df[["T_high_mask", "T_low_mask"]].to_numpy(dtype=np.float32)
        else:
            self.y_thermal_mask = np.ones_like(self.y_thermal, dtype=np.float32)

        # sample_id 用于在 jsonl 里取回 formula/reactants，从而构造原料选择头的候选与标签
        self.sample_ids: List[str] = df["sample_id"].astype(str).tolist()

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        x = torch.from_numpy(self.X[idx])

        sample_id = self.sample_ids[idx]
        # 原料选择头（可变长）：交给 RawCandidateLabeler 生成
        raw_candidates_idx, raw_labels = self.raw_labeler.build(sample_id)

        y = {
            "method": torch.tensor(self.y_method[idx], dtype=torch.long),
            "additive_present": torch.tensor(self.y_add_present[idx], dtype=torch.float32),
            "additive_cls": torch.tensor(self.y_add_cls[idx], dtype=torch.long),
            "thermal": torch.from_numpy(self.y_thermal[idx]),
            "thermal_mask": torch.from_numpy(self.y_thermal_mask[idx]),
        }

        return {
            "x": x,
            "y": y,
            "raw_candidates_idx": raw_candidates_idx,
            "raw_labels": raw_labels,
        }


class RawCandidateLabeler:
    """
    为“原料选择头”提供候选子库与 0/1 标签。

    这个类被 `CrystalGrowthDataset` 持有并调用，目的是把领域逻辑与核心 Dataset 解耦。

    输入依赖：
    - raw_table.json：全局原料库（化学式字符串 list）
    - jsonl：样本结构信息（sample_id/formula/reactants）

    输出：
    - raw_candidates_idx: torch.LongTensor，shape=[K]，K 为候选数（可变）
    - raw_labels:         torch.FloatTensor，shape=[K]，与候选对齐的 0/1
    """

    def __init__(self, raw_table_path: str, jsonl_path: str) -> None:
        self.raw_table = self._load_raw_table(raw_table_path)
        self.raw_table_elements = [self._elements_of_formula(x) for x in self.raw_table]
        self.records = self._load_jsonl_records(jsonl_path)

    # --- I/O helpers ---
    @staticmethod
    def _load_raw_table(raw_table_path: str) -> List[str]:
        if not os.path.exists(raw_table_path):
            raise FileNotFoundError(f"raw table not found: {raw_table_path}")
        with open(raw_table_path, "r", encoding="utf-8") as f:
            raw_table = json.load(f)
        if not isinstance(raw_table, list):
            raise ValueError("raw_table.json must be a JSON list of formula strings")
        return [RawCandidateLabeler._standardize_formula(x) for x in raw_table if str(x).strip()]

    @staticmethod
    def _load_jsonl_records(jsonl_path: str) -> Dict[str, Dict[str, Any]]:
        """
        加载 jsonl 并返回 sample_id -> record 的映射。
        记录至少应包含 sample_id / formula / reactants。
        """
        if not os.path.exists(jsonl_path):
            raise FileNotFoundError(f"jsonl file not found: {jsonl_path}")

        records: Dict[str, Dict[str, Any]] = {}
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                sid = rec.get("sample_id")
                if not sid:
                    continue
                records[str(sid)] = rec
        return records

    # --- chemistry helpers ---
    @staticmethod
    def _standardize_formula(formula: str) -> str:
        """
        尽量把化学式标准化为 reduced_formula。
        若解析失败，则回退为去空格的大写字符串。
        """
        from pymatgen.core import Composition

        if not isinstance(formula, str):
            formula = str(formula)
        formula = formula.strip()
        if not formula:
            return ""
        try:
            return Composition(formula).reduced_formula
        except Exception:
            return formula.replace(" ", "").upper()

    @staticmethod
    def _elements_of_formula(formula: str) -> Tuple[str, ...]:
        """返回化学式包含的元素符号集合（排序后 tuple），解析失败返回空 tuple。"""
        from pymatgen.core import Composition

        try:
            els = sorted(e.symbol for e in Composition(formula).elements)
            return tuple(els)
        except Exception:
            return tuple()

    # --- core logic ---
    def _raw_candidates_for_formula(self, formula: str) -> List[int]:
        """
        候选筛选规则（v1）：
        - 候选原料的元素集合与目标晶体元素集合有交集
        """
        tgt_els = set(self._elements_of_formula(formula))
        if not tgt_els:
            return []
        idxs: List[int] = []
        for i, els in enumerate(self.raw_table_elements):
            if els and (set(els) & tgt_els):
                idxs.append(i)
        return idxs

    def build(self, sample_id: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        由 sample_id 构造该样本的候选原料子集与 0/1 标签向量。
        """
        rec = self.records.get(str(sample_id))
        if rec is None:
            return torch.empty((0,), dtype=torch.long), torch.empty((0,), dtype=torch.float32)

        formula = self._standardize_formula(rec.get("formula", ""))
        reactants = rec.get("reactants", [])

        cand_idxs = self._raw_candidates_for_formula(formula)

        used_raw = set()
        if isinstance(reactants, list):
            for r in reactants:
                if r.get("type") in ("raw", "raw_adtv"):
                    used_raw.add(self._standardize_formula(r.get("n", "")))

        labels = [1.0 if self.raw_table[i] in used_raw else 0.0 for i in cand_idxs]

        return torch.tensor(cand_idxs, dtype=torch.long), torch.tensor(labels, dtype=torch.float32)


def collate_crystal_growth_batch(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    最小可用的 collate_fn：
    - 堆叠 x 与固定维的多头 y
    - 将可变长候选原料序列 padding 到 batch 内最大长度，并生成 mask

    约定：
    - `raw_candidates_idx`: shape = [B, Kmax]，pad 值为 -1
    - `raw_labels`:        shape = [B, Kmax]，pad 区域为 0
    - `raw_mask`:          shape = [B, Kmax]，True 表示有效候选位置
    """
    x = torch.stack([b["x"] for b in batch], dim=0)

    y_method = torch.stack([b["y"]["method"] for b in batch], dim=0)
    y_add_present = torch.stack([b["y"]["additive_present"] for b in batch], dim=0)
    y_add_cls = torch.stack([b["y"]["additive_cls"] for b in batch], dim=0)
    y_thermal = torch.stack([b["y"]["thermal"] for b in batch], dim=0)
    y_thermal_mask = torch.stack([b["y"]["thermal_mask"] for b in batch], dim=0)

    cand_list = [b["raw_candidates_idx"] for b in batch]
    label_list = [b["raw_labels"] for b in batch]
    max_k = max((c.shape[0] for c in cand_list), default=0)

    cand_pad = torch.full((len(batch), max_k), -1, dtype=torch.long)
    label_pad = torch.zeros((len(batch), max_k), dtype=torch.float32)
    mask = torch.zeros((len(batch), max_k), dtype=torch.bool)

    for i, (c, lab) in enumerate(zip(cand_list, label_list)):
        k = c.shape[0]
        if k == 0:
            continue
        cand_pad[i, :k] = c
        label_pad[i, :k] = lab
        mask[i, :k] = True

    return {
        "x": x,
        "y": {
            "method": y_method,
            "additive_present": y_add_present,
            "additive_cls": y_add_cls,
            "thermal": y_thermal,
            "thermal_mask": y_thermal_mask,
        },
        "raw_candidates_idx": cand_pad,
        "raw_labels": label_pad,
        "raw_mask": mask,
    }


__all__ = [
    "CrystalGrowthDataset",
    "RawCandidateLabeler",
    "load_features",
    "collate_crystal_growth_batch",
]
