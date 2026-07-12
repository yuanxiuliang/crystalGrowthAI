from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn

DEFAULT_GENERATION_CANDIDATES = 20


@dataclass(frozen=True)
class ModelConfig:
    object_dim: int
    descriptor_dim: int
    n_temp_bins: int
    n_dur_bins: int
    n_raw_count_bins: int = 8
    n_adtv_count_bins: int = 8
    d_model: int = 256
    n_heads: int = 8
    num_encoder_layers: int = 3
    dim_feedforward: int = 1024
    dropout: float = 0.1
    max_len: int = 16


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float, max_len: int = 512) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class CrystalRouteTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.object_proj = nn.Sequential(
            nn.Linear(cfg.object_dim, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.position = PositionalEncoding(cfg.d_model, cfg.dropout, cfg.max_len)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=cfg.num_encoder_layers)
        self.post_pool = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.candidate_tower = nn.Sequential(
            nn.Linear(cfg.descriptor_dim, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
        )
        self.raw_query = nn.Linear(cfg.d_model, cfg.d_model)
        self.adtv_query = nn.Linear(cfg.d_model, cfg.d_model)

        self.method_head = nn.Linear(cfg.d_model, 2)
        self.flux_t_s_head = nn.Linear(cfg.d_model, cfg.n_temp_bins)
        self.flux_t_e_head = nn.Linear(cfg.d_model, cfg.n_temp_bins)
        self.cvt_t_src_head = nn.Linear(cfg.d_model, cfg.n_temp_bins)
        self.cvt_t_crys_head = nn.Linear(cfg.d_model, cfg.n_temp_bins)
        self.duration_head = nn.Linear(cfg.d_model, cfg.n_dur_bins)
        self.raw_count_head = nn.Linear(cfg.d_model, cfg.n_raw_count_bins)
        self.adtv_count_head = nn.Linear(cfg.d_model, cfg.n_adtv_count_bins)

    def encode_target(
        self,
        target_seq: torch.Tensor,
        *,
        target_pad_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        hidden = self.object_proj(target_seq)
        hidden = self.position(hidden)
        encoded = self.encoder(hidden, src_key_padding_mask=target_pad_mask)
        if target_pad_mask is None:
            pooled = encoded.mean(dim=1)
        else:
            valid = (~target_pad_mask).unsqueeze(-1).float()
            pooled = (encoded * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        pooled = self.post_pool(pooled)
        return {"encoded": encoded, "pooled": pooled}

    def _score_candidates(self, pooled: torch.Tensor, candidate_descriptors: torch.Tensor, query_proj: nn.Linear) -> torch.Tensor:
        query = query_proj(pooled)
        candidate_repr = self.candidate_tower(candidate_descriptors)
        return torch.matmul(query, candidate_repr.transpose(0, 1)) / math.sqrt(self.cfg.d_model)

    def forward(
        self,
        target_seq: torch.Tensor,
        *,
        raw_candidate_descriptors: torch.Tensor,
        adtv_candidate_descriptors: torch.Tensor,
        target_pad_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        encoded = self.encode_target(target_seq, target_pad_mask=target_pad_mask)
        pooled = encoded["pooled"]
        return {
            "pooled": pooled,
            "method_logits": self.method_head(pooled),
            "raw_logits": self._score_candidates(pooled, raw_candidate_descriptors, self.raw_query),
            "adtv_logits": self._score_candidates(pooled, adtv_candidate_descriptors, self.adtv_query),
            "flux_t_s_logits": self.flux_t_s_head(pooled),
            "flux_t_e_logits": self.flux_t_e_head(pooled),
            "cvt_t_src_logits": self.cvt_t_src_head(pooled),
            "cvt_t_crys_logits": self.cvt_t_crys_head(pooled),
            "duration_logits": self.duration_head(pooled),
            "raw_count_logits": self.raw_count_head(pooled),
            "adtv_count_logits": self.adtv_count_head(pooled),
        }
