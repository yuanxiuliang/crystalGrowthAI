from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from library import (
    LIB_CANDIDATES_DIR,
    LIB_CHEM_DIR,
    LIB_CONFIG_DIR,
    load_json,
    load_torch,
    normalized_object_feature_vector,
    read_jsonl,
)

IGNORE_INDEX = -100


def _cosine_similarity_matrix(descriptors: torch.Tensor) -> torch.Tensor:
    if descriptors.numel() == 0:
        return torch.empty((0, 0), dtype=torch.float32)
    normed = F.normalize(descriptors.float(), p=2, dim=1)
    sims = torch.matmul(normed, normed.transpose(0, 1))
    return sims.clamp(min=0.0, max=1.0)


class CrystalRouteDataset(Dataset):
    def __init__(
        self,
        jsonl_path: str | Path,
        *,
        label_meta_path: str | Path = LIB_CONFIG_DIR / "label_meta.json",
        candidate_meta_path: str | Path = LIB_CONFIG_DIR / "candidate_meta.json",
        normalization_stats_path: str | Path = LIB_CHEM_DIR / "normalization_stats.json",
        raw_candidates_path: str | Path = LIB_CANDIDATES_DIR / "legal_raw_candidates.objects.json",
        adtv_candidates_path: str | Path = LIB_CANDIDATES_DIR / "legal_additives.objects.json",
        raw_descriptor_path: str | Path = LIB_CANDIDATES_DIR / "legal_raw_candidate_descriptors.pt",
        adtv_descriptor_path: str | Path = LIB_CANDIDATES_DIR / "legal_additive_candidate_descriptors.pt",
        unlabeled_weight_min: float = 0.05,
        unlabeled_weight_max: float = 0.35,
        unlabeled_gamma: float = 2.0,
        reliable_negative_weight: float = 1.0,
        empty_unlabeled_weight: float = 0.15,
    ) -> None:
        super().__init__()
        self.rows = read_jsonl(Path(jsonl_path))
        self.label_meta = load_json(Path(label_meta_path))
        self.candidate_meta = load_json(Path(candidate_meta_path))
        self.normalization_stats = load_json(Path(normalization_stats_path))
        self.raw_candidates = load_json(Path(raw_candidates_path))
        self.adtv_candidates = load_json(Path(adtv_candidates_path))
        self.raw_descriptors = load_torch(Path(raw_descriptor_path)).float()
        self.adtv_descriptors = load_torch(Path(adtv_descriptor_path)).float()
        self.raw_similarity = _cosine_similarity_matrix(self.raw_descriptors)
        self.adtv_similarity = _cosine_similarity_matrix(self.adtv_descriptors)
        self.raw_candidate_elements = [set(str(x) for x in item.get("elements", [])) for item in self.raw_candidates]
        self.adtv_candidate_elements = [set(str(x) for x in item.get("elements", [])) for item in self.adtv_candidates]
        self.method_to_id = {str(k): int(v) for k, v in self.label_meta["method_to_id"].items()}
        self.temp_to_id = {str(k): int(v) for k, v in self.label_meta["temp_to_id"].items()}
        self.dur_to_id = {str(k): int(v) for k, v in self.label_meta["dur_to_id"].items()}
        self.max_raw_count = int(self.candidate_meta.get("max_raw_count", 7))
        self.max_adtv_count = int(self.candidate_meta.get("max_adtv_count", 7))
        self.unlabeled_weight_min = float(unlabeled_weight_min)
        self.unlabeled_weight_max = float(unlabeled_weight_max)
        self.unlabeled_gamma = float(unlabeled_gamma)
        self.reliable_negative_weight = float(reliable_negative_weight)
        self.empty_unlabeled_weight = float(empty_unlabeled_weight)

    def __len__(self) -> int:
        return len(self.rows)

    def _encode_target_sequence(self, object_sequence: Sequence[Dict[str, Any]]) -> torch.Tensor:
        vectors = [
            normalized_object_feature_vector(obj, self.normalization_stats)
            for obj in object_sequence
        ]
        return torch.tensor(vectors, dtype=torch.float32)

    def _unlabeled_weight_from_similarity(self, sim_max: float) -> float:
        clipped = min(max(float(sim_max), 0.0), 1.0)
        gap = 1.0 - clipped
        return self.unlabeled_weight_min + (self.unlabeled_weight_max - self.unlabeled_weight_min) * (gap ** self.unlabeled_gamma)

    def _count_to_id(self, value: int, *, max_count: int) -> int:
        return max(0, min(int(value), int(max_count)))

    def _build_candidate_targets(
        self,
        *,
        candidate_count: int,
        positive_indices: Sequence[int],
        similarity_matrix: torch.Tensor,
        target_elements: set[str],
        candidate_elements: Sequence[set[str]],
        allow_reliable_negatives: bool,
    ) -> Dict[str, torch.Tensor]:
        target = torch.zeros(candidate_count, dtype=torch.float32)
        positive_mask = torch.zeros(candidate_count, dtype=torch.bool)
        reliable_negative_mask = torch.zeros(candidate_count, dtype=torch.bool)
        unlabeled_mask = torch.zeros(candidate_count, dtype=torch.bool)
        unlabeled_weight = torch.zeros(candidate_count, dtype=torch.float32)
        pos_list = sorted({int(idx) for idx in positive_indices})
        if pos_list:
            target[pos_list] = 1.0
            positive_mask[pos_list] = True
            sim_max_tensor = similarity_matrix[:, pos_list].amax(dim=1)
        else:
            sim_max_tensor = torch.zeros(candidate_count, dtype=torch.float32)

        positive_set = set(pos_list)
        for idx in range(candidate_count):
            if idx in positive_set:
                continue
            if allow_reliable_negatives and candidate_elements[idx].isdisjoint(target_elements):
                reliable_negative_mask[idx] = True
                continue
            unlabeled_mask[idx] = True
            if pos_list:
                unlabeled_weight[idx] = self._unlabeled_weight_from_similarity(float(sim_max_tensor[idx]))
            else:
                unlabeled_weight[idx] = self.empty_unlabeled_weight
        return {
            "target": target,
            "positive_mask": positive_mask,
            "reliable_negative_mask": reliable_negative_mask,
            "unlabeled_mask": unlabeled_mask,
            "unlabeled_weight": unlabeled_weight,
        }

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.rows[idx]
        target_elements = set(str(x) for x in row.get("target_elements", []))
        method = str(row["method"])
        temp_labels = row["temperature_labels"]

        raw_targets = self._build_candidate_targets(
            candidate_count=len(self.raw_candidates),
            positive_indices=row.get("raw_candidate_indices", []),
            similarity_matrix=self.raw_similarity,
            target_elements=target_elements,
            candidate_elements=self.raw_candidate_elements,
            allow_reliable_negatives=True,
        )
        adtv_targets = self._build_candidate_targets(
            candidate_count=len(self.adtv_candidates),
            positive_indices=row.get("adtv_candidate_indices", []),
            similarity_matrix=self.adtv_similarity,
            target_elements=target_elements,
            candidate_elements=self.adtv_candidate_elements,
            allow_reliable_negatives=False,
        )

        flux_t_s_id = IGNORE_INDEX
        flux_t_e_id = IGNORE_INDEX
        cvt_t_src_id = IGNORE_INDEX
        cvt_t_crys_id = IGNORE_INDEX
        if method == "Flux":
            flux_t_s_id = int(self.temp_to_id[temp_labels["T_s"]])
            flux_t_e_id = int(self.temp_to_id[temp_labels["T_e"]])
        else:
            cvt_t_src_id = int(self.temp_to_id[temp_labels["T_src"]])
            cvt_t_crys_id = int(self.temp_to_id[temp_labels["T_crys"]])

        return {
            "sample_id": str(row["sample_id"]),
            "formula_std": str(row["formula_std"]),
            "target_seq": self._encode_target_sequence(row["target_object_sequence"]),
            "target_length": len(row["target_object_sequence"]),
            "target_elements": sorted(target_elements),
            "method_id": int(self.method_to_id[method]),
            "flux_t_s_id": flux_t_s_id,
            "flux_t_e_id": flux_t_e_id,
            "cvt_t_src_id": cvt_t_src_id,
            "cvt_t_crys_id": cvt_t_crys_id,
            "duration_id": int(self.dur_to_id[row["duration_label"]]),
            "raw_target": raw_targets["target"],
            "raw_positive_mask": raw_targets["positive_mask"],
            "raw_reliable_negative_mask": raw_targets["reliable_negative_mask"],
            "raw_unlabeled_mask": raw_targets["unlabeled_mask"],
            "raw_unlabeled_weight": raw_targets["unlabeled_weight"],
            "adtv_target": adtv_targets["target"],
            "adtv_positive_mask": adtv_targets["positive_mask"],
            "adtv_reliable_negative_mask": adtv_targets["reliable_negative_mask"],
            "adtv_unlabeled_mask": adtv_targets["unlabeled_mask"],
            "adtv_unlabeled_weight": adtv_targets["unlabeled_weight"],
            "raw_count": int(row.get("raw_count", 0)),
            "adtv_count": int(row.get("adtv_count", 0)),
            "raw_count_id": self._count_to_id(int(row.get("raw_count", 0)), max_count=self.max_raw_count),
            "adtv_count_id": self._count_to_id(int(row.get("adtv_count", 0)), max_count=self.max_adtv_count),
            "raw_formulas": list(row.get("raw_formulas", [])),
            "adtv_formulas": list(row.get("adtv_formulas", [])),
            "growth": dict(row.get("growth", {})),
            "method": method,
        }


def collate_crystal_route_batch(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    target_seq = pad_sequence([item["target_seq"] for item in batch], batch_first=True, padding_value=0.0)
    lengths = [int(item["target_length"]) for item in batch]
    max_len = target_seq.size(1)
    pad_mask = torch.zeros((len(batch), max_len), dtype=torch.bool)
    for row_idx, seq_len in enumerate(lengths):
        if seq_len < max_len:
            pad_mask[row_idx, seq_len:] = True

    return {
        "sample_id": [item["sample_id"] for item in batch],
        "formula_std": [item["formula_std"] for item in batch],
        "target_seq": target_seq,
        "target_pad_mask": pad_mask,
        "target_elements": [item["target_elements"] for item in batch],
        "method_id": torch.tensor([item["method_id"] for item in batch], dtype=torch.long),
        "flux_t_s_id": torch.tensor([item["flux_t_s_id"] for item in batch], dtype=torch.long),
        "flux_t_e_id": torch.tensor([item["flux_t_e_id"] for item in batch], dtype=torch.long),
        "cvt_t_src_id": torch.tensor([item["cvt_t_src_id"] for item in batch], dtype=torch.long),
        "cvt_t_crys_id": torch.tensor([item["cvt_t_crys_id"] for item in batch], dtype=torch.long),
        "duration_id": torch.tensor([item["duration_id"] for item in batch], dtype=torch.long),
        "raw_target": torch.stack([item["raw_target"] for item in batch], dim=0),
        "raw_positive_mask": torch.stack([item["raw_positive_mask"] for item in batch], dim=0),
        "raw_reliable_negative_mask": torch.stack([item["raw_reliable_negative_mask"] for item in batch], dim=0),
        "raw_unlabeled_mask": torch.stack([item["raw_unlabeled_mask"] for item in batch], dim=0),
        "raw_unlabeled_weight": torch.stack([item["raw_unlabeled_weight"] for item in batch], dim=0),
        "adtv_target": torch.stack([item["adtv_target"] for item in batch], dim=0),
        "adtv_positive_mask": torch.stack([item["adtv_positive_mask"] for item in batch], dim=0),
        "adtv_reliable_negative_mask": torch.stack([item["adtv_reliable_negative_mask"] for item in batch], dim=0),
        "adtv_unlabeled_mask": torch.stack([item["adtv_unlabeled_mask"] for item in batch], dim=0),
        "adtv_unlabeled_weight": torch.stack([item["adtv_unlabeled_weight"] for item in batch], dim=0),
        "raw_count": torch.tensor([item["raw_count"] for item in batch], dtype=torch.float32),
        "adtv_count": torch.tensor([item["adtv_count"] for item in batch], dtype=torch.float32),
        "raw_count_id": torch.tensor([item["raw_count_id"] for item in batch], dtype=torch.long),
        "adtv_count_id": torch.tensor([item["adtv_count_id"] for item in batch], dtype=torch.long),
        "raw_formulas": [item["raw_formulas"] for item in batch],
        "adtv_formulas": [item["adtv_formulas"] for item in batch],
        "growth": [item["growth"] for item in batch],
        "method": [item["method"] for item in batch],
    }
