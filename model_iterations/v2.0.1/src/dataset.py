from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from library import load_json, read_jsonl


class RouteSeqDataset(Dataset):
    def __init__(
        self,
        jsonl_path: str | Path,
        input_vocab_path: str | Path,
        output_vocab_path: str | Path,
    ) -> None:
        super().__init__()
        self.rows = read_jsonl(Path(jsonl_path))
        self.input_vocab = load_json(Path(input_vocab_path))
        self.output_vocab = load_json(Path(output_vocab_path))
        self.input_unk = self.input_vocab["[UNK]"]
        self.output_unk = self.output_vocab["[UNK]"]

    def __len__(self) -> int:
        return len(self.rows)

    def _encode(self, tokens: Sequence[str], vocab: Dict[str, int], unk_id: int) -> List[int]:
        return [int(vocab.get(token, unk_id)) for token in tokens]

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.rows[idx]
        src_ids = self._encode(row["formula_tokens"], self.input_vocab, self.input_unk)
        route_ids = self._encode(row["route_tokens"], self.output_vocab, self.output_unk)
        formula_std = str(row.get("formula_canonical") or row.get("formula_std") or "")
        return {
            "sample_id": row["sample_id"],
            "formula_std": formula_std,
            "src_ids": torch.tensor(src_ids, dtype=torch.long),
            "tgt_in_ids": torch.tensor(route_ids[:-1], dtype=torch.long),
            "tgt_out_ids": torch.tensor(route_ids[1:], dtype=torch.long),
            "route_tokens": row["route_tokens"],
        }


def collate_route_batch(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    src_pad_id = 0
    tgt_pad_id = 0
    src = pad_sequence([x["src_ids"] for x in batch], batch_first=True, padding_value=src_pad_id)
    tgt_in = pad_sequence([x["tgt_in_ids"] for x in batch], batch_first=True, padding_value=tgt_pad_id)
    tgt_out = pad_sequence([x["tgt_out_ids"] for x in batch], batch_first=True, padding_value=tgt_pad_id)
    src_pad_mask = src.eq(src_pad_id)
    tgt_pad_mask = tgt_in.eq(tgt_pad_id)
    return {
        "sample_ids": [x["sample_id"] for x in batch],
        "formula_std": [x["formula_std"] for x in batch],
        "src_ids": src,
        "tgt_in_ids": tgt_in,
        "tgt_out_ids": tgt_out,
        "src_pad_mask": src_pad_mask,
        "tgt_pad_mask": tgt_pad_mask,
        "route_tokens": [x["route_tokens"] for x in batch],
    }
