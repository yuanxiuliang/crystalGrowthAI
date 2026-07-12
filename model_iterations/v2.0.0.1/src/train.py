from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import RouteSeqDataset, collate_route_batch
from library import FEATURES_DIR, LOSS_TAG_TO_ID, MODELS_DIR, REPORTS_DIR, ensure_v2_dirs, load_json
from network import ModelConfig, RouteTransformer
from preprocess import run_preprocess


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sort_token_ids_by_prefix(output_vocab: Dict[str, int], prefix: str) -> list[int]:
    pairs = []
    for token, token_id in output_vocab.items():
        if token.startswith(prefix):
            try:
                order = int(token.split("_")[-1])
            except ValueError:
                continue
            pairs.append((order, int(token_id)))
    pairs.sort(key=lambda x: x[0])
    return [token_id for _, token_id in pairs]


def _build_soft_targets(n_bins: int, *, alpha: float, tau: float, device: torch.device) -> torch.Tensor:
    if n_bins <= 0:
        raise ValueError("n_bins must be positive for soft ordinal targets")
    if tau <= 0:
        raise ValueError("tau must be positive")
    coords = torch.arange(n_bins, dtype=torch.float32, device=device)
    dist = torch.abs(coords[:, None] - coords[None, :])
    soft = torch.exp(-dist / float(tau))
    soft = soft / soft.sum(dim=-1, keepdim=True)
    eye = torch.eye(n_bins, dtype=torch.float32, device=device)
    return (1.0 - float(alpha)) * eye + float(alpha) * soft


@dataclass(frozen=True)
class LossWeights:
    lambda_react: float = 1.0
    lambda_temp: float = 0.5
    lambda_dur: float = 0.5
    alpha_temp: float = 0.2
    alpha_dur: float = 0.2
    tau_temp: float = 1.0
    tau_dur: float = 1.0
    label_smoothing: float = 0.1


class LossComputer:
    def __init__(
        self,
        *,
        output_vocab: Dict[str, int],
        weights: LossWeights,
        device: str,
    ) -> None:
        self.device = torch.device(device)
        self.weights = weights
        self.vocab_size = len(output_vocab)
        self.null_id = int(output_vocab["[NULL]"])
        self.temp_numeric_ids = torch.tensor(
            _sort_token_ids_by_prefix(output_vocab, "TEMP_BIN_"),
            dtype=torch.long,
            device=self.device,
        )
        self.dur_numeric_ids = torch.tensor(
            _sort_token_ids_by_prefix(output_vocab, "DUR_BIN_"),
            dtype=torch.long,
            device=self.device,
        )
        if self.temp_numeric_ids.numel() == 0:
            raise ValueError("output vocab is missing TEMP_BIN_* tokens")
        if self.dur_numeric_ids.numel() == 0:
            raise ValueError("output vocab is missing DUR_BIN_* tokens")

        self.temp_with_null_ids = torch.cat(
            [self.temp_numeric_ids, torch.tensor([self.null_id], dtype=torch.long, device=self.device)]
        )
        self.dur_with_null_ids = torch.cat(
            [self.dur_numeric_ids, torch.tensor([self.null_id], dtype=torch.long, device=self.device)]
        )

        self.temp_numeric_map = torch.full((self.vocab_size,), -1, dtype=torch.long, device=self.device)
        self.temp_numeric_map[self.temp_numeric_ids] = torch.arange(
            self.temp_numeric_ids.numel(), device=self.device
        )
        self.temp_with_null_map = torch.full((self.vocab_size,), -1, dtype=torch.long, device=self.device)
        self.temp_with_null_map[self.temp_with_null_ids] = torch.arange(
            self.temp_with_null_ids.numel(), device=self.device
        )

        self.dur_numeric_map = torch.full((self.vocab_size,), -1, dtype=torch.long, device=self.device)
        self.dur_numeric_map[self.dur_numeric_ids] = torch.arange(
            self.dur_numeric_ids.numel(), device=self.device
        )
        self.dur_with_null_map = torch.full((self.vocab_size,), -1, dtype=torch.long, device=self.device)
        self.dur_with_null_map[self.dur_with_null_ids] = torch.arange(
            self.dur_with_null_ids.numel(), device=self.device
        )

        self.temp_soft_targets = _build_soft_targets(
            self.temp_numeric_ids.numel(),
            alpha=weights.alpha_temp,
            tau=weights.tau_temp,
            device=self.device,
        )
        self.dur_soft_targets = _build_soft_targets(
            self.dur_numeric_ids.numel(),
            alpha=weights.alpha_dur,
            tau=weights.tau_dur,
            device=self.device,
        )

        self.tag_scaffold = int(LOSS_TAG_TO_ID["scaffold"])
        self.tag_react = int(LOSS_TAG_TO_ID["react"])
        self.tag_temp_numeric = int(LOSS_TAG_TO_ID["temp_numeric"])
        self.tag_temp_null = int(LOSS_TAG_TO_ID["temp_null"])
        self.tag_dur_numeric = int(LOSS_TAG_TO_ID["dur_numeric"])
        self.tag_dur_null = int(LOSS_TAG_TO_ID["dur_null"])

    def _zero(self, logits: torch.Tensor) -> torch.Tensor:
        return logits.sum() * 0.0

    def _masked_ce_sum(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
        *,
        label_smoothing: float,
    ) -> Tuple[torch.Tensor, int]:
        count = int(mask.sum().item())
        if count == 0:
            return self._zero(logits), 0
        selected_logits = logits[mask]
        selected_targets = targets[mask]
        loss_sum = F.cross_entropy(
            selected_logits,
            selected_targets,
            reduction="sum",
            label_smoothing=float(label_smoothing),
        )
        return loss_sum, count

    def _masked_ordinal_sum(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
        *,
        numeric_ids: torch.Tensor,
        numeric_map: torch.Tensor,
        soft_targets: torch.Tensor,
    ) -> Tuple[torch.Tensor, int]:
        count = int(mask.sum().item())
        if count == 0:
            return self._zero(logits), 0
        selected_logits = logits[mask][:, numeric_ids]
        selected_targets = numeric_map[targets[mask]]
        if torch.any(selected_targets < 0):
            raise ValueError("numeric ordinal loss saw a target outside numeric subspace")
        log_probs = F.log_softmax(selected_logits, dim=-1)
        target_dist = soft_targets.index_select(0, selected_targets)
        loss_sum = -(target_dist * log_probs).sum()
        return loss_sum, count

    def _masked_subspace_ce_sum(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
        *,
        subspace_ids: torch.Tensor,
        subspace_map: torch.Tensor,
    ) -> Tuple[torch.Tensor, int]:
        count = int(mask.sum().item())
        if count == 0:
            return self._zero(logits), 0
        selected_logits = logits[mask][:, subspace_ids]
        selected_targets = subspace_map[targets[mask]]
        if torch.any(selected_targets < 0):
            raise ValueError("subspace CE saw a target outside subspace")
        loss_sum = F.cross_entropy(selected_logits, selected_targets, reduction="sum")
        return loss_sum, count

    def compute(
        self,
        *,
        logits: torch.Tensor,
        targets: torch.Tensor,
        loss_tag_ids: torch.Tensor,
        train_mode: bool,
    ) -> Dict[str, torch.Tensor | float | int]:
        flat_logits = logits.reshape(-1, logits.size(-1))
        flat_targets = targets.reshape(-1)
        flat_tags = loss_tag_ids.reshape(-1)

        scaffold_mask = flat_tags.eq(self.tag_scaffold)
        react_mask = flat_tags.eq(self.tag_react)
        temp_numeric_mask = flat_tags.eq(self.tag_temp_numeric)
        temp_null_mask = flat_tags.eq(self.tag_temp_null)
        dur_numeric_mask = flat_tags.eq(self.tag_dur_numeric)
        dur_null_mask = flat_tags.eq(self.tag_dur_null)

        ce_smoothing = self.weights.label_smoothing if train_mode else 0.0
        scaffold_sum, scaffold_count = self._masked_ce_sum(
            flat_logits,
            flat_targets,
            scaffold_mask,
            label_smoothing=ce_smoothing,
        )
        react_sum, react_count = self._masked_ce_sum(
            flat_logits,
            flat_targets,
            react_mask,
            label_smoothing=ce_smoothing,
        )
        temp_numeric_sum, temp_numeric_count = self._masked_ordinal_sum(
            flat_logits,
            flat_targets,
            temp_numeric_mask,
            numeric_ids=self.temp_numeric_ids,
            numeric_map=self.temp_numeric_map,
            soft_targets=self.temp_soft_targets,
        )
        temp_null_sum, temp_null_count = self._masked_subspace_ce_sum(
            flat_logits,
            flat_targets,
            temp_null_mask,
            subspace_ids=self.temp_with_null_ids,
            subspace_map=self.temp_with_null_map,
        )
        dur_numeric_sum, dur_numeric_count = self._masked_ordinal_sum(
            flat_logits,
            flat_targets,
            dur_numeric_mask,
            numeric_ids=self.dur_numeric_ids,
            numeric_map=self.dur_numeric_map,
            soft_targets=self.dur_soft_targets,
        )
        dur_null_sum, dur_null_count = self._masked_subspace_ce_sum(
            flat_logits,
            flat_targets,
            dur_null_mask,
            subspace_ids=self.dur_with_null_ids,
            subspace_map=self.dur_with_null_map,
        )

        zero = self._zero(flat_logits)
        scaffold_mean = scaffold_sum / scaffold_count if scaffold_count else zero
        react_mean = react_sum / react_count if react_count else zero
        temp_count = temp_numeric_count + temp_null_count
        temp_sum = temp_numeric_sum + temp_null_sum
        temp_mean = temp_sum / temp_count if temp_count else zero
        dur_count = dur_numeric_count + dur_null_count
        dur_sum = dur_numeric_sum + dur_null_sum
        dur_mean = dur_sum / dur_count if dur_count else zero

        total_loss = (
            scaffold_mean
            + float(self.weights.lambda_react) * react_mean
            + float(self.weights.lambda_temp) * temp_mean
            + float(self.weights.lambda_dur) * dur_mean
        )
        return {
            "total_loss": total_loss,
            "scaffold_sum": scaffold_sum,
            "scaffold_count": scaffold_count,
            "react_sum": react_sum,
            "react_count": react_count,
            "temp_sum": temp_sum,
            "temp_count": temp_count,
            "dur_sum": dur_sum,
            "dur_count": dur_count,
        }


def _safe_mean(numerator: float, denominator: int) -> float:
    return float(numerator) / float(denominator) if denominator > 0 else 0.0


def _compose_total_loss(stats: Dict[str, float | int], weights: LossWeights) -> float:
    scaffold = _safe_mean(float(stats["scaffold_sum"]), int(stats["scaffold_count"]))
    react = _safe_mean(float(stats["react_sum"]), int(stats["react_count"]))
    temp = _safe_mean(float(stats["temp_sum"]), int(stats["temp_count"]))
    dur = _safe_mean(float(stats["dur_sum"]), int(stats["dur_count"]))
    return (
        scaffold
        + float(weights.lambda_react) * react
        + float(weights.lambda_temp) * temp
        + float(weights.lambda_dur) * dur
    )


def _finalize_epoch_stats(stats: Dict[str, float | int], weights: LossWeights) -> Dict[str, float]:
    scaffold = _safe_mean(float(stats["scaffold_sum"]), int(stats["scaffold_count"]))
    react = _safe_mean(float(stats["react_sum"]), int(stats["react_count"]))
    temp = _safe_mean(float(stats["temp_sum"]), int(stats["temp_count"]))
    dur = _safe_mean(float(stats["dur_sum"]), int(stats["dur_count"]))
    return {
        "loss": _compose_total_loss(stats, weights),
        "scaffold": scaffold,
        "react": react,
        "temp": temp,
        "dur": dur,
        "scaffold_count": int(stats["scaffold_count"]),
        "react_count": int(stats["react_count"]),
        "temp_count": int(stats["temp_count"]),
        "dur_count": int(stats["dur_count"]),
    }


def run_epoch(
    model: RouteTransformer,
    loader: DataLoader,
    *,
    optimizer: torch.optim.Optimizer | None,
    device: str,
    loss_computer: LossComputer,
) -> Dict[str, float]:
    train_mode = optimizer is not None
    model.train(mode=train_mode)
    epoch_stats: Dict[str, float | int] = {
        "scaffold_sum": 0.0,
        "scaffold_count": 0,
        "react_sum": 0.0,
        "react_count": 0,
        "temp_sum": 0.0,
        "temp_count": 0,
        "dur_sum": 0.0,
        "dur_count": 0,
    }

    for batch in loader:
        src_ids = batch["src_ids"].to(device)
        tgt_in_ids = batch["tgt_in_ids"].to(device)
        tgt_out_ids = batch["tgt_out_ids"].to(device)
        loss_tag_ids = batch["loss_tag_ids"].to(device)
        src_pad_mask = batch["src_pad_mask"].to(device)
        tgt_pad_mask = batch["tgt_pad_mask"].to(device)

        with torch.set_grad_enabled(train_mode):
            logits = model(
                src_ids,
                tgt_in_ids,
                src_pad_mask=src_pad_mask,
                tgt_pad_mask=tgt_pad_mask,
            )
            loss_info = loss_computer.compute(
                logits=logits,
                targets=tgt_out_ids,
                loss_tag_ids=loss_tag_ids,
                train_mode=train_mode,
            )
            total_loss = loss_info["total_loss"]
            if train_mode:
                optimizer.zero_grad(set_to_none=True)
                total_loss.backward()
                optimizer.step()

        for key in ("scaffold", "react", "temp", "dur"):
            epoch_stats[f"{key}_sum"] += float(loss_info[f"{key}_sum"].detach())
            epoch_stats[f"{key}_count"] += int(loss_info[f"{key}_count"])

    return _finalize_epoch_stats(epoch_stats, loss_computer.weights)


def build_dataloaders(
    *,
    train_jsonl: str,
    val_legal_jsonl: str,
    val_route_jsonl: str,
    input_vocab_path: str,
    output_vocab_path: str,
    batch_size: int,
) -> Tuple[RouteSeqDataset, RouteSeqDataset, RouteSeqDataset, DataLoader, DataLoader, DataLoader]:
    train_ds = RouteSeqDataset(train_jsonl, input_vocab_path, output_vocab_path)
    val_legal_ds = RouteSeqDataset(val_legal_jsonl, input_vocab_path, output_vocab_path)
    val_route_ds = RouteSeqDataset(val_route_jsonl, input_vocab_path, output_vocab_path)
    train_dl = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_route_batch,
    )
    val_legal_dl = DataLoader(
        val_legal_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_route_batch,
    )
    val_route_dl = DataLoader(
        val_route_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_route_batch,
    )
    return train_ds, val_legal_ds, val_route_ds, train_dl, val_legal_dl, val_route_dl


def _is_better_checkpoint(
    *,
    candidate_route: float,
    candidate_legal: float,
    best_route: float,
    best_legal: float,
    atol: float = 1e-12,
) -> bool:
    if candidate_route < best_route - atol:
        return True
    if abs(candidate_route - best_route) <= atol and candidate_legal < best_legal - atol:
        return True
    return False


def train(
    *,
    train_jsonl: str,
    val_legal_jsonl: str,
    val_route_jsonl: str,
    input_vocab_path: str,
    output_vocab_path: str,
    epochs: int,
    batch_size: int,
    lr: float,
    device: str,
    d_model: int,
    n_heads: int,
    num_encoder_layers: int,
    num_decoder_layers: int,
    dim_feedforward: int,
    dropout: float,
    patience: int,
    run_name: str,
    loss_weights: LossWeights,
) -> Dict[str, float | int | str]:
    ensure_v2_dirs()
    input_vocab = load_json(Path(input_vocab_path))
    output_vocab = load_json(Path(output_vocab_path))
    (
        train_ds,
        val_legal_ds,
        val_route_ds,
        train_dl,
        val_legal_dl,
        val_route_dl,
    ) = build_dataloaders(
        train_jsonl=train_jsonl,
        val_legal_jsonl=val_legal_jsonl,
        val_route_jsonl=val_route_jsonl,
        input_vocab_path=input_vocab_path,
        output_vocab_path=output_vocab_path,
        batch_size=batch_size,
    )

    if len(train_ds) == 0:
        raise ValueError("train dataset is empty")
    if len(val_legal_ds) == 0:
        raise ValueError("val.legal dataset is empty")
    if len(val_route_ds) == 0:
        raise ValueError("val.route dataset is empty")

    cfg = ModelConfig(
        src_vocab_size=len(input_vocab),
        tgt_vocab_size=len(output_vocab),
        d_model=d_model,
        n_heads=n_heads,
        num_encoder_layers=num_encoder_layers,
        num_decoder_layers=num_decoder_layers,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
    )
    model = RouteTransformer(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_computer = LossComputer(output_vocab=output_vocab, weights=loss_weights, device=device)

    best_val_loss_route = float("inf")
    best_val_loss_legal = float("inf")
    best_epoch = 0
    wait = 0
    history = []
    best_ckpt_path = MODELS_DIR / f"{run_name}.best.pth"
    last_ckpt_path = MODELS_DIR / f"{run_name}.last.pth"

    for epoch in range(1, epochs + 1):
        train_stats = run_epoch(
            model,
            train_dl,
            optimizer=optimizer,
            device=device,
            loss_computer=loss_computer,
        )
        with torch.no_grad():
            val_legal_stats = run_epoch(
                model,
                val_legal_dl,
                optimizer=None,
                device=device,
                loss_computer=loss_computer,
            )
            val_route_stats = run_epoch(
                model,
                val_route_dl,
                optimizer=None,
                device=device,
                loss_computer=loss_computer,
            )

        history_row = {
            "epoch": epoch,
            "train_loss": train_stats["loss"],
            "train_scaffold": train_stats["scaffold"],
            "train_react": train_stats["react"],
            "train_temp": train_stats["temp"],
            "train_dur": train_stats["dur"],
            "val_loss_legal": val_legal_stats["loss"],
            "val_loss_route": val_route_stats["loss"],
            "val_scaffold": val_route_stats["scaffold"],
            "val_react": val_route_stats["react"],
            "val_temp": val_route_stats["temp"],
            "val_dur": val_route_stats["dur"],
        }
        history.append(history_row)

        print(
            f"[epoch {epoch}] "
            f"train_loss={train_stats['loss']:.4f} "
            f"val_loss_legal={val_legal_stats['loss']:.4f} "
            f"val_loss_route={val_route_stats['loss']:.4f} "
            f"val_scaffold={val_route_stats['scaffold']:.4f} "
            f"val_react={val_route_stats['react']:.4f} "
            f"val_temp={val_route_stats['temp']:.4f} "
            f"val_dur={val_route_stats['dur']:.4f}"
        )

        if _is_better_checkpoint(
            candidate_route=float(val_route_stats["loss"]),
            candidate_legal=float(val_legal_stats["loss"]),
            best_route=best_val_loss_route,
            best_legal=best_val_loss_legal,
        ):
            best_val_loss_route = float(val_route_stats["loss"])
            best_val_loss_legal = float(val_legal_stats["loss"])
            best_epoch = epoch
            wait = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": cfg.__dict__,
                    "epoch": epoch,
                    "best_val_loss_route": best_val_loss_route,
                    "best_val_loss_legal": best_val_loss_legal,
                    "run_name": run_name,
                },
                best_ckpt_path,
            )
        else:
            wait += 1
            if wait >= patience:
                print(f"[early-stop] no val_loss_route improvement for {patience} epochs")
                break

    torch.save(
        {
            "model_state": model.state_dict(),
            "config": cfg.__dict__,
            "epoch": len(history),
            "best_val_loss_route": best_val_loss_route,
            "best_val_loss_legal": best_val_loss_legal,
            "run_name": run_name,
        },
        last_ckpt_path,
    )

    report_path = REPORTS_DIR / f"{run_name}.train_history.json"
    report_payload = {
        "run_name": run_name,
        "best_epoch": best_epoch,
        "best_val_loss_route": best_val_loss_route,
        "best_val_loss_legal": best_val_loss_legal,
        "history": history,
        "loss_weights": {
            "lambda_react": loss_weights.lambda_react,
            "lambda_temp": loss_weights.lambda_temp,
            "lambda_dur": loss_weights.lambda_dur,
            "alpha_temp": loss_weights.alpha_temp,
            "alpha_dur": loss_weights.alpha_dur,
            "tau_temp": loss_weights.tau_temp,
            "tau_dur": loss_weights.tau_dur,
            "label_smoothing": loss_weights.label_smoothing,
        },
        "data": {
            "train_jsonl": train_jsonl,
            "val_legal_jsonl": val_legal_jsonl,
            "val_route_jsonl": val_route_jsonl,
            "n_train": len(train_ds),
            "n_val_legal": len(val_legal_ds),
            "n_val_route": len(val_route_ds),
        },
    }
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report_payload, f, ensure_ascii=False, indent=2)

    return {
        "best_val_loss": best_val_loss_route,
        "best_val_loss_route": best_val_loss_route,
        "best_val_loss_legal": best_val_loss_legal,
        "best_epoch": best_epoch,
        "best_ckpt": str(best_ckpt_path),
        "last_ckpt": str(last_ckpt_path),
        "report_path": str(report_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="v2.0.0.1 Transformer training")
    parser.add_argument("--input", type=str, default="")
    parser.add_argument(
        "--train-jsonl",
        type=str,
        default="model_iterations/v2.0.0.1/data/splits/train.legal.tokenized.jsonl",
    )
    parser.add_argument(
        "--val-legal-jsonl",
        type=str,
        default="model_iterations/v2.0.0.1/data/splits/val.legal.tokenized.jsonl",
    )
    parser.add_argument(
        "--val-route-jsonl",
        type=str,
        default="model_iterations/v2.0.0.1/data/splits/val.route.tokenized.jsonl",
    )
    parser.add_argument("--input-vocab", type=str, default=str(FEATURES_DIR / "input_vocab.json"))
    parser.add_argument("--output-vocab", type=str, default=str(FEATURES_DIR / "output_vocab.json"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--num-encoder-layers", type=int, default=3)
    parser.add_argument("--num-decoder-layers", type=int, default=3)
    parser.add_argument("--dim-feedforward", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--lambda-react", type=float, default=1.0)
    parser.add_argument("--lambda-temp", type=float, default=0.5)
    parser.add_argument("--lambda-dur", type=float, default=0.5)
    parser.add_argument("--alpha-temp", type=float, default=0.2)
    parser.add_argument("--alpha-dur", type=float, default=0.2)
    parser.add_argument("--tau-temp", type=float, default=1.0)
    parser.add_argument("--tau-dur", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", type=str, default="v2.0.0.1")
    args = parser.parse_args()

    set_seed(int(args.seed))
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    print(f"[train] device={device}")

    preprocess_info = run_preprocess(input_path=(args.input or None))
    print(
        "[train] preprocess done: "
        f"structure_legal={preprocess_info['n_structure_legal']} "
        f"supervised_legal={preprocess_info['n_supervised_legal']} "
        f"route={preprocess_info['n_route']}"
    )

    default_train_jsonl = parser.get_default("train_jsonl")
    default_val_legal_jsonl = parser.get_default("val_legal_jsonl")
    default_val_route_jsonl = parser.get_default("val_route_jsonl")
    train_jsonl = (
        Path(preprocess_info["train_legal_path"])
        if args.train_jsonl == default_train_jsonl
        else Path(args.train_jsonl)
    )
    val_legal_jsonl = (
        Path(preprocess_info["val_legal_path"])
        if args.val_legal_jsonl == default_val_legal_jsonl
        else Path(args.val_legal_jsonl)
    )
    val_route_jsonl = (
        Path(preprocess_info["val_route_path"])
        if args.val_route_jsonl == default_val_route_jsonl
        else Path(args.val_route_jsonl)
    )

    loss_weights = LossWeights(
        lambda_react=float(args.lambda_react),
        lambda_temp=float(args.lambda_temp),
        lambda_dur=float(args.lambda_dur),
        alpha_temp=float(args.alpha_temp),
        alpha_dur=float(args.alpha_dur),
        tau_temp=float(args.tau_temp),
        tau_dur=float(args.tau_dur),
        label_smoothing=float(args.label_smoothing),
    )

    result = train(
        train_jsonl=str(train_jsonl),
        val_legal_jsonl=str(val_legal_jsonl),
        val_route_jsonl=str(val_route_jsonl),
        input_vocab_path=args.input_vocab,
        output_vocab_path=args.output_vocab,
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        lr=float(args.lr),
        device=device,
        d_model=int(args.d_model),
        n_heads=int(args.n_heads),
        num_encoder_layers=int(args.num_encoder_layers),
        num_decoder_layers=int(args.num_decoder_layers),
        dim_feedforward=int(args.dim_feedforward),
        dropout=float(args.dropout),
        patience=int(args.patience),
        run_name=str(args.run_name),
        loss_weights=loss_weights,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
