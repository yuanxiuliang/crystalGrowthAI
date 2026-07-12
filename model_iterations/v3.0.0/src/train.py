from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import CrystalRouteDataset, IGNORE_INDEX, collate_crystal_route_batch
from library import (
    DATA_SPLITS_DIR,
    LIB_CANDIDATES_DIR,
    LIB_CONFIG_DIR,
    MODELS_DIR,
    OBJECT_FEATURE_DIM,
    REPORTS_DIR,
    ensure_v3_dirs,
    load_json,
    load_torch,
)
from network import CrystalRouteTransformer, ModelConfig
from preprocess import run_preprocess


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def masked_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = IGNORE_INDEX,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    valid = int((targets != ignore_index).sum().item())
    if valid == 0:
        return logits.new_tensor(0.0)
    return F.cross_entropy(
        logits,
        targets,
        ignore_index=ignore_index,
        reduction="sum",
        label_smoothing=label_smoothing,
    ) / max(valid, 1)


def weighted_bce_with_logits(logits: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    losses = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    weighted = losses * weights
    denom = weights.sum().clamp_min(1.0)
    return weighted.sum() / denom


def quantity_regularization(
    logits: torch.Tensor,
    target_counts: torch.Tensor,
    *,
    high_score_threshold: float,
    high_score_temperature: float,
) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    prob_sum_loss = F.mse_loss(probs.sum(dim=1), target_counts)
    soft_high_count = torch.sigmoid((probs - high_score_threshold) / high_score_temperature).sum(dim=1)
    high_count_loss = F.mse_loss(soft_high_count, target_counts)
    return prob_sum_loss + high_count_loss


def _format_progress(prefix: str, idx: int, total: int, start_time: float) -> str:
    elapsed = time.time() - start_time
    done = idx + 1
    frac = done / max(total, 1)
    eta = elapsed * (1.0 - frac) / frac if frac > 0 else 0.0
    width = 24
    filled = min(width, int(width * frac))
    if filled >= width:
        bar = "[" + "=" * width + "]"
    else:
        bar = "[" + "=" * max(filled - 1, 0) + ">" + "." * (width - filled) + "]"
    return (
        f"{prefix} {bar} {done}/{total} "
        f"({frac * 100:5.1f}%) elapsed={int(elapsed // 60):02d}:{int(elapsed % 60):02d} "
        f"eta={int(eta // 60):02d}:{int(eta % 60):02d}"
    )


def build_dataloaders(
    *,
    train_jsonl: str,
    val_jsonl: str,
    batch_size: int,
    unlabeled_weight_min: float,
    unlabeled_weight_max: float,
    unlabeled_gamma: float,
    reliable_negative_weight: float,
    empty_unlabeled_weight: float,
) -> Tuple[CrystalRouteDataset, CrystalRouteDataset, DataLoader, DataLoader]:
    ds_kwargs = {
        "unlabeled_weight_min": unlabeled_weight_min,
        "unlabeled_weight_max": unlabeled_weight_max,
        "unlabeled_gamma": unlabeled_gamma,
        "reliable_negative_weight": reliable_negative_weight,
        "empty_unlabeled_weight": empty_unlabeled_weight,
    }
    train_ds = CrystalRouteDataset(train_jsonl, **ds_kwargs)
    val_ds = CrystalRouteDataset(val_jsonl, **ds_kwargs)
    train_dl = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_crystal_route_batch,
    )
    val_dl = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_crystal_route_batch,
    )
    return train_ds, val_ds, train_dl, val_dl


def run_epoch(
    model: CrystalRouteTransformer,
    loader: DataLoader,
    *,
    optimizer: torch.optim.Optimizer | None,
    device: str,
    raw_candidate_descriptors: torch.Tensor,
    adtv_candidate_descriptors: torch.Tensor,
    method_loss_weight: float,
    raw_loss_weight: float,
    adtv_loss_weight: float,
    temp_loss_weight: float,
    duration_loss_weight: float,
    quantity_loss_weight: float,
    high_score_threshold: float,
    high_score_temperature: float,
    label_smoothing: float,
    progress_prefix: str,
) -> Dict[str, float]:
    train_mode = optimizer is not None
    model.train(mode=train_mode)
    totals = {
        "loss": 0.0,
        "method_loss": 0.0,
        "raw_loss": 0.0,
        "adtv_loss": 0.0,
        "temp_loss": 0.0,
        "duration_loss": 0.0,
        "quantity_loss": 0.0,
    }
    n_steps = 0
    start = time.time()

    for step_idx, batch in enumerate(loader):
        target_seq = batch["target_seq"].to(device)
        target_pad_mask = batch["target_pad_mask"].to(device)
        outputs = model(
            target_seq,
            target_pad_mask=target_pad_mask,
            raw_candidate_descriptors=raw_candidate_descriptors,
            adtv_candidate_descriptors=adtv_candidate_descriptors,
        )

        method_loss = masked_cross_entropy(
            outputs["method_logits"],
            batch["method_id"].to(device),
            label_smoothing=label_smoothing if train_mode else 0.0,
        )
        temp_loss = (
            masked_cross_entropy(
                outputs["flux_t_s_logits"],
                batch["flux_t_s_id"].to(device),
                label_smoothing=label_smoothing if train_mode else 0.0,
            )
            + masked_cross_entropy(
                outputs["flux_t_e_logits"],
                batch["flux_t_e_id"].to(device),
                label_smoothing=label_smoothing if train_mode else 0.0,
            )
            + masked_cross_entropy(
                outputs["cvt_t_src_logits"],
                batch["cvt_t_src_id"].to(device),
                label_smoothing=label_smoothing if train_mode else 0.0,
            )
            + masked_cross_entropy(
                outputs["cvt_t_crys_logits"],
                batch["cvt_t_crys_id"].to(device),
                label_smoothing=label_smoothing if train_mode else 0.0,
            )
        ) / 2.0
        duration_loss = masked_cross_entropy(
            outputs["duration_logits"],
            batch["duration_id"].to(device),
            label_smoothing=label_smoothing if train_mode else 0.0,
        )
        raw_loss = weighted_bce_with_logits(
            outputs["raw_logits"],
            batch["raw_target"].to(device),
            batch["raw_weight"].to(device),
        )
        adtv_loss = weighted_bce_with_logits(
            outputs["adtv_logits"],
            batch["adtv_target"].to(device),
            batch["adtv_weight"].to(device),
        )
        quantity_loss = (
            quantity_regularization(
                outputs["raw_logits"],
                batch["raw_count"].to(device),
                high_score_threshold=high_score_threshold,
                high_score_temperature=high_score_temperature,
            )
            + quantity_regularization(
                outputs["adtv_logits"],
                batch["adtv_count"].to(device),
                high_score_threshold=high_score_threshold,
                high_score_temperature=high_score_temperature,
            )
        ) / 2.0

        loss = (
            method_loss_weight * method_loss
            + raw_loss_weight * raw_loss
            + adtv_loss_weight * adtv_loss
            + temp_loss_weight * temp_loss
            + duration_loss_weight * duration_loss
            + quantity_loss_weight * quantity_loss
        )

        if train_mode:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        totals["loss"] += float(loss.detach())
        totals["method_loss"] += float(method_loss.detach())
        totals["raw_loss"] += float(raw_loss.detach())
        totals["adtv_loss"] += float(adtv_loss.detach())
        totals["temp_loss"] += float(temp_loss.detach())
        totals["duration_loss"] += float(duration_loss.detach())
        totals["quantity_loss"] += float(quantity_loss.detach())
        n_steps += 1

        sys.stdout.write("\r" + _format_progress(progress_prefix, step_idx, len(loader), start))
        sys.stdout.flush()

    sys.stdout.write("\n")
    sys.stdout.flush()

    return {key: value / max(n_steps, 1) for key, value in totals.items()}


def train(
    *,
    train_jsonl: str,
    val_jsonl: str,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    device: str,
    d_model: int,
    n_heads: int,
    num_encoder_layers: int,
    dim_feedforward: int,
    dropout: float,
    label_smoothing: float,
    patience: int,
    run_name: str,
    method_loss_weight: float,
    raw_loss_weight: float,
    adtv_loss_weight: float,
    temp_loss_weight: float,
    duration_loss_weight: float,
    quantity_loss_weight: float,
    high_score_threshold: float,
    high_score_temperature: float,
    unlabeled_weight_min: float,
    unlabeled_weight_max: float,
    unlabeled_gamma: float,
    reliable_negative_weight: float,
    empty_unlabeled_weight: float,
) -> Dict[str, Any]:
    ensure_v3_dirs()
    label_meta = load_json(LIB_CONFIG_DIR / "label_meta.json")
    candidate_meta = load_json(LIB_CONFIG_DIR / "candidate_meta.json")
    raw_candidate_descriptors = load_torch(LIB_CANDIDATES_DIR / "legal_raw_candidate_descriptors.pt").float().to(device)
    adtv_candidate_descriptors = load_torch(LIB_CANDIDATES_DIR / "legal_additive_candidate_descriptors.pt").float().to(device)

    train_ds, val_ds, train_dl, val_dl = build_dataloaders(
        train_jsonl=train_jsonl,
        val_jsonl=val_jsonl,
        batch_size=batch_size,
        unlabeled_weight_min=unlabeled_weight_min,
        unlabeled_weight_max=unlabeled_weight_max,
        unlabeled_gamma=unlabeled_gamma,
        reliable_negative_weight=reliable_negative_weight,
        empty_unlabeled_weight=empty_unlabeled_weight,
    )

    cfg = ModelConfig(
        object_dim=OBJECT_FEATURE_DIM,
        descriptor_dim=int(raw_candidate_descriptors.size(1) if raw_candidate_descriptors.numel() else adtv_candidate_descriptors.size(1)),
        n_temp_bins=len(label_meta["id_to_temp"]),
        n_dur_bins=len(label_meta["id_to_dur"]),
        d_model=d_model,
        n_heads=n_heads,
        num_encoder_layers=num_encoder_layers,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
        max_len=max(32, int(candidate_meta["max_formula_elems"])),
    )
    model = CrystalRouteTransformer(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_loss = float("inf")
    best_epoch = 0
    wait = 0
    history = {
        "train": [],
        "val": [],
    }
    best_ckpt_path = MODELS_DIR / f"{run_name}.best.pth"
    last_ckpt_path = MODELS_DIR / f"{run_name}.last.pth"

    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(
            model,
            train_dl,
            optimizer=optimizer,
            device=device,
            raw_candidate_descriptors=raw_candidate_descriptors,
            adtv_candidate_descriptors=adtv_candidate_descriptors,
            method_loss_weight=method_loss_weight,
            raw_loss_weight=raw_loss_weight,
            adtv_loss_weight=adtv_loss_weight,
            temp_loss_weight=temp_loss_weight,
            duration_loss_weight=duration_loss_weight,
            quantity_loss_weight=quantity_loss_weight,
            high_score_threshold=high_score_threshold,
            high_score_temperature=high_score_temperature,
            label_smoothing=label_smoothing,
            progress_prefix=f"[epoch {epoch}][train]",
        )
        with torch.no_grad():
            val_metrics = run_epoch(
                model,
                val_dl,
                optimizer=None,
                device=device,
                raw_candidate_descriptors=raw_candidate_descriptors,
                adtv_candidate_descriptors=adtv_candidate_descriptors,
                method_loss_weight=method_loss_weight,
                raw_loss_weight=raw_loss_weight,
                adtv_loss_weight=adtv_loss_weight,
                temp_loss_weight=temp_loss_weight,
                duration_loss_weight=duration_loss_weight,
                quantity_loss_weight=quantity_loss_weight,
                high_score_threshold=high_score_threshold,
                high_score_temperature=high_score_temperature,
                label_smoothing=0.0,
                progress_prefix=f"[epoch {epoch}][val]  ",
            )

        history["train"].append(train_metrics)
        history["val"].append(val_metrics)

        print(
            f"[epoch {epoch}] "
            f"train_loss={train_metrics['loss']:.4f} "
            f"val_loss={val_metrics['loss']:.4f} "
            f"val_method={val_metrics['method_loss']:.4f} "
            f"val_raw={val_metrics['raw_loss']:.4f} "
            f"val_adtv={val_metrics['adtv_loss']:.4f}"
        )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            wait = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": cfg.__dict__,
                    "epoch": epoch,
                    "best_val_loss": best_val_loss,
                },
                best_ckpt_path,
            )
        else:
            wait += 1
            if wait >= patience:
                print(f"[early-stop] no val_total_loss improvement for {patience} epochs")
                break

    torch.save(
        {
            "model_state": model.state_dict(),
            "config": cfg.__dict__,
            "epoch": len(history["train"]),
            "best_val_loss": best_val_loss,
        },
        last_ckpt_path,
    )
    report_path = REPORTS_DIR / f"{run_name}.train_history.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "history": history,
                "dataset": {
                    "n_train": len(train_ds),
                    "n_val": len(val_ds),
                },
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    return {
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "best_ckpt": str(best_ckpt_path),
        "last_ckpt": str(last_ckpt_path),
        "report_path": str(report_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="v3 Transformer training with object-sequence encoder and candidate scoring")
    parser.add_argument("--input", type=str, default="")
    parser.add_argument("--train-jsonl", type=str, default=str(DATA_SPLITS_DIR / "train.objects.jsonl"))
    parser.add_argument("--val-jsonl", type=str, default=str(DATA_SPLITS_DIR / "val.objects.jsonl"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--num-encoder-layers", type=int, default=3)
    parser.add_argument("--dim-feedforward", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", type=str, default="v3.0.0")
    parser.add_argument("--method-loss-weight", type=float, default=1.0)
    parser.add_argument("--raw-loss-weight", type=float, default=1.0)
    parser.add_argument("--adtv-loss-weight", type=float, default=1.0)
    parser.add_argument("--temp-loss-weight", type=float, default=1.0)
    parser.add_argument("--duration-loss-weight", type=float, default=0.5)
    parser.add_argument("--quantity-loss-weight", type=float, default=0.001)
    parser.add_argument("--high-score-threshold", type=float, default=0.5)
    parser.add_argument("--high-score-temperature", type=float, default=0.15)
    parser.add_argument("--unlabeled-weight-min", type=float, default=0.05)
    parser.add_argument("--unlabeled-weight-max", type=float, default=0.35)
    parser.add_argument("--unlabeled-gamma", type=float, default=2.0)
    parser.add_argument("--reliable-negative-weight", type=float, default=1.0)
    parser.add_argument("--empty-unlabeled-weight", type=float, default=0.15)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--split-seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(int(args.seed))
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    print(f"[train] device={device}")

    preprocess_info = run_preprocess(
        input_path=(args.input or None),
        val_ratio=float(args.val_ratio),
        split_seed=int(args.split_seed),
    )
    print(
        "[train] preprocess done: "
        f"structure_legal={preprocess_info['n_structure_legal']} "
        f"supervised_legal={preprocess_info['n_supervised_legal']}"
    )

    result = train(
        train_jsonl=args.train_jsonl,
        val_jsonl=args.val_jsonl,
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        device=device,
        d_model=int(args.d_model),
        n_heads=int(args.n_heads),
        num_encoder_layers=int(args.num_encoder_layers),
        dim_feedforward=int(args.dim_feedforward),
        dropout=float(args.dropout),
        label_smoothing=float(args.label_smoothing),
        patience=int(args.patience),
        run_name=str(args.run_name),
        method_loss_weight=float(args.method_loss_weight),
        raw_loss_weight=float(args.raw_loss_weight),
        adtv_loss_weight=float(args.adtv_loss_weight),
        temp_loss_weight=float(args.temp_loss_weight),
        duration_loss_weight=float(args.duration_loss_weight),
        quantity_loss_weight=float(args.quantity_loss_weight),
        high_score_threshold=float(args.high_score_threshold),
        high_score_temperature=float(args.high_score_temperature),
        unlabeled_weight_min=float(args.unlabeled_weight_min),
        unlabeled_weight_max=float(args.unlabeled_weight_max),
        unlabeled_gamma=float(args.unlabeled_gamma),
        reliable_negative_weight=float(args.reliable_negative_weight),
        empty_unlabeled_weight=float(args.empty_unlabeled_weight),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
