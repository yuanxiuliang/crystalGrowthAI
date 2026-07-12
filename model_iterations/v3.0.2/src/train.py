from __future__ import annotations

import argparse
import json
import random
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
from predict import assemble_routes_from_head_outputs, route_identity_key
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


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if mask.dtype != torch.bool:
        mask = mask.to(torch.bool)
    selected = values[mask]
    if selected.numel() == 0:
        return values.new_tensor(0.0)
    return selected.mean()


def partitioned_candidate_loss(
    logits: torch.Tensor,
    *,
    positive_mask: torch.Tensor,
    reliable_negative_mask: torch.Tensor,
    unlabeled_mask: torch.Tensor,
    unlabeled_weight: torch.Tensor,
    pos_weight: float,
    rel_weight: float,
    unlabeled_weight_scale: float,
) -> torch.Tensor:
    pos_term = _masked_mean(F.softplus(-logits), positive_mask)
    rel_term = _masked_mean(F.softplus(logits), reliable_negative_mask)

    unlabeled_losses = F.softplus(logits) * unlabeled_weight
    unlabeled_term = _masked_mean(unlabeled_losses, unlabeled_mask)
    return (
        float(pos_weight) * pos_term
        + float(rel_weight) * rel_term
        + float(unlabeled_weight_scale) * unlabeled_term
    )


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


def _format_epoch_progress(current_epoch: int, total_epochs: int, start_time: float) -> str:
    elapsed = time.time() - start_time
    done = current_epoch
    frac = done / max(total_epochs, 1)
    eta = elapsed * (1.0 - frac) / frac if frac > 0 else 0.0
    width = 24
    filled = min(width, int(width * frac))
    if filled >= width:
        bar = "[" + "=" * width + "]"
    else:
        bar = "[" + "=" * max(filled - 1, 0) + ">" + "." * (width - filled) + "]"
    return (
        f"{bar} {done}/{total_epochs} "
        f"({frac * 100:5.1f}%) elapsed={int(elapsed // 60):02d}:{int(elapsed % 60):02d} "
        f"eta={int(eta // 60):02d}:{int(eta % 60):02d}"
    )


def _extract_names(reactants: list[dict[str, Any]]) -> list[str]:
    return sorted({str(item["name"]) for item in reactants})


def _route_identity_key_from_parts(
    method: str,
    raw_reactants: list[dict[str, Any]],
    adtv_reactants: list[dict[str, Any]],
) -> tuple[str, frozenset[str], frozenset[str]]:
    return (
        str(method),
        frozenset(_extract_names(raw_reactants)),
        frozenset(_extract_names(adtv_reactants)),
    )


def _set_precision_recall_f1(pred: list[str], truth: list[str]) -> dict[str, float]:
    pred_set = set(pred)
    truth_set = set(truth)
    tp = len(pred_set & truth_set)
    precision = tp / len(pred_set) if pred_set else 0.0
    recall = tp / len(truth_set) if truth_set else 0.0
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


def _checkpoint_metric_tuple(metrics: Dict[str, float]) -> tuple[float, float, float, float, float, float, float, float]:
    return (
        float(metrics.get("route_hit_top3", 0.0)),
        float(metrics.get("route_exact_match_top1", 0.0)),
        float(metrics.get("raw_set_f1_top1", 0.0)),
        float(metrics.get("adtv_set_f1_top1", 0.0)),
        float(metrics.get("raw_count_accuracy_top1", 0.0)),
        float(metrics.get("adtv_count_accuracy_top1", 0.0)),
        float(metrics.get("method_accuracy_top1", 0.0)),
        -float(metrics.get("loss", float("inf"))),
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
    count_loss_weight: float,
    high_score_threshold: float,
    high_score_temperature: float,
    label_smoothing: float,
    raw_pos_loss_weight: float,
    raw_rel_loss_weight: float,
    raw_unlabeled_loss_weight: float,
    adtv_pos_loss_weight: float,
    adtv_rel_loss_weight: float,
    adtv_unlabeled_loss_weight: float,
    route_eval_assets: Dict[str, Any] | None = None,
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
        "count_loss": 0.0,
    }
    count_totals = {
        "raw_correct": 0.0,
        "adtv_correct": 0.0,
        "n_samples": 0.0,
    }
    route_totals = {
        "method_correct": 0.0,
        "raw_precision": 0.0,
        "raw_recall": 0.0,
        "raw_f1": 0.0,
        "adtv_precision": 0.0,
        "adtv_recall": 0.0,
        "adtv_f1": 0.0,
        "route_exact_match_top1": 0.0,
        "route_hit_top3": 0.0,
        "valid_unique_routes_top3_total": 0.0,
        "n_samples": 0.0,
    }
    n_steps = 0

    for batch in loader:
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
        raw_count_loss = masked_cross_entropy(
            outputs["raw_count_logits"],
            batch["raw_count_id"].to(device),
            label_smoothing=label_smoothing if train_mode else 0.0,
        )
        adtv_count_loss = masked_cross_entropy(
            outputs["adtv_count_logits"],
            batch["adtv_count_id"].to(device),
            label_smoothing=label_smoothing if train_mode else 0.0,
        )
        count_loss = (raw_count_loss + adtv_count_loss) / 2.0
        raw_loss = partitioned_candidate_loss(
            outputs["raw_logits"],
            positive_mask=batch["raw_positive_mask"].to(device),
            reliable_negative_mask=batch["raw_reliable_negative_mask"].to(device),
            unlabeled_mask=batch["raw_unlabeled_mask"].to(device),
            unlabeled_weight=batch["raw_unlabeled_weight"].to(device),
            pos_weight=raw_pos_loss_weight,
            rel_weight=raw_rel_loss_weight,
            unlabeled_weight_scale=raw_unlabeled_loss_weight,
        )
        adtv_loss = partitioned_candidate_loss(
            outputs["adtv_logits"],
            positive_mask=batch["adtv_positive_mask"].to(device),
            reliable_negative_mask=batch["adtv_reliable_negative_mask"].to(device),
            unlabeled_mask=batch["adtv_unlabeled_mask"].to(device),
            unlabeled_weight=batch["adtv_unlabeled_weight"].to(device),
            pos_weight=adtv_pos_loss_weight,
            rel_weight=adtv_rel_loss_weight,
            unlabeled_weight_scale=adtv_unlabeled_loss_weight,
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
            + count_loss_weight * count_loss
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
        totals["count_loss"] += float(count_loss.detach())
        n_steps += 1

        raw_count_pred = outputs["raw_count_logits"].argmax(dim=-1)
        adtv_count_pred = outputs["adtv_count_logits"].argmax(dim=-1)
        count_totals["raw_correct"] += float((raw_count_pred == batch["raw_count_id"].to(device)).sum().item())
        count_totals["adtv_correct"] += float((adtv_count_pred == batch["adtv_count_id"].to(device)).sum().item())
        count_totals["n_samples"] += float(raw_count_pred.numel())

        if (not train_mode) and route_eval_assets is not None:
            batch_size = len(batch["formula_std"])
            for row_idx in range(batch_size):
                sample_outputs = {
                    key: value[row_idx : row_idx + 1].detach()
                    for key, value in outputs.items()
                    if isinstance(value, torch.Tensor)
                }
                routes = assemble_routes_from_head_outputs(
                    outputs=sample_outputs,
                    target_elements=batch["target_elements"][row_idx],
                    label_meta=route_eval_assets["label_meta"],
                    bucket_cfg=route_eval_assets["bucket_cfg"],
                    raw_candidates=route_eval_assets["raw_candidates"],
                    adtv_candidates=route_eval_assets["adtv_candidates"],
                    beam_size=int(route_eval_assets["beam_size"]),
                    num_return_sequences=int(route_eval_assets["num_return_sequences"]),
                    max_adtv_count=int(route_eval_assets["max_adtv_count"]),
                    count_penalty_lambda=float(route_eval_assets["count_penalty_lambda"]),
                )
                if not routes:
                    continue
                top1 = routes[0]
                truth_method = str(batch["method"][row_idx])
                truth_raw = batch["raw_formulas"][row_idx]
                truth_adtv = batch["adtv_formulas"][row_idx]
                truth_key = _route_identity_key_from_parts(
                    truth_method,
                    [{"name": name} for name in truth_raw],
                    [{"name": name} for name in truth_adtv],
                )
                top1_key = route_identity_key(top1)
                top3_keys = [route_identity_key(route) for route in routes[:3]]
                raw_metrics = _set_precision_recall_f1(
                    _extract_names(top1["raw_reactants"]),
                    sorted(str(x) for x in truth_raw),
                )
                adtv_metrics = _set_precision_recall_f1(
                    _extract_names(top1["adtv_reactants"]),
                    sorted(str(x) for x in truth_adtv),
                )
                route_totals["method_correct"] += float(top1["method"] == truth_method)
                route_totals["raw_precision"] += raw_metrics["precision"]
                route_totals["raw_recall"] += raw_metrics["recall"]
                route_totals["raw_f1"] += raw_metrics["f1"]
                route_totals["adtv_precision"] += adtv_metrics["precision"]
                route_totals["adtv_recall"] += adtv_metrics["recall"]
                route_totals["adtv_f1"] += adtv_metrics["f1"]
                route_totals["route_exact_match_top1"] += float(top1_key == truth_key)
                route_totals["route_hit_top3"] += float(truth_key in top3_keys)
                route_totals["valid_unique_routes_top3_total"] += float(len(routes[:3]))
                route_totals["n_samples"] += 1.0

    summary = {key: value / max(n_steps, 1) for key, value in totals.items()}
    if route_totals["n_samples"] > 0:
        n_samples = route_totals["n_samples"]
        summary.update(
            {
                "method_accuracy_top1": route_totals["method_correct"] / n_samples,
                "raw_set_precision_top1": route_totals["raw_precision"] / n_samples,
                "raw_set_recall_top1": route_totals["raw_recall"] / n_samples,
                "raw_set_f1_top1": route_totals["raw_f1"] / n_samples,
                "adtv_set_precision_top1": route_totals["adtv_precision"] / n_samples,
                "adtv_set_recall_top1": route_totals["adtv_recall"] / n_samples,
                "adtv_set_f1_top1": route_totals["adtv_f1"] / n_samples,
                "route_exact_match_top1": route_totals["route_exact_match_top1"] / n_samples,
                "route_hit_top3": route_totals["route_hit_top3"] / n_samples,
                "valid_unique_routes_top3_mean": route_totals["valid_unique_routes_top3_total"] / n_samples,
            }
        )
    if count_totals["n_samples"] > 0:
        summary.update(
            {
                "raw_count_accuracy_top1": count_totals["raw_correct"] / count_totals["n_samples"],
                "adtv_count_accuracy_top1": count_totals["adtv_correct"] / count_totals["n_samples"],
            }
        )
    return summary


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
    count_loss_weight: float,
    high_score_threshold: float,
    high_score_temperature: float,
    unlabeled_weight_min: float,
    unlabeled_weight_max: float,
    unlabeled_gamma: float,
    reliable_negative_weight: float,
    empty_unlabeled_weight: float,
    raw_pos_loss_weight: float,
    raw_rel_loss_weight: float,
    raw_unlabeled_loss_weight: float,
    adtv_pos_loss_weight: float,
    adtv_rel_loss_weight: float,
    adtv_unlabeled_loss_weight: float,
    route_beam_size: int,
    route_num_return_sequences: int,
    route_max_adtv_count: int,
    route_count_penalty_lambda: float,
    route_eval_interval: int,
) -> Dict[str, Any]:
    ensure_v3_dirs()
    label_meta = load_json(LIB_CONFIG_DIR / "label_meta.json")
    candidate_meta = load_json(LIB_CONFIG_DIR / "candidate_meta.json")
    bucket_cfg = load_json(LIB_CONFIG_DIR / "bucket_config.json")
    raw_candidates = load_json(LIB_CANDIDATES_DIR / "legal_raw_candidates.objects.json")
    adtv_candidates = load_json(LIB_CANDIDATES_DIR / "legal_additives.objects.json")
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
        n_raw_count_bins=int(candidate_meta.get("max_raw_count", 7)) + 1,
        n_adtv_count_bins=int(candidate_meta.get("max_adtv_count", 7)) + 1,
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
    best_checkpoint_score = None
    best_epoch = 0
    wait = 0
    history = {
        "train": [],
        "val": [],
    }
    best_ckpt_path = MODELS_DIR / f"{run_name}.best.pth"
    last_ckpt_path = MODELS_DIR / f"{run_name}.last.pth"
    train_start_time = time.time()
    route_eval_assets = {
        "label_meta": label_meta,
        "bucket_cfg": bucket_cfg,
        "raw_candidates": raw_candidates,
        "adtv_candidates": adtv_candidates,
        "beam_size": route_beam_size,
        "num_return_sequences": route_num_return_sequences,
        "max_adtv_count": route_max_adtv_count,
        "count_penalty_lambda": route_count_penalty_lambda,
    }

    for epoch in range(1, epochs + 1):
        do_route_eval = epoch == 1 or epoch == epochs or (route_eval_interval > 0 and epoch % route_eval_interval == 0)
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
            count_loss_weight=count_loss_weight,
            high_score_threshold=high_score_threshold,
            high_score_temperature=high_score_temperature,
            label_smoothing=label_smoothing,
            raw_pos_loss_weight=raw_pos_loss_weight,
            raw_rel_loss_weight=raw_rel_loss_weight,
            raw_unlabeled_loss_weight=raw_unlabeled_loss_weight,
            adtv_pos_loss_weight=adtv_pos_loss_weight,
            adtv_rel_loss_weight=adtv_rel_loss_weight,
            adtv_unlabeled_loss_weight=adtv_unlabeled_loss_weight,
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
                count_loss_weight=count_loss_weight,
                high_score_threshold=high_score_threshold,
                high_score_temperature=high_score_temperature,
                label_smoothing=0.0,
                raw_pos_loss_weight=raw_pos_loss_weight,
                raw_rel_loss_weight=raw_rel_loss_weight,
                raw_unlabeled_loss_weight=raw_unlabeled_loss_weight,
                adtv_pos_loss_weight=adtv_pos_loss_weight,
                adtv_rel_loss_weight=adtv_rel_loss_weight,
                adtv_unlabeled_loss_weight=adtv_unlabeled_loss_weight,
                route_eval_assets=route_eval_assets if do_route_eval else None,
            )

        history["train"].append(train_metrics)
        history["val"].append(val_metrics)

        epoch_progress = _format_epoch_progress(epoch, epochs, train_start_time)
        print(
            f"[train] {epoch_progress} "
            f"train_loss={train_metrics['loss']:.4f} "
            f"val_loss={val_metrics['loss']:.4f} "
            f"val_method={val_metrics['method_loss']:.4f} "
            f"val_raw={val_metrics['raw_loss']:.4f} "
            f"val_adtv={val_metrics['adtv_loss']:.4f} "
            f"val_raw_count={val_metrics.get('raw_count_accuracy_top1', float('nan')):.4f} "
            f"val_adtv_count={val_metrics.get('adtv_count_accuracy_top1', float('nan')):.4f} "
            f"route_eval={'yes' if do_route_eval else 'no'} "
            f"route_hit@3={val_metrics.get('route_hit_top3', float('nan')):.4f} "
            f"route_exact@1={val_metrics.get('route_exact_match_top1', float('nan')):.4f}"
        )

        if do_route_eval:
            current_checkpoint_score = _checkpoint_metric_tuple(val_metrics)
            improved = best_checkpoint_score is None or current_checkpoint_score > best_checkpoint_score
            if improved:
                best_checkpoint_score = current_checkpoint_score
                best_val_loss = val_metrics["loss"]
                best_epoch = epoch
                wait = 0
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "config": cfg.__dict__,
                        "epoch": epoch,
                        "best_val_loss": best_val_loss,
                        "best_checkpoint_score": {
                            "route_hit_top3": current_checkpoint_score[0],
                            "route_exact_match_top1": current_checkpoint_score[1],
                            "raw_set_f1_top1": current_checkpoint_score[2],
                            "adtv_set_f1_top1": current_checkpoint_score[3],
                            "raw_count_accuracy_top1": current_checkpoint_score[4],
                            "adtv_count_accuracy_top1": current_checkpoint_score[5],
                            "method_accuracy_top1": current_checkpoint_score[6],
                        },
                    },
                    best_ckpt_path,
                )
            else:
                wait += 1
                if wait >= patience:
                    print(f"[early-stop] no route-metric improvement for {patience} route-eval checkpoints")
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
                "best_checkpoint_score": None if best_checkpoint_score is None else {
                    "route_hit_top3": best_checkpoint_score[0],
                    "route_exact_match_top1": best_checkpoint_score[1],
                    "raw_set_f1_top1": best_checkpoint_score[2],
                    "adtv_set_f1_top1": best_checkpoint_score[3],
                    "raw_count_accuracy_top1": best_checkpoint_score[4],
                    "adtv_count_accuracy_top1": best_checkpoint_score[5],
                    "method_accuracy_top1": best_checkpoint_score[6],
                },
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
        "best_checkpoint_score": None if best_checkpoint_score is None else {
            "route_hit_top3": best_checkpoint_score[0],
            "route_exact_match_top1": best_checkpoint_score[1],
            "raw_set_f1_top1": best_checkpoint_score[2],
            "adtv_set_f1_top1": best_checkpoint_score[3],
            "raw_count_accuracy_top1": best_checkpoint_score[4],
            "adtv_count_accuracy_top1": best_checkpoint_score[5],
            "method_accuracy_top1": best_checkpoint_score[6],
        },
        "best_ckpt": str(best_ckpt_path),
        "last_ckpt": str(last_ckpt_path),
        "report_path": str(report_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="v3.0.2 Transformer training with route-aligned candidate scoring")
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
    parser.add_argument("--run-name", type=str, default="v3.0.2")
    parser.add_argument("--method-loss-weight", type=float, default=0.5)
    parser.add_argument("--raw-loss-weight", type=float, default=3.0)
    parser.add_argument("--adtv-loss-weight", type=float, default=5.0)
    parser.add_argument("--temp-loss-weight", type=float, default=0.25)
    parser.add_argument("--duration-loss-weight", type=float, default=0.1)
    parser.add_argument("--quantity-loss-weight", type=float, default=0.0005)
    parser.add_argument("--count-loss-weight", type=float, default=0.5)
    parser.add_argument("--high-score-threshold", type=float, default=0.5)
    parser.add_argument("--high-score-temperature", type=float, default=0.15)
    parser.add_argument("--unlabeled-weight-min", type=float, default=0.05)
    parser.add_argument("--unlabeled-weight-max", type=float, default=0.35)
    parser.add_argument("--unlabeled-gamma", type=float, default=2.0)
    parser.add_argument("--reliable-negative-weight", type=float, default=1.0)
    parser.add_argument("--empty-unlabeled-weight", type=float, default=0.15)
    parser.add_argument("--raw-pos-loss-weight", type=float, default=1.0)
    parser.add_argument("--raw-rel-loss-weight", type=float, default=0.5)
    parser.add_argument("--raw-unlabeled-loss-weight", type=float, default=0.2)
    parser.add_argument("--adtv-pos-loss-weight", type=float, default=2.0)
    parser.add_argument("--adtv-rel-loss-weight", type=float, default=0.0)
    parser.add_argument("--adtv-unlabeled-loss-weight", type=float, default=0.1)
    parser.add_argument("--route-beam-size", type=int, default=20)
    parser.add_argument("--route-num-return-sequences", type=int, default=3)
    parser.add_argument("--route-max-adtv-count", type=int, default=4)
    parser.add_argument("--route-count-penalty-lambda", type=float, default=0.15)
    parser.add_argument("--route-eval-interval", type=int, default=5)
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
        count_loss_weight=float(args.count_loss_weight),
        high_score_threshold=float(args.high_score_threshold),
        high_score_temperature=float(args.high_score_temperature),
        unlabeled_weight_min=float(args.unlabeled_weight_min),
        unlabeled_weight_max=float(args.unlabeled_weight_max),
        unlabeled_gamma=float(args.unlabeled_gamma),
        reliable_negative_weight=float(args.reliable_negative_weight),
        empty_unlabeled_weight=float(args.empty_unlabeled_weight),
        raw_pos_loss_weight=float(args.raw_pos_loss_weight),
        raw_rel_loss_weight=float(args.raw_rel_loss_weight),
        raw_unlabeled_loss_weight=float(args.raw_unlabeled_loss_weight),
        adtv_pos_loss_weight=float(args.adtv_pos_loss_weight),
        adtv_rel_loss_weight=float(args.adtv_rel_loss_weight),
        adtv_unlabeled_loss_weight=float(args.adtv_unlabeled_loss_weight),
        route_beam_size=int(args.route_beam_size),
        route_num_return_sequences=int(args.route_num_return_sequences),
        route_max_adtv_count=int(args.route_max_adtv_count),
        route_count_penalty_lambda=float(args.route_count_penalty_lambda),
        route_eval_interval=int(args.route_eval_interval),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
