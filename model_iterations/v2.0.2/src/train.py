from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import RouteSeqDataset, collate_route_batch
from library import ELEMENT_LAYOUT_PATH, FEATURES_DIR, MODELS_DIR, REPORTS_DIR, ensure_v2_dirs, load_json
from network import ModelConfig, RouteTransformer
from preprocess import run_preprocess


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def masked_cross_entropy_stats(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    select_mask: torch.Tensor,
    label_smoothing: float = 0.0,
) -> Tuple[torch.Tensor, int]:
    if select_mask.dtype != torch.bool:
        raise ValueError("select_mask must be bool")
    if select_mask.numel() != targets.numel():
        raise ValueError("select_mask and targets must have same number of elements")
    if not torch.any(select_mask):
        return logits.new_zeros(()), 0
    selected_logits = logits[select_mask]
    selected_targets = targets[select_mask]
    loss_sum = F.cross_entropy(
        selected_logits,
        selected_targets,
        label_smoothing=label_smoothing,
        reduction="sum",
    )
    return loss_sum, int(selected_targets.numel())


def build_soft_loss_assets(
    *,
    output_vocab: Dict[str, int],
    device: str,
    lambda_y: float,
    tau: float,
    alpha: float,
) -> Dict[str, torch.Tensor]:
    layout_payload = load_json(ELEMENT_LAYOUT_PATH)
    records = layout_payload.get("records", [])
    if not isinstance(records, list) or len(records) != 118:
        raise ValueError(f"invalid element_layout records in {ELEMENT_LAYOUT_PATH}")
    records = sorted(records, key=lambda item: int(item["element_id"]))
    element_symbols = [str(item["symbol"]) for item in records]
    missing = [symbol for symbol in element_symbols if symbol not in output_vocab]
    if missing:
        raise ValueError(f"missing element symbols in output vocab: {missing[:10]}")

    element_token_ids = torch.tensor(
        [int(output_vocab[symbol]) for symbol in element_symbols],
        dtype=torch.long,
        device=device,
    )
    coords = torch.tensor(
        [[float(item["x"]), float(item["y"])] for item in records],
        dtype=torch.float32,
        device=device,
    )
    dx = torch.abs(coords[:, None, 0] - coords[None, :, 0])
    dy = torch.abs(coords[:, None, 1] - coords[None, :, 1])
    dist = dx + float(lambda_y) * dy
    q_soft = torch.softmax(-dist / float(tau), dim=-1)
    eye = torch.eye(len(records), dtype=torch.float32, device=device)
    q_mix = (1.0 - float(alpha)) * eye + float(alpha) * q_soft

    vocab_size = max(int(v) for v in output_vocab.values()) + 1
    element_lookup = torch.zeros(vocab_size, dtype=torch.bool, device=device)
    stoich_lookup = torch.zeros(vocab_size, dtype=torch.bool, device=device)
    element_index_by_vocab_id = torch.full((vocab_size,), -1, dtype=torch.long, device=device)
    for elem_idx, vocab_id in enumerate(element_token_ids.tolist()):
        element_lookup[vocab_id] = True
        element_index_by_vocab_id[vocab_id] = int(elem_idx)
    for token, vocab_id in output_vocab.items():
        if str(token).startswith("STOICH_"):
            stoich_lookup[int(vocab_id)] = True

    return {
        "element_token_ids": element_token_ids,
        "element_lookup": element_lookup,
        "stoich_lookup": stoich_lookup,
        "element_index_by_vocab_id": element_index_by_vocab_id,
        "q_mix": q_mix,
    }


def masked_element_soft_loss_stats(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    select_mask: torch.Tensor,
    element_token_ids: torch.Tensor,
    element_index_by_vocab_id: torch.Tensor,
    q_mix: torch.Tensor,
) -> Tuple[torch.Tensor, int]:
    if not torch.any(select_mask):
        return logits.new_zeros(()), 0
    selected_logits = logits[select_mask]
    selected_targets = targets[select_mask]
    element_indices = element_index_by_vocab_id[selected_targets]
    if torch.any(element_indices < 0):
        raise ValueError("element soft loss received non-element target ids")
    selected_element_logits = selected_logits.index_select(dim=-1, index=element_token_ids)
    log_probs = torch.log_softmax(selected_element_logits, dim=-1)
    target_dist = q_mix.index_select(0, element_indices)
    per_token_loss = -(target_dist * log_probs).sum(dim=-1)
    return per_token_loss.sum(), int(per_token_loss.numel())


def run_epoch(
    model: RouteTransformer,
    loader: DataLoader,
    *,
    optimizer: torch.optim.Optimizer | None,
    device: str,
    output_vocab: Dict[str, int],
    loss_assets: Dict[str, torch.Tensor],
    lambda_stoich: float,
    lambda_elem: float,
    label_smoothing: float,
) -> Dict[str, float]:
    train_mode = optimizer is not None
    model.train(mode=train_mode)
    loss_sums = {
        "nonchem": 0.0,
        "stoich": 0.0,
        "elem": 0.0,
    }
    loss_counts = {
        "nonchem": 0,
        "stoich": 0,
        "elem": 0,
    }
    torch.set_grad_enabled(train_mode)
    pad_id = int(output_vocab["[PAD]"])

    for batch in loader:
        src_ids = batch["src_ids"].to(device)
        tgt_in_ids = batch["tgt_in_ids"].to(device)
        tgt_out_ids = batch["tgt_out_ids"].to(device)
        src_pad_mask = batch["src_pad_mask"].to(device)
        tgt_pad_mask = batch["tgt_pad_mask"].to(device)

        logits = model(
            src_ids,
            tgt_in_ids,
            src_pad_mask=src_pad_mask,
            tgt_pad_mask=tgt_pad_mask,
        )
        target_mask = tgt_out_ids.ne(pad_id)
        element_mask = loss_assets["element_lookup"][tgt_out_ids] & target_mask
        stoich_mask = loss_assets["stoich_lookup"][tgt_out_ids] & target_mask
        nonchem_mask = target_mask & (~element_mask) & (~stoich_mask)

        nonchem_sum, nonchem_count = masked_cross_entropy_stats(
            logits,
            tgt_out_ids,
            select_mask=nonchem_mask,
            label_smoothing=label_smoothing if train_mode else 0.0,
        )
        stoich_sum, stoich_count = masked_cross_entropy_stats(
            logits,
            tgt_out_ids,
            select_mask=stoich_mask,
            label_smoothing=label_smoothing if train_mode else 0.0,
        )
        elem_sum, elem_count = masked_element_soft_loss_stats(
            logits,
            tgt_out_ids,
            select_mask=element_mask,
            element_token_ids=loss_assets["element_token_ids"],
            element_index_by_vocab_id=loss_assets["element_index_by_vocab_id"],
            q_mix=loss_assets["q_mix"],
        )
        nonchem_loss = nonchem_sum / max(nonchem_count, 1)
        stoich_loss = stoich_sum / max(stoich_count, 1)
        elem_loss = elem_sum / max(elem_count, 1)
        loss = nonchem_loss + float(lambda_stoich) * stoich_loss + float(lambda_elem) * elem_loss

        if train_mode:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        loss_sums["nonchem"] += float(nonchem_sum.detach())
        loss_sums["stoich"] += float(stoich_sum.detach())
        loss_sums["elem"] += float(elem_sum.detach())
        loss_counts["nonchem"] += int(nonchem_count)
        loss_counts["stoich"] += int(stoich_count)
        loss_counts["elem"] += int(elem_count)

    nonchem_mean = loss_sums["nonchem"] / max(loss_counts["nonchem"], 1)
    stoich_mean = loss_sums["stoich"] / max(loss_counts["stoich"], 1)
    elem_mean = loss_sums["elem"] / max(loss_counts["elem"], 1)
    total_loss = nonchem_mean + float(lambda_stoich) * stoich_mean + float(lambda_elem) * elem_mean
    return {
        "loss": total_loss,
        "nonchem_loss": nonchem_mean,
        "stoich_loss": stoich_mean,
        "elem_loss": elem_mean,
    }


def build_dataloaders(
    *,
    train_jsonl: str,
    val_jsonl: str,
    input_vocab_path: str,
    output_vocab_path: str,
    batch_size: int,
) -> Tuple[RouteSeqDataset, RouteSeqDataset, DataLoader, DataLoader]:
    train_ds = RouteSeqDataset(train_jsonl, input_vocab_path, output_vocab_path)
    val_ds = RouteSeqDataset(val_jsonl, input_vocab_path, output_vocab_path)
    train_dl = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_route_batch,
    )
    val_dl = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_route_batch,
    )
    return train_ds, val_ds, train_dl, val_dl


def train(
    *,
    train_jsonl: str,
    val_jsonl: str,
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
    label_smoothing: float,
    lambda_stoich: float,
    lambda_elem: float,
    lambda_y: float,
    tau: float,
    alpha: float,
    patience: int,
    run_name: str,
) -> Dict[str, float]:
    ensure_v2_dirs()
    input_vocab = load_json(Path(input_vocab_path))
    output_vocab = load_json(Path(output_vocab_path))
    _, _, train_dl, val_dl = build_dataloaders(
        train_jsonl=train_jsonl,
        val_jsonl=val_jsonl,
        input_vocab_path=input_vocab_path,
        output_vocab_path=output_vocab_path,
        batch_size=batch_size,
    )
    loss_assets = build_soft_loss_assets(
        output_vocab=output_vocab,
        device=device,
        lambda_y=lambda_y,
        tau=tau,
        alpha=alpha,
    )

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

    best_val_loss = float("inf")
    best_epoch = 0
    wait = 0
    history = {
        "train_loss": [],
        "train_nonchem_loss": [],
        "train_stoich_loss": [],
        "train_elem_loss": [],
        "val_loss": [],
        "val_nonchem_loss": [],
        "val_stoich_loss": [],
        "val_elem_loss": [],
    }
    best_ckpt_path = MODELS_DIR / f"{run_name}.best.pth"
    last_ckpt_path = MODELS_DIR / f"{run_name}.last.pth"

    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(
            model,
            train_dl,
            optimizer=optimizer,
            device=device,
            output_vocab=output_vocab,
            loss_assets=loss_assets,
            lambda_stoich=lambda_stoich,
            lambda_elem=lambda_elem,
            label_smoothing=label_smoothing,
        )
        with torch.no_grad():
            val_metrics = run_epoch(
                model,
                val_dl,
                optimizer=None,
                device=device,
                output_vocab=output_vocab,
                loss_assets=loss_assets,
                lambda_stoich=lambda_stoich,
                lambda_elem=lambda_elem,
                label_smoothing=label_smoothing,
            )
        train_loss = float(train_metrics["loss"])
        val_loss = float(val_metrics["loss"])
        history["train_loss"].append(train_loss)
        history["train_nonchem_loss"].append(float(train_metrics["nonchem_loss"]))
        history["train_stoich_loss"].append(float(train_metrics["stoich_loss"]))
        history["train_elem_loss"].append(float(train_metrics["elem_loss"]))
        history["val_loss"].append(val_loss)
        history["val_nonchem_loss"].append(float(val_metrics["nonchem_loss"]))
        history["val_stoich_loss"].append(float(val_metrics["stoich_loss"]))
        history["val_elem_loss"].append(float(val_metrics["elem_loss"]))

        print(
            f"[epoch {epoch}] train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} "
            f"val_nonchem={val_metrics['nonchem_loss']:.4f} "
            f"val_stoich={val_metrics['stoich_loss']:.4f} "
            f"val_elem={val_metrics['elem_loss']:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            wait = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": cfg.__dict__,
                    "epoch": epoch,
                    "best_val_loss": best_val_loss,
                    "loss_hparams": {
                        "lambda_stoich": float(lambda_stoich),
                        "lambda_elem": float(lambda_elem),
                        "lambda_y": float(lambda_y),
                        "tau": float(tau),
                        "alpha": float(alpha),
                    },
                },
                best_ckpt_path,
            )
        else:
            wait += 1
            if wait >= patience:
                print(f"[early-stop] no val_loss improvement for {patience} epochs")
                break

    torch.save(
        {
            "model_state": model.state_dict(),
            "config": cfg.__dict__,
            "epoch": len(history["train_loss"]),
            "best_val_loss": best_val_loss,
            "loss_hparams": {
                "lambda_stoich": float(lambda_stoich),
                "lambda_elem": float(lambda_elem),
                "lambda_y": float(lambda_y),
                "tau": float(tau),
                "alpha": float(alpha),
            },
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
                "loss_hparams": {
                    "lambda_stoich": float(lambda_stoich),
                    "lambda_elem": float(lambda_elem),
                    "lambda_y": float(lambda_y),
                    "tau": float(tau),
                    "alpha": float(alpha),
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
    parser = argparse.ArgumentParser(description="v2 minimal Transformer training")
    parser.add_argument("--input", type=str, default="")
    parser.add_argument("--run-preprocess", action="store_true")
    parser.add_argument("--train-jsonl", type=str, default="model_iterations/v2.0.2/data/splits/train.tokenized.jsonl")
    parser.add_argument("--val-jsonl", type=str, default="model_iterations/v2.0.2/data/splits/val.tokenized.jsonl")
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
    parser.add_argument("--lambda-stoich", type=float, default=1.0)
    parser.add_argument("--lambda-elem", type=float, default=1.0)
    parser.add_argument("--lambda-y", type=float, default=0.6)
    parser.add_argument("--tau", type=float, default=0.7)
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", type=str, default="v2.0.2")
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
        f"supervised_legal={preprocess_info['n_supervised_legal']}"
    )

    default_train_jsonl = parser.get_default("train_jsonl")
    default_val_jsonl = parser.get_default("val_jsonl")
    if args.train_jsonl == default_train_jsonl:
        train_jsonl = Path(preprocess_info["train_path"])
    else:
        train_jsonl = Path(args.train_jsonl)
    if args.val_jsonl == default_val_jsonl:
        val_jsonl = Path(preprocess_info["val_path"])
    else:
        val_jsonl = Path(args.val_jsonl)

    result = train(
        train_jsonl=str(train_jsonl),
        val_jsonl=str(val_jsonl),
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
        label_smoothing=float(args.label_smoothing),
        lambda_stoich=float(args.lambda_stoich),
        lambda_elem=float(args.lambda_elem),
        lambda_y=float(args.lambda_y),
        tau=float(args.tau),
        alpha=float(args.alpha),
        patience=int(args.patience),
        run_name=str(args.run_name),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
