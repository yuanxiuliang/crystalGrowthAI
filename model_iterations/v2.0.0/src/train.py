from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import RouteSeqDataset, collate_route_batch
from library import FEATURES_DIR, MODELS_DIR, REPORTS_DIR, ensure_v2_dirs, load_json
from network import ModelConfig, RouteTransformer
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
    pad_id: int,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    vocab = logits.size(-1)
    return F.cross_entropy(
        logits.reshape(-1, vocab),
        targets.reshape(-1),
        ignore_index=pad_id,
        label_smoothing=label_smoothing,
    )


def run_epoch(
    model: RouteTransformer,
    loader: DataLoader,
    *,
    optimizer: torch.optim.Optimizer | None,
    device: str,
    pad_id: int,
    label_smoothing: float,
) -> float:
    train_mode = optimizer is not None
    model.train(mode=train_mode)
    total_loss = 0.0
    total_steps = 0
    torch.set_grad_enabled(train_mode)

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
        loss = masked_cross_entropy(
            logits,
            tgt_out_ids,
            pad_id=pad_id,
            label_smoothing=label_smoothing if train_mode else 0.0,
        )

        if train_mode:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        total_loss += float(loss.detach())
        total_steps += 1

    return total_loss / max(total_steps, 1)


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
    patience: int,
    run_name: str,
) -> Dict[str, float]:
    ensure_v2_dirs()
    input_vocab = load_json(Path(input_vocab_path))
    output_vocab = load_json(Path(output_vocab_path))
    pad_id = int(output_vocab["[PAD]"])
    _, _, train_dl, val_dl = build_dataloaders(
        train_jsonl=train_jsonl,
        val_jsonl=val_jsonl,
        input_vocab_path=input_vocab_path,
        output_vocab_path=output_vocab_path,
        batch_size=batch_size,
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
    history = {"train_loss": [], "val_loss": [], "val_ppl": []}
    best_ckpt_path = MODELS_DIR / f"{run_name}.best.pth"
    last_ckpt_path = MODELS_DIR / f"{run_name}.last.pth"

    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(
            model,
            train_dl,
            optimizer=optimizer,
            device=device,
            pad_id=pad_id,
            label_smoothing=label_smoothing,
        )
        with torch.no_grad():
            val_loss = run_epoch(
                model,
                val_dl,
                optimizer=None,
                device=device,
                pad_id=pad_id,
                label_smoothing=label_smoothing,
            )
        val_ppl = math.exp(min(val_loss, 50.0))
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_ppl"].append(val_ppl)

        print(
            f"[epoch {epoch}] train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} val_ppl={val_ppl:.4f}"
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
    parser.add_argument("--train-jsonl", type=str, default="model_iterations/v2.0.0/data/splits/train.tokenized.jsonl")
    parser.add_argument("--val-jsonl", type=str, default="model_iterations/v2.0.0/data/splits/val.tokenized.jsonl")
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
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", type=str, default="v2.0.0")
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
        patience=int(args.patience),
        run_name=str(args.run_name),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
