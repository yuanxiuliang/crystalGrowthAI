from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt


THIS_DIR = Path(__file__).resolve().parent
V2_ROOT = THIS_DIR.parent
REPORTS_DIR = V2_ROOT / "reports"

MM_PER_INCH = 25.4
FIG_WIDTH_MM = 100.0
FIG_HEIGHT_MM = 75.0


def _load_history(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    history = payload.get("history")
    if not isinstance(history, dict):
        raise ValueError(f"missing history object in {path}")
    for key in ("train_loss", "val_loss", "val_ppl"):
        values = history.get(key)
        if not isinstance(values, list) or not values:
            raise ValueError(f"missing non-empty history.{key} in {path}")
    lengths = {len(history[key]) for key in ("train_loss", "val_loss", "val_ppl")}
    if len(lengths) != 1:
        raise ValueError(f"history series lengths do not match in {path}: {sorted(lengths)}")
    return payload


def _as_float_list(values: Sequence[Any], *, key: str) -> list[float]:
    out: list[float] = []
    for idx, value in enumerate(values, start=1):
        try:
            out.append(float(value))
        except Exception as exc:
            raise ValueError(f"history.{key}[{idx}] is not numeric: {value!r}") from exc
    return out


def plot_training_history(history_path: Path, output_path: Path, *, dpi: int = 300) -> None:
    payload = _load_history(history_path)
    history = payload["history"]
    train_loss = _as_float_list(history["train_loss"], key="train_loss")
    val_loss = _as_float_list(history["val_loss"], key="val_loss")
    val_ppl = _as_float_list(history["val_ppl"], key="val_ppl")
    epochs = list(range(1, len(train_loss) + 1))

    width_in = FIG_WIDTH_MM / MM_PER_INCH
    height_in = FIG_HEIGHT_MM / MM_PER_INCH

    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "figure.titlesize": 10,
            "lines.linewidth": 1.2,
            "axes.linewidth": 0.8,
            "savefig.dpi": dpi,
        }
    )

    fig, ax_loss = plt.subplots(figsize=(width_in, height_in), constrained_layout=True)
    ax_ppl = ax_loss.twinx()

    train_line = ax_loss.plot(
        epochs,
        train_loss,
        color="#1f77b4",
        label="train loss (smoothed)",
    )[0]
    val_line = ax_loss.plot(
        epochs,
        val_loss,
        color="#d62728",
        label="val loss",
    )[0]
    ppl_line = ax_ppl.plot(
        epochs,
        val_ppl,
        color="#2ca02c",
        linestyle="--",
        label="val ppl",
    )[0]

    best_epoch = payload.get("best_epoch")
    if isinstance(best_epoch, int) and 1 <= best_epoch <= len(epochs):
        ax_loss.axvline(best_epoch, color="#6b6b6b", linewidth=0.8, linestyle=":")

    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_ppl.set_ylabel("Val PPL")
    ax_loss.set_title("Training History")
    ax_loss.set_xlim(1, len(epochs))
    ax_loss.set_ylim(0, 4)
    ax_ppl.set_ylim(0, 4)
    ax_loss.grid(True, axis="y", color="#d9d9d9", linewidth=0.6)
    lines = [train_line, val_line, ppl_line]
    ax_loss.legend(
        lines,
        [line.get_label() for line in lines],
        loc="upper right",
        frameon=False,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot train loss, validation loss, and validation perplexity from a train_history JSON."
    )
    parser.add_argument(
        "--history",
        type=Path,
        default=REPORTS_DIR / "v2.0.0_run1.train_history.json",
        help="Path to reports/*.train_history.json.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPORTS_DIR / "v2.0.0_run1.loss_curves.png",
        help="Output figure path. The extension controls the file type.",
    )
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    plot_training_history(args.history, args.output, dpi=int(args.dpi))
    print(f"saved figure: {args.output}")


if __name__ == "__main__":
    main()
