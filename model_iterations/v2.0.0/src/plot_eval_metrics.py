from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt


THIS_DIR = Path(__file__).resolve().parent
V2_ROOT = THIS_DIR.parent
BASELINE_OUTPUT_DIR = V2_ROOT / "baseline evaluation" / "outputs"

DEFAULT_COMPARISON_CSV = BASELINE_OUTPUT_DIR / "baseline_comparison.csv"
DEFAULT_PERCENTAGE_OUTPUT = BASELINE_OUTPUT_DIR / "eval_percentage_comparison.png"
DEFAULT_TEMP_OUTPUT = BASELINE_OUTPUT_DIR / "eval_temp_mae_comparison.png"

MM_PER_INCH = 25.4
FIG_WIDTH_MM = 100.0
FIG_HEIGHT_MM = 75.0

METHOD_ORDER = [
    "frequency_random",
    "element_constrained_frequency_random",
    "formula_retrieval",
    "model_v2.0.0_run1",
]
METHOD_LABELS = {
    "frequency_random": "Freq.\nRand.",
    "element_constrained_frequency_random": "Elem.\nRand.",
    "formula_retrieval": "Retrieval",
    "model_v2.0.0_run1": "Model",
}
METHOD_COLORS = {
    "frequency_random": "#8C8C8C",
    "element_constrained_frequency_random": "#4C78A8",
    "formula_retrieval": "#F58518",
    "model_v2.0.0_run1": "#54A24B",
}

PERCENTAGE_METRICS = [
    ("Method\nAcc.", "method_accuracy_top1"),
    ("Raw\nF1", "raw_set_f1_top1"),
    ("Adtv\nF1", "adtv_set_f1_top1"),
    ("Top-1\nMatch", "route_exact_match_top1"),
    ("Top-3\nHit", "route_hit_top3"),
]
TEMP_METRIC = ("Temp.\nMAE", "temp_mae_top1")


def _read_comparison_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _to_float(row: dict[str, str], key: str, *, default: float | None = None) -> float | None:
    value = row.get(key, "")
    if value is None or value == "":
        return default
    try:
        out = float(value)
    except Exception as exc:
        raise ValueError(f"{key} is not numeric for {row.get('method')}: {value!r}") from exc
    if not math.isfinite(out):
        return default
    return out


def _ordered_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    by_method = {row.get("method", ""): row for row in rows}
    missing = [method for method in METHOD_ORDER if method not in by_method]
    if missing:
        raise ValueError(f"missing methods in comparison csv: {missing}")
    return [by_method[method] for method in METHOD_ORDER]


def _set_style() -> None:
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
            "axes.linewidth": 0.8,
            "savefig.dpi": 300,
        }
    )


def _figure_size() -> tuple[float, float]:
    return FIG_WIDTH_MM / MM_PER_INCH, FIG_HEIGHT_MM / MM_PER_INCH


def plot_percentage_comparison(rows: list[dict[str, str]], output_path: Path, *, dpi: int = 300) -> None:
    ordered = _ordered_rows(rows)
    _set_style()

    fig, ax = plt.subplots(figsize=_figure_size(), constrained_layout=True)

    n_metrics = len(PERCENTAGE_METRICS)
    n_methods = len(ordered)
    group_x = list(range(n_metrics))
    group_width = 0.82
    bar_width = group_width / n_methods
    offsets = [
        -group_width / 2.0 + bar_width / 2.0 + i * bar_width
        for i in range(n_methods)
    ]

    for method_idx, row in enumerate(ordered):
        method = str(row["method"])
        values = [
            float(_to_float(row, metric_key, default=0.0) or 0.0) * 100.0
            for _, metric_key in PERCENTAGE_METRICS
        ]
        yerr = [
            (float(_to_float(row, f"{metric_key}_std", default=0.0) or 0.0) * 100.0)
            for _, metric_key in PERCENTAGE_METRICS
        ]
        xs = [x + offsets[method_idx] for x in group_x]
        bars = ax.bar(
            xs,
            values,
            width=bar_width * 0.92,
            color=METHOD_COLORS[method],
            edgecolor="#333333",
            linewidth=0.35,
            yerr=yerr,
            capsize=1.8,
            error_kw={"elinewidth": 0.65, "capthick": 0.65},
            zorder=3,
        )
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                value + 1.2,
                f"{value:.1f}",
                ha="center",
                va="bottom",
                rotation=90,
                fontsize=8,
            )

    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 108)
    ax.set_xticks(group_x)
    ax.set_xticklabels([label for label, _ in PERCENTAGE_METRICS])
    ax.set_title("Evaluation Baseline Comparison")
    ax.grid(True, axis="y", color="#d9d9d9", linewidth=0.6, zorder=0)
    ax.tick_params(axis="x", length=0)
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=METHOD_COLORS[method], edgecolor="#333333")
        for method in METHOD_ORDER
    ]
    labels = [METHOD_LABELS[method].replace("\n", " ") for method in METHOD_ORDER]
    ax.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=False,
        columnspacing=1.0,
        handlelength=1.0,
        handletextpad=0.4,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def plot_temp_mae_comparison(rows: list[dict[str, str]], output_path: Path, *, dpi: int = 300) -> None:
    ordered = _ordered_rows(rows)
    _set_style()

    fig, ax = plt.subplots(figsize=_figure_size(), constrained_layout=True)
    methods = [str(row["method"]) for row in ordered]
    values = [
        float(_to_float(row, TEMP_METRIC[1], default=0.0) or 0.0)
        for row in ordered
    ]
    yerr = [
        float(_to_float(row, f"{TEMP_METRIC[1]}_std", default=0.0) or 0.0)
        for row in ordered
    ]
    xs = list(range(len(methods)))

    bars = ax.bar(
        xs,
        values,
        width=0.62,
        color=[METHOD_COLORS[method] for method in methods],
        edgecolor="#333333",
        linewidth=0.4,
        yerr=yerr,
        capsize=2.2,
        error_kw={"elinewidth": 0.7, "capthick": 0.7},
        zorder=3,
    )

    y_max = max(values[i] + yerr[i] for i in range(len(values)))
    ax.set_ylim(0, max(160.0, math.ceil(y_max / 50.0) * 50.0 + 35.0))

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            value + ax.get_ylim()[1] * 0.025,
            f"{value:.1f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    ax.set_ylabel("Temperature MAE (deg C)")
    ax.set_xticks(xs)
    ax.set_xticklabels([METHOD_LABELS[method] for method in methods])
    ax.set_title("Temperature Error Comparison")
    ax.grid(True, axis="y", color="#d9d9d9", linewidth=0.6, zorder=0)
    ax.tick_params(axis="x", length=0)
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=METHOD_COLORS[method], edgecolor="#333333")
        for method in methods
    ]
    labels = [METHOD_LABELS[method].replace("\n", " ") for method in methods]
    ax.legend(
        handles,
        labels,
        loc="upper right",
        frameon=False,
        handlelength=1.0,
        handletextpad=0.4,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot baseline-vs-model evaluation metric comparisons."
    )
    parser.add_argument(
        "--comparison-csv",
        type=Path,
        default=DEFAULT_COMPARISON_CSV,
        help="Path to baseline_comparison.csv.",
    )
    parser.add_argument(
        "--percentage-output",
        type=Path,
        default=DEFAULT_PERCENTAGE_OUTPUT,
        help="Output path for percentage-metric grouped bar chart.",
    )
    parser.add_argument(
        "--temp-output",
        type=Path,
        default=DEFAULT_TEMP_OUTPUT,
        help="Output path for temperature MAE bar chart.",
    )
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    rows = _read_comparison_csv(args.comparison_csv)
    plot_percentage_comparison(rows, args.percentage_output, dpi=int(args.dpi))
    plot_temp_mae_comparison(rows, args.temp_output, dpi=int(args.dpi))
    print(f"saved percentage figure: {args.percentage_output}")
    print(f"saved temperature figure: {args.temp_output}")


if __name__ == "__main__":
    main()
