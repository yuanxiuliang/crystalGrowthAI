"""
train.py（v1）

最小可行训练脚本：
- 从 preprocess 生成的 features/*.pkl 构建 Dataset / DataLoader
- 根据数据统计自动配置 ModelConfig（additive 类别数、raw_table 大小）
- 使用 CrystalGrowthMultiHeadNet + compute_losses 训练多头模型
- 将训练好的权重保存到 项目根目录下的 models/ 目录
"""

import argparse
import json
import math
import os
from collections import Counter
from typing import Dict, List, Tuple

import joblib
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.data import Subset

# 本脚本位于 src/ 目录下
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(THIS_DIR)

# 本脚本与 dataset/network 位于同一目录，直接按模块名导入即可
from dataset import CrystalGrowthDataset, collate_crystal_growth_batch
from network import ModelConfig, CrystalGrowthMultiHeadNet, compute_losses
from preprocess import run_preprocess

LOSS_NAMES = ["total", "method", "additive_present", "additive_cls", "thermal", "raw"]


def _try_import_pyplot(live_window: bool):
    """
    延迟导入 matplotlib，避免在无图形依赖环境下直接失败。
    - live_window=True: 优先尝试交互式后端，弹出实时窗口。
    - live_window=False: 使用 Agg 后端，仅写文件。
    返回: (plt_module | None, is_live_backend)
    """
    try:
        # 某些环境默认 ~/.matplotlib 不可写，显式指定到项目内可写目录。
        mpl_dir = os.path.join(ROOT_DIR, ".mplconfig")
        os.makedirs(mpl_dir, exist_ok=True)
        os.environ.setdefault("MPLCONFIGDIR", mpl_dir)
        import matplotlib

        is_live_backend = False
        if live_window:
            # 交互式后端优先级：Tk -> Qt -> macOS -> GTK -> Wx
            candidate_backends = ["TkAgg", "QtAgg", "MacOSX", "Gtk3Agg", "WxAgg"]
            selected = None
            for backend in candidate_backends:
                try:
                    matplotlib.use(backend, force=True)
                    selected = backend
                    break
                except Exception:
                    continue
            if selected is None:
                matplotlib.use("Agg", force=True)
            else:
                is_live_backend = True
        else:
            matplotlib.use("Agg", force=True)

        import matplotlib.pyplot as plt
        if is_live_backend:
            plt.ion()
        return plt, is_live_backend
    except Exception:
        return None, False


def _save_loss_history(
    history: Dict[str, Dict[str, List[float]]],
    save_path: str,
) -> None:
    n_epochs = len(history.get("train", {}).get("total", []))
    payload = {
        "epochs": list(range(1, n_epochs + 1)),
        "train": history.get("train", {}),
        "val": history.get("val", {}),
    }
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _subplot_shape(n_panels: int) -> Tuple[int, int]:
    if n_panels <= 2:
        return 1, n_panels
    if n_panels <= 4:
        return 2, 2
    n_cols = 3
    n_rows = int(math.ceil(n_panels / n_cols))
    return n_rows, n_cols


def _plot_train_val_losses(
    history: Dict[str, Dict[str, List[float]]],
    save_path: str,
    *,
    title: str,
    loss_names: List[str],
) -> None:
    train_hist = history.get("train", {})
    val_hist = history.get("val", {})
    epochs = list(range(1, len(train_hist.get("total", [])) + 1))
    if not epochs:
        return

    # 使用 Agg canvas 直接导出，避免交互式后端截图尺寸异常。
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: WPS433

    rows, cols = _subplot_shape(len(loss_names))
    fig = Figure(figsize=(cols * 4.2, rows * 3.3))
    FigureCanvasAgg(fig)
    axes = []
    for i, loss_name in enumerate(loss_names, start=1):
        ax = fig.add_subplot(rows, cols, i)
        axes.append(ax)
        train_vals = train_hist.get(loss_name, [])
        val_vals = val_hist.get(loss_name, [])
        ax.plot(epochs, train_vals, marker="o", linewidth=1.5, label="Train")
        if len(val_vals) == len(epochs):
            ax.plot(epochs, val_vals, marker="o", linewidth=1.5, label="Val")
        ax.set_title(loss_name)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend()

    # 隐藏多余子图位
    total_slots = rows * cols
    for i in range(len(loss_names) + 1, total_slots + 1):
        ax_extra = fig.add_subplot(rows, cols, i)
        ax_extra.axis("off")

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)


def _init_live_loss_figure(
    *,
    plt_module,
    title: str,
    loss_names: List[str],
):
    """
    初始化实时 loss 窗口，并返回可复用的绘图句柄。
    """
    rows, cols = _subplot_shape(len(loss_names))
    fig, axes = plt_module.subplots(rows, cols, figsize=(cols * 4.2, rows * 3.3), squeeze=False)
    axes_flat = axes.flatten().tolist()
    loss_axes: Dict[str, object] = {}

    for i, loss_name in enumerate(loss_names):
        ax = axes_flat[i]
        train_line, = ax.plot([], [], marker="o", linewidth=1.5, label="Train")
        val_line, = ax.plot([], [], marker="o", linewidth=1.5, label="Val")
        ax.set_title(loss_name)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend()
        loss_axes[loss_name] = {
            "ax": ax,
            "train_line": train_line,
            "val_line": val_line,
        }

    for ax in axes_flat[len(loss_names):]:
        ax.axis("off")

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    plt_module.show(block=False)
    plt_module.pause(0.001)
    return {
        "fig": fig,
        "loss_axes": loss_axes,
    }


def _update_live_loss_figure(
    *,
    history: Dict[str, Dict[str, List[float]]],
    loss_names: List[str],
    state: Dict[str, object],
    plt_module,
) -> None:
    """
    更新实时 loss 窗口中的曲线。
    """
    train_hist = history.get("train", {})
    val_hist = history.get("val", {})
    epochs = list(range(1, len(train_hist.get("total", [])) + 1))
    if not epochs:
        return

    loss_axes = state["loss_axes"]
    fig = state["fig"]

    for loss_name in loss_names:
        axes_state = loss_axes.get(loss_name)
        if axes_state is None:
            continue
        ax = axes_state["ax"]
        train_line = axes_state["train_line"]
        val_line = axes_state["val_line"]
        train_vals = train_hist.get(loss_name, [])
        val_vals = val_hist.get(loss_name, [])
        train_line.set_data(epochs, train_vals)
        if len(val_vals) == len(epochs):
            val_line.set_data(epochs, val_vals)
        else:
            val_line.set_data([], [])
        ax.relim()
        ax.autoscale_view()

    fig.canvas.draw_idle()
    fig.canvas.flush_events()
    plt_module.pause(0.001)


def build_stratified_train_val_indices(
    y_method: np.ndarray,
    *,
    val_ratio: float,
    seed: int,
) -> Tuple[List[int], List[int]]:
    """
    按 method 标签做分层切分，返回 train/val 索引。

    说明：
    - 这里基于样本级 stratified split，确保 Flux/CVT 比例在 train/val 中近似一致。
    - 不依赖 sklearn，避免额外依赖与版本差异。
    """
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0,1), got {val_ratio}")

    rng = np.random.default_rng(seed)
    all_indices = np.arange(len(y_method), dtype=np.int64)
    train_idx: List[int] = []
    val_idx: List[int] = []

    class_labels = sorted(int(x) for x in np.unique(y_method))
    for c in class_labels:
        cls_idx = all_indices[y_method == c]
        if cls_idx.size == 0:
            continue
        rng.shuffle(cls_idx)

        # 每个类至少留 1 个样本在 val（当该类样本数 >= 2）
        n_val = int(round(float(cls_idx.size) * float(val_ratio)))
        if cls_idx.size >= 2:
            n_val = max(1, min(cls_idx.size - 1, n_val))
        else:
            n_val = 0

        val_idx.extend(cls_idx[:n_val].tolist())
        train_idx.extend(cls_idx[n_val:].tolist())

    # 打乱以避免类别块顺序
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)

    if len(train_idx) == 0 or len(val_idx) == 0:
        raise RuntimeError(
            f"invalid split: train={len(train_idx)}, val={len(val_idx)}, "
            f"n={len(y_method)}, val_ratio={val_ratio}"
        )
    return train_idx, val_idx


def _count_by_method(y_method: np.ndarray, idx: List[int]) -> Dict[str, int]:
    """统计 method 分布（0->Flux, 1->CVT, 其他->Unknown）。"""
    counter = Counter(int(y_method[i]) for i in idx)
    return {
        "Flux": int(counter.get(0, 0)),
        "CVT": int(counter.get(1, 0)),
        "Unknown": int(sum(v for k, v in counter.items() if k not in (0, 1))),
    }


def evaluate_epoch(
    model: CrystalGrowthMultiHeadNet,
    dl: DataLoader,
    *,
    device: str,
) -> Dict[str, float]:
    """
    在验证集上评估各头 loss，返回平均 loss 字典（含 total）。
    """
    model.eval()
    agg: Dict[str, float] = {}
    n_steps = 0
    with torch.no_grad():
        for batch in dl:
            n_steps += 1
            x = batch["x"].to(device)
            raw_candidates_idx = batch["raw_candidates_idx"].to(device)
            raw_mask = batch["raw_mask"].to(device)

            y = {k: v.to(device) for k, v in batch["y"].items()}
            raw_labels = batch["raw_labels"].to(device)

            outputs = model(x, raw_candidates_idx, raw_mask)
            losses = compute_losses(
                outputs,
                {"y": y, "raw_labels": raw_labels, "raw_mask": raw_mask},
            )
            for name, val in losses.items():
                agg[name] = agg.get(name, 0.0) + float(val.detach())

    if n_steps == 0:
        return {}
    return {name: total / float(n_steps) for name, total in agg.items()}


def build_model_config(
    features_path: str,
    raw_table_path: str,
    hidden_dim: int = 256,
    dropout: float = 0.1,
) -> ModelConfig:
    """
    根据特征文件和原料库自动推断模型配置：
    - n_additive: additive_label 最大值 + 1
    - n_raw_table: raw_table.json 中原料个数
    """
    df = joblib.load(features_path)
    if "additive_label" not in df.columns:
        raise ValueError("features file missing 'additive_label' column")
    n_additive = int(np.max(df["additive_label"])) + 1

    if not os.path.exists(raw_table_path):
        raise FileNotFoundError(f"raw table not found: {raw_table_path}")
    with open(raw_table_path, "r", encoding="utf-8") as f:
        raw_table = json.load(f)
    if not isinstance(raw_table, list):
        raise ValueError("raw_table.json must be a JSON list")
    n_raw_table = len(raw_table)

    return ModelConfig(
        in_dim=132,
        hidden_dim=hidden_dim,
        dropout=dropout,
        n_additive=n_additive,
        n_raw_table=n_raw_table,
    )


def train(
    features_path: str,
    jsonl_path: str,
    raw_table_path: str,
    batch_size: int = 32,
    epochs: int = 5,
    lr: float = 1e-3,
    device: str = "auto",
    hidden_dim: int = 256,
    dropout: float = 0.1,
    val_ratio: float = 0.15,
    split_seed: int = 42,
    live_plot: bool = True,
    out_dir: str = "models",
    run_name: str = "dummy_v1",
) -> None:
    """
    最小多头训练循环。

    逻辑顺序（完整闭环）：
    1. DataLoader: 从 CrystalGrowthDataset 逐 batch 取出 (x, y, raw_candidates_idx/raw_labels/raw_mask)
    2. Network:    调用 CrystalGrowthMultiHeadNet.forward 得到各个头的预测 outputs
    3. Loss:       调用 compute_losses(outputs, batch) 计算多头损失（含 raw selection head）
    4. Optimizer:  对 total loss 反向传播并更新网络参数
    5. Save:       训练结束后将模型权重 + 配置保存到 models/ 目录
    """
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[train] Using device: {device}")

    if not os.path.exists(features_path):
        raise FileNotFoundError(f"features file not found: {features_path}")
    if not os.path.exists(jsonl_path):
        raise FileNotFoundError(f"jsonl file not found: {jsonl_path}")
    if not os.path.exists(raw_table_path):
        raise FileNotFoundError(f"raw table not found: {raw_table_path}")

    cfg = build_model_config(
        features_path=features_path,
        raw_table_path=raw_table_path,
        hidden_dim=hidden_dim,
        dropout=dropout,
    )
    print(f"[train] ModelConfig: {cfg}")

    model = CrystalGrowthMultiHeadNet(cfg).to(device)

    ds = CrystalGrowthDataset(
        pkl_path=features_path,
        jsonl_path=jsonl_path,
        raw_table_path=raw_table_path,
    )
    train_idx, val_idx = build_stratified_train_val_indices(
        ds.y_method,
        val_ratio=val_ratio,
        seed=split_seed,
    )
    train_ds = Subset(ds, train_idx)
    val_ds = Subset(ds, val_idx)

    train_dl = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_crystal_growth_batch,
    )
    val_dl = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_crystal_growth_batch,
    )

    train_dist = _count_by_method(ds.y_method, train_idx)
    val_dist = _count_by_method(ds.y_method, val_idx)
    print(
        "[split] "
        f"train={len(train_idx)} val={len(val_idx)} "
        f"(val_ratio={val_ratio:.2f}, seed={split_seed})"
    )
    print(f"[split] train_method_dist={train_dist}")
    print(f"[split] val_method_dist={val_dist}")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # out_dir 总是相对项目根目录 ROOT_DIR 来解析
    if not os.path.isabs(out_dir):
        out_dir = os.path.join(ROOT_DIR, out_dir)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{run_name}.pth")
    best_out_path = os.path.join(out_dir, f"{run_name}.best.pth")

    best_val_total = float("inf")
    best_state = None
    history: Dict[str, Dict[str, List[float]]] = {
        "train": {name: [] for name in LOSS_NAMES},
        "val": {name: [] for name in LOSS_NAMES},
    }
    history_json_path = os.path.join(out_dir, f"{run_name}.loss_history.json")
    loss_plot_path = os.path.join(out_dir, f"{run_name}.loss_curve.png")
    plt_module, is_live_backend = _try_import_pyplot(live_plot)
    live_plot_state = None
    if plt_module is None:
        print("[plot] matplotlib not available, skip Train/Val loss curve plotting.")
    else:
        print(f"[plot] loss curve will be updated each epoch: {loss_plot_path}")
        if live_plot and is_live_backend:
            try:
                live_plot_state = _init_live_loss_figure(
                    plt_module=plt_module,
                    title=f"{run_name}: Train/Val Loss Curves",
                    loss_names=LOSS_NAMES,
                )
                print("[plot] live plot window opened (real-time update enabled).")
            except Exception as exc:
                print(f"[plot] failed to open live plot window, fallback to file-only mode: {exc}")
                live_plot_state = None
        elif live_plot and not is_live_backend:
            print("[plot] interactive backend unavailable; fallback to file-only curve.")

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_losses: Dict[str, float] = {}
        n_steps = 0

        for batch in train_dl:
            n_steps += 1

            # 1) 从 DataLoader 取出一个 batch 并移动到设备
            x = batch["x"].to(device)
            raw_candidates_idx = batch["raw_candidates_idx"].to(device)
            raw_mask = batch["raw_mask"].to(device)

            y = {k: v.to(device) for k, v in batch["y"].items()}
            raw_labels = batch["raw_labels"].to(device)

            # 2) 前向：Network
            outputs = model(x, raw_candidates_idx, raw_mask)

            # 3) 损失：Loss（多头 + raw selection head）
            losses = compute_losses(
                outputs,
                {"y": y, "raw_labels": raw_labels, "raw_mask": raw_mask},
            )

            loss_total = losses["total"]

            # 4) 反向传播 + 参数更新：Optimizer
            optimizer.zero_grad(set_to_none=True)
            loss_total.backward()
            optimizer.step()

            # 累积各头 loss，便于 epoch 结束时打印平均
            for name, val in losses.items():
                epoch_losses[name] = epoch_losses.get(name, 0.0) + float(val.detach())

        # 打印本 epoch 平均 loss
        train_avg = {
            name: total_val / max(n_steps, 1)
            for name, total_val in epoch_losses.items()
        }
        print(f"[epoch {epoch}] steps={n_steps}")
        for name, avg_val in train_avg.items():
            print(f"  {name}: {avg_val:.4f}")

        # 验证集 loss
        val_losses = evaluate_epoch(model, val_dl, device=device)
        for loss_name in LOSS_NAMES:
            history["train"][loss_name].append(float(train_avg.get(loss_name, float("nan"))))
            history["val"][loss_name].append(float(val_losses.get(loss_name, float("nan"))))
        _save_loss_history(history, history_json_path)
        if plt_module is not None:
            if live_plot_state is not None:
                _update_live_loss_figure(
                    history=history,
                    loss_names=LOSS_NAMES,
                    state=live_plot_state,
                    plt_module=plt_module,
                )
            # 每个 epoch 同步导出当前曲线快照到文件。
            _plot_train_val_losses(
                history,
                loss_plot_path,
                title=f"{run_name}: Train/Val Loss Curves",
                loss_names=LOSS_NAMES,
            )

        if val_losses:
            print(f"[val {epoch}]")
            for name, val in val_losses.items():
                print(f"  {name}: {val:.4f}")
            val_total = float(val_losses.get("total", float("inf")))
            if val_total < best_val_total:
                best_val_total = val_total
                best_state = {
                    "model_state": model.state_dict(),
                    "config": cfg.__dict__,
                    "best_val_total": best_val_total,
                    "best_epoch": epoch,
                    "split": {
                        "val_ratio": float(val_ratio),
                        "split_seed": int(split_seed),
                        "n_train": int(len(train_idx)),
                        "n_val": int(len(val_idx)),
                    },
                }
                torch.save(best_state, best_out_path)
                print(
                    f"[checkpoint] new best val_total={best_val_total:.4f} "
                    f"at epoch {epoch}, saved to {best_out_path}"
                )

    # 5) 保存模型权重和配置：Save
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": cfg.__dict__,
            "split": {
                "val_ratio": float(val_ratio),
                "split_seed": int(split_seed),
                "n_train": int(len(train_idx)),
                "n_val": int(len(val_idx)),
            },
            "best_val_total": float(best_val_total),
        },
        out_path,
    )
    print(f"[train] Saved model to {out_path}")
    if best_state is not None:
        print(f"[train] Best-val checkpoint: {best_out_path} (val_total={best_val_total:.4f})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train crystal growth multi-head model (v1)")
    parser.add_argument(
        "--features",
        type=str,
        default="features/raw_features.pkl",
        help="Path to features .pkl generated by preprocess.py",
    )
    parser.add_argument(
        "--jsonl",
        type=str,
        default="data/rawData/merged_completed_all.cleaned.keep.jsonl",
        help="Path to source jsonl (for reactants/formula)",
    )
    parser.add_argument(
        "--raw-table",
        type=str,
        default="lib/rawLib/raw_table.json",
        help="Path to global raw_table.json",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument(
        "--no-live-plot",
        action="store_true",
        help="Disable popup live plot window; only save loss curve image file.",
    )
    parser.add_argument("--out-dir", type=str, default="models")
    parser.add_argument("--run-name", type=str, default="rawdata_v1")
    parser.add_argument(
        "--skip-preprocess",
        action="store_true",
        help="Skip preprocess stage and use existing --features/--jsonl directly.",
    )
    parser.add_argument(
        "--preprocess-mode",
        type=str,
        default="raw",
        choices=["raw", "dummy"],
        help="Preprocess mode when preprocess stage is enabled.",
    )
    parser.add_argument(
        "--preprocess-input",
        type=str,
        default="",
        help="Optional input jsonl override for preprocess stage.",
    )

    args = parser.parse_args()

    if not args.skip_preprocess:
        prep_info = run_preprocess(
            mode=args.preprocess_mode,
            input_path=(args.preprocess_input or None),
            output_path=args.features,
            clean_keep_path=args.jsonl,
        )
        if prep_info is None:
            raise RuntimeError("preprocess stage failed: input file not found or invalid.")
        print(
            "[pipeline] preprocess done: "
            f"input={prep_info['input_path']}, "
            f"keep={prep_info['clean_keep_path']}, "
            f"features={prep_info['features_path']}, "
            f"rows={prep_info['n_clean']}/{prep_info['n_input']}"
        )

    train(
        features_path=args.features,
        jsonl_path=args.jsonl,
        raw_table_path=args.raw_table,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        device=args.device,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        val_ratio=float(args.val_ratio),
        split_seed=int(args.split_seed),
        live_plot=(not args.no_live_plot),
        out_dir=args.out_dir,
        run_name=args.run_name,
    )


if __name__ == "__main__":
    main()
