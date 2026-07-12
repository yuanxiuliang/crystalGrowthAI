from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import torch

from library import REPORTS_DIR, read_jsonl
from predict import (
    load_prediction_context,
    predict_routes,
    route_identity_key,
)


def _extract_names(reactants: Sequence[Any]) -> List[str]:
    names: List[str] = []
    for item in reactants:
        if isinstance(item, dict):
            names.append(str(item["name"]))
        else:
            names.append(str(item))
    return sorted(set(names))


def _route_identity_key_from_parts(method: str, raw_reactants: Sequence[Any], adtv_reactants: Sequence[Any]) -> tuple[str, frozenset[str], frozenset[str]]:
    return (
        str(method),
        frozenset(_extract_names(raw_reactants)),
        frozenset(_extract_names(adtv_reactants)),
    )


def _set_precision_recall_f1(pred: Iterable[str], truth: Iterable[str]) -> Dict[str, float]:
    pred_set = set(str(x) for x in pred)
    truth_set = set(str(x) for x in truth)
    tp = len(pred_set & truth_set)
    precision = tp / len(pred_set) if pred_set else 0.0
    recall = tp / len(truth_set) if truth_set else 0.0
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


def _format_progress(done: int, total: int, start_time: float) -> str:
    elapsed = time.time() - start_time
    frac = done / max(total, 1)
    if frac <= 0:
        eta = 0.0
    else:
        eta = elapsed * (1.0 - frac) / frac
    return (
        f"[evaluate] {done}/{total} ({frac * 100:5.1f}%) "
        f"elapsed={int(elapsed // 60):02d}:{int(elapsed % 60):02d} "
        f"eta={int(eta // 60):02d}:{int(eta % 60):02d}"
    )


def evaluate(
    *,
    run_name: str,
    checkpoint: str,
    val_jsonl: str,
    device: str,
    beam_size: int,
    num_return_sequences: int,
    progress_every: int,
) -> Dict[str, Any]:
    context = load_prediction_context(run_name=run_name, checkpoint=checkpoint, device=device)
    val_rows = read_jsonl(Path(val_jsonl))

    n_samples = len(val_rows)
    n_no_prediction = 0
    method_correct = 0
    raw_metrics_top1 = {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    adtv_metrics_top1 = {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    raw_count_correct = 0
    adtv_count_correct = 0
    route_exact_match_top1 = 0
    route_hit_top3 = 0
    valid_unique_routes_top3_total = 0.0
    sample_records: List[Dict[str, Any]] = []

    start = time.time()
    for idx, row in enumerate(val_rows):
        result = predict_routes(
            formula=str(row["formula_std"]),
            beam_size=beam_size,
            num_return_sequences=num_return_sequences,
            context=context,
        )
        routes = result["routes"]
        if not routes:
            n_no_prediction += 1
            continue

        truth_key = _route_identity_key_from_parts(
            str(row["method"]),
            row.get("raw_reactants", []),
            row.get("adtv_reactants", []),
        )
        top1 = routes[0]
        top1_key = route_identity_key(top1)
        top3_keys = [route_identity_key(route) for route in routes[:3]]

        method_correct += int(str(top1["method"]) == str(row["method"]))
        raw_metrics = _set_precision_recall_f1(
            _extract_names(top1["raw_reactants"]),
            _extract_names(row.get("raw_reactants", [])),
        )
        adtv_metrics = _set_precision_recall_f1(
            _extract_names(top1["adtv_reactants"]),
            _extract_names(row.get("adtv_reactants", [])),
        )
        raw_metrics_top1 = {k: raw_metrics_top1[k] + raw_metrics[k] for k in raw_metrics_top1}
        adtv_metrics_top1 = {k: adtv_metrics_top1[k] + adtv_metrics[k] for k in adtv_metrics_top1}
        route_exact_match_top1 += int(top1_key == truth_key)
        route_hit_top3 += int(truth_key in top3_keys)
        valid_unique_routes_top3_total += float(len(routes[:3]))
        raw_count_correct += int(len(_extract_names(top1["raw_reactants"])) == len(_extract_names(row.get("raw_reactants", []))))
        adtv_count_correct += int(len(_extract_names(top1["adtv_reactants"])) == len(_extract_names(row.get("adtv_reactants", []))))

        sample_records.append(
            {
                "sample_id": row.get("sample_id"),
                "formula_std": row.get("formula_std"),
                "truth": {
                    "method": row.get("method"),
                    "raw_reactants": row.get("raw_reactants", []),
                    "adtv_reactants": row.get("adtv_reactants", []),
                },
                "pred_top1": top1,
                "pred_top3": routes[:3],
                "route_exact_match_top1": bool(top1_key == truth_key),
                "route_hit_top3": bool(truth_key in top3_keys),
            }
        )

        done = idx + 1
        if done == 1 or done == n_samples or (progress_every > 0 and done % progress_every == 0):
            print(_format_progress(done, n_samples, start))

    if n_samples:
        method_accuracy_top1 = method_correct / n_samples
        raw_metrics_top1 = {k: v / n_samples for k, v in raw_metrics_top1.items()}
        adtv_metrics_top1 = {k: v / n_samples for k, v in adtv_metrics_top1.items()}
        route_exact_match_top1 = route_exact_match_top1 / n_samples
        route_hit_top3 = route_hit_top3 / n_samples
        valid_unique_routes_top3_mean = valid_unique_routes_top3_total / n_samples
    else:
        method_accuracy_top1 = 0.0
        route_exact_match_top1 = 0.0
        route_hit_top3 = 0.0
        valid_unique_routes_top3_mean = 0.0

    summary = {
        "run_name": run_name,
        "checkpoint": context.checkpoint_path,
        "val_jsonl": val_jsonl,
        "device": device,
        "beam_size": beam_size,
        "num_return_sequences": num_return_sequences,
        "n_samples": n_samples,
        "n_no_prediction": n_no_prediction,
        "method_accuracy_top1": method_accuracy_top1,
        "raw_set_precision_top1": raw_metrics_top1["precision"],
        "raw_set_recall_top1": raw_metrics_top1["recall"],
        "raw_set_f1_top1": raw_metrics_top1["f1"],
        "adtv_set_precision_top1": adtv_metrics_top1["precision"],
        "adtv_set_recall_top1": adtv_metrics_top1["recall"],
        "adtv_set_f1_top1": adtv_metrics_top1["f1"],
        "raw_count_accuracy_top1": raw_count_correct / n_samples if n_samples else 0.0,
        "adtv_count_accuracy_top1": adtv_count_correct / n_samples if n_samples else 0.0,
        "route_exact_match_top1": route_exact_match_top1,
        "route_hit_top3": route_hit_top3,
        "valid_unique_routes_top3_mean": valid_unique_routes_top3_mean,
    }

    sample_path = REPORTS_DIR / f"{run_name}.eval.samples.jsonl"
    summary_path = REPORTS_DIR / f"{run_name}.eval.summary.json"
    with sample_path.open("w", encoding="utf-8") as f:
        for record in sample_records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[evaluate] sample records -> {sample_path}")
    print(f"[evaluate] summary -> {summary_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="v3.0.2 route evaluation")
    parser.add_argument("--run-name", type=str, default="v3.0.2")
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--val-jsonl", type=str, default=str(Path("model_iterations/v3.0.2/data/splits/val.objects.jsonl")))
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--beam-size", type=int, default=20)
    parser.add_argument("--num-return-sequences", type=int, default=3)
    parser.add_argument("--progress-every", type=int, default=25)
    args = parser.parse_args()

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    evaluate(
        run_name=str(args.run_name),
        checkpoint=str(args.checkpoint),
        val_jsonl=str(args.val_jsonl),
        device=device,
        beam_size=int(args.beam_size),
        num_return_sequences=int(args.num_return_sequences),
        progress_every=int(args.progress_every),
    )


if __name__ == "__main__":
    main()
