from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import torch

from library import REPORTS_DIR, read_jsonl
from network import DEFAULT_GENERATION_CANDIDATES
from predict import generate_routes_with_context, load_prediction_context, route_growth_to_scalar_growth


def _extract_names(reactants: Sequence[Any]) -> List[str]:
    names: List[str] = []
    for item in reactants:
        if isinstance(item, dict):
            names.append(str(item["name"]))
        else:
            names.append(str(item))
    return sorted(set(names))


def _route_identity_key_from_parts(
    method: str,
    raw_reactants: Sequence[Any],
    adtv_reactants: Sequence[Any],
) -> tuple[str, frozenset[str], frozenset[str]]:
    return (
        str(method),
        frozenset(_extract_names(raw_reactants)),
        frozenset(_extract_names(adtv_reactants)),
    )


def _set_precision_recall_f1(pred: Iterable[str], truth: Iterable[str]) -> Dict[str, float]:
    pred_set = set(str(x) for x in pred)
    truth_set = set(str(x) for x in truth)
    tp = len(pred_set & truth_set)
    precision = tp / len(pred_set) if pred_set else (1.0 if not truth_set else 0.0)
    recall = tp / len(truth_set) if truth_set else (1.0 if not pred_set else 0.0)
    if precision + recall == 0.0:
        f1 = 0.0
    else:
        f1 = 2.0 * precision * recall / (precision + recall)
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def _prediction_record(route: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "rank": int(route["rank"]),
        "display_probability": float(route["display_probability"]),
        "method": str(route["method"]),
        "raw_reactants": route["raw_reactants"],
        "adtv_reactants": route["adtv_reactants"],
        "growth": route_growth_to_scalar_growth(str(route["method"]), route["growth"]),
    }


def _append_temp_errors(
    *,
    errors: List[float],
    truth_growth: Dict[str, Any],
    pred_growth: Dict[str, Any],
    method: str,
) -> None:
    fields = ("T_s", "T_e") if method == "Flux" else ("T_src", "T_crys")
    for field in fields:
        truth_value = truth_growth.get(field)
        pred_value = pred_growth.get(field)
        if truth_value is None or pred_value is None:
            continue
        errors.append(abs(float(pred_value) - float(truth_value)))


def _bin_index_from_token(token: str) -> Optional[int]:
    if token == "[NULL]":
        return None
    if token.startswith("TEMP_BIN_"):
        return int(token.split("_")[-1])
    if token.startswith("DUR_BIN_"):
        return int(token.split("_")[-1])
    return None


def _truth_field_token(field_state: Dict[str, Any]) -> Optional[str]:
    if not isinstance(field_state, dict):
        return None
    return field_state.get("token")


def _pred_field_token(pred_field: Any) -> Optional[str]:
    if pred_field is None:
        return "[NULL]"
    if not isinstance(pred_field, dict):
        return None
    return pred_field.get("token")


def _count_temp_dur_metrics(
    *,
    truth_growth_state: Dict[str, Any],
    pred_growth: Dict[str, Any],
    method: str,
) -> Dict[str, Any]:
    if method == "Flux":
        truth_slots = ("T_s", "T_e")
        pred_slots = ("T_s", "T_e")
    else:
        truth_slots = ("T_src", "T_crys")
        pred_slots = ("T_src", "T_crys")

    temp_exact_total = 0
    temp_exact_correct = 0
    temp_within_one_total = 0
    temp_within_one_correct = 0
    dur_exact_total = 0
    dur_exact_correct = 0
    dur_within_one_total = 0
    dur_within_one_correct = 0

    for truth_slot, pred_slot in zip(truth_slots, pred_slots):
        truth_state = truth_growth_state.get("fields", {}).get(truth_slot, {})
        truth_status = truth_state.get("status")
        if truth_status not in {"numeric_in_range", "null"}:
            continue
        truth_token = _truth_field_token(truth_state)
        pred_token = _pred_field_token(pred_growth.get(pred_slot))
        if truth_token is None or pred_token is None:
            continue
        truth_idx = _bin_index_from_token(truth_token)
        pred_idx = _bin_index_from_token(pred_token)
        if truth_token.startswith("TEMP_BIN_"):
            temp_exact_total += 1
            if pred_token == truth_token:
                temp_exact_correct += 1
            if truth_idx is not None and pred_idx is not None:
                temp_within_one_total += 1
                if abs(pred_idx - truth_idx) <= 1:
                    temp_within_one_correct += 1
        elif truth_token == "[NULL]":
            temp_exact_total += 1
            if pred_token == "[NULL]":
                temp_exact_correct += 1

    truth_dur_state = truth_growth_state.get("fields", {}).get("dur", {})
    truth_dur_status = truth_dur_state.get("status")
    if truth_dur_status in {"numeric_in_range", "null"}:
        truth_dur_token = _truth_field_token(truth_dur_state)
        pred_dur_token = _pred_field_token(pred_growth.get("dur"))
        if truth_dur_token is not None and pred_dur_token is not None:
            truth_dur_idx = _bin_index_from_token(truth_dur_token)
            pred_dur_idx = _bin_index_from_token(pred_dur_token)
            if truth_dur_token.startswith("DUR_BIN_"):
                dur_exact_total += 1
                if pred_dur_token == truth_dur_token:
                    dur_exact_correct += 1
                if truth_dur_idx is not None and pred_dur_idx is not None:
                    dur_within_one_total += 1
                    if abs(pred_dur_idx - truth_dur_idx) <= 1:
                        dur_within_one_correct += 1
            elif truth_dur_token == "[NULL]":
                dur_exact_total += 1
                if pred_dur_token == "[NULL]":
                    dur_exact_correct += 1

    return {
        "temp_exact_total": temp_exact_total,
        "temp_exact_correct": temp_exact_correct,
        "temp_within_one_total": temp_within_one_total,
        "temp_within_one_correct": temp_within_one_correct,
        "dur_exact_total": dur_exact_total,
        "dur_exact_correct": dur_exact_correct,
        "dur_within_one_total": dur_within_one_total,
        "dur_within_one_correct": dur_within_one_correct,
    }


def _format_seconds(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _print_progress(completed: int, total: int, start_time: float) -> None:
    if total <= 0:
        return
    frac = completed / total
    width = 28
    filled = min(width, int(frac * width))
    if filled >= width:
        bar = "=" * width
    else:
        bar = "=" * filled + ">" + "." * max(0, width - filled - 1)
    elapsed = time.time() - start_time
    rate = completed / elapsed if elapsed > 0 else 0.0
    remaining = (total - completed) / rate if rate > 0 else 0.0
    line = (
        f"\r[evaluate] [{bar}] {completed}/{total} "
        f"({frac * 100:5.1f}%) elapsed={_format_seconds(elapsed)} "
        f"eta={_format_seconds(remaining)}"
    )
    sys.stderr.write(line)
    sys.stderr.flush()


def evaluate(
    *,
    run_name: str,
    checkpoint: str,
    val_jsonl: str,
    beam_size: int,
    num_return_sequences: int,
    device: str,
    sample_limit: int = 0,
) -> Dict[str, Any]:
    rows = read_jsonl(Path(val_jsonl))
    if sample_limit > 0:
        rows = rows[:sample_limit]
    total_rows = len(rows)
    start_time = time.time()

    sample_records: List[Dict[str, Any]] = []
    n_samples = 0
    method_acc_sum = 0.0
    raw_precision_sum = 0.0
    raw_recall_sum = 0.0
    raw_f1_sum = 0.0
    adtv_precision_sum = 0.0
    adtv_recall_sum = 0.0
    adtv_f1_sum = 0.0
    route_exact_sum = 0.0
    route_hit3_sum = 0.0
    unique_routes_sum = 0.0
    temp_errors: List[float] = []
    duration_errors: List[float] = []
    duration_pair_count = 0
    temp_exact_total = 0
    temp_exact_correct = 0
    temp_within_one_total = 0
    temp_within_one_correct = 0
    dur_exact_total = 0
    dur_exact_correct = 0
    dur_within_one_total = 0
    dur_within_one_correct = 0
    no_prediction_count = 0

    context = load_prediction_context(
        run_name=run_name,
        checkpoint=checkpoint,
        device=device,
    )
    checkpoint_path: Optional[str] = context.checkpoint_path
    effective_beam_size: Optional[int] = None
    raw_candidate_count: Optional[int] = None

    for row in rows:
        n_samples += 1
        generated = generate_routes_with_context(
            formula=str(row["formula"]),
            beam_size=beam_size,
            num_return_sequences=num_return_sequences,
            context=context,
        )
        effective_beam_size = int(generated["beam_size"])
        raw_candidate_count = int(generated["raw_candidate_count"])
        routes = generated["routes"]

        truth_method = str(row["method"])
        truth_raw = _extract_names(row.get("raw_reactants", []))
        truth_adtv = _extract_names(row.get("adtv_reactants", []))
        truth_key = _route_identity_key_from_parts(truth_method, truth_raw, truth_adtv)

        if not routes:
            no_prediction_count += 1
            per_sample = {
                "sample_id": row["sample_id"],
                "formula": row["formula"],
                "formula_std": row["formula_std"],
                "truth": {
                    "method": truth_method,
                    "raw_reactants": row.get("raw_reactants", []),
                    "adtv_reactants": row.get("adtv_reactants", []),
                    "growth": row.get("growth", {}),
                },
                "predictions": [],
                "metrics": {
                    "method_accuracy_top1": 0.0,
                    "raw_set_precision_top1": 0.0,
                    "raw_set_recall_top1": 0.0,
                    "raw_set_f1_top1": 0.0,
                    "adtv_set_precision_top1": 0.0,
                    "adtv_set_recall_top1": 0.0,
                    "adtv_set_f1_top1": 0.0,
                    "route_exact_match_top1": 0.0,
                    "route_hit_top3": 0.0,
                    "unique_routes_top3": 0,
                    "temp_error_count_top1": 0,
                    "duration_error_top1": None,
                },
            }
            sample_records.append(per_sample)
            _print_progress(n_samples, total_rows, start_time)
            continue

        top1 = routes[0]
        pred_method = str(top1["method"])
        pred_raw = _extract_names(top1["raw_reactants"])
        pred_adtv = _extract_names(top1["adtv_reactants"])
        pred_key = _route_identity_key_from_parts(pred_method, pred_raw, pred_adtv)

        method_acc = 1.0 if pred_method == truth_method else 0.0
        raw_scores = _set_precision_recall_f1(pred_raw, truth_raw)
        adtv_scores = _set_precision_recall_f1(pred_adtv, truth_adtv)
        route_exact = 1.0 if pred_key == truth_key else 0.0
        route_hit3 = 1.0 if any(
            _route_identity_key_from_parts(
                str(route["method"]),
                route["raw_reactants"],
                route["adtv_reactants"],
            )
            == truth_key
            for route in routes
        ) else 0.0
        unique_routes = len(routes)

        method_acc_sum += method_acc
        raw_precision_sum += raw_scores["precision"]
        raw_recall_sum += raw_scores["recall"]
        raw_f1_sum += raw_scores["f1"]
        adtv_precision_sum += adtv_scores["precision"]
        adtv_recall_sum += adtv_scores["recall"]
        adtv_f1_sum += adtv_scores["f1"]
        route_exact_sum += route_exact
        route_hit3_sum += route_hit3
        unique_routes_sum += unique_routes

        top1_scalar_growth = route_growth_to_scalar_growth(pred_method, top1["growth"])
        field_metrics = _count_temp_dur_metrics(
            truth_growth_state=row.get("growth_state", {}),
            pred_growth=top1["growth"],
            method=truth_method,
        )
        temp_exact_total += int(field_metrics["temp_exact_total"])
        temp_exact_correct += int(field_metrics["temp_exact_correct"])
        temp_within_one_total += int(field_metrics["temp_within_one_total"])
        temp_within_one_correct += int(field_metrics["temp_within_one_correct"])
        dur_exact_total += int(field_metrics["dur_exact_total"])
        dur_exact_correct += int(field_metrics["dur_exact_correct"])
        dur_within_one_total += int(field_metrics["dur_within_one_total"])
        dur_within_one_correct += int(field_metrics["dur_within_one_correct"])

        per_sample_temp_errors: List[float] = []
        per_sample_duration_error: Optional[float] = None
        if pred_method == truth_method:
            _append_temp_errors(
                errors=temp_errors,
                truth_growth=row.get("growth", {}),
                pred_growth=top1_scalar_growth,
                method=truth_method,
            )
            _append_temp_errors(
                errors=per_sample_temp_errors,
                truth_growth=row.get("growth", {}),
                pred_growth=top1_scalar_growth,
                method=truth_method,
            )
            truth_dur = row.get("growth", {}).get("dur")
            pred_dur = top1_scalar_growth.get("dur")
            if truth_dur is not None and pred_dur is not None:
                per_sample_duration_error = abs(float(pred_dur) - float(truth_dur))
                duration_errors.append(per_sample_duration_error)
                duration_pair_count += 1

        per_sample = {
            "sample_id": row["sample_id"],
            "formula": row["formula"],
            "formula_std": row["formula_std"],
            "truth": {
                "method": truth_method,
                "raw_reactants": row.get("raw_reactants", []),
                "adtv_reactants": row.get("adtv_reactants", []),
                "growth": row.get("growth", {}),
            },
            "predictions": [_prediction_record(route) for route in routes],
            "metrics": {
                "method_accuracy_top1": method_acc,
                "raw_set_precision_top1": raw_scores["precision"],
                "raw_set_recall_top1": raw_scores["recall"],
                "raw_set_f1_top1": raw_scores["f1"],
                "adtv_set_precision_top1": adtv_scores["precision"],
                "adtv_set_recall_top1": adtv_scores["recall"],
                "adtv_set_f1_top1": adtv_scores["f1"],
                "route_exact_match_top1": route_exact,
                "route_hit_top3": route_hit3,
                "unique_routes_top3": unique_routes,
                "temp_error_count_top1": len(per_sample_temp_errors),
                "temp_mae_top1": (
                    sum(per_sample_temp_errors) / len(per_sample_temp_errors)
                    if per_sample_temp_errors
                    else None
                ),
                "duration_error_top1": per_sample_duration_error,
            },
        }
        sample_records.append(per_sample)
        _print_progress(n_samples, total_rows, start_time)

    if total_rows > 0:
        sys.stderr.write("\n")
        sys.stderr.flush()

    summary = {
        "run_name": run_name,
        "checkpoint": checkpoint_path,
        "val_jsonl": str(val_jsonl),
        "device": device,
        "beam_size": effective_beam_size,
        "raw_candidate_count": raw_candidate_count,
        "num_return_sequences": num_return_sequences,
        "n_samples": n_samples,
        "n_no_prediction": no_prediction_count,
        "method_accuracy_top1": method_acc_sum / n_samples if n_samples else 0.0,
        "raw_set_precision_top1": raw_precision_sum / n_samples if n_samples else 0.0,
        "raw_set_recall_top1": raw_recall_sum / n_samples if n_samples else 0.0,
        "raw_set_f1_top1": raw_f1_sum / n_samples if n_samples else 0.0,
        "adtv_set_precision_top1": adtv_precision_sum / n_samples if n_samples else 0.0,
        "adtv_set_recall_top1": adtv_recall_sum / n_samples if n_samples else 0.0,
        "adtv_set_f1_top1": adtv_f1_sum / n_samples if n_samples else 0.0,
        "route_exact_match_top1": route_exact_sum / n_samples if n_samples else 0.0,
        "route_hit_top3": route_hit3_sum / n_samples if n_samples else 0.0,
        "valid_unique_routes_top3_mean": unique_routes_sum / n_samples if n_samples else 0.0,
        "temp_mae_top1": sum(temp_errors) / len(temp_errors) if temp_errors else None,
        "temp_error_field_count_top1": len(temp_errors),
        "duration_mae_top1": sum(duration_errors) / len(duration_errors) if duration_errors else None,
        "duration_pair_count_top1": duration_pair_count,
        "temp_bin_accuracy": (
            temp_exact_correct / temp_exact_total if temp_exact_total else None
        ),
        "temp_within_one_bin_accuracy": (
            temp_within_one_correct / temp_within_one_total if temp_within_one_total else None
        ),
        "dur_bin_accuracy": (
            dur_exact_correct / dur_exact_total if dur_exact_total else None
        ),
        "dur_within_one_bin_accuracy": (
            dur_within_one_correct / dur_within_one_total if dur_within_one_total else None
        ),
    }
    return {
        "summary": summary,
        "samples": sample_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="v2 validation evaluation with deduped Top-K routes")
    parser.add_argument("--run-name", type=str, default="v2.0.0.1")
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--val-jsonl", type=str, default="model_iterations/v2.0.0.1/data/splits/val.route.tokenized.jsonl")
    parser.add_argument("--beam-size", type=int, default=DEFAULT_GENERATION_CANDIDATES)
    parser.add_argument("--num-return-sequences", type=int, default=3)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--sample-limit", type=int, default=0)
    parser.add_argument("--output-summary", type=str, default="")
    parser.add_argument("--output-samples", type=str, default="")
    args = parser.parse_args()

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    result = evaluate(
        run_name=str(args.run_name),
        checkpoint=str(args.checkpoint),
        val_jsonl=str(args.val_jsonl),
        beam_size=int(args.beam_size),
        num_return_sequences=int(args.num_return_sequences),
        device=device,
        sample_limit=int(args.sample_limit),
    )

    summary_path = (
        Path(args.output_summary)
        if args.output_summary
        else REPORTS_DIR / f"{args.run_name}.eval.summary.json"
    )
    samples_path = (
        Path(args.output_samples)
        if args.output_samples
        else REPORTS_DIR / f"{args.run_name}.eval.samples.jsonl"
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    samples_path.parent.mkdir(parents=True, exist_ok=True)

    summary_path.write_text(
        json.dumps(result["summary"], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with samples_path.open("w", encoding="utf-8") as f:
        for record in result["samples"]:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    print(f"[evaluate] sample records -> {samples_path}")
    print(f"[evaluate] summary -> {summary_path}")


if __name__ == "__main__":
    main()
