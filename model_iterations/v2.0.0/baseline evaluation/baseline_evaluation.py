from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence


THIS_DIR = Path(__file__).resolve().parent
V2_ROOT = THIS_DIR.parent
DEFAULT_TRAIN_JSONL = V2_ROOT / "data" / "splits" / "train.tokenized.jsonl"
DEFAULT_VAL_JSONL = V2_ROOT / "data" / "splits" / "val.tokenized.jsonl"
DEFAULT_MODEL_SUMMARY = V2_ROOT / "reports" / "v2.0.0_run1.eval.summary.json"
DEFAULT_OUTPUT_DIR = THIS_DIR / "outputs"

NUM_RETURN_SEQUENCES = 3
MAX_RANDOM_ATTEMPTS = 200

SUMMARY_METRICS = [
    "method_accuracy_top1",
    "raw_set_precision_top1",
    "raw_set_recall_top1",
    "raw_set_f1_top1",
    "adtv_set_precision_top1",
    "adtv_set_recall_top1",
    "adtv_set_f1_top1",
    "route_exact_match_top1",
    "route_hit_top3",
    "valid_unique_routes_top3_mean",
    "temp_mae_top1",
    "duration_mae_top1",
]

COMPARISON_METRICS = [
    "method_accuracy_top1",
    "raw_set_f1_top1",
    "adtv_set_f1_top1",
    "route_exact_match_top1",
    "route_hit_top3",
    "temp_mae_top1",
]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            text = line.strip()
            if text:
                rows.append(json.loads(text))
    return rows


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def extract_names(reactants: Sequence[Any]) -> list[str]:
    names: list[str] = []
    for item in reactants:
        if isinstance(item, dict):
            names.append(str(item["name"]))
        else:
            names.append(str(item))
    return sorted(set(names))


def route_identity_key(
    method: str,
    raw_reactants: Sequence[Any],
    adtv_reactants: Sequence[Any],
) -> tuple[str, frozenset[str], frozenset[str]]:
    return (
        str(method),
        frozenset(extract_names(raw_reactants)),
        frozenset(extract_names(adtv_reactants)),
    )


def set_precision_recall_f1(pred: Iterable[str], truth: Iterable[str]) -> dict[str, float]:
    pred_set = set(str(x) for x in pred)
    truth_set = set(str(x) for x in truth)
    tp = len(pred_set & truth_set)
    precision = tp / len(pred_set) if pred_set else (1.0 if not truth_set else 0.0)
    recall = tp / len(truth_set) if truth_set else (1.0 if not pred_set else 0.0)
    f1 = 0.0 if precision + recall == 0.0 else 2.0 * precision * recall / (precision + recall)
    return {"precision": float(precision), "recall": float(recall), "f1": float(f1)}


def append_temp_errors(
    *,
    errors: list[float],
    truth_growth: dict[str, Any],
    pred_growth: dict[str, Any],
    method: str,
) -> None:
    fields = ("T_s", "T_e") if method == "Flux" else ("T_src", "T_crys")
    for field in fields:
        truth_value = truth_growth.get(field)
        pred_value = pred_growth.get(field)
        if truth_value is None or pred_value is None:
            continue
        errors.append(abs(float(pred_value) - float(truth_value)))


def evaluate_routes(
    *,
    rows: Sequence[dict[str, Any]],
    predictions: Sequence[list[dict[str, Any]]],
    name: str,
    train_jsonl: Path,
    val_jsonl: Path,
    num_return_sequences: int,
) -> dict[str, Any]:
    if len(rows) != len(predictions):
        raise ValueError("rows and predictions length mismatch")

    n_samples = 0
    no_prediction_count = 0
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
    temp_errors: list[float] = []
    duration_errors: list[float] = []
    duration_pair_count = 0

    for row, routes in zip(rows, predictions):
        n_samples += 1
        truth_method = str(row["method"])
        truth_raw = extract_names(row.get("raw_reactants", []))
        truth_adtv = extract_names(row.get("adtv_reactants", []))
        truth_key = route_identity_key(truth_method, truth_raw, truth_adtv)

        if not routes:
            no_prediction_count += 1
            continue

        top1 = routes[0]
        pred_method = str(top1["method"])
        pred_raw = extract_names(top1["raw_reactants"])
        pred_adtv = extract_names(top1["adtv_reactants"])
        pred_key = route_identity_key(pred_method, pred_raw, pred_adtv)

        method_acc = 1.0 if pred_method == truth_method else 0.0
        raw_scores = set_precision_recall_f1(pred_raw, truth_raw)
        adtv_scores = set_precision_recall_f1(pred_adtv, truth_adtv)
        route_exact = 1.0 if pred_key == truth_key else 0.0
        route_hit3 = 1.0 if any(
            route_identity_key(str(route["method"]), route["raw_reactants"], route["adtv_reactants"])
            == truth_key
            for route in routes
        ) else 0.0

        method_acc_sum += method_acc
        raw_precision_sum += raw_scores["precision"]
        raw_recall_sum += raw_scores["recall"]
        raw_f1_sum += raw_scores["f1"]
        adtv_precision_sum += adtv_scores["precision"]
        adtv_recall_sum += adtv_scores["recall"]
        adtv_f1_sum += adtv_scores["f1"]
        route_exact_sum += route_exact
        route_hit3_sum += route_hit3
        unique_routes_sum += len(routes)

        if pred_method == truth_method:
            append_temp_errors(
                errors=temp_errors,
                truth_growth=row.get("growth", {}),
                pred_growth=top1.get("growth", {}),
                method=truth_method,
            )
            truth_dur = row.get("growth", {}).get("dur")
            pred_dur = top1.get("growth", {}).get("dur")
            if truth_dur is not None and pred_dur is not None:
                duration_errors.append(abs(float(pred_dur) - float(truth_dur)))
                duration_pair_count += 1

    return {
        "baseline": name,
        "train_jsonl": str(train_jsonl),
        "val_jsonl": str(val_jsonl),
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
    }


def reactant_record(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": str(item["name"]),
        "type": str(item.get("type", "raw")),
        "r": item.get("r"),
        "elements": sorted(set(str(el) for el in item.get("elements", []))),
    }


class TrainStats:
    def __init__(self, rows: Sequence[dict[str, Any]]) -> None:
        self.rows = list(rows)
        self.method_counts: Counter[str] = Counter()
        self.raw_count_counts: Counter[int] = Counter()
        self.adtv_count_counts: Counter[int] = Counter()
        self.raw_reactant_counts: Counter[str] = Counter()
        self.adtv_reactant_counts: Counter[str] = Counter()
        self.raw_catalog: dict[str, dict[str, Any]] = {}
        self.adtv_catalog: dict[str, dict[str, Any]] = {}
        self.temp_values: dict[tuple[str, str], list[float]] = defaultdict(list)
        self.duration_values: list[Optional[float]] = []
        self._build(rows)

    def _build(self, rows: Sequence[dict[str, Any]]) -> None:
        for row in rows:
            method = str(row["method"])
            self.method_counts[method] += 1
            raw_reactants = [reactant_record(x) for x in row.get("raw_reactants", [])]
            adtv_reactants = [reactant_record(x) for x in row.get("adtv_reactants", [])]
            self.raw_count_counts[len(raw_reactants)] += 1
            self.adtv_count_counts[len(adtv_reactants)] += 1

            for reactant in raw_reactants:
                name = reactant["name"]
                self.raw_reactant_counts[name] += 1
                self.raw_catalog.setdefault(name, reactant)
            for reactant in adtv_reactants:
                name = reactant["name"]
                self.adtv_reactant_counts[name] += 1
                self.adtv_catalog.setdefault(name, reactant)

            growth = row.get("growth", {})
            fields = ("T_s", "T_e") if method == "Flux" else ("T_src", "T_crys")
            for field in fields:
                value = growth.get(field)
                if value is not None:
                    self.temp_values[(method, field)].append(float(value))
            self.duration_values.append(
                None if growth.get("dur") is None else float(growth.get("dur"))
            )


def weighted_choice_from_counter(rng: random.Random, counts: Counter[Any]) -> Any:
    items = list(counts.keys())
    weights = [float(counts[item]) for item in items]
    return rng.choices(items, weights=weights, k=1)[0]


def weighted_sample_unique(
    rng: random.Random,
    names: Sequence[str],
    counts: Counter[str],
    k: int,
) -> list[str]:
    available = list(dict.fromkeys(names))
    selected: list[str] = []
    for _ in range(min(k, len(available))):
        weights = [float(counts[name]) for name in available]
        name = rng.choices(available, weights=weights, k=1)[0]
        selected.append(name)
        available.remove(name)
    return selected


def sample_growth(stats: TrainStats, rng: random.Random, method: str) -> dict[str, Optional[float]]:
    if method == "Flux":
        fields = ("T_s", "T_e")
    else:
        fields = ("T_src", "T_crys")
    growth: dict[str, Optional[float]] = {}
    for field in fields:
        values = stats.temp_values.get((method, field), [])
        growth[field] = float(rng.choice(values)) if values else None
    growth["dur"] = rng.choice(stats.duration_values) if stats.duration_values else None
    return growth


def make_route(
    *,
    rank: int,
    method: str,
    raw_reactants: Sequence[dict[str, Any]],
    adtv_reactants: Sequence[dict[str, Any]],
    growth: dict[str, Any],
) -> dict[str, Any]:
    return {
        "rank": rank,
        "display_probability": 1.0 / float(rank),
        "method": method,
        "raw_reactants": list(raw_reactants),
        "adtv_reactants": list(adtv_reactants),
        "growth": dict(growth),
    }


def sample_frequency_route(stats: TrainStats, rng: random.Random, rank: int) -> dict[str, Any]:
    method = weighted_choice_from_counter(rng, stats.method_counts)
    raw_count = int(weighted_choice_from_counter(rng, stats.raw_count_counts))
    adtv_count = int(weighted_choice_from_counter(rng, stats.adtv_count_counts))
    raw_names = weighted_sample_unique(rng, list(stats.raw_reactant_counts.keys()), stats.raw_reactant_counts, raw_count)
    adtv_names = weighted_sample_unique(rng, list(stats.adtv_reactant_counts.keys()), stats.adtv_reactant_counts, adtv_count)
    return make_route(
        rank=rank,
        method=method,
        raw_reactants=[stats.raw_catalog[name] for name in raw_names],
        adtv_reactants=[stats.adtv_catalog[name] for name in adtv_names],
        growth=sample_growth(stats, rng, method),
    )


def sample_element_constrained_route(
    stats: TrainStats,
    rng: random.Random,
    row: dict[str, Any],
    rank: int,
) -> Optional[dict[str, Any]]:
    target_elements = set(str(el) for el in row.get("target_elements", []))
    if not target_elements:
        return None

    method = weighted_choice_from_counter(rng, stats.method_counts)
    target_raw_count = int(weighted_choice_from_counter(rng, stats.raw_count_counts))
    adtv_count = int(weighted_choice_from_counter(rng, stats.adtv_count_counts))

    selected: list[str] = []
    selected_set: set[str] = set()
    covered: set[str] = set()

    while not target_elements.issubset(covered):
        missing = target_elements - covered
        candidates = [
            name
            for name, item in stats.raw_catalog.items()
            if name not in selected_set and set(item.get("elements", [])).intersection(missing)
        ]
        if not candidates:
            return None
        name = weighted_sample_unique(rng, candidates, stats.raw_reactant_counts, 1)[0]
        selected.append(name)
        selected_set.add(name)
        covered.update(str(el) for el in stats.raw_catalog[name].get("elements", []))

    if len(selected) < target_raw_count:
        remaining = [name for name in stats.raw_reactant_counts if name not in selected_set]
        selected.extend(
            weighted_sample_unique(
                rng,
                remaining,
                stats.raw_reactant_counts,
                target_raw_count - len(selected),
            )
        )

    adtv_names = weighted_sample_unique(rng, list(stats.adtv_reactant_counts.keys()), stats.adtv_reactant_counts, adtv_count)
    return make_route(
        rank=rank,
        method=method,
        raw_reactants=[stats.raw_catalog[name] for name in selected],
        adtv_reactants=[stats.adtv_catalog[name] for name in adtv_names],
        growth=sample_growth(stats, rng, method),
    )


def sample_unique_random_routes(
    *,
    stats: TrainStats,
    rng: random.Random,
    row: dict[str, Any],
    constrained: bool,
    num_return_sequences: int,
) -> list[dict[str, Any]]:
    routes: list[dict[str, Any]] = []
    seen: set[tuple[str, frozenset[str], frozenset[str]]] = set()
    attempts = 0
    while len(routes) < num_return_sequences and attempts < MAX_RANDOM_ATTEMPTS:
        attempts += 1
        route = (
            sample_element_constrained_route(stats, rng, row, len(routes) + 1)
            if constrained
            else sample_frequency_route(stats, rng, len(routes) + 1)
        )
        if route is None:
            continue
        key = route_identity_key(route["method"], route["raw_reactants"], route["adtv_reactants"])
        if key in seen:
            continue
        seen.add(key)
        route["rank"] = len(routes) + 1
        route["display_probability"] = 1.0 / float(route["rank"])
        routes.append(route)
    return routes


def token_jaccard(a: Sequence[Any], b: Sequence[Any]) -> float:
    a_set = set(str(x) for x in a)
    b_set = set(str(x) for x in b)
    if not a_set and not b_set:
        return 1.0
    return len(a_set & b_set) / len(a_set | b_set)


def formula_similarity(query: dict[str, Any], candidate: dict[str, Any]) -> tuple[float, float, int, int]:
    q_elements = set(str(x) for x in query.get("target_elements", []))
    c_elements = set(str(x) for x in candidate.get("target_elements", []))
    element_score = len(q_elements & c_elements) / len(q_elements | c_elements) if q_elements or c_elements else 1.0
    token_score = token_jaccard(query.get("formula_tokens", []), candidate.get("formula_tokens", []))
    element_count_gap = -abs(len(q_elements) - len(c_elements))
    token_count_gap = -abs(len(query.get("formula_tokens", [])) - len(candidate.get("formula_tokens", [])))
    return (element_score, token_score, element_count_gap, token_count_gap)


def route_from_row(row: dict[str, Any], rank: int) -> dict[str, Any]:
    return make_route(
        rank=rank,
        method=str(row["method"]),
        raw_reactants=[reactant_record(x) for x in row.get("raw_reactants", [])],
        adtv_reactants=[reactant_record(x) for x in row.get("adtv_reactants", [])],
        growth=dict(row.get("growth", {})),
    )


def retrieve_routes(
    train_rows: Sequence[dict[str, Any]],
    row: dict[str, Any],
    *,
    num_return_sequences: int,
) -> list[dict[str, Any]]:
    ranked = sorted(
        train_rows,
        key=lambda candidate: formula_similarity(row, candidate),
        reverse=True,
    )
    routes: list[dict[str, Any]] = []
    seen: set[tuple[str, frozenset[str], frozenset[str]]] = set()
    for candidate in ranked:
        route = route_from_row(candidate, len(routes) + 1)
        key = route_identity_key(route["method"], route["raw_reactants"], route["adtv_reactants"])
        if key in seen:
            continue
        seen.add(key)
        routes.append(route)
        if len(routes) >= num_return_sequences:
            break
    return routes


def mean_std(values: Sequence[Optional[float]]) -> dict[str, Optional[float]]:
    numeric = [float(x) for x in values if x is not None]
    if not numeric:
        return {"mean": None, "std": None}
    mean = sum(numeric) / len(numeric)
    if len(numeric) <= 1:
        return {"mean": mean, "std": 0.0}
    var = sum((x - mean) ** 2 for x in numeric) / (len(numeric) - 1)
    return {"mean": mean, "std": math.sqrt(var)}


def aggregate_random_summaries(name: str, summaries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    metrics_mean: dict[str, Optional[float]] = {}
    metrics_std: dict[str, Optional[float]] = {}
    for metric in SUMMARY_METRICS:
        stats = mean_std([summary.get(metric) for summary in summaries])
        metrics_mean[metric] = stats["mean"]
        metrics_std[metric] = stats["std"]
    no_pred_stats = mean_std([summary.get("n_no_prediction") for summary in summaries])
    return {
        "baseline": name,
        "n_runs": len(summaries),
        "metrics_mean": metrics_mean,
        "metrics_std": metrics_std,
        "n_no_prediction_mean": no_pred_stats["mean"],
        "n_no_prediction_std": no_pred_stats["std"],
        "runs": summaries,
    }


def run_random_baseline(
    *,
    name: str,
    stats: TrainStats,
    val_rows: Sequence[dict[str, Any]],
    train_jsonl: Path,
    val_jsonl: Path,
    seed: int,
    n_runs: int,
    constrained: bool,
    num_return_sequences: int,
) -> dict[str, Any]:
    summaries: list[dict[str, Any]] = []
    for run_idx in range(n_runs):
        rng = random.Random(seed + run_idx)
        predictions = [
            sample_unique_random_routes(
                stats=stats,
                rng=rng,
                row=row,
                constrained=constrained,
                num_return_sequences=num_return_sequences,
            )
            for row in val_rows
        ]
        summary = evaluate_routes(
            rows=val_rows,
            predictions=predictions,
            name=f"{name}.run_{run_idx:03d}",
            train_jsonl=train_jsonl,
            val_jsonl=val_jsonl,
            num_return_sequences=num_return_sequences,
        )
        summary["seed"] = seed + run_idx
        summaries.append(summary)
    return aggregate_random_summaries(name, summaries)


def run_retrieval_baseline(
    *,
    train_rows: Sequence[dict[str, Any]],
    val_rows: Sequence[dict[str, Any]],
    train_jsonl: Path,
    val_jsonl: Path,
    num_return_sequences: int,
) -> dict[str, Any]:
    predictions = [
        retrieve_routes(train_rows, row, num_return_sequences=num_return_sequences)
        for row in val_rows
    ]
    return evaluate_routes(
        rows=val_rows,
        predictions=predictions,
        name="formula_retrieval",
        train_jsonl=train_jsonl,
        val_jsonl=val_jsonl,
        num_return_sequences=num_return_sequences,
    )


def comparison_row(label: str, summary: dict[str, Any], *, std_source: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    row: dict[str, Any] = {"method": label}
    for metric in COMPARISON_METRICS:
        value = summary.get(metric)
        row[metric] = value
        if std_source is not None:
            row[f"{metric}_std"] = std_source.get(metric)
    return row


def write_comparison_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate frequency-random, element-constrained random, and formula-retrieval baselines."
    )
    parser.add_argument("--train-jsonl", type=Path, default=DEFAULT_TRAIN_JSONL)
    parser.add_argument("--val-jsonl", type=Path, default=DEFAULT_VAL_JSONL)
    parser.add_argument("--model-summary", type=Path, default=DEFAULT_MODEL_SUMMARY)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--random-runs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260515)
    parser.add_argument("--num-return-sequences", type=int, default=NUM_RETURN_SEQUENCES)
    parser.add_argument("--sample-limit", type=int, default=0)
    args = parser.parse_args()

    train_rows = read_jsonl(args.train_jsonl)
    val_rows = read_jsonl(args.val_jsonl)
    if args.sample_limit > 0:
        val_rows = val_rows[: int(args.sample_limit)]

    stats = TrainStats(train_rows)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[baseline] train rows: {len(train_rows)}")
    print(f"[baseline] val rows: {len(val_rows)}")
    print(f"[baseline] output dir: {output_dir}")

    frequency = run_random_baseline(
        name="frequency_random",
        stats=stats,
        val_rows=val_rows,
        train_jsonl=args.train_jsonl,
        val_jsonl=args.val_jsonl,
        seed=int(args.seed),
        n_runs=int(args.random_runs),
        constrained=False,
        num_return_sequences=int(args.num_return_sequences),
    )
    write_json(output_dir / "frequency_random.summary.json", frequency)
    print("[baseline] frequency_random done")

    constrained = run_random_baseline(
        name="element_constrained_frequency_random",
        stats=stats,
        val_rows=val_rows,
        train_jsonl=args.train_jsonl,
        val_jsonl=args.val_jsonl,
        seed=int(args.seed) + 100000,
        n_runs=int(args.random_runs),
        constrained=True,
        num_return_sequences=int(args.num_return_sequences),
    )
    write_json(output_dir / "element_constrained_frequency_random.summary.json", constrained)
    print("[baseline] element_constrained_frequency_random done")

    retrieval = run_retrieval_baseline(
        train_rows=train_rows,
        val_rows=val_rows,
        train_jsonl=args.train_jsonl,
        val_jsonl=args.val_jsonl,
        num_return_sequences=int(args.num_return_sequences),
    )
    write_json(output_dir / "formula_retrieval.summary.json", retrieval)
    print("[baseline] formula_retrieval done")

    model_summary = load_json(args.model_summary) if args.model_summary.exists() else {}
    comparison_rows = [
        comparison_row(
            "frequency_random",
            frequency["metrics_mean"],
            std_source=frequency["metrics_std"],
        ),
        comparison_row(
            "element_constrained_frequency_random",
            constrained["metrics_mean"],
            std_source=constrained["metrics_std"],
        ),
        comparison_row("formula_retrieval", retrieval),
    ]
    if model_summary:
        comparison_rows.append(comparison_row("model_v2.0.0_run1", model_summary))

    comparison = {
        "train_jsonl": str(args.train_jsonl),
        "val_jsonl": str(args.val_jsonl),
        "model_summary": str(args.model_summary) if model_summary else None,
        "random_runs": int(args.random_runs),
        "seed": int(args.seed),
        "num_return_sequences": int(args.num_return_sequences),
        "metrics": COMPARISON_METRICS,
        "rows": comparison_rows,
    }
    write_json(output_dir / "baseline_comparison.json", comparison)
    write_comparison_csv(output_dir / "baseline_comparison.csv", comparison_rows)
    print(f"[baseline] comparison -> {output_dir / 'baseline_comparison.csv'}")


if __name__ == "__main__":
    main()
