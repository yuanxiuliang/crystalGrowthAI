from __future__ import annotations

import argparse
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from library import (
    LIB_CANDIDATES_DIR,
    LIB_CHEM_DIR,
    LIB_CONFIG_DIR,
    MODELS_DIR,
    build_element_property_record,
    formula_to_element_objects,
    load_json,
    load_torch,
    normalized_object_feature_vector,
    normalize_formula_candidate,
    ordered_elements_from_formula,
    parse_composition,
    reactants_cover_target_elements,
)
from network import DEFAULT_GENERATION_CANDIDATES, CrystalRouteTransformer, ModelConfig


@dataclass
class PredictionContext:
    model: CrystalRouteTransformer
    label_meta: Dict[str, Any]
    normalization_stats: Dict[str, Any]
    element_property_table: Dict[str, Dict[str, Any]]
    raw_candidates: List[Dict[str, Any]]
    adtv_candidates: List[Dict[str, Any]]
    raw_candidate_descriptors: torch.Tensor
    adtv_candidate_descriptors: torch.Tensor
    bucket_cfg: Dict[str, Any]
    candidate_meta: Dict[str, Any]
    device: str
    checkpoint_path: str


def _format_number(value: float) -> int | float:
    rounded = round(float(value))
    if abs(float(value) - rounded) < 1e-9:
        return int(rounded)
    return float(value)


def _softmax_probs(scores: Sequence[float]) -> List[float]:
    if not scores:
        return []
    max_score = max(float(x) for x in scores)
    exps = [math.exp(float(x) - max_score) for x in scores]
    total = sum(exps)
    if total <= 0:
        return [1.0 / len(scores)] * len(scores)
    return [x / total for x in exps]


def _decode_temp_token_to_scalar(token: str, bucket_cfg: Dict[str, Any]) -> float:
    idx = int(str(token).split("_")[-1])
    low = float(bucket_cfg["temp_min"]) + idx * float(bucket_cfg["temp_bin_size"])
    high = low + float(bucket_cfg["temp_bin_size"])
    return (low + high) / 2.0


def _decode_duration_token_to_scalar(token: str, bucket_cfg: Dict[str, Any]) -> Optional[float]:
    if token == "[NULL]":
        return None
    idx = int(str(token).split("_")[-1])
    low = idx * float(bucket_cfg["dur_bin_size"])
    high = low + float(bucket_cfg["dur_bin_size"])
    return (low + high) / 2.0


def _resolve_checkpoint(run_name: str, checkpoint: str) -> Path:
    path = Path(checkpoint) if checkpoint else MODELS_DIR / f"{run_name}.best.pth"
    if not path.exists():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    return path


def load_prediction_context(*, run_name: str, checkpoint: str, device: str) -> PredictionContext:
    label_meta = load_json(LIB_CONFIG_DIR / "label_meta.json")
    normalization_stats = load_json(LIB_CHEM_DIR / "normalization_stats.json")
    element_property_table = load_json(LIB_CHEM_DIR / "element_property_table.json")
    raw_candidates = load_json(LIB_CANDIDATES_DIR / "legal_raw_candidates.objects.json")
    adtv_candidates = load_json(LIB_CANDIDATES_DIR / "legal_additives.objects.json")
    bucket_cfg = load_json(LIB_CONFIG_DIR / "bucket_config.json")
    candidate_meta = load_json(LIB_CONFIG_DIR / "candidate_meta.json")
    raw_candidate_descriptors = load_torch(LIB_CANDIDATES_DIR / "legal_raw_candidate_descriptors.pt").float().to(device)
    adtv_candidate_descriptors = load_torch(LIB_CANDIDATES_DIR / "legal_additive_candidate_descriptors.pt").float().to(device)

    checkpoint_path = _resolve_checkpoint(run_name, checkpoint)
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg = ModelConfig(**ckpt["config"])
    model = CrystalRouteTransformer(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    return PredictionContext(
        model=model,
        label_meta=label_meta,
        normalization_stats=normalization_stats,
        element_property_table=element_property_table,
        raw_candidates=raw_candidates,
        adtv_candidates=adtv_candidates,
        raw_candidate_descriptors=raw_candidate_descriptors,
        adtv_candidate_descriptors=adtv_candidate_descriptors,
        bucket_cfg=bucket_cfg,
        candidate_meta=candidate_meta,
        device=device,
        checkpoint_path=str(checkpoint_path),
    )


def _encode_formula_target(formula_std: str, context: PredictionContext) -> torch.Tensor:
    ordered = ordered_elements_from_formula(formula_std)
    element_property_table = dict(context.element_property_table)
    for symbol in ordered:
        if symbol not in element_property_table:
            element_property_table[symbol] = build_element_property_record(symbol)
    object_sequence = formula_to_element_objects(formula_std, element_property_table=element_property_table)
    vectors = [normalized_object_feature_vector(obj, context.normalization_stats) for obj in object_sequence]
    return torch.tensor(vectors, dtype=torch.float32)


def _reactant_record(candidate: Dict[str, Any], reactant_type: str) -> Dict[str, Any]:
    return {
        "name": str(candidate["formula"]),
        "type": reactant_type,
        "r": None,
        "elements": list(candidate.get("elements", [])),
    }


def _growth_from_logits(method: str, outputs: Dict[str, torch.Tensor], label_meta: Dict[str, Any], bucket_cfg: Dict[str, Any]) -> Dict[str, Optional[float]]:
    id_to_temp = label_meta["id_to_temp"]
    id_to_dur = label_meta["id_to_dur"]
    if method == "Flux":
        t_s_token = id_to_temp[int(outputs["flux_t_s_logits"][0].argmax().item())]
        t_e_token = id_to_temp[int(outputs["flux_t_e_logits"][0].argmax().item())]
        return {
            "T_s": _format_number(_decode_temp_token_to_scalar(t_s_token, bucket_cfg)),
            "T_e": _format_number(_decode_temp_token_to_scalar(t_e_token, bucket_cfg)),
            "dur": _decode_duration_to_output(outputs, label_meta, bucket_cfg),
        }
    t_src_token = id_to_temp[int(outputs["cvt_t_src_logits"][0].argmax().item())]
    t_crys_token = id_to_temp[int(outputs["cvt_t_crys_logits"][0].argmax().item())]
    return {
        "T_src": _format_number(_decode_temp_token_to_scalar(t_src_token, bucket_cfg)),
        "T_crys": _format_number(_decode_temp_token_to_scalar(t_crys_token, bucket_cfg)),
        "dur": _decode_duration_to_output(outputs, label_meta, bucket_cfg),
    }


def _decode_duration_to_output(outputs: Dict[str, torch.Tensor], label_meta: Dict[str, Any], bucket_cfg: Dict[str, Any]) -> Optional[int | float]:
    token = label_meta["id_to_dur"][int(outputs["duration_logits"][0].argmax().item())]
    value = _decode_duration_token_to_scalar(token, bucket_cfg)
    if value is None:
        return None
    return _format_number(value)


def route_identity_key(route: Dict[str, Any]) -> tuple[str, frozenset[str], frozenset[str]]:
    raw_names = frozenset(str(item["name"]) for item in route["raw_reactants"])
    adtv_names = frozenset(str(item["name"]) for item in route["adtv_reactants"])
    return (str(route["method"]), raw_names, adtv_names)


def route_completeness_score(route: Dict[str, Any]) -> tuple[int, float]:
    non_null = sum(1 for value in route["growth"].values() if value is not None)
    return (non_null, float(route["score"]))


def dedupe_and_select_routes(routes: List[Dict[str, Any]], *, final_count: int) -> List[Dict[str, Any]]:
    best_by_identity: Dict[tuple[str, frozenset[str], frozenset[str]], Dict[str, Any]] = {}
    for route in routes:
        key = route_identity_key(route)
        incumbent = best_by_identity.get(key)
        if incumbent is None or route_completeness_score(route) > route_completeness_score(incumbent):
            best_by_identity[key] = route

    selected = sorted(best_by_identity.values(), key=lambda item: float(item["score"]), reverse=True)[:final_count]
    display_probs = _softmax_probs([float(item["score"]) for item in selected])
    for rank, (route, prob) in enumerate(zip(selected, display_probs), start=1):
        route["rank"] = rank
        route["display_probability"] = float(prob)
    return selected


def _estimate_combo_size(
    probs: torch.Tensor,
    *,
    max_combo_size: int,
    allow_empty: bool,
    min_nonempty: int,
    high_threshold: float,
    medium_threshold: float,
) -> int:
    if probs.numel() == 0 or max_combo_size <= 0:
        return 0
    prob_sum = float(probs.sum().item())
    n_high = int((probs >= high_threshold).sum().item())
    n_medium = int((probs >= medium_threshold).sum().item())
    est = max(int(round(prob_sum)), min(n_high, max_combo_size), min(n_medium, max_combo_size))
    if not allow_empty:
        est = max(est, min_nonempty)
    return max(0 if allow_empty else 1, min(est, max_combo_size))


def _candidate_size_order(
    *,
    expected_count: int,
    max_combo_size: int,
    allow_empty: bool,
    radius: int = 2,
) -> List[int]:
    if max_combo_size <= 0:
        return [0] if allow_empty else []
    base_sizes = set()
    if allow_empty:
        base_sizes.add(0)
    low = max(0 if allow_empty else 1, expected_count - max(0, radius))
    high = min(max_combo_size, expected_count + max(0, radius))
    for size in range(low, high + 1):
        base_sizes.add(size)
    return sorted(
        base_sizes,
        key=lambda size: (abs(size - expected_count), size),
    )


def _enumerate_candidate_combos(
    *,
    candidates: Sequence[Dict[str, Any]],
    logits: torch.Tensor,
    target_elements: Sequence[str],
    max_combo_size: int,
    beam_size: int,
    allow_empty: bool,
    require_coverage: bool,
    count_penalty_lambda: float,
    expected_count: int,
    prefer_nonempty: bool = False,
    empty_score_bias: float = 0.0,
    count_log_probs: Optional[torch.Tensor] = None,
) -> List[Dict[str, Any]]:
    candidate_count = len(candidates)
    if candidate_count == 0:
        return [{"indices": tuple(), "score": 0.0, "coverage_ok": not require_coverage}] if allow_empty else []

    top_k = min(beam_size, candidate_count)
    probs = torch.sigmoid(logits)
    top_indices = torch.topk(probs, k=top_k).indices.tolist()
    expected_count_value = float(expected_count)
    target_set = set(str(x) for x in target_elements)
    combos: List[Dict[str, Any]] = []

    if allow_empty:
        empty_penalty = -count_penalty_lambda * abs(expected_count_value) - float(empty_score_bias)
        combos.append({"indices": tuple(), "score": empty_penalty, "coverage_ok": not require_coverage})

    upper = max(1, min(max_combo_size, len(top_indices)))
    for size in _candidate_size_order(expected_count=expected_count, max_combo_size=upper, allow_empty=allow_empty):
        if size == 0:
            continue
        for combo in itertools.combinations(top_indices, size):
            combo_elements: set[str] = set()
            score = 0.0
            for idx in combo:
                combo_elements.update(str(x) for x in candidates[idx].get("elements", []))
                score += float(logits[idx].item())
            coverage_ok = target_set.issubset(combo_elements)
            if require_coverage and not coverage_ok:
                continue
            score -= count_penalty_lambda * abs(len(combo) - expected_count_value)
            if count_log_probs is not None and len(count_log_probs) > 0:
                count_idx = min(len(combo), len(count_log_probs) - 1)
                score += float(count_log_probs[count_idx].item())
            if prefer_nonempty and len(combo) > 0:
                score += 0.05
            combos.append({"indices": combo, "score": score, "coverage_ok": coverage_ok})

    if combos:
        combos.sort(key=lambda item: float(item["score"]), reverse=True)
        return combos[: max(DEFAULT_GENERATION_CANDIDATES, 12)]

    # Fallback: greedy coverage if exhaustive filtered everything out.
    if require_coverage:
        uncovered = set(target_set)
        greedy: List[int] = []
        for idx in top_indices:
            elems = set(str(x) for x in candidates[idx].get("elements", []))
            if elems & uncovered:
                greedy.append(idx)
                uncovered -= elems
            if not uncovered:
                break
        if greedy:
            return [{"indices": tuple(greedy), "score": sum(float(logits[idx].item()) for idx in greedy), "coverage_ok": not uncovered}]

    best_idx = int(top_indices[0])
    return [{"indices": (best_idx,), "score": float(logits[best_idx].item()), "coverage_ok": False}]


def assemble_routes_from_head_outputs(
    *,
    outputs: Dict[str, torch.Tensor],
    target_elements: Sequence[str],
    label_meta: Dict[str, Any],
    bucket_cfg: Dict[str, Any],
    raw_candidates: Sequence[Dict[str, Any]],
    adtv_candidates: Sequence[Dict[str, Any]],
    beam_size: int,
    num_return_sequences: int,
    max_adtv_count: int = 4,
    count_penalty_lambda: float = 0.25,
) -> List[Dict[str, Any]]:
    method_probs = torch.softmax(outputs["method_logits"][0], dim=0)
    method_rank = torch.argsort(method_probs, descending=True).tolist()
    raw_logits = outputs["raw_logits"][0].detach().cpu()
    adtv_logits = outputs["adtv_logits"][0].detach().cpu()
    raw_probs = torch.sigmoid(raw_logits)
    adtv_probs = torch.sigmoid(adtv_logits)
    raw_count_log_probs = None
    adtv_count_log_probs = None
    if "raw_count_logits" in outputs:
        raw_count_log_probs = torch.log_softmax(outputs["raw_count_logits"][0].detach().cpu(), dim=0)
    if "adtv_count_logits" in outputs:
        adtv_count_log_probs = torch.log_softmax(outputs["adtv_count_logits"][0].detach().cpu(), dim=0)

    max_raw_combo_size = min(max(len(target_elements) + 2, 1), max(1, min(beam_size, 8)))
    raw_expected_count = _estimate_combo_size(
        raw_probs,
        max_combo_size=max_raw_combo_size,
        allow_empty=False,
        min_nonempty=1 if len(target_elements) <= 1 else 2,
        high_threshold=0.50,
        medium_threshold=0.28,
    )
    adtv_expected_count = _estimate_combo_size(
        adtv_probs,
        max_combo_size=max_adtv_count,
        allow_empty=True,
        min_nonempty=0,
        high_threshold=0.35,
        medium_threshold=0.20,
    )
    if raw_count_log_probs is not None and raw_count_log_probs.numel() > 0:
        raw_count_prior = int(raw_count_log_probs.argmax().item())
        raw_expected_count = max(1, min(max_raw_combo_size, int(round(0.7 * raw_count_prior + 0.3 * raw_expected_count))))
    if adtv_count_log_probs is not None and adtv_count_log_probs.numel() > 0:
        adtv_count_prior = int(adtv_count_log_probs.argmax().item())
        adtv_expected_count = max(0, min(max_adtv_count, int(round(0.7 * adtv_count_prior + 0.3 * adtv_expected_count))))
    adtv_mass = float(adtv_probs.sum().item())
    adtv_top_prob = float(adtv_probs.max().item()) if adtv_probs.numel() else 0.0
    prefer_nonempty_adtv = adtv_expected_count > 0 and (adtv_mass >= 0.45 or adtv_top_prob >= 0.20)
    empty_adtv_bias = 0.15 if prefer_nonempty_adtv else 0.0

    raw_combos = _enumerate_candidate_combos(
        candidates=raw_candidates,
        logits=raw_logits,
        target_elements=target_elements,
        max_combo_size=max_raw_combo_size,
        beam_size=max(beam_size, DEFAULT_GENERATION_CANDIDATES),
        allow_empty=False,
        require_coverage=True,
        count_penalty_lambda=count_penalty_lambda,
        expected_count=raw_expected_count,
        count_log_probs=raw_count_log_probs,
    )
    adtv_combos = _enumerate_candidate_combos(
        candidates=adtv_candidates,
        logits=adtv_logits,
        target_elements=target_elements,
        max_combo_size=max_adtv_count,
        beam_size=max(beam_size // 2, 6),
        allow_empty=True,
        require_coverage=False,
        count_penalty_lambda=count_penalty_lambda,
        expected_count=adtv_expected_count,
        prefer_nonempty=prefer_nonempty_adtv,
        empty_score_bias=empty_adtv_bias,
        count_log_probs=adtv_count_log_probs,
    )

    raw_combos = raw_combos[: max(DEFAULT_GENERATION_CANDIDATES, 12)]
    adtv_combos = adtv_combos[: max(DEFAULT_GENERATION_CANDIDATES // 2, 8)]

    routes: List[Dict[str, Any]] = []
    method_limit = min(2, len(method_rank))
    for method_idx in method_rank[:method_limit]:
        method = label_meta["id_to_method"][int(method_idx)]
        method_score = float(torch.log(method_probs[int(method_idx)] + 1e-12).item())
        growth = _growth_from_logits(method, outputs, label_meta, bucket_cfg)

        for raw_combo in raw_combos:
            raw_reactants = [_reactant_record(raw_candidates[idx], "raw") for idx in raw_combo["indices"]]
            for adtv_combo in adtv_combos:
                adtv_reactants = [_reactant_record(adtv_candidates[idx], "adtv") for idx in adtv_combo["indices"]]
                reactants = raw_reactants + adtv_reactants
                coverage_ok = reactants_cover_target_elements(reactants, target_elements)
                score = method_score + float(raw_combo["score"]) + float(adtv_combo["score"])
                routes.append(
                    {
                        "method": method,
                        "raw_reactants": raw_reactants,
                        "adtv_reactants": adtv_reactants,
                        "growth": growth,
                        "score": score,
                        "element_coverage_ok": coverage_ok,
                    }
                )

    routes.sort(key=lambda item: float(item["score"]), reverse=True)
    valid_first = [route for route in routes if route["element_coverage_ok"]]
    candidate_routes = valid_first if valid_first else routes
    return dedupe_and_select_routes(
        candidate_routes[: max(DEFAULT_GENERATION_CANDIDATES * 2, 40)],
        final_count=num_return_sequences,
    )


def _route_to_jsonl_record(formula: str, formula_std: str, route: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "formula": formula,
        "formula_std": formula_std,
        "rank": int(route["rank"]),
        "display_probability": float(route["display_probability"]),
        "method": str(route["method"]),
        "raw_reactants": route["raw_reactants"],
        "adtv_reactants": route["adtv_reactants"],
        "growth": route["growth"],
    }


def _route_to_paragraph(route: Dict[str, Any]) -> str:
    raw_text = "、".join(item["name"] for item in route["raw_reactants"]) if route["raw_reactants"] else "无"
    adtv_text = "、".join(item["name"] for item in route["adtv_reactants"]) if route["adtv_reactants"] else "无"
    prob_text = f"{float(route['display_probability']):.4f}"
    if route["method"] == "Flux":
        temp_text = f"T_s 约为 {route['growth']['T_s']} C，T_e 约为 {route['growth']['T_e']} C"
    else:
        temp_text = f"T_src 约为 {route['growth']['T_src']} C，T_crys 约为 {route['growth']['T_crys']} C"
    if route["growth"].get("dur") is None:
        dur_text = "时长未给出明确预测"
    else:
        dur_text = f"时长约为 {route['growth']['dur']} h"
    return (
        f"候选路线 {route['rank']}：模型推荐采用 {route['method']} 方法，"
        f"raw 原料为 {raw_text}，添加剂为 {adtv_text}；"
        f"温度条件预测为 {temp_text}，{dur_text}。"
        f"该路线在候选列表中的归一化显示概率为 {prob_text}。"
    )


def generate_routes_with_context(
    *,
    formula: str,
    beam_size: int,
    num_return_sequences: int,
    context: PredictionContext,
    max_adtv_count: int = 4,
    count_penalty_lambda: float = 0.25,
) -> Dict[str, Any]:
    if num_return_sequences <= 0:
        raise ValueError("num_return_sequences must be positive")

    formula_std = normalize_formula_candidate(formula)
    if not formula_std or parse_composition(formula_std) is None:
        raise ValueError(f"formula is not parseable after normalization: {formula}")

    target_elements = ordered_elements_from_formula(formula_std)
    target_tensor = _encode_formula_target(formula_std, context).unsqueeze(0).to(context.device)
    target_pad_mask = torch.zeros((1, target_tensor.size(1)), dtype=torch.bool, device=context.device)

    with torch.no_grad():
        outputs = context.model(
            target_tensor,
            target_pad_mask=target_pad_mask,
            raw_candidate_descriptors=context.raw_candidate_descriptors,
            adtv_candidate_descriptors=context.adtv_candidate_descriptors,
        )
    selected = assemble_routes_from_head_outputs(
        outputs=outputs,
        target_elements=target_elements,
        label_meta=context.label_meta,
        bucket_cfg=context.bucket_cfg,
        raw_candidates=context.raw_candidates,
        adtv_candidates=context.adtv_candidates,
        beam_size=beam_size,
        num_return_sequences=num_return_sequences,
        max_adtv_count=max_adtv_count,
        count_penalty_lambda=count_penalty_lambda,
    )

    return {
        "formula": formula,
        "formula_std": formula_std,
        "target_elements": target_elements,
        "device": context.device,
        "checkpoint": context.checkpoint_path,
        "beam_size": beam_size,
        "num_return_sequences": num_return_sequences,
        "routes": selected,
    }


def predict_routes(*, formula: str, beam_size: int, num_return_sequences: int, context: PredictionContext) -> Dict[str, Any]:
    payload = generate_routes_with_context(
        formula=formula,
        beam_size=beam_size,
        num_return_sequences=num_return_sequences,
        context=context,
    )
    jsonl_records = [
        _route_to_jsonl_record(payload["formula"], payload["formula_std"], route)
        for route in payload["routes"]
    ]
    paragraphs = [_route_to_paragraph(route) for route in payload["routes"]]
    return {
        **payload,
        "jsonl_records": jsonl_records,
        "paragraphs": paragraphs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="v3.0.2 route prediction from formula")
    parser.add_argument("--formula", type=str, required=True)
    parser.add_argument("--run-name", type=str, default="v3.0.2")
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--beam-size", type=int, default=20)
    parser.add_argument("--num-return-sequences", type=int, default=3)
    args = parser.parse_args()

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    context = load_prediction_context(run_name=args.run_name, checkpoint=args.checkpoint, device=device)
    result = predict_routes(
        formula=args.formula,
        beam_size=int(args.beam_size),
        num_return_sequences=int(args.num_return_sequences),
        context=context,
    )
    for row in result["jsonl_records"]:
        print(json.dumps(row, ensure_ascii=False))
    print()
    for paragraph in result["paragraphs"]:
        print(paragraph)


if __name__ == "__main__":
    main()
