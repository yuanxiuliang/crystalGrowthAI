from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

from library import (
    DATA_CLEANED_DIR,
    DATA_RAW_DIR,
    DATA_ROUTES_DIR,
    DATA_SPLITS_DIR,
    DEFAULT_EXTERNAL_INPUT,
    FEATURES_DIR,
    LIB_CONFIG_DIR,
    LIB_RAW_DIR,
    REPORTS_DIR,
    ROUTE_SPECIAL_TOKENS,
    bucket_duration,
    bucket_temperature,
    all_temperature_bin_tokens,
    SPECIAL_INPUT_TOKENS,
    SPECIAL_OUTPUT_TOKENS,
    TEMP_BIN_SIZE,
    TEMP_MAX,
    TEMP_MIN,
    DUR_BIN_SIZE,
    build_vocab,
    build_reactant_catalog,
    ensure_v2_dirs,
    group_split_by_formula,
    normalize_formula_candidate,
    normalize_method,
    normalize_optional_float,
    normalize_growth_structure,
    normalize_reactants,
    ordered_elements_from_formula,
    parse_composition,
    read_jsonl,
    reactants_cover_target_elements,
    save_json,
    serialize_route,
    split_reactants_by_type,
    tokenize_formula,
    write_jsonl,
)

FORCED_INTEGER_INPUT_TOKENS = [str(i) for i in range(1, 100)]

TEMP_SLOT_ORDER = {
    "Flux": ("T_s", "T_e"),
    "CVT": ("T_src", "T_crys"),
}

TEMP_SLOT_WRAPPERS = {
    "T_s": ("<T_s>", "</T_s>"),
    "T_e": ("<T_e>", "</T_e>"),
    "T_src": ("<T_src>", "</T_src>"),
    "T_crys": ("<T_crys>", "</T_crys>"),
}

LOSS_TAGS = [
    "scaffold",
    "react",
    "temp_numeric",
    "temp_null",
    "dur_numeric",
    "dur_null",
    "ignore",
]


def _classify_temp_value(value: Any) -> Dict[str, Any]:
    ok, parsed = normalize_optional_float(value)
    if not ok:
        return {"status": "invalid", "value": None, "token": "[NULL]"}
    if parsed is None:
        return {"status": "null", "value": None, "token": "[NULL]"}
    token = bucket_temperature(parsed)
    if token is None:
        return {"status": "numeric_out_of_range", "value": float(parsed), "token": "[NULL]"}
    return {"status": "numeric_in_range", "value": float(parsed), "token": token}


def _classify_duration_value(value: Any) -> Dict[str, Any]:
    ok, parsed = normalize_optional_float(value)
    if not ok:
        return {"status": "invalid", "value": None, "token": "[NULL]"}
    if parsed is None:
        return {"status": "null", "value": None, "token": "[NULL]"}
    if parsed < 0:
        return {"status": "numeric_out_of_range", "value": float(parsed), "token": "[NULL]"}
    return {"status": "numeric_in_range", "value": float(parsed), "token": bucket_duration(float(parsed))}


def _classify_growth(method: str, growth: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if method == "Flux":
        if not isinstance(growth, dict):
            return None
        slots = TEMP_SLOT_ORDER["Flux"]
        field_states = {
            slots[0]: _classify_temp_value(growth.get(slots[0])),
            slots[1]: _classify_temp_value(growth.get(slots[1])),
            "dur": _classify_duration_value(growth.get("dur")),
        }
        return {
            "slot_order": list(slots),
            "fields": field_states,
        }
    if method == "CVT":
        if not isinstance(growth, dict):
            return None
        slots = TEMP_SLOT_ORDER["CVT"]
        field_states = {
            slots[0]: _classify_temp_value(growth.get(slots[0])),
            slots[1]: _classify_temp_value(growth.get(slots[1])),
            "dur": _classify_duration_value(growth.get("dur")),
        }
        return {
            "slot_order": list(slots),
            "fields": field_states,
        }
    return None


def _build_loss_tags(
    *,
    method: str,
    route_tokens: List[str],
    growth_state: Dict[str, Any],
    route_sample: bool,
) -> List[str]:
    tags: List[str] = []
    idx = 1
    tags.append("scaffold")  # method token
    idx += 1

    while idx < len(route_tokens):
        token = route_tokens[idx]
        if token == "[END_REACTS]":
            tags.append("react" if route_sample else "ignore")
            idx += 1
            break
        if token != "[REACT]":
            raise ValueError(f"unexpected token in react block: {token}")
        tags.append("react" if route_sample else "ignore")
        idx += 1
        tags.append("react" if route_sample else "ignore")
        idx += 1
        if route_tokens[idx] != "[TYPE]":
            raise ValueError(f"expected [TYPE], got {route_tokens[idx]}")
        tags.append("react" if route_sample else "ignore")
        idx += 1
        tags.append("react" if route_sample else "ignore")
        idx += 1
        if route_tokens[idx] != "[/TYPE]":
            raise ValueError(f"expected [/TYPE], got {route_tokens[idx]}")
        tags.append("react" if route_sample else "ignore")
        idx += 1
        if route_tokens[idx] != "[/REACT]":
            raise ValueError(f"expected [/REACT], got {route_tokens[idx]}")
        tags.append("react" if route_sample else "ignore")
        idx += 1

    temp_slots = growth_state["slot_order"]
    for slot in temp_slots:
        expected_open, expected_close = TEMP_SLOT_WRAPPERS[slot]
        if route_tokens[idx] != expected_open:
            raise ValueError(f"expected {expected_open}, got {route_tokens[idx]}")
        tags.append("scaffold")
        idx += 1
        state = growth_state["fields"][slot]["status"]
        if state == "numeric_in_range":
            tags.append("temp_numeric")
        elif state == "null":
            tags.append("temp_null")
        else:
            tags.append("ignore")
        idx += 1
        if route_tokens[idx] != expected_close:
            raise ValueError(f"expected {expected_close}, got {route_tokens[idx]}")
        tags.append("scaffold")
        idx += 1

    if route_tokens[idx] != "<dur>":
        raise ValueError(f"expected <dur>, got {route_tokens[idx]}")
    tags.append("scaffold")
    idx += 1
    dur_state = growth_state["fields"]["dur"]["status"]
    if dur_state == "numeric_in_range":
        tags.append("dur_numeric")
    elif dur_state == "null":
        tags.append("dur_null")
    else:
        tags.append("ignore")
    idx += 1
    if route_tokens[idx] != "</dur>":
        raise ValueError(f"expected </dur>, got {route_tokens[idx]}")
    tags.append("scaffold")
    idx += 1
    if route_tokens[idx] != "[EOS]":
        raise ValueError(f"expected [EOS], got {route_tokens[idx]}")
    tags.append("scaffold")
    idx += 1

    if idx != len(route_tokens):
        raise ValueError(f"unexpected trailing route tokens: {route_tokens[idx:]}")
    if len(tags) != len(route_tokens) - 1:
        raise ValueError("loss_tag_seq and route_tokens are misaligned")
    return tags


def _normalize_structure_record(rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    method = normalize_method(rec.get("method"))
    if not method:
        return None

    formula_std = normalize_formula_candidate(rec.get("formula"))
    if not formula_std or parse_composition(formula_std) is None:
        return None

    formula_tokens = tokenize_formula(formula_std)
    if not formula_tokens:
        return None

    growth = normalize_growth_structure(method, rec.get("growth", {}))
    if growth is None:
        return None

    reactants = normalize_reactants(rec.get("reactants", []), formula_std)
    if not reactants:
        return None
    raw_reactants, adtv_reactants = split_reactants_by_type(reactants)

    target_elements = ordered_elements_from_formula(formula_std)
    if not target_elements:
        return None

    return {
        "sample_id": str(rec.get("sample_id", "")).strip(),
        "formula": str(rec.get("formula", "")).strip(),
        "formula_std": formula_std,
        "formula_tokens": formula_tokens,
        "target_elements": target_elements,
        "method": method,
        "reactants": reactants,
        "raw_reactants": raw_reactants,
        "adtv_reactants": adtv_reactants,
        "growth": growth,
    }


def _build_trainable_record(structure_row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    growth = structure_row["growth"]
    if not isinstance(growth, dict):
        return None
    growth_state = _classify_growth(structure_row["method"], growth)
    if growth_state is None:
        return None
    route_tokens = serialize_route(structure_row["method"], structure_row["reactants"], growth)
    route_sample = reactants_cover_target_elements(
        structure_row["reactants"],
        structure_row["target_elements"],
    )
    loss_tag_seq = _build_loss_tags(
        method=structure_row["method"],
        route_tokens=route_tokens,
        growth_state=growth_state,
        route_sample=route_sample,
    )
    return {
        **structure_row,
        "growth_state": growth_state,
        "route_tokens": route_tokens,
        "loss_tag_seq": loss_tag_seq,
        "is_route_sample": route_sample,
    }


def run_preprocess(
    *,
    input_path: str | None = None,
    val_ratio: float = 0.15,
    split_seed: int = 42,
) -> Dict[str, Any]:
    ensure_v2_dirs()
    src_path = Path(input_path) if input_path else DEFAULT_EXTERNAL_INPUT
    if not src_path.exists():
        raise FileNotFoundError(f"input jsonl not found: {src_path}")

    snapshot_path = DATA_RAW_DIR / src_path.name
    if snapshot_path.resolve() != src_path.resolve():
        shutil.copyfile(src_path, snapshot_path)

    raw_rows = read_jsonl(src_path)
    structure_rows: List[Dict[str, Any]] = []
    trainable_rows: List[Dict[str, Any]] = []
    route_rows: List[Dict[str, Any]] = []
    stats = {
        "n_input": len(raw_rows),
        "n_structure_legal": 0,
        "n_trainable": 0,
        "n_route": 0,
        "drop_invalid_method": 0,
        "drop_unparseable_formula": 0,
        "drop_invalid_growth_structure": 0,
        "drop_invalid_reactants": 0,
        "drop_empty_formula_tokens": 0,
        "n_structure_element_covered": 0,
        "n_structure_element_uncovered": 0,
        "n_trainable_element_covered": 0,
        "n_trainable_element_uncovered": 0,
        "n_route_element_covered": 0,
        "n_route_element_uncovered": 0,
    }

    for rec in raw_rows:
        method = normalize_method(rec.get("method"))
        if not method:
            stats["drop_invalid_method"] += 1
            continue
        formula_std = normalize_formula_candidate(rec.get("formula"))
        if not formula_std or parse_composition(formula_std) is None:
            stats["drop_unparseable_formula"] += 1
            continue
        growth = normalize_growth_structure(method, rec.get("growth", {}))
        if growth is None:
            stats["drop_invalid_growth_structure"] += 1
            continue
        reactants = normalize_reactants(rec.get("reactants", []), formula_std)
        if not reactants:
            stats["drop_invalid_reactants"] += 1
            continue
        raw_reactants, adtv_reactants = split_reactants_by_type(reactants)
        formula_tokens = tokenize_formula(formula_std)
        if not formula_tokens:
            stats["drop_empty_formula_tokens"] += 1
            continue
        target_elements = ordered_elements_from_formula(formula_std)
        reactant_covers_target = reactants_cover_target_elements(reactants, target_elements)
        structure_row = {
            "sample_id": str(rec.get("sample_id", "")).strip(),
            "formula": str(rec.get("formula", "")).strip(),
            "formula_std": formula_std,
            "formula_tokens": formula_tokens,
            "target_elements": target_elements,
            "method": method,
            "reactants": reactants,
            "raw_reactants": raw_reactants,
            "adtv_reactants": adtv_reactants,
            "growth": growth,
            "reactant_covers_target": reactant_covers_target,
        }
        structure_rows.append(structure_row)
        if reactant_covers_target:
            stats["n_structure_element_covered"] += 1
        else:
            stats["n_structure_element_uncovered"] += 1

        trainable_row = _build_trainable_record(structure_row)
        if trainable_row is None:
            continue
        trainable_rows.append(trainable_row)
        if reactant_covers_target:
            stats["n_trainable_element_covered"] += 1
            route_rows.append(trainable_row)
            stats["n_route_element_covered"] += 1
        else:
            stats["n_trainable_element_uncovered"] += 1
            stats["n_route_element_uncovered"] += 1

    stats["n_structure_legal"] = len(structure_rows)
    stats["n_trainable"] = len(trainable_rows)
    stats["n_route"] = len(route_rows)
    stats["n_kept"] = len(trainable_rows)

    structure_cleaned_path = DATA_CLEANED_DIR / "structure_legal_samples.cleaned.jsonl"
    trainable_cleaned_path = DATA_CLEANED_DIR / "trainable_samples.cleaned.jsonl"
    route_cleaned_path = DATA_CLEANED_DIR / "route_samples.cleaned.jsonl"
    cleaned_path = DATA_CLEANED_DIR / "complete_samples.cleaned.jsonl"
    routes_path = DATA_ROUTES_DIR / "all_routes.tokenized.jsonl"
    train_legal_path = DATA_SPLITS_DIR / "train.legal.tokenized.jsonl"
    val_legal_path = DATA_SPLITS_DIR / "val.legal.tokenized.jsonl"
    train_route_path = DATA_SPLITS_DIR / "train.route.tokenized.jsonl"
    val_route_path = DATA_SPLITS_DIR / "val.route.tokenized.jsonl"

    write_jsonl(structure_cleaned_path, structure_rows)
    write_jsonl(trainable_cleaned_path, trainable_rows)
    write_jsonl(route_cleaned_path, route_rows)
    write_jsonl(cleaned_path, route_rows)
    write_jsonl(routes_path, route_rows)

    train_legal_rows, val_legal_rows = group_split_by_formula(trainable_rows, val_ratio=val_ratio, seed=split_seed)
    train_route_rows = [rec for rec in train_legal_rows if rec.get("is_route_sample")]
    val_route_rows = [rec for rec in val_legal_rows if rec.get("is_route_sample")]
    write_jsonl(train_legal_path, train_legal_rows)
    write_jsonl(val_legal_path, val_legal_rows)
    write_jsonl(train_route_path, train_route_rows)
    write_jsonl(val_route_path, val_route_rows)
    # Backward-compatible aliases for older scripts.
    write_jsonl(DATA_SPLITS_DIR / "train.tokenized.jsonl", train_legal_rows)
    write_jsonl(DATA_SPLITS_DIR / "val.tokenized.jsonl", val_legal_rows)

    input_vocab = build_vocab(
        ([*FORCED_INTEGER_INPUT_TOKENS], *(rec["formula_tokens"] for rec in structure_rows)),
        SPECIAL_INPUT_TOKENS,
    )
    output_vocab = build_vocab(
        (
            [*all_temperature_bin_tokens()],
            *[rec["route_tokens"] for rec in trainable_rows],
            *[[reactant["name"]] for rec in structure_rows for reactant in rec["reactants"]],
        ),
        SPECIAL_OUTPUT_TOKENS + ROUTE_SPECIAL_TOKENS,
    )
    token_meta = {
        "reagent_tokens": sorted({r["name"] for rec in structure_rows for r in rec["reactants"]}),
        "temp_tokens": all_temperature_bin_tokens(),
        "dur_tokens": sorted(
            {
                token
                for rec in trainable_rows
                for token in rec["route_tokens"]
                if token.startswith("DUR_BIN_")
            }
        ),
        "type_tokens": ["raw", "adtv"],
        "method_tokens": ["[FLUX]", "[CVT]"],
    }
    reactant_element_map = {
        reactant["name"]: reactant["elements"]
        for rec in structure_rows
        for reactant in rec["reactants"]
    }
    legal_raw_reactants = build_reactant_catalog(structure_rows, reactant_type="raw")
    legal_additives = build_reactant_catalog(structure_rows, reactant_type="adtv")

    save_json(FEATURES_DIR / "input_vocab.json", input_vocab)
    save_json(FEATURES_DIR / "output_vocab.json", output_vocab)
    save_json(LIB_CONFIG_DIR / "token_meta.json", token_meta)
    save_json(
        LIB_CONFIG_DIR / "bucket_config.json",
        {
            "temp_min": TEMP_MIN,
            "temp_max": TEMP_MAX,
            "temp_bin_size": TEMP_BIN_SIZE,
            "dur_bin_size": DUR_BIN_SIZE,
        },
    )
    save_json(LIB_RAW_DIR / "reactant_element_map.json", reactant_element_map)
    save_json(LIB_RAW_DIR / "legal_raw_reactants.json", legal_raw_reactants)
    save_json(LIB_RAW_DIR / "legal_additives.json", legal_additives)
    save_json(
        REPORTS_DIR / "preprocess_stats.json",
        {
            **stats,
            "n_supervised_legal": len(trainable_rows),
            "n_legal_raw_reactants": len(legal_raw_reactants),
            "n_legal_additives": len(legal_additives),
            "n_train_legal": len(train_legal_rows),
            "n_val_legal": len(val_legal_rows),
            "n_train_route": len(train_route_rows),
            "n_val_route": len(val_route_rows),
            "input_path": str(src_path),
            "snapshot_path": str(snapshot_path),
            "structure_cleaned_path": str(structure_cleaned_path),
            "trainable_cleaned_path": str(trainable_cleaned_path),
            "route_cleaned_path": str(route_cleaned_path),
        },
    )

    return {
        "input_path": str(src_path),
        "snapshot_path": str(snapshot_path),
        "structure_cleaned_path": str(structure_cleaned_path),
        "trainable_cleaned_path": str(trainable_cleaned_path),
        "route_cleaned_path": str(route_cleaned_path),
        "cleaned_path": str(cleaned_path),
        "routes_path": str(routes_path),
        "train_legal_path": str(train_legal_path),
        "val_legal_path": str(val_legal_path),
        "train_route_path": str(train_route_path),
        "val_route_path": str(val_route_path),
        "train_path": str(train_legal_path),
        "val_path": str(val_legal_path),
        "n_structure_legal": len(structure_rows),
        "n_trainable": len(trainable_rows),
        "n_supervised_legal": len(trainable_rows),
        "n_route": len(route_rows),
        "n_kept": len(trainable_rows),
        "n_train_legal": len(train_legal_rows),
        "n_val_legal": len(val_legal_rows),
        "n_train_route": len(train_route_rows),
        "n_val_route": len(val_route_rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="v2 preprocess: clean, tokenize, split, build vocab")
    parser.add_argument("--input", type=str, default=str(DEFAULT_EXTERNAL_INPUT))
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--split-seed", type=int, default=42)
    args = parser.parse_args()

    info = run_preprocess(
        input_path=args.input,
        val_ratio=float(args.val_ratio),
        split_seed=int(args.split_seed),
    )
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
