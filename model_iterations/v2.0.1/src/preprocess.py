from __future__ import annotations

import argparse
import json
import shutil
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from library import (
    DATA_CLEANED_DIR,
    DATA_RAW_DIR,
    DATA_ROUTES_DIR,
    DATA_SPLITS_DIR,
    DEFAULT_EXTERNAL_INPUT,
    DUR_BIN_SIZE,
    FEATURES_DIR,
    LIB_CONFIG_DIR,
    LIB_RAW_DIR,
    REPORTS_DIR,
    ROUTE_SPECIAL_TOKENS,
    SPECIAL_INPUT_TOKENS,
    SPECIAL_OUTPUT_TOKENS,
    TEMP_BIN_SIZE,
    TEMP_MAX,
    TEMP_MIN,
    all_group_tokens,
    all_period_tokens,
    all_z_tokens,
    build_element_table_payload,
    build_formula_object_schema_payload,
    build_reactant_catalog,
    build_stoich_vocab_payload,
    build_vocab,
    canonical_formula_to_entries,
    canonicalize_formula,
    ensure_v2_dirs,
    group_split_by_formula,
    normalize_formula_candidate,
    normalize_growth,
    normalize_growth_structure,
    normalize_method,
    normalize_reactants,
    ordered_elements_from_formula,
    parse_composition,
    reactants_cover_target_elements,
    route_token_meta,
    save_json,
    serialize_route,
    split_reactants_by_type,
    stoich_token,
    tokenize_formula,
    write_jsonl,
    read_jsonl,
)


def _sort_stoich_tokens(tokens: Sequence[str]) -> List[str]:
    def _key(token: str) -> tuple[Decimal, str]:
        value = token.split("_", 1)[1]
        return (Decimal(value), token)

    return sorted(set(str(token) for token in tokens), key=_key)


def _collect_stoich_tokens(formulas: Sequence[str]) -> List[str]:
    collected: List[str] = []
    for formula in formulas:
        entries = canonical_formula_to_entries(formula)
        if not entries:
            continue
        collected.extend(stoich_token(str(entry["stoich"])) for entry in entries)
    collected.extend(stoich_token(str(i)) for i in range(1, 100))
    return _sort_stoich_tokens(collected)


def _formula_vocab_seed_sequences(stoich_tokens: Sequence[str]) -> List[List[str]]:
    return [
        ["[ELEM]", "[/ELEM]"],
        list(all_group_tokens()),
        list(all_period_tokens()),
        list(all_z_tokens()),
        list(stoich_tokens),
    ]


def _normalize_structure_record(rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    method = normalize_method(rec.get("method"))
    if not method:
        return None

    formula_raw = str(rec.get("formula", "")).strip()
    formula_normalized = normalize_formula_candidate(formula_raw)
    formula_canonical = canonicalize_formula(formula_raw)
    if not formula_canonical or parse_composition(formula_canonical) is None:
        return None

    formula_tokens = tokenize_formula(formula_canonical)
    if not formula_tokens:
        return None

    growth = normalize_growth_structure(method, rec.get("growth", {}))
    if growth is None:
        return None

    reactants = normalize_reactants(rec.get("reactants", []), formula_canonical)
    if not reactants:
        return None
    raw_reactants, adtv_reactants = split_reactants_by_type(reactants)

    target_elements = ordered_elements_from_formula(formula_canonical)
    if not target_elements:
        return None

    return {
        "sample_id": str(rec.get("sample_id", "")).strip(),
        "formula": formula_raw,
        "formula_normalized": formula_normalized,
        "formula_std": formula_canonical,
        "formula_canonical": formula_canonical,
        "formula_tokens": formula_tokens,
        "formula_object_tokens": formula_tokens,
        "target_elements": target_elements,
        "method": method,
        "reactants": reactants,
        "raw_reactants": raw_reactants,
        "adtv_reactants": adtv_reactants,
        "growth": growth,
    }


def _build_supervised_record(structure_row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    growth = normalize_growth(structure_row["method"], structure_row["growth"])
    if growth is None:
        return None
    if not reactants_cover_target_elements(
        structure_row["reactants"],
        structure_row["target_elements"],
    ):
        return None
    route_tokens = serialize_route(structure_row["method"], structure_row["reactants"], growth)
    return {
        **structure_row,
        "growth": growth,
        "route_tokens": route_tokens,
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
    supervised_rows: List[Dict[str, Any]] = []
    stats = {
        "n_input": len(raw_rows),
        "n_structure_legal": 0,
        "n_supervised_legal": 0,
        "drop_invalid_method": 0,
        "drop_unparseable_formula": 0,
        "drop_invalid_growth_structure": 0,
        "drop_invalid_reactants": 0,
        "drop_empty_formula_tokens": 0,
        "drop_supervision_incomplete_or_out_of_range": 0,
        "drop_supervision_element_uncovered": 0,
        "n_structure_element_covered": 0,
        "n_structure_element_uncovered": 0,
        "n_supervised_element_covered": 0,
        "n_supervised_element_uncovered": 0,
        "max_formula_token_length": 0,
        "max_route_token_length": 0,
    }

    for rec in raw_rows:
        method = normalize_method(rec.get("method"))
        if not method:
            stats["drop_invalid_method"] += 1
            continue
        formula_canonical = canonicalize_formula(rec.get("formula"))
        if not formula_canonical or parse_composition(formula_canonical) is None:
            stats["drop_unparseable_formula"] += 1
            continue
        growth = normalize_growth_structure(method, rec.get("growth", {}))
        if growth is None:
            stats["drop_invalid_growth_structure"] += 1
            continue
        reactants = normalize_reactants(rec.get("reactants", []), formula_canonical)
        if not reactants:
            stats["drop_invalid_reactants"] += 1
            continue
        raw_reactants, adtv_reactants = split_reactants_by_type(reactants)
        formula_tokens = tokenize_formula(formula_canonical)
        if not formula_tokens:
            stats["drop_empty_formula_tokens"] += 1
            continue
        target_elements = ordered_elements_from_formula(formula_canonical)
        reactant_covers_target = reactants_cover_target_elements(reactants, target_elements)
        structure_row = {
            "sample_id": str(rec.get("sample_id", "")).strip(),
            "formula": str(rec.get("formula", "")).strip(),
            "formula_normalized": normalize_formula_candidate(rec.get("formula")),
            "formula_std": formula_canonical,
            "formula_canonical": formula_canonical,
            "formula_tokens": formula_tokens,
            "formula_object_tokens": formula_tokens,
            "target_elements": target_elements,
            "method": method,
            "reactants": reactants,
            "raw_reactants": raw_reactants,
            "adtv_reactants": adtv_reactants,
            "growth": growth,
            "reactant_covers_target": reactant_covers_target,
        }
        stats["max_formula_token_length"] = max(stats["max_formula_token_length"], len(formula_tokens))
        structure_rows.append(structure_row)
        if reactant_covers_target:
            stats["n_structure_element_covered"] += 1
        else:
            stats["n_structure_element_uncovered"] += 1

        supervised_row = _build_supervised_record(structure_row)
        if supervised_row is None:
            if not reactant_covers_target:
                stats["drop_supervision_element_uncovered"] += 1
            else:
                stats["drop_supervision_incomplete_or_out_of_range"] += 1
            continue
        stats["max_route_token_length"] = max(stats["max_route_token_length"], len(supervised_row["route_tokens"]))
        supervised_rows.append(supervised_row)
        if reactant_covers_target:
            stats["n_supervised_element_covered"] += 1
        else:
            stats["n_supervised_element_uncovered"] += 1

    stats["n_structure_legal"] = len(structure_rows)
    stats["n_supervised_legal"] = len(supervised_rows)
    stats["n_kept"] = len(supervised_rows)

    structure_cleaned_path = DATA_CLEANED_DIR / "structure_legal_samples.cleaned.jsonl"
    supervised_cleaned_path = DATA_CLEANED_DIR / "supervised_samples.cleaned.jsonl"
    cleaned_path = DATA_CLEANED_DIR / "complete_samples.cleaned.jsonl"
    routes_path = DATA_ROUTES_DIR / "all_routes.tokenized.jsonl"
    train_path = DATA_SPLITS_DIR / "train.tokenized.jsonl"
    val_path = DATA_SPLITS_DIR / "val.tokenized.jsonl"

    write_jsonl(structure_cleaned_path, structure_rows)
    write_jsonl(supervised_cleaned_path, supervised_rows)
    write_jsonl(cleaned_path, supervised_rows)
    write_jsonl(routes_path, supervised_rows)

    train_rows, val_rows = group_split_by_formula(supervised_rows, val_ratio=val_ratio, seed=split_seed)
    write_jsonl(train_path, train_rows)
    write_jsonl(val_path, val_rows)

    all_formula_strings = [rec["formula_canonical"] for rec in structure_rows]
    all_formula_strings.extend(
        reactant["name"]
        for rec in structure_rows
        for reactant in rec.get("reactants", [])
    )
    stoich_tokens = _collect_stoich_tokens(all_formula_strings)
    formula_seed_sequences = _formula_vocab_seed_sequences(stoich_tokens)

    input_vocab = build_vocab(
        (
            seq
            for seq in (
                formula_seed_sequences
                + [rec["formula_tokens"] for rec in structure_rows]
            )
        ),
        SPECIAL_INPUT_TOKENS,
    )
    output_vocab = build_vocab(
        (
            seq
            for seq in (
                formula_seed_sequences
                + [rec["route_tokens"] for rec in supervised_rows]
            )
        ),
        SPECIAL_OUTPUT_TOKENS + ROUTE_SPECIAL_TOKENS,
    )
    token_meta = route_token_meta(supervised_rows, stoich_tokens=stoich_tokens)
    reactant_element_map = {
        str(reactant["name"]): list(reactant["elements"])
        for rec in structure_rows
        for reactant in rec["reactants"]
    }
    legal_raw_reactants = build_reactant_catalog(structure_rows, reactant_type="raw")
    legal_additives = build_reactant_catalog(structure_rows, reactant_type="adtv")
    element_table_payload = build_element_table_payload()
    stoich_vocab_payload = build_stoich_vocab_payload(stoich_tokens)
    formula_schema_payload = build_formula_object_schema_payload(stoich_tokens)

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
    save_json(LIB_CONFIG_DIR / "element_table.json", element_table_payload)
    save_json(LIB_CONFIG_DIR / "stoich_vocab.json", stoich_vocab_payload)
    save_json(LIB_CONFIG_DIR / "formula_object_schema.json", formula_schema_payload)
    save_json(LIB_RAW_DIR / "reactant_element_map.json", reactant_element_map)
    save_json(LIB_RAW_DIR / "legal_raw_reactants.json", legal_raw_reactants)
    save_json(LIB_RAW_DIR / "legal_additives.json", legal_additives)
    save_json(
        REPORTS_DIR / "preprocess_stats.json",
        {
            **stats,
            "n_legal_raw_reactants": len(legal_raw_reactants),
            "n_legal_additives": len(legal_additives),
            "n_train": len(train_rows),
            "n_val": len(val_rows),
            "input_path": str(src_path),
            "snapshot_path": str(snapshot_path),
            "structure_cleaned_path": str(structure_cleaned_path),
            "supervised_cleaned_path": str(supervised_cleaned_path),
        },
    )

    return {
        "input_path": str(src_path),
        "snapshot_path": str(snapshot_path),
        "structure_cleaned_path": str(structure_cleaned_path),
        "supervised_cleaned_path": str(supervised_cleaned_path),
        "cleaned_path": str(cleaned_path),
        "routes_path": str(routes_path),
        "train_path": str(train_path),
        "val_path": str(val_path),
        "n_structure_legal": len(structure_rows),
        "n_supervised_legal": len(supervised_rows),
        "n_kept": len(supervised_rows),
        "n_train": len(train_rows),
        "n_val": len(val_rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="v2.0.1 preprocess: canonicalize formulas, tokenize object fields, split, build vocab")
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
