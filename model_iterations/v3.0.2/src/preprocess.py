from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from library import (
    DATA_CLEANED_DIR,
    DATA_OBJECTS_DIR,
    DATA_RAW_DIR,
    DATA_SPLITS_DIR,
    DEFAULT_EXTERNAL_INPUT,
    DEFAULT_MAX_FORMULA_ELEMS,
    DUR_BIN_SIZE,
    FEATURES_DIR,
    LIB_CANDIDATES_DIR,
    LIB_CHEM_DIR,
    LIB_CONFIG_DIR,
    REPORTS_DIR,
    TEMP_BIN_SIZE,
    TEMP_MAX,
    TEMP_MIN,
    bootstrap_v3_mapping_assets,
    build_label_meta,
    bucket_duration,
    bucket_temperature,
    build_descriptor_from_object_sequence,
    build_element_property_table,
    build_reactant_catalog,
    candidate_object_record,
    collect_all_formula_symbols,
    compute_normalization_stats,
    ensure_v3_dirs,
    formula_to_element_objects,
    group_split_by_formula,
    load_json,
    normalize_formula_candidate,
    normalize_growth,
    normalize_growth_structure,
    normalize_method,
    normalize_reactants,
    normalized_descriptor_from_object_sequence,
    ordered_elements_from_formula,
    parse_composition,
    read_jsonl,
    reactants_cover_target_elements,
    save_json,
    save_torch,
    split_reactants_by_type,
    write_jsonl,
)


def _normalize_structure_record(rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    method = normalize_method(rec.get("method"))
    if not method:
        return None

    formula_std = normalize_formula_candidate(rec.get("formula"))
    if not formula_std or parse_composition(formula_std) is None:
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
    if not reactants_cover_target_elements(structure_row["reactants"], structure_row["target_elements"]):
        return None
    return {**structure_row, "growth": growth}


def _max_formula_elems(*collections: Sequence[Dict[str, Any]]) -> int:
    max_len = 0
    for collection in collections:
        for item in collection:
            max_len = max(max_len, len(item["object_sequence"]))
    return max(DEFAULT_MAX_FORMULA_ELEMS, max_len)


def _max_reactant_count(rows: Sequence[Dict[str, Any]], key: str) -> int:
    max_count = 0
    for row in rows:
        max_count = max(max_count, len(row.get(key, [])))
    return max_count


def _candidate_formula_to_index(candidates: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    return {str(item["formula"]): idx for idx, item in enumerate(candidates)}


def _objectify_rows(
    rows: Sequence[Dict[str, Any]],
    *,
    element_property_table: Dict[str, Dict[str, Any]],
    raw_index: Dict[str, int],
    adtv_index: Dict[str, int],
) -> List[Dict[str, Any]]:
    object_rows: List[Dict[str, Any]] = []
    for row in rows:
        target_object_sequence = formula_to_element_objects(
            row["formula_std"],
            element_property_table=element_property_table,
        )
        growth = dict(row["growth"])
        if row["method"] == "Flux":
            temp_labels = {
                "T_s": bucket_temperature(growth.get("T_s")),
                "T_e": bucket_temperature(growth.get("T_e")),
            }
        else:
            temp_labels = {
                "T_src": bucket_temperature(growth.get("T_src")),
                "T_crys": bucket_temperature(growth.get("T_crys")),
            }
        object_rows.append(
            {
                **row,
                "target_object_sequence": target_object_sequence,
                "raw_formulas": [str(x["name"]) for x in row.get("raw_reactants", [])],
                "adtv_formulas": [str(x["name"]) for x in row.get("adtv_reactants", [])],
                "raw_candidate_indices": [raw_index[str(x["name"])] for x in row.get("raw_reactants", [])],
                "adtv_candidate_indices": [adtv_index[str(x["name"])] for x in row.get("adtv_reactants", [])],
                "raw_count": len(row.get("raw_reactants", [])),
                "adtv_count": len(row.get("adtv_reactants", [])),
                "temperature_labels": temp_labels,
                "duration_label": bucket_duration(growth.get("dur")),
            }
        )
    return object_rows


def run_preprocess(*, input_path: str | None = None, val_ratio: float = 0.15, split_seed: int = 42) -> Dict[str, Any]:
    ensure_v3_dirs()
    bootstrap_v3_mapping_assets()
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
        "drop_supervision_incomplete_or_out_of_range": 0,
        "drop_supervision_element_uncovered": 0,
        "n_structure_element_covered": 0,
        "n_structure_element_uncovered": 0,
        "n_supervised_element_covered": 0,
        "n_supervised_element_uncovered": 0,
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
        target_elements = ordered_elements_from_formula(formula_std)
        reactant_covers_target = reactants_cover_target_elements(reactants, target_elements)
        structure_row = {
            "sample_id": str(rec.get("sample_id", "")).strip(),
            "formula": str(rec.get("formula", "")).strip(),
            "formula_std": formula_std,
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

        supervised_row = _build_supervised_record(structure_row)
        if supervised_row is None:
            if not reactant_covers_target:
                stats["drop_supervision_element_uncovered"] += 1
            else:
                stats["drop_supervision_incomplete_or_out_of_range"] += 1
            continue
        supervised_rows.append(supervised_row)
        stats["n_supervised_element_covered"] += 1

    stats["n_structure_legal"] = len(structure_rows)
    stats["n_supervised_legal"] = len(supervised_rows)

    structure_cleaned_path = DATA_CLEANED_DIR / "structure_legal_samples.cleaned.jsonl"
    supervised_cleaned_path = DATA_CLEANED_DIR / "supervised_samples.cleaned.jsonl"
    write_jsonl(structure_cleaned_path, structure_rows)
    write_jsonl(supervised_cleaned_path, supervised_rows)

    legal_raw_reactants = build_reactant_catalog(structure_rows, reactant_type="raw")
    legal_additives = build_reactant_catalog(structure_rows, reactant_type="adtv")
    reactant_element_map = {reactant["name"]: reactant["elements"] for rec in structure_rows for reactant in rec["reactants"]}

    all_symbols = collect_all_formula_symbols(structure_rows)
    element_property_table = build_element_property_table(all_symbols)
    save_json(LIB_CHEM_DIR / "element_property_table.json", element_property_table)

    raw_candidate_objects = [
        {**item, **candidate_object_record(str(item["formula"]), element_property_table=element_property_table)}
        for item in legal_raw_reactants
    ]
    adtv_candidate_objects = [
        {**item, **candidate_object_record(str(item["formula"]), element_property_table=element_property_table)}
        for item in legal_additives
    ]

    max_formula_elems = _max_formula_elems(raw_candidate_objects, adtv_candidate_objects)
    for row in structure_rows:
        max_formula_elems = max(
            max_formula_elems,
            len(formula_to_element_objects(row["formula_std"], element_property_table=element_property_table)),
        )
    max_raw_count = _max_reactant_count(supervised_rows, "raw_reactants")
    max_adtv_count = _max_reactant_count(supervised_rows, "adtv_reactants")

    raw_formula_to_index = _candidate_formula_to_index(raw_candidate_objects)
    adtv_formula_to_index = _candidate_formula_to_index(adtv_candidate_objects)

    structure_object_rows = _objectify_rows(
        structure_rows,
        element_property_table=element_property_table,
        raw_index=raw_formula_to_index,
        adtv_index=adtv_formula_to_index,
    )
    supervised_object_rows = _objectify_rows(
        supervised_rows,
        element_property_table=element_property_table,
        raw_index=raw_formula_to_index,
        adtv_index=adtv_formula_to_index,
    )

    train_rows, val_rows = group_split_by_formula(supervised_object_rows, val_ratio=val_ratio, seed=split_seed)

    object_sequences_for_stats: List[Sequence[Dict[str, Any]]] = []
    object_sequences_for_stats.extend(row["target_object_sequence"] for row in train_rows)
    object_sequences_for_stats.extend(item["object_sequence"] for item in raw_candidate_objects)
    object_sequences_for_stats.extend(item["object_sequence"] for item in adtv_candidate_objects)
    normalization_stats = compute_normalization_stats(object_sequences_for_stats)

    for item in raw_candidate_objects:
        item["descriptor"] = build_descriptor_from_object_sequence(
            item["object_sequence"],
            max_formula_elems=max_formula_elems,
        )
        item["normalized_descriptor"] = normalized_descriptor_from_object_sequence(
            item["object_sequence"],
            max_formula_elems=max_formula_elems,
            stats=normalization_stats,
        )
    for item in adtv_candidate_objects:
        item["descriptor"] = build_descriptor_from_object_sequence(
            item["object_sequence"],
            max_formula_elems=max_formula_elems,
        )
        item["normalized_descriptor"] = normalized_descriptor_from_object_sequence(
            item["object_sequence"],
            max_formula_elems=max_formula_elems,
            stats=normalization_stats,
        )

    for row in structure_object_rows:
        row["target_descriptor"] = build_descriptor_from_object_sequence(
            row["target_object_sequence"],
            max_formula_elems=max_formula_elems,
        )
        row["target_normalized_descriptor"] = normalized_descriptor_from_object_sequence(
            row["target_object_sequence"],
            max_formula_elems=max_formula_elems,
            stats=normalization_stats,
        )
    for row in supervised_object_rows:
        row["target_descriptor"] = build_descriptor_from_object_sequence(
            row["target_object_sequence"],
            max_formula_elems=max_formula_elems,
        )
        row["target_normalized_descriptor"] = normalized_descriptor_from_object_sequence(
            row["target_object_sequence"],
            max_formula_elems=max_formula_elems,
            stats=normalization_stats,
        )

    structure_objects_path = DATA_OBJECTS_DIR / "structure_legal_samples.objects.jsonl"
    supervised_objects_path = DATA_OBJECTS_DIR / "supervised_samples.objects.jsonl"
    train_objects_path = DATA_SPLITS_DIR / "train.objects.jsonl"
    val_objects_path = DATA_SPLITS_DIR / "val.objects.jsonl"
    write_jsonl(structure_objects_path, structure_object_rows)
    write_jsonl(supervised_objects_path, supervised_object_rows)
    write_jsonl(train_objects_path, train_rows)
    write_jsonl(val_objects_path, val_rows)

    label_meta = build_label_meta(supervised_object_rows)
    save_json(LIB_CONFIG_DIR / "label_meta.json", label_meta)

    save_json(LIB_CANDIDATES_DIR / "legal_raw_candidates.objects.json", raw_candidate_objects)
    save_json(LIB_CANDIDATES_DIR / "legal_additives.objects.json", adtv_candidate_objects)
    save_torch(
        LIB_CANDIDATES_DIR / "legal_raw_candidate_descriptors.pt",
        torch.tensor([item["normalized_descriptor"] for item in raw_candidate_objects], dtype=torch.float32),
    )
    save_torch(
        LIB_CANDIDATES_DIR / "legal_additive_candidate_descriptors.pt",
        torch.tensor([item["normalized_descriptor"] for item in adtv_candidate_objects], dtype=torch.float32),
    )
    save_json(LIB_CHEM_DIR / "normalization_stats.json", normalization_stats)
    save_json(
        LIB_CONFIG_DIR / "candidate_meta.json",
        {
            "max_formula_elems": max_formula_elems,
            "max_raw_count": max_raw_count,
            "max_adtv_count": max_adtv_count,
            "raw_formula_to_index": raw_formula_to_index,
            "adtv_formula_to_index": adtv_formula_to_index,
            "n_raw_candidates": len(raw_candidate_objects),
            "n_adtv_candidates": len(adtv_candidate_objects),
        },
    )
    save_json(
        LIB_CONFIG_DIR / "bucket_config.json",
        {
            "temp_min": TEMP_MIN,
            "temp_max": TEMP_MAX,
            "temp_bin_size": TEMP_BIN_SIZE,
            "dur_bin_size": DUR_BIN_SIZE,
        },
    )
    save_json(LIB_CANDIDATES_DIR / "reactant_element_map.json", reactant_element_map)

    report_payload = {
        **stats,
        "input_path": str(src_path),
        "snapshot_path": str(snapshot_path),
        "n_legal_raw_candidates": len(raw_candidate_objects),
        "n_legal_additives": len(adtv_candidate_objects),
        "max_formula_elems": max_formula_elems,
        "max_raw_count": max_raw_count,
        "max_adtv_count": max_adtv_count,
        "n_train": len(train_rows),
        "n_val": len(val_rows),
    }
    save_json(REPORTS_DIR / "preprocess_stats.json", report_payload)

    return {
        "input_path": str(src_path),
        "snapshot_path": str(snapshot_path),
        "structure_cleaned_path": str(structure_cleaned_path),
        "supervised_cleaned_path": str(supervised_cleaned_path),
        "structure_objects_path": str(structure_objects_path),
        "supervised_objects_path": str(supervised_objects_path),
        "train_objects_path": str(train_objects_path),
        "val_objects_path": str(val_objects_path),
        "n_structure_legal": len(structure_rows),
        "n_supervised_legal": len(supervised_rows),
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "n_legal_raw_candidates": len(raw_candidate_objects),
        "n_legal_additives": len(adtv_candidate_objects),
        "max_formula_elems": max_formula_elems,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="v3 preprocess: clean, objectify, split, build candidate assets")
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
