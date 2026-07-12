#!/usr/bin/env python3
"""Merge, clean, and deduplicate growth JSONL data for web search.

Rules implemented (as requested):
1) Merge two source families:
   - ../../growth_data_extractor/runs/v18_*/llm_outputs/rawdata/rawData_v18*.jsonl
   - ../../growth_data_extractor/openclaw/runs/test_*/output/completed.jsonl
2) Clean only by structural validity + parseable formula.
3) Deduplicate by (DOI from sample_id first field, formula).
4) Keep the most complete row for each key.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from pymatgen.core import Composition

MISSING_STRINGS = {"", "null", "none", "nan", "n/a", "na", "-"}


@dataclass
class Candidate:
    key_doi: str
    key_formula: str
    record: Dict[str, Any]
    source_kind: str
    source_file: str
    source_line: int
    source_mtime: float
    filled_leaves: int
    total_leaves: int
    fill_ratio: float


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Merge + clean + dedup growth data by (DOI, formula)."
    )
    parser.add_argument(
        "--v18-glob",
        default="../../growth_data_extractor/runs/v18_*/llm_outputs/rawdata/rawData_v18*.jsonl",
        help="Glob pattern (relative to web root) for v18 rawdata JSONL files.",
    )
    parser.add_argument(
        "--completed-glob",
        default="../../growth_data_extractor/openclaw/runs/test_*/output/completed.jsonl",
        help="Glob pattern (relative to web root) for openclaw completed JSONL files.",
    )
    parser.add_argument(
        "--output-keep",
        default=str(script_dir / "merged_cleaned_dedup.jsonl"),
        help="Final cleaned+deduped JSONL output.",
    )
    parser.add_argument(
        "--output-drop",
        default=str(script_dir / "merged_cleaned_drop.jsonl"),
        help="Dropped rows (invalid/duplicate) JSONL output.",
    )
    parser.add_argument(
        "--output-report",
        default=str(script_dir / "merged_cleaned_report.json"),
        help="Summary report JSON output.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress summary print.",
    )
    return parser.parse_args()


def expand_files(web_root: Path, pattern: str) -> List[Path]:
    full_pattern = os.path.join(str(web_root), pattern)
    files = [Path(p) for p in sorted(glob.glob(full_pattern))]
    return [p for p in files if p.is_file()]


def is_missing_scalar(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in MISSING_STRINGS
    return False


def leaf_fill_stats(value: Any) -> Tuple[int, int]:
    """Return (filled_leaf_count, total_leaf_count)."""
    if isinstance(value, dict):
        if not value:
            return 0, 1
        filled = 0
        total = 0
        for child in value.values():
            f_cnt, t_cnt = leaf_fill_stats(child)
            filled += f_cnt
            total += t_cnt
        return filled, total

    if isinstance(value, list):
        if not value:
            return 0, 1
        filled = 0
        total = 0
        for child in value:
            f_cnt, t_cnt = leaf_fill_stats(child)
            filled += f_cnt
            total += t_cnt
        return filled, total

    return (0, 1) if is_missing_scalar(value) else (1, 1)


def extract_doi(sample_id: str) -> str:
    return sample_id.split("::", 1)[0].strip()


def parseable_formula(formula: str) -> bool:
    try:
        Composition(formula)
        return True
    except Exception:
        return False


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def choose_winner(candidates: List[Candidate]) -> Candidate:
    # Score priority:
    # 1) filled leaves higher
    # 2) fill ratio higher
    # 3) source priority: openclaw_completed > v18_rawdata
    # 4) source mtime newer
    # 5) line number earlier
    def source_priority(kind: str) -> int:
        return 1 if kind == "openclaw_completed" else 0

    return max(
        candidates,
        key=lambda c: (
            c.filled_leaves,
            c.fill_ratio,
            source_priority(c.source_kind),
            c.source_mtime,
            -c.source_line,
        ),
    )


def main() -> int:
    args = parse_args()
    t0 = time.time()

    script_dir = Path(__file__).resolve().parent
    web_root = script_dir.parent

    output_keep = Path(args.output_keep).expanduser()
    output_drop = Path(args.output_drop).expanduser()
    output_report = Path(args.output_report).expanduser()

    files_v18 = expand_files(web_root, args.v18_glob)
    files_completed = expand_files(web_root, args.completed_glob)

    source_files = (
        [("v18_rawdata", p) for p in files_v18]
        + [("openclaw_completed", p) for p in files_completed]
    )

    stats = Counter()
    dropped: List[Dict[str, Any]] = []
    groups: Dict[Tuple[str, str], List[Candidate]] = {}

    for source_kind, path in source_files:
        stats["source_files_total"] += 1
        stats[f"source_files_{source_kind}"] += 1
        mtime = path.stat().st_mtime

        with path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                stats["rows_total"] += 1
                stats[f"rows_total_{source_kind}"] += 1

                raw = line.strip()
                if not raw:
                    stats["drop_empty_line"] += 1
                    dropped.append(
                        {
                            "drop_reason": "empty_line",
                            "source_kind": source_kind,
                            "source_file": str(path),
                            "source_line": line_no,
                        }
                    )
                    continue

                try:
                    obj = json.loads(raw)
                except json.JSONDecodeError as exc:
                    stats["drop_invalid_json"] += 1
                    dropped.append(
                        {
                            "drop_reason": "invalid_json",
                            "source_kind": source_kind,
                            "source_file": str(path),
                            "source_line": line_no,
                            "error": str(exc),
                        }
                    )
                    continue

                if not isinstance(obj, dict):
                    stats["drop_non_object"] += 1
                    dropped.append(
                        {
                            "drop_reason": "non_object_json",
                            "source_kind": source_kind,
                            "source_file": str(path),
                            "source_line": line_no,
                            "record": obj,
                        }
                    )
                    continue

                sample_id = str(obj.get("sample_id", "") or "").strip()
                if not sample_id:
                    stats["drop_missing_sample_id"] += 1
                    dropped.append(
                        {
                            "drop_reason": "missing_sample_id",
                            "source_kind": source_kind,
                            "source_file": str(path),
                            "source_line": line_no,
                            "record": obj,
                        }
                    )
                    continue

                doi = extract_doi(sample_id)
                if not doi:
                    stats["drop_missing_doi"] += 1
                    dropped.append(
                        {
                            "drop_reason": "missing_doi_from_sample_id",
                            "source_kind": source_kind,
                            "source_file": str(path),
                            "source_line": line_no,
                            "record": obj,
                        }
                    )
                    continue

                formula = str(obj.get("formula", "") or "").strip()
                if not formula:
                    stats["drop_missing_formula"] += 1
                    dropped.append(
                        {
                            "drop_reason": "missing_formula",
                            "source_kind": source_kind,
                            "source_file": str(path),
                            "source_line": line_no,
                            "record": obj,
                        }
                    )
                    continue

                if not parseable_formula(formula):
                    stats["drop_unparseable_formula"] += 1
                    dropped.append(
                        {
                            "drop_reason": "formula_unparseable",
                            "source_kind": source_kind,
                            "source_file": str(path),
                            "source_line": line_no,
                            "doi": doi,
                            "formula": formula,
                            "record": obj,
                        }
                    )
                    continue

                filled, total = leaf_fill_stats(obj)
                ratio = float(filled) / float(total) if total else 0.0

                key = (doi, formula)
                groups.setdefault(key, []).append(
                    Candidate(
                        key_doi=doi,
                        key_formula=formula,
                        record=obj,
                        source_kind=source_kind,
                        source_file=str(path),
                        source_line=line_no,
                        source_mtime=mtime,
                        filled_leaves=filled,
                        total_leaves=total,
                        fill_ratio=ratio,
                    )
                )
                stats["rows_clean_candidates"] += 1

    winners: List[Dict[str, Any]] = []
    duplicate_group_count = 0
    duplicate_rows_removed = 0

    for key, candidates in groups.items():
        if len(candidates) == 1:
            winners.append(candidates[0].record)
            continue

        duplicate_group_count += 1
        winner = choose_winner(candidates)
        winners.append(winner.record)

        for cand in candidates:
            if cand is winner:
                continue
            duplicate_rows_removed += 1
            dropped.append(
                {
                    "drop_reason": "duplicate_lost",
                    "dedup_key": {"doi": cand.key_doi, "formula": cand.key_formula},
                    "source_kind": cand.source_kind,
                    "source_file": cand.source_file,
                    "source_line": cand.source_line,
                    "filled_leaves": cand.filled_leaves,
                    "total_leaves": cand.total_leaves,
                    "fill_ratio": cand.fill_ratio,
                    "winner": {
                        "source_kind": winner.source_kind,
                        "source_file": winner.source_file,
                        "source_line": winner.source_line,
                        "filled_leaves": winner.filled_leaves,
                        "total_leaves": winner.total_leaves,
                        "fill_ratio": winner.fill_ratio,
                    },
                    "record": cand.record,
                }
            )

    winners.sort(key=lambda r: (str(r.get("sample_id", "")), str(r.get("formula", ""))))

    keep_count = write_jsonl(output_keep, winners)
    drop_count = write_jsonl(output_drop, dropped)

    report = {
        "web_root": str(web_root),
        "inputs": {
            "v18_glob": args.v18_glob,
            "completed_glob": args.completed_glob,
            "v18_files": [str(p) for p in files_v18],
            "completed_files": [str(p) for p in files_completed],
        },
        "counts": {
            "source_files_total": stats["source_files_total"],
            "source_files_v18_rawdata": stats["source_files_v18_rawdata"],
            "source_files_openclaw_completed": stats["source_files_openclaw_completed"],
            "rows_total": stats["rows_total"],
            "rows_total_v18_rawdata": stats["rows_total_v18_rawdata"],
            "rows_total_openclaw_completed": stats["rows_total_openclaw_completed"],
            "rows_clean_candidates": stats["rows_clean_candidates"],
            "drop_empty_line": stats["drop_empty_line"],
            "drop_invalid_json": stats["drop_invalid_json"],
            "drop_non_object": stats["drop_non_object"],
            "drop_missing_sample_id": stats["drop_missing_sample_id"],
            "drop_missing_doi": stats["drop_missing_doi"],
            "drop_missing_formula": stats["drop_missing_formula"],
            "drop_unparseable_formula": stats["drop_unparseable_formula"],
            "dedup_key_count": len(groups),
            "duplicate_group_count": duplicate_group_count,
            "duplicate_rows_removed": duplicate_rows_removed,
            "final_kept_rows": keep_count,
            "final_dropped_rows": drop_count,
        },
        "outputs": {
            "keep_jsonl": str(output_keep),
            "drop_jsonl": str(output_drop),
            "report_json": str(output_report),
        },
        "elapsed_sec": round(time.time() - t0, 3),
    }

    output_report.parent.mkdir(parents=True, exist_ok=True)
    output_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if not args.quiet:
        print(json.dumps(report, ensure_ascii=False, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
