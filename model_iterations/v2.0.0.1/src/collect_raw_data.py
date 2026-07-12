from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from library import DATA_RAW_DIR, PROJECT_ROOT, REPORTS_DIR, ensure_v2_dirs


GROWTH_EXTRACTOR_ROOT = PROJECT_ROOT.parent / "growth_data_extractor"
DEFAULT_OUTPUT_PATH = DATA_RAW_DIR / "merged_all.jsonl"
DEFAULT_REPORT_PATH = REPORTS_DIR / "collect_raw_data_stats.json"


@dataclass(frozen=True)
class SourceSpec:
    name: str
    pattern: str
    priority: int


SOURCE_SPECS: Tuple[SourceSpec, ...] = (
    SourceSpec(
        name="v18_rawdata",
        pattern="runs/v18_*/llm_outputs/rawdata/rawData*.jsonl",
        priority=1,
    ),
    SourceSpec(
        name="openclaw_completed",
        pattern="openclaw/runs/test_*/output/completed.jsonl",
        priority=2,
    ),
)


def _iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid json at {path}:{lineno}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"non-object json row at {path}:{lineno}")
            yield row


def _row_sort_key(item: Tuple[str, Dict[str, Any]]) -> str:
    return item[0]


def collect_raw_rows(
    *,
    source_root: Path = GROWTH_EXTRACTOR_ROOT,
) -> Dict[str, Any]:
    ensure_v2_dirs()

    chosen: Dict[str, Dict[str, Any]] = {}
    chosen_meta: Dict[str, Dict[str, Any]] = {}
    file_stats: List[Dict[str, Any]] = []

    totals = {
        "n_source_files": 0,
        "n_input_rows": 0,
        "n_unique_rows": 0,
        "n_duplicate_rows": 0,
        "n_conflicting_duplicates": 0,
        "n_dropped_empty_sample_id": 0,
    }
    per_source_rows: Dict[str, int] = {spec.name: 0 for spec in SOURCE_SPECS}

    for spec in SOURCE_SPECS:
        paths = sorted(source_root.glob(spec.pattern))
        totals["n_source_files"] += len(paths)
        for path_idx, path in enumerate(paths):
            n_rows = 0
            n_kept = 0
            n_duplicate = 0
            n_conflict = 0
            n_empty_sample_id = 0
            source_order = (spec.priority, path_idx)

            for row in _iter_jsonl(path):
                n_rows += 1
                totals["n_input_rows"] += 1
                per_source_rows[spec.name] += 1

                sample_id = str(row.get("sample_id", "")).strip()
                if not sample_id:
                    n_empty_sample_id += 1
                    totals["n_dropped_empty_sample_id"] += 1
                    continue

                if sample_id not in chosen:
                    chosen[sample_id] = row
                    chosen_meta[sample_id] = {
                        "source_name": spec.name,
                        "source_path": str(path),
                        "source_order": source_order,
                    }
                    n_kept += 1
                    continue

                totals["n_duplicate_rows"] += 1
                n_duplicate += 1

                previous_row = chosen[sample_id]
                previous_meta = chosen_meta[sample_id]
                if previous_row != row:
                    totals["n_conflicting_duplicates"] += 1
                    n_conflict += 1

                previous_order = tuple(previous_meta["source_order"])
                should_replace = source_order >= previous_order
                if should_replace:
                    chosen[sample_id] = row
                    chosen_meta[sample_id] = {
                        "source_name": spec.name,
                        "source_path": str(path),
                        "source_order": source_order,
                    }

            file_stats.append(
                {
                    "source_name": spec.name,
                    "source_path": str(path),
                    "priority": spec.priority,
                    "n_rows": n_rows,
                    "n_kept_first_seen": n_kept,
                    "n_duplicate_rows": n_duplicate,
                    "n_conflicting_duplicates": n_conflict,
                    "n_dropped_empty_sample_id": n_empty_sample_id,
                }
            )

    totals["n_unique_rows"] = len(chosen)
    merged_rows = [row for _, row in sorted(chosen.items(), key=_row_sort_key)]

    return {
        "rows": merged_rows,
        "stats": {
            **totals,
            "source_root": str(source_root),
            "source_patterns": [
                {
                    "name": spec.name,
                    "pattern": spec.pattern,
                    "priority": spec.priority,
                }
                for spec in SOURCE_SPECS
            ],
            "per_source_rows": per_source_rows,
            "file_stats": file_stats,
        },
    }


def _write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_collection(
    *,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
    source_root: Path = GROWTH_EXTRACTOR_ROOT,
) -> Dict[str, Any]:
    result = collect_raw_rows(source_root=source_root)
    rows = result["rows"]
    stats = result["stats"]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output_path, rows)
    report_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "output_path": str(output_path),
        "report_path": str(report_path),
        "n_unique_rows": stats["n_unique_rows"],
        "n_input_rows": stats["n_input_rows"],
        "n_duplicate_rows": stats["n_duplicate_rows"],
        "n_conflicting_duplicates": stats["n_conflicting_duplicates"],
        "n_dropped_empty_sample_id": stats["n_dropped_empty_sample_id"],
        "n_source_files": stats["n_source_files"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect raw JSONL rows from growth_data_extractor and merge by sample_id."
    )
    parser.add_argument(
        "--source-root",
        type=str,
        default=str(GROWTH_EXTRACTOR_ROOT),
        help="Root directory of growth_data_extractor.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_OUTPUT_PATH),
        help="Merged output JSONL path.",
    )
    parser.add_argument(
        "--report",
        type=str,
        default=str(DEFAULT_REPORT_PATH),
        help="Stats report JSON path.",
    )
    args = parser.parse_args()

    info = run_collection(
        output_path=Path(args.output),
        report_path=Path(args.report),
        source_root=Path(args.source_root),
    )
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
