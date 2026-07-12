#!/usr/bin/env python3
"""Build nonstandard-material mapping table via LLM.

Output format (JSONL), one record per line with exactly two keys:
    {"formula_raw": "...", "formula_std": "..."}

Pipeline (minimal version):
1) Read all materials from rawdata (target formula + reactants[n]).
2) Keep only names that are not parseable by pymatgen Composition.
3) Batch names (default 50) and ask LLM to map to standardized formulas.
4) Append each batch result directly into output JSONL.

No rule-based pre-cleaning, no context records, no formula validation on LLM output.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Set

from pymatgen.core import Composition


DEFAULT_IPHY_REFERER = "https://chat.iphy.ac.cn/"
DEFAULT_IPHY_USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"
DEFAULT_INPUT_JSONL = (
    "data/rawData/rawData_v18_full_debug_union_20260326_211655.jsonl"
)
DEFAULT_OUTPUT_JSONL = "data/rawData/nonstandard_formula_mapping.jsonl"


def resolve_model_default() -> str:
    return (
        os.environ.get("OPENAI_MODEL")
        or os.environ.get("DEEPSEEK_MODEL")
        or os.environ.get("IPHY_MODEL")
        or os.environ.get("OPENWEBUI_MODEL")
        or "deepseek-chat"
    )


def resolve_base_url_default() -> str:
    return (
        os.environ.get("OPENAI_BASE_URL")
        or os.environ.get("DEEPSEEK_BASE_URL")
        or os.environ.get("IPHY_BASE_URL")
        or os.environ.get("OPENWEBUI_BASE_URL")
        or "https://api.deepseek.com"
    )


def resolve_api_key() -> str:
    return (
        os.environ.get("OPENAI_API_KEY", "").strip()
        or os.environ.get("DEEPSEEK_API_KEY", "").strip()
        or os.environ.get("IPHY_API_KEY", "").strip()
        or os.environ.get("OPENWEBUI_API_KEY", "").strip()
    )


def resolve_session_id_default() -> str:
    return (
        os.environ.get("IPHY_SESSION_ID", "").strip()
        or os.environ.get("OPENWEBUI_SESSION_ID", "").strip()
    )


def resolve_features_json_default() -> str:
    return (
        os.environ.get("IPHY_FEATURES_JSON", "").strip()
        or os.environ.get("OPENWEBUI_FEATURES_JSON", "").strip()
        or "{}"
    )


def resolve_background_tasks_json_default() -> str:
    return (
        os.environ.get("IPHY_BACKGROUND_TASKS_JSON", "").strip()
        or os.environ.get("OPENWEBUI_BACKGROUND_TASKS_JSON", "").strip()
        or "{}"
    )


def resolve_referer_default() -> str:
    return (
        os.environ.get("IPHY_HTTP_REFERER", "").strip()
        or os.environ.get("OPENWEBUI_HTTP_REFERER", "").strip()
        or DEFAULT_IPHY_REFERER
    )


def resolve_user_agent_default() -> str:
    return (
        os.environ.get("IPHY_HTTP_USER_AGENT", "").strip()
        or os.environ.get("OPENWEBUI_HTTP_USER_AGENT", "").strip()
        or DEFAULT_IPHY_USER_AGENT
    )


def parse_json_dict_arg(raw: str, arg_name: str) -> Dict[str, Any]:
    text = (raw or "").strip()
    if not text:
        return {}
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{arg_name} must be valid JSON object: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError(f"{arg_name} must be a JSON object.")
    return obj


def strip_code_fence(s: str) -> str:
    text = s.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return text


def call_openai_chat_completion(
    *,
    api_key: str,
    base_url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    extra_payload: Dict[str, Any] | None = None,
    extra_headers: Dict[str, str] | None = None,
    timeout_sec: int = 120,
) -> Dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload: Dict[str, Any] = {
        "model": model,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    if extra_payload:
        payload.update(extra_payload)

    data = json.dumps(payload).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if extra_headers:
        headers.update(extra_headers)

    req = urllib.request.Request(
        url=url,
        data=data,
        method="POST",
        headers=headers,
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        body = resp.read().decode("utf-8", errors="replace")
    raw = json.loads(body)
    content = raw["choices"][0]["message"]["content"]
    parsed = json.loads(strip_code_fence(content))
    return {"provider_response": raw, "parsed_json": parsed}


def call_openwebui_chat_completion(
    *,
    api_key: str,
    base_url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    session_id: str,
    features: Dict[str, Any],
    background_tasks: Dict[str, Any],
    referer: str,
    user_agent: str,
) -> Dict[str, Any]:
    if not session_id.strip():
        raise ValueError(
            "session_id is required for openwebui mode. "
            "Set --session-id or IPHY_SESSION_ID."
        )
    return call_openai_chat_completion(
        api_key=api_key,
        base_url=base_url,
        model=model,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        extra_payload={
            "session_id": session_id,
            "features": features,
            "background_tasks": background_tasks,
        },
        extra_headers={
            "Referer": referer,
            "User-Agent": user_agent,
        },
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build nonstandard formula mapping table from rawdata using LLM. "
            "Output JSONL rows: {formula_raw, formula_std}"
        )
    )
    parser.add_argument(
        "--input-jsonl",
        default=DEFAULT_INPUT_JSONL,
        help=f"Source rawdata JSONL. Default: {DEFAULT_INPUT_JSONL}",
    )
    parser.add_argument(
        "--output-jsonl",
        default=DEFAULT_OUTPUT_JSONL,
        help=f"Output mapping JSONL. Default: {DEFAULT_OUTPUT_JSONL}",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=50,
        help="LLM batch size. Default: 50",
    )
    parser.add_argument(
        "--max-items",
        type=int,
        default=0,
        help="Optional limit for pending items. 0 means no limit.",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "openai", "openwebui", "mock"],
        default="auto",
        help="Run mode. Default: auto",
    )
    parser.add_argument(
        "--model",
        default=resolve_model_default(),
        help="OpenAI-compatible model name.",
    )
    parser.add_argument(
        "--openai-base-url",
        default=resolve_base_url_default(),
        help="OpenAI-compatible base URL.",
    )
    parser.add_argument(
        "--session-id",
        default=resolve_session_id_default(),
        help="Session ID for some OpenWebUI-compatible APIs.",
    )
    parser.add_argument(
        "--features-json",
        default=resolve_features_json_default(),
        help="JSON object string for openwebui payload.features.",
    )
    parser.add_argument(
        "--background-tasks-json",
        default=resolve_background_tasks_json_default(),
        help="JSON object string for openwebui payload.background_tasks.",
    )
    parser.add_argument(
        "--http-referer",
        default=resolve_referer_default(),
        help="HTTP Referer for openwebui mode.",
    )
    parser.add_argument(
        "--http-user-agent",
        default=resolve_user_agent_default(),
        help="HTTP User-Agent for openwebui mode.",
    )
    parser.add_argument(
        "--timeout-sec",
        type=int,
        default=120,
        help="HTTP timeout for each LLM request.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Retries for failed LLM batch requests. Default: 2",
    )
    parser.add_argument(
        "--sleep-sec",
        type=float,
        default=0.0,
        help="Optional sleep seconds between batches.",
    )
    return parser.parse_args()


def is_parseable_formula(name: str) -> bool:
    try:
        Composition(name)
        return True
    except Exception:
        return False


def iter_all_material_names(input_jsonl: Path) -> Iterable[str]:
    with input_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue

            formula = str(rec.get("formula", "")).strip()
            if formula:
                yield formula

            reactants = rec.get("reactants", [])
            if not isinstance(reactants, list):
                continue
            for r in reactants:
                if not isinstance(r, dict):
                    continue
                name = str(r.get("n", "")).strip()
                if name:
                    yield name


def load_existing_formula_raw(output_jsonl: Path) -> Set[str]:
    done: Set[str] = set()
    if not output_jsonl.exists():
        return done
    with output_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            raw = str(rec.get("formula_raw", "")).strip()
            if raw:
                done.add(raw)
    return done


def chunk_list(items: List[str], size: int) -> Iterable[List[str]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def build_llm_prompts(batch: List[str]) -> tuple[str, str]:
    system_prompt = (
        "You are a chemistry normalization assistant.\n"
        "Return strict JSON only. No markdown, no explanation.\n"
        "Output schema:\n"
        "{\n"
        '  "items": [\n'
        '    {"formula_raw": "...", "formula_std": "..."}\n'
        "  ]\n"
        "}\n"
        "Rules:\n"
        "1) Keep formula_raw exactly as given.\n"
        "2) formula_std should be a normalized chemical formula string.\n"
        "3) Return one item for each input formula_raw.\n"
        "4) Do not add extra keys in each item.\n"
    )
    user_prompt = json.dumps(
        {"formulas": batch},
        ensure_ascii=False,
    )
    return system_prompt, user_prompt


def parse_llm_items(payload: Dict[str, Any]) -> List[Dict[str, str]]:
    items = payload.get("items")
    if not isinstance(items, list):
        raise ValueError("LLM output must contain list key 'items'.")
    out: List[Dict[str, str]] = []
    for obj in items:
        if not isinstance(obj, dict):
            continue
        raw = str(obj.get("formula_raw", "")).strip()
        std = str(obj.get("formula_std", "")).strip()
        if not raw:
            continue
        out.append({"formula_raw": raw, "formula_std": std})
    return out


def mock_items(batch: List[str]) -> List[Dict[str, str]]:
    return [{"formula_raw": x, "formula_std": x} for x in batch]


def append_jsonl(path: Path, rows: List[Dict[str, str]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            # Keep exactly two keys as requested.
            minimal = {
                "formula_raw": row.get("formula_raw", ""),
                "formula_std": row.get("formula_std", ""),
            }
            f.write(json.dumps(minimal, ensure_ascii=False) + "\n")


def main() -> int:
    args = parse_args()
    input_jsonl = Path(args.input_jsonl).expanduser()
    output_jsonl = Path(args.output_jsonl).expanduser()
    if not input_jsonl.exists():
        raise FileNotFoundError(f"input jsonl not found: {input_jsonl}")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")

    api_key = resolve_api_key()
    mode = args.mode
    if mode == "auto":
        mode = (
            "openwebui"
            if (api_key and args.session_id.strip())
            else ("openai" if api_key else "mock")
        )

    all_names = sorted(set(iter_all_material_names(input_jsonl)))
    pending = [x for x in all_names if not is_parseable_formula(x)]

    done = load_existing_formula_raw(output_jsonl)
    pending = [x for x in pending if x not in done]

    if args.max_items and args.max_items > 0:
        pending = pending[: args.max_items]

    total = len(pending)
    if total == 0:
        print("No pending nonstandard materials.")
        return 0

    print(f"mode={mode}, pending_nonstandard={total}, batch_size={args.batch_size}")

    features = parse_json_dict_arg(args.features_json, "--features-json")
    background_tasks = parse_json_dict_arg(
        args.background_tasks_json, "--background-tasks-json"
    )

    processed = 0
    for batch_idx, batch in enumerate(chunk_list(pending, args.batch_size), start=1):
        retries_left = args.max_retries + 1
        last_error = None
        rows: List[Dict[str, str]] = []
        while retries_left > 0:
            retries_left -= 1
            try:
                if mode == "mock":
                    rows = mock_items(batch)
                elif mode == "openwebui":
                    if not api_key:
                        raise RuntimeError(
                            "API key is required for openwebui mode. "
                            "Set OPENAI_API_KEY / DEEPSEEK_API_KEY / IPHY_API_KEY."
                        )
                    sys_prompt, user_prompt = build_llm_prompts(batch)
                    result = call_openwebui_chat_completion(
                        api_key=api_key,
                        base_url=args.openai_base_url,
                        model=args.model,
                        system_prompt=sys_prompt,
                        user_prompt=user_prompt,
                        session_id=args.session_id,
                        features=features,
                        background_tasks=background_tasks,
                        referer=args.http_referer,
                        user_agent=args.http_user_agent,
                    )
                    rows = parse_llm_items(result["parsed_json"])
                else:
                    if not api_key:
                        raise RuntimeError(
                            "API key is required for openai mode. "
                            "Set OPENAI_API_KEY / DEEPSEEK_API_KEY / IPHY_API_KEY."
                        )
                    sys_prompt, user_prompt = build_llm_prompts(batch)
                    result = call_openai_chat_completion(
                        api_key=api_key,
                        base_url=args.openai_base_url,
                        model=args.model,
                        system_prompt=sys_prompt,
                        user_prompt=user_prompt,
                        timeout_sec=args.timeout_sec,
                    )
                    rows = parse_llm_items(result["parsed_json"])
                break
            except (
                urllib.error.URLError,
                KeyError,
                json.JSONDecodeError,
                ValueError,
                RuntimeError,
            ) as exc:
                last_error = exc
                if retries_left <= 0:
                    break
                time.sleep(1.0)

        if not rows:
            print(
                f"[batch {batch_idx}] failed for {len(batch)} items: "
                f"{type(last_error).__name__ if last_error else 'UnknownError'}: {last_error}"
            )
            processed += len(batch)
            continue

        append_jsonl(output_jsonl, rows)
        processed += len(batch)
        print(
            f"[batch {batch_idx}] written={len(rows)} "
            f"progress={processed}/{total}"
        )
        if args.sleep_sec > 0:
            time.sleep(args.sleep_sec)

    print(f"done. output_jsonl={output_jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
