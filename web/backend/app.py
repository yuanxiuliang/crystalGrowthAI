"""
FastAPI backend (v2 route-generation demo)

This backend is self-contained under `web/` and serves both API and static pages.
Runtime artifacts are loaded from `web/backend/runtime/v2`.
"""

from __future__ import annotations

import ipaddress
import json
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .v2_engine.predict import (
    generate_routes_with_context,
    load_prediction_context,
    route_growth_to_scalar_growth,
)


# -----------------------
# Paths and configuration
# -----------------------

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_ROOT = os.path.dirname(BACKEND_DIR)
FRONTEND_DIR = os.path.join(WEB_ROOT, "frontend")
DATA_DIR = os.path.join(WEB_ROOT, "data")

RUNTIME_V2_DIR = os.path.join(BACKEND_DIR, "runtime", "v2")
DEFAULT_V2_CHECKPOINT = os.path.join(RUNTIME_V2_DIR, "models", "v2.0.0_run1.best.pth")
DEFAULT_V2_RUN_NAME = "v2.0.0_run1"
DEFAULT_BEAM_SIZE = 20
DEFAULT_NUM_RETURN_SEQUENCES = 3

REQUIRED_V2_FILES = [
    DEFAULT_V2_CHECKPOINT,
    os.path.join(RUNTIME_V2_DIR, "features", "input_vocab.json"),
    os.path.join(RUNTIME_V2_DIR, "features", "output_vocab.json"),
    os.path.join(RUNTIME_V2_DIR, "lib", "config", "token_meta.json"),
    os.path.join(RUNTIME_V2_DIR, "lib", "config", "bucket_config.json"),
    os.path.join(RUNTIME_V2_DIR, "lib", "rawLib", "reactant_element_map.json"),
    os.path.join(RUNTIME_V2_DIR, "data", "mappings", "reactant_name_to_formula.json"),
    os.path.join(RUNTIME_V2_DIR, "data", "mappings", "reactant_drop_exact.json"),
    os.path.join(RUNTIME_V2_DIR, "data", "mappings", "reactant_drop_substrings.json"),
    os.path.join(RUNTIME_V2_DIR, "data", "mappings", "reactant_trailing_suffixes.json"),
]

VISITOR_STATS_PATH = Path(BACKEND_DIR) / "runtime" / "visitor_stats.json"
VISITOR_LOCK = threading.Lock()
EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
TRUST_X_FORWARDED_FOR = os.getenv("CRYSTAL_TRUST_X_FORWARDED_FOR", "1").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}


# -----------------------
# FastAPI app definition
# -----------------------

app = FastAPI(title="Crystal Growth Demo API (v2)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    formula: str
    beam_size: Optional[int] = None
    num_return_sequences: Optional[int] = None


class PredictResponse(BaseModel):
    formula: str
    formula_std: str
    target_elements: List[str]
    unknown_formula_tokens: List[str]
    beam_size: int
    raw_candidate_count: int
    checkpoint_path: str
    routes: List[Dict[str, Any]]


class VisitorRegisterRequest(BaseModel):
    email: str


class VisitorStatusResponse(BaseModel):
    needs_email: bool
    as_of_date: str
    institution_count: int
    user_count: int
    registration_count: int


class VisitorRegisterResponse(BaseModel):
    needs_email: bool
    as_of_date: str
    institution_count: int
    user_count: int
    registration_count: int
    registered: bool
    domain: Optional[str] = None


def _validate_runtime_assets() -> None:
    missing = [p for p in REQUIRED_V2_FILES if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            "Missing v2 runtime assets:\n" + "\n".join(f"- {p}" for p in missing)
        )


def _pick_device() -> str:
    forced = os.getenv("CRYSTAL_AI_DEVICE", "").strip().lower()
    if forced in {"cpu", "cuda"}:
        return forced
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_v2_context() -> Any:
    _validate_runtime_assets()
    device = _pick_device()
    ctx = load_prediction_context(
        run_name=DEFAULT_V2_RUN_NAME,
        checkpoint=DEFAULT_V2_CHECKPOINT,
        device=device,
    )
    print(f"[backend] Loaded v2 model on device: {device}")
    print(f"[backend] Checkpoint: {ctx.checkpoint_path}")
    return ctx


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _default_visitor_stats() -> Dict[str, Any]:
    return {
        "version": 1,
        "updated_at": _now_iso(),
        "visitors_by_ip": {},
        "domains": {},
    }


def _domain_from_email(email: str) -> str:
    text = str(email or "").strip().lower()
    if "@" not in text:
        return ""
    return text.rsplit("@", 1)[1].strip().lower()


def _rebuild_domain_counts(stats: Dict[str, Any]) -> None:
    counts: Dict[str, int] = {}
    visitors = stats.get("visitors_by_ip", {})
    if not isinstance(visitors, dict):
        visitors = {}
    for record in visitors.values():
        if not isinstance(record, dict):
            continue
        domain = str(record.get("domain") or "").strip().lower()
        if not domain:
            domain = _domain_from_email(str(record.get("email") or ""))
        if not domain:
            continue
        counts[domain] = counts.get(domain, 0) + 1
    stats["domains"] = counts


def _load_visitor_stats_unlocked() -> Dict[str, Any]:
    if not VISITOR_STATS_PATH.exists():
        return _default_visitor_stats()
    try:
        with VISITOR_STATS_PATH.open("r", encoding="utf-8") as f:
            payload = json.load(f)
    except Exception:
        return _default_visitor_stats()

    if not isinstance(payload, dict):
        return _default_visitor_stats()
    visitors = payload.get("visitors_by_ip", {})
    if not isinstance(visitors, dict):
        visitors = {}
    domains = payload.get("domains", {})
    if not isinstance(domains, dict):
        domains = {}
    stats = {
        "version": 1,
        "updated_at": str(payload.get("updated_at") or _now_iso()),
        "visitors_by_ip": visitors,
        "domains": domains,
    }
    _rebuild_domain_counts(stats)
    return stats


def _save_visitor_stats_unlocked(stats: Dict[str, Any]) -> None:
    VISITOR_STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = VISITOR_STATS_PATH.with_suffix(".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2, sort_keys=True)
    os.replace(tmp_path, VISITOR_STATS_PATH)


def _bootstrap_visitor_stats() -> None:
    with VISITOR_LOCK:
        stats = _load_visitor_stats_unlocked()
        stats["updated_at"] = _now_iso()
        _save_visitor_stats_unlocked(stats)


def _extract_client_ip(request: Request) -> str:
    candidates: List[str] = []
    if TRUST_X_FORWARDED_FOR:
        xff = str(request.headers.get("x-forwarded-for") or "")
        if xff:
            candidates.extend([part.strip() for part in xff.split(",") if part.strip()])
        x_real_ip = str(request.headers.get("x-real-ip") or "").strip()
        if x_real_ip:
            candidates.append(x_real_ip)

    if request.client and request.client.host:
        candidates.append(str(request.client.host).strip())

    for item in candidates:
        try:
            return str(ipaddress.ip_address(item))
        except ValueError:
            continue
    return "unknown"


def _normalize_and_validate_email(raw_email: str) -> tuple[str, str]:
    email = str(raw_email or "").strip().lower()
    if not EMAIL_RE.fullmatch(email):
        raise HTTPException(status_code=400, detail="Invalid institutional email format.")
    domain = _domain_from_email(email)
    if (
        not domain
        or domain.startswith(".")
        or domain.endswith(".")
        or ".." in domain
    ):
        raise HTTPException(status_code=400, detail="Invalid institutional email domain.")
    return email, domain


def _build_visitor_status(stats: Dict[str, Any], ip: str) -> Dict[str, Any]:
    visitors = stats.get("visitors_by_ip", {})
    if not isinstance(visitors, dict):
        visitors = {}
    record = visitors.get(ip, {})
    needs_email = not (isinstance(record, dict) and str(record.get("email") or "").strip())
    domains = stats.get("domains", {})
    if not isinstance(domains, dict):
        domains = {}
    unique_emails = {
        str(rec.get("email") or "").strip().lower()
        for rec in visitors.values()
        if isinstance(rec, dict) and str(rec.get("email") or "").strip()
    }
    as_of_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return {
        "needs_email": needs_email,
        "as_of_date": as_of_date,
        "institution_count": len(domains),
        "user_count": len(unique_emails),
        "registration_count": len(visitors),
    }


V2_CONTEXT = _load_v2_context()
_bootstrap_visitor_stats()


@app.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest) -> PredictResponse:
    formula = req.formula.strip()
    if not formula:
        raise HTTPException(status_code=400, detail="Formula must not be empty.")

    beam_size = int(req.beam_size or DEFAULT_BEAM_SIZE)
    num_return_sequences = int(req.num_return_sequences or DEFAULT_NUM_RETURN_SEQUENCES)

    if beam_size <= 0:
        raise HTTPException(status_code=400, detail="beam_size must be positive.")
    if num_return_sequences <= 0:
        raise HTTPException(status_code=400, detail="num_return_sequences must be positive.")

    try:
        generated = generate_routes_with_context(
            formula=formula,
            beam_size=beam_size,
            num_return_sequences=num_return_sequences,
            context=V2_CONTEXT,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"v2 prediction failed: {exc}") from exc

    routes_out: List[Dict[str, Any]] = []
    for route in generated["routes"]:
        scalar_growth = route_growth_to_scalar_growth(str(route["method"]), route["growth"])
        routes_out.append(
            {
                "rank": int(route["rank"]),
                "display_probability": float(route["display_probability"]),
                "logprob": float(route["logprob"]),
                "method": str(route["method"]),
                "raw_reactants": route["raw_reactants"],
                "adtv_reactants": route["adtv_reactants"],
                "element_coverage_ok": bool(route["element_coverage_ok"]),
                "growth": scalar_growth,
            }
        )

    return PredictResponse(
        formula=str(generated["formula"]),
        formula_std=str(generated["formula_std"]),
        target_elements=list(generated["target_elements"]),
        unknown_formula_tokens=list(generated["unknown_formula_tokens"]),
        beam_size=int(generated["beam_size"]),
        raw_candidate_count=int(generated["raw_candidate_count"]),
        checkpoint_path=str(generated["checkpoint_path"]),
        routes=routes_out,
    )


@app.get("/visitor/status", response_model=VisitorStatusResponse)
async def visitor_status(request: Request) -> VisitorStatusResponse:
    ip = _extract_client_ip(request)
    with VISITOR_LOCK:
        stats = _load_visitor_stats_unlocked()
        status = _build_visitor_status(stats, ip)
    return VisitorStatusResponse(**status)


@app.post("/visitor/register", response_model=VisitorRegisterResponse)
async def visitor_register(req: VisitorRegisterRequest, request: Request) -> VisitorRegisterResponse:
    email, domain = _normalize_and_validate_email(req.email)
    ip = _extract_client_ip(request)
    now = _now_iso()

    with VISITOR_LOCK:
        stats = _load_visitor_stats_unlocked()
        visitors = stats.get("visitors_by_ip", {})
        if not isinstance(visitors, dict):
            visitors = {}
            stats["visitors_by_ip"] = visitors

        existing = visitors.get(ip)
        if isinstance(existing, dict) and str(existing.get("email") or "").strip():
            existing["last_seen"] = now
            visitors[ip] = existing
            _rebuild_domain_counts(stats)
            stats["updated_at"] = now
            _save_visitor_stats_unlocked(stats)
            status = _build_visitor_status(stats, ip)
            return VisitorRegisterResponse(
                **status,
                registered=False,
                domain=str(existing.get("domain") or _domain_from_email(str(existing.get("email") or ""))),
            )

        visitors[ip] = {
            "email": email,
            "domain": domain,
            "first_seen": now,
            "last_seen": now,
        }
        _rebuild_domain_counts(stats)
        stats["updated_at"] = now
        _save_visitor_stats_unlocked(stats)
        status = _build_visitor_status(stats, ip)
        return VisitorRegisterResponse(
            **status,
            registered=True,
            domain=domain,
        )


# -------------
# Frontend glue
# -------------

if os.path.isdir(FRONTEND_DIR):
    app.mount(
        "/static",
        StaticFiles(directory=FRONTEND_DIR),
        name="static",
    )

if os.path.isdir(DATA_DIR):
    app.mount(
        "/data",
        StaticFiles(directory=DATA_DIR),
        name="data",
    )


def serve_frontend_html(filename: str) -> FileResponse:
    page_path = os.path.join(FRONTEND_DIR, filename)
    if not os.path.exists(page_path):
        raise HTTPException(status_code=404, detail=f"{filename} not found")
    return FileResponse(page_path)


@app.get("/")
async def home_page() -> FileResponse:
    return serve_frontend_html("index.html")


@app.get("/predictor")
async def predictor_page() -> FileResponse:
    return serve_frontend_html("predictor.html")


@app.get("/search")
async def search_page() -> FileResponse:
    return serve_frontend_html("search.html")


@app.get("/data_detail")
async def data_detail_page() -> FileResponse:
    return serve_frontend_html("data_detail.html")


@app.get("/blog")
async def blog_page() -> FileResponse:
    return serve_frontend_html("blog.html")


@app.get("/contact")
async def contact_page() -> FileResponse:
    return serve_frontend_html("contact.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.app:app", host="127.0.0.1", port=8000, reload=True)
