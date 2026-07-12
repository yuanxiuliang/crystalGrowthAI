"""
FastAPI backend (v1 demo)

This backend is intentionally self-contained under `web/` so it can be
deployed independently on a CentOS server. It:

- Loads runtime assets from `web/backend/runtime/`:
  - model checkpoint (`model/rawdata_v1.pth`)
  - feature artifacts (`features/*.pkl`, `features/*.json`)
  - raw material table (`lib/raw_table.json`)
- Assumes these runtime assets are prepared by `web/pack_runtime.sh`
- Recomputes Magpie features for a given formula
- Returns a JSON prediction for the growth method and related heads

Run locally (from project root):
    uvicorn web.backend.app:app --reload --port 8000
"""

import json
import os
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from matminer.featurizers.composition import ElementProperty
from pydantic import BaseModel
from pymatgen.core import Composition
import torch.nn as nn
import torch.nn.functional as F


# -----------------------
# Paths and configuration
# -----------------------

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_ROOT = os.path.dirname(BACKEND_DIR)
RUNTIME_DIR = os.path.join(BACKEND_DIR, "runtime")

DEFAULT_FEATURES_PATH = os.path.join(RUNTIME_DIR, "features", "raw_features.pkl")
DEFAULT_FEATURE_COLS_PATH = os.path.join(RUNTIME_DIR, "features", "feature_cols.json")
DEFAULT_ADD_VOCAB_PATH = os.path.join(RUNTIME_DIR, "features", "additive_vocab.json")
DEFAULT_CHECKPOINT_PATH = os.path.join(RUNTIME_DIR, "model", "rawdata_v1.pth")
DEFAULT_RAW_TABLE_PATH = os.path.join(RUNTIME_DIR, "lib", "raw_table.json")
FRONTEND_DIR = os.path.join(WEB_ROOT, "frontend")


# --------------
# Model classes
# --------------


class ModelConfig(BaseModel):
    """Model hyperparameters (keep in sync with training-side config)."""

    in_dim: int = 132
    hidden_dim: int = 256
    dropout: float = 0.1

    n_method: int = 2
    n_strategy: int = 6
    n_additive: int = 28
    n_raw_table: int = 267
    raw_emb_dim: int = 256


class MLPBackbone(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CrystalGrowthMultiHeadNet(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.backbone = MLPBackbone(cfg.in_dim, cfg.hidden_dim, cfg.dropout)

        self.method_head = nn.Linear(cfg.hidden_dim, cfg.n_method)
        self.strategy_head = nn.Linear(cfg.hidden_dim, cfg.n_strategy)
        self.additive_head = nn.Linear(cfg.hidden_dim, cfg.n_additive)
        self.additive_ratio_head = nn.Linear(cfg.hidden_dim, 1)
        self.thermal_head = nn.Linear(cfg.hidden_dim, 3)

        self.raw_emb = nn.Embedding(cfg.n_raw_table, cfg.raw_emb_dim)
        self.h_proj = nn.Linear(cfg.hidden_dim, cfg.raw_emb_dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        raw_candidates_idx: torch.Tensor,
        raw_mask: torch.Tensor,
    ):
        h = self.backbone(x)

        method_logits = self.method_head(h)
        strategy_logits = self.strategy_head(h)
        additive_logits = self.additive_head(h)
        additive_ratio = self.additive_ratio_head(h).squeeze(-1)
        thermal = self.thermal_head(h)

        if raw_candidates_idx.numel() == 0:
            raw_logits = torch.empty(
                (x.size(0), 0), dtype=torch.float32, device=x.device
            )
        else:
            idx = raw_candidates_idx.clone()
            idx = torch.where(idx < 0, torch.zeros_like(idx), idx)
            e = self.raw_emb(idx)
            q = self.h_proj(h).unsqueeze(1)
            raw_logits = (e * q).sum(dim=-1)
            raw_logits = raw_logits.masked_fill(~raw_mask, float("-inf"))

        return {
            "method_logits": method_logits,
            "strategy_logits": strategy_logits,
            "additive_logits": additive_logits,
            "additive_ratio": additive_ratio,
            "thermal": thermal,
            "raw_logits": raw_logits,
        }


# -----------------------------
# Feature / library helper functions
# -----------------------------


def infer_feature_cols(features_path: str) -> List[str]:
    """Infer which columns are X features by excluding Y and string meta columns."""
    if not os.path.exists(features_path):
        raise FileNotFoundError(f"features file not found: {features_path}")
    df = joblib.load(features_path)

    method_col = "method_label"
    strategy_col = "strategy_label"
    additive_label_col = "additive_label"
    additive_ratio_col = "additive_ratio"
    thermal_cols = ["T_high", "T_low", "Duration"]
    string_meta_cols = ["sample_id", "additive_main"]

    label_cols = [method_col, strategy_col, additive_label_col, additive_ratio_col] + thermal_cols
    feature_cols = [
        c for c in df.columns if c not in label_cols and c not in string_meta_cols
    ]
    if len(feature_cols) != 132:
        print(f"[backend] Warning: inferred {len(feature_cols)} feature columns (expected 132).")
    return feature_cols


def build_additive_vocab(features_path: str) -> Dict[int, str]:
    """
    从 features.pkl 中恢复 additive_label -> additive_main 的粗略映射，
    用于在预测时还原“主添加剂/传输剂”的具体化学式。
    """
    df = joblib.load(features_path)
    if "additive_label" not in df.columns or "additive_main" not in df.columns:
        return {}
    # 按 label 分组取第一个 main 作为代表
    grouped = df.groupby("additive_label")["additive_main"].first()
    vocab: Dict[int, str] = {}
    for k, v in grouped.items():
        try:
            vocab[int(k)] = str(v)
        except Exception:
            continue
    return vocab


def load_feature_cols(feature_cols_path: str, features_path: str) -> List[str]:
    """
    Prefer precomputed feature_cols.json for runtime portability.
    Fallback to inferring from features.pkl if needed.
    """
    if os.path.exists(feature_cols_path):
        with open(feature_cols_path, "r", encoding="utf-8") as f:
            cols = json.load(f)
        if isinstance(cols, list) and cols:
            return [str(c) for c in cols]
        raise ValueError(f"invalid feature_cols.json: {feature_cols_path}")
    return infer_feature_cols(features_path)


def load_additive_vocab(add_vocab_path: str, features_path: str) -> Dict[int, str]:
    """
    Prefer precomputed additive_vocab.json for runtime portability.
    Fallback to building from features.pkl if needed.
    """
    if os.path.exists(add_vocab_path):
        with open(add_vocab_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            vocab: Dict[int, str] = {}
            for k, v in data.items():
                try:
                    vocab[int(k)] = str(v)
                except Exception:
                    continue
            return vocab
        raise ValueError(f"invalid additive_vocab.json: {add_vocab_path}")
    return build_additive_vocab(features_path)


def featurize_formula_magpie(formula: str, feature_cols: List[str]) -> np.ndarray:
    """Compute Magpie features for a single formula, matching training feature order."""
    comp = Composition(str(formula))
    df = pd.DataFrame({"formula": [str(formula)]})
    df["comp_obj"] = [comp]

    ep = ElementProperty.from_preset(preset_name="magpie")
    # 避免 macOS 下 spawn 多进程在某些运行方式（如 stdin）引发递归导入问题
    ep.set_n_jobs(1)
    df = ep.featurize_dataframe(df, col_id="comp_obj")

    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected Magpie feature columns: {missing[:5]} ... (total {len(missing)})")

    x = df[feature_cols].to_numpy(dtype=np.float32)[0]
    return x


def load_raw_table(raw_table_path: str) -> List[str]:
    """
    加载全局原料库 raw_table（化学式字符串列表）。

    注意：
    - raw_table 由 library.py 构建，表示“所有可能被当作原料/自助熔的化学物”
    - 这里不会做任何过滤，只做最基本的存在检查和类型检查
    """
    if not os.path.exists(raw_table_path):
        raise FileNotFoundError(f"raw_table not found: {raw_table_path}")
    with open(raw_table_path, "r", encoding="utf-8") as f:
        raw_table = json.load(f)
    if not isinstance(raw_table, list):
        raise ValueError("raw_table.json must be a JSON list of formula strings")
    return [str(x).strip() for x in raw_table if str(x).strip()]


def elements_of_formula(formula: str) -> List[str]:
    """返回化学式中包含的元素符号列表。"""
    try:
        comp = Composition(formula)
        return [e.symbol for e in comp.elements]
    except Exception:
        return []


def compute_hardcoded_raw_ratios(
    formula: str,
    selected_raw: List[dict],
) -> dict:
    """
    根据目标晶体化学式和选中的原料集合，给出一个简单的硬编码原料摩尔比建议。

    与 CLI 版 predict.py 中的规则保持一致（v1，演示级）：
    1) 若全部选中的原料都是单质元素，且都是目标晶体元素的子集：
       - 直接使用目标化学式的计量比作为推荐原料比。
    2) 若每个原料只负责一个目标元素：
       - 对于该元素 e，用 ν_e / n_{r,e} 决定原料 f 的相对用量，
         再整体归一化为相对整数比。
    3) 其它更复杂的情况：
       - 默认所有原料比为 1；
       - 若有原料本身的化学式等于目标化合物（前驱体），则给它一个较大的固定权重。
    """
    ratios: dict = {}

    # 解析目标晶体计量比
    try:
        comp_target = Composition(formula)
        target_el_amt = comp_target.get_el_amt_dict()
    except Exception:
        comp_target = None
        target_el_amt = {}

    if not selected_raw:
        return ratios

    # 收集原料的化学式和元素信息
    raw_formulas: List[str] = []
    raw_is_pure_element: List[bool] = []

    for r in selected_raw:
        f = str(r.get("formula", "") or "").strip()
        if not f:
            continue
        raw_formulas.append(f)
        els = elements_of_formula(f)
        raw_is_pure_element.append(len(els) == 1)

    if not raw_formulas:
        return ratios

    # 情形 1：全部是单质元素，且都是目标晶体元素的子集 → 用化学计量比
    if comp_target is not None and all(raw_is_pure_element):
        target_els = set(target_el_amt.keys())
        raw_els = {elements_of_formula(f)[0] for f in raw_formulas}
        if raw_els and raw_els.issubset(target_els):
            for f in raw_formulas:
                el = elements_of_formula(f)[0]
                ratios[f] = float(target_el_amt.get(el, 1.0))
            return ratios

    # 情形 2：每个原料只负责一个目标元素
    if comp_target is not None:
        target_els = set(target_el_amt.keys())
        raw_unique_el = {}
        for f in raw_formulas:
            try:
                comp_r = Composition(f)
                el_amt_r = comp_r.get_el_amt_dict()
            except Exception:
                continue
            shared = [e for e in el_amt_r.keys() if e in target_els]
            if len(shared) == 1:
                raw_unique_el[f] = (shared[0], el_amt_r[shared[0]])

        if raw_unique_el and len(raw_unique_el) == len(raw_formulas):
            base_ratios = []
            for f in raw_formulas:
                el, n_re = raw_unique_el.get(f, (None, 0.0))
                if el is None or n_re <= 0:
                    base_ratios.append(0.0)
                    continue
                nu_e = float(target_el_amt.get(el, 0.0))
                if nu_e <= 0:
                    base_ratios.append(0.0)
                    continue
                base_ratios.append(nu_e / n_re)

            positive = [b for b in base_ratios if b > 0]
            if positive:
                min_b = min(positive)
                norm = [b / min_b if b > 0 else 0.0 for b in base_ratios]
                for f, val in zip(raw_formulas, norm):
                    ratios[f] = float(round(val)) if val > 0 else 0.0
                ratios = {f: v for f, v in ratios.items() if v > 0}
                if ratios:
                    return ratios

    # 情形 3：兜底规则
    for f in raw_formulas:
        ratios[f] = 1.0

    if comp_target is not None:
        for f in raw_formulas:
            try:
                comp_r = Composition(f)
                if comp_r.reduced_formula == comp_target.reduced_formula:
                    ratios[f] = 10.0
            except Exception:
                continue

    return ratios


def load_model_and_features(
    checkpoint_path: str = DEFAULT_CHECKPOINT_PATH,
    features_path: str = DEFAULT_FEATURES_PATH,
    feature_cols_path: str = DEFAULT_FEATURE_COLS_PATH,
    add_vocab_path: str = DEFAULT_ADD_VOCAB_PATH,
) -> Tuple[CrystalGrowthMultiHeadNet, ModelConfig, List[str], str, Dict[int, str]]:
    """Load trained model, its config, feature column order, additive vocab, and device."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg_dict = ckpt.get("config", {})
    cfg = ModelConfig(**cfg_dict)

    model = CrystalGrowthMultiHeadNet(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    feature_cols = load_feature_cols(feature_cols_path, features_path)
    additive_vocab = load_additive_vocab(add_vocab_path, features_path)
    return model, cfg, feature_cols, device, additive_vocab


# -----------------------
# FastAPI app definition
# -----------------------


app = FastAPI(title="Crystal Growth Demo API (v1)")

# Allow local frontend and simple cross-origin requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    formula: str


class PredictResponse(BaseModel):
    formula: str
    method: str
    method_display: str
    method_probs: dict
    strategy_code: str
    strategy_text: str
    additive_class_id: int
    additive_role: str
    additive_formula: str
    additive_ratio: float
    thermal: dict
    raw_selected: List[Dict[str, Any]]
    raw_ratios: Dict[str, float]


# Load model, features, additive vocab, and raw library at startup
MODEL, CFG, FEATURE_COLS, DEVICE, ADDITIVE_VOCAB = load_model_and_features()
RAW_TABLE = load_raw_table(DEFAULT_RAW_TABLE_PATH)
print(f"[backend] Loaded model on device: {DEVICE}")


@app.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest) -> PredictResponse:
    formula = req.formula.strip()
    if not formula:
        raise HTTPException(status_code=400, detail="Formula must not be empty.")

    try:
        x_np = featurize_formula_magpie(formula, FEATURE_COLS)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to featurize formula: {e}")

    x = torch.from_numpy(x_np).unsqueeze(0).to(DEVICE)

    # ---- 构造原料候选子库（简单元素交集规则，与 CLI 对齐） ----
    tgt_els = set(elements_of_formula(formula))
    cand_indices: List[int] = []
    for i, f in enumerate(RAW_TABLE):
        els = set(elements_of_formula(f))
        if els and (els & tgt_els):
            cand_indices.append(i)

    if cand_indices:
        raw_candidates_idx = (
            torch.tensor(cand_indices, dtype=torch.long, device=DEVICE)
            .unsqueeze(0)
        )  # [1, K]
        raw_mask = torch.ones_like(raw_candidates_idx, dtype=torch.bool)
    else:
        raw_candidates_idx = torch.empty((1, 0), dtype=torch.long, device=DEVICE)
        raw_mask = torch.zeros((1, 0), dtype=torch.bool, device=DEVICE)

    with torch.no_grad():
        outputs = MODEL(x, raw_candidates_idx, raw_mask)

    # Decode method
    method_logits = outputs["method_logits"]
    method_probs = torch.softmax(method_logits, dim=-1)[0].cpu().numpy()
    method_idx = int(method_logits.argmax(dim=-1)[0].item())
    method_name = "flux" if method_idx == 0 else "CVT"
    method_display = (
        "chemical vapor transport (CVT)" if method_name == "CVT" else "flux growth"
    )

    # Strategy
    strategy_logits = outputs["strategy_logits"][0].cpu().numpy()
    strategy_idx = int(strategy_logits.argmax())
    strategy_code = f"S{strategy_idx + 1}"
    strategy_descriptions = {
        0: "elemental feed",
        1: "halide-rich feed",
        2: "pre-reacted compound feed",
        3: "oxide-based feed",
        4: "metallic flux",
        5: "precursor/salt feed",
    }
    strategy_text = strategy_descriptions.get(strategy_idx, "unknown strategy")

    # Additive
    additive_logits = outputs["additive_logits"][0].cpu().numpy()
    additive_idx = int(additive_logits.argmax())
    additive_ratio = float(outputs["additive_ratio"][0].cpu().item())
    additive_role = "flux" if method_name == "flux" else "transport agent"
    additive_formula = ADDITIVE_VOCAB.get(additive_idx, "unknown")

    # Thermal
    thermal = outputs["thermal"][0].cpu().numpy()
    T_high, T_low, duration = float(thermal[0]), float(thermal[1]), float(thermal[2])

    # Raw selection head：从候选原料中选出若干推荐原料
    raw_logits = outputs["raw_logits"]  # [1, K]
    if raw_logits.numel() > 0:
        raw_probs = torch.sigmoid(raw_logits)[0].cpu().numpy()
    else:
        raw_probs = np.zeros((0,))
    raw_selected: List[Dict[str, Any]] = []
    if raw_probs.size > 0 and cand_indices:
        n_elements = max(1, len(tgt_els))
        order = np.argsort(-raw_probs)
        top_k = order[:n_elements]
        for idx in top_k:
            sel_formula = RAW_TABLE[cand_indices[idx]]
            raw_selected.append(
                {
                    "formula": sel_formula,
                    "prob": float(raw_probs[idx]),
                }
            )

    raw_ratios: dict = {}
    if raw_selected:
        raw_ratios = compute_hardcoded_raw_ratios(formula, raw_selected)

    return PredictResponse(
        formula=formula,
        method=method_name,
        method_display=method_display,
        method_probs={"flux": float(method_probs[0]), "CVT": float(method_probs[1])},
        strategy_code=strategy_code,
        strategy_text=strategy_text,
        additive_class_id=additive_idx,
        additive_role=additive_role,
        additive_formula=additive_formula,
        additive_ratio=additive_ratio,
        thermal={
            "T_high": T_high,
            "T_low": T_low,
            "duration_h": duration,
        },
        raw_selected=raw_selected,
        raw_ratios=raw_ratios,
    )


# -------------
# Frontend glue
# -------------


if os.path.isdir(FRONTEND_DIR):
    # Serve static frontend under /static
    app.mount(
        "/static",
        StaticFiles(directory=FRONTEND_DIR),
        name="static",
    )


def serve_frontend_html(filename: str) -> FileResponse:
    page_path = os.path.join(FRONTEND_DIR, filename)
    if not os.path.exists(page_path):
        raise HTTPException(status_code=404, detail=f"{filename} not found")
    return FileResponse(page_path)


@app.get("/")
async def home_page() -> FileResponse:
    """Serve home page with module entries."""
    return serve_frontend_html("index.html")


@app.get("/predictor")
async def predictor_page() -> FileResponse:
    """Serve predictor page."""
    return serve_frontend_html("predictor.html")


@app.get("/search")
async def search_page() -> FileResponse:
    """Serve database search placeholder page."""
    return serve_frontend_html("search.html")


@app.get("/blog")
async def blog_page() -> FileResponse:
    """Serve blog placeholder page."""
    return serve_frontend_html("blog.html")


@app.get("/contact")
async def contact_page() -> FileResponse:
    """Serve contact placeholder page."""
    return serve_frontend_html("contact.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("web.backend.app:app", host="0.0.0.0", port=8000, reload=True)
