# 数据清洗与 matminer 特征化

import pandas as pd
import numpy as np
import joblib
import os
import random
import re
from pathlib import Path
from collections import Counter
from matminer.featurizers.composition import ElementProperty
from pymatgen.core import Composition
from pymatgen.core.periodic_table import DummySpecies

# ==========================================
# 第一部分：数据清洗 (Cleaning & Validation)
# ==========================================
_GROWTH_KEYS = ("T_src", "T_crys", "T_s", "T_e", "dur")
_MISSING_TOKENS = {"", "-", "--", "none", "null", "na", "n/a"}
_FORMULA_FORBIDDEN_PATTERNS = (
    # fractional stoichiometry (1/2, 1/3, ...)
    re.compile(r"\d+\s*/\s*\d+"),
    # decimal stoichiometry (0.94, 2.5, ...)
    re.compile(r"\d+\.\d+"),
    # variable oxygen content (Oy, O6+d, O7-d, ...)
    re.compile(r"O(?:\d+(?:\.\d+)?)?[+-]d\b", re.IGNORECASE),
    re.compile(r"Oy\b", re.IGNORECASE),
    # isotope-style numeric prefixes (16O2, 11B2O3, ...)
    re.compile(r"(^|[\(\)\[\]\+\-/:])\d+(?=[A-Z][a-z]?)"),
    # multi-phase / doped separators (A/B, A-B, A:B)
    re.compile(r"[/:-]"),
)


def _safe_float(v):
    """Best-effort float parser; returns None when value is missing/invalid."""
    if v is None:
        return None
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    if isinstance(v, str):
        s = v.strip()
        if not s or s.lower() in _MISSING_TOKENS:
            return None
        try:
            return float(s)
        except Exception:
            return None
    return None


def _normalize_formula_text(v):
    """
    Formula text normalization (syntax only):
    - remove whitespace
    - unify common symbols
    - convert hydrate dot format: CuSO4·5H2O -> CuSO4(H2O)5
    """
    if v is None:
        return ""
    text = str(v).strip()
    if not text:
        return ""

    text = re.sub(r"\s+", "", text)
    text = (
        text.replace("−", "-")
        .replace("–", "-")
        .replace("—", "-")
        .replace("：", ":")
        .replace("／", "/")
        .replace("－", "-")
    )

    if "·" in text:
        parts = text.split("·")
        base = parts[0]
        suffix = []
        for seg in parts[1:]:
            m = re.fullmatch(r"(?P<coef>\d+(?:\.\d+)?)?(?P<solv>H2O|D2O)", seg, flags=re.IGNORECASE)
            if m:
                coef = m.group("coef") or ""
                solv = m.group("solv").upper()
                if solv == "D2O":
                    solv = "H2O"
                suffix.append(f"({solv}){coef}" if coef else f"({solv})")
            else:
                suffix.append("·" + seg)
        text = base + "".join(suffix)

    return text


def _parse_formula_comp(s):
    if not isinstance(s, str):
        return None
    text = s.strip()
    if not text:
        return None
    try:
        comp = Composition(text)
        # DummySpecies（如 M/A/X 占位）可被 Composition 接受，但无法用于 matminer Magpie 特征。
        if any(isinstance(e, DummySpecies) for e in comp.elements):
            return None
        return comp
    except Exception:
        return None


def _is_parseable_formula(s):
    return _parse_formula_comp(s) is not None


def _is_integer_stoichiometry(comp, tol=1e-8):
    return all(abs(float(v) - round(float(v))) <= tol for v in comp.get_el_amt_dict().values())


def _has_forbidden_formula_pattern(formula_text):
    return any(p.search(formula_text) for p in _FORMULA_FORBIDDEN_PATTERNS)


def _normalize_method(v):
    s = str(v).strip()
    low = s.lower()
    if low == "flux":
        return "Flux"
    if low == "cvt":
        return "CVT"
    return ""


def _discover_raw_input_file():
    raw_dir = Path("data/rawData")
    preferred_candidates = [
        raw_dir / "merged_completed_all.jsonl",
        raw_dir / "all_samples.jsonl",
    ]
    for p in preferred_candidates:
        if p.exists():
            return str(p)

    if not raw_dir.exists():
        return str(preferred_candidates[0])

    candidates = [p for p in raw_dir.glob("*.jsonl") if "nonstandard_formula_mapping" not in p.name]
    if not candidates:
        return str(preferred_candidates[0])

    latest = max(candidates, key=lambda p: p.stat().st_mtime)
    return str(latest)


def _extract_method_thermal(rec, method):
    """Return (T_high, T_low) under method-specific key mapping."""
    g = rec.get("growth", {})
    if not isinstance(g, dict):
        return None, None
    if method == "Flux":
        return _safe_float(g.get("T_s")), _safe_float(g.get("T_e"))
    return _safe_float(g.get("T_src")), _safe_float(g.get("T_crys"))


def _reactant_complexity_signature(rec):
    """
    Simplicity ranking features:
    - elemental_count: number of single-element reactants (higher is simpler)
    - compound_complexity: sum of element-kind counts for compound reactants (lower is simpler)
    """
    elemental_count = 0
    compound_complexity = 0
    reactants = rec.get("reactants", [])
    if not isinstance(reactants, list):
        return elemental_count, compound_complexity

    for r in reactants:
        if not isinstance(r, dict):
            continue
        comp = _parse_formula_comp(str(r.get("n", "")).strip())
        if comp is None:
            continue
        n_el = len(comp.elements)
        if n_el == 1:
            elemental_count += 1
        else:
            compound_complexity += n_el

    return elemental_count, compound_complexity


def _pick_representative_by_rule(group_rows, stats):
    """
    Pick one representative row for one normalized formula group.
    Rule order:
    1) method frequency (Flux wins ties)
    2) simpler reactants: more elemental_count, then lower compound_complexity
    3) thermal tie-break: higher duplicate temp-signature frequency,
       then larger |T_high-T_low|, then higher T_high
    4) random fallback
    """
    if len(group_rows) == 1:
        return group_rows[0]

    method_counts = Counter(r.get("method", "") for r in group_rows)
    flux_n = method_counts.get("Flux", 0)
    cvt_n = method_counts.get("CVT", 0)
    winner_method = "Flux" if flux_n >= cvt_n else "CVT"
    if flux_n == cvt_n and flux_n > 0 and cvt_n > 0:
        stats["representative_method_tie_flux_win"] += 1

    candidates = [r for r in group_rows if r.get("method") == winner_method]
    if len(candidates) == 1:
        return candidates[0]

    scored = []
    for rec in candidates:
        elemental_count, compound_complexity = _reactant_complexity_signature(rec)
        t_high, t_low = _extract_method_thermal(rec, winner_method)
        temp_sig = None
        temp_range = float("-inf")
        if t_high is not None and t_low is not None:
            temp_range = abs(float(t_high) - float(t_low))
            temp_sig = (temp_range, float(t_high), float(t_low))
        scored.append({
            "rec": rec,
            "elemental_count": elemental_count,
            "compound_complexity": compound_complexity,
            "temp_sig": temp_sig,
            "temp_range": temp_range,
            "t_high": float(t_high) if t_high is not None else float("-inf"),
        })

    # More elemental reactants is preferred.
    max_elemental = max(x["elemental_count"] for x in scored)
    scored = [x for x in scored if x["elemental_count"] == max_elemental]
    if len(scored) == 1:
        return scored[0]["rec"]

    # Lower compound complexity is preferred.
    min_complex = min(x["compound_complexity"] for x in scored)
    scored = [x for x in scored if x["compound_complexity"] == min_complex]
    if len(scored) == 1:
        return scored[0]["rec"]

    # Prefer repeated thermal intervals.
    temp_freq = Counter(x["temp_sig"] for x in scored)
    max_freq = max(temp_freq.values())
    scored = [x for x in scored if temp_freq[x["temp_sig"]] == max_freq]
    if len(scored) == 1:
        return scored[0]["rec"]

    # Prefer wider thermal window.
    max_range = max(x["temp_range"] for x in scored)
    scored = [x for x in scored if x["temp_range"] == max_range]
    if len(scored) == 1:
        return scored[0]["rec"]

    # Prefer higher high-temperature endpoint.
    max_high = max(x["t_high"] for x in scored)
    scored = [x for x in scored if x["t_high"] == max_high]
    if len(scored) == 1:
        return scored[0]["rec"]

    # Final fallback: random one.
    stats["representative_random_tie"] += 1
    return random.choice(scored)["rec"]


def clean_raw_data(df):
    """
    真数据清洗 + 代表样本选择：
    1) method 规范化为 Flux/CVT
    2) formula/reactants 化学式规范化（不做外部映射替换）
    3) formula 硬过滤：可解析、整数化学计量比、禁用模式
    4) reactants 硬过滤：可解析，且 raw/raw_adtv 元素覆盖目标 formula
    5) 每个 formula_norm 仅保留 1 条代表样本（按 method/复杂度/温区规则）
    """
    print(f"当前输入数据总量: {len(df)}")
    stats = Counter()
    candidate_rows = []

    for _, row in df.iterrows():
        rec = row.to_dict()
        stats["input_rows"] += 1

        # method 规范化
        method_old = rec.get("method", "")
        method_new = _normalize_method(method_old)
        if not method_new:
            stats["drop_invalid_method"] += 1
            continue
        rec["method"] = method_new
        if method_new != method_old:
            stats["method_normalized"] += 1

        # formula: normalize -> hard filters
        formula_raw = str(rec.get("formula", "")).strip()
        formula = formula_raw
        formula = _normalize_formula_text(formula)
        rec["formula"] = formula
        rec["formula_norm"] = formula

        if _has_forbidden_formula_pattern(formula):
            stats["drop_formula_forbidden_pattern"] += 1
            continue
        formula_comp = _parse_formula_comp(formula)
        if formula_comp is None:
            stats["drop_formula_unparseable"] += 1
            continue
        if not _is_integer_stoichiometry(formula_comp):
            stats["drop_formula_non_integer_stoich"] += 1
            continue

        # reactants 清洗
        reactants = rec.get("reactants", [])
        if not isinstance(reactants, list):
            stats["drop_reactants_not_list"] += 1
            continue
        if len(reactants) == 0:
            stats["drop_empty_reactants"] += 1
            continue

        reactants_clean = []
        has_bad_reactant = False
        raw_like_elements = set()
        for r in reactants:
            if not isinstance(r, dict):
                stats["drop_reactant_item_not_dict"] += 1
                has_bad_reactant = True
                break
            r_new = dict(r)

            n_val = str(r_new.get("n", "")).strip()
            n_val = _normalize_formula_text(n_val)
            r_new["n"] = n_val

            # r: numeric -> float, non-positive -> None
            r_val = _safe_float(r_new.get("r"))
            if r_val is None:
                r_new["r"] = None
                stats["reactant_r_missing"] += 1
            elif r_val <= 0:
                r_new["r"] = None
                stats["reactant_r_nonpositive_to_missing"] += 1
            else:
                r_new["r"] = float(r_val)
                stats["reactant_r_numeric"] += 1

            reactants_clean.append(r_new)
            react_comp = _parse_formula_comp(r_new["n"])
            if react_comp is None:
                has_bad_reactant = True
            elif r_new.get("type") in ("raw", "raw_adtv"):
                raw_like_elements.update(e.symbol for e in react_comp.elements)

        rec["reactants"] = reactants_clean

        # growth: 统一 key 与数值类型（不做方向/范围判断）
        growth = rec.get("growth", {})
        if not isinstance(growth, dict):
            growth = {}
            stats["growth_dict_fixed"] += 1
        growth_clean = {}
        for k in _GROWTH_KEYS:
            g_val = _safe_float(growth.get(k))
            growth_clean[k] = float(g_val) if g_val is not None else None
        rec["growth"] = growth_clean

        # 过滤仍不可解析 reactants
        if has_bad_reactant:
            stats["drop_unparseable_reactant"] += 1
            continue

        # 反应物元素覆盖目标 formula 元素（仅 raw/raw_adtv）
        target_elements = {e.symbol for e in formula_comp.elements}
        if not target_elements.issubset(raw_like_elements):
            stats["drop_reactant_not_cover_formula_elements"] += 1
            continue

        candidate_rows.append(rec)

    # 每个 formula_norm 保留 1 条代表样本
    groups = {}
    for rec in candidate_rows:
        key = rec.get("formula_norm", "")
        groups.setdefault(key, []).append(rec)

    selected_rows = []
    for key, rows_same_formula in groups.items():
        if not key:
            continue
        selected_rows.append(_pick_representative_by_rule(rows_same_formula, stats))
    stats["formula_groups_after_filter"] = len(groups)
    stats["representative_dropped_rows"] = len(candidate_rows) - len(selected_rows)

    df_clean = pd.DataFrame(selected_rows)
    print(
        "清洗完成: "
        f"{len(df_clean)}/{len(df)} 条保留, "
        f"method规范化={stats['method_normalized']}, "
        f"丢弃method无效={stats['drop_invalid_method']}, "
        f"丢弃formula禁用模式={stats['drop_formula_forbidden_pattern']}, "
        f"丢弃formula不可解析={stats['drop_formula_unparseable']}, "
        f"丢弃formula非整数化学计量比={stats['drop_formula_non_integer_stoich']}, "
        f"丢弃reactant不可解析={stats['drop_unparseable_reactant']}, "
        f"丢弃元素不覆盖={stats['drop_reactant_not_cover_formula_elements']}, "
        f"代表样本筛掉={stats['representative_dropped_rows']}"
    )
    return df_clean

# ==========================================
# 第二部分：数据特征化 (Featurization)
# ==========================================
def featurize_pipeline(df):
    """
    根据“单晶 -> 工艺”映射逻辑重构的特征化流水线。
    输出：132维 Magpie 输入 + 目标输出标签
    - method_label
    - additive_present / additive_label
    - T_1 / T_2 (+ masks)
    """
    
    # ==========================================
    # X：输入特征（先做）
    # ==========================================
    # 1) Matminer 单晶特征提取 (输入特征：X)
    print("调用 Matminer 提取 132维 Magpie 指纹...")
    df['comp_obj'] = df['formula'].apply(lambda x: Composition(x))
    ep = ElementProperty.from_preset(preset_name="magpie")
    # 在 macOS + spawn 启动方式下，多进程特征化容易触发递归导入问题，固定单进程更稳妥。
    ep.set_n_jobs(1)
    df = ep.featurize_dataframe(df, col_id='comp_obj')

    # ==========================================
    # Y：输出标签（后做，按自然逻辑顺序）
    # ==========================================
    # 2) 生长方法类型（分类头）
    df['method_label'] = df['method'].map({'Flux': 0, 'CVT': 1}).fillna(0)

    # 3) 添加剂检测与主添加剂类别（分类头）
    # 逻辑：
    # - 显式添加剂：type ∈ {adtv, raw_adtv}
    # - 若无显式添加剂：启用隐式推断（元素不相交 + 相对投料比例）
    # - additive_present: 0/1
    # - additive_label: 主添加剂类别；无添加剂时映射到 "__NONE__"
    def extract_additive_features(row):
        reactants = row.get('reactants', [])
        if not isinstance(reactants, list) or len(reactants) == 0:
            return "__NONE__", 0.0

        # 目标晶体元素集合
        try:
            comp_target = Composition(str(row.get('formula', '')))
            target_elements = {e.symbol for e in comp_target.elements}
        except Exception:
            target_elements = set()

        parsed_reactants = []
        positive_r_values = []

        for r in reactants:
            r_val = _safe_float(r.get('r'))
            n_text = str(r.get('n', '')).strip()
            if not n_text:
                continue
            try:
                comp_r = Composition(n_text)
                n_std = comp_r.reduced_formula
                r_elements = {e.symbol for e in comp_r.elements}
            except Exception:
                n_std = n_text
                r_elements = set()
            parsed_reactants.append({
                "type": r.get('type'),
                "n_std": n_std,
                "elements": r_elements,
                "r": r_val,
            })
            if r_val is not None and r_val > 0:
                positive_r_values.append(float(r_val))

        if not parsed_reactants:
            return "__NONE__", 0.0

        explicit_additives = [
            x for x in parsed_reactants if x["type"] in ('adtv', 'raw_adtv')
        ]

        inferred_additives = []
        if not explicit_additives:
            # 强规则：与目标元素完全不相交的原料，视为隐式添加剂候选。
            for x in parsed_reactants:
                if target_elements and x["elements"] and target_elements.isdisjoint(x["elements"]):
                    inferred_additives.append(x)

            # 弱规则：按相对投料比例推断（仅在存在可用 r 时启用）。
            # 当某反应物与目标元素重叠较少且投料显著高于中位数时，视作添加剂候选。
            ref_r = float(np.median(positive_r_values)) if positive_r_values else None
            if ref_r is not None and ref_r > 0 and target_elements:
                for x in parsed_reactants:
                    if x in inferred_additives:
                        continue
                    r_val = x["r"]
                    if r_val is None or r_val <= 0 or not x["elements"]:
                        continue
                    overlap_frac = len(x["elements"] & target_elements) / max(len(x["elements"]), 1)
                    ratio_norm = float(r_val) / ref_r
                    if overlap_frac <= 0.5 and ratio_norm >= 2.0:
                        inferred_additives.append(x)

        additive_candidates = explicit_additives if explicit_additives else inferred_additives
        if not additive_candidates:
            return "__NONE__", 0.0

        with_r = [x for x in additive_candidates if x["r"] is not None and x["r"] > 0]
        if with_r:
            with_r.sort(key=lambda x: (-float(x["r"]), str(x["n_std"])))
            additive_main = str(with_r[0]["n_std"])
        else:
            additive_main = sorted(str(x["n_std"]) for x in additive_candidates)[0]

        return additive_main, 1.0

    df[['additive_main', 'additive_present']] = df.apply(
        lambda x: pd.Series(extract_additive_features(x)), axis=1
    )
    df['additive_present'] = df['additive_present'].astype(int)

    # 添加剂类别 label（包含显式无添加剂类 "__NONE__"）
    additive_vocab = sorted(set(df['additive_main'].astype(str).tolist()))
    if "__NONE__" in additive_vocab:
        additive_vocab = ["__NONE__"] + [x for x in additive_vocab if x != "__NONE__"]
    else:
        additive_vocab = ["__NONE__"] + additive_vocab
    additive_to_idx = {name: idx for idx, name in enumerate(additive_vocab)}
    df['additive_label'] = df['additive_main'].map(additive_to_idx).fillna(0).astype(int)

    # 4) 生长参数（回归头：T_1 / T_2，不假设温度高低方向）
    print("提取 T_1, T_2...")
    def extract_thermal(row):
        g = row.get('growth', {})
        if str(row['method']).lower() == 'flux':
            raw_t1, raw_t2 = g.get('T_s', None), g.get('T_e', None)
        else:  # CVT
            raw_t1, raw_t2 = g.get('T_src', None), g.get('T_crys', None)

        t1 = _safe_float(raw_t1)
        t2 = _safe_float(raw_t2)

        return (
            float(t1) if t1 is not None else 0.0,
            float(t2) if t2 is not None else 0.0,
            1.0 if t1 is not None else 0.0,
            1.0 if t2 is not None else 0.0,
        )

    df[['T_1', 'T_2', 'T_1_mask', 'T_2_mask']] = df.apply(
        lambda x: pd.Series(extract_thermal(x)), axis=1
    )

    # 6) 整理最终特征矩阵
    # 移除对象列，只保留 Magpie 数据、ID、以及预测目标
    cols_to_drop = ['comp_obj', 'reactants', 'growth', 'method', 'formula', 'formula_norm', 'additive']
    df_final = df.drop(columns=[c for c in cols_to_drop if c in df.columns])
    
    # 建议：确保所有列名都是字符串，方便 joblib 保存
    df_final.columns = [str(c) for c in df_final.columns]
    
    return df_final

# ==========================================
# 主入口：自适应路径处理
# ==========================================
def run_preprocess(
    mode='dummy',
    input_path=None,
    output_path=None,
    clean_keep_path=None,
):
    """
    mode: 'dummy' 或 'raw'
    input_path/output_path: 可选覆盖默认输入/输出路径
    clean_keep_path: 若提供，则额外保存清洗后的 keep jsonl（供训练标签构造对齐）
    """
    path_map = {
        'dummy': ('data/dammyData/test.jsonl', 'features/dummy_features.pkl'),
        'raw': (_discover_raw_input_file(), 'features/raw_features.pkl')
    }

    default_input_path, default_output_path = path_map[mode]
    input_path = input_path or default_input_path
    output_path = output_path or default_output_path
    
    if not os.path.exists(input_path):
        print(f"找不到输入文件: {input_path}")
        return None

    print(f"--- 开始处理模式: {mode} ---")
    
    # 读取
    df = pd.read_json(input_path, lines=True)
    
    # 模块 1：清洗
    df_clean = clean_raw_data(df)

    # 可选：保存清洗后的 keep 集，保证与特征文件同版本对齐
    if clean_keep_path:
        keep_dir = os.path.dirname(clean_keep_path)
        if keep_dir:
            os.makedirs(keep_dir, exist_ok=True)
        df_clean.to_json(clean_keep_path, orient='records', lines=True, force_ascii=False)
        print(f"清洗keep数据已保存: {clean_keep_path} (rows={len(df_clean)})")
    
    # 模块 2：特征化
    df_final = featurize_pipeline(df_clean)
    
    # 保存
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    joblib.dump(df_final, output_path)
    print(f"处理成功！保存至: {output_path}，总维度: {df_final.shape[1]}")
    return {
        "mode": mode,
        "input_path": input_path,
        "features_path": output_path,
        "clean_keep_path": clean_keep_path,
        "n_input": int(len(df)),
        "n_clean": int(len(df_clean)),
        "n_features_rows": int(len(df_final)),
    }

if __name__ == "__main__":
    # 默认跑真数据；如需小样调试，可手动改为 mode='dummy'
    run_preprocess(mode='raw')
