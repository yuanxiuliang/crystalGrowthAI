from __future__ import annotations

import json
import math
import re
import shutil
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from pymatgen.core import Composition, Element
from pymatgen.core.periodic_table import DummySpecies

THIS_DIR = Path(__file__).resolve().parent
V3_ROOT = THIS_DIR.parent
PROJECT_ROOT = V3_ROOT.parent.parent
V2_ROOT = PROJECT_ROOT / "model_iterations" / "v2.0.0"

DATA_RAW_DIR = V3_ROOT / "data" / "raw"
DATA_MAPPINGS_DIR = V3_ROOT / "data" / "mappings"
DATA_CLEANED_DIR = V3_ROOT / "data" / "cleaned"
DATA_OBJECTS_DIR = V3_ROOT / "data" / "objects"
DATA_SPLITS_DIR = V3_ROOT / "data" / "splits"
LIB_CHEM_DIR = V3_ROOT / "lib" / "chem"
LIB_CANDIDATES_DIR = V3_ROOT / "lib" / "candidates"
LIB_CONFIG_DIR = V3_ROOT / "lib" / "config"
FEATURES_DIR = V3_ROOT / "features"
MODELS_DIR = V3_ROOT / "models"
REPORTS_DIR = V3_ROOT / "reports"

DEFAULT_EXTERNAL_INPUT = DATA_RAW_DIR / "merged_all.jsonl"

TEMP_MIN = -50.0
TEMP_MAX = 3000.0
TEMP_BIN_SIZE = 10.0
DUR_BIN_SIZE = 5.0

METHOD_MAP = {"flux": "Flux", "cvt": "CVT"}
METHOD_LABELS = ["Flux", "CVT"]
METHOD_TO_INDEX = {name: idx for idx, name in enumerate(METHOD_LABELS)}
BLOCK_VOCAB = {"s": 0, "p": 1, "d": 2, "f": 3}
DEFAULT_MAX_FORMULA_ELEMS = 9
OBJECT_FEATURE_DIM = 12

REACTANT_NAME_TO_FORMULA_PATH = DATA_MAPPINGS_DIR / "reactant_name_to_formula.json"
REACTANT_DROP_EXACT_PATH = DATA_MAPPINGS_DIR / "reactant_drop_exact.json"
REACTANT_DROP_SUBSTRINGS_PATH = DATA_MAPPINGS_DIR / "reactant_drop_substrings.json"
REACTANT_TRAILING_SUFFIXES_PATH = DATA_MAPPINGS_DIR / "reactant_trailing_suffixes.json"
REACTANT_STRIP_PARENS_RE = re.compile(r"\([^()]*\)")

V2_REACTANT_MAPPINGS = {
    REACTANT_NAME_TO_FORMULA_PATH.name: V2_ROOT / "data" / "mappings" / "reactant_name_to_formula.json",
    REACTANT_DROP_EXACT_PATH.name: V2_ROOT / "data" / "mappings" / "reactant_drop_exact.json",
    REACTANT_DROP_SUBSTRINGS_PATH.name: V2_ROOT / "data" / "mappings" / "reactant_drop_substrings.json",
    REACTANT_TRAILING_SUFFIXES_PATH.name: V2_ROOT / "data" / "mappings" / "reactant_trailing_suffixes.json",
}


@dataclass(frozen=True)
class ElementObject:
    symbol: str
    Z: int
    period: int
    group: int
    block: str
    electronegativity: float
    valence_electrons: float
    radius: float
    amount: float
    fraction: float

    def as_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.symbol,
            "Z": self.Z,
            "period": self.period,
            "group": self.group,
            "block": self.block,
            "electronegativity": self.electronegativity,
            "valence_electrons": self.valence_electrons,
            "radius": self.radius,
            "amount": self.amount,
            "fraction": self.fraction,
        }


def ensure_v3_dirs() -> None:
    for path in (
        DATA_RAW_DIR,
        DATA_MAPPINGS_DIR,
        DATA_CLEANED_DIR,
        DATA_OBJECTS_DIR,
        DATA_SPLITS_DIR,
        LIB_CHEM_DIR,
        LIB_CANDIDATES_DIR,
        LIB_CONFIG_DIR,
        FEATURES_DIR,
        MODELS_DIR,
        REPORTS_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


def bootstrap_v3_mapping_assets() -> None:
    for dst_name, src_path in V2_REACTANT_MAPPINGS.items():
        dst_path = DATA_MAPPINGS_DIR / dst_name
        if dst_path.exists():
            continue
        if not src_path.exists():
            raise FileNotFoundError(f"required v2 mapping asset not found: {src_path}")
        shutil.copyfile(src_path, dst_path)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_json(path: Path, payload: Any) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_torch(path: Path, payload: Any) -> None:
    torch.save(payload, path)


def load_torch(path: Path) -> Any:
    return torch.load(path, map_location="cpu")


@lru_cache(maxsize=1)
def get_reactant_name_to_formula_map() -> Dict[str, str]:
    payload = load_json(REACTANT_NAME_TO_FORMULA_PATH)
    return {str(k).strip().lower(): str(v).strip() for k, v in payload.items()}


@lru_cache(maxsize=1)
def get_reactant_drop_exact_set() -> set[str]:
    payload = load_json(REACTANT_DROP_EXACT_PATH)
    return {str(item).strip().lower() for item in payload if str(item).strip()}


@lru_cache(maxsize=1)
def get_reactant_drop_substrings() -> Tuple[str, ...]:
    payload = load_json(REACTANT_DROP_SUBSTRINGS_PATH)
    return tuple(str(item).strip().lower() for item in payload if str(item).strip())


@lru_cache(maxsize=1)
def get_reactant_trailing_suffixes() -> Tuple[str, ...]:
    payload = load_json(REACTANT_TRAILING_SUFFIXES_PATH)
    return tuple(str(item).strip().lower() for item in payload if str(item).strip())


def normalize_formula_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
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
            match = re.fullmatch(r"(?P<coef>\d+(?:\.\d+)?)?(?P<solv>H2O|D2O)", seg, flags=re.IGNORECASE)
            if match:
                coef = match.group("coef") or ""
                solv = match.group("solv").upper().replace("D2O", "H2O")
                suffix.append(f"({solv}){coef}" if coef else f"({solv})")
            else:
                suffix.append("·" + seg)
        text = base + "".join(suffix)
    return text


def _format_fraction(num: int, den: int) -> str:
    value = num / den
    return f"{value:.6f}".rstrip("0").rstrip(".")


def normalize_numeric_fractions(text: str) -> str:
    if "/" not in text or "%" in text:
        return text

    def _repl(match: re.Match[str]) -> str:
        num = int(match.group("num"))
        den = int(match.group("den"))
        if den == 0:
            return match.group(0)
        return _format_fraction(num, den)

    return re.sub(r"(?P<num>\d+)\/(?P<den>\d+)", _repl, text)


def normalize_formula_candidate(value: Any) -> str:
    text = normalize_formula_text(value)
    if not text:
        return ""
    return normalize_numeric_fractions(text)


def safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        if math.isnan(float(value)):
            return None
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except Exception:
        return None


def normalize_optional_float(value: Any) -> Tuple[bool, Optional[float]]:
    if value is None:
        return True, None
    if isinstance(value, (int, float)):
        if math.isnan(float(value)):
            return True, None
        return True, float(value)
    text = str(value).strip()
    if not text or text.lower() == "null":
        return True, None
    try:
        return True, float(text)
    except Exception:
        return False, None


def parse_composition(text: str) -> Optional[Composition]:
    try:
        comp = Composition(text)
    except Exception:
        normalized = normalize_numeric_fractions(text)
        if normalized == text:
            return None
        try:
            comp = Composition(normalized)
        except Exception:
            return None
    if any(isinstance(e, DummySpecies) for e in comp.elements):
        return None
    return comp


def ordered_elements_from_formula(formula: str) -> List[str]:
    tokens = re.findall(r"[A-Z][a-z]?|\d+(?:\.\d+)?|[\(\)\[\]]", formula)
    ordered: List[str] = []
    seen = set()
    for token in tokens:
        if re.fullmatch(r"[A-Z][a-z]?", token):
            if token not in seen:
                ordered.append(token)
                seen.add(token)
    return ordered


def formula_elements_set(formula: str) -> List[str]:
    comp = parse_composition(formula)
    if comp is None:
        return []
    return sorted(e.symbol for e in comp.elements)


def normalize_method(value: Any) -> str:
    return METHOD_MAP.get(str(value).strip().lower(), "")


def reactant_key(text: str) -> str:
    return normalize_formula_text(text).lower()


def is_isotope_like_reactant(text: str) -> bool:
    return bool(re.fullmatch(r"\d+[A-Z][a-z]?\d*", text))


def strip_reactant_parenthetical_annotations(text: str) -> str:
    current = text
    while True:
        updated = REACTANT_STRIP_PARENS_RE.sub("", current).strip()
        if updated == current:
            return updated
        current = updated


def strip_trailing_reactant_suffixes(text: str) -> str:
    candidate = text
    changed = True
    suffixes = get_reactant_trailing_suffixes()
    while changed and candidate:
        changed = False
        lowered = candidate.lower()
        for suffix in suffixes:
            if lowered.endswith(suffix):
                candidate = candidate[: -len(suffix)].rstrip("-/:,")
                changed = True
                break
    return candidate


def try_parse_reactant_formula(text: str) -> Optional[str]:
    candidate = normalize_formula_candidate(text)
    if not candidate:
        return None
    if parse_composition(candidate) is None:
        return None
    return candidate


def normalize_single_reactant_name(text: str) -> Optional[str]:
    candidate = normalize_formula_text(text)
    if not candidate:
        return None

    reactant_map = get_reactant_name_to_formula_map()
    drop_exact = get_reactant_drop_exact_set()
    drop_substrings = get_reactant_drop_substrings()

    direct = try_parse_reactant_formula(candidate)
    if direct is not None:
        return direct

    key = reactant_key(candidate)
    if key in reactant_map:
        mapped = reactant_map[key]
        return mapped if parse_composition(mapped) is not None else None
    if "graphite" in key:
        return "C"
    if key in drop_exact or is_isotope_like_reactant(candidate):
        return None
    if any(part in key for part in drop_substrings):
        return None
    if key.endswith("solution") and key not in reactant_map:
        return None

    without_parens = strip_reactant_parenthetical_annotations(candidate)
    if without_parens != candidate:
        direct = try_parse_reactant_formula(without_parens)
        if direct is not None:
            return direct
        key = reactant_key(without_parens)
        if key in reactant_map:
            mapped = reactant_map[key]
            return mapped if parse_composition(mapped) is not None else None
        if "graphite" in key:
            return "C"
        candidate = without_parens

    stripped = strip_trailing_reactant_suffixes(candidate)
    if stripped != candidate:
        direct = try_parse_reactant_formula(stripped)
        if direct is not None:
            return direct
        key = reactant_key(stripped)
        if key in reactant_map:
            mapped = reactant_map[key]
            return mapped if parse_composition(mapped) is not None else None
        if "graphite" in key:
            return "C"

    return None


def expand_reactant_names(text: str) -> Optional[List[str]]:
    candidate = normalize_formula_text(text)
    if not candidate:
        return None

    single = normalize_single_reactant_name(candidate)
    if single is not None:
        return [single]

    simplified = strip_reactant_parenthetical_annotations(candidate)
    simplified = strip_trailing_reactant_suffixes(simplified)
    if not simplified:
        return None

    if "/" in simplified and "%" in simplified:
        return None
    if not any(sep in simplified for sep in ("-", "/", ":")):
        return None

    raw_parts = [part.strip() for part in re.split(r"[-/:]", simplified) if part.strip()]
    if len(raw_parts) <= 1:
        return None

    cleaned_parts: List[str] = []
    for part in raw_parts:
        cleaned = normalize_single_reactant_name(part)
        if cleaned is None:
            return None
        cleaned_parts.append(cleaned)
    return cleaned_parts


def _reactant_type_from_raw(value: str, reactant_formula: str, target_elements: Sequence[str]) -> str:
    low = str(value).strip().lower()
    if low == "adtv":
        return "adtv"
    if low == "raw":
        return "raw"
    if low == "raw_adtv":
        reactant_elements = set(formula_elements_set(reactant_formula))
        return "raw" if reactant_elements.intersection(target_elements) else "adtv"
    return "raw"


def dedupe_reactants_by_role(reactants: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    unique: Dict[Tuple[str, str], Dict[str, Any]] = {}
    ordered_keys: List[Tuple[str, str]] = []
    for reactant in reactants:
        name = str(reactant["name"])
        r_type = str(reactant["type"])
        key = (name, r_type)
        if key not in unique:
            unique[key] = {
                "name": name,
                "type": r_type,
                "r": reactant.get("r"),
                "elements": sorted(set(str(el) for el in reactant.get("elements", []))),
            }
            ordered_keys.append(key)
            continue
        existing = unique[key]
        if existing.get("r") is None and reactant.get("r") is not None:
            existing["r"] = reactant.get("r")
        existing["elements"] = sorted(
            set(str(el) for el in existing.get("elements", [])) | set(str(el) for el in reactant.get("elements", []))
        )
    return [unique[key] for key in ordered_keys]


def split_reactants_by_type(reactants: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    raw_reactants: List[Dict[str, Any]] = []
    adtv_reactants: List[Dict[str, Any]] = []
    for reactant in reactants:
        if reactant.get("type") == "adtv":
            adtv_reactants.append(dict(reactant))
        else:
            raw_reactants.append(dict(reactant))
    return raw_reactants, adtv_reactants


def sort_reactants(reactants: Sequence[Dict[str, Any]], target_order: Sequence[str]) -> List[Dict[str, Any]]:
    index_map = {el: idx for idx, el in enumerate(target_order)}

    def raw_sort_key(item: Dict[str, Any]) -> Tuple[int, str]:
        matched = [index_map[el] for el in item["elements"] if el in index_map]
        pos = min(matched) if matched else 10**6
        return (pos, item["name"])

    raw_reactants, adtv_reactants = split_reactants_by_type(reactants)
    return [*sorted(raw_reactants, key=raw_sort_key), *sorted(adtv_reactants, key=lambda item: item["name"])]


def normalize_reactants(reactants: Sequence[Dict[str, Any]], formula_std: str) -> Optional[List[Dict[str, Any]]]:
    if not isinstance(reactants, list) or not reactants:
        return None
    target_order = ordered_elements_from_formula(formula_std)
    target_set = set(target_order)
    normalized: List[Dict[str, Any]] = []
    for reactant in reactants:
        if not isinstance(reactant, dict):
            return None
        expanded_names = expand_reactant_names(str(reactant.get("n", "")))
        if not expanded_names:
            return None
        for name in expanded_names:
            elements = formula_elements_set(name)
            r_type = _reactant_type_from_raw(reactant.get("type", "raw"), name, target_set)
            normalized.append({
                "name": name,
                "type": r_type,
                "r": safe_float(reactant.get("r")),
                "elements": elements,
            })
    return sort_reactants(dedupe_reactants_by_role(normalized), target_order)


def normalize_growth_structure(method: str, growth: Dict[str, Any]) -> Optional[Dict[str, Optional[float]]]:
    if not isinstance(growth, dict):
        return None
    if method == "Flux":
        ok_t1, t1 = normalize_optional_float(growth.get("T_s"))
        ok_t2, t2 = normalize_optional_float(growth.get("T_e"))
        ok_dur, dur = normalize_optional_float(growth.get("dur"))
        if not (ok_t1 and ok_t2 and ok_dur):
            return None
        return {"T_s": t1, "T_e": t2, "dur": dur}
    if method == "CVT":
        ok_t1, t1 = normalize_optional_float(growth.get("T_src"))
        ok_t2, t2 = normalize_optional_float(growth.get("T_crys"))
        ok_dur, dur = normalize_optional_float(growth.get("dur"))
        if not (ok_t1 and ok_t2 and ok_dur):
            return None
        return {"T_src": t1, "T_crys": t2, "dur": dur}
    return None


def normalize_growth(method: str, growth: Dict[str, Any]) -> Optional[Dict[str, Optional[float]]]:
    if not isinstance(growth, dict):
        return None
    if method == "Flux":
        t1 = safe_float(growth.get("T_s"))
        t2 = safe_float(growth.get("T_e"))
        if t1 is None or t2 is None:
            return None
        if bucket_temperature(t1) is None or bucket_temperature(t2) is None:
            return None
        return {"T_s": t1, "T_e": t2, "dur": safe_float(growth.get("dur"))}
    if method == "CVT":
        t1 = safe_float(growth.get("T_src"))
        t2 = safe_float(growth.get("T_crys"))
        if t1 is None or t2 is None:
            return None
        if bucket_temperature(t1) is None or bucket_temperature(t2) is None:
            return None
        return {"T_src": t1, "T_crys": t2, "dur": safe_float(growth.get("dur"))}
    return None


def reactants_cover_target_elements(reactants: Sequence[Dict[str, Any]], target_elements: Sequence[str]) -> bool:
    target_set = set(target_elements)
    covered: set[str] = set()
    for reactant in reactants:
        covered.update(str(el) for el in reactant.get("elements", []))
    return target_set.issubset(covered)


def bucket_temperature(value: float) -> Optional[str]:
    if value is None:
        return None
    if not (TEMP_MIN <= value < TEMP_MAX):
        return None
    idx = int((value - TEMP_MIN) // TEMP_BIN_SIZE)
    return f"TEMP_BIN_{idx}"


def bucket_duration(value: Optional[float]) -> str:
    if value is None:
        return "[NULL]"
    idx = max(0, int(value // DUR_BIN_SIZE))
    return f"DUR_BIN_{idx}"


def build_temp_bin_tokens() -> List[str]:
    n_bins = int((TEMP_MAX - TEMP_MIN) // TEMP_BIN_SIZE)
    return [f"TEMP_BIN_{idx}" for idx in range(n_bins)]


def build_duration_bin_tokens_from_rows(rows: Sequence[Dict[str, Any]]) -> List[str]:
    max_idx = 0
    for row in rows:
        token = str(row.get("duration_label", "[NULL]"))
        if token.startswith("DUR_BIN_"):
            max_idx = max(max_idx, int(token.split("_")[-1]))
    return ["[NULL]"] + [f"DUR_BIN_{idx}" for idx in range(max_idx + 1)]


def build_label_meta(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    temp_tokens = build_temp_bin_tokens()
    dur_tokens = build_duration_bin_tokens_from_rows(rows)
    return {
        "method_to_id": METHOD_TO_INDEX,
        "id_to_method": METHOD_LABELS,
        "temp_to_id": {token: idx for idx, token in enumerate(temp_tokens)},
        "id_to_temp": temp_tokens,
        "dur_to_id": {token: idx for idx, token in enumerate(dur_tokens)},
        "id_to_dur": dur_tokens,
    }


def build_reactant_catalog(records: Sequence[Dict[str, Any]], *, reactant_type: str) -> List[Dict[str, Any]]:
    counter: Dict[str, Dict[str, Any]] = {}
    for rec in records:
        reactant_rows = rec.get("reactants", [])
        for reactant in reactant_rows:
            if reactant.get("type") != reactant_type:
                continue
            formula = str(reactant["name"])
            item = counter.setdefault(
                formula,
                {"formula": formula, "count": 0, "elements": sorted(str(el) for el in reactant.get("elements", []))},
            )
            item["count"] += 1
    return sorted(counter.values(), key=lambda x: (-int(x["count"]), str(x["formula"])))


def group_split_by_formula(records: Sequence[Dict[str, Any]], *, val_ratio: float = 0.15, seed: int = 42) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    import random

    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for rec in records:
        grouped.setdefault(rec["formula_std"], []).append(rec)
    formulas = list(grouped.keys())
    rnd = random.Random(seed)
    rnd.shuffle(formulas)
    n_val = max(1, int(round(len(formulas) * val_ratio)))
    val_formulas = set(formulas[:n_val])
    train_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []
    for formula, group in grouped.items():
        if formula in val_formulas:
            val_rows.extend(group)
        else:
            train_rows.extend(group)
    return train_rows, val_rows


def _valence_electrons_common_chemistry(element: Element) -> float:
    group = element.group or 0
    block = str(element.block)
    if element.symbol == "He":
        return 2.0
    if block == "s":
        return float(group)
    if block == "p":
        return float(group - 10)
    if block == "d":
        return float(group)
    # f-block: sum ns + (n-1)d + (n-2)f from electronic structure as a common-chemistry heuristic.
    n_max = max(n for n, _, _ in element.full_electronic_structure)
    total = 0.0
    for n, orb, count in element.full_electronic_structure:
        if n == n_max and orb == "s":
            total += count
        elif n == n_max - 1 and orb == "d":
            total += count
        elif n == n_max - 2 and orb == "f":
            total += count
    return float(total)


def build_element_property_record(symbol: str) -> Dict[str, Any]:
    el = Element(symbol)
    radius = el.atomic_radius
    radius_value = None if radius is None else float(radius)
    x_value = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        x_raw = el.X
    if x_raw is not None:
        candidate = float(x_raw)
        if not math.isnan(candidate):
            x_value = candidate
    return {
        "symbol": symbol,
        "Z": int(el.Z),
        "period": int(el.row),
        "group": int(el.group or 0),
        "block": str(el.block),
        "electronegativity": x_value,
        "valence_electrons": float(_valence_electrons_common_chemistry(el)),
        "radius": radius_value,
    }


def build_element_property_table(symbols: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    table: Dict[str, Dict[str, Any]] = {}
    for symbol in sorted(set(symbols), key=lambda s: Element(s).Z):
        table[symbol] = build_element_property_record(symbol)
    return table


def formula_to_element_objects(
    formula_std: str,
    *,
    element_property_table: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    comp = parse_composition(formula_std)
    if comp is None:
        raise ValueError(f"formula not parseable: {formula_std}")
    ordered = ordered_elements_from_formula(formula_std)
    amt = comp.get_el_amt_dict()
    total_atoms = float(sum(float(v) for v in amt.values()))
    objects: List[Dict[str, Any]] = []
    for symbol in ordered:
        if symbol not in amt:
            continue
        prop = element_property_table[symbol]
        amount = float(amt[symbol])
        fraction = amount / total_atoms if total_atoms > 0 else 0.0
        objects.append(
            ElementObject(
                symbol=symbol,
                Z=int(prop["Z"]),
                period=int(prop["period"]),
                group=int(prop["group"]),
                block=str(prop["block"]),
                electronegativity=0.0 if prop["electronegativity"] is None else float(prop["electronegativity"]),
                valence_electrons=float(prop["valence_electrons"]),
                radius=0.0 if prop["radius"] is None else float(prop["radius"]),
                amount=amount,
                fraction=fraction,
            ).as_dict()
        )
    return objects


def candidate_object_record(
    formula_std: str,
    *,
    element_property_table: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    objects = formula_to_element_objects(formula_std, element_property_table=element_property_table)
    return {
        "formula": formula_std,
        "elements": [obj["symbol"] for obj in objects],
        "object_sequence": objects,
    }


def collect_all_formula_symbols(rows: Sequence[Dict[str, Any]]) -> List[str]:
    symbols: List[str] = []
    for row in rows:
        formula_std = row.get("formula_std")
        if formula_std:
            symbols.extend(ordered_elements_from_formula(str(formula_std)))
        for reactant in row.get("reactants", []):
            symbols.extend(ordered_elements_from_formula(str(reactant["name"])))
    return symbols


def object_feature_vector(obj: Dict[str, Any]) -> List[float]:
    block = str(obj["block"])
    one_hot = [1.0 if BLOCK_VOCAB[k] == BLOCK_VOCAB[block] else 0.0 for k in ["s", "p", "d", "f"]]
    return [
        float(obj["Z"]),
        float(obj["period"]),
        float(obj["group"]),
        *one_hot,
        float(obj["electronegativity"]),
        float(obj["valence_electrons"]),
        float(obj["radius"]),
        float(obj["amount"]),
        float(obj["fraction"]),
    ]


def build_descriptor_from_object_sequence(
    object_sequence: Sequence[Dict[str, Any]],
    *,
    max_formula_elems: int,
) -> List[float]:
    descriptor: List[float] = []
    for obj in object_sequence[:max_formula_elems]:
        descriptor.extend(object_feature_vector(obj))
    pad_elems = max_formula_elems - min(len(object_sequence), max_formula_elems)
    descriptor.extend([0.0] * (pad_elems * OBJECT_FEATURE_DIM))
    return descriptor


def compute_normalization_stats(rows: Sequence[Sequence[Dict[str, Any]]]) -> Dict[str, Dict[str, float]]:
    fields = ["Z", "period", "group", "electronegativity", "valence_electrons", "radius", "amount", "fraction"]
    values: Dict[str, List[float]] = {field: [] for field in fields}
    for object_sequence in rows:
        for obj in object_sequence:
            for field in fields:
                values[field].append(float(obj[field]))
    stats: Dict[str, Dict[str, float]] = {}
    for field, arr in values.items():
        if not arr:
            stats[field] = {"mean": 0.0, "std": 1.0}
            continue
        mean = sum(arr) / len(arr)
        var = sum((x - mean) ** 2 for x in arr) / len(arr)
        std = math.sqrt(var)
        stats[field] = {"mean": mean, "std": std if std > 1e-8 else 1.0}
    return stats


def normalized_object_feature_vector(obj: Dict[str, Any], stats: Dict[str, Dict[str, float]]) -> List[float]:
    block = str(obj["block"])
    one_hot = [1.0 if block == k else 0.0 for k in ["s", "p", "d", "f"]]
    vals = []
    for field in ["Z", "period", "group", "electronegativity", "valence_electrons", "radius", "amount", "fraction"]:
        mean = float(stats[field]["mean"])
        std = float(stats[field]["std"])
        vals.append((float(obj[field]) - mean) / std)
    return [vals[0], vals[1], vals[2], *one_hot, vals[3], vals[4], vals[5], vals[6], vals[7]]


def normalized_descriptor_from_object_sequence(
    object_sequence: Sequence[Dict[str, Any]],
    *,
    max_formula_elems: int,
    stats: Dict[str, Dict[str, float]],
) -> List[float]:
    descriptor: List[float] = []
    for obj in object_sequence[:max_formula_elems]:
        descriptor.extend(normalized_object_feature_vector(obj, stats))
    pad_elems = max_formula_elems - min(len(object_sequence), max_formula_elems)
    descriptor.extend([0.0] * (pad_elems * OBJECT_FEATURE_DIM))
    return descriptor
