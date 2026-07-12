import json
import os
import argparse
from typing import List, Set

from pymatgen.core import Composition


def _standardize_formula(formula: str) -> str:
    """
    将任意形式的化学式规范化为 pymatgen 的 reduced_formula。
    出错时返回原始字符串的大写去空格版本，保证鲁棒性。
    """
    if not isinstance(formula, str):
        formula = str(formula)
    formula = formula.strip()
    if not formula:
        return ""

    try:
        comp = Composition(formula)
        return comp.reduced_formula  # e.g. 'Fe2O3'
    except Exception:
        # 回退：简单标准化，避免因个别脏数据导致整个流程中断
        return formula.replace(" ", "").upper()


def _ensure_dir(path: str) -> None:
    """确保目录存在。"""
    os.makedirs(path, exist_ok=True)


def _clear_existing_tables(output_dir: str) -> None:
    """在重新构建前清空旧的库表文件。"""
    for name in ("raw_table.json", "flux_table.json", "transport_table.json"):
        path = os.path.join(output_dir, name)
        if os.path.exists(path):
            try:
                os.remove(path)
                print(f"[library] 已删除旧文件: {path}")
            except OSError:
                print(f"[library] 无法删除旧文件: {path}")


def _print_progress(current: int, total: int) -> None:
    """简单文本进度条。"""
    if total <= 0:
        return
    ratio = current / total
    bar_len = 30
    filled = int(bar_len * ratio)
    bar = "#" * filled + "-" * (bar_len - filled)
    percent = int(ratio * 100)
    print(f"\r[library] 处理进度: |{bar}| {percent:3d}% ({current}/{total})", end="", flush=True)


def build_libraries(
    mode: str = "dummy",
) -> None:
    """
    从 dummy jsonl 数据中提取三张表：

    mode:
        'dummy' 使用 dummy 数据 (data/dammyData/test.jsonl → lib/dammyLib/)
        'raw'   使用真实数据   (data/rawData/all_samples.jsonl → lib/rawLib/)

    1. raw_table.json
       - 所有 type ∈ {raw, raw_adtv} 的原料化学式（标准化后去重）

    2. flux_table.json
       - 所有 method == 'flux' 且 type ∈ {adtv, raw_adtv} 的原料化学式

    3. transport_table.json
       - 所有 method == 'CVT' 且 type ∈ {adtv, raw_adtv} 的原料化学式
    """
    if mode == "dummy":
        input_jsonl = "data/dammyData/test.jsonl"
        output_dir = "lib/dammyLib"
    elif mode == "raw":
        input_jsonl = "data/rawData/all_samples.jsonl"
        output_dir = "lib/rawLib"
    else:
        print(f"[library] 未知模式: {mode}，仅支持 'dummy' 或 'raw'")
        return

    _ensure_dir(output_dir)
    _clear_existing_tables(output_dir)

    raw_set: Set[str] = set()
    flux_set: Set[str] = set()
    transport_set: Set[str] = set()

    if not os.path.exists(input_jsonl):
        print(f"[library] 找不到输入文件: {input_jsonl}")
        return

    # 先统计总行数用于进度显示
    with open(input_jsonl, "r", encoding="utf-8") as f:
        total_lines = sum(1 for _ in f)

    processed = 0
    with open(input_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            processed += 1
            _print_progress(processed, total_lines)

            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue

            method = str(record.get("method", "")).strip()
            reactants = record.get("reactants", [])
            if not isinstance(reactants, list):
                continue

            for r in reactants:
                name = r.get("n")
                r_type = r.get("type")
                if not name:
                    continue

                std_name = _standardize_formula(name)
                if not std_name:
                    continue

                # 1) 原料表：raw / raw_adtv
                if r_type in ("raw", "raw_adtv"):
                    raw_set.add(std_name)

                # 2) 助熔剂表：flux + (adtv / raw_adtv)
                if method.lower() == "flux" and r_type in ("adtv", "raw_adtv"):
                    flux_set.add(std_name)

                # 3) 传输剂表：CVT + (adtv / raw_adtv)
                if method.upper() == "CVT" and r_type in ("adtv", "raw_adtv"):
                    transport_set.add(std_name)

    # 换行结束进度条输出
    if total_lines > 0:
        print()

    def _dump_list(data: Set[str], filename: str) -> None:
        lst: List[str] = sorted(data)
        path = os.path.join(output_dir, filename)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(lst, f, ensure_ascii=False, indent=2)
        print(f"[library] 写入 {filename}，共 {len(lst)} 条。")

    _dump_list(raw_set, "raw_table.json")
    _dump_list(flux_set, "flux_table.json")
    _dump_list(transport_set, "transport_table.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="从 jsonl 数据构建原料 / 助熔剂 / 传输剂库表")
    parser.add_argument(
        "--mode",
        "-m",
        choices=["dummy", "raw"],
        default="dummy",
        help="选择数据源：dummy 或 raw（默认：dummy）",
    )
    args = parser.parse_args()
    build_libraries(mode=args.mode)


