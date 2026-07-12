"""
predict.py（v1）

最小可行预测脚本，用于命令行下快速检查模型行为。

职责：
- 给定一个单晶化学式 formula
- 复用与训练阶段一致的 Magpie 特征化方式（132 维）
- 加载训练好的模型权重
- 输出核心结果（方法 / 添加剂 / 热条件 / 原料选择），并附带简单解释

注意：
- 当前版本主要用于验证“流程是否完整可用”，不强调预测精度。
"""

import argparse
import json
import os
import sys
from typing import List

import numpy as np
import pandas as pd
import torch
from matminer.featurizers.composition import ElementProperty
from pymatgen.core import Composition

# 允许从项目根目录运行：`python predict.py ...`
# 将 src/ 加入 sys.path，这样可以直接导入 dataset/network 模块，
# 避免必须把整个项目安装成 Python 包。
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from dataset import (  # type: ignore  # noqa: E402
    ADDITIVE_LABEL_COL,
    load_features,
)
from network import ModelConfig, CrystalGrowthMultiHeadNet  # type: ignore  # noqa: E402


def infer_feature_cols(features_path: str) -> List[str]:
    """
    从训练时的 features .pkl 中推断 X 的列名顺序。

    训练阶段，我们在 preprocess 中生成了一个 DataFrame，并保存成 .pkl。
    该 DataFrame 里既包含 X（Magpie 特征），也包含 Y（各种标签）。

    这里直接按 Magpie 列名前缀筛选，避免受标签列调整影响：
    - 仅保留 `MagpieData ` 开头列
    - 要求数量恰好为 132
    """
    df = load_features(features_path)
    feature_cols = [c for c in df.columns if str(c).startswith("MagpieData ")]
    if len(feature_cols) != 132:
        raise ValueError(
            f"Expected 132 Magpie feature columns, got {len(feature_cols)} from {features_path}"
        )
    return feature_cols


def featurize_formula_magpie(formula: str, feature_cols: List[str]) -> np.ndarray:
    """
    对单个化学式做 Magpie 特征化，并按 feature_cols 的顺序返回一个 1D numpy 数组。

    为了保证与训练一致：
    - 使用 Composition + ElementProperty.from_preset('magpie')
    - 要求生成的 DataFrame 至少包含 feature_cols 中的所有列
    """
    comp = Composition(str(formula))
    df = pd.DataFrame({"formula": [str(formula)]})
    df["comp_obj"] = [comp]

    ep = ElementProperty.from_preset(preset_name="magpie")
    df = ep.featurize_dataframe(df, col_id="comp_obj")

    # 确保所有需要的列都存在
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected Magpie feature columns: {missing[:5]} ... (total {len(missing)})")

    x = df[feature_cols].to_numpy(dtype=np.float32)[0]
    return x


def load_model(checkpoint_path: str, device: str = "auto") -> tuple[CrystalGrowthMultiHeadNet, ModelConfig]:
    """
    从保存的 .pth 中加载模型与配置。

    训练时我们使用了 ModelConfig + CrystalGrowthMultiHeadNet，并将二者一起
    存到了 checkpoint 里。这里做的事情是：
    - 按照 checkpoint 中的 config 字段构造 ModelConfig
    - 使用该配置实例化网络
    - 加载训练好的权重
    """
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg_dict = ckpt.get("config", {})
    cfg = ModelConfig(**cfg_dict)
    model = CrystalGrowthMultiHeadNet(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, cfg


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
    """
    返回化学式中包含的元素符号列表。

    用途：
    - 在原料候选筛选中，判断“某个原料是否与目标晶体共享元素”
    """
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

    设计理念（v1，演示级）：

    1) 简单且可靠的情形：
       若全部选中的原料都是单质元素，且都是目标晶体元素的子集：
       - 直接使用目标化学式的计量比作为推荐原料比。
         例如：formula = Fe2Se3，选中 Fe / Se，则 Fe:Se = 2:3。

    2) 每个原料只负责一个目标元素的情形：
       若每个原料 f 在 Composition(f) 中，仅对一个目标元素 e 有贡献：
       - 对于该元素 e，用 ν_e / n_{r,e} 决定原料 f 的相对用量，
         再整体归一化为相对整数比。

    3) 兜底情形：
       其它更复杂的情况：
       - 默认所有原料比为 1；
       - 若有原料本身的化学式等于目标化合物（前驱体），则给它一个较大的固定权重，例如 10。

    这仍然只是一个演示级别的规则，并非真正的配平求解。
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

    # 情形 2：每个原料只负责一个目标元素（如 Fe / MoS4 对应 Fe2S 的 Fe / S）
    # 简化规则：
    # - 对于每个原料 r，只考虑它在目标晶体中的“唯一目标元素” e_r
    # - 基于 ν_e / n_{r,e} 给出一个原始比例，再归一化为整数
    if comp_target is not None:
        target_els = set(target_el_amt.keys())
        # 为每个原料找它对应的“唯一目标元素”（若存在）
        raw_unique_el = {}
        for f in raw_formulas:
            try:
                comp_r = Composition(f)
                el_amt_r = comp_r.get_el_amt_dict()
            except Exception:
                continue
            # 与目标元素的交集
            shared = [e for e in el_amt_r.keys() if e in target_els]
            if len(shared) == 1:
                raw_unique_el[f] = (shared[0], el_amt_r[shared[0]])

        # 若所有原料都有唯一目标元素，且覆盖至少两个元素，则采用该规则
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

            # 归一化为相对整数比
            positive = [b for b in base_ratios if b > 0]
            if positive:
                min_b = min(positive)
                norm = [b / min_b if b > 0 else 0.0 for b in base_ratios]
                for f, val in zip(raw_formulas, norm):
                    ratios[f] = float(round(val)) if val > 0 else 0.0
                # 移除 0 项
                ratios = {f: v for f, v in ratios.items() if v > 0}
                if ratios:
                    return ratios

    # 情形 3：兜底规则
    # - 默认所有原料比为 1
    # - 若有与目标 formula 完全一致的前驱体，则给它更大权重
    for f in raw_formulas:
        ratios[f] = 1.0

    if comp_target is not None:
        for f in raw_formulas:
            try:
                comp_r = Composition(f)
                if comp_r.reduced_formula == comp_target.reduced_formula:
                    ratios[f] = 10.0  # 演示用固定放大量
            except Exception:
                continue

    return ratios


def predict_formula(
    formula: str,
    checkpoint_path: str,
    features_path: str,
    raw_table_path: str,
    device: str = "auto",
    additive_present_threshold: float = 0.5,
) -> None:
    """
    从单个 formula 出发，完成一次端到端预测，并在命令行打印各个头的结果。

    步骤概览：
    1) 通过 features.pkl 推断 Magpie 特征列顺序，并对 formula 做特征化；
    2) 加载训练好的模型和配置；
    3) 使用 raw_table.json 构造原料候选子库，并构造 raw selection head 的输入；
    4) 调用网络前向，得到所有头输出；
    5) 打印核心结果：方法 / 添加剂 / 温度对(T_1,T_2) / 原料候选。
    """
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[predict] Device: {device}")
    print(f"[predict] Formula: {formula}")

    feature_cols = infer_feature_cols(features_path)
    x_np = featurize_formula_magpie(formula, feature_cols)
    x = torch.from_numpy(x_np).unsqueeze(0).to(device)  # [1, in_dim]

    model, cfg = load_model(checkpoint_path, device=device)

    # 额外：从 features 中恢复 additive_label -> additive_main 的映射，用于还原具体添加剂化学式
    df = load_features(features_path)
    if ADDITIVE_LABEL_COL not in df.columns or "additive_main" not in df.columns:
        additive_vocab = {}
    else:
        # factorize 时的顺序不一定保存，这里按 label 分组取第一个 main 作为代表
        additive_vocab = (
            df.groupby(ADDITIVE_LABEL_COL)["additive_main"]
            .first()
            .to_dict()
        )  # type: ignore[assignment]

    # ---- 构造原料候选子库（简单元素交集规则） ----
    raw_table = load_raw_table(raw_table_path)
    tgt_els = set(elements_of_formula(formula))
    cand_indices: List[int] = []
    for i, f in enumerate(raw_table):
        els = set(elements_of_formula(f))
        if els and (els & tgt_els):
            cand_indices.append(i)

    if cand_indices:
        raw_candidates_idx = torch.tensor(cand_indices, dtype=torch.long, device=device).unsqueeze(0)  # [1,K]
        raw_mask = torch.ones_like(raw_candidates_idx, dtype=torch.bool)
    else:
        raw_candidates_idx = torch.empty((1, 0), dtype=torch.long, device=device)
        raw_mask = torch.zeros((1, 0), dtype=torch.bool, device=device)

    with torch.no_grad():
        outputs = model(x, raw_candidates_idx, raw_mask)

    # --- Decode heads into human-readable pieces ---
    # 1) Growth method
    method_logits = outputs["method_logits"]
    method_probs = torch.softmax(method_logits, dim=-1)[0].cpu().numpy()
    method_idx = int(method_logits.argmax(dim=-1)[0].item())
    method_name = "Flux" if method_idx == 0 else "CVT"

    # 2) Additive heads
    additive_present_logit = float(outputs["additive_present_logit"][0].cpu().item())
    additive_present_prob = 1.0 / (1.0 + np.exp(-additive_present_logit))
    additive_present_pred = additive_present_prob >= additive_present_threshold
    additive_logits = outputs["additive_logits"][0].cpu().numpy()
    additive_idx = int(additive_logits.argmax())
    additive_main_formula = str(additive_vocab.get(additive_idx, "__NONE__"))
    if not additive_present_pred:
        additive_main_formula = "__NONE__"

    # 3) Thermal head (T_1/T_2; no high/low assumption)
    thermal = outputs["thermal"][0].cpu().numpy()
    T_1, T_2 = float(thermal[0]), float(thermal[1])

    # 4) Raw selection head：从候选原料中选出若干推荐原料
    raw_logits = outputs["raw_logits"]  # [1,K]
    raw_probs = torch.sigmoid(raw_logits)[0].cpu().numpy() if raw_logits.numel() > 0 else np.zeros((0,))
    selected_raw: List[dict] = []
    if raw_probs.size > 0:
        # 简单策略：按概率排序，最多选不超过目标元素个数的原料
        n_elements = max(1, len(tgt_els))
        order = np.argsort(-raw_probs)  # 降序
        top_k = order[:n_elements]
        for idx in top_k:
            sel_formula = raw_table[cand_indices[idx]]
            selected_raw.append(
                {
                    "formula": sel_formula,
                    "prob": float(raw_probs[idx]),
                }
            )

    # --- 打印所有头的预测结果（数值 + 简单解释） ---
    print("\n=== Prediction summary ===")
    print(f"[formula] {formula}")

    # 方法
    method_long = "chemical vapor transport (CVT)" if method_name == "CVT" else "flux growth"
    print(
        f"[method] {method_long} "
        f"(P(Flux) = {method_probs[0]:.3f}, P(CVT) = {method_probs[1]:.3f})"
    )

    # 添加剂（先判有无，再给主添加剂类别）
    additive_role = "flux additive" if method_name == "Flux" else "transport agent"
    additive_state = "present" if additive_present_pred else "none"
    print(
        f"[additive] state={additive_state}, "
        f"P(present)={additive_present_prob:.3f}, "
        f"threshold={additive_present_threshold:.2f}, "
        f"main {additive_role}={additive_main_formula} (class id {additive_idx})"
    )

    # 热条件：使用 T_1 / T_2（按方法语义命名，不做高低温假设）
    if method_name == "Flux":
        print(
            f"[thermal] T_1(start) ≈ {T_1:.0f} °C, "
            f"T_2(end) ≈ {T_2:.0f} °C"
        )
    else:
        print(
            f"[thermal] T_1(source zone) ≈ {T_1:.0f} °C, "
            f"T_2(growth zone) ≈ {T_2:.0f} °C"
        )
    if selected_raw:
        print("[raw selection] top candidates from raw_table:")
        for r in selected_raw:
            print(f"  - {r['formula']} (p={r['prob']:.2f})")
    else:
        print("[raw selection] no candidates found for this formula")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict crystal growth plan from formula (method/raw/additive/thermal)"
    )
    parser.add_argument(
        "--formula",
        type=str,
        required=True,
        help="Target crystal formula, e.g. 'FeSe' or 'Bi2Se3'",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="models/rawdata_v1.pth",
        help="Path to trained model checkpoint (.pth)",
    )
    parser.add_argument(
        "--features",
        type=str,
        default="features/raw_features.pkl",
        help="Path to features .pkl (used only to infer feature column order)",
    )
    parser.add_argument(
        "--raw-table",
        type=str,
        default="lib/rawLib/raw_table.json",
        help="Path to global raw_table.json (for raw selection head)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="'cpu', 'cuda', or 'auto'",
    )
    parser.add_argument(
        "--additive-threshold",
        type=float,
        default=0.5,
        help="Threshold for additive-present probability.",
    )

    args = parser.parse_args()

    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"checkpoint not found: {args.checkpoint}")
    if not os.path.exists(args.features):
        raise FileNotFoundError(f"features file not found: {args.features}")

    predict_formula(
        formula=args.formula,
        checkpoint_path=args.checkpoint,
        features_path=args.features,
        raw_table_path=args.raw_table,
        device=args.device,
        additive_present_threshold=float(args.additive_threshold),
    )


if __name__ == "__main__":
    main()
