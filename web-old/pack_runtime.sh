#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

RUNTIME_DIR="${SCRIPT_DIR}/backend/runtime"
MODEL_SRC="${REPO_ROOT}/models/dummy_v2.pth"
MODEL_SRC="${REPO_ROOT}/models/rawdata_v1.pth"
FEATURES_SRC="${REPO_ROOT}/features/raw_features.pkl"
RAW_TABLE_SRC="${REPO_ROOT}/lib/rawLib/raw_table.json"

MODEL_DST="${RUNTIME_DIR}/model/rawdata_v1.pth"
FEATURES_DST="${RUNTIME_DIR}/features/raw_features.pkl"
RAW_TABLE_DST="${RUNTIME_DIR}/lib/raw_table.json"
FEATURE_COLS_DST="${RUNTIME_DIR}/features/feature_cols.json"
ADD_VOCAB_DST="${RUNTIME_DIR}/features/additive_vocab.json"

fail() {
  echo "[pack_runtime] $1" >&2
  exit 1
}

[ -f "${MODEL_SRC}" ] || fail "missing model: ${MODEL_SRC}"
[ -f "${FEATURES_SRC}" ] || fail "missing features: ${FEATURES_SRC}"
[ -f "${RAW_TABLE_SRC}" ] || fail "missing raw table: ${RAW_TABLE_SRC}"

mkdir -p "${RUNTIME_DIR}/model" "${RUNTIME_DIR}/features" "${RUNTIME_DIR}/lib"

cp -f "${MODEL_SRC}" "${MODEL_DST}"
cp -f "${FEATURES_SRC}" "${FEATURES_DST}"
cp -f "${RAW_TABLE_SRC}" "${RAW_TABLE_DST}"

FEATURES_SRC="${FEATURES_SRC}" FEATURE_COLS_DST="${FEATURE_COLS_DST}" ADD_VOCAB_DST="${ADD_VOCAB_DST}" python3 - <<'PY'
import json
import joblib
import os

features_src = os.environ.get("FEATURES_SRC")
feature_cols_dst = os.environ.get("FEATURE_COLS_DST")
add_vocab_dst = os.environ.get("ADD_VOCAB_DST")

df = joblib.load(features_src)

label_cols = [
    "method_label",
    "strategy_label",
    "additive_label",
    "additive_ratio",
    "additive_ratio_mask",
    "T_high",
    "T_low",
    "Duration",
    "T_high_mask",
    "T_low_mask",
    "Duration_mask",
]
string_meta_cols = ["sample_id", "additive_main"]
feature_cols = [c for c in df.columns if c not in label_cols and c not in string_meta_cols]

with open(feature_cols_dst, "w", encoding="utf-8") as f:
    json.dump([str(c) for c in feature_cols], f, ensure_ascii=False, indent=2)

vocab = df.groupby("additive_label")["additive_main"].first().to_dict()
vocab = {str(int(k)): ("" if v is None else str(v)) for k, v in vocab.items()}
with open(add_vocab_dst, "w", encoding="utf-8") as f:
    json.dump(vocab, f, ensure_ascii=False, indent=2)
PY

echo "[pack_runtime] OK"
echo "  model:    ${MODEL_DST}"
echo "  features: ${FEATURES_DST}"
echo "  raw:      ${RAW_TABLE_DST}"
echo "  cols:     ${FEATURE_COLS_DST}"
echo "  vocab:    ${ADD_VOCAB_DST}"
