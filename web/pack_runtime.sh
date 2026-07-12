#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_V2_DIR="${SCRIPT_DIR}/backend/runtime/v2"

REQUIRED_FILES=(
  "${RUNTIME_V2_DIR}/models/v2.0.0_run1.best.pth"
  "${RUNTIME_V2_DIR}/features/input_vocab.json"
  "${RUNTIME_V2_DIR}/features/output_vocab.json"
  "${RUNTIME_V2_DIR}/lib/config/token_meta.json"
  "${RUNTIME_V2_DIR}/lib/config/bucket_config.json"
  "${RUNTIME_V2_DIR}/lib/rawLib/reactant_element_map.json"
  "${RUNTIME_V2_DIR}/data/mappings/reactant_name_to_formula.json"
  "${RUNTIME_V2_DIR}/data/mappings/reactant_drop_exact.json"
  "${RUNTIME_V2_DIR}/data/mappings/reactant_drop_substrings.json"
  "${RUNTIME_V2_DIR}/data/mappings/reactant_trailing_suffixes.json"
)

missing=0
for f in "${REQUIRED_FILES[@]}"; do
  if [[ ! -f "${f}" ]]; then
    echo "[pack_runtime] missing: ${f}" >&2
    missing=1
  fi
done

if [[ "${missing}" -ne 0 ]]; then
  echo "[pack_runtime] FAILED: v2 runtime assets are incomplete under web/backend/runtime/v2" >&2
  exit 1
fi

echo "[pack_runtime] OK"
echo "  runtime: ${RUNTIME_V2_DIR}"
echo "  model:   ${RUNTIME_V2_DIR}/models/v2.0.0_run1.best.pth"
echo "  vocab:   ${RUNTIME_V2_DIR}/features/input_vocab.json"
echo "           ${RUNTIME_V2_DIR}/features/output_vocab.json"
echo "  config:  ${RUNTIME_V2_DIR}/lib/config/token_meta.json"
echo "           ${RUNTIME_V2_DIR}/lib/config/bucket_config.json"
echo "  reactant:${RUNTIME_V2_DIR}/lib/rawLib/reactant_element_map.json"
echo "  mappings:${RUNTIME_V2_DIR}/data/mappings/reactant_name_to_formula.json"
echo "           ${RUNTIME_V2_DIR}/data/mappings/reactant_drop_exact.json"
echo "           ${RUNTIME_V2_DIR}/data/mappings/reactant_drop_substrings.json"
echo "           ${RUNTIME_V2_DIR}/data/mappings/reactant_trailing_suffixes.json"
