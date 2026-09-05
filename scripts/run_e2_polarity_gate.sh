#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-${ROOT}/.venv/bin/python}"
DEVICE="${DEVICE:-cuda}"
E2_ROOT="${ROOT}/results/SEIS-E2/pnw/polarity/mvp"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${ROOT}/.cache/matplotlib}"

cd "${ROOT}"

"${PYTHON}" scripts/run_e1_e2_seis3c.py \
    --stage e2 \
    --task polarity \
    --backbone sundial \
    --methods concat_matched_robust seis3c_robust \
    --seeds 42 \
    --device "${DEVICE}" \
    --output-dir "${E2_ROOT}"

"${PYTHON}" scripts/bootstrap_seis3c_results.py "${E2_ROOT}" \
    --reference concat_matched_robust \
    --candidate seis3c_robust \
    --seeds 42 \
    --e2-composite \
    --n-resamples 5000

"${PYTHON}" scripts/bootstrap_seis3c_results.py "${E2_ROOT}" \
    --reference concat_matched_robust \
    --candidate seis3c_robust \
    --seeds 42 \
    --conditions clean drop_n drop_e drop_z z_only \
    --metric macro_f1 \
    --n-resamples 5000 \
    --output "${E2_ROOT}/bootstrap/seis3c_robust_vs_concat_matched_robust__selected_conditions.json"
