#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-${ROOT}/.venv/bin/python}"
DEVICE="${DEVICE:-cuda}"
E2_ROOT="${ROOT}/results/SEIS-E2/pnw/event_type/mvp"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

cd "${ROOT}"

"${PYTHON}" scripts/run_e1_e2_seis3c.py \
    --stage e2 \
    --task event_type \
    --backbone sundial \
    --methods seis3c_no_component_id_robust \
    --seeds 123 2024 \
    --device "${DEVICE}" \
    --output-dir "${E2_ROOT}"

"${PYTHON}" scripts/bootstrap_seis3c_results.py "${E2_ROOT}" \
    --reference seis3c_no_component_id_robust \
    --candidate seis3c_robust \
    --seeds 42 123 2024 \
    --e2-composite \
    --n-resamples 5000
