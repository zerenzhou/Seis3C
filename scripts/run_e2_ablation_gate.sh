#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-${ROOT}/.venv/bin/python}"
DEVICE="${DEVICE:-cuda}"
E1_ROOT="${ROOT}/results/SEIS-E1/pnw/event_type/mvp"
E2_ROOT="${ROOT}/results/SEIS-E2/pnw/event_type/mvp"
ABLATION_ARGS=()
if [[ "${OVERWRITE_ABLATIONS:-0}" == "1" ]]; then
    ABLATION_ARGS+=(--overwrite)
fi

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

cd "${ROOT}"

"${PYTHON}" scripts/run_e1_e2_seis3c.py \
    --stage e2 \
    --task event_type \
    --backbone sundial \
    --methods seis3c \
    --seeds 42 \
    --device "${DEVICE}" \
    --output-dir "${E2_ROOT}" \
    --eval-only-checkpoint-root "${E1_ROOT}"

"${PYTHON}" scripts/run_e1_e2_seis3c.py \
    --stage e2 \
    --task event_type \
    --backbone sundial \
    --methods seis3c_no_component_id_robust seis3c_no_mask_aware_robust \
    --seeds 42 \
    --device "${DEVICE}" \
    --output-dir "${E2_ROOT}" \
    "${ABLATION_ARGS[@]}"

for reference in \
    seis3c \
    seis3c_no_component_id_robust \
    seis3c_no_mask_aware_robust
do
    "${PYTHON}" scripts/bootstrap_seis3c_results.py "${E2_ROOT}" \
        --reference "${reference}" \
        --candidate seis3c_robust \
        --seeds 42 \
        --e2-composite \
        --n-resamples 5000
done
