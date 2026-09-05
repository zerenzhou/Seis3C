#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-${ROOT}/.venv/bin/python}"
DEVICE="${DEVICE:-cuda}"
E1_ROOT="${ROOT}/results/SEIS-E1/pnw/polarity/mvp"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${ROOT}/.cache/matplotlib}"

cd "${ROOT}"

# The unusually large seed-42 effect must pass protocol checks before expansion.
"${PYTHON}" scripts/audit_polarity_protocol.py \
    --result-root "${E1_ROOT}" \
    --seed 42 \
    --output "${E1_ROOT}/protocol_audit_seed42.json"

# Keep execution serial and finish both matched methods for one seed at a time.
for seed in 123 2024
do
    "${PYTHON}" scripts/run_e1_e2_seis3c.py \
        --stage e1 \
        --task polarity \
        --backbone sundial \
        --methods concat_matched seis3c \
        --seeds "${seed}" \
        --device "${DEVICE}" \
        --output-dir "${E1_ROOT}"
done

"${PYTHON}" scripts/bootstrap_seis3c_results.py "${E1_ROOT}" \
    --reference concat_matched \
    --candidate seis3c \
    --seeds 42 123 2024 \
    --conditions clean \
    --metric macro_f1 \
    --n-resamples 5000
