#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-${ROOT}/.venv/bin/python}"
DEVICE="${DEVICE:-cuda}"
E1_ROOT="${ROOT}/results/SEIS-E1/pnw/polarity/mvp"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

cd "${ROOT}"

"${PYTHON}" scripts/run_e1_e2_seis3c.py \
    --stage e1 \
    --task polarity \
    --backbone sundial \
    --methods z_only concat_matched seis3c \
    --seeds 42 \
    --device "${DEVICE}" \
    --output-dir "${E1_ROOT}"

for reference in z_only concat_matched
do
    "${PYTHON}" scripts/bootstrap_seis3c_results.py "${E1_ROOT}" \
        --reference "${reference}" \
        --candidate seis3c \
        --seeds 42 \
        --conditions clean \
        --metric macro_f1 \
        --n-resamples 5000
done
