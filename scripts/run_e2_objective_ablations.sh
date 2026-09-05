#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-${ROOT}/.venv/bin/python}"
DEVICE="${DEVICE:-cuda}"
E2_ROOT="${ROOT}/results/SEIS-E2/pnw/event_type/mvp"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${ROOT}/.cache/matplotlib}"

cd "${ROOT}"

"${PYTHON}" scripts/run_e1_e2_seis3c.py \
    --stage e2 \
    --task event_type \
    --backbone sundial \
    --methods \
        seis3c_no_rotation_task_loss_robust \
        seis3c_no_js_robust \
        seis3c_no_channel_mask_robust \
    --seeds 42 123 2024 \
    --device "${DEVICE}" \
    --output-dir "${E2_ROOT}"
