#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-${ROOT}/.venv/bin/python}"
DEVICE="${DEVICE:-cuda}"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

cd "${ROOT}"

run_backbone() {
    local backbone="$1"
    local result_name="$2"
    "${PYTHON}" scripts/run_e1_e2_seis3c.py \
        --stage e1 \
        --task event_type \
        --backbone "${backbone}" \
        --methods concat_matched \
        --seeds 42 123 2024 \
        --device "${DEVICE}" \
        --output-dir "${ROOT}/results/SEIS-E1/pnw/event_type/${result_name}"
}

run_backbone sundial mvp
run_backbone mantis_v2 mantis_v2
run_backbone chronos2 chronos2
