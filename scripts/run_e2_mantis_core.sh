#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-${ROOT}/.venv/bin/python}"
DEVICE="${DEVICE:-cuda}"
OUTPUT_ROOT="${ROOT}/results/SEIS-E2/pnw/event_type/mantis_v2"
LOG_PATH="${LOG_PATH:-${ROOT}/logs/seis_e2_mantis_core.log}"
SEEDS=(42 123 2024)

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export PYTHONUNBUFFERED=1

mkdir -p "$(dirname "${LOG_PATH}")"
exec > >(tee -a "${LOG_PATH}") 2>&1
trap 'status=$?; printf "[queue] exit=%s at %s\n" "$status" "$(date --iso-8601=seconds)"' EXIT
cd "${ROOT}"

printf '\n[queue] started %s\n' "$(date --iso-8601=seconds)"
printf '[queue] E2 Mantis-v2 core; device=%s seeds=%s\n' "${DEVICE}" "${SEEDS[*]}"
printf '[queue] output=%s\n' "${OUTPUT_ROOT}"

"${PYTHON}" scripts/run_e1_e2_seis3c.py \
    --stage e2 \
    --task event_type \
    --backbone mantis_v2 \
    --methods concat_matched_robust seis3c_robust \
    --seeds "${SEEDS[@]}" \
    --device "${DEVICE}" \
    --output-dir "${OUTPUT_ROOT}"

printf '[queue] paired event-level E2 bootstrap\n'
"${PYTHON}" scripts/bootstrap_seis3c_results.py "${OUTPUT_ROOT}" \
    --reference concat_matched_robust \
    --candidate seis3c_robust \
    --seeds "${SEEDS[@]}" \
    --e2-composite \
    --n-resamples 5000

printf '[queue] completed %s\n' "$(date --iso-8601=seconds)"
