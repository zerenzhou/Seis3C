#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-${ROOT}/.venv/bin/python}"
DEVICE="${DEVICE:-cuda}"
E2_ROOT="${ROOT}/results/SEIS-E2/pnw/event_type/mvp"
LOG_PATH="${LOG_PATH:-${ROOT}/logs/seis_e2_observation_mask_confirm.log}"
WAIT_SESSION="${WAIT_SESSION-seis-e2-mantis}"
METHOD="seis3c_no_mask_aware_robust"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-${ROOT}/.cache/matplotlib}"

mkdir -p "$(dirname "${LOG_PATH}")"
exec 9>"${ROOT}/logs/seis_e2_observation_mask_confirm.lock"
flock -n 9 || { printf 'Observation-mask confirmation is already queued.\n' >&2; exit 1; }
exec > >(tee -a "${LOG_PATH}") 2>&1
trap 'status=$?; printf "[queue] exit=%s at %s\n" "$status" "$(date --iso-8601=seconds)"' EXIT
cd "${ROOT}"

printf '\n[queue] queued %s\n' "$(date --iso-8601=seconds)"
printf '[queue] Sundial E2 observation-mask confirmation; seeds=123,2024; device=%s\n' "${DEVICE}"
if [[ -n "${WAIT_SESSION}" ]]; then
    command -v tmux >/dev/null
    while tmux has-session -t "=${WAIT_SESSION}" 2>/dev/null; do
        printf '[queue] waiting for tmux session %s at %s\n' "${WAIT_SESSION}" "$(date --iso-8601=seconds)"
        sleep 30
    done
fi

# Keep the original seed-42 comparison and require all full-model references.
for seed in 42 123 2024; do
    test -s "${E2_ROOT}/per_split/seis3c_robust__seed${seed}.json"
    test -s "${E2_ROOT}/predictions/seis3c_robust__seed${seed}/clean.npz"
done
test -s "${E2_ROOT}/per_split/${METHOD}__seed42.json"
test -s "${E2_ROOT}/predictions/${METHOD}__seed42/clean.npz"

printf '[queue] training started %s\n' "$(date --iso-8601=seconds)"
"${PYTHON}" scripts/run_e1_e2_seis3c.py \
    --stage e2 --task event_type --backbone sundial \
    --methods "${METHOD}" --seeds 123 2024 \
    --device "${DEVICE}" --output-dir "${E2_ROOT}" \
    --window-anchor p_arrival --balance-train \
    --context-length 960 --adapter-dim 256 --attention-heads 4 --dropout 0.1 \
    --epochs 30 --patience 5 --batch-size 32 --eval-batch-size 64 \
    --lr 0.0003 --weight-decay 0.0001 --warmup-steps 100 --grad-clip 1.0 \
    --lambda-js 0.5 --rotation-probability 0.5

printf '[queue] paired event-level E2 bootstrap over three splits\n'
"${PYTHON}" scripts/bootstrap_seis3c_results.py "${E2_ROOT}" \
    --reference "${METHOD}" --candidate seis3c_robust \
    --seeds 42 123 2024 --e2-composite --n-resamples 5000 \
    --output "${E2_ROOT}/bootstrap/seis3c_robust_vs_${METHOD}__e2_3splits.json"

printf '[queue] completed %s\n' "$(date --iso-8601=seconds)"
