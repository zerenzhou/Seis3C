#!/usr/bin/env bash
# Revision follow-up: training seeds for the Seis3C vs token-level concat
# comparison, which the token-concat control (R2-2) made the key comparison.
# Waits for scripts/run_revision_queue.sh (same lock), then runs:
#
#   e1seedtok  token-concat E1 training seeds, Mantis-v2 + Sundial
#   e1seedc    Chronos-2 E1 training seeds, Seis3C + token-concat
#   toke2seed  token-concat Sundial E2 robust training seeds
#   toke2b     token-concat E2 robust, Mantis-v2 + Chronos-2 (one run per split)
#
# The first replicate of every split (train seed = split seed) already exists
# in the historical E1/E2 roots or results/SEIS-REV/E1-token-concat and
# E2-token-concat; this script adds train seeds 1001 and 1002.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-${ROOT}/.venv/bin/python}"
DEVICE="${DEVICE:-cuda}"
REV="${ROOT}/results/SEIS-REV"
LOG_PATH="${LOG_PATH:-${ROOT}/logs/seis_revision_queue_extra.log}"
STAGES="${STAGES:-e1seedtok toke2seed toke2b e1seedc}"
SPLITS=(42 123 2024)
EXTRA_TRAIN_SEEDS=(1001 1002)

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-${ROOT}/.cache/matplotlib}"

mkdir -p "$(dirname "${LOG_PATH}")" "${REV}"
exec > >(tee -a "${LOG_PATH}") 2>&1
trap 'status=$?; printf "[queue] exit=%s at %s\n" "$status" "$(date --iso-8601=seconds)"' EXIT
cd "${ROOT}"

printf '\n[queue] extra queue waiting for main revision queue %s\n' "$(date --iso-8601=seconds)"
exec 9>"${ROOT}/logs/seis_revision_queue.lock"
flock 9
printf '[queue] extra queue started %s; stages=%s\n' "$(date --iso-8601=seconds)" "${STAGES}"

seeds() {
    # seeds <stage e1|e2> <backbone> <output_dir> <methods...>
    local stage="$1" backbone="$2" out="$3"; shift 3
    "${PYTHON}" scripts/run_e1_e2_seis3c.py \
        --stage "${stage}" --task event_type --backbone "${backbone}" \
        --methods "$@" --seeds "${SPLITS[@]}" --train-seeds "${EXTRA_TRAIN_SEEDS[@]}" \
        --device "${DEVICE}" --output-dir "${out}"
}

stage_e1seedtok() {
    printf '\n[queue] stage e1seedtok (%s)\n' "$(date --iso-8601=seconds)"
    for backbone in mantis_v2 sundial; do
        seeds e1 "${backbone}" "${REV}/E1-train-seeds/event_type/${backbone}" token_concat_matched
    done
}
stage_toke2seed() {
    printf '\n[queue] stage toke2seed (%s)\n' "$(date --iso-8601=seconds)"
    seeds e2 sundial "${REV}/E2-train-seeds/event_type/sundial" token_concat_matched_robust
}
stage_toke2b() {
    printf '\n[queue] stage toke2b (%s)\n' "$(date --iso-8601=seconds)"
    for backbone in mantis_v2 chronos2; do
        "${PYTHON}" scripts/run_e1_e2_seis3c.py \
            --stage e2 --task event_type --backbone "${backbone}" \
            --methods token_concat_matched_robust --seeds "${SPLITS[@]}" \
            --device "${DEVICE}" --output-dir "${REV}/E2-token-concat/event_type/${backbone}"
    done
}
stage_e1seedc() {
    printf '\n[queue] stage e1seedc (%s)\n' "$(date --iso-8601=seconds)"
    seeds e1 chronos2 "${REV}/E1-train-seeds/event_type/chronos2" seis3c token_concat_matched
}

for stage in ${STAGES}; do
    declare -F "stage_${stage}" >/dev/null || { printf '[queue] unknown stage %s\n' "${stage}" >&2; exit 2; }
    "stage_${stage}"
done
printf '\n[queue] extra queue completed %s\n' "$(date --iso-8601=seconds)"
