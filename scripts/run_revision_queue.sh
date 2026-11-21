#!/usr/bin/env bash
# Scientific Reports revision experiments (R1/R2 reviewer requests).
# Revision deadline 2026-11-30; stages are ordered by decision value.
#
# All outputs go under results/SEIS-REV/; historical results are not touched.
# Each stage is idempotent: the drivers skip runs whose artifacts exist, so
# the queue can be restarted after an interruption. Stages run in the order
# given by STAGES.
#
#   e0      E0 protocol factors (R2-4): Sundial linear probe, normalization x eval balance
#   tok     Token-level concat control, E1 event_type, 3 backbones (R2-2)
#   natmask Eval-only re-scoring of E2 robust checkpoints (Mantis-v2, Sundial)
#           with data-derived observation masks (R1-2, R2-3, R1-9)
#   station Station-held-out split, Sundial E1 event_type (R2-5, R1-6)
#   tokpol  Token-level concat control, E1 polarity, Mantis-v2 + Sundial (R2-2)
#   e2seed  Training seeds, Sundial E2 primary comparison (R2-1a, R1-8)
#   toke2   Token-level concat control, Sundial E2 robust (R2-2)
#   e1seed  Training seeds, E1 primary comparison, Mantis-v2 + Sundial (R2-1a)
#   block   Source-region (0.5 deg) held-out split, Sundial + Chronos-2 (R2-5)
#   tokpolc Token-level concat control, E1 polarity, Chronos-2 (R2-2)
#   stev    Strict station+event-disjoint split, Sundial E1 (sensitivity)
# Not in the default order (deadline cuts, ~31 GPU h):
#   e1seedc Training seeds, E1 primary comparison, Chronos-2
#   natmaskc Eval-only natural-mask re-scoring, Chronos-2 E2
#
# Usage: STAGES="tok station" scripts/run_revision_queue.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-${ROOT}/.venv/bin/python}"
DEVICE="${DEVICE:-cuda}"
REV="${ROOT}/results/SEIS-REV"
LOG_PATH="${LOG_PATH:-${ROOT}/logs/seis_revision_queue.log}"
STAGES="${STAGES:-e0 tok natmask station tokpol e2seed toke2 e1seed block tokpolc stev}"
SPLITS=(42 123 2024)
# Extra training seeds per split; the historical run (train seed = split
# seed) is the first replicate, so each split ends with three runs.
EXTRA_TRAIN_SEEDS=(1001 1002)

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-${ROOT}/.cache/matplotlib}"

mkdir -p "$(dirname "${LOG_PATH}")" "${REV}"
exec 9>"${ROOT}/logs/seis_revision_queue.lock"
flock -n 9 || { printf 'Revision queue is already running.\n' >&2; exit 1; }
exec > >(tee -a "${LOG_PATH}") 2>&1
trap 'status=$?; printf "[queue] exit=%s at %s\n" "$status" "$(date --iso-8601=seconds)"' EXIT
cd "${ROOT}"

stamp() { printf '\n[queue] stage %s: %s (%s)\n' "$1" "$2" "$(date --iso-8601=seconds)"; }
subdir() { [[ "$1" == sundial ]] && printf mvp || printf '%s' "$1"; }

run_e1e2() {
    # run_e1e2 <stage> <task> <backbone> <output_dir> <methods...> [-- extra args]
    local stage="$1" task="$2" backbone="$3" out="$4"; shift 4
    local methods=() extra=()
    while [[ $# -gt 0 && "$1" != "--" ]]; do methods+=("$1"); shift; done
    if [[ $# -gt 0 ]]; then shift; fi
    extra=("$@")
    "${PYTHON}" scripts/run_e1_e2_seis3c.py \
        --stage "${stage}" --task "${task}" --backbone "${backbone}" \
        --methods "${methods[@]}" --seeds "${SPLITS[@]}" \
        --device "${DEVICE}" --output-dir "${out}" "${extra[@]}"
}

natmask_eval() {
    # natmask_eval <stage e1|e2> <backbone> <methods...>
    local stage="$1" backbone="$2"; shift 2
    run_e1e2 "${stage}" event_type "${backbone}" \
        "${REV}/natural-mask-eval/${stage^^}/event_type/${backbone}" "$@" -- \
        --eval-only-checkpoint-root "${ROOT}/results/SEIS-${stage^^}/pnw/event_type/$(subdir "${backbone}")" \
        --infer-natural-mask
}

stage_e0() {
    stamp e0 'E0 Sundial linear probe under E1 protocol factors'
    for config in "zscore natural" "shared_rms balanced" "shared_rms natural"; do
        read -r norm balance <<<"${config}"
        "${PYTHON}" scripts/run_e0_seis.py --task event_type --models sundial \
            --seeds "${SPLITS[@]}" --device "${DEVICE}" \
            --window-anchor p_arrival --normalize "${norm}" --eval-balance "${balance}" \
            --out-dir "${REV}/E0-protocol/event_type/${norm}__${balance}"
    done
}
stage_tok() {
    stamp tok 'token-level concat, E1 event_type'
    for backbone in mantis_v2 sundial chronos2; do
        run_e1e2 e1 event_type "${backbone}" "${REV}/E1-token-concat/event_type/${backbone}" token_concat_matched
    done
}
stage_natmask() {
    stamp natmask 'natural-mask eval-only, E2 robust checkpoints (Mantis-v2, Sundial)'
    for backbone in mantis_v2 sundial; do
        natmask_eval e2 "${backbone}" concat_matched_robust seis3c_robust
    done
}
stage_natmaskc() {
    stamp natmaskc 'natural-mask eval-only, E2 robust checkpoints (Chronos-2)'
    natmask_eval e2 chronos2 concat_matched_robust seis3c_robust
}
stage_station() {
    stamp station 'station-held-out split, Sundial E1 event_type'
    run_e1e2 e1 event_type sundial "${REV}/E1-station-split/event_type/sundial" \
        concat_matched seis3c token_concat_matched -- --split-unit station
}
stage_tokpol() {
    stamp tokpol 'token-level concat, E1 polarity (Mantis-v2, Sundial)'
    for backbone in mantis_v2 sundial; do
        run_e1e2 e1 polarity "${backbone}" "${REV}/E1-token-concat/polarity/${backbone}" token_concat_matched
    done
}
stage_tokpolc() {
    stamp tokpolc 'token-level concat, E1 polarity (Chronos-2)'
    run_e1e2 e1 polarity chronos2 "${REV}/E1-token-concat/polarity/chronos2" token_concat_matched
}
stage_e2seed() {
    stamp e2seed 'training seeds, Sundial E2 primary comparison'
    run_e1e2 e2 event_type sundial "${REV}/E2-train-seeds/event_type/sundial" \
        seis3c_robust concat_matched_robust -- --train-seeds "${EXTRA_TRAIN_SEEDS[@]}"
}
stage_toke2() {
    stamp toke2 'token-level concat, Sundial E2 robust'
    run_e1e2 e2 event_type sundial "${REV}/E2-token-concat/event_type/sundial" \
        token_concat_matched_robust
}
stage_e1seed() {
    stamp e1seed 'training seeds, E1 primary comparison (Mantis-v2, Sundial)'
    for backbone in mantis_v2 sundial; do
        run_e1e2 e1 event_type "${backbone}" "${REV}/E1-train-seeds/event_type/${backbone}" \
            seis3c concat_matched -- --train-seeds "${EXTRA_TRAIN_SEEDS[@]}"
    done
}
stage_e1seedc() {
    stamp e1seedc 'training seeds, E1 primary comparison (Chronos-2)'
    run_e1e2 e1 event_type chronos2 "${REV}/E1-train-seeds/event_type/chronos2" \
        seis3c concat_matched -- --train-seeds "${EXTRA_TRAIN_SEEDS[@]}"
}
stage_block() {
    stamp block 'source-block (0.5 deg) held-out split'
    run_e1e2 e1 event_type sundial "${REV}/E1-source-block-split/event_type/sundial" \
        concat_matched seis3c token_concat_matched -- --split-unit source_block
    run_e1e2 e1 event_type chronos2 "${REV}/E1-source-block-split/event_type/chronos2" \
        concat_matched seis3c -- --split-unit source_block
}
stage_stev() {
    stamp stev 'station+event-disjoint split, Sundial E1 event_type'
    run_e1e2 e1 event_type sundial "${REV}/E1-station-event-split/event_type/sundial" \
        concat_matched seis3c -- --split-unit station_event
}

printf '\n[queue] revision queue started %s; stages=%s; device=%s\n' \
    "$(date --iso-8601=seconds)" "${STAGES}" "${DEVICE}"
for stage in ${STAGES}; do
    declare -F "stage_${stage}" >/dev/null || { printf '[queue] unknown stage %s\n' "${stage}" >&2; exit 2; }
    "stage_${stage}"
done
printf '\n[queue] revision queue completed %s\n' "$(date --iso-8601=seconds)"
