# Seis3C

[![Software DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24631762.svg)](https://doi.org/10.5281/zenodo.24631762)
[![Data DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24631614.svg)](https://doi.org/10.5281/zenodo.24631614)

Code for the article *Seis3C: time-aligned token adaptation of frozen
time-series foundation models to three-component seismic waveforms* (Zhou and Loo).

The study adapts frozen general-purpose time-series foundation models (TSFMs:
Sundial, Chronos-2, Mantis-v2) to synchronized three-component (Z/N/E) seismic
records by encoding each component with one shared frozen backbone and
training a small adapter (fewer than one million parameters) on the resulting
tokens. It compares three ways of combining the components at matched
trainable capacity:

- **pooled concatenation**: each component's tokens are averaged over time and
  the three vectors are concatenated (`ThreeComponentMLPWrapper`);
- **token-level concatenation**: the three projected tokens at each time
  position are concatenated and passed through a residual MLP before temporal
  pooling (`TokenConcatAdapter`);
- **Seis3C**: the three tokens at each time position are fused by attention
  with component-identity and observation-mask embeddings and pooled with
  mask-aware gates (`Seis3CAdapter`).

Seis3C improves on pooled concatenation because it combines the components at
aligned token positions before temporal pooling. Controls locate the gain:
with Sundial, P-wave polarity relies on the vertical temporal tokens alone
(vertical-only token head, `token_z_only_matched`), whereas
earthquake/explosion classification also needs the components combined at the
token level; with Sundial and Chronos-2 the geometry-specific modules
(component identity, observation masks, attention) can be replaced by plain
token concatenation without loss, and they help only the coarse-token
Mantis-v2 backbone. Robustness to missing components comes from channel-mask
training. See the article for details and for the variation of each effect
across splits and training runs.

![Seis3C architecture](docs/images/seis3c_architecture.png)

## Contents

- `src/models/seis3c_adapter.py`: `Seis3CAdapter` and `TokenConcatAdapter`
- `src/models/`: backbone wrappers (Sundial, Chronos-2, Mantis-v2), pooled
  concatenation, ZH-Norm, native-multivariate and XResNet1D baselines
- `src/data/pnw_lp.py`, `src/data/stead_lp.py`: PNW/PNWNoise and STEAD loaders
  with event-grouped, station-held-out (`split_unit='station'`),
  station-and-event-disjoint (`'station_event'`) and source-region-held-out
  (`'source_block'`, 0.5° cells) splits
- `src/data/seismic_views.py`: rotation, component masking, shared
  three-component RMS normalization, and optional data-derived masking of
  identically zero (naturally missing) channels
- `src/finetune/seismic_classify.py`: clean and robust (rotation + channel-mask)
  training and the 16-condition E2 evaluation
- `scripts/run_e1_e2_seis3c.py`: clean adaptation (E1) and cross-condition
  robustness (E2); `scripts/run_e3_cross_dataset.py`: PNW/STEAD transfer (E3)
- `scripts/run_metadata_floor.py`: metadata-only classifiers (shortcut floor)
- `scripts/analyze_*.py`, `scripts/build_revision_tables.py`: statistics,
  stratified analyses, and generation of every manuscript table from results;
  `scripts/analyze_e2_complete_records.py` re-scores E1/E2 predictions on
  complete three-component records (E2 tables use these scores, because the
  missing-Z view of a vertical-only record is an all-zero input);
  `scripts/analyze_snr_strata.py` stratifies E1 results by vertical-component
  signal-to-noise ratio; `scripts/build_paper_figures.py --revision` draws
  Figures 1(e, f) and 3
- `scripts/run_revision_queue*.sh`: the revision experiment queue
- `splits/`: split-unit assignments for every PNW protocol and seed
- `tests/`: unit and protocol tests (synthetic inputs, no downloads)

The frozen-representation survey (E0) and the seismic reference-encoder probes
(SeisLM, SeisCLIP, SeisMoLLM, SeisT) use additional model wrappers; their code
is included as a snapshot of the research library in the companion data
record.

## Companion data record

Trained adapter weights (trainable parameters only; frozen backbones are
loaded from their public checkpoints), per-split test predictions (logits,
labels, sample IDs and event-group keys for every evaluated condition),
per-run result files, exact trace-level split membership, and the code
snapshot are archived on Zenodo: [10.5281/zenodo.24631614](https://doi.org/10.5281/zenodo.24631614).
This software release is archived as
[10.5281/zenodo.24631762](https://doi.org/10.5281/zenodo.24631762) (v1.1.0).

## Environment

Python 3.11. Install the PyTorch build for the local CUDA runtime first, then:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
# Install PyTorch from https://pytorch.org/get-started/locally/
.venv/bin/python -m pip install -r requirements.txt
```

`requirements.lock.txt` pins the exact package versions used for the article
(Python 3.11, PyTorch 2.11, SeisBench 0.11.7, Transformers 4.57.6,
scikit-learn 1.8, single NVIDIA GB10 GPU). SeisBench downloads and caches PNW,
PNWNoise and STEAD under `~/.seisbench/datasets/`; no waveform data is stored
here.

## Quick check

```bash
.venv/bin/python -m unittest discover -v
HF_HUB_OFFLINE=1 .venv/bin/python scripts/run_e1_e2_seis3c.py \
  --stage e2 --task event_type --methods seis3c_robust token_concat_matched_robust \
  --seeds 42 --smoke --output-dir /tmp/seis3c-smoke
```

## Reproducing the experiments

All drivers default to split seeds 42, 123 and 2024 and write to `results/`;
use `--help` for options.

```bash
# E1 clean adaptation (earthquake/explosion; also --task polarity / classification)
.venv/bin/python scripts/run_e1_e2_seis3c.py --stage e1 --task event_type --backbone sundial \
  --methods concat_matched token_concat_matched seis3c
# E2 cross-condition robustness
.venv/bin/python scripts/run_e1_e2_seis3c.py --stage e2 --task event_type --backbone sundial \
  --methods concat_matched_robust token_concat_matched_robust seis3c_robust
# Additional training seeds per split (split, windows and test set unchanged)
.venv/bin/python scripts/run_e1_e2_seis3c.py --stage e2 --backbone sundial \
  --methods seis3c_robust --train-seeds 1001 1002 --output-dir results/train-seeds
# Held-out stations / source regions
.venv/bin/python scripts/run_e1_e2_seis3c.py --stage e1 --backbone sundial \
  --methods concat_matched token_concat_matched seis3c --split-unit source_block \
  --output-dir results/source-block
# Re-score stored checkpoints with data-derived masks for zero-filled channels
.venv/bin/python scripts/run_e1_e2_seis3c.py --stage e2 --backbone sundial \
  --methods seis3c_robust --eval-only-checkpoint-root results/SEIS-E2/pnw/event_type/mvp \
  --infer-natural-mask --output-dir results/natural-mask
# E3 source-only transfer
.venv/bin/python scripts/run_e3_cross_dataset.py --source stead --target pnw --backbone sundial
# Metadata-only floor
.venv/bin/python scripts/run_metadata_floor.py --split-unit source_block
```

`scripts/run_revision_queue.sh` and `scripts/run_revision_queue_extra.sh` run
the complete set of revision experiments. With the result files of the data
record unpacked into `results/`, `scripts/analyze_revision_statistics.py`,
`scripts/analyze_revision_strata.py` and `scripts/build_revision_tables.py`
regenerate the statistics and manuscript tables.

## Input contract

`Seis3CAdapter` accepts `x` of shape `(batch, 3, time)` in Z/N/E order and an
optional boolean `component_mask` of shape `(batch, 3)`; every sample must have
at least one observed component. By default, missingness is conveyed only
through the mask. In PNW, about 27% of event traces are vertical-only records
with zero-filled horizontals; in the article's main experiments these are
presented as observed. `--infer-natural-mask` (or
`src.data.seismic_views.set_infer_natural_mask(True)`) marks identically zero
components as unobserved and excludes them from the RMS scale.

## License

MIT; see `LICENSE`. Please cite the article and the archived software release
(`CITATION.cff`).
