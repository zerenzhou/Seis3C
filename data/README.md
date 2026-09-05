# data/ — empty by design

Unlike the sister ECG library, this project **does not** store seismic
datasets under `data/`. SeisBench manages all dataset caching at its own
root: `~/.seisbench/datasets/`.

## Where the seismic data actually lives

```
~/.seisbench/datasets/
├── ethz/       — ETHZ, 22 GB, 36,743 traces (cross-domain target, LP-03)
├── pnw/        — PNW (PNW-ML), 63 GB, 183,909 traces eq+blast
├── pnwnoise/   — PNWNoise, 18 GB, 51,462 noise traces
└── stead/      — STEAD, ~92 GB user-downloaded; SeisBench rewrites lazily
```

These are loaded via SeisBench's standard API:

```python
import seisbench.data as sbd
ds = sbd.PNW(sampling_rate=100, component_order='ZNE')
```

The wrapper in `src/data/pnw_lp.py` (`PNWLPDataset`) builds on top of
`sbd.PNW` + `sbd.PNWNoise`, applying event-level splits, P-arrival window
cropping, per-component z-score, and class balancing.

## When would `data/` actually be used?

Three potential future uses keep this directory worth retaining:

1. **Locally curated subsets** — e.g. a manually labeled validation set with
   ground-truth annotations not in the public datasets.
2. **STEAD intermediate files** — if you prefer not to leave the original
   ~92 GB `merge.{csv,hdf5}` under `~/.seisbench/` after SeisBench finishes
   rewriting them, move them here for safekeeping.
3. **Per-experiment feature dumps** — cached extracted features for fast LP
   re-fits, if `results/` becomes inconveniently large.

For now: empty, ignored by git (`data/**` in `.gitignore`).
