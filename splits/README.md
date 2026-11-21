# Split definitions

The experiment drivers generate every split deterministically from the split
seed (`src/data/seismic_protocol.py::assign_group_splits`, called from
`src/data/pnw_lp.py`). These files record the resulting assignment of each
split unit, so that a split can be checked or reused without running the code.

`pnw_<task>__<unit>__seed<seed>__units.csv.gz` has columns `unit_key, split`:

| `<unit>` | split unit (`unit_key`) | used for |
| --- | --- | --- |
| `event` | `event:<event_id>` for PNW events; `noise:<network.station>\|<UTC day>` for PNWNoise windows | E1/E2 (main results) |
| `station` | `station:<network.station>` | held-out-station evaluation |
| `source_block` | `block:<floor(lat/0.5)>_<floor(lon/0.5)>` | held-out-source-region evaluation |

Tasks are `event_type` (earthquake vs explosion), `polarity` (P-wave
first-motion polarity), and `classification` (noise/earthquake/explosion).
Seeds are 42, 123, and 2024. Training sets are additionally class-balanced by
undersampling (seeded); validation and test sets keep the natural prevalence.

Exact trace-level membership of every train/validation/test set, including the
class-balanced training subsets, the strict station-and-event-disjoint split,
and the subsampled E3 PNW/STEAD sets, is provided as
`splits.tar.gz` in the companion Zenodo data record. The trace-level files list
`split, sample_id, trace_name, label, group_key`, where `sample_id` is
`pnw:<index>`, `noise:<index>` or `stead:<index>` into the SeisBench 0.11.7
metadata tables (`sbd.PNW`, `sbd.PNWNoise`, `sbd.STEAD` with
`sampling_rate=100`, `component_order='ZNE'`).
