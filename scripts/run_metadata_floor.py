#!/usr/bin/env python3
"""Metadata-only earthquake/explosion floor on the E1 PNW splits (reviewer R2-5).

Fits a gradient-boosted classifier on catalogue/acquisition metadata only, no
waveforms, using exactly the E1 train/val/test membership (event-group splits
42/123/2024, class-balanced train, natural-prevalence val/test). Optionally
uses the station-held-out split. Feature sets:

  station      network.station identity, as a smoothed explosion-rate
               encoding fit on train (5-fold out-of-fold within train;
               unseen stations are missing)
  hour         local origin hour (America/Los_Angeles), cyclic encoding
  location     source latitude/longitude/depth (also split: latlon, depth)
  distance     epicentral distance and station-to-source azimuth
  acquisition  channel code (EH/BH/HH) and missing-channel count
  all          union of the above

The decision threshold is selected on validation Macro-F1, matching the
E3 thresholding convention; test metrics use that frozen threshold.

Example:
    .venv/bin/python scripts/run_metadata_floor.py
    .venv/bin/python scripts/run_metadata_floor.py --split-unit station
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.pnw_lp import PNWLPDataset  # noqa: E402

FEATURE_SETS = {
    'station': ['station_rate'],
    'hour': ['hour_sin', 'hour_cos'],
    'location': ['source_latitude_deg', 'source_longitude_deg', 'source_depth_km'],
    'latlon': ['source_latitude_deg', 'source_longitude_deg'],
    'depth': ['source_depth_km'],
    'distance': ['distance_km', 'azimuth_sin', 'azimuth_cos'],
    'acquisition': ['channel', 'trace_missing_channel'],
}
FEATURE_SETS['all'] = sorted({f for fs in FEATURE_SETS.values() for f in fs})
CATEGORICAL = {'channel'}
STATION_PRIOR_STRENGTH = 20.0


def _station_rate(train_station, train_y, query_station, prior: float) -> np.ndarray:
    stats = pd.DataFrame({'s': train_station, 'y': train_y}).groupby('s')['y'].agg(['sum', 'count'])
    rate = (stats['sum'] + STATION_PRIOR_STRENGTH * prior) / (stats['count'] + STATION_PRIOR_STRENGTH)
    return pd.Series(query_station).map(rate).to_numpy(dtype=float)


def _add_station_encoding(parts: dict, seed: int) -> None:
    train_frame, train_y = parts['train']
    prior = float(train_y.mean())
    encoded = np.full(len(train_y), np.nan)
    folds = np.random.default_rng(seed).integers(0, 5, len(train_y))
    for fold in range(5):
        held = folds == fold
        encoded[held] = _station_rate(
            train_frame['station'][~held], train_y[~held], train_frame['station'][held], prior)
    train_frame['station_rate'] = encoded
    for split in ('val', 'test'):
        frame, _ = parts[split]
        frame['station_rate'] = _station_rate(train_frame['station'], train_y, frame['station'], prior)


def _features(metadata: pd.DataFrame) -> pd.DataFrame:
    frame = pd.DataFrame(index=metadata.index)
    frame['station'] = (metadata['station_network_code'].astype(str) + '.'
                        + metadata['station_code'].astype(str))
    frame['channel'] = metadata['station_channel_code'].astype(str)
    origin = pd.to_datetime(metadata['source_origin_time'], utc=True, errors='coerce')
    hour = origin.dt.tz_convert('America/Los_Angeles')
    hour = hour.dt.hour + hour.dt.minute / 60.0
    frame['hour_sin'] = np.sin(2 * np.pi * hour / 24)
    frame['hour_cos'] = np.cos(2 * np.pi * hour / 24)
    for column in ('source_latitude_deg', 'source_longitude_deg', 'source_depth_km', 'trace_missing_channel'):
        frame[column] = pd.to_numeric(metadata[column], errors='coerce')
    lat1 = np.radians(metadata['station_latitude_deg'].astype(float))
    lon1 = np.radians(metadata['station_longitude_deg'].astype(float))
    lat2 = np.radians(metadata['source_latitude_deg'].astype(float))
    lon2 = np.radians(metadata['source_longitude_deg'].astype(float))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    frame['distance_km'] = 6371.0 * 2 * np.arcsin(np.sqrt(a))
    azimuth = np.arctan2(np.sin(lon2 - lon1) * np.cos(lat2),
                         np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(lon2 - lon1))
    frame['azimuth_sin'] = np.sin(azimuth)
    frame['azimuth_cos'] = np.cos(azimuth)
    return frame


def _encode(frame: pd.DataFrame, columns: list[str], categories: dict) -> np.ndarray:
    out = []
    for column in columns:
        if column in CATEGORICAL:
            codes = pd.Categorical(frame[column], categories=categories[column]).codes.astype(float)
            codes[codes < 0] = np.nan  # unseen station/channel -> missing
            out.append(codes)
        else:
            out.append(frame[column].to_numpy(dtype=float))
    return np.column_stack(out)


def _split(seed: int, split_unit: str) -> dict[str, pd.DataFrame]:
    entries = {}
    for split in ('train', 'val', 'test'):
        dataset = PNWLPDataset(
            task='event_type', split=split, seed=seed, window_anchor='p_arrival',
            normalize=None, balance=(split == 'train'), split_unit=split_unit,
        )
        entries[split] = dataset._entries.copy()
        metadata = dataset._sb_pnw.metadata
    return entries, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 123, 2024])
    parser.add_argument('--split-unit', choices=('event', 'station', 'source_block'), default='event')
    parser.add_argument('--output-dir', type=Path, default=None)
    args = parser.parse_args()
    warnings.filterwarnings('ignore')
    output = args.output_dir or ROOT / 'results' / 'SEIS-REV' / 'metadata-floor' / args.split_unit
    output.mkdir(parents=True, exist_ok=True)

    rows = []
    for seed in args.seeds:
        entries, metadata = _split(seed, args.split_unit)
        features = _features(metadata)
        parts = {}
        for split, frame in entries.items():
            index = frame['sb_idx'].to_numpy()
            parts[split] = (features.iloc[index].reset_index(drop=True),
                            (frame['source_type'] == 'explosion').astype(int).to_numpy())
        _add_station_encoding(parts, seed)
        categories = {c: sorted(parts['train'][0][c].unique()) for c in CATEGORICAL}
        train_stations = set(parts['train'][0]['station'])
        for name, columns in FEATURE_SETS.items():
            mask = [c in CATEGORICAL for c in columns]
            model = HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.1, categorical_features=mask if any(mask) else None,
                random_state=seed,
            )
            x_train = _encode(parts['train'][0], columns, categories)
            model.fit(x_train, parts['train'][1])
            val_scores = model.predict_proba(_encode(parts['val'][0], columns, categories))[:, 1]
            thresholds = np.unique(np.quantile(val_scores, np.linspace(0.01, 0.99, 197)))
            best = max(thresholds, key=lambda t: f1_score(parts['val'][1], val_scores >= t, average='macro'))
            test_scores = model.predict_proba(_encode(parts['test'][0], columns, categories))[:, 1]
            y_test = parts['test'][1]
            rows.append({
                'split_unit': args.split_unit, 'seed': seed, 'features': name,
                'n_train': int(len(x_train)), 'n_test': int(len(y_test)), 'n_test_explosion': int(y_test.sum()),
                'test_macro_f1': float(f1_score(y_test, test_scores >= best, average='macro')),
                'test_macro_f1_at_0.5': float(f1_score(y_test, test_scores >= 0.5, average='macro')),
                'test_auroc': float(roc_auc_score(y_test, test_scores)),
                'val_threshold': float(best),
                'test_unseen_station_fraction': float(
                    (~parts['test'][0]['station'].isin(train_stations)).mean()),
            })
            print(f"[done] split_unit={args.split_unit} seed={seed} features={name} "
                  f"F1={rows[-1]['test_macro_f1']:.4f} AUROC={rows[-1]['test_auroc']:.4f}")
    frame = pd.DataFrame(rows)
    frame.to_csv(output / 'per_split.csv', index=False)
    summary = frame.groupby('features').agg(
        test_macro_f1_mean=('test_macro_f1', 'mean'),
        test_macro_f1_sd=('test_macro_f1', lambda v: v.std(ddof=1)),
        test_auroc_mean=('test_auroc', 'mean'),
        test_auroc_sd=('test_auroc', lambda v: v.std(ddof=1)),
    ).reset_index()
    summary.to_csv(output / 'summary.csv', index=False)
    (output / 'summary.json').write_text(json.dumps(summary.to_dict(orient='records'), indent=2) + '\n')
    print(summary.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
