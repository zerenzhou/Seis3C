"""Unified base class for 1-D signal datasets (seismic, ECG, vibration, etc.).

Domain-specific UNIFIED_LABELS dicts and `_load_data` / `_map_label` methods
are defined by subclasses. The base class enforces a `(signal, label, meta)`
contract via `__getitem__` and provides the standard preprocessing pipeline:
optional resample → length-adapt (center-crop / right-pad) → normalize.
"""
from abc import ABC, abstractmethod
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset


class SignalDatasetBase(Dataset, ABC):
    """Common interface and preprocessing pipeline for 1-D signal datasets.

    Subclasses must set `original_fs` and implement `_load_data` and `_map_label`.

    `target_fs` defaults to None — preserve native sampling rate. Resampling
    only when explicitly set (e.g., for a sampling-rate sweep).
    """

    original_fs: int  # subclass sets

    def __init__(
        self,
        root: str,
        split: str = 'train',
        target_length: int = 2048,
        target_fs: Optional[int] = None,
        normalize: str = 'zscore',
        operating_condition=None,
        **kwargs,
    ):
        self.root = root
        self.split = split
        self.target_length = target_length
        self.target_fs = target_fs
        self.normalize = normalize
        self.operating_condition = operating_condition
        self.extra_kwargs = kwargs
        self.data, self.labels, self.meta = self._load_data()

    @abstractmethod
    def _load_data(self):
        """Return (signals: np.ndarray of shape (N, T), labels: np.ndarray of shape (N,), meta: list[dict])."""

    @abstractmethod
    def _map_label(self, original_label) -> int:
        """Map dataset-native label to an integer (or to a task-specific label set)."""

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int):
        signal = self.data[idx]
        label = int(self.labels[idx])
        meta = self.meta[idx] if idx < len(self.meta) else {}
        signal = self._preprocess(signal)
        return {
            'signal': torch.from_numpy(signal).float(),
            'label': label,
            'meta': meta,
        }

    def _preprocess(self, signal: np.ndarray) -> np.ndarray:
        signal = np.asarray(signal, dtype=np.float32)
        if self.target_fs is not None and self.target_fs != self.original_fs:
            from scipy.signal import resample
            n_target = int(round(len(signal) * self.target_fs / self.original_fs))
            signal = resample(signal, n_target).astype(np.float32)
        signal = adapt_length_np(signal, self.target_length)
        if self.normalize == 'zscore':
            mu, sigma = signal.mean(), signal.std()
            signal = (signal - mu) / (sigma + 1e-8)
        elif self.normalize == 'minmax':
            lo, hi = signal.min(), signal.max()
            signal = (signal - lo) / (hi - lo + 1e-8)
        return signal.astype(np.float32)


def adapt_length_np(signal: np.ndarray, target_length: int) -> np.ndarray:
    """Center-crop or right-pad a 1-D numpy signal to target_length."""
    n = len(signal)
    if n == target_length:
        return signal
    if n > target_length:
        start = (n - target_length) // 2
        return signal[start:start + target_length]
    return np.pad(signal, (0, target_length - n), mode='constant')


def adapt_length(signal: torch.Tensor, target_length: int) -> torch.Tensor:
    """Resize a (B, T) or (B, C, T) tensor along the time axis to target_length."""
    if signal.shape[-1] == target_length:
        return signal
    needs_squeeze = signal.dim() == 2
    x = signal.unsqueeze(1) if needs_squeeze else signal
    x = torch.nn.functional.interpolate(
        x, size=target_length, mode='linear', align_corners=False,
    )
    return x.squeeze(1) if needs_squeeze else x
