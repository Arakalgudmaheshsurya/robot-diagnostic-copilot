"""Rolling feature extraction.

A single sensor sample rarely reveals a fault — a drift or noise-spike only
shows up as a *change over time*. So each feature vector combines the current
sample with short rolling statistics over a sliding window:

    [ current values | window mean | window std ]

The window mean captures level shifts (drift, dropout-to-zero); the window std
captures variance changes (noise spikes, chatter). The same class runs both
offline (to build a training matrix) and online (inside the anomaly node),
guaranteeing train/serve feature parity.
"""

from __future__ import annotations

from collections import deque

import numpy as np


class RollingFeaturizer:
    def __init__(self, feature_names: list[str], window: int = 50) -> None:
        self.feature_names = list(feature_names)
        self.window = window
        self._buf: deque[np.ndarray] = deque(maxlen=window)

    @property
    def warm(self) -> bool:
        return len(self._buf) >= self.window

    def output_names(self) -> list[str]:
        return (
            [f"{n}" for n in self.feature_names]
            + [f"{n}__mean" for n in self.feature_names]
            + [f"{n}__std" for n in self.feature_names]
        )

    def push(self, values: list[float] | np.ndarray) -> np.ndarray | None:
        """Add one raw sample; return its feature vector, or None until warm."""
        self._buf.append(np.asarray(values, dtype=float))
        if not self.warm:
            return None
        arr = np.stack(self._buf)               # (window, n_features)
        current = arr[-1]
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        return np.concatenate([current, mean, std])

    def reset(self) -> None:
        self._buf.clear()

    def featurize_frame(self, df, label_col: str | None = None):
        """Batch-featurize a telemetry DataFrame.

        Returns (X, labels, row_index) where X is (n_valid, 3*n_features).
        Rows before the window is warm are dropped; labels/row_index align to X.
        """
        self.reset()
        raw = df[self.feature_names].to_numpy(dtype=float)
        labels_in = df[label_col].to_numpy() if label_col else None
        X, labels, idx = [], [], []
        for i in range(len(raw)):
            vec = self.push(raw[i])
            if vec is not None:
                X.append(vec)
                idx.append(i)
                if labels_in is not None:
                    labels.append(labels_in[i])
        X = np.asarray(X)
        labels = np.asarray(labels) if labels_in is not None else None
        return X, labels, np.asarray(idx)
