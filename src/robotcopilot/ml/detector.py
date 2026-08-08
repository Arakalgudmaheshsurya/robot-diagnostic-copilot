"""Unsupervised anomaly detector.

Trained on *healthy* telemetry only (no fault labels needed) — the realistic
setting, where you have lots of nominal operating data and want to flag anything
that deviates. Two interchangeable methods are provided so the tradeoff is
visible in the writeup:

    iforest  IsolationForest — isolates outliers via random partitioning.
    pca      PCA reconstruction error — learns the healthy subspace; anomalies
             reconstruct poorly. A lightweight stand-in for an autoencoder
             (same idea, no deep-learning dependency).

The decision threshold is set from a high quantile of the *training* (healthy)
scores, so the false-positive rate on nominal data is controlled by design.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


@dataclass
class AnomalyDetector:
    method: str = "pca"               # "pca" | "iforest"
    n_estimators: int = 200
    pca_components: int = 8
    fp_quantile: float = 0.995        # threshold at this quantile of healthy scores
    random_state: int = 42

    scaler: StandardScaler = field(default_factory=StandardScaler, repr=False)
    threshold: float = 0.0
    feature_names: list[str] = field(default_factory=list)
    _model: object = field(default=None, repr=False)

    def fit(self, X: np.ndarray, feature_names: list[str] | None = None) -> AnomalyDetector:
        if feature_names:
            self.feature_names = list(feature_names)
        Xs = self.scaler.fit_transform(X)
        if self.method == "iforest":
            self._model = IsolationForest(
                n_estimators=self.n_estimators,
                contamination="auto",
                random_state=self.random_state,
            ).fit(Xs)
        elif self.method == "pca":
            k = min(self.pca_components, Xs.shape[1])
            self._model = PCA(n_components=k, random_state=self.random_state).fit(Xs)
        else:
            raise ValueError(f"unknown method {self.method!r}")
        train_scores = self._raw_scores(Xs)
        self.threshold = float(np.quantile(train_scores, self.fp_quantile))
        return self

    def _raw_scores(self, Xs: np.ndarray) -> np.ndarray:
        """Higher = more anomalous, for both methods."""
        if self.method == "iforest":
            # score_samples: higher = more normal; negate so higher = anomalous.
            return -self._model.score_samples(Xs)
        # PCA reconstruction error in the standardized space.
        proj = self._model.transform(Xs)
        recon = self._model.inverse_transform(proj)
        return np.sqrt(((Xs - recon) ** 2).mean(axis=1))

    def score(self, X: np.ndarray) -> np.ndarray:
        return self._raw_scores(self.scaler.transform(np.atleast_2d(X)))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.score(X) > self.threshold

    def save(self, path: str) -> None:
        import joblib
        joblib.dump(self, path)

    @staticmethod
    def load(path: str) -> AnomalyDetector:
        import joblib
        return joblib.load(path)
