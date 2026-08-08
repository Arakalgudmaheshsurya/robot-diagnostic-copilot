"""Tests for the anomaly-detection layer."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from robotcopilot.ml.derive import DERIVED_FEATURES, ML_FEATURES
from robotcopilot.ml.detector import AnomalyDetector
from robotcopilot.ml.features import RollingFeaturizer
from robotcopilot.ml.train import build_training_matrix, evaluate, run_to_frame


def test_featurizer_warmup_and_shape():
    f = RollingFeaturizer(["a", "b"], window=5)
    out = None
    for i in range(4):
        out = f.push([i, i * 2])
        assert out is None            # not warm yet
    out = f.push([4, 8])
    assert out is not None
    assert out.shape == (6,)          # 2 raw + 2 mean + 2 std
    assert len(f.output_names()) == 6


def test_derived_features_present():
    df = run_to_frame(healthy=True, seed=1, duration=5.0)
    for c in DERIVED_FEATURES:
        assert c in df.columns
    assert len(ML_FEATURES) == 13


def test_detector_flags_obvious_outliers():
    rng = np.random.default_rng(0)
    normal = rng.normal(0, 1, size=(500, 6))
    det = AnomalyDetector(method="pca").fit(normal)
    outliers = np.full((10, 6), 12.0)
    assert det.predict(outliers).mean() > 0.5      # nearly all flagged
    assert det.predict(rng.normal(0, 1, size=(200, 6))).mean() < 0.1  # few FPs


def test_end_to_end_detects_injected_faults():
    X_train, names = build_training_matrix([1, 2])
    det = AnomalyDetector(method="pca").fit(X_train, feature_names=names)
    df = run_to_frame(healthy=False, seed=42)
    result = evaluate(det, df)
    # Every injected fault type should be detected at least once.
    for fault, latency in result["detection_latency_s"].items():
        assert latency != float("inf"), f"missed fault: {fault}"
    assert result["roc_auc"] > 0.8
    assert result["recall"] > 0.5
