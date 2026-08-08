"""Train the anomaly detector on healthy telemetry and evaluate it against a
labelled fault run.

    python -m robotcopilot.ml.train                      # iforest, default paths
    python -m robotcopilot.ml.train --method pca
    python -m robotcopilot.ml.train --plot docs/anomaly_timeline.png

Training data is generated in-process from several healthy seeds (no fault
labels are used in training — the detector is unsupervised). Evaluation uses a
faulty run whose `is_faulty` labels are known, so we can report precision/recall
and per-fault detection latency.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from ..config import RunConfig
from ..run import build
from .derive import ML_FEATURES, add_derived
from .detector import AnomalyDetector
from .features import RollingFeaturizer

WINDOW = 50  # 1 s at the 50 Hz logger rate


def run_to_frame(healthy: bool, seed: int, duration: float = 60.0) -> pd.DataFrame:
    cfg = RunConfig()
    cfg.sim.seed = seed
    cfg.sim.duration_s = duration
    sched, logger = build(cfg, healthy=healthy)
    sched.run(duration)
    return add_derived(pd.DataFrame(logger.rows))


def build_training_matrix(seeds: list[int]) -> tuple[np.ndarray, list[str]]:
    feat = RollingFeaturizer(ML_FEATURES, window=WINDOW)
    mats = []
    for s in seeds:
        df = run_to_frame(healthy=True, seed=s)
        X, _, _ = feat.featurize_frame(df)
        mats.append(X)
    return np.vstack(mats), feat.output_names()


def build_baseline(seeds: list[int]) -> dict:
    """Per-channel mean/std over healthy telemetry.

    The Copilot uses these to compute how far each signal has drifted from
    nominal (a z-score per channel), which is how it explains *which* subsystem
    is misbehaving rather than just that something is wrong.
    """
    frames = [run_to_frame(healthy=True, seed=s) for s in seeds]
    df = pd.concat(frames, ignore_index=True)
    return {
        c: {"mean": float(df[c].mean()), "std": float(df[c].std() or 1e-6)}
        for c in ML_FEATURES
    }


def evaluate(detector: AnomalyDetector, df: pd.DataFrame) -> dict:
    feat = RollingFeaturizer(ML_FEATURES, window=WINDOW)
    X, labels, idx = feat.featurize_frame(df, label_col="is_faulty")
    labels = labels.astype(int)
    scores = detector.score(X)
    preds = (scores > detector.threshold).astype(int)

    tp = int(((preds == 1) & (labels == 1)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    try:
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(labels, scores)) if labels.any() and not labels.all() else float("nan")
    except Exception:
        auc = float("nan")

    # Per-fault detection latency: time from each fault window's onset to the
    # first sample flagged anomalous within it.
    t = df["t"].to_numpy()[idx]
    flabels = df["fault_label"].to_numpy()[idx]
    latencies = _detection_latency(t, flabels, preds)

    return {
        "method": detector.method,
        "threshold": detector.threshold,
        "precision": precision, "recall": recall, "f1": f1, "roc_auc": auc,
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
        "detection_latency_s": latencies,
        "_scores": scores, "_labels": labels, "_t": t, "_flabels": flabels,
    }


def _detection_latency(t, flabels, preds) -> dict[str, float]:
    """For each contiguous fault segment, seconds until first detection."""
    out: dict[str, float] = {}
    seg_start = None
    seg_label = None
    detected_at = None
    for i in range(len(t)):
        faulty = flabels[i] != "healthy"
        if faulty and seg_start is None:
            seg_start, seg_label, detected_at = t[i], flabels[i], None
        if faulty and preds[i] == 1 and detected_at is None:
            detected_at = t[i]
        end_of_seg = (not faulty) or (i == len(t) - 1)
        if seg_start is not None and end_of_seg:
            lat = (detected_at - seg_start) if detected_at is not None else float("inf")
            out[seg_label] = round(float(lat), 3)
            seg_start = seg_label = detected_at = None
    return out


def make_plot(result: dict, df: pd.DataFrame, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = result["_t"]
    scores = result["_scores"]
    flabels = result["_flabels"]

    fig, ax = plt.subplots(figsize=(11, 4))
    # Log scale: the IMU noise-spike score is ~2 orders of magnitude larger than
    # the gradual faults, so a linear axis would hide them.
    scores_plot = np.clip(scores, 1e-3, None)
    ax.plot(t, scores_plot, lw=0.9, color="#2563eb", label="anomaly score")
    ax.axhline(result["threshold"], color="#dc2626", ls="--", lw=1,
               label=f"threshold ({result['method']})")
    ax.set_yscale("log")

    # Shade fault segments and label them.
    seg_start, seg_label = None, None
    for i in range(len(t)):
        faulty = flabels[i] != "healthy"
        if faulty and seg_start is None:
            seg_start, seg_label = t[i], flabels[i]
        if seg_start is not None and (not faulty or i == len(t) - 1):
            ax.axvspan(seg_start, t[i], color="#f59e0b", alpha=0.18)
            ax.text((seg_start + t[i]) / 2, ax.get_ylim()[1] * 0.95,
                    seg_label.split(":")[0], ha="center", va="top", fontsize=8,
                    color="#92400e")
            seg_start = seg_label = None

    ax.set_xlabel("time (s)")
    ax.set_ylabel("anomaly score")
    ax.set_title("Anomaly score over time (shaded = injected fault)")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"wrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train + evaluate the anomaly detector.")
    ap.add_argument("--method", choices=["iforest", "pca"], default="pca")
    ap.add_argument("--train-seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--eval-seed", type=int, default=42)
    ap.add_argument("--model-out", default="models/detector.joblib")
    ap.add_argument("--metrics-out", default="models/metrics.json")
    ap.add_argument("--baseline-out", default="models/baseline.json")
    ap.add_argument("--plot", default=None, help="path to save a score-timeline PNG")
    args = ap.parse_args()

    print(f"Generating healthy training data from seeds {args.train_seeds} ...")
    X_train, feat_names = build_training_matrix(args.train_seeds)
    print(f"  training matrix: {X_train.shape}")

    print(f"Training {args.method} detector ...")
    det = AnomalyDetector(method=args.method).fit(X_train, feature_names=feat_names)

    print(f"Evaluating on faulty run (seed {args.eval_seed}) ...")
    eval_df = run_to_frame(healthy=False, seed=args.eval_seed)
    result = evaluate(det, eval_df)

    det.save(args.model_out)
    metrics = {k: v for k, v in result.items() if not k.startswith("_")}
    with open(args.metrics_out, "w") as f:
        json.dump(metrics, f, indent=2)

    baseline = build_baseline(args.train_seeds)
    with open(args.baseline_out, "w") as f:
        json.dump(baseline, f, indent=2)

    print("\n=== Evaluation ===")
    print(f"  method        : {result['method']}")
    print(f"  precision     : {result['precision']:.3f}")
    print(f"  recall        : {result['recall']:.3f}")
    print(f"  f1            : {result['f1']:.3f}")
    print(f"  roc_auc       : {result['roc_auc']:.3f}")
    print(f"  false-pos rate: {result['false_positive_rate']:.3f}")
    print(f"  confusion     : {result['confusion']}")
    print("  detection latency by fault (s):")
    for k, v in result["detection_latency_s"].items():
        print(f"      {k:28s} {v}")
    print(f"\n  model  -> {args.model_out}")
    print(f"  metrics-> {args.metrics_out}")

    if args.plot:
        make_plot(result, eval_df, args.plot)


if __name__ == "__main__":
    main()
