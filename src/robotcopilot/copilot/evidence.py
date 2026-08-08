"""Turn a raw telemetry window into a compact, deterministic evidence bundle.

The detector says *that* something is anomalous; it doesn't say *which* channel
or *why*. This module does the deterministic feature-attribution step: for a
window of telemetry it computes how far each channel has drifted from its
healthy baseline (a z-score), ranks the offenders, and summarises the derived
model-based residuals and the robot's recent commands.

Keeping this deterministic (no LLM) means the language model reasons over a
small, trustworthy fact sheet instead of raw numbers — the same separation of
"gather evidence" from "explain evidence" used in the fraud-review Copilot.
"""

from __future__ import annotations

import statistics
from dataclasses import asdict, dataclass, field
from typing import Any

from ..config import RobotConfig
from ..ml.derive import ML_FEATURES, _residuals


@dataclass
class ChannelDeviation:
    channel: str
    value: float
    baseline_mean: float
    z_score: float
    direction: str  # "above" | "below"


@dataclass
class Evidence:
    t: float
    n_samples: int
    anomaly_score: float | None
    top_deviations: list[ChannelDeviation]
    residual_summary: dict[str, float]
    command_summary: dict[str, float]
    proximity_min: float
    proximity_dropout_ratio: float  # fraction of window with a ~zero beam
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d


# Human-readable descriptions so the LLM (and the offline fallback) know what
# each channel physically means.
CHANNEL_MEANING = {
    "accel_x": "forward linear acceleration (IMU)",
    "accel_y": "lateral linear acceleration (IMU)",
    "gyro_z": "yaw rate (IMU)",
    "enc_left": "left wheel speed (encoder)",
    "enc_right": "right wheel speed (encoder)",
    "prox_left": "left proximity beam",
    "prox_centre": "centre proximity beam",
    "prox_right": "right proximity beam",
    "cmd_v": "commanded linear velocity",
    "cmd_omega": "commanded angular velocity",
    "resid_v": "speed residual (encoder-derived minus commanded)",
    "resid_omega": "yaw-rate residual (encoder-derived minus commanded)",
    "resid_gyro": "IMU-vs-encoder yaw-rate residual",
}


def build_evidence(window: list[dict], baseline: dict, robot_cfg: RobotConfig | None = None,
                   anomaly_score: float | None = None, top_k: int = 5) -> Evidence:
    """Build an evidence bundle from a window of telemetry rows (recent last)."""
    if not window:
        raise ValueError("window is empty")
    cfg = robot_cfg or RobotConfig()
    latest = window[-1]

    # Attach derived residual channels to each row for stats.
    def with_residuals(row: dict) -> dict:
        rv, ro, rg = _residuals(
            row["enc_left"], row["enc_right"], row["cmd_v"], row["cmd_omega"],
            row["gyro_z"], cfg,
        )
        return {**row, "resid_v": rv, "resid_omega": ro, "resid_gyro": rg}

    rows = [with_residuals(r) for r in window]

    # Per-channel z-score of the window mean vs the healthy baseline.
    deviations: list[ChannelDeviation] = []
    for ch in ML_FEATURES:
        vals = [r[ch] for r in rows]
        mean_val = statistics.fmean(vals)
        base = baseline.get(ch, {"mean": 0.0, "std": 1e-6})
        std = base["std"] or 1e-6
        z = (mean_val - base["mean"]) / std
        deviations.append(ChannelDeviation(
            channel=ch, value=round(mean_val, 4), baseline_mean=round(base["mean"], 4),
            z_score=round(z, 2), direction="above" if z >= 0 else "below",
        ))
    deviations.sort(key=lambda d: abs(d.z_score), reverse=True)

    residual_summary = {
        "resid_v": round(statistics.fmean(r["resid_v"] for r in rows), 4),
        "resid_omega": round(statistics.fmean(r["resid_omega"] for r in rows), 4),
        "resid_gyro": round(statistics.fmean(r["resid_gyro"] for r in rows), 4),
    }
    command_summary = {
        "cmd_v": round(statistics.fmean(r["cmd_v"] for r in rows), 4),
        "cmd_omega": round(statistics.fmean(r["cmd_omega"] for r in rows), 4),
    }
    beam_mins = [min(r["prox_left"], r["prox_centre"], r["prox_right"]) for r in rows]
    prox_min = min(beam_mins)
    dropout_ratio = sum(1 for m in beam_mins if m <= 0.01) / len(beam_mins)

    notes = []
    if dropout_ratio >= 0.5:
        notes.append("a proximity beam reads ~0 m for most of the window "
                     "(sustained — consistent with sensor dropout)")
    elif prox_min <= 0.01:
        notes.append("a proximity beam briefly read ~0 m (likely a real obstacle, "
                     "not a sustained dropout)")

    return Evidence(
        t=round(latest["t"], 3),
        n_samples=len(window),
        anomaly_score=round(anomaly_score, 3) if anomaly_score is not None else None,
        top_deviations=deviations[:top_k],
        residual_summary=residual_summary,
        command_summary=command_summary,
        proximity_min=round(prox_min, 3),
        proximity_dropout_ratio=round(dropout_ratio, 3),
        notes=notes,
    )
