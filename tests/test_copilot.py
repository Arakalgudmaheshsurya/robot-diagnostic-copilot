"""Tests for the diagnostic Copilot (evidence + offline report path)."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from robotcopilot.config import RobotConfig, RunConfig
from robotcopilot.copilot.evidence import build_evidence
from robotcopilot.copilot.report import generate_report
from robotcopilot.ml.train import build_baseline
from robotcopilot.run import build

WINDOW = 50
EXPECTED = {
    "encoder:drift": "wheel_encoders",
    "imu:noise_spike": "imu",
    "proximity:dropout": "proximity_sensor",
    "actuator:actuator_lag": "actuator",
}


def _faulty_frame():
    cfg = RunConfig()
    cfg.sim.seed = 42
    sched, logger = build(cfg, healthy=False)
    sched.run(cfg.sim.duration_s)
    return pd.DataFrame(logger.rows)


def test_evidence_ranks_deviations_and_is_serialisable():
    df = _faulty_frame()
    baseline = build_baseline([1, 2])
    seg = df[df.fault_label == "imu:noise_spike"]
    peak = seg.index[len(seg) // 2]
    window = df.iloc[max(0, peak - WINDOW + 1):peak + 1].to_dict("records")
    ev = build_evidence(window, baseline, RobotConfig(), anomaly_score=12.3)
    d = ev.to_dict()
    assert d["anomaly_score"] == 12.3
    assert len(ev.top_deviations) > 0
    # deviations sorted by |z| descending
    zs = [abs(x.z_score) for x in ev.top_deviations]
    assert zs == sorted(zs, reverse=True)


def test_offline_report_classifies_each_fault():
    df = _faulty_frame()
    baseline = build_baseline([1, 2, 3])
    for label, expected in EXPECTED.items():
        seg = df[df.fault_label == label]
        # use a mid-segment window so the fault is fully active
        peak = seg.index[len(seg) // 2 + 10]
        window = df.iloc[max(0, peak - WINDOW + 1):peak + 1].to_dict("records")
        ev = build_evidence(window, baseline, RobotConfig())
        report = generate_report(ev, use_llm=False)
        assert report.source == "offline"
        assert report.affected_subsystem == expected, (
            f"{label}: got {report.affected_subsystem}, expected {expected}")
        assert report.severity in ("low", "medium", "high", "critical")
        assert report.recommended_action


def test_healthy_window_is_not_high_severity():
    df = _faulty_frame()
    baseline = build_baseline([1, 2])
    seg = df[(df.fault_label == "healthy") & (df.t < 10)]
    peak = seg.index[-1]
    window = df.iloc[max(0, peak - WINDOW + 1):peak + 1].to_dict("records")
    ev = build_evidence(window, baseline, RobotConfig(), anomaly_score=0.5)
    report = generate_report(ev, use_llm=False)
    assert report.severity in ("low", "medium")
