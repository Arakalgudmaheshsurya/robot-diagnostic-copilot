"""Smoke + property tests for the simulation core (no third-party deps needed)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from robotcopilot.config import RunConfig
from robotcopilot.nodes.telemetry_logger import COLUMNS, FEATURE_COLUMNS
from robotcopilot.run import build


def _run(healthy: bool, seed: int = 42, duration: float = 20.0):
    cfg = RunConfig()
    cfg.sim.seed = seed
    cfg.sim.duration_s = duration
    sched, logger = build(cfg, healthy=healthy)
    sched.run(duration)
    return logger


def test_produces_rows_with_expected_schema():
    logger = _run(healthy=True, duration=10.0)
    assert len(logger.rows) > 0
    assert set(logger.rows[0].keys()) == set(COLUMNS)
    assert all(c in COLUMNS for c in FEATURE_COLUMNS)


def test_determinism_same_seed_same_output():
    a = _run(healthy=False, seed=7, duration=10.0)
    b = _run(healthy=False, seed=7, duration=10.0)
    assert [r["gt_x"] for r in a.rows] == [r["gt_x"] for r in b.rows]
    assert [r["enc_left"] for r in a.rows] == [r["enc_left"] for r in b.rows]


def test_healthy_run_has_no_fault_labels():
    logger = _run(healthy=True, duration=20.0)
    assert all(r["is_faulty"] == 0 for r in logger.rows)
    assert all(r["fault_label"] == "healthy" for r in logger.rows)


def test_faults_are_actually_injected():
    logger = _run(healthy=False, duration=60.0)
    labels = {r["fault_label"] for r in logger.rows}
    assert "healthy" in labels
    assert any("encoder:drift" in lbl for lbl in labels)
    assert any("proximity:dropout" in lbl for lbl in labels)


def test_robot_stays_inside_the_room():
    cfg = RunConfig()
    logger = _run(healthy=False, duration=60.0)
    for r in logger.rows:
        assert 0.0 <= r["gt_x"] <= cfg.world.width
        assert 0.0 <= r["gt_y"] <= cfg.world.height


def test_commands_respect_actuator_limits():
    cfg = RunConfig()
    logger = _run(healthy=False, duration=60.0)
    for r in logger.rows:
        assert r["cmd_v"] <= cfg.robot.max_v + 1e-9
        assert abs(r["cmd_omega"]) <= cfg.robot.max_omega + 1e-9
