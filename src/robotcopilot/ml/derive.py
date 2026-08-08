"""Physics-informed derived features.

Raw sensor channels alone hide two important faults:

  * encoder *drift* keeps wheel speeds inside their normal operating range, so
    it looks nominal signal-by-signal;
  * actuator *lag* only shows up as a mismatch between what was commanded and
    what the wheels actually did.

Both become obvious once we compare measurements against a simple onboard model.
Using the diff-drive kinematics we can predict, from the wheel encoders, the
body velocity and yaw rate, and compare them to (a) the controller's command and
(b) the IMU. The residuals are all computable on the robot itself (no ground
truth), and they expose drift, lag, and IMU faults directly:

    resid_v      encoder-derived speed      minus commanded speed
    resid_omega  encoder-derived yaw rate   minus commanded yaw rate
    resid_gyro   IMU yaw rate               minus encoder-derived yaw rate

This is exactly the model-based residual idea from classical fault detection,
handed to the ML model as extra input channels.
"""

from __future__ import annotations

import pandas as pd

from ..config import RobotConfig
from ..nodes.telemetry_logger import FEATURE_COLUMNS

DERIVED_FEATURES = ["resid_v", "resid_omega", "resid_gyro"]
ML_FEATURES = FEATURE_COLUMNS + DERIVED_FEATURES


def _residuals(enc_left, enc_right, cmd_v, cmd_omega, gyro_z, cfg: RobotConfig):
    r, L = cfg.wheel_radius, cfg.wheel_base
    v_meas = r * (enc_left + enc_right) / 2.0
    omega_meas = r * (enc_right - enc_left) / L
    return (
        v_meas - cmd_v,          # resid_v
        omega_meas - cmd_omega,  # resid_omega
        gyro_z - omega_meas,     # resid_gyro
    )


def add_derived(df: pd.DataFrame, cfg: RobotConfig | None = None) -> pd.DataFrame:
    """Return a copy of the telemetry frame with derived feature columns added."""
    cfg = cfg or RobotConfig()
    df = df.copy()
    r, L = cfg.wheel_radius, cfg.wheel_base
    v_meas = r * (df["enc_left"] + df["enc_right"]) / 2.0
    omega_meas = r * (df["enc_right"] - df["enc_left"]) / L
    df["resid_v"] = v_meas - df["cmd_v"]
    df["resid_omega"] = omega_meas - df["cmd_omega"]
    df["resid_gyro"] = df["gyro_z"] - omega_meas
    return df


def derive_row(feat: dict, cfg: RobotConfig) -> list[float]:
    """Streaming path: raw feature dict -> full ML feature vector (raw+derived)."""
    rv, ro, rg = _residuals(
        feat["enc_left"], feat["enc_right"], feat["cmd_v"], feat["cmd_omega"],
        feat["gyro_z"], cfg,
    )
    row = [feat[c] for c in FEATURE_COLUMNS]
    return row + [rv, ro, rg]
