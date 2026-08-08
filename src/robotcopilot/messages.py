"""Typed telemetry payloads that flow over the bus.

Each dataclass is a message published on a well-known topic. Keeping them typed
(rather than raw dicts) mirrors how ROS2 `.msg` definitions pin down the wire
format, and gives the ML/telemetry layers a stable schema to read.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class Stamped:
    """Base for every message: a monotonic simulation timestamp (seconds)."""

    t: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ImuData(Stamped):
    """Inertial measurement: body-frame linear accel + yaw rate."""

    accel_x: float = 0.0  # m/s^2
    accel_y: float = 0.0  # m/s^2
    gyro_z: float = 0.0   # rad/s (yaw rate)


@dataclass(slots=True)
class EncoderData(Stamped):
    """Wheel encoders: measured angular velocity of each drive wheel."""

    left_rad_s: float = 0.0   # rad/s
    right_rad_s: float = 0.0  # rad/s


@dataclass(slots=True)
class ProximityData(Stamped):
    """Forward-facing range finders (e.g. a 3-beam array), metres to obstacle."""

    ranges: list[float] = field(default_factory=list)  # metres; inf if clear


@dataclass(slots=True)
class Twist(Stamped):
    """Velocity command from the controller to the plant."""

    v: float = 0.0      # linear velocity, m/s
    omega: float = 0.0  # angular velocity, rad/s


@dataclass(slots=True)
class Pose(Stamped):
    """Ground-truth pose from the sim (used for logging/plotting, not control)."""

    x: float = 0.0
    y: float = 0.0
    theta: float = 0.0  # heading, rad


@dataclass(slots=True)
class AnomalyScore(Stamped):
    """Output of the ML layer: a scalar score and a boolean flag per window."""

    score: float = 0.0
    is_anomaly: bool = False
    detail: str = ""


# Canonical topic names — one place so every node agrees on the strings.
class Topics:
    IMU = "/sensors/imu"
    ENCODERS = "/sensors/encoders"
    PROXIMITY = "/sensors/proximity"
    CMD_VEL = "/cmd_vel"
    POSE = "/ground_truth/pose"
    ANOMALY = "/diagnostics/anomaly"
