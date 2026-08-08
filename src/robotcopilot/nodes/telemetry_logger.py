"""Telemetry logger — subscribes to every topic, holds the latest of each, and
snapshots a flat feature row at a fixed rate.

The row schema is the contract the ML layer trains on. It also records the
ground-truth fault label and the odometry estimate, so we can (a) score the
anomaly detector against known faults and (b) plot odometry drift vs. truth.
"""

from __future__ import annotations

import csv
from typing import Any

from ..bus import Bus, Node
from ..config import SensorRates
from ..messages import (
    AnomalyScore,
    EncoderData,
    ImuData,
    Pose,
    ProximityData,
    Topics,
    Twist,
)
from .controller import ControllerNode
from .fault_injector import FaultInjector

# Column order for the telemetry table. Feature columns (used by the ML layer)
# are everything except the bookkeeping/label columns at the ends.
COLUMNS = [
    "t",
    "accel_x", "accel_y", "gyro_z",
    "enc_left", "enc_right",
    "prox_left", "prox_centre", "prox_right",
    "cmd_v", "cmd_omega",
    # ground truth + estimate (bookkeeping, not fed to the detector)
    "gt_x", "gt_y", "gt_theta",
    "est_x", "est_y", "est_theta",
    "odom_error",
    # labels
    "fault_label", "is_faulty",
    # live anomaly detector output (NaN/0 when no detector is attached)
    "anomaly_score", "anomaly_flag",
]

FEATURE_COLUMNS = [
    "accel_x", "accel_y", "gyro_z",
    "enc_left", "enc_right",
    "prox_left", "prox_centre", "prox_right",
    "cmd_v", "cmd_omega",
]


class TelemetryLogger(Node):
    def __init__(self, bus: Bus, faults: FaultInjector, controller: ControllerNode,
                 rates: SensorRates) -> None:
        super().__init__(bus, rates.logger_hz, "telemetry_logger")
        self.faults = faults
        self.controller = controller
        self.rows: list[dict[str, Any]] = []

        self._imu = ImuData(t=0.0)
        self._enc = EncoderData(t=0.0)
        self._prox = ProximityData(t=0.0, ranges=[3.0, 3.0, 3.0])
        self._cmd = Twist(t=0.0)
        self._pose = Pose(t=0.0)
        self._anomaly: AnomalyScore | None = None

        bus.subscribe(Topics.IMU, lambda m: setattr(self, "_imu", m))
        bus.subscribe(Topics.ENCODERS, lambda m: setattr(self, "_enc", m))
        bus.subscribe(Topics.PROXIMITY, lambda m: setattr(self, "_prox", m))
        bus.subscribe(Topics.CMD_VEL, lambda m: setattr(self, "_cmd", m))
        bus.subscribe(Topics.POSE, lambda m: setattr(self, "_pose", m))
        bus.subscribe(Topics.ANOMALY, lambda m: setattr(self, "_anomaly", m))

    def update(self, t: float) -> None:
        prox = self._prox.ranges if len(self._prox.ranges) == 3 else [3.0, 3.0, 3.0]
        odom_error = (
            (self._pose.x - self.controller.est_x) ** 2
            + (self._pose.y - self.controller.est_y) ** 2
        ) ** 0.5
        self.rows.append({
            "t": round(t, 4),
            "accel_x": self._imu.accel_x,
            "accel_y": self._imu.accel_y,
            "gyro_z": self._imu.gyro_z,
            "enc_left": self._enc.left_rad_s,
            "enc_right": self._enc.right_rad_s,
            "prox_left": prox[0],
            "prox_centre": prox[1],
            "prox_right": prox[2],
            "cmd_v": self._cmd.v,
            "cmd_omega": self._cmd.omega,
            "gt_x": self._pose.x,
            "gt_y": self._pose.y,
            "gt_theta": self._pose.theta,
            "est_x": self.controller.est_x,
            "est_y": self.controller.est_y,
            "est_theta": self.controller.est_theta,
            "odom_error": odom_error,
            "fault_label": self.faults.active_label(),
            "is_faulty": int(self.faults.is_faulty()),
            "anomaly_score": self._anomaly.score if self._anomaly else "",
            "anomaly_flag": int(self._anomaly.is_anomaly) if self._anomaly else 0,
        })

    def write_csv(self, path: str) -> None:
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(self.rows)
