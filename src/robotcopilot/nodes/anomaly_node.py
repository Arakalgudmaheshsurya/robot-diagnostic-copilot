"""Real-time anomaly-detection node.

Subscribes to the sensor + command topics, assembles the same feature vector the
detector was trained on (raw channels + model-based residuals + rolling stats),
scores each sample, and publishes an `AnomalyScore` on /diagnostics/anomaly.

Because it reuses `RollingFeaturizer` and `derive_row`, the online features are
identical to the offline training features — no train/serve skew.
"""

from __future__ import annotations

from ..bus import Bus, Node
from ..config import RobotConfig, SensorRates
from ..messages import (
    AnomalyScore,
    EncoderData,
    ImuData,
    ProximityData,
    Topics,
    Twist,
)
from ..ml.derive import derive_row
from ..ml.detector import AnomalyDetector
from ..ml.features import RollingFeaturizer
from ..ml.train import WINDOW


class AnomalyNode(Node):
    def __init__(self, bus: Bus, detector: AnomalyDetector, robot_cfg: RobotConfig,
                 rates: SensorRates) -> None:
        super().__init__(bus, rates.logger_hz, "anomaly")
        self.detector = detector
        self.robot_cfg = robot_cfg
        self.featurizer = RollingFeaturizer(
            # RollingFeaturizer only needs names for output labelling here; the
            # actual values come pre-assembled from derive_row.
            feature_names=[f"f{i}" for i in range(13)], window=WINDOW,
        )
        self._imu = ImuData(t=0.0)
        self._enc = EncoderData(t=0.0)
        self._prox = ProximityData(t=0.0, ranges=[3.0, 3.0, 3.0])
        self._cmd = Twist(t=0.0)

        bus.subscribe(Topics.IMU, lambda m: setattr(self, "_imu", m))
        bus.subscribe(Topics.ENCODERS, lambda m: setattr(self, "_enc", m))
        bus.subscribe(Topics.PROXIMITY, lambda m: setattr(self, "_prox", m))
        bus.subscribe(Topics.CMD_VEL, lambda m: setattr(self, "_cmd", m))

    def _current_feat(self) -> dict:
        prox = self._prox.ranges if len(self._prox.ranges) == 3 else [3.0, 3.0, 3.0]
        return {
            "accel_x": self._imu.accel_x, "accel_y": self._imu.accel_y,
            "gyro_z": self._imu.gyro_z,
            "enc_left": self._enc.left_rad_s, "enc_right": self._enc.right_rad_s,
            "prox_left": prox[0], "prox_centre": prox[1], "prox_right": prox[2],
            "cmd_v": self._cmd.v, "cmd_omega": self._cmd.omega,
        }

    def update(self, t: float) -> None:
        row = derive_row(self._current_feat(), self.robot_cfg)
        vec = self.featurizer.push(row)
        if vec is None:
            return  # still warming up the rolling window
        score = float(self.detector.score(vec)[0])
        is_anom = score > self.detector.threshold
        self.bus.publish(
            Topics.ANOMALY,
            AnomalyScore(t=t, score=score, is_anomaly=is_anom,
                         detail=f"{self.detector.method} score={score:.3f}"),
        )
