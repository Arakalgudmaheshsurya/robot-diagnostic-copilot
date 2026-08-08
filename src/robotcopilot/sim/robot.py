"""Differential-drive kinematics — the ground-truth physical state.

The controller never touches this directly; it only sees noisy sensor messages
and sends `Twist` commands, exactly like real firmware talking to an ECU.
"""

from __future__ import annotations

import math

from ..config import RobotConfig


class DiffDriveRobot:
    def __init__(self, cfg: RobotConfig, x: float = 0.0, y: float = 0.0, theta: float = 0.0) -> None:
        self.cfg = cfg
        self.x = x
        self.y = y
        self.theta = theta
        # Commanded body velocities (what the controller asked for).
        self._cmd_v = 0.0
        self._cmd_omega = 0.0
        # Realised body velocities (after actuator dynamics).
        self.v = 0.0
        self.omega = 0.0
        # Previous realised velocities, for computing acceleration (IMU truth).
        self.accel_x = 0.0
        self.gyro_z = 0.0
        # First-order actuator lag time-constant (s). Faults can inflate this.
        self.actuator_tau = 0.06

    def command(self, v: float, omega: float) -> None:
        c = self.cfg
        self._cmd_v = max(-c.max_v, min(c.max_v, v))
        self._cmd_omega = max(-c.max_omega, min(c.max_omega, omega))

    def wheel_speeds(self) -> tuple[float, float]:
        """True left/right wheel angular velocities (rad/s) from body twist."""
        r, L = self.cfg.wheel_radius, self.cfg.wheel_base
        v_left = self.v - self.omega * L / 2.0
        v_right = self.v + self.omega * L / 2.0
        return v_left / r, v_right / r

    def step(self, dt: float) -> None:
        # First-order actuator response toward the command (models inertia/lag).
        alpha = dt / (self.actuator_tau + dt)
        prev_v = self.v
        self.v += alpha * (self._cmd_v - self.v)
        self.omega += alpha * (self._cmd_omega - self.omega)

        # IMU ground truth: body-frame accel and yaw rate.
        self.accel_x = (self.v - prev_v) / dt
        self.gyro_z = self.omega

        # Integrate pose (exact for constant twist over the step).
        if abs(self.omega) < 1e-6:
            self.x += self.v * math.cos(self.theta) * dt
            self.y += self.v * math.sin(self.theta) * dt
        else:
            dtheta = self.omega * dt
            radius = self.v / self.omega
            self.x += radius * (math.sin(self.theta + dtheta) - math.sin(self.theta))
            self.y -= radius * (math.cos(self.theta + dtheta) - math.cos(self.theta))
            self.theta += dtheta
        self.theta = math.atan2(math.sin(self.theta), math.cos(self.theta))
