"""Control loop node — the 'ECU' analog.

A go-to-goal controller structured the way firmware would be:

  * dead-reckons its pose by integrating wheel-encoder messages (odometry),
  * runs a PID on heading + a P term on distance to steer toward the waypoint,
  * overrides with a reactive turn when a proximity beam sees something close,
  * publishes a Twist command to the plant.

Because it navigates on *encoder-derived* odometry, an encoder drift fault makes
the estimated pose diverge from ground truth — the robot's real path degrades in
a way that is both visible on the map and detectable by the ML layer. That
coupling is deliberate: it shows sensor faults propagating into behaviour, not
just into a plot.
"""

from __future__ import annotations

import math

from ..bus import Bus, Node
from ..config import PIDConfig, RobotConfig, SensorRates
from ..messages import EncoderData, ProximityData, Topics, Twist


class ControllerNode(Node):
    def __init__(self, bus: Bus, pid: PIDConfig, robot_cfg: RobotConfig,
                 rates: SensorRates, waypoints: list[tuple[float, float]],
                 start_pose: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> None:
        super().__init__(bus, rates.control_hz, "controller")
        self.pid = pid
        self.robot_cfg = robot_cfg
        self.waypoints = list(waypoints)
        self.wp_index = 0

        # Odometry estimate, seeded with the known start pose (a real robot
        # boots with a calibrated initial pose, then dead-reckons from there).
        self.est_x = start_pose[0]
        self.est_y = start_pose[1]
        self.est_theta = start_pose[2]
        self._last_enc_t: float | None = None

        # Latest sensor caches.
        self._last_encoder: EncoderData | None = None
        self._last_proximity: ProximityData | None = None

        # PID state.
        self._heading_integral = 0.0
        self._prev_heading_err = 0.0

        bus.subscribe(Topics.ENCODERS, self._on_encoder)
        bus.subscribe(Topics.PROXIMITY, self._on_proximity)

    def _on_encoder(self, msg: EncoderData) -> None:
        # Integrate odometry as encoder samples arrive.
        if self._last_enc_t is not None:
            dt = msg.t - self._last_enc_t
            if dt > 0:
                r, L = self.robot_cfg.wheel_radius, self.robot_cfg.wheel_base
                v = r * (msg.left_rad_s + msg.right_rad_s) / 2.0
                omega = r * (msg.right_rad_s - msg.left_rad_s) / L
                self.est_x += v * math.cos(self.est_theta) * dt
                self.est_y += v * math.sin(self.est_theta) * dt
                self.est_theta = _wrap(self.est_theta + omega * dt)
        self._last_enc_t = msg.t
        self._last_encoder = msg

    def _on_proximity(self, msg: ProximityData) -> None:
        self._last_proximity = msg

    def update(self, t: float) -> None:
        goal = self.waypoints[self.wp_index]
        dx = goal[0] - self.est_x
        dy = goal[1] - self.est_y
        dist = math.hypot(dx, dy)

        # Advance to the next waypoint (looping) once we believe we've arrived.
        if dist < self.pid.goal_tolerance:
            self.wp_index = (self.wp_index + 1) % len(self.waypoints)
            self._heading_integral = 0.0
            self.bus.publish(Topics.CMD_VEL, Twist(t=t, v=0.0, omega=0.0))
            return

        # Heading PID.
        desired_theta = math.atan2(dy, dx)
        err = _wrap(desired_theta - self.est_theta)
        dt = self.period
        self._heading_integral += err * dt
        deriv = (err - self._prev_heading_err) / dt if dt > 0 else 0.0
        self._prev_heading_err = err
        omega = (self.pid.kp_heading * err
                 + self.pid.ki_heading * self._heading_integral
                 + self.pid.kd_heading * deriv)

        # Distance P — slow down when facing away from the goal.
        v = self.pid.kp_distance * dist * max(0.0, math.cos(err))

        # Reactive obstacle avoidance from the proximity beams.
        v, omega = self._avoid(v, omega)

        # Clamp to the actuator's real limits so the command we publish is the
        # command the plant can actually execute (keeps telemetry honest).
        v = max(0.0, min(self.robot_cfg.max_v, v))
        omega = max(-self.robot_cfg.max_omega, min(self.robot_cfg.max_omega, omega))

        self.bus.publish(Topics.CMD_VEL, Twist(t=t, v=v, omega=omega))

    def _avoid(self, v: float, omega: float) -> tuple[float, float]:
        if self._last_proximity is None or not self._last_proximity.ranges:
            return v, omega
        left, centre, right = self._last_proximity.ranges
        threshold = 0.4
        nearest = min(left, centre, right)
        if nearest < threshold:
            v *= max(0.1, nearest / threshold)  # brake proportionally
            # Steer away from the closer side.
            omega += 1.5 if left < right else -1.5
        return v, omega


def _wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))
