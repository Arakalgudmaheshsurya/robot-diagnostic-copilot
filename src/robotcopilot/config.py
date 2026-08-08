"""Central configuration for a simulation run.

One dataclass so a run is fully described by a single, serialisable object —
handy for logging exactly what produced a given telemetry file and for sweeping
parameters.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RobotConfig:
    wheel_radius: float = 0.033   # m  (TurtleBot3-ish)
    wheel_base: float = 0.16      # m  (distance between wheels)
    max_v: float = 0.22           # m/s
    max_omega: float = 2.84       # rad/s


@dataclass
class PIDConfig:
    # Heading controller (steer toward goal)
    kp_heading: float = 2.5
    ki_heading: float = 0.0
    kd_heading: float = 0.15
    # Distance controller (approach goal)
    kp_distance: float = 0.8
    goal_tolerance: float = 0.12  # m


@dataclass
class SensorRates:
    imu_hz: float = 100.0
    encoder_hz: float = 50.0
    proximity_hz: float = 20.0
    control_hz: float = 50.0
    logger_hz: float = 50.0


@dataclass
class SimConfig:
    dt: float = 0.005             # physics step (200 Hz)
    duration_s: float = 60.0
    seed: int = 42
    # Base measurement noise (std dev) applied even when "healthy".
    imu_accel_noise: float = 0.05
    imu_gyro_noise: float = 0.01
    encoder_noise: float = 0.05
    proximity_noise: float = 0.01


@dataclass
class WorldConfig:
    width: float = 5.0
    height: float = 5.0
    # (x, y, radius) obstacles, positioned so the patrol route skirts them.
    obstacles: list[tuple[float, float, float]] = field(
        default_factory=lambda: [(2.6, 2.2, 0.35), (3.4, 3.6, 0.3)]
    )


@dataclass
class RunConfig:
    robot: RobotConfig = field(default_factory=RobotConfig)
    pid: PIDConfig = field(default_factory=PIDConfig)
    rates: SensorRates = field(default_factory=SensorRates)
    sim: SimConfig = field(default_factory=SimConfig)
    world: WorldConfig = field(default_factory=WorldConfig)
    # Robot start pose (x, y, theta) — well inside the room, not in a corner.
    start_pose: tuple[float, float, float] = (1.0, 1.0, 0.0)
    # Waypoints for a patrol loop, in order (metres). The diagonal legs cross
    # the interior so the proximity sensor and obstacle avoidance actually fire.
    waypoints: list[tuple[float, float]] = field(
        default_factory=lambda: [(4.0, 1.0), (4.0, 4.0), (1.0, 4.0), (1.0, 1.0)]
    )
