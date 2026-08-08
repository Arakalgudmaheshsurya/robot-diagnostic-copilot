"""Sensor nodes: publish noisy, possibly-faulty measurements of the robot.

Each reads ground truth from the sim, adds baseline measurement noise, lets the
fault injector optionally corrupt it, then publishes a typed message — the way
firmware would sample an ADC and push a CAN frame.
"""

from __future__ import annotations

import random

from ..bus import Bus, Node
from ..config import SensorRates, SimConfig
from ..messages import EncoderData, ImuData, ProximityData, Topics
from ..sim import DiffDriveRobot, World
from .fault_injector import FaultInjector


class ImuNode(Node):
    def __init__(self, bus: Bus, robot: DiffDriveRobot, faults: FaultInjector,
                 rates: SensorRates, sim: SimConfig) -> None:
        super().__init__(bus, rates.imu_hz, "imu")
        self.robot = robot
        self.faults = faults
        self.sim = sim
        self.rng = random.Random(sim.seed + 1)

    def update(self, t: float) -> None:
        ax = self.robot.accel_x + self.rng.gauss(0.0, self.sim.imu_accel_noise)
        ay = self.rng.gauss(0.0, self.sim.imu_accel_noise)
        gz = self.robot.gyro_z + self.rng.gauss(0.0, self.sim.imu_gyro_noise)
        ax = self.faults.corrupt_scalar(ax, "imu")
        gz = self.faults.corrupt_scalar(gz, "imu")
        self.bus.publish(Topics.IMU, ImuData(t=t, accel_x=ax, accel_y=ay, gyro_z=gz))


class EncoderNode(Node):
    def __init__(self, bus: Bus, robot: DiffDriveRobot, faults: FaultInjector,
                 rates: SensorRates, sim: SimConfig) -> None:
        super().__init__(bus, rates.encoder_hz, "encoders")
        self.robot = robot
        self.faults = faults
        self.sim = sim
        self.rng = random.Random(sim.seed + 2)

    def update(self, t: float) -> None:
        left, right = self.robot.wheel_speeds()
        left += self.rng.gauss(0.0, self.sim.encoder_noise)
        right += self.rng.gauss(0.0, self.sim.encoder_noise)
        left = self.faults.corrupt_scalar(left, "encoder")
        right = self.faults.corrupt_scalar(right, "encoder")
        self.bus.publish(Topics.ENCODERS, EncoderData(t=t, left_rad_s=left, right_rad_s=right))


class ProximityNode(Node):
    # Three forward beams: left, centre, right.
    BEAM_ANGLES = (0.4, 0.0, -0.4)

    def __init__(self, bus: Bus, robot: DiffDriveRobot, world: World,
                 faults: FaultInjector, rates: SensorRates, sim: SimConfig) -> None:
        super().__init__(bus, rates.proximity_hz, "proximity")
        self.robot = robot
        self.world = world
        self.faults = faults
        self.sim = sim
        self.rng = random.Random(sim.seed + 3)

    def update(self, t: float) -> None:
        ranges = []
        for beam in self.BEAM_ANGLES:
            d = self.world.raycast(self.robot.x, self.robot.y, self.robot.theta + beam)
            d += self.rng.gauss(0.0, self.sim.proximity_noise)
            d = self.faults.corrupt_dropout_only(max(0.0, d), "proximity")
            ranges.append(d)
        self.bus.publish(Topics.PROXIMITY, ProximityData(t=t, ranges=ranges))
