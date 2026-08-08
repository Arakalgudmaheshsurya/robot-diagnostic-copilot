"""Publishes the robot's true pose — a stand-in for a perfect localisation
source, used only for logging/plotting (never for control)."""

from __future__ import annotations

from ..bus import Bus, Node
from ..config import SensorRates
from ..messages import Pose, Topics
from ..sim import DiffDriveRobot


class GroundTruthNode(Node):
    def __init__(self, bus: Bus, robot: DiffDriveRobot, rates: SensorRates) -> None:
        super().__init__(bus, rates.logger_hz, "ground_truth")
        self.robot = robot

    def update(self, t: float) -> None:
        self.bus.publish(
            Topics.POSE,
            Pose(t=t, x=self.robot.x, y=self.robot.y, theta=self.robot.theta),
        )
