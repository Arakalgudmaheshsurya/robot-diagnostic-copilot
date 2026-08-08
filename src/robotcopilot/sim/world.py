"""A 2D world: bounding walls plus circular obstacles, with ray casting for
the proximity sensor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class Obstacle:
    x: float
    y: float
    radius: float


class World:
    """Rectangular room [0,w] x [0,h] with circular obstacles."""

    def __init__(
        self,
        width: float = 4.0,
        height: float = 4.0,
        obstacles: list[Obstacle] | None = None,
    ) -> None:
        self.width = width
        self.height = height
        self.obstacles = obstacles if obstacles is not None else [
            Obstacle(1.2, 1.0, 0.25),
            Obstacle(2.6, 1.6, 0.3),
        ]

    def raycast(self, x: float, y: float, theta: float, max_range: float = 3.0) -> float:
        """Distance from (x, y) along heading theta to the nearest surface.

        Returns `max_range` if nothing is hit within range. Uses a coarse
        march + refinement — cheap and plenty accurate for a proximity beam.
        """
        step = 0.02
        dx = math.cos(theta) * step
        dy = math.sin(theta) * step
        dist = 0.0
        px, py = x, y
        while dist < max_range:
            px += dx
            py += dy
            dist += step
            if px <= 0.0 or px >= self.width or py <= 0.0 or py >= self.height:
                return dist
            for ob in self.obstacles:
                if (px - ob.x) ** 2 + (py - ob.y) ** 2 <= ob.radius ** 2:
                    return dist
        return max_range
