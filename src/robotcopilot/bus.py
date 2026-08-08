"""A tiny in-process publish/subscribe bus + a fixed-step scheduler.

This is the ROS2 analog. Nodes publish typed messages on string topics and
subscribe with callbacks — exactly the mental model of `rclpy`/`rclcpp`, minus
the network transport. The scheduler ticks the world forward in fixed `dt`
steps and runs each node at its configured rate.

Why in-process instead of ROS2? It runs natively on any machine (macOS
included) with zero setup, which is what makes the project cloneable-and-runnable
for anyone reviewing it. The seam is deliberate: a `Ros2Bus` implementing the
same `publish`/`subscribe` surface would let the node logic run unchanged on top
of real ROS2. See docs/sim-to-real.md.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable

Message = object
Callback = Callable[[Message], None]


class Bus:
    """Synchronous in-process pub/sub. Delivery is immediate and ordered."""

    def __init__(self) -> None:
        self._subs: dict[str, list[Callback]] = defaultdict(list)
        self._published_count: dict[str, int] = defaultdict(int)

    def subscribe(self, topic: str, callback: Callback) -> None:
        self._subs[topic].append(callback)

    def publish(self, topic: str, message: Message) -> None:
        self._published_count[topic] += 1
        for cb in self._subs[topic]:
            cb(message)

    def stats(self) -> dict[str, int]:
        return dict(self._published_count)


class Node:
    """Base class for anything that runs on the bus at a fixed rate.

    Subclasses implement `update(t)` and are invoked by the scheduler every
    `1 / rate_hz` seconds of simulated time.
    """

    def __init__(self, bus: Bus, rate_hz: float, name: str) -> None:
        self.bus = bus
        self.name = name
        self.period = 1.0 / rate_hz
        self._next_due = 0.0

    def due(self, t: float) -> bool:
        if t + 1e-9 >= self._next_due:
            self._next_due += self.period
            return True
        return False

    def update(self, t: float) -> None:  # pragma: no cover - abstract
        raise NotImplementedError


class Scheduler:
    """Fixed-step, single-threaded scheduler.

    Deterministic by construction: same seed + same config => identical run,
    which is exactly what you want for generating reproducible training data
    and for regression-testing the control loop.
    """

    def __init__(self, dt: float) -> None:
        self.dt = dt
        self.nodes: list[Node] = []
        self._pre_step: list[Callable[[float], None]] = []

    def add_node(self, node: Node) -> Node:
        self.nodes.append(node)
        return node

    def add_pre_step(self, fn: Callable[[float], None]) -> None:
        """Register a callback run once per tick before nodes (e.g. physics)."""
        self._pre_step.append(fn)

    def run(self, duration_s: float) -> None:
        steps = int(round(duration_s / self.dt))
        t = 0.0
        for _ in range(steps):
            for fn in self._pre_step:
                fn(t)
            for node in self.nodes:
                if node.due(t):
                    node.update(t)
            t += self.dt
