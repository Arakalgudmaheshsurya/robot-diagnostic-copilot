"""Fault injection — the reason the ML layer has something to detect.

Faults are scheduled ahead of time (deterministic) and applied to sensor
readings or actuator dynamics as they become active. Modelled after the failure
modes you actually see on real robots:

    dropout      sensor stops updating (frozen / zeroed samples)
    drift        slow additive bias creeping in (uncalibrated / thermal)
    noise_spike  bursts of large measurement noise (loose connector / EMI)
    actuator_lag motor responds sluggishly (worn gearbox / low battery)

The injector is a shared service rather than a bus node: sensor nodes hand it
their clean reading and get back a possibly-corrupted one. That keeps the fault
model in one auditable place and lets the logger record the ground-truth fault
label alongside the corrupted telemetry (so we can score the detector later).
"""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass
class Fault:
    kind: str          # "dropout" | "drift" | "noise_spike" | "actuator_lag"
    target: str        # "imu" | "encoder" | "proximity" | "actuator"
    t_start: float
    t_end: float
    magnitude: float = 1.0


class FaultInjector:
    def __init__(self, faults: list[Fault] | None = None, seed: int = 0) -> None:
        self.faults = faults or []
        self.rng = random.Random(seed)
        self._t = 0.0

    def update(self, t: float) -> None:
        self._t = t

    def active(self, target: str) -> list[Fault]:
        return [
            f for f in self.faults
            if f.target == target and f.t_start <= self._t < f.t_end
        ]

    def active_label(self) -> str:
        """Human-readable label of what's currently faulting (for logging)."""
        act = [f for f in self.faults if f.t_start <= self._t < f.t_end]
        if not act:
            return "healthy"
        return ";".join(f"{f.target}:{f.kind}" for f in act)

    def is_faulty(self) -> bool:
        return any(f.t_start <= self._t < f.t_end for f in self.faults)

    # --- corruption helpers -------------------------------------------------

    def corrupt_scalar(self, value: float, target: str) -> float:
        for f in self.active(target):
            if f.kind == "dropout":
                value = 0.0
            elif f.kind == "drift":
                # Ramp bias from 0 at t_start to `magnitude` at t_end.
                frac = (self._t - f.t_start) / max(1e-6, f.t_end - f.t_start)
                value += f.magnitude * frac
            elif f.kind == "noise_spike":
                value += self.rng.gauss(0.0, f.magnitude)
        return value

    def corrupt_dropout_only(self, value: float, target: str) -> float:
        for f in self.active(target):
            if f.kind == "dropout":
                return 0.0
        return value

    def actuator_tau_multiplier(self) -> float:
        """How much slower the actuator responds (inflates the lag time-const)."""
        mult = 1.0
        for f in self.active("actuator"):
            if f.kind == "actuator_lag":
                mult *= f.magnitude
        return mult

    def actuator_gain_multiplier(self) -> float:
        """How much of the commanded effort the actuator can still deliver.

        A worn gearbox / low battery both slows the response *and* fails to reach
        the commanded speed. Modelling the gain drop gives a persistent
        command-vs-response residual, not just a transient one.
        """
        gain = 1.0
        for f in self.active("actuator"):
            if f.kind == "actuator_lag":
                gain *= max(0.3, 1.0 - 0.1 * f.magnitude)
        return gain


def default_fault_schedule() -> list[Fault]:
    """A demo timeline: healthy start, then a sequence of distinct faults.

    Spread across a 60 s run so a viewer can watch the anomaly score react to
    each failure mode in turn.
    """
    return [
        Fault("drift", "encoder", t_start=12.0, t_end=22.0, magnitude=4.0),
        Fault("noise_spike", "imu", t_start=28.0, t_end=33.0, magnitude=3.0),
        Fault("dropout", "proximity", t_start=38.0, t_end=43.0, magnitude=1.0),
        Fault("actuator_lag", "actuator", t_start=48.0, t_end=56.0, magnitude=4.0),
    ]
