"""Wire the whole stack together and run a simulation.

    python -m robotcopilot.run --out telemetry.csv                 # with faults
    python -m robotcopilot.run --healthy --out healthy.csv         # clean run
    python -m robotcopilot.run --duration 30 --seed 7 --out r.csv

A run is deterministic in (seed, config), so `--healthy` produces reproducible
training data and the default produces a labelled fault timeline for scoring.
"""

from __future__ import annotations

import argparse

from .bus import Bus, Scheduler
from .config import RunConfig
from .messages import Topics, Twist
from .nodes.controller import ControllerNode
from .nodes.fault_injector import FaultInjector, default_fault_schedule
from .nodes.ground_truth import GroundTruthNode
from .nodes.sensor_nodes import EncoderNode, ImuNode, ProximityNode
from .nodes.telemetry_logger import TelemetryLogger
from .sim import DiffDriveRobot, Obstacle, World


def build(cfg: RunConfig, healthy: bool,
          model_path: str | None = None) -> tuple[Scheduler, TelemetryLogger]:
    bus = Bus()
    sched = Scheduler(cfg.sim.dt)

    world = World(
        width=cfg.world.width,
        height=cfg.world.height,
        obstacles=[Obstacle(x, y, r) for (x, y, r) in cfg.world.obstacles],
    )
    sx, sy, stheta = cfg.start_pose
    robot = DiffDriveRobot(cfg.robot, x=sx, y=sy, theta=stheta)
    faults = FaultInjector(
        faults=[] if healthy else default_fault_schedule(),
        seed=cfg.sim.seed,
    )
    base_tau = robot.actuator_tau

    # Latest command from the controller, applied to the plant each physics tick.
    latest = Twist(t=0.0)

    def on_cmd(msg: Twist) -> None:
        nonlocal latest
        latest = msg

    bus.subscribe(Topics.CMD_VEL, on_cmd)

    def physics(t: float) -> None:
        faults.update(t)
        robot.actuator_tau = base_tau * faults.actuator_tau_multiplier()
        gain = faults.actuator_gain_multiplier()
        robot.command(latest.v * gain, latest.omega * gain)
        robot.step(cfg.sim.dt)
        # Keep the robot inside the room (walls stop it rather than letting it
        # drive through them — there is no rigid-body collision solver).
        margin = 0.1
        robot.x = min(max(robot.x, margin), cfg.world.width - margin)
        robot.y = min(max(robot.y, margin), cfg.world.height - margin)

    sched.add_pre_step(physics)

    # Sensor + ground-truth nodes.
    sched.add_node(ImuNode(bus, robot, faults, cfg.rates, cfg.sim))
    sched.add_node(EncoderNode(bus, robot, faults, cfg.rates, cfg.sim))
    sched.add_node(ProximityNode(bus, robot, world, faults, cfg.rates, cfg.sim))
    sched.add_node(GroundTruthNode(bus, robot, cfg.rates))

    # Control loop.
    controller = ControllerNode(bus, cfg.pid, cfg.robot, cfg.rates, cfg.waypoints,
                                start_pose=cfg.start_pose)
    sched.add_node(controller)

    # Optional live anomaly detector (needs the ml extras + a trained model).
    # Added before the logger so the logger captures this tick's score.
    if model_path:
        from .ml.detector import AnomalyDetector
        from .nodes.anomaly_node import AnomalyNode
        detector = AnomalyDetector.load(model_path)
        sched.add_node(AnomalyNode(bus, detector, cfg.robot, cfg.rates))

    # Logging (added last so it captures the freshest messages each tick).
    logger = TelemetryLogger(bus, faults, controller, cfg.rates)
    sched.add_node(logger)

    return sched, logger


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the robot diagnostic-copilot simulation.")
    ap.add_argument("--out", default="telemetry.csv", help="output CSV path")
    ap.add_argument("--duration", type=float, default=None, help="seconds to simulate")
    ap.add_argument("--seed", type=int, default=None, help="RNG seed")
    ap.add_argument("--healthy", action="store_true", help="run with no injected faults")
    ap.add_argument("--model", default=None,
                    help="path to a trained detector; attaches the live anomaly node")
    args = ap.parse_args()

    cfg = RunConfig()
    if args.duration is not None:
        cfg.sim.duration_s = args.duration
    if args.seed is not None:
        cfg.sim.seed = args.seed

    sched, logger = build(cfg, healthy=args.healthy, model_path=args.model)
    sched.run(cfg.sim.duration_s)
    logger.write_csv(args.out)

    n = len(logger.rows)
    faulty = sum(r["is_faulty"] for r in logger.rows)
    mode = "healthy" if args.healthy else "with faults"
    print(f"Ran {cfg.sim.duration_s:.0f}s ({mode}), seed={cfg.sim.seed}: "
          f"{n} telemetry rows -> {args.out}  ({faulty} rows labelled faulty)")


if __name__ == "__main__":
    main()
