"""robotcopilot — simulated mobile robot with an embedded-style control stack,
ML anomaly detection, and an LLM diagnostic copilot.

The package is organised in layers that mirror a real robotics stack:

    sim/     physics + world (the "plant")
    nodes/   embedded-style nodes (sensors, PID control, fault injection, logging)
    bus      an in-process pub/sub bus that mirrors the ROS2 node/topic model
    messages typed telemetry payloads flowing over the bus

Swapping `bus` for an rclpy-backed adapter turns this into a ROS2 system; the
node logic stays unchanged. See docs/sim-to-real.md.
"""

__version__ = "0.1.0"
