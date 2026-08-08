# Sim-to-real: what would change on real hardware

This project runs entirely in a pure-Python simulation so it is reproducible and
cloneable by anyone. This document describes what would actually change to run
the control loop and the lightweight parts of the ML/diagnostic pipeline on real
embedded hardware, and where each component would live.

The architecture was designed with this transition in mind: the in-process
message bus mirrors the ROS2 node/topic model, so the port is an **adapter
swap**, not a rewrite.

## Where each layer runs

| Layer | In sim | On real hardware |
|---|---|---|
| Sensor drivers | `nodes/sensor_nodes.py` reading a simulated plant | Real IMU/encoder/LiDAR drivers publishing on the same topics |
| Message bus | `bus.Bus` (in-process pub/sub) | ROS2 DDS (`rclpy`/`rclcpp`), or micro-ROS on an MCU |
| Control loop | `nodes/controller.py` (Python) | C++ `rclcpp` node, or firmware on an MCU/RTOS |
| Fault injector | `nodes/fault_injector.py` | Removed (faults are real); kept only for HIL testing |
| Anomaly detector | `ml/` (scikit-learn) | Quantized model on the compute module; feature code unchanged |
| LLM Copilot | `copilot/` (FastAPI + Claude) | Runs off-board (fleet backend), not on the robot |
| Dashboard | static HTML / FastAPI | Fleet monitoring UI |

## The bus is the seam

`bus.Bus` exposes `publish(topic, msg)` / `subscribe(topic, cb)` and a
fixed-step `Scheduler`. A `Ros2Bus` implementing the same two methods on top of
`rclpy` publishers/subscribers would let every `Node` subclass — sensors,
controller, fault injector, telemetry logger, anomaly node — run unchanged on
real ROS2. The message dataclasses in `messages.py` map directly to ROS2 `.msg`
definitions (`sensor_msgs/Imu`, `geometry_msgs/Twist`, etc.).

## Control loop: the real constraints

- **Language/runtime.** The PID controller is trivial to port to C++ `rclcpp`
  or to bare-metal firmware. On an MCU it would run under an RTOS (FreeRTOS /
  Zephyr) rather than Linux, for a hard real-time deadline.
- **Timing.** The sim uses a deterministic fixed-step scheduler. On hardware the
  control loop is driven by a timer interrupt at a fixed rate (e.g. 50–100 Hz)
  with a bounded worst-case execution time; sensor callbacks are asynchronous.
- **Actuator interface.** `robot.command(v, omega)` becomes a motor-driver
  command over PWM/CAN, with the same clamp to the actuator's limits.
- **Odometry.** The controller already dead-reckons from wheel encoders; on
  hardware you would fuse the IMU (an EKF) and add re-localization to bound the
  drift the sim deliberately exposes.

## ML layer: latency, memory, footprint

- **Detector choice.** The PCA reconstruction detector is tiny — a scaler, a
  projection matrix, and a threshold — a few KB, microseconds per inference. It
  runs comfortably on an MCU. Isolation Forest is larger (a forest of trees) and
  is better placed on a Linux compute module (Jetson / Raspberry Pi class).
- **Feature parity.** `RollingFeaturizer` and the model-based residuals in
  `derive.py` are plain arithmetic over a fixed-length window — a direct port to
  C with a ring buffer, no library dependency.
- **Quantization.** For an MCU target, the scaler/PCA weights quantize to int8/
  fixed-point with negligible accuracy loss at this model size; the threshold is
  recalibrated on-device against a fresh healthy baseline.
- **Latency budget.** At 50 Hz the detector has a 20 ms window; PCA inference is
  well under 1 ms, leaving headroom for the control loop and sensor I/O.

## LLM Copilot: off-board by design

The Copilot is **not** an on-robot component. Diagnostic report generation is
latency-tolerant (it fires on an anomaly, not every tick) and needs network +
model access. On a real fleet it runs as a backend service (the FastAPI app
here): the robot streams anomaly flags + a telemetry window up, the service
builds the deterministic evidence bundle and calls the model, and the report
lands in the fleet dashboard and the maintenance queue. The offline rule-based
fallback doubles as the on-robot degraded mode when connectivity is lost.

## What the sim intentionally omits

Rigid-body contact dynamics, wheel slip, sensor latency/jitter, clock skew
between nodes, and message-drop under DDS QoS. These matter on hardware and would
be the first additions to a higher-fidelity HIL rig — but none change the
architecture or the interfaces above.
