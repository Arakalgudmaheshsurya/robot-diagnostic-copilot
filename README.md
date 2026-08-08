# Robot Diagnostic Copilot

A simulated mobile robot running a realistic **embedded-style control stack**
(sensor pipeline, closed-loop PID control, fault injection), an **ML anomaly
detection** layer, and an **LLM diagnostic copilot** that turns raw telemetry
into human-readable fault reports with a suggested next action.

The project demonstrates full-stack integration across three disciplines that
portfolio projects rarely combine: **embedded/systems** (control loops, sensor
nodes, fault simulation), **applied ML** (unsupervised anomaly detection with
physics-informed features), and **LLM reasoning** over telemetry.

> The core simulation has **zero third-party dependencies** and runs natively on
> any machine — clone it and run, no ROS2, Docker, or Gazebo required. The
> in-process pub/sub bus deliberately mirrors the ROS2 node/topic model, so the
> design maps cleanly onto real robotics middleware. See
> [docs/sim-to-real.md](docs/sim-to-real.md).

![Anomaly score over time](docs/anomaly_timeline.png)

*The PCA detector's anomaly score (log scale) across a 60 s patrol. Each shaded
band is a different injected fault; every one crosses the detection threshold.*

<p>
<img src="docs/patrol_map.png" width="46%" alt="Patrol map">
&nbsp;
<img src="docs/anomaly_timeline_iforest.png" width="52%" alt="Isolation Forest baseline">
</p>

*Left: the robot's patrol path, coloured by which fault was active. Right: the
Isolation Forest baseline for comparison — it misses the gradual faults that PCA
reconstruction catches.*

## Results

Detector trained **unsupervised on healthy telemetry only**, evaluated against a
labelled fault run (PCA reconstruction detector):

| Metric | Value |
|---|---|
| ROC-AUC | **0.93** |
| F1 | **0.88** |
| Precision / Recall | 0.88 / 0.88 |
| Faults detected | **4 / 4** |

Per-fault detection latency: encoder drift 1.34 s, IMU noise spike 0.0 s,
proximity dropout 0.0 s, actuator degradation 0.34 s.

## Quickstart

```bash
git clone <this-repo> && cd robot-diagnostic-copilot
pip install -e .                 # core sim only — no dependencies

# 1. Run the simulation (embedded control stack + fault injection)
python -m robotcopilot.run --out data/faulty.csv          # labelled faults
python -m robotcopilot.run --healthy --out data/healthy.csv

# 2. ML anomaly detection (needs the ml extras)
pip install -e ".[ml,viz]"
python -m robotcopilot.ml.train --plot docs/anomaly_timeline.png

# 3. LLM diagnostic copilot (runs offline with no API key)
pip install -e ".[copilot]"
python -m robotcopilot.copilot.demo            # diagnose each fault
export ANTHROPIC_API_KEY=sk-...                # optional: real LLM reports
python -m robotcopilot.copilot.demo --llm

# 4. Generate the self-contained HTML dashboard
python -m robotcopilot.dashboard.generate --out docs/dashboard.html
open docs/dashboard.html
```

The Copilot service can also run as an API:

```bash
uvicorn robotcopilot.copilot.service:app --reload
# POST /diagnose  {"window": [<telemetry rows>], "anomaly_score": 8.0}
```

## How it works

```
World (physics) ──> Sensor nodes (IMU / encoders / proximity)
                       │            ▲
                       ▼            │ faults injected
                 Message bus  <── Fault injector
                       │
        ┌──────────────┼───────────────┬──────────────────┐
   Controller     Telemetry logger   Anomaly node      (offline)
   (PID + odom)   (feature rows)     (PCA / IForest)
                                          │ anomaly flag + window
                                          ▼
                                   Evidence builder  (z-scores + residuals)
                                          │
                                   LLM Copilot (Claude)  ──> diagnostic report
```

### 1. Embedded-style control stack (`sim/`, `nodes/`)
A differential-drive robot patrols a room on a PID go-to-goal controller that
**dead-reckons from wheel encoders**. Sensor nodes publish noisy IMU, encoder,
and proximity readings at realistic rates over the bus. A fault injector applies
four failure modes on a schedule: encoder **drift**, IMU **noise spikes**,
proximity **dropout**, and actuator **lag + gain loss**. Because the controller
navigates on encoder odometry, an encoder fault visibly degrades the real path —
faults propagate into behaviour, not just into a plot.

### 2. ML anomaly detection (`ml/`)
A `RollingFeaturizer` builds windowed features (raw channels + rolling mean/std)
used identically offline and online (no train/serve skew). The key move is
**physics-informed residual features**: comparing the controller's command to
the kinematic model's prediction from the encoders exposes gradual drift and
actuator degradation that raw signals hide. Two interchangeable detectors are
provided — **PCA reconstruction** (the shipped model) and **Isolation Forest**
(documented baseline) — trained unsupervised on healthy data with the threshold
set from a high quantile of healthy scores.

### 3. LLM diagnostic Copilot (`copilot/`)
A deterministic evidence builder attributes an anomaly to specific channels
(z-scores vs the healthy baseline) and summarises the model-based residuals —
then Claude reasons over that compact evidence bundle and returns a structured
report (affected subsystem, likely cause, severity, recommended action). This is
the fraud-review Copilot pattern repointed at robot telemetry. A rule-based
**offline fallback** produces the same report shape with no API key, so the
project runs end-to-end for anyone — and doubles as the robot's degraded mode
when connectivity is lost.

### 4. Dashboard (`dashboard/`)
A single self-contained HTML file (inline SVG + CSS, no server, no JS framework)
tying it together: the patrol map coloured by fault, the anomaly-score timeline,
and the Copilot's report cards. See [docs/dashboard.html](docs/dashboard.html).

## Design notes

- **Deterministic** — a run is fully described by its seed + config, so healthy
  training data and labelled fault runs are reproducible and the control loop is
  regression-testable.
- **Train/serve parity** — the same featurizer and residual code run in the
  offline trainer and the live `AnomalyNode`.
- **The bus is the sim-to-real seam** — swap `Bus` for an `rclpy`-backed adapter
  and the node logic runs unchanged on ROS2. See
  [docs/sim-to-real.md](docs/sim-to-real.md).

## Model configuration

The Copilot defaults to `claude-opus-5`. Override with an env var for a
cheaper/faster report:

```bash
export ROBOTCOPILOT_MODEL=claude-haiku-4-5
```

## Development

```bash
pip install -e ".[dev]"
pytest -q          # 13 tests: sim, ML, and copilot
```

## Project layout

```
src/robotcopilot/
  bus.py            in-process pub/sub bus + fixed-step scheduler (ROS2 analog)
  messages.py       typed telemetry payloads + topic names
  config.py         one dataclass describing a full run
  sim/              differential-drive robot + world (raycast proximity)
  nodes/            sensors, PID controller, fault injector, logger, anomaly node
  ml/               rolling featurizer, residual features, detectors, training
  copilot/          evidence builder, LLM report + offline fallback, FastAPI
  dashboard/        self-contained HTML dashboard generator
docs/               plots, sim-to-real writeup, generated dashboard
tests/              pytest suite
```

## License

MIT
