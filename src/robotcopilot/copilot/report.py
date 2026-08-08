"""Generate a natural-language diagnostic report from an evidence bundle.

Two backends:

  * LLM (Anthropic Claude) — reasons over the evidence and writes a report.
  * Offline rule-based fallback — deterministic template that maps the evidence
    to a diagnosis without any API call.

The fallback means the whole project runs end-to-end with no API key (important
for anyone cloning the repo), while the LLM path shows the real Copilot pattern.
Selection is automatic: use the LLM when the SDK is installed and credentials
resolve, otherwise fall back — unless a mode is forced.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from typing import Any

from .evidence import CHANNEL_MEANING, Evidence

# Default per the current Anthropic guidance; override with ROBOTCOPILOT_MODEL
# (e.g. claude-sonnet-5 or claude-haiku-4-5 for a cheaper/faster report).
DEFAULT_MODEL = os.environ.get("ROBOTCOPILOT_MODEL", "claude-opus-5")

SEVERITIES = ["low", "medium", "high", "critical"]

REPORT_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string",
                    "description": "One or two sentences: what is happening."},
        "affected_subsystem": {
            "type": "string",
            "enum": ["imu", "wheel_encoders", "proximity_sensor", "actuator",
                     "control_loop", "unknown"],
        },
        "likely_fault": {"type": "string",
                         "description": "The most probable root cause."},
        "severity": {"type": "string", "enum": SEVERITIES},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
        "recommended_action": {"type": "string"},
        "reasoning": {"type": "string",
                      "description": "Which evidence drove the conclusion."},
    },
    "required": ["summary", "affected_subsystem", "likely_fault", "severity",
                 "confidence", "recommended_action", "reasoning"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = (
    "You are a diagnostics copilot for a mobile robot. You receive a compact "
    "evidence bundle derived from the robot's telemetry: an anomaly score, the "
    "channels that deviated most from their healthy baseline (as z-scores), and "
    "model-based residuals comparing commanded motion to measured motion. "
    "Reason over this evidence and produce a concise engineering diagnostic. "
    "Be specific about the likely failing subsystem and a concrete next action. "
    "Do not invent signals that are not in the evidence. Keep it factual."
)


@dataclass
class DiagnosticReport:
    summary: str
    affected_subsystem: str
    likely_fault: str
    severity: str
    confidence: str
    recommended_action: str
    reasoning: str
    source: str = "llm"  # "llm" | "offline"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def generate_report(evidence: Evidence, use_llm: bool | None = None,
                    model: str | None = None) -> DiagnosticReport:
    """Generate a report. `use_llm=None` auto-selects; True/False forces a mode."""
    if use_llm is None:
        use_llm = _llm_available()
    if use_llm:
        try:
            return _generate_llm(evidence, model or DEFAULT_MODEL)
        except Exception as e:  # fall back rather than fail the request
            report = _generate_offline(evidence)
            report.reasoning += f" [LLM unavailable, used offline fallback: {e}]"
            return report
    return _generate_offline(evidence)


def _llm_available() -> bool:
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False
    # A key or an `ant auth login` profile both count; assume the SDK resolves it
    # if any credential env var is set. (The SDK also reads on-disk profiles.)
    return bool(
        os.environ.get("ANTHROPIC_API_KEY")
        or os.environ.get("ANTHROPIC_AUTH_TOKEN")
    )


def _generate_llm(evidence: Evidence, model: str) -> DiagnosticReport:
    import anthropic

    client = anthropic.Anthropic()
    user_content = (
        "Telemetry evidence bundle (JSON):\n"
        + json.dumps(evidence.to_dict(), indent=2)
        + "\n\nChannel meanings:\n"
        + json.dumps(CHANNEL_MEANING, indent=2)
        + "\n\nProduce the diagnostic report."
    )
    resp = client.messages.create(
        model=model,
        max_tokens=3000,
        system=SYSTEM_PROMPT,
        output_config={"format": {"type": "json_schema", "schema": REPORT_SCHEMA},
                       "effort": "low"},
        messages=[{"role": "user", "content": user_content}],
    )
    if resp.stop_reason == "refusal":
        raise RuntimeError("model declined the request")
    text = next((b.text for b in resp.content if b.type == "text"), None)
    if not text:
        raise RuntimeError("no text in model response")
    data = json.loads(text)
    return DiagnosticReport(source="llm", **data)


# --- offline rule-based fallback -------------------------------------------

def _generate_offline(evidence: Evidence) -> DiagnosticReport:
    """Deterministic diagnosis from the same evidence the LLM would see."""
    top = evidence.top_deviations
    res = evidence.residual_summary
    top_channels = {d.channel for d in top[:3]}
    max_z = max((abs(d.z_score) for d in top), default=0.0)

    subsystem, fault, action = "unknown", "Unclassified anomaly", (
        "Inspect the top deviating channels and recent commands.")

    if evidence.proximity_dropout_ratio >= 0.5:
        subsystem = "proximity_sensor"
        fault = "Proximity sensor dropout — one or more range beams reading zero."
        action = "Check the range-finder wiring/connector and power; verify it is not a real obstacle."
    elif abs(res["resid_gyro"]) >= 1.0 or any(c in top_channels for c in ("gyro_z", "accel_x")):
        subsystem = "imu"
        fault = "IMU disturbance — inertial readings diverging from encoder-derived motion (noise/EMI)."
        action = "Inspect IMU mounting and shielding; check for loose connectors or nearby EMI sources."
    elif res["resid_v"] <= -0.03:
        subsystem = "actuator"
        fault = "Actuator underperformance — measured wheel speed persistently below command."
        action = "Check battery voltage and drivetrain; motor may be worn or current-limited."
    elif abs(res["resid_v"]) >= 0.05 or any(c in top_channels for c in ("enc_left", "enc_right")):
        subsystem = "wheel_encoders"
        fault = "Encoder drift — wheel-speed readings inconsistent with commanded motion."
        action = "Recalibrate wheel encoders; inspect encoder discs for slippage or debris."

    if max_z >= 8 or evidence.proximity_dropout_ratio >= 0.5:
        severity = "high"
    elif max_z >= 4:
        severity = "medium"
    else:
        severity = "low"
    confidence = "high" if max_z >= 6 else "medium" if max_z >= 3 else "low"

    dev_str = ", ".join(
        f"{d.channel} (z={d.z_score:+.1f}, {d.direction})" for d in top[:3]
    )
    return DiagnosticReport(
        summary=(f"Anomaly at t={evidence.t}s"
                 + (f" (score {evidence.anomaly_score})" if evidence.anomaly_score is not None else "")
                 + f": {fault}"),
        affected_subsystem=subsystem,
        likely_fault=fault,
        severity=severity,
        confidence=confidence,
        recommended_action=action,
        reasoning=(f"Largest baseline deviations: {dev_str}. "
                   f"Residuals: resid_v={res['resid_v']}, resid_omega={res['resid_omega']}, "
                   f"resid_gyro={res['resid_gyro']}."),
        source="offline",
    )
