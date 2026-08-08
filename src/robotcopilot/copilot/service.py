"""FastAPI service bridging telemetry -> evidence -> diagnostic report.

    uvicorn robotcopilot.copilot.service:app --reload

Endpoints:
    GET  /health              liveness + whether the LLM path is active
    POST /diagnose            {window: [telemetry rows], anomaly_score?} -> report

The service loads the healthy baseline (models/baseline.json) once at startup.
It works with or without an Anthropic API key — without one it returns the
deterministic offline diagnosis.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ..config import RobotConfig
from .evidence import build_evidence
from .report import DEFAULT_MODEL, _llm_available, generate_report

BASELINE_PATH = os.environ.get("ROBOTCOPILOT_BASELINE", "models/baseline.json")

app = FastAPI(title="Robot Diagnostic Copilot", version="0.1.0")
_state: dict[str, Any] = {"baseline": None}


def _load_baseline() -> dict:
    if _state["baseline"] is None:
        path = Path(BASELINE_PATH)
        if not path.exists():
            raise HTTPException(
                status_code=503,
                detail=f"baseline not found at {path}; run "
                       f"`python -m robotcopilot.ml.train` first",
            )
        _state["baseline"] = json.loads(path.read_text())
    return _state["baseline"]


class DiagnoseRequest(BaseModel):
    window: list[dict] = Field(..., description="Telemetry rows, most recent last")
    anomaly_score: float | None = Field(None, description="Optional detector score")
    use_llm: bool | None = Field(None, description="Force LLM (true) / offline (false)")


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "llm_active": _llm_available(),
        "model": DEFAULT_MODEL,
        "baseline_loaded": _state["baseline"] is not None,
    }


@app.post("/diagnose")
def diagnose(req: DiagnoseRequest) -> dict:
    if not req.window:
        raise HTTPException(status_code=422, detail="window must be non-empty")
    baseline = _load_baseline()
    evidence = build_evidence(
        req.window, baseline, robot_cfg=RobotConfig(),
        anomaly_score=req.anomaly_score,
    )
    report = generate_report(evidence, use_llm=req.use_llm)
    return {"evidence": evidence.to_dict(), "report": report.to_dict()}
