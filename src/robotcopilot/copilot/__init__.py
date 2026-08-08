"""LLM diagnostic Copilot: turns anomaly flags + telemetry into a readable report.

Mirrors the fraud-review Copilot pattern (evidence bundle -> LLM -> structured
report), repointed at robot telemetry.
"""

from .evidence import Evidence, build_evidence
from .report import DiagnosticReport, generate_report

__all__ = ["DiagnosticReport", "Evidence", "build_evidence", "generate_report"]
