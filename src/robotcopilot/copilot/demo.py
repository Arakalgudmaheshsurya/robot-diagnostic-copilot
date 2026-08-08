"""End-to-end Copilot demo: run a faulty sim, then diagnose each fault window.

    python -m robotcopilot.copilot.demo                 # offline or LLM (auto)
    python -m robotcopilot.copilot.demo --llm           # force the LLM path
    python -m robotcopilot.copilot.demo --json out.json # save reports

Auto-selects the LLM path when an Anthropic API key is present, otherwise uses
the deterministic offline diagnosis — so it always produces output.
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

from ..config import RobotConfig, RunConfig
from ..ml.train import build_baseline
from ..run import build
from .evidence import build_evidence
from .report import generate_report

WINDOW = 50


def main() -> None:
    ap = argparse.ArgumentParser(description="Diagnose each injected fault window.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model-path", default="models/detector.joblib")
    ap.add_argument("--llm", action="store_true", help="force the LLM path")
    ap.add_argument("--offline", action="store_true", help="force the offline path")
    ap.add_argument("--json", default=None, help="write all reports to this JSON file")
    args = ap.parse_args()

    use_llm = True if args.llm else (False if args.offline else None)

    print(f"Running faulty sim (seed {args.seed}) with live detector ...")
    cfg = RunConfig()
    cfg.sim.seed = args.seed
    sched, logger = build(cfg, healthy=False, model_path=args.model_path)
    sched.run(cfg.sim.duration_s)
    df = pd.DataFrame(logger.rows)

    print("Building healthy baseline ...")
    baseline = build_baseline([1, 2, 3])

    out = []
    for label in ["encoder:drift", "imu:noise_spike",
                  "proximity:dropout", "actuator:actuator_lag"]:
        seg = df[df.fault_label == label]
        if seg.empty:
            continue
        peak = seg["anomaly_score"].astype(float).idxmax()
        window = df.iloc[max(0, peak - WINDOW + 1):peak + 1].to_dict("records")
        score = float(df.loc[peak, "anomaly_score"])
        evidence = build_evidence(window, baseline, RobotConfig(), anomaly_score=score)
        report = generate_report(evidence, use_llm=use_llm)

        print(f"\n{'='*70}\nInjected fault: {label}   (anomaly score {score:.2f})")
        print(f"  [{report.source}] {report.severity.upper()} / "
              f"confidence {report.confidence}")
        print(f"  Subsystem : {report.affected_subsystem}")
        print(f"  Summary   : {report.summary}")
        print(f"  Cause     : {report.likely_fault}")
        print(f"  Action    : {report.recommended_action}")
        out.append({"injected_fault": label, "anomaly_score": score,
                    "evidence": evidence.to_dict(), "report": report.to_dict()})

    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nWrote {len(out)} reports -> {args.json}")


if __name__ == "__main__":
    main()
