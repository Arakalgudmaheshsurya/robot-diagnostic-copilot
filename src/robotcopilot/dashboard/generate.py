"""Generate a single self-contained HTML dashboard from a simulation run.

    python -m robotcopilot.dashboard.generate --out docs/dashboard.html

No server, no JS framework, no external assets — everything (SVG plots + report
cards + styles) is inlined into one file you can open directly in a browser or
commit as a portfolio artifact. It ties the whole stack together: the robot's
patrol path (coloured by injected fault), the live anomaly score over time, and
the Copilot's diagnostic report for each fault.
"""

from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path

import pandas as pd

from ..config import RobotConfig, RunConfig
from ..copilot.evidence import build_evidence
from ..copilot.report import generate_report
from ..ml.train import build_baseline
from ..run import build

FAULT_COLORS = {
    "encoder": "#f59e0b",
    "imu": "#ef4444",
    "proximity": "#3b82f6",
    "actuator": "#ec4899",
}
HEALTHY_COLOR = "#64748b"
SCORE_COLOR = "#22d3ee"
THRESH_COLOR = "#f43f5e"


def _fault_family(label: str) -> str:
    return label.split(":")[0] if label != "healthy" else "healthy"


def _segments(df: pd.DataFrame):
    """Yield (family, sub-DataFrame) for each contiguous fault_label run."""
    fam = df["fault_label"].map(_fault_family).to_numpy()
    start = 0
    for i in range(1, len(fam) + 1):
        if i == len(fam) or fam[i] != fam[start]:
            yield fam[start], df.iloc[start:i]
            start = i


def svg_map(df: pd.DataFrame, cfg: RunConfig) -> str:
    W = H = 440
    pad = 20
    sx = (W - 2 * pad) / cfg.world.width
    sy = (H - 2 * pad) / cfg.world.height

    def px(x): return pad + x * sx
    def py(y): return H - pad - y * sy  # flip y

    parts = [f'<svg viewBox="0 0 {W} {H}" width="100%" preserveAspectRatio="xMidYMid meet" '
             'role="img" aria-label="Robot patrol map">']
    parts.append(f'<rect x="{pad}" y="{pad}" width="{W-2*pad}" height="{H-2*pad}" '
                 'fill="#0b1220" stroke="#334155" stroke-width="1.5" rx="4"/>')
    # obstacles
    for ox, oy, r in cfg.world.obstacles:
        parts.append(f'<circle cx="{px(ox):.1f}" cy="{py(oy):.1f}" r="{r*sx:.1f}" '
                     'fill="#1e293b" stroke="#475569" stroke-width="1"/>')
    # waypoints
    for wx, wy in cfg.waypoints:
        parts.append(f'<circle cx="{px(wx):.1f}" cy="{py(wy):.1f}" r="3.5" '
                     'fill="none" stroke="#64748b" stroke-dasharray="2,2"/>')
    # path, coloured per fault segment
    for fam, seg in _segments(df):
        color = FAULT_COLORS.get(fam, HEALTHY_COLOR)
        pts = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in zip(seg["gt_x"], seg["gt_y"]))
        width = 1.4 if fam == "healthy" else 3.0
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{color}" '
                     f'stroke-width="{width}" stroke-linejoin="round" '
                     f'opacity="{0.6 if fam=="healthy" else 0.95}"/>')
    # start marker
    sxp, syp = px(df["gt_x"].iloc[0]), py(df["gt_y"].iloc[0])
    parts.append(f'<circle cx="{sxp:.1f}" cy="{syp:.1f}" r="5" fill="#22c55e"/>')
    parts.append(f'<text x="{sxp+8:.1f}" y="{syp-8:.1f}" fill="#94a3b8" font-size="11">start</text>')
    parts.append("</svg>")
    return "".join(parts)


def svg_timeline(df: pd.DataFrame, threshold: float | None) -> str:
    W, H = 900, 260
    lpad, rpad, tpad, bpad = 44, 16, 16, 30
    t = df["t"].to_numpy()
    scores = pd.to_numeric(df["anomaly_score"], errors="coerce").fillna(0).clip(lower=1e-2).to_numpy()
    tmax = float(t.max())
    ymin, ymax = -2.0, math.log10(max(scores.max(), 10))  # log scale

    def px(tt): return lpad + (tt / tmax) * (W - lpad - rpad)
    def py(v): return tpad + (1 - (math.log10(v) - ymin) / (ymax - ymin)) * (H - tpad - bpad)

    parts = [f'<svg viewBox="0 0 {W} {H}" width="100%" preserveAspectRatio="xMidYMid meet" '
             'role="img" aria-label="Anomaly score over time">']
    parts.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="#0b1220" rx="4"/>')
    # gridlines / y ticks at powers of 10
    for exp in range(-1, int(ymax) + 1):
        yv = 10.0 ** exp
        yy = py(yv)
        parts.append(f'<line x1="{lpad}" y1="{yy:.1f}" x2="{W-rpad}" y2="{yy:.1f}" '
                     'stroke="#1e293b" stroke-width="1"/>')
        parts.append(f'<text x="{lpad-6}" y="{yy+3:.1f}" fill="#64748b" font-size="10" '
                     f'text-anchor="end">{yv:g}</text>')
    # shaded fault windows + labels
    for fam, seg in _segments(df):
        if fam == "healthy":
            continue
        x0, x1 = px(seg["t"].iloc[0]), px(seg["t"].iloc[-1])
        color = FAULT_COLORS.get(fam, HEALTHY_COLOR)
        parts.append(f'<rect x="{x0:.1f}" y="{tpad}" width="{x1-x0:.1f}" '
                     f'height="{H-tpad-bpad}" fill="{color}" opacity="0.14"/>')
        parts.append(f'<text x="{(x0+x1)/2:.1f}" y="{tpad+12}" fill="{color}" '
                     f'font-size="10" text-anchor="middle">{fam}</text>')
    # threshold
    if threshold:
        yy = py(max(threshold, 1e-2))
        parts.append(f'<line x1="{lpad}" y1="{yy:.1f}" x2="{W-rpad}" y2="{yy:.1f}" '
                     f'stroke="{THRESH_COLOR}" stroke-width="1.4" stroke-dasharray="5,3"/>')
        parts.append(f'<text x="{W-rpad}" y="{yy-4:.1f}" fill="{THRESH_COLOR}" '
                     'font-size="10" text-anchor="end">threshold</text>')
    # score polyline
    pts = " ".join(f"{px(tt):.1f},{py(v):.1f}" for tt, v in zip(t, scores))
    parts.append(f'<polyline points="{pts}" fill="none" stroke="{SCORE_COLOR}" stroke-width="1.3"/>')
    # x ticks
    for tick in range(0, int(tmax) + 1, 10):
        xx = px(tick)
        parts.append(f'<text x="{xx:.1f}" y="{H-8}" fill="#64748b" font-size="10" '
                     f'text-anchor="middle">{tick}s</text>')
    parts.append("</svg>")
    return "".join(parts)


def report_card(item: dict) -> str:
    rep = item["report"]
    fam = _fault_family(item["injected_fault"])
    color = FAULT_COLORS.get(fam, HEALTHY_COLOR)
    sev = rep["severity"].upper()
    e = html.escape
    return f"""
    <div class="card" style="border-left:4px solid {color}">
      <div class="card-head">
        <span class="chip" style="background:{color}22;color:{color}">{e(item['injected_fault'])}</span>
        <span class="sev sev-{rep['severity']}">{sev}</span>
        <span class="src">{e(rep['source'])}</span>
      </div>
      <h3>{e(rep['affected_subsystem'].replace('_',' '))}</h3>
      <p class="summary">{e(rep['summary'])}</p>
      <p class="meta"><b>Likely cause:</b> {e(rep['likely_fault'])}</p>
      <p class="meta"><b>Recommended action:</b> {e(rep['recommended_action'])}</p>
      <p class="meta reason"><b>Evidence:</b> {e(rep['reasoning'])}</p>
      <p class="meta"><b>Anomaly score:</b> {item['anomaly_score']:.2f} &middot;
         <b>confidence:</b> {e(rep['confidence'])}</p>
    </div>"""


def build_dashboard(out_path: str, seed: int = 42,
                    model_path: str = "models/detector.joblib",
                    use_llm: bool | None = False) -> str:
    cfg = RunConfig()
    cfg.sim.seed = seed
    has_model = Path(model_path).exists()
    sched, logger = build(cfg, healthy=False, model_path=model_path if has_model else None)
    sched.run(cfg.sim.duration_s)
    df = pd.DataFrame(logger.rows)

    metrics = {}
    mp = Path("models/metrics.json")
    if mp.exists():
        metrics = json.loads(mp.read_text())
    threshold = metrics.get("threshold")

    baseline = build_baseline([1, 2, 3])
    reports = []
    for label in ["encoder:drift", "imu:noise_spike", "proximity:dropout",
                  "actuator:actuator_lag"]:
        seg = df[df.fault_label == label]
        if seg.empty:
            continue
        peak = pd.to_numeric(seg["anomaly_score"], errors="coerce").idxmax()
        if pd.isna(peak):
            peak = seg.index[len(seg) // 2]
        window = df.iloc[max(0, peak - 49):peak + 1].to_dict("records")
        score = pd.to_numeric(df.loc[peak, "anomaly_score"], errors="coerce")
        score = float(score) if not pd.isna(score) else 0.0
        ev = build_evidence(window, baseline, RobotConfig(), anomaly_score=score)
        rep = generate_report(ev, use_llm=use_llm)
        reports.append({"injected_fault": label, "anomaly_score": score,
                        "report": rep.to_dict()})

    def metric(v, fmt="{:.3f}"):
        return fmt.format(v) if isinstance(v, (int, float)) else "n/a"

    stat_tiles = "".join(f"""
      <div class="tile"><div class="tile-v">{v}</div><div class="tile-l">{k}</div></div>"""
        for k, v in [
            ("F1", metric(metrics.get("f1"))),
            ("ROC-AUC", metric(metrics.get("roc_auc"))),
            ("precision", metric(metrics.get("precision"))),
            ("recall", metric(metrics.get("recall"))),
            ("detector", metrics.get("method", "n/a")),
        ])

    cards = "".join(report_card(r) for r in reports)
    page = _PAGE.format(
        stat_tiles=stat_tiles,
        map_svg=svg_map(df, cfg),
        timeline_svg=svg_timeline(df, threshold),
        cards=cards,
        n_faults=len(reports),
    )
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(page)
    return out_path


_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Robot Diagnostic Copilot — Dashboard</title>
<style>
  :root {{ color-scheme: dark; }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
         background:#060911; color:#e2e8f0; line-height:1.5; }}
  .wrap {{ max-width: 1100px; margin: 0 auto; padding: 28px 20px 64px; }}
  header h1 {{ margin:0 0 4px; font-size: 1.5rem; }}
  header p {{ margin:0 0 20px; color:#94a3b8; }}
  .tiles {{ display:flex; flex-wrap:wrap; gap:12px; margin-bottom:24px; }}
  .tile {{ background:#0f1729; border:1px solid #1e293b; border-radius:10px; padding:12px 18px; min-width:110px; }}
  .tile-v {{ font-size:1.5rem; font-weight:700; color:#38bdf8; }}
  .tile-l {{ font-size:.75rem; color:#94a3b8; text-transform:uppercase; letter-spacing:.05em; }}
  .grid {{ display:grid; grid-template-columns: 1fr 1.4fr; gap:20px; align-items:start; }}
  @media (max-width: 820px) {{ .grid {{ grid-template-columns: 1fr; }} }}
  .panel {{ background:#0f1729; border:1px solid #1e293b; border-radius:12px; padding:16px; }}
  .panel h2 {{ margin:0 0 12px; font-size:1rem; color:#cbd5e1; font-weight:600; }}
  .legend {{ display:flex; flex-wrap:wrap; gap:14px; margin-top:10px; font-size:.8rem; color:#94a3b8; }}
  .legend span::before {{ content:""; display:inline-block; width:11px; height:11px; border-radius:2px;
         margin-right:5px; vertical-align:middle; background:var(--c); }}
  .cards {{ margin-top:24px; display:grid; grid-template-columns: repeat(auto-fill, minmax(320px,1fr)); gap:16px; }}
  .card {{ background:#0f1729; border:1px solid #1e293b; border-radius:12px; padding:16px; }}
  .card-head {{ display:flex; align-items:center; gap:8px; margin-bottom:8px; flex-wrap:wrap; }}
  .card h3 {{ margin:2px 0 8px; font-size:1.05rem; text-transform:capitalize; }}
  .chip {{ font-size:.72rem; padding:2px 8px; border-radius:20px; font-family:ui-monospace,monospace; }}
  .sev {{ font-size:.7rem; font-weight:700; padding:2px 8px; border-radius:20px; }}
  .sev-high, .sev-critical {{ background:#7f1d1d; color:#fecaca; }}
  .sev-medium {{ background:#78350f; color:#fed7aa; }}
  .sev-low {{ background:#14532d; color:#bbf7d0; }}
  .src {{ margin-left:auto; font-size:.7rem; color:#64748b; font-family:ui-monospace,monospace; }}
  .summary {{ margin:6px 0; }}
  .meta {{ font-size:.85rem; color:#cbd5e1; margin:6px 0; }}
  .meta b {{ color:#94a3b8; font-weight:600; }}
  .reason {{ color:#94a3b8; font-size:.8rem; }}
  footer {{ margin-top:32px; color:#475569; font-size:.8rem; }}
  code {{ background:#1e293b; padding:1px 5px; border-radius:4px; font-size:.85em; }}
</style></head>
<body><div class="wrap">
  <header>
    <h1>Robot Diagnostic Copilot</h1>
    <p>Simulated patrol with injected faults &middot; ML anomaly detection &middot; LLM diagnostics.
       {n_faults} faults detected and diagnosed.</p>
  </header>
  <div class="tiles">{stat_tiles}</div>
  <div class="grid">
    <div class="panel">
      <h2>Patrol map</h2>
      {map_svg}
      <div class="legend">
        <span style="--c:#64748b">healthy</span>
        <span style="--c:#f59e0b">encoder</span>
        <span style="--c:#ef4444">imu</span>
        <span style="--c:#3b82f6">proximity</span>
        <span style="--c:#ec4899">actuator</span>
      </div>
    </div>
    <div class="panel">
      <h2>Anomaly score over time (log scale)</h2>
      {timeline_svg}
    </div>
  </div>
  <h2 style="margin:28px 0 4px; font-size:1.1rem;">Copilot diagnostic reports</h2>
  <div class="cards">{cards}</div>
  <footer>Generated by <code>robotcopilot.dashboard</code>. Reports shown from the
     offline fallback unless generated with an Anthropic API key.</footer>
</div></body></html>"""


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate the HTML dashboard.")
    ap.add_argument("--out", default="docs/dashboard.html")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model-path", default="models/detector.joblib")
    ap.add_argument("--llm", action="store_true", help="use the LLM for reports")
    args = ap.parse_args()
    out = build_dashboard(args.out, seed=args.seed, model_path=args.model_path,
                          use_llm=bool(args.llm))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
