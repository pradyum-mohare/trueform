"""Shareable HTML Workout Report Card exporter with embedded SVG chart & snapshots."""

from __future__ import annotations

import base64
import html
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from trueform.config import EXERCISES, REPORTS_DIR, ensure_directories
from trueform.services.database import Database, IssueSnapshotRow, UserAccount, WorkoutSessionSummary
from trueform.services.recommendations import generate_recommendations


def _render_svg_chart(rep_scores: List[dict]) -> str:
    if not rep_scores:
        return "<p style='color:#8BA0B8'>No rep data available.</p>"
    w, h = 640, 170
    pad_l, pad_r, pad_t, pad_b = 40, 20, 20, 28
    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b
    n = len(rep_scores)
    pts = []
    for idx, r in enumerate(rep_scores):
        x = pad_l + (pw * 0.5 if n == 1 else (idx / (n - 1)) * pw)
        score = max(0.0, min(100.0, float(r["form_score"])))
        y = pad_t + ph * (1.0 - score / 100.0)
        pts.append((x, y, r))

    poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts)
    circles = []
    labels = []
    for x, y, r in pts:
        col = "#4AE3B5" if r["is_clean"] else "#FF6B6B"
        circles.append(f"<circle cx='{x:.1f}' cy='{y:.1f}' r='5' fill='{col}' stroke='#0F141B' stroke-width='1.5'/>")
        labels.append(f"<text x='{x:.1f}' y='{h - 8}' text-anchor='middle' fill='#8BA0B8' font-size='10'>R{r['rep_index']}</text>")

    return (
        f"<svg viewBox='0 0 {w} {h}' width='100%' style='background:#121821;border-radius:10px;border:1px solid #263242'>"
        f"<line x1='{pad_l}' y1='{pad_t}' x2='{w - pad_r}' y2='{pad_t}' stroke='#202B38' stroke-dasharray='4'/>"
        f"<line x1='{pad_l}' y1='{pad_t + ph * 0.5}' x2='{w - pad_r}' y2='{pad_t + ph * 0.5}' stroke='#202B38' stroke-dasharray='4'/>"
        f"<polyline fill='none' stroke='#4AE3B5' stroke-width='2.5' points='{poly}'/>"
        + "".join(circles)
        + "".join(labels)
        + "</svg>"
    )


def _encode_image_data_uri(path_str: str) -> Optional[str]:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.exists():
        return None
    try:
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"
    except Exception:
        return None


def export_session_report_html(
    db: Database,
    user: UserAccount,
    session: WorkoutSessionSummary,
    output_dir: Optional[Path] = None,
) -> Path:
    """Export a standalone, shareable HTML Workout Form Report Card for a session."""
    ensure_directories()
    out_folder = output_dir or REPORTS_DIR
    out_folder.mkdir(parents=True, exist_ok=True)

    rep_scores = db.get_session_rep_scores(session.session_id)
    snapshots: List[IssueSnapshotRow] = db.get_session_issue_snapshots(session.session_id)
    recs = generate_recommendations(db, user.user_id)
    ex_name = EXERCISES[session.exercise].display_name if session.exercise in EXERCISES else session.exercise
    clean_pct = (session.clean_reps / max(session.total_reps, 1)) * 100.0

    snapshot_cards = []
    seen_reps = set()
    for snap in snapshots:
        if snap.rep_index in seen_reps:
            continue
        seen_reps.add(snap.rep_index)
        uri = _encode_image_data_uri(snap.snapshot_path)
        img_html = f"<img src='{uri}' alt='Rep {snap.rep_index}' style='width:100%;border-radius:8px;margin-top:8px'/>" if uri else ""
        snapshot_cards.append(
            f"<div class='card'><strong>Rep #{snap.rep_index}: {html.escape(snap.issue_title)}</strong>"
            f"<p>{html.escape(snap.explanation)}</p>"
            f"<p style='color:#4AE3B5'><strong>How to Fix:</strong> {html.escape(snap.improvement_tip)}</p>"
            f"{img_html}</div>"
        )

    rec_items = "".join(
        f"<li><strong>{html.escape(r.title)}</strong> — {html.escape(r.reason)} <em>({html.escape(r.suggested_target)})</em></li>"
        for r in recs
    )

    svg_chart = _render_svg_chart(rep_scores)
    fatigue_block = (
        f"<p><strong>Tempo &amp; Fatigue Analysis:</strong> {html.escape(session.fatigue_note)}</p>"
        if session.fatigue_note
        else ""
    )
    cue_block = (
        f"<p><strong>Cue-to-Correction Response:</strong> {html.escape(session.cue_summary)}</p>"
        if session.cue_summary
        else ""
    )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>TrueForm Report Card — {html.escape(ex_name)}</title>
<style>
  body {{ font-family: 'Segoe UI', sans-serif; background: #0F141B; color: #E6EDF5; margin: 0; padding: 28px; }}
  .wrap {{ max-width: 860px; margin: 0 auto; }}
  .header {{ background: #171E28; border: 1px solid #263242; border-radius: 14px; padding: 20px 24px; margin-bottom: 18px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 18px; }}
  .kpi {{ background: #171E28; border: 1px solid #263242; border-radius: 12px; padding: 14px; }}
  .kpi .val {{ font-size: 26px; font-weight: 700; color: #4AE3B5; }}
  .card {{ background: #171E28; border: 1px solid #263242; border-radius: 12px; padding: 16px 20px; margin-bottom: 14px; }}
  .snap-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 12px; }}
  h1, h2 {{ margin: 0 0 8px 0; }}
  p {{ color: #C7D6E6; line-height: 1.45; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <h1>TrueForm AI — Explainable Workout Report Card</h1>
    <p>Athlete: <strong>{html.escape(user.display_name)}</strong> (@{html.escape(user.username)}) • Exercise: <strong>{html.escape(ex_name)}</strong> • Date: {html.escape(session.created_at[:16].replace('T', ' '))}</p>
  </div>
  <div class="kpis">
    <div class="kpi"><div>Total Reps</div><div class="val">{session.total_reps}</div></div>
    <div class="kpi"><div>Clean Reps</div><div class="val">{session.clean_reps} ({clean_pct:.0f}%)</div></div>
    <div class="kpi"><div>Avg Form Score</div><div class="val">{session.avg_form_score:.0f}%</div></div>
    <div class="kpi"><div>Top Focus</div><div class="val" style="font-size:16px;color:#FFB86C">{html.escape(session.top_issue_title)}</div></div>
  </div>
  <div class="card">
    <h2>Explainable Improvement Summary</h2>
    <p><strong>Rep Block Comparison:</strong> {html.escape(session.improvement_note or 'Baseline set completed.')}</p>
    {fatigue_block}
    {cue_block}
    {svg_chart}
  </div>
  <div class="card">
    <h2>Mistake Snapshots &amp; Corrective Fixes</h2>
    <div class="snap-grid">
      {''.join(snapshot_cards) if snapshot_cards else '<p>Zero form errors detected in this set — great technique!</p>'}
    </div>
  </div>
  <div class="card">
    <h2>Next Session Recommendations</h2>
    <ul>{rec_items}</ul>
  </div>
</div>
</body>
</html>"""

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_folder / f"TrueForm_Report_{session.exercise}_S{session.session_id}_{stamp}.html"
    out_path.write_text(doc, encoding="utf-8")
    return out_path
