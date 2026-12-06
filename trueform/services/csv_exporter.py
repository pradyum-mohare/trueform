"""CSV Telemetry exporter for raw rep-level joint angles, tempos, and issues."""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Optional

from trueform.config import REPORTS_DIR, ensure_directories
from trueform.services.database import Database, UserAccount


def export_user_telemetry_csv(
    db: Database,
    user: UserAccount,
    output_dir: Optional[Path] = None,
) -> Path:
    """Export all saved workout sessions and per-rep telemetry to a CSV file."""
    ensure_directories()
    out_folder = output_dir or REPORTS_DIR
    out_folder.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_folder / f"TrueForm_Telemetry_{user.username}_{stamp}.csv"

    sessions = db.get_user_sessions(user.user_id, limit=200)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "session_id",
                "created_at",
                "exercise",
                "rep_index",
                "is_clean",
                "form_score",
                "eccentric_sec",
                "concentric_sec",
                "metrics_json",
                "issues",
            ]
        )
        for sess in reversed(sessions):
            reps = db.get_session_rep_scores(sess.session_id)
            issues_by_rep = {}
            for iss in db.get_session_issue_snapshots(sess.session_id):
                issues_by_rep.setdefault(iss.rep_index, []).append(iss.issue_title)

            for r in reps:
                metrics = r.get("metrics", {}) or {}
                writer.writerow(
                    [
                        sess.session_id,
                        sess.created_at,
                        sess.exercise,
                        r["rep_index"],
                        r["is_clean"],
                        r["form_score"],
                        metrics.get("eccentric_sec", ""),
                        metrics.get("concentric_sec", ""),
                        json.dumps(metrics),
                        "; ".join(issues_by_rep.get(int(r["rep_index"]), [])),
                    ]
                )
    return out_path
