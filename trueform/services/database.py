"""SQLite database storage for users, workout sessions, reps, and form issues."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from trueform.config import DB_PATH, ensure_directories
from trueform.core.calibration import CalibrationProfile
from trueform.core.explainable_engine import CueEffectivenessStat, RepRecord


@dataclass(frozen=True)
class UserAccount:
    """Stored local user profile."""

    user_id: int
    username: str
    display_name: str
    fitness_goal: str
    created_at: str


@dataclass(frozen=True)
class WorkoutSessionSummary:
    """High-level summary of a saved workout session."""

    session_id: int
    user_id: int
    exercise: str
    total_reps: int
    clean_reps: int
    avg_form_score: float
    duration_seconds: float
    top_issue_title: str
    improvement_note: str
    created_at: str
    fatigue_note: str = ""
    cue_summary: str = ""


@dataclass(frozen=True)
class IssueStatRow:
    """Aggregated error counts for an exercise or user."""

    issue_code: str
    issue_title: str
    occurrences: int
    last_tip: str


@dataclass(frozen=True)
class IssueSnapshotRow:
    """Individual rep issue row with optional saved JPEG snapshot path."""

    rep_index: int
    exercise: str
    issue_code: str
    issue_title: str
    severity: str
    observed_value: float
    reference_range: str
    explanation: str
    improvement_tip: str
    snapshot_path: str


@dataclass(frozen=True)
class SessionTrendPoint:
    """Single chronological session summary point for multi-session trend charts."""

    session_id: int
    label: str
    clean_pct: float
    avg_form_score: float


@dataclass(frozen=True)
class UserMilestones:
    """Personal bests and streak achievements across saved workouts."""

    total_sessions: int
    total_reps: int
    total_clean_reps: int
    best_clean_streak: int
    workout_day_streak: int
    personal_bests: Dict[str, float]


class Database:
    """Thread-safe SQLite repository for TrueForm workout tracking."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        ensure_directories()
        self.db_path = db_path or DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE,
                    display_name TEXT NOT NULL,
                    fitness_goal TEXT NOT NULL DEFAULT 'General Strength & Form',
                    password_hash TEXT NOT NULL,
                    salt TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS workout_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    exercise TEXT NOT NULL,
                    total_reps INTEGER NOT NULL,
                    clean_reps INTEGER NOT NULL,
                    avg_form_score REAL NOT NULL,
                    duration_seconds REAL NOT NULL,
                    top_issue_title TEXT NOT NULL DEFAULT 'None',
                    improvement_note TEXT NOT NULL DEFAULT '',
                    fatigue_note TEXT NOT NULL DEFAULT '',
                    cue_summary TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS rep_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL,
                    rep_index INTEGER NOT NULL,
                    is_clean INTEGER NOT NULL,
                    form_score REAL NOT NULL,
                    metrics_json TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES workout_sessions(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS form_issues (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL,
                    rep_index INTEGER NOT NULL,
                    exercise TEXT NOT NULL,
                    issue_code TEXT NOT NULL,
                    issue_title TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    observed_value REAL NOT NULL,
                    reference_range TEXT NOT NULL,
                    explanation TEXT NOT NULL,
                    improvement_tip TEXT NOT NULL,
                    snapshot_path TEXT NOT NULL DEFAULT '',
                    FOREIGN KEY (session_id) REFERENCES workout_sessions(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS user_calibrations (
                    user_id INTEGER PRIMARY KEY,
                    calibration_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS cue_outcomes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL,
                    user_id INTEGER NOT NULL,
                    issue_code TEXT NOT NULL,
                    issue_title TEXT NOT NULL,
                    cue_text TEXT NOT NULL,
                    improved_reps INTEGER NOT NULL,
                    evaluated_reps INTEGER NOT NULL,
                    effectiveness_pct REAL NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES workout_sessions(id) ON DELETE CASCADE
                );
                """
            )
            self._ensure_column(conn, "workout_sessions", "fatigue_note", "TEXT NOT NULL DEFAULT ''")
            self._ensure_column(conn, "workout_sessions", "cue_summary", "TEXT NOT NULL DEFAULT ''")
            self._ensure_column(conn, "form_issues", "snapshot_path", "TEXT NOT NULL DEFAULT ''")

    @staticmethod
    def _ensure_column(conn: sqlite3.Connection, table: str, column: str, definition: str) -> None:
        cols = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
        if column not in cols:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    def create_user(
        self,
        username: str,
        display_name: str,
        password_hash: str,
        salt: str,
        fitness_goal: str = "General Strength & Form",
    ) -> UserAccount:
        """Insert a new user account and return it."""
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO users (username, display_name, fitness_goal, password_hash, salt, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (username.strip().lower(), display_name.strip(), fitness_goal.strip(), password_hash, salt, now),
            )
            user_id = int(cur.lastrowid)
        return UserAccount(
            user_id=user_id,
            username=username.strip().lower(),
            display_name=display_name.strip(),
            fitness_goal=fitness_goal.strip(),
            created_at=now,
        )

    def get_user_auth_row(self, username: str) -> Optional[sqlite3.Row]:
        """Fetch raw user row including password hash and salt."""
        with self._connect() as conn:
            return conn.execute(
                "SELECT * FROM users WHERE username = ?",
                (username.strip().lower(),),
            ).fetchone()

    def get_user_by_id(self, user_id: int) -> Optional[UserAccount]:
        """Fetch UserAccount by primary key."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        if not row:
            return None
        return UserAccount(
            user_id=int(row["id"]),
            username=row["username"],
            display_name=row["display_name"],
            fitness_goal=row["fitness_goal"],
            created_at=row["created_at"],
        )

    def save_workout_session(
        self,
        user_id: int,
        exercise: str,
        reps: Sequence[RepRecord],
        duration_seconds: float,
        improvement_note: str = "",
        fatigue_note: str = "",
        cue_stats: Optional[Sequence[CueEffectivenessStat]] = None,
        rep_snapshots: Optional[Dict[int, Path]] = None,
    ) -> int:
        """Persist a completed workout set along with reps, snapshots, and cue stats."""
        total_reps = len(reps)
        clean_reps = sum(1 for r in reps if r.is_clean)
        avg_score = (sum(r.form_score for r in reps) / total_reps) if total_reps else 0.0

        issue_counts: Dict[str, int] = {}
        for r in reps:
            for issue in r.issues:
                issue_counts[issue.title] = issue_counts.get(issue.title, 0) + 1
        top_issue = max(issue_counts.items(), key=lambda kv: kv[1])[0] if issue_counts else "Clean Form"
        cue_summary = "; ".join(c.summary_text for c in (cue_stats or []))[:260]
        snap_map = rep_snapshots or {}

        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO workout_sessions (
                    user_id, exercise, total_reps, clean_reps, avg_form_score,
                    duration_seconds, top_issue_title, improvement_note, fatigue_note, cue_summary, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    exercise,
                    total_reps,
                    clean_reps,
                    round(avg_score, 1),
                    round(duration_seconds, 1),
                    top_issue,
                    improvement_note,
                    fatigue_note,
                    cue_summary,
                    now,
                ),
            )
            session_id = int(cur.lastrowid)

            for r in reps:
                conn.execute(
                    """
                    INSERT INTO rep_logs (session_id, rep_index, is_clean, form_score, metrics_json)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (session_id, r.rep_index, 1 if r.is_clean else 0, r.form_score, json.dumps(r.metrics)),
                )
                snap_str = str(snap_map[r.rep_index]) if r.rep_index in snap_map else ""
                for issue in r.issues:
                    conn.execute(
                        """
                        INSERT INTO form_issues (
                            session_id, rep_index, exercise, issue_code, issue_title,
                            severity, observed_value, reference_range, explanation, improvement_tip, snapshot_path
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            session_id,
                            r.rep_index,
                            exercise,
                            issue.code,
                            issue.title,
                            issue.severity,
                            issue.observed_value,
                            issue.reference_range,
                            issue.detection_summary,
                            issue.improvement_tip,
                            snap_str,
                        ),
                    )

            for cs in (cue_stats or []):
                conn.execute(
                    """
                    INSERT INTO cue_outcomes (
                        session_id, user_id, issue_code, issue_title, cue_text,
                        improved_reps, evaluated_reps, effectiveness_pct
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        user_id,
                        cs.issue_code,
                        cs.issue_title,
                        cs.cue_text,
                        cs.improved_reps,
                        cs.evaluated_reps,
                        cs.effectiveness_pct,
                    ),
                )
        return session_id

    def get_user_sessions(
        self,
        user_id: int,
        exercise: Optional[str] = None,
        limit: int = 50,
    ) -> List[WorkoutSessionSummary]:
        """List recent workout sessions for a user, optionally filtered by exercise."""
        query = "SELECT * FROM workout_sessions WHERE user_id = ?"
        params: List[object] = [user_id]
        if exercise:
            query += " AND exercise = ?"
            params.append(exercise)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit)

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()

        return [
            WorkoutSessionSummary(
                session_id=int(row["id"]),
                user_id=int(row["user_id"]),
                exercise=row["exercise"],
                total_reps=int(row["total_reps"]),
                clean_reps=int(row["clean_reps"]),
                avg_form_score=float(row["avg_form_score"]),
                duration_seconds=float(row["duration_seconds"]),
                top_issue_title=row["top_issue_title"],
                improvement_note=row["improvement_note"],
                created_at=row["created_at"],
                fatigue_note=row["fatigue_note"] if "fatigue_note" in row.keys() else "",
                cue_summary=row["cue_summary"] if "cue_summary" in row.keys() else "",
            )
            for row in rows
        ]

    def save_calibration(self, user_id: int, profile: CalibrationProfile) -> None:
        """Persist user-specific mobility and limb-proportion calibration."""
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO user_calibrations (user_id, calibration_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    calibration_json = excluded.calibration_json,
                    updated_at = excluded.updated_at
                """,
                (user_id, json.dumps(profile.to_dict()), now),
            )

    def get_calibration(self, user_id: int) -> CalibrationProfile:
        """Load saved calibration profile for a user, or defaults if none exists."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT calibration_json FROM user_calibrations WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        if not row:
            return CalibrationProfile()
        try:
            return CalibrationProfile.from_dict(json.loads(row["calibration_json"]))
        except Exception:
            return CalibrationProfile()

    def get_session_issue_snapshots(self, session_id: int) -> List[IssueSnapshotRow]:
        """Return all logged issues (with snapshot image paths) for a workout session."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT rep_index, exercise, issue_code, issue_title, severity,
                       observed_value, reference_range, explanation, improvement_tip, snapshot_path
                FROM form_issues
                WHERE session_id = ?
                ORDER BY rep_index ASC, id ASC
                """,
                (session_id,),
            ).fetchall()
        return [
            IssueSnapshotRow(
                rep_index=int(r["rep_index"]),
                exercise=r["exercise"],
                issue_code=r["issue_code"],
                issue_title=r["issue_title"],
                severity=r["severity"],
                observed_value=float(r["observed_value"]),
                reference_range=r["reference_range"],
                explanation=r["explanation"],
                improvement_tip=r["improvement_tip"],
                snapshot_path=r["snapshot_path"],
            )
            for r in rows
        ]

    def get_session_rep_scores(self, session_id: int) -> List[Dict[str, object]]:
        """Return per-rep scores and clean flags for a saved workout session."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT rep_index, is_clean, form_score, metrics_json FROM rep_logs WHERE session_id = ? ORDER BY rep_index ASC",
                (session_id,),
            ).fetchall()
        return [
            {
                "rep_index": int(r["rep_index"]),
                "is_clean": bool(r["is_clean"]),
                "form_score": float(r["form_score"]),
                "metrics": json.loads(r["metrics_json"]),
            }
            for r in rows
        ]

    def get_effective_cues(self, user_id: int) -> List[Dict[str, object]]:
        """Return average cue effectiveness grouped by cue_text for personalized coaching."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT issue_title, cue_text, AVG(effectiveness_pct) AS avg_eff, COUNT(*) AS uses
                FROM cue_outcomes
                WHERE user_id = ?
                GROUP BY issue_title, cue_text
                ORDER BY avg_eff DESC, uses DESC
                """,
                (user_id,),
            ).fetchall()
        return [
            {
                "issue_title": r["issue_title"],
                "cue_text": r["cue_text"],
                "avg_effectiveness": round(float(r["avg_eff"]), 1),
                "uses": int(r["uses"]),
            }
            for r in rows
        ]

    def get_issue_breakdown(self, user_id: int, exercise: Optional[str] = None) -> List[IssueStatRow]:
        """Return most frequent form issues detected across a user's saved workouts."""
        query = """
            SELECT fi.issue_code, fi.issue_title, COUNT(*) AS cnt, MAX(fi.improvement_tip) AS tip
            FROM form_issues fi
            JOIN workout_sessions ws ON ws.id = fi.session_id
            WHERE ws.user_id = ?
        """
        params: List[object] = [user_id]
        if exercise:
            query += " AND fi.exercise = ?"
            params.append(exercise)
        query += " GROUP BY fi.issue_code, fi.issue_title ORDER BY cnt DESC"

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()

        return [
            IssueStatRow(
                issue_code=row["issue_code"],
                issue_title=row["issue_title"],
                occurrences=int(row["cnt"]),
                last_tip=row["tip"],
            )
            for row in rows
        ]

    def get_cross_session_improvement(self, user_id: int, exercise: str) -> Optional[str]:
        """Compare error rate of the latest session vs earlier sessions for the same exercise."""
        sessions = self.get_user_sessions(user_id, exercise=exercise, limit=10)
        if len(sessions) < 2:
            return None
        latest = sessions[0]
        previous = sessions[1]
        latest_clean = (latest.clean_reps / max(latest.total_reps, 1)) * 100.0
        prev_clean = (previous.clean_reps / max(previous.total_reps, 1)) * 100.0
        diff = latest_clean - prev_clean
        if diff > 5.0:
            return (
                f"Across sessions: {exercise.replace('_', ' ').title()} clean-rep rate rose "
                f"from {prev_clean:.0f}% to {latest_clean:.0f}% (+{diff:.0f}%)."
            )
        if diff < -5.0:
            return (
                f"Across sessions: clean-rep rate dipped from {prev_clean:.0f}% to "
                f"{latest_clean:.0f}%. Focus on: {latest.top_issue_title}."
            )
        return f"Across sessions: holding steady at {latest_clean:.0f}% clean reps."

    def get_exercise_trend_series(
        self,
        user_id: int,
        exercise: Optional[str] = None,
        limit: int = 20,
    ) -> List[SessionTrendPoint]:
        """Return chronological clean-rep % and avg score series for multi-session charts."""
        sessions = self.get_user_sessions(user_id, exercise=exercise, limit=limit)
        points: List[SessionTrendPoint] = []
        for idx, s in enumerate(reversed(sessions), start=1):
            clean_pct = (s.clean_reps / max(s.total_reps, 1)) * 100.0
            date_lbl = s.created_at[5:10] if len(s.created_at) >= 10 else f"S{idx}"
            points.append(
                SessionTrendPoint(
                    session_id=s.session_id,
                    label=f"#{idx} ({date_lbl})",
                    clean_pct=round(clean_pct, 1),
                    avg_form_score=round(s.avg_form_score, 1),
                )
            )
        return points

    def get_user_milestones(self, user_id: int) -> UserMilestones:
        """Compute personal-best scores per exercise, total reps, and clean/day streaks."""
        sessions = self.get_user_sessions(user_id, limit=200)
        if not sessions:
            return UserMilestones(0, 0, 0, 0, 0, {})

        total_reps = sum(s.total_reps for s in sessions)
        total_clean = sum(s.clean_reps for s in sessions)
        personal_bests: Dict[str, float] = {}
        days = set()
        for s in sessions:
            personal_bests[s.exercise] = max(personal_bests.get(s.exercise, 0.0), s.avg_form_score)
            if len(s.created_at) >= 10:
                days.add(s.created_at[:10])

        # Longest consecutive clean-rep streak across all saved rep logs
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT rl.is_clean
                FROM rep_logs rl
                JOIN workout_sessions ws ON ws.id = rl.session_id
                WHERE ws.user_id = ?
                ORDER BY ws.id ASC, rl.rep_index ASC
                """,
                (user_id,),
            ).fetchall()
        best_streak = 0
        cur_streak = 0
        for r in rows:
            if int(r["is_clean"]) == 1:
                cur_streak += 1
                best_streak = max(best_streak, cur_streak)
            else:
                cur_streak = 0

        # Consecutive active days ending at the latest workout date
        sorted_days = sorted(days, reverse=True)
        day_streak = 1 if sorted_days else 0
        for i in range(len(sorted_days) - 1):
            d0 = datetime.fromisoformat(sorted_days[i]).date()
            d1 = datetime.fromisoformat(sorted_days[i + 1]).date()
            if (d0 - d1).days == 1:
                day_streak += 1
            else:
                break

        return UserMilestones(
            total_sessions=len(sessions),
            total_reps=total_reps,
            total_clean_reps=total_clean,
            best_clean_streak=best_streak,
            workout_day_streak=day_streak,
            personal_bests=personal_bests,
        )
