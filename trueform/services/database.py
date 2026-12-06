"""SQLite database storage for users, workout sessions, reps, and form issues."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from trueform.config import DB_PATH, ensure_directories
from trueform.core.explainable_engine import RepRecord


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


@dataclass(frozen=True)
class IssueStatRow:
    """Aggregated error counts for an exercise or user."""

    issue_code: str
    issue_title: str
    occurrences: int
    last_tip: str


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
                    FOREIGN KEY (session_id) REFERENCES workout_sessions(id) ON DELETE CASCADE
                );
                """
            )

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
    ) -> int:
        """Persist a completed workout set along with every rep and detected form issue."""
        total_reps = len(reps)
        clean_reps = sum(1 for r in reps if r.is_clean)
        avg_score = (sum(r.form_score for r in reps) / total_reps) if total_reps else 0.0

        issue_counts: Dict[str, int] = {}
        for r in reps:
            for issue in r.issues:
                issue_counts[issue.title] = issue_counts.get(issue.title, 0) + 1
        top_issue = max(issue_counts.items(), key=lambda kv: kv[1])[0] if issue_counts else "Clean Form"

        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO workout_sessions (
                    user_id, exercise, total_reps, clean_reps, avg_form_score,
                    duration_seconds, top_issue_title, improvement_note, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                for issue in r.issues:
                    conn.execute(
                        """
                        INSERT INTO form_issues (
                            session_id, rep_index, exercise, issue_code, issue_title,
                            severity, observed_value, reference_range, explanation, improvement_tip
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
            )
            for row in rows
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
