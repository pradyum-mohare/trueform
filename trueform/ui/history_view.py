"""Workout History, Cross-Session Error Tracking, and Personalized Recommendations view."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from trueform.config import EXERCISES
from trueform.services.database import Database, UserAccount
from trueform.services.recommendations import generate_recommendations


class HistoryAndRecommendationsView(QWidget):
    """Displays saved workout logs, top form issues, and personalized exercise plans."""

    start_recommended_exercise = Signal(str)

    def __init__(self, db: Database, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.db = db
        self.user: UserAccount | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(14)

        header = QHBoxLayout()
        title = QLabel("Workout History & Personalized Recommendations")
        title.setObjectName("TitleLabel")
        refresh_btn = QPushButton("Refresh Analytics")
        refresh_btn.clicked.connect(self.refresh)
        header.addWidget(title)
        header.addStretch()
        header.addWidget(refresh_btn)
        root.addLayout(header)

        self.trend_banner = QLabel("Complete and save a workout to track improvement across sessions.")
        self.trend_banner.setStyleSheet(
            "background-color: #172724; border: 1px solid #2A5B4E; border-radius: 10px; "
            "padding: 10px 14px; color: #8EF0CF; font-weight: 600;"
        )
        self.trend_banner.setWordWrap(True)
        root.addWidget(self.trend_banner)

        # History table
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["Date", "Exercise", "Reps", "Clean Reps", "Avg Score", "Top Issue", "Improvement Summary"]
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        root.addWidget(self.table, stretch=3)

        # Bottom split: Top Form Issues + Personalized Recommendations
        bottom = QHBoxLayout()
        bottom.setSpacing(14)

        issues_card = QFrame()
        issues_card.setObjectName("Card")
        issues_lay = QVBoxLayout(issues_card)
        issues_lay.setContentsMargins(14, 12, 14, 12)
        issues_title = QLabel("Recurring Form Issues & Fixes")
        issues_title.setObjectName("CoachTitle")
        self.issues_list = QListWidget()
        issues_lay.addWidget(issues_title)
        issues_lay.addWidget(self.issues_list)

        recs_card = QFrame()
        recs_card.setObjectName("Card")
        recs_lay = QVBoxLayout(recs_card)
        recs_lay.setContentsMargins(14, 12, 14, 12)
        recs_title = QLabel("Personalized Recommendations (Double-click to launch)")
        recs_title.setObjectName("CoachTitle")
        self.recs_list = QListWidget()
        self.recs_list.itemDoubleClicked.connect(self._on_rec_activated)
        recs_lay.addWidget(recs_title)
        recs_lay.addWidget(self.recs_list)

        bottom.addWidget(issues_card, stretch=1)
        bottom.addWidget(recs_card, stretch=1)
        root.addLayout(bottom, stretch=2)

    def set_user(self, user: UserAccount) -> None:
        """Bind active user and load analytics."""
        self.user = user
        self.refresh()

    def refresh(self) -> None:
        """Reload workout sessions, error breakdown, and recommendations from SQLite."""
        if self.user is None:
            return
        sessions = self.db.get_user_sessions(self.user.user_id, limit=40)
        self.table.setRowCount(len(sessions))
        for row_idx, s in enumerate(sessions):
            ex_name = EXERCISES[s.exercise].display_name if s.exercise in EXERCISES else s.exercise
            clean_pct = (s.clean_reps / max(s.total_reps, 1)) * 100.0
            vals = [
                s.created_at[:16].replace("T", " "),
                ex_name,
                str(s.total_reps),
                f"{s.clean_reps} ({clean_pct:.0f}%)",
                f"{s.avg_form_score:.0f}%",
                s.top_issue_title,
                s.improvement_note or "Baseline set recorded",
            ]
            for col_idx, txt in enumerate(vals):
                item = QTableWidgetItem(txt)
                item.setToolTip(txt)
                self.table.setItem(row_idx, col_idx, item)

        if sessions:
            latest_ex = sessions[0].exercise
            cross_msg = self.db.get_cross_session_improvement(self.user.user_id, latest_ex)
            if cross_msg:
                self.trend_banner.setText(cross_msg)
            else:
                self.trend_banner.setText(
                    f"Latest session: {EXERCISES[latest_ex].display_name} — {sessions[0].clean_reps}/{sessions[0].total_reps} clean reps. "
                    "Complete another session to compare across workouts!"
                )
        else:
            self.trend_banner.setText("No saved workouts yet. Run a live or guided demo set and click 'Save Session'.")

        # Issues list
        self.issues_list.clear()
        issue_rows = self.db.get_issue_breakdown(self.user.user_id)
        if not issue_rows:
            self.issues_list.addItem("No recurring form issues recorded yet.")
        else:
            for ir in issue_rows:
                self.issues_list.addItem(f"[{ir.occurrences}x] {ir.issue_title}\n   Fix: {ir.last_tip}")

        # Recommendations list
        self.recs_list.clear()
        recs = generate_recommendations(self.db, self.user.user_id)
        for r in recs:
            item = QListWidgetItem(f"{r.title}\n   {r.reason}\n   Target: {r.suggested_target}")
            item.setData(Qt.ItemDataRole.UserRole, r.exercise)
            self.recs_list.addItem(item)

    def _on_rec_activated(self, item: QListWidgetItem) -> None:
        ex_key = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(ex_key, str) and ex_key in EXERCISES:
            self.start_recommended_exercise.emit(ex_key)
