"""Workout History, Mistake Snapshot Replay, Report Card Export, and Recommendations."""

from __future__ import annotations

from pathlib import Path
from typing import List

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from trueform.config import EXERCISE_ORDER, EXERCISES
from trueform.services.csv_exporter import export_user_telemetry_csv
from trueform.services.database import (
    Database,
    IssueSnapshotRow,
    UserAccount,
    WorkoutSessionSummary,
)
from trueform.services.recommendations import generate_recommendations
from trueform.services.report_exporter import export_session_report_html
from trueform.ui.widgets import MultiSessionProgressChart


class HistoryAndRecommendationsView(QWidget):
    """Displays saved workouts, mistake snapshots, report export, and recommendations."""

    start_recommended_exercise = Signal(str)

    def __init__(self, db: Database, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.db = db
        self.user: UserAccount | None = None
        self._sessions: List[WorkoutSessionSummary] = []
        self._current_snapshots: List[IssueSnapshotRow] = []
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        header = QHBoxLayout()
        title = QLabel("Workout History, Mistake Replay & Recommendations")
        title.setObjectName("TitleLabel")

        self.export_btn = QPushButton("Export Report Card (HTML)")
        self.export_btn.setObjectName("PrimaryBtn")
        self.export_btn.clicked.connect(self._export_selected_report)

        self.csv_btn = QPushButton("Export CSV Telemetry")
        self.csv_btn.clicked.connect(self._export_csv_telemetry)

        refresh_btn = QPushButton("Refresh Analytics")
        refresh_btn.clicked.connect(self.refresh)

        header.addWidget(title)
        header.addStretch()
        header.addWidget(self.csv_btn)
        header.addWidget(self.export_btn)
        header.addWidget(refresh_btn)
        root.addLayout(header)

        self.milestones_lbl = QLabel("Personal Bests & Streaks: Complete a workout to start building streaks!")
        self.milestones_lbl.setStyleSheet(
            "background-color: #1A2330; border: 1px solid #2D3B4E; border-radius: 10px; "
            "padding: 8px 14px; color: #FFD580; font-weight: 600;"
        )
        self.milestones_lbl.setWordWrap(True)
        root.addWidget(self.milestones_lbl)

        self.trend_banner = QLabel("Complete and save a workout to track improvement across sessions.")
        self.trend_banner.setStyleSheet(
            "background-color: #172724; border: 1px solid #2A5B4E; border-radius: 10px; "
            "padding: 10px 14px; color: #8EF0CF; font-weight: 600;"
        )
        self.trend_banner.setWordWrap(True)
        root.addWidget(self.trend_banner)

        # Multi-session progress chart + exercise filter
        chart_card = QFrame()
        chart_card.setObjectName("Card")
        chart_lay = QVBoxLayout(chart_card)
        chart_lay.setContentsMargins(12, 10, 12, 10)
        chart_hdr = QHBoxLayout()
        chart_lbl = QLabel("Multi-Session Progress Trend")
        chart_lbl.setObjectName("CoachTitle")
        self.trend_ex_combo = QComboBox()
        self.trend_ex_combo.addItem("All Exercises", None)
        for k in EXERCISE_ORDER:
            self.trend_ex_combo.addItem(EXERCISES[k].display_name, k)
        self.trend_ex_combo.currentIndexChanged.connect(self._refresh_trend_chart)
        chart_hdr.addWidget(chart_lbl)
        chart_hdr.addStretch()
        chart_hdr.addWidget(self.trend_ex_combo)
        self.multi_chart = MultiSessionProgressChart()
        chart_lay.addLayout(chart_hdr)
        chart_lay.addWidget(self.multi_chart)
        root.addWidget(chart_card, stretch=2)

        # History table
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["Date", "Exercise", "Reps", "Clean Reps", "Avg Score", "Top Issue", "Improvement Summary"]
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.itemSelectionChanged.connect(self._on_session_selected)
        root.addWidget(self.table, stretch=2)

        # Bottom 3-column split: Mistake Snapshot Replay | Recurring Issues | Recommendations
        bottom = QHBoxLayout()
        bottom.setSpacing(12)

        snap_card = QFrame()
        snap_card.setObjectName("Card")
        snap_lay = QVBoxLayout(snap_card)
        snap_lay.setContentsMargins(12, 10, 12, 10)
        snap_title = QLabel("Mistake Snapshot Replay (Select a session)")
        snap_title.setObjectName("CoachTitle")
        self.snap_list = QListWidget()
        self.snap_list.setMaximumHeight(110)
        self.snap_list.currentRowChanged.connect(self._on_snapshot_selected)
        self.snap_preview = QLabel("Select a faulty rep above to view the exact worst-moment frame.")
        self.snap_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.snap_preview.setMinimumHeight(140)
        self.snap_preview.setWordWrap(True)
        self.snap_preview.setStyleSheet(
            "background-color: #0B0F14; border: 1px solid #263242; border-radius: 8px; color: #8BA0B8;"
        )
        snap_lay.addWidget(snap_title)
        snap_lay.addWidget(self.snap_list)
        snap_lay.addWidget(self.snap_preview, stretch=1)

        issues_card = QFrame()
        issues_card.setObjectName("Card")
        issues_lay = QVBoxLayout(issues_card)
        issues_lay.setContentsMargins(12, 10, 12, 10)
        issues_title = QLabel("Recurring Form Issues & Fixes")
        issues_title.setObjectName("CoachTitle")
        self.issues_list = QListWidget()
        issues_lay.addWidget(issues_title)
        issues_lay.addWidget(self.issues_list)

        recs_card = QFrame()
        recs_card.setObjectName("Card")
        recs_lay = QVBoxLayout(recs_card)
        recs_lay.setContentsMargins(12, 10, 12, 10)
        recs_title = QLabel("Personalized Recommendations (Double-click to launch)")
        recs_title.setObjectName("CoachTitle")
        self.recs_list = QListWidget()
        self.recs_list.itemDoubleClicked.connect(self._on_rec_activated)
        recs_lay.addWidget(recs_title)
        recs_lay.addWidget(self.recs_list)

        bottom.addWidget(snap_card, stretch=4)
        bottom.addWidget(issues_card, stretch=3)
        bottom.addWidget(recs_card, stretch=3)
        root.addLayout(bottom, stretch=3)

    def set_user(self, user: UserAccount) -> None:
        """Bind active user and load analytics."""
        self.user = user
        self.refresh()

    def refresh(self) -> None:
        """Reload workout sessions, milestones, charts, and recommendations from SQLite."""
        if self.user is None:
            return
        m = self.db.get_user_milestones(self.user.user_id)
        if m.total_sessions > 0:
            pbs = ", ".join(
                f"{EXERCISES[ex].display_name if ex in EXERCISES else ex}: {sc:.0f}%"
                for ex, sc in m.personal_bests.items()
            )
            self.milestones_lbl.setText(
                f"Sessions: {m.total_sessions}  |  Total Clean Reps: {m.total_clean_reps}/{m.total_reps}  |  "
                f"Best Clean Streak: {m.best_clean_streak}  |  Active Day Streak: {m.workout_day_streak}d  |  PBs: {pbs}"
            )
        else:
            self.milestones_lbl.setText("Personal Bests & Streaks: Save your first workout to unlock milestones!")

        self._refresh_trend_chart()
        self._sessions = self.db.get_user_sessions(self.user.user_id, limit=40)
        self.table.setRowCount(len(self._sessions))
        for row_idx, s in enumerate(self._sessions):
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

        if self._sessions:
            self.table.selectRow(0)
            latest_ex = self._sessions[0].exercise
            cross_msg = self.db.get_cross_session_improvement(self.user.user_id, latest_ex)
            if cross_msg:
                self.trend_banner.setText(cross_msg)
            else:
                self.trend_banner.setText(
                    f"Latest session: {EXERCISES[latest_ex].display_name} — "
                    f"{self._sessions[0].clean_reps}/{self._sessions[0].total_reps} clean reps. "
                    "Complete another session to compare across workouts!"
                )
        else:
            self.snap_list.clear()
            self.snap_preview.setPixmap(QPixmap())
            self.snap_preview.setText("No saved workouts yet.")
            self.trend_banner.setText("No saved workouts yet. Run a live or guided demo set and click 'Save Session'.")

        self.issues_list.clear()
        issue_rows = self.db.get_issue_breakdown(self.user.user_id)
        if not issue_rows:
            self.issues_list.addItem("No recurring form issues recorded yet.")
        else:
            for ir in issue_rows:
                self.issues_list.addItem(f"[{ir.occurrences}x] {ir.issue_title}\n   Fix: {ir.last_tip}")

        self.recs_list.clear()
        recs = generate_recommendations(self.db, self.user.user_id)
        for r in recs:
            item = QListWidgetItem(f"{r.title}\n   {r.reason}\n   Target: {r.suggested_target}")
            item.setData(Qt.ItemDataRole.UserRole, r.exercise)
            self.recs_list.addItem(item)

    def _on_session_selected(self) -> None:
        row = self.table.currentRow()
        if row < 0 or row >= len(self._sessions):
            return
        sess = self._sessions[row]
        self._current_snapshots = self.db.get_session_issue_snapshots(sess.session_id)
        self.snap_list.clear()
        if not self._current_snapshots:
            self.snap_list.addItem("All reps in this session were clean!")
            self.snap_preview.setPixmap(QPixmap())
            self.snap_preview.setText("No mistake snapshots for this clean session.")
            return
        for sn in self._current_snapshots:
            self.snap_list.addItem(f"Rep #{sn.rep_index} — {sn.issue_title} ({sn.observed_value:.0f} vs {sn.reference_range})")
        self.snap_list.setCurrentRow(0)

    def _on_snapshot_selected(self, idx: int) -> None:
        if idx < 0 or idx >= len(self._current_snapshots):
            return
        sn = self._current_snapshots[idx]
        if sn.snapshot_path and Path(sn.snapshot_path).exists():
            pix = QPixmap(sn.snapshot_path).scaled(
                self.snap_preview.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.snap_preview.setPixmap(pix)
            self.snap_preview.setToolTip(f"{sn.explanation}\nFix: {sn.improvement_tip}")
        else:
            self.snap_preview.setPixmap(QPixmap())
            self.snap_preview.setText(f"Rep #{sn.rep_index}: {sn.issue_title}\n{sn.explanation}\nFix: {sn.improvement_tip}")

    def _export_selected_report(self) -> None:
        if self.user is None or not self._sessions:
            QMessageBox.information(self, "No Session", "Save a workout session first before exporting a report card.")
            return
        row = self.table.currentRow()
        sess = self._sessions[row if 0 <= row < len(self._sessions) else 0]
        report_path = export_session_report_html(self.db, self.user, sess)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(report_path)))
        QMessageBox.information(
            self,
            "Report Card Exported",
            f"Saved shareable HTML Report Card to:\n{report_path}",
        )

    def _refresh_trend_chart(self) -> None:
        if self.user is None:
            return
        ex_key = self.trend_ex_combo.currentData()
        series = self.db.get_exercise_trend_series(self.user.user_id, exercise=ex_key, limit=20)
        self.multi_chart.set_series(series)

    def _export_csv_telemetry(self) -> None:
        if self.user is None or not self._sessions:
            QMessageBox.information(self, "No Data", "Save at least one workout session before exporting CSV telemetry.")
            return
        csv_path = export_user_telemetry_csv(self.db, self.user)
        QMessageBox.information(
            self,
            "CSV Telemetry Exported",
            f"Exported raw rep angles, tempos, and issues to:\n{csv_path}",
        )

    def _on_rec_activated(self, item: QListWidgetItem) -> None:
        ex_key = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(ex_key, str) and ex_key in EXERCISES:
            self.start_recommended_exercise.emit(ex_key)
