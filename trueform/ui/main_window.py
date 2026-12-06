"""Main PySide6 Desktop Studio window for TrueForm Explainable Exercise Corrector."""

from __future__ import annotations

import time
from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
    QMainWindow,
)

from trueform.config import EXERCISE_ORDER, EXERCISES
from trueform.core.calibration import BodyCalibrator
from trueform.core.explainable_engine import (
    ExplainableExerciseEngine,
    FrameAnalysis,
    generate_demo_landmarks,
)
from trueform.core.framing import check_camera_framing
from trueform.core.ml_classifier import ExerciseMLClassifier
from trueform.core.pose_detector import PoseDetector
from trueform.core.visualizer import (
    create_demo_canvas,
    draw_pose_overlay,
    render_reference_guide_frame,
)
from trueform.services.auth import AuthService
from trueform.services.circuit import CIRCUIT_PRESETS, CircuitRunner
from trueform.services.database import Database, UserAccount
from trueform.services.firebase_sync import FirebaseSyncAdapter
from trueform.services.snapshots import SnapshotManager
from trueform.services.voice import VoiceCoach
from trueform.services.voice_commands import WindowsSpeechListener, parse_voice_command
from trueform.ui.auth_dialog import AuthDialog
from trueform.ui.history_view import HistoryAndRecommendationsView
from trueform.ui.widgets import RepImprovementChart, StatCard, SymmetryBalanceMeter


class MainWindow(QMainWindow):
    """Primary TrueForm PC Desktop Application window."""

    voice_transcript_received = Signal(str)

    def __init__(
        self,
        db: Database,
        auth_service: AuthService,
        user: UserAccount,
        pose_detector: Optional[PoseDetector] = None,
        ml_classifier: Optional[ExerciseMLClassifier] = None,
        voice_coach: Optional[VoiceCoach] = None,
    ) -> None:
        super().__init__()
        self.db = db
        self.auth_service = auth_service
        self.user = user
        self.firebase = FirebaseSyncAdapter()
        self.pose_detector = pose_detector or PoseDetector(lazy=True)
        self.ml_classifier = ml_classifier or ExerciseMLClassifier()
        self.voice_coach = voice_coach or VoiceCoach(enabled=True)
        self.calibration = self.db.get_calibration(self.user.user_id)
        self.calibrator = BodyCalibrator()
        self._calibrating = False
        self._framing_check_frames = 0
        self.snapshot_mgr = SnapshotManager()
        self.circuit = CircuitRunner()
        self.engine = ExplainableExerciseEngine(exercise="squat", calibration=self.calibration)
        self.speech_listener = WindowsSpeechListener(self._on_background_speech)
        self.voice_transcript_received.connect(self.execute_voice_command)

        self._capture: Optional[cv2.VideoCapture] = None
        self._source_mode: str = "idle"  # "idle" | "webcam" | "video" | "demo"
        self._video_path: Optional[str] = None
        self._session_start_time: float = time.time()
        self._demo_tick: int = 0
        self._last_recorded_rep_index: int = 0

        self.setWindowTitle("TrueForm — Explainable AI Gym Exercise Corrector (PC)")
        self.resize(1340, 840)

        self._timer = QTimer(self)
        self._timer.setInterval(33)  # ~30 FPS
        self._timer.timeout.connect(self._on_tick)

        self._build_ui()
        self._refresh_user_header()
        self._reset_session_views()

    # ------------------------------------------------------------------ #
    # UI Construction                                                    #
    # ------------------------------------------------------------------ #
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(14, 12, 14, 12)
        outer.setSpacing(10)

        # Top header bar
        top_bar = QFrame()
        top_bar.setObjectName("Card")
        top_lay = QHBoxLayout(top_bar)
        top_lay.setContentsMargins(16, 10, 16, 10)

        brand_col = QVBoxLayout()
        brand = QLabel("TrueForm AI")
        brand.setObjectName("TitleLabel")
        sub = QLabel("Explainable Exercise Correction • Detect • Explain • Track Improvement")
        sub.setObjectName("SubtitleLabel")
        brand_col.addWidget(brand)
        brand_col.addWidget(sub)

        self.user_lbl = QLabel("")
        self.user_lbl.setStyleSheet("font-weight: 600; color: #9FB3C8;")
        switch_user_btn = QPushButton("Switch Account")
        switch_user_btn.clicked.connect(self._switch_account)

        self.sync_badge = QLabel(
            "Cloud Sync: Firebase Ready" if self.firebase.is_configured else "Storage: Local SQLite"
        )
        self.sync_badge.setStyleSheet(
            "background-color: #1B2B29; color: #7BE8C4; border: 1px solid #2A5B4E; "
            "border-radius: 6px; padding: 5px 10px; font-weight: 600;"
        )

        top_lay.addLayout(brand_col)
        top_lay.addStretch()
        top_lay.addWidget(self.sync_badge)
        top_lay.addWidget(self.user_lbl)
        top_lay.addWidget(switch_user_btn)
        outer.addWidget(top_bar)

        # Tabs: Live Studio + History & Recommendations
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_studio_tab(), "Live AI Studio")
        self.history_view = HistoryAndRecommendationsView(self.db)
        self.history_view.set_user(self.user)
        self.history_view.start_recommended_exercise.connect(self._launch_exercise_from_rec)
        self.tabs.addTab(self.history_view, "History & Recommendations")
        outer.addWidget(self.tabs, stretch=1)

    def _build_studio_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        # Controls toolbar (2 clean rows)
        controls = QFrame()
        controls.setObjectName("Card")
        ctrl_outer = QVBoxLayout(controls)
        ctrl_outer.setContentsMargins(12, 8, 12, 8)
        ctrl_outer.setSpacing(8)

        ctrl_lay = QHBoxLayout()
        ctrl_lay.setSpacing(8)

        ctrl_lay.addWidget(QLabel("Exercise:"))
        self.exercise_combo = QComboBox()
        for key in EXERCISE_ORDER:
            self.exercise_combo.addItem(EXERCISES[key].display_name, key)
        self.exercise_combo.currentIndexChanged.connect(self._on_exercise_changed)
        ctrl_lay.addWidget(self.exercise_combo)

        self.webcam_btn = QPushButton("Start Webcam")
        self.webcam_btn.setObjectName("PrimaryBtn")
        self.webcam_btn.clicked.connect(self._start_webcam)

        self.video_btn = QPushButton("Analyze Video")
        self.video_btn.clicked.connect(self._start_video_file)

        self.demo_btn = QPushButton("Guided Demo (10 Reps)")
        self.demo_btn.clicked.connect(self._start_guided_demo)

        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setObjectName("DangerBtn")
        self.stop_btn.clicked.connect(self._stop_source)

        self.framing_btn = QPushButton("Check Framing")
        self.framing_btn.clicked.connect(self._trigger_framing_check)

        self.calibrate_btn = QPushButton("Calibrate Form")
        self.calibrate_btn.clicked.connect(self._start_calibration)

        self.reset_btn = QPushButton("Reset Set")
        self.reset_btn.clicked.connect(self._reset_set)

        self.save_btn = QPushButton("Save Session")
        self.save_btn.clicked.connect(self._save_session)

        ctrl_lay.addWidget(self.webcam_btn)
        ctrl_lay.addWidget(self.video_btn)
        ctrl_lay.addWidget(self.demo_btn)
        ctrl_lay.addWidget(self.stop_btn)
        ctrl_lay.addStretch()
        ctrl_lay.addWidget(self.framing_btn)
        ctrl_lay.addWidget(self.calibrate_btn)
        ctrl_lay.addWidget(self.reset_btn)
        ctrl_lay.addWidget(self.save_btn)

        # Row 2: Circuit Trainer, Voice Commands, and Visual Toggles
        ctrl_row2 = QHBoxLayout()
        ctrl_row2.setSpacing(8)
        ctrl_row2.addWidget(QLabel("Circuit:"))
        self.circuit_combo = QComboBox()
        for name in CIRCUIT_PRESETS:
            self.circuit_combo.addItem(name, name)
        self.circuit_btn = QPushButton("Start Circuit")
        self.circuit_btn.clicked.connect(self._toggle_circuit)

        self.voice_cmd_input = QLineEdit()
        self.voice_cmd_input.setPlaceholderText("Voice/Quick Cmd (e.g. 'switch to pushup', 'start demo', 'save')")
        self.voice_cmd_input.setMinimumWidth(250)
        self.voice_cmd_input.returnPressed.connect(self._run_text_command)

        self.mic_btn = QPushButton("Mic Cmds: Off")
        self.mic_btn.setCheckable(True)
        self.mic_btn.toggled.connect(self._toggle_voice_listener)

        self.ghost_cb = QCheckBox("Ghost Target")
        self.ghost_cb.setChecked(True)

        self.guide_cb = QCheckBox("Ref Guide")
        self.guide_cb.setChecked(True)
        self.guide_cb.toggled.connect(self._toggle_ref_guide)

        self.voice_cb = QCheckBox("Voice Coach")
        self.voice_cb.setChecked(True)
        self.voice_cb.toggled.connect(self.voice_coach.set_enabled)

        ctrl_row2.addWidget(self.circuit_combo)
        ctrl_row2.addWidget(self.circuit_btn)
        ctrl_row2.addWidget(self.voice_cmd_input, stretch=1)
        ctrl_row2.addWidget(self.mic_btn)
        ctrl_row2.addWidget(self.ghost_cb)
        ctrl_row2.addWidget(self.guide_cb)
        ctrl_row2.addWidget(self.voice_cb)

        ctrl_outer.addLayout(ctrl_lay)
        ctrl_outer.addLayout(ctrl_row2)
        layout.addWidget(controls)

        self.circuit_banner = QLabel("")
        self.circuit_banner.setVisible(False)
        self.circuit_banner.setStyleSheet(
            "background-color: #1D2C3A; border: 1px solid #3C6382; border-radius: 8px; "
            "padding: 7px 12px; color: #9AD4FF; font-weight: 600;"
        )
        layout.addWidget(self.circuit_banner)

        # Main splitter: Left Video Canvas (+ Ref Guide) + Right Explainable Correction Panel
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left Video + Ref Guide + KPI Strip + Symmetry Meter
        left_widget = QWidget()
        left_lay = QVBoxLayout(left_widget)
        left_lay.setContentsMargins(0, 0, 6, 0)
        left_lay.setSpacing(8)

        video_row = QHBoxLayout()
        video_row.setSpacing(8)
        self.video_label = QLabel("Select 'Start Webcam', 'Analyze Video', or 'Guided Demo (10 Reps)' to begin.")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMinimumSize(520, 390)
        self.video_label.setStyleSheet(
            "background-color: #0B0F14; border: 1px solid #263242; border-radius: 12px; color: #8BA0B8; font-size: 14px;"
        )
        self.guide_label = QLabel("IDEAL FORM GUIDE")
        self.guide_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.guide_label.setFixedWidth(230)
        self.guide_label.setMinimumHeight(390)
        self.guide_label.setStyleSheet(
            "background-color: #0B0F14; border: 1px solid #263242; border-radius: 12px; color: #7BE8C4; font-size: 12px;"
        )
        video_row.addWidget(self.video_label, stretch=1)
        video_row.addWidget(self.guide_label)
        left_lay.addLayout(video_row, stretch=1)

        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(8)
        self.reps_card = StatCard("REPETITIONS", "0", "Auto-counted")
        self.angle_card = StatCard("PRIMARY ANGLE", "-- deg", "Target range")
        self.score_card = StatCard("FORM SCORE", "100%", "Clean rep rate")
        self.streak_card = StatCard("CLEAN STREAK", "0", "Best: 0")
        self.ml_card = StatCard("ML QUALITY", "Ready", "Scikit-learn RF")
        kpi_row.addWidget(self.reps_card)
        kpi_row.addWidget(self.angle_card)
        kpi_row.addWidget(self.score_card)
        kpi_row.addWidget(self.streak_card)
        kpi_row.addWidget(self.ml_card)
        left_lay.addLayout(kpi_row)

        self.symmetry_meter = SymmetryBalanceMeter()
        left_lay.addWidget(self.symmetry_meter)

        # Right Explainable Exercise Correction Panel
        right_widget = QWidget()
        right_lay = QVBoxLayout(right_widget)
        right_lay.setContentsMargins(6, 0, 0, 0)
        right_lay.setSpacing(10)

        # Pillar 1 & 2 Card: Detect + Explain
        explain_card = QFrame()
        explain_card.setObjectName("Card")
        exp_lay = QVBoxLayout(explain_card)
        exp_lay.setContentsMargins(14, 12, 14, 12)
        exp_lay.setSpacing(8)

        p1_hdr = QLabel("1. DETECT FORM ISSUE")
        p1_hdr.setStyleSheet("color: #7BE8C4; font-size: 11px; font-weight: 700; letter-spacing: 0.8px;")
        self.detect_lbl = QLabel("Waiting for movement...")
        self.detect_lbl.setObjectName("CoachTitle")
        self.detect_lbl.setWordWrap(True)

        p2_hdr = QLabel("2. EXPLAIN HOW TO IMPROVE")
        p2_hdr.setStyleSheet("color: #7BE8C4; font-size: 11px; font-weight: 700; letter-spacing: 0.8px; margin-top: 6px;")
        self.improve_lbl = QLabel("Select an exercise and start webcam, video, or guided demo.")
        self.improve_lbl.setObjectName("CoachBody")
        self.improve_lbl.setWordWrap(True)

        self.rule_lbl = QLabel("")
        self.rule_lbl.setObjectName("SubtitleLabel")
        self.rule_lbl.setWordWrap(True)

        exp_lay.addWidget(p1_hdr)
        exp_lay.addWidget(self.detect_lbl)
        exp_lay.addWidget(p2_hdr)
        exp_lay.addWidget(self.improve_lbl)
        exp_lay.addWidget(self.rule_lbl)
        right_lay.addWidget(explain_card)

        # Pillar 3 Card: Track Improvement
        track_card = QFrame()
        track_card.setObjectName("Card")
        trk_lay = QVBoxLayout(track_card)
        trk_lay.setContentsMargins(14, 12, 14, 12)
        trk_lay.setSpacing(8)

        p3_hdr = QLabel("3. TRACK IMPROVEMENT ACROSS REPS")
        p3_hdr.setStyleSheet("color: #7BE8C4; font-size: 11px; font-weight: 700; letter-spacing: 0.8px;")
        self.trend_lbl = QLabel("Complete at least 2 reps to compare early vs recent form.")
        self.trend_lbl.setWordWrap(True)
        self.trend_lbl.setStyleSheet("color: #F4F8FC; font-weight: 600;")

        self.fatigue_lbl = QLabel("Tempo & Cue Response: Ready")
        self.fatigue_lbl.setObjectName("SubtitleLabel")
        self.fatigue_lbl.setWordWrap(True)

        self.rep_chart = RepImprovementChart()
        self.rep_feed = QListWidget()

        trk_lay.addWidget(p3_hdr)
        trk_lay.addWidget(self.trend_lbl)
        trk_lay.addWidget(self.fatigue_lbl)
        trk_lay.addWidget(self.rep_chart)
        trk_lay.addWidget(QLabel("Per-Rep Explainable Feedback Log:"))
        trk_lay.addWidget(self.rep_feed, stretch=1)
        right_lay.addWidget(track_card, stretch=1)

        splitter.addWidget(left_widget)
        splitter.addWidget(right_widget)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        layout.addWidget(splitter, stretch=1)
        return tab

    # ------------------------------------------------------------------ #
    # Actions & Sources                                                  #
    # ------------------------------------------------------------------ #
    def _refresh_user_header(self) -> None:
        self.user_lbl.setText(f"Athlete: {self.user.display_name} (@{self.user.username})")

    def _switch_account(self) -> None:
        dlg = AuthDialog(self.auth_service, self)
        if dlg.exec() and dlg.selected_user is not None:
            self.user = dlg.selected_user
            self.calibration = self.db.get_calibration(self.user.user_id)
            self.engine.set_calibration(self.calibration)
            self._refresh_user_header()
            self.history_view.set_user(self.user)
            self._reset_session_views()

    def _launch_exercise_from_rec(self, exercise_key: str) -> None:
        idx = self.exercise_combo.findData(exercise_key)
        if idx >= 0:
            self.exercise_combo.setCurrentIndex(idx)
        self.tabs.setCurrentIndex(0)

    def _on_exercise_changed(self) -> None:
        ex_key = self.exercise_combo.currentData()
        if isinstance(ex_key, str):
            self.engine.set_exercise(ex_key)
            self._reset_session_views()

    def _reset_set(self) -> None:
        self.engine.reset()
        self._reset_session_views()

    def _reset_session_views(self) -> None:
        spec = EXERCISES[self.engine.exercise]
        self._session_start_time = time.time()
        self._last_recorded_rep_index = 0
        self._demo_tick = 0
        self.snapshot_mgr.reset()
        self.reps_card.set_value("0", f"{spec.display_name} reps")
        self.angle_card.set_value("-- deg", spec.primary_angle_name)
        self.score_card.set_value("100%", "Ready")
        self.streak_card.set_value("0", "Best: 0")
        self.ml_card.set_value("Ready", f"Pose: {self.pose_detector.backend_name}")
        self.symmetry_meter.set_symmetry(100.0, 0.0, "Balanced (100%)")
        self._update_reference_guide(self.engine.exercise, "ready")
        self.detect_lbl.setText(f"Ready for {spec.display_name}")
        self.improve_lbl.setText(spec.summary)
        self.rule_lbl.setText(f"{self.calibration.notes}  |  Base: {spec.target_range_text}")
        self.trend_lbl.setText("Complete reps to compare early vs recent form (e.g. first 5 vs next 5 reps).")
        self.fatigue_lbl.setText("Tempo & Cue Response: Waiting for 4+ reps...")
        self.rep_chart.set_reps([])
        self.rep_feed.clear()

    def _toggle_ref_guide(self, checked: bool) -> None:
        self.guide_label.setVisible(checked)

    def _update_reference_guide(self, exercise: str, phase: str) -> None:
        if not self.guide_cb.isChecked():
            return
        guide_bgr = render_reference_guide_frame(exercise, phase, phase_tick=self._demo_tick, width=230, height=340)
        rgb = cv2.cvtColor(guide_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        self.guide_label.setPixmap(
            QPixmap.fromImage(qimg).scaled(
                self.guide_label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def _trigger_framing_check(self) -> None:
        if self._source_mode in ("webcam", "video", "demo"):
            self._framing_check_frames = 45
            self.detect_lbl.setText("Checking camera framing & viewing angle...")
            return
        status = check_camera_framing(generate_demo_landmarks(self.engine.exercise, 0.0), self.engine.exercise)
        QMessageBox.information(
            self,
            "Camera Framing Assistant",
            f"Framing Score: {status.score}%\n{status.guidance}\n\n"
            "Tip: Start Webcam first and click 'Check Framing' while standing in front of your camera.",
        )

    def _toggle_circuit(self) -> None:
        if self.circuit.state in ("working", "resting"):
            self.circuit.stop()
            self.circuit_btn.setText("Start Circuit")
            self.circuit_banner.setVisible(False)
            return

        preset = self.circuit_combo.currentData()
        if not isinstance(preset, str):
            return
        upd = self.circuit.start(preset)
        self.circuit_btn.setText("Stop Circuit")
        self.circuit_banner.setVisible(True)
        self.circuit_banner.setText(upd.status_text)
        if upd.switched_exercise:
            self._launch_exercise_from_rec(upd.switched_exercise)
        if upd.voice_cue:
            self.voice_coach.speak(upd.voice_cue)
        if self._source_mode == "idle":
            self._start_guided_demo()

    def _toggle_voice_listener(self, checked: bool) -> None:
        if checked:
            started = self.speech_listener.start()
            if started:
                self.mic_btn.setText("Mic Cmds: Listening")
                self.voice_coach.speak("Voice commands active.")
            else:
                self.mic_btn.setChecked(False)
                self.mic_btn.setText("Mic Cmds: Off")
                QMessageBox.information(
                    self,
                    "Windows Speech Pack Not Found",
                    "No Windows offline speech recognizer is installed on this PC.\n"
                    "You can still use the Quick Command Box right next to this button "
                    "(e.g. type 'switch to pushup', 'start demo', 'check framing', or 'save').",
                )
        else:
            self.speech_listener.stop()
            self.mic_btn.setText("Mic Cmds: Off")

    def _on_background_speech(self, transcript: str) -> None:
        self.voice_transcript_received.emit(transcript)

    def _run_text_command(self) -> None:
        text = self.voice_cmd_input.text().strip()
        if not text:
            return
        self.voice_cmd_input.clear()
        self.execute_voice_command(text)

    def execute_voice_command(self, transcript: str) -> bool:
        """Parse and execute a voice or quick-text command."""
        act = parse_voice_command(transcript)
        if act is None:
            self.detect_lbl.setText(f"Unknown command: '{transcript}'")
            return False

        if act.action == "start_webcam":
            self._start_webcam()
        elif act.action == "start_demo":
            self._start_guided_demo()
        elif act.action == "stop":
            self._stop_source()
        elif act.action == "reset":
            self._reset_set()
        elif act.action == "save":
            self._save_session()
        elif act.action == "calibrate":
            self._start_calibration()
        elif act.action == "check_framing":
            self._trigger_framing_check()
        elif act.action == "start_circuit":
            if self.circuit.state not in ("working", "resting"):
                self._toggle_circuit()
        elif act.action == "switch_exercise" and act.payload:
            self._launch_exercise_from_rec(act.payload)
            self.voice_coach.speak(f"Switched to {EXERCISES[act.payload].display_name}.")
        return True

    def _start_calibration(self) -> None:
        """Calibrate limb proportions and comfortable ROM from 20 live frames or test pose."""
        self.calibrator.reset()
        if self._source_mode in ("webcam", "video", "demo"):
            self._calibrating = True
            self.detect_lbl.setText("Calibrating body proportions & mobility (0/20 frames)...")
            self.voice_coach.speak("Perform one comfortable rep or hold still to calibrate your form.")
            return

        # If idle, run a quick proportion calibration over synthetic baseline and inform user
        for i in range(20):
            lms = generate_demo_landmarks(self.engine.exercise, i / 20.0, fault_mode=False)
            self.calibrator.add_frame(lms)
        self.calibration = self.calibrator.build_profile(self.engine.exercise)
        self.engine.set_calibration(self.calibration)
        self.db.save_calibration(self.user.user_id, self.calibration)
        self.rule_lbl.setText(self.calibration.notes)
        QMessageBox.information(
            self,
            "Form Calibrated",
            f"Saved personalized calibration for {self.user.display_name}:\n\n{self.calibration.notes}\n\n"
            "Tip: Click 'Calibrate Form' while Webcam is active to calibrate to your exact live camera pose!",
        )

    def _stop_source(self) -> None:
        self._timer.stop()
        if self._capture is not None:
            self._capture.release()
            self._capture = None
        self._source_mode = "idle"

    def _start_webcam(self) -> None:
        self._stop_source()
        if not self.pose_detector.ensure_ready():
            QMessageBox.warning(
                self,
                "Pose Detector Unavailable",
                f"MediaPipe Pose could not initialize: {self.pose_detector.init_error}\n"
                "You can still test with 'Run Guided Demo (10 Reps)'.",
            )
            return

        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            QMessageBox.warning(
                self,
                "Webcam Not Found",
                "No PC webcam could be opened. Try 'Analyze Video File' or 'Run Guided Demo (10 Reps)'.",
            )
            return
        self._capture = cap
        self._source_mode = "webcam"
        self._session_start_time = time.time()
        self._timer.start()

    def _start_video_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Workout Video",
            "",
            "Video Files (*.mp4 *.avi *.mov *.mkv);;All Files (*)",
        )
        if not path:
            return
        self._stop_source()
        if not self.pose_detector.ensure_ready():
            QMessageBox.warning(
                self,
                "Pose Detector Unavailable",
                f"MediaPipe Pose could not initialize: {self.pose_detector.init_error}",
            )
            return
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            QMessageBox.warning(self, "Video Error", "Could not open the selected video file.")
            return
        self._capture = cap
        self._video_path = path
        self._source_mode = "video"
        self._session_start_time = time.time()
        self._timer.start()

    def _start_guided_demo(self) -> None:
        """Run a 10-rep synthetic demo demonstrating 4/5 early issues improving to 2/5 later."""
        self._stop_source()
        self.engine.reset()
        self._reset_session_views()
        self._source_mode = "demo"
        self._demo_tick = 0
        self._timer.start()

    def _on_tick(self) -> None:
        if self._source_mode in ("webcam", "video"):
            if self._capture is None:
                self._stop_source()
                return
            ok, frame = self._capture.read()
            if not ok or frame is None:
                if self._source_mode == "video":
                    self._stop_source()
                    self.detect_lbl.setText("Video playback finished.")
                return
            if self._source_mode == "webcam":
                frame = cv2.flip(frame, 1)
            landmarks = self.pose_detector.detect(frame)
            analysis = self.engine.process_landmarks(landmarks)
            self._render_frame_and_update_ui(frame, landmarks, analysis)

        elif self._source_mode == "demo":
            frames_per_rep = 36
            rep_idx = self._demo_tick // frames_per_rep
            total_demo_reps = 10
            if rep_idx >= total_demo_reps:
                self._stop_source()
                self.voice_coach.speak("Demo complete. Notice how your form improved across the second five reps.")
                return

            phase_t = (self._demo_tick % frames_per_rep) / float(frames_per_rep)
            # First 5 reps: 4 faulty (0,1,2,3), 1 clean (4) -> 4 of first 5
            # Next 5 reps: 2 faulty (5,7), 3 clean (6,8,9) -> 2 of next 5
            fault_reps = {0, 1, 2, 3, 5, 7}
            fault_mode = rep_idx in fault_reps

            # For plank, advance simulated clock faster so each demo block represents 5s
            sim_time = self._demo_tick * (0.16 if self.engine.exercise == "plank" else 0.04)
            landmarks = generate_demo_landmarks(self.engine.exercise, phase_t, fault_mode=fault_mode)
            canvas = create_demo_canvas(800, 520)
            analysis = self.engine.process_landmarks(landmarks, timestamp=sim_time)
            self._render_frame_and_update_ui(canvas, landmarks, analysis)
            self._demo_tick += 1

    def _render_frame_and_update_ui(
        self,
        frame_bgr: np.ndarray,
        landmarks,
        analysis: FrameAnalysis,
    ) -> None:
        if self._calibrating and landmarks:
            self.calibrator.add_frame(landmarks)
            cnt = self.calibrator.sample_count
            self.detect_lbl.setText(f"Calibrating body proportions & mobility ({cnt}/20 frames)...")
            if cnt >= 20:
                self._calibrating = False
                self.calibration = self.calibrator.build_profile(self.engine.exercise)
                self.engine.set_calibration(self.calibration)
                self.db.save_calibration(self.user.user_id, self.calibration)
                self.rule_lbl.setText(self.calibration.notes)
                self.voice_coach.speak("Calibration complete. Your personal targets are active.")

        ml_label: Optional[str] = None
        ml_conf: Optional[float] = None
        ml_quality_text: Optional[str] = None
        if landmarks and len(landmarks) >= 33:
            pred = self.ml_classifier.predict(landmarks)
            ml_label = pred.predicted_exercise
            ml_conf = pred.confidence
            q_res = self.ml_classifier.evaluate_form_quality(analysis.exercise, landmarks)
            ml_quality_text = q_res.summary_text
            ml_disp = EXERCISES[ml_label].display_name if ml_label in EXERCISES else ml_label
            self.ml_card.set_value(f"{ml_disp} ({q_res.ml_quality_score:.0f}%)", q_res.summary_text, "#7CC4FF")

        annotated = draw_pose_overlay(
            frame_bgr,
            landmarks,
            analysis,
            ml_label,
            ml_conf,
            ml_quality_text=ml_quality_text,
            show_ghost=self.ghost_cb.isChecked(),
        )
        if analysis.is_visible and analysis.phase not in ("ready", "standing", "top plank", "extended"):
            self.snapshot_mgr.record_candidate_frame(annotated, force=analysis.is_worst_moment)

        rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg).scaled(
            self.video_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.video_label.setPixmap(pixmap)

        # Update KPI cards, Streak, Symmetry Meter, and Reference Guide
        spec = EXERCISES[analysis.exercise]
        clean_rate = self.engine.tracker.overall_clean_rate()
        self.reps_card.set_value(str(analysis.rep_count), f"Phase: {analysis.phase}")
        self.angle_card.set_value(f"{analysis.primary_angle:.0f} deg", spec.primary_angle_name)
        score_color = "#4AE3B5" if analysis.form_score >= 80 else "#FFB86C" if analysis.form_score >= 60 else "#FF6B6B"
        self.score_card.set_value(f"{analysis.form_score:.0f}%", f"{clean_rate:.0f}% clean reps", score_color)
        streak_color = "#FFD580" if analysis.clean_streak >= 3 else "#4AE3B5"
        self.streak_card.set_value(str(analysis.clean_streak), f"Best: {analysis.best_clean_streak}", streak_color)
        self.symmetry_meter.set_symmetry(analysis.symmetry_pct, analysis.symmetry_bias, analysis.symmetry_label)
        self._update_reference_guide(analysis.exercise, analysis.phase)

        # Camera framing setup check (either requested or automatic warning when clipped/unframed)
        if self._framing_check_frames > 0:
            self._framing_check_frames -= 1
            fr = check_camera_framing(landmarks, analysis.exercise)
            self.detect_lbl.setText(f"Framing ({fr.score}%): {fr.guidance}")
            self.detect_lbl.setStyleSheet(
                f"font-size: 15px; font-weight: 700; color: {'#4AE3B5' if fr.is_ready else '#FFB86C'};"
            )
            if not fr.is_ready:
                self.improve_lbl.setText(" | ".join(fr.issues))
        elif analysis.live_issues:
            top = analysis.live_issues[0]
            self.detect_lbl.setText(f"Issue Detected: {top.title} ({top.observed_value:.0f} vs {top.reference_range})")
            self.detect_lbl.setStyleSheet("font-size: 15px; font-weight: 700; color: #FF8A7A;")
            self.improve_lbl.setText(f"{top.detection_summary}\nAction: {top.improvement_tip}")
        else:
            self.detect_lbl.setText(analysis.status_message)
            self.detect_lbl.setStyleSheet("font-size: 15px; font-weight: 700; color: #4AE3B5;")
            self.improve_lbl.setText(analysis.coach_message)

        # Guided Circuit progression
        if self.circuit.state in ("working", "resting"):
            upd = self.circuit.update(analysis.rep_count)
            if upd is not None:
                self.circuit_banner.setText(upd.status_text)
                if upd.voice_cue:
                    self.voice_coach.speak(upd.voice_cue)
                if upd.switched_exercise:
                    self._launch_exercise_from_rec(upd.switched_exercise)
                    self._demo_tick = 0
                if upd.state == "completed":
                    self.circuit_btn.setText("Start Circuit")

        # Voice cue
        if analysis.voice_prompt:
            self.voice_coach.speak(analysis.voice_prompt)

        # Update Pillar 3 on completed reps
        if analysis.last_completed_rep is not None and analysis.last_completed_rep.rep_index > self._last_recorded_rep_index:
            rep = analysis.last_completed_rep
            self._last_recorded_rep_index = rep.rep_index
            snap_path = self.snapshot_mgr.finalize_rep_snapshot(
                rep.rep_index,
                self.engine.exercise,
                has_issue=not rep.is_clean,
            )
            tempo_tag = f" ({rep.eccentric_sec:.1f}s down)" if rep.eccentric_sec > 0.05 else ""
            if rep.is_clean:
                entry = f"Rep #{rep.rep_index} [CLEAN - {rep.form_score:.0f}%{tempo_tag}] Great alignment & depth."
            else:
                first_issue = rep.issues[0]
                snap_tag = " [Snapshot Saved]" if snap_path else ""
                entry = (
                    f"Rep #{rep.rep_index} [ISSUE - {rep.form_score:.0f}%{tempo_tag}]{snap_tag} "
                    f"{first_issue.title}: {first_issue.improvement_tip}"
                )
            self.rep_feed.insertItem(0, entry)
            self.rep_chart.set_reps(self.engine.tracker.reps)

            if analysis.improvement_trends:
                lines = [t.summary_text for t in analysis.improvement_trends[:2]]
                self.trend_lbl.setText("\n".join(lines))

            extra_insights = []
            if analysis.fatigue_insight is not None:
                extra_insights.append(analysis.fatigue_insight.summary_text)
            if analysis.cue_stats:
                extra_insights.append(analysis.cue_stats[0].summary_text)
            if extra_insights:
                self.fatigue_lbl.setText(" | ".join(extra_insights))

    def _save_session(self) -> None:
        reps = self.engine.tracker.reps
        if not reps:
            QMessageBox.information(self, "Nothing to Save", "Complete at least 1 repetition before saving.")
            return

        trends = self.engine.tracker.compute_trends()
        note = trends[0].summary_text if trends else f"{sum(1 for r in reps if r.is_clean)}/{len(reps)} clean reps"
        fatigue = self.engine.tracker.compute_fatigue_drift()
        fatigue_note = fatigue.summary_text if fatigue else ""
        cue_stats = self.engine.tracker.compute_cue_effectiveness()
        duration = max(1.0, time.time() - self._session_start_time)

        self.db.save_workout_session(
            user_id=self.user.user_id,
            exercise=self.engine.exercise,
            reps=reps,
            duration_seconds=duration,
            improvement_note=note,
            fatigue_note=fatigue_note,
            cue_stats=cue_stats,
            rep_snapshots=self.snapshot_mgr.all_snapshots(),
        )
        synced = False
        if self.firebase.is_configured:
            synced = self.firebase.sync_session_summary(
                self.user.username,
                {
                    "exercise": self.engine.exercise,
                    "total_reps": len(reps),
                    "clean_reps": sum(1 for r in reps if r.is_clean),
                    "avg_form_score": self.engine.tracker.average_form_score(),
                    "improvement_note": note,
                },
            )
        self.history_view.refresh()
        extra = " (Synced to Firebase)" if synced else " (Saved to local SQLite)"
        QMessageBox.information(
            self,
            "Workout Saved",
            f"Saved {len(reps)} {EXERCISES[self.engine.exercise].display_name} reps{extra}.\n\n{note}",
        )

    def closeEvent(self, event) -> None:  # noqa: N802
        self._stop_source()
        self.speech_listener.stop()
        self.pose_detector.close()
        self.voice_coach.shutdown()
        super().closeEvent(event)
