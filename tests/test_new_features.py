"""Tests for Circuit Timer, Camera Framing, Symmetry Meter, Streaks, Reference Guide, Multi-Session Trends, CSV Export, and Voice Commands."""

from __future__ import annotations

import csv
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from trueform.config import EXERCISE_ORDER
from trueform.core.angles import LANDMARK_INDEX, Landmark
from trueform.core.explainable_engine import ExplainableExerciseEngine, generate_demo_landmarks
from trueform.core.framing import check_camera_framing
from trueform.core.pose_detector import PoseDetector
from trueform.core.visualizer import render_reference_guide_frame
from trueform.services.auth import AuthService
from trueform.services.circuit import CircuitRunner
from trueform.services.csv_exporter import export_user_telemetry_csv
from trueform.services.database import Database
from trueform.services.voice import VoiceCoach
from trueform.services.voice_commands import parse_voice_command
from trueform.ui.main_window import MainWindow


def test_circuit_runner_transitions_and_rest_timer() -> None:
    runner = CircuitRunner()
    upd0 = runner.start("Quick Full-Body", now=100.0)
    assert upd0.active_exercise == "squat"
    assert upd0.state == "working"

    # Not yet at target reps (5)
    upd1 = runner.update(3, now=105.0)
    assert upd1 is not None and upd1.state == "working"

    # Hit target reps -> resting (15s)
    upd2 = runner.update(5, now=110.0)
    assert upd2 is not None and upd2.state == "resting" and upd2.rest_remaining == 15

    # 5s left -> voice countdown
    upd3 = runner.update(5, now=120.0)
    assert upd3 is not None and upd3.rest_remaining == 5 and upd3.voice_cue == "5 seconds"

    # Rest complete -> switch to pushup
    upd4 = runner.update(5, now=125.5)
    assert upd4 is not None and upd4.state == "working" and upd4.switched_exercise == "pushup"


def test_camera_framing_checks() -> None:
    assert not check_camera_framing(None, "squat").is_ready

    clean = generate_demo_landmarks("squat", 0.0)
    assert check_camera_framing(clean, "squat").is_ready

    # Clipped ankles near bottom
    clipped = list(clean)
    clipped[LANDMARK_INDEX["left_ankle"]] = Landmark(0.45, 0.99, 0.0, 0.99)
    st_clip = check_camera_framing(clipped, "squat")
    assert not st_clip.is_ready
    assert any("bottom edge" in msg for msg in st_clip.issues)

    # Plank facing front-on instead of sideways
    front_plank = list(clean)
    front_plank[LANDMARK_INDEX["left_shoulder"]] = Landmark(0.35, 0.3, 0.0, 0.99)
    front_plank[LANDMARK_INDEX["right_shoulder"]] = Landmark(0.65, 0.3, 0.0, 0.99)
    front_plank[LANDMARK_INDEX["left_ankle"]] = Landmark(0.42, 0.85, 0.0, 0.99)
    st_plank = check_camera_framing(front_plank, "plank")
    assert not st_plank.is_ready
    assert any("sideways" in msg for msg in st_plank.issues)


def test_symmetry_clean_streak_and_reference_guide() -> None:
    engine = ExplainableExerciseEngine("squat")
    t = 0.0
    for fault in (False, False, False, True, False):
        for i in range(24):
            res = engine.process_landmarks(generate_demo_landmarks("squat", i / 24.0, fault_mode=fault), timestamp=t)
            t += 0.05
    res = engine.process_landmarks(generate_demo_landmarks("squat", 0.0, False), timestamp=t)
    assert res.best_clean_streak == 3
    assert res.clean_streak == 1
    assert 0.0 <= res.symmetry_pct <= 100.0

    for ex in EXERCISE_ORDER:
        guide = render_reference_guide_frame(ex, "descending", phase_tick=5, width=200, height=180)
        assert guide.shape == (180, 200, 3)


def test_multisesion_trends_milestones_and_csv_export(tmp_path: Path) -> None:
    db = Database(db_path=tmp_path / "hist.db")
    user = AuthService(db).ensure_demo_user()

    for fault_flags in ([True, True, False], [False, False, False]):
        eng = ExplainableExerciseEngine("squat")
        t = 0.0
        for f in fault_flags:
            for i in range(24):
                eng.process_landmarks(generate_demo_landmarks("squat", i / 24.0, fault_mode=f), timestamp=t)
                t += 0.05
        eng.process_landmarks(generate_demo_landmarks("squat", 0.0, False), timestamp=t)
        db.save_workout_session(user.user_id, "squat", eng.tracker.reps, duration_seconds=15.0)

    series = db.get_exercise_trend_series(user.user_id, exercise="squat")
    assert len(series) == 2
    assert series[1].clean_pct > series[0].clean_pct

    miles = db.get_user_milestones(user.user_id)
    assert miles.total_sessions == 2
    assert miles.total_reps == 6
    assert miles.best_clean_streak >= 4
    assert "squat" in miles.personal_bests

    csv_path = export_user_telemetry_csv(db, user, output_dir=tmp_path / "exports")
    assert csv_path.exists()
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert len(rows) == 7  # header + 6 reps


def test_voice_command_parser_and_mainwindow_dispatch(tmp_path: Path) -> None:
    assert parse_voice_command("switch to bicep curls") is not None
    assert parse_voice_command("switch to bicep curls").payload == "bicep_curl"
    assert parse_voice_command("check framing").action == "check_framing"
    assert parse_voice_command("start circuit").action == "start_circuit"

    app = QApplication.instance() or QApplication([])
    db = Database(db_path=tmp_path / "cmd_ui.db")
    auth = AuthService(db)
    win = MainWindow(
        db=db,
        auth_service=auth,
        user=auth.ensure_demo_user(),
        pose_detector=PoseDetector(lazy=True),
        voice_coach=VoiceCoach(enabled=False),
    )
    assert win.execute_voice_command("switch to push up")
    assert win.engine.exercise == "pushup"
    assert win.execute_voice_command("start demo")
    for _ in range(10):
        win._on_tick()
    assert win.execute_voice_command("stop workout")
    win.close()
    app.processEvents()
