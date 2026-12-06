"""End-to-end smoke tests for PySide6 MainWindow Guided Demo and FastAPI endpoints."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from trueform.api.server import AnalyzeRequest, LandmarkPayload, analyze_landmarks, health, list_exercises
from trueform.core.explainable_engine import generate_demo_landmarks
from trueform.core.pose_detector import PoseDetector
from trueform.services.auth import AuthService
from trueform.services.database import Database
from trueform.services.voice import VoiceCoach
from trueform.ui.main_window import MainWindow


def test_mainwindow_guided_demo_flow(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    db = Database(db_path=tmp_path / "ui_test.db")
    auth = AuthService(db)
    user = auth.ensure_demo_user()
    detector = PoseDetector(lazy=True)
    voice = VoiceCoach(enabled=False)

    win = MainWindow(db=db, auth_service=auth, user=user, pose_detector=detector, voice_coach=voice)
    win._start_guided_demo()

    # Step through 10 demo reps (36 frames/rep * 10 = 360) + 2 extra ticks to close final rep
    for _ in range(362):
        win._on_tick()

    assert win.engine.rep_count == 10
    assert win.rep_feed.count() == 10
    assert "4 of the first 5 reps, then 2 of the next 5" in win.trend_lbl.text()

    win.close()
    app.processEvents()


def test_fastapi_endpoints() -> None:
    assert health()["status"] == "ok"
    exercises = list_exercises()
    assert len(exercises) == 5

    lms = generate_demo_landmarks("squat", phase_t=0.5, fault_mode=True)
    req = AnalyzeRequest(
        session_key="pytest_sess",
        exercise="squat",
        landmarks=[LandmarkPayload(x=p.x, y=p.y, z=p.z, visibility=p.visibility) for p in lms],
    )
    res = analyze_landmarks(req)
    assert res["exercise"] == "squat"
    assert "primary_angle" in res
