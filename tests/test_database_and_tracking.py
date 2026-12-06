"""Tests for SQLite auth, workout history, cross-session tracking, and recommendations."""

from pathlib import Path

from trueform.core.explainable_engine import ExplainableExerciseEngine, generate_demo_landmarks
from trueform.services.auth import AuthError, AuthService
from trueform.services.database import Database
from trueform.services.recommendations import generate_recommendations


def test_auth_database_and_recommendations(tmp_path: Path) -> None:
    db = Database(db_path=tmp_path / "test.db")
    auth = AuthService(db)

    user = auth.register("prady", "Pradyumna", "secret123", "Squat & Mobility")
    assert user.username == "prady"
    assert auth.login("prady", "secret123").user_id == user.user_id

    try:
        auth.login("prady", "wrong")
        raise AssertionError("Expected AuthError")
    except AuthError:
        pass

    # Simulate two squat sessions showing improvement
    for fault_flags in ([True, True, False], [False, False, False]):
        engine = ExplainableExerciseEngine("squat")
        tick = 0
        for fault in fault_flags:
            for i in range(24):
                lms = generate_demo_landmarks("squat", i / 24.0, fault_mode=fault)
                engine.process_landmarks(lms, timestamp=tick * 0.05)
                tick += 1
        engine.process_landmarks(generate_demo_landmarks("squat", 0.0, False), timestamp=tick * 0.05)
        db.save_workout_session(user.user_id, "squat", engine.tracker.reps, duration_seconds=18.0)

    sessions = db.get_user_sessions(user.user_id)
    assert len(sessions) == 2
    cross = db.get_cross_session_improvement(user.user_id, "squat")
    assert cross is not None and "rose" in cross

    recs = generate_recommendations(db, user.user_id)
    assert len(recs) >= 2
