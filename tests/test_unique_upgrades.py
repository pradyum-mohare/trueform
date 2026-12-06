"""Tests for all 7 unique TrueForm upgrades: calibration, ghost pose, snapshots, tempo/fatigue, cue stats, ML quality, and report export."""

from __future__ import annotations

from pathlib import Path

from trueform.core.calibration import BodyCalibrator, CalibrationProfile
from trueform.core.explainable_engine import (
    ExplainableExerciseEngine,
    generate_demo_landmarks,
)
from trueform.core.ml_classifier import ExerciseMLClassifier
from trueform.core.visualizer import create_demo_canvas, draw_pose_overlay
from trueform.services.auth import AuthService
from trueform.services.database import Database
from trueform.services.report_exporter import export_session_report_html
from trueform.services.snapshots import SnapshotManager


def test_calibration_and_adaptive_engine(tmp_path: Path) -> None:
    cal = BodyCalibrator()
    for i in range(12):
        assert cal.add_frame(generate_demo_landmarks("squat", i / 12.0, fault_mode=False))
    profile = cal.build_profile("squat")
    assert 0.65 <= profile.femur_torso_ratio <= 1.55

    db = Database(db_path=tmp_path / "cal.db")
    user = AuthService(db).ensure_demo_user()
    custom = CalibrationProfile(femur_torso_ratio=1.22, squat_target_knee=102.0, squat_max_lean=48.0, notes="Custom")
    db.save_calibration(user.user_id, custom)
    loaded = db.get_calibration(user.user_id)
    assert loaded.squat_target_knee == 102.0
    assert loaded.squat_max_lean == 48.0

    engine = ExplainableExerciseEngine("squat", calibration=loaded)
    assert engine.calibration.squat_target_knee == 102.0


def test_tempo_fatigue_drift_and_cue_effectiveness() -> None:
    engine = ExplainableExerciseEngine("squat")
    now = 0.0
    # 3 slow clean reps (eccentric ~1.2s)
    for _ in range(3):
        for i in range(24):
            lms = generate_demo_landmarks("squat", i / 24.0, fault_mode=False)
            engine.process_landmarks(lms, timestamp=now)
            now += 0.10
    # 1 faulty rep triggering a cue, then 3 rushed faulty reps (eccentric ~0.35s)
    for _ in range(4):
        for i in range(24):
            lms = generate_demo_landmarks("squat", i / 24.0, fault_mode=True)
            engine.process_landmarks(lms, timestamp=now)
            now += 0.03
    engine.process_landmarks(generate_demo_landmarks("squat", 0.0, False), timestamp=now)

    fatigue = engine.tracker.compute_fatigue_drift()
    assert fatigue is not None
    assert fatigue.is_fatiguing is True
    assert "Fatigue drift detected" in fatigue.summary_text

    # Now test cue effectiveness: 1 faulty rep followed by 2 clean reps
    engine2 = ExplainableExerciseEngine("squat")
    t = 0.0
    for fault in (True, False, False):
        for i in range(24):
            engine2.process_landmarks(generate_demo_landmarks("squat", i / 24.0, fault_mode=fault), timestamp=t)
            t += 0.06
    engine2.process_landmarks(generate_demo_landmarks("squat", 0.0, False), timestamp=t)
    cues = engine2.tracker.compute_cue_effectiveness()
    assert len(cues) >= 1
    assert cues[0].effectiveness_pct == 100.0


def test_ml_form_quality_regression_and_ghost_overlay(tmp_path: Path) -> None:
    clf = ExerciseMLClassifier(model_path=tmp_path / "rf_v2.pkl")
    clean_lms = generate_demo_landmarks("squat", phase_t=0.5, fault_mode=False)
    fault_lms = generate_demo_landmarks("squat", phase_t=0.5, fault_mode=True)

    q_clean = clf.evaluate_form_quality("squat", clean_lms)
    q_fault = clf.evaluate_form_quality("squat", fault_lms)
    assert q_clean.ml_quality_score > q_fault.ml_quality_score
    assert len(q_fault.top_factor) > 0

    engine = ExplainableExerciseEngine("squat")
    analysis = engine.process_landmarks(fault_lms, timestamp=1.0)
    canvas = create_demo_canvas(640, 400)
    annotated = draw_pose_overlay(
        canvas,
        fault_lms,
        analysis,
        ml_quality_text=q_fault.summary_text,
        show_ghost=True,
    )
    assert annotated.shape == (400, 640, 3)


def test_mistake_snapshots_and_html_report_export(tmp_path: Path) -> None:
    db = Database(db_path=tmp_path / "rep_snap.db")
    user = AuthService(db).ensure_demo_user()
    snap_mgr = SnapshotManager(snapshots_dir=tmp_path / "snaps")
    engine = ExplainableExerciseEngine("squat")

    t = 0.0
    for rep_idx, fault in enumerate((True, False), start=1):
        for i in range(24):
            lms = generate_demo_landmarks("squat", i / 24.0, fault_mode=fault)
            res = engine.process_landmarks(lms, timestamp=t)
            canvas = create_demo_canvas(480, 320)
            annotated = draw_pose_overlay(canvas, lms, res, show_ghost=True)
            if res.is_visible and res.phase != "standing":
                snap_mgr.record_candidate_frame(annotated, force=res.is_worst_moment)
            if res.last_completed_rep is not None:
                snap_mgr.finalize_rep_snapshot(
                    res.last_completed_rep.rep_index,
                    "squat",
                    has_issue=not res.last_completed_rep.is_clean,
                )
            t += 0.06
    res = engine.process_landmarks(generate_demo_landmarks("squat", 0.0, False), timestamp=t)
    if res.last_completed_rep is not None:
        snap_mgr.finalize_rep_snapshot(res.last_completed_rep.rep_index, "squat", has_issue=not res.last_completed_rep.is_clean)

    snaps = snap_mgr.all_snapshots()
    assert 1 in snaps and snaps[1].exists()
    assert 2 not in snaps  # Clean rep should not save a mistake snapshot

    sess_id = db.save_workout_session(
        user_id=user.user_id,
        exercise="squat",
        reps=engine.tracker.reps,
        duration_seconds=12.0,
        improvement_note="1 of first 1 faulty, then 0 of next 1",
        fatigue_note="Controlled tempo",
        cue_stats=engine.tracker.compute_cue_effectiveness(),
        rep_snapshots=snaps,
    )
    db_snaps = db.get_session_issue_snapshots(sess_id)
    assert len(db_snaps) >= 1
    assert db_snaps[0].snapshot_path == str(snaps[1])

    session_summary = db.get_user_sessions(user.user_id)[0]
    report_path = export_session_report_html(db, user, session_summary, output_dir=tmp_path / "reports")
    assert report_path.exists()
    html_text = report_path.read_text(encoding="utf-8")
    assert "Explainable Workout Report Card" in html_text
    assert "data:image/jpeg;base64," in html_text
    assert "<svg" in html_text
