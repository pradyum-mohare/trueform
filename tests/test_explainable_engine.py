"""Tests for Explainable Exercise Correction: Detect -> Explain -> Track Improvement."""

from trueform.config import EXERCISE_ORDER
from trueform.core.explainable_engine import (
    ExplainableExerciseEngine,
    generate_demo_landmarks,
)


def _run_reps(engine: ExplainableExerciseEngine, fault_flags: list[bool]) -> None:
    frames_per_rep = 30
    tick = 0
    for fault in fault_flags:
        for i in range(frames_per_rep):
            t = i / float(frames_per_rep)
            lms = generate_demo_landmarks(engine.exercise, t, fault_mode=fault)
            sim_time = tick * (0.20 if engine.exercise == "plank" else 0.05)
            engine.process_landmarks(lms, timestamp=sim_time)
            tick += 1
    # Final neutral frame to close the last rep cleanly
    lms = generate_demo_landmarks(engine.exercise, 0.0, fault_mode=False)
    engine.process_landmarks(lms, timestamp=tick * 0.20)


def test_squat_detect_explain_and_track_4_of_5_then_2_of_5() -> None:
    engine = ExplainableExerciseEngine("squat")
    # First 5 reps: 4 faulty, 1 clean; Next 5 reps: 2 faulty, 3 clean
    pattern = [True, True, True, True, False, True, False, True, False, False]
    _run_reps(engine, pattern)

    assert engine.rep_count == 10
    trends = engine.tracker.compute_trends()
    assert len(trends) >= 1

    depth_trend = next(t for t in trends if t.issue_code == "insufficient_depth")
    assert depth_trend.early_count == 4
    assert depth_trend.early_total == 5
    assert depth_trend.recent_count == 2
    assert depth_trend.recent_total == 5
    assert "4 of the first 5 reps, then 2 of the next 5" in depth_trend.summary_text
    assert "improving!" in depth_trend.summary_text


def test_all_five_exercises_count_reps_and_detect_faults() -> None:
    for ex in EXERCISE_ORDER:
        engine = ExplainableExerciseEngine(ex)
        _run_reps(engine, [False, True])
        assert engine.rep_count >= 2, f"Expected >=2 reps/intervals for {ex}"
        clean_rep = engine.tracker.reps[0]
        faulty_rep = engine.tracker.reps[1]
        assert clean_rep.is_clean, f"Expected clean first rep for {ex}, got {clean_rep.issues}"
        assert not faulty_rep.is_clean, f"Expected faulty second rep for {ex}"
        assert len(faulty_rep.issues[0].improvement_tip) > 10
