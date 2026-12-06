"""Tests for Scikit-learn exercise classifier."""

from pathlib import Path

from trueform.config import EXERCISE_ORDER
from trueform.core.explainable_engine import generate_demo_landmarks
from trueform.core.ml_classifier import ExerciseMLClassifier


def test_ml_classifier_recognizes_exercises(tmp_path: Path) -> None:
    clf = ExerciseMLClassifier(model_path=tmp_path / "rf.pkl")
    for ex in EXERCISE_ORDER:
        lms = generate_demo_landmarks(ex, phase_t=0.5, fault_mode=False)
        pred = clf.predict(lms)
        assert pred.predicted_exercise in EXERCISE_ORDER
        assert pred.confidence > 0.3
        # Top-2 should always contain the true exercise on peak pose
        ranked = sorted(pred.class_probabilities.items(), key=lambda kv: -kv[1])
        assert ex in [ranked[0][0], ranked[1][0]]
