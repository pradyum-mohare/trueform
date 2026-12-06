"""Scikit-learn exercise recognition and form-quality scoring model."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from trueform.config import EXERCISE_ORDER, MODELS_DIR, ensure_directories
from trueform.core.angles import Landmark, extract_pose_feature_vector


@dataclass(frozen=True)
class MLPrediction:
    """Output from the ML pose classifier and quality estimator."""

    predicted_exercise: str
    confidence: float
    class_probabilities: Dict[str, float]


def _generate_training_samples(samples_per_class: int = 240, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Generate biomechanical feature vectors covering all 5 exercises across phase variations."""
    rng = np.random.default_rng(seed)
    X_list = []
    y_list = []

    def add_samples(label: str, base_fn) -> None:
        for _ in range(samples_per_class):
            vec = base_fn(rng)
            noise = rng.normal(0.0, 0.035, size=vec.shape)
            X_list.append(np.clip(vec + noise, 0.0, 1.5))
            y_list.append(label)

    # Feature order (14 dims):
    # [l_knee, r_knee, l_elbow, r_elbow, l_hip, r_hip, l_sh, r_sh,
    #  torso_lean, body_horiz, body_align, knee_diff, ankle_spread, hip_height_ratio]

    def squat_vec(r):
        phase = r.uniform(0.35, 1.0)  # standing -> deep squat
        knee = (175 - phase * 95) / 180.0
        hip = (175 - phase * 100) / 180.0
        lean = (12 + phase * 24) / 90.0
        return np.array([knee, knee, 0.85, 0.85, hip, hip, 0.25, 0.25, lean, 0.12, 0.72, 0.03, 0.22, 0.45], dtype=np.float32)

    def pushup_vec(r):
        phase = r.uniform(0.0, 1.0)
        elbow = (170 - phase * 85) / 180.0
        sh = (45 - phase * 20) / 180.0
        return np.array([0.96, 0.96, elbow, elbow, 0.95, 0.95, sh, sh, 0.88, 0.88, 0.96, 0.02, 0.08, 0.18], dtype=np.float32)

    def lunge_vec(r):
        phase = r.uniform(0.3, 1.0)
        front_k = (170 - phase * 80) / 180.0
        back_k = (170 - phase * 75) / 180.0
        if r.random() < 0.5:
            lk, rk = front_k, back_k
        else:
            lk, rk = back_k, front_k
        return np.array([lk, rk, 0.88, 0.88, 0.62, 0.88, 0.18, 0.18, 0.18, 0.18, 0.82, 0.06, 0.42, 0.46], dtype=np.float32)

    def plank_vec(r):
        return np.array([0.97, 0.97, 0.50, 0.50, 0.96, 0.96, 0.48, 0.48, 0.92, 0.90, 0.97, 0.02, 0.07, 0.16], dtype=np.float32)

    def curl_vec(r):
        phase = r.uniform(0.0, 1.0)
        elbow = (165 - phase * 125) / 180.0
        return np.array([0.97, 0.97, elbow, elbow, 0.96, 0.96, 0.12, 0.12, 0.08, 0.08, 0.97, 0.02, 0.16, 0.54], dtype=np.float32)

    generators = {
        "squat": squat_vec,
        "pushup": pushup_vec,
        "lunge": lunge_vec,
        "plank": plank_vec,
        "bicep_curl": curl_vec,
    }
    for ex_name in EXERCISE_ORDER:
        add_samples(ex_name, generators[ex_name])

    return np.vstack(X_list), np.array(y_list)


class ExerciseMLClassifier:
    """Lightweight Scikit-learn classifier for exercise identification & confidence."""

    def __init__(self, model_path: Optional[Path] = None) -> None:
        ensure_directories()
        self.model_path = model_path or (MODELS_DIR / "exercise_rf.pkl")
        self.pipeline: Pipeline = self._load_or_train()

    def _load_or_train(self) -> Pipeline:
        if self.model_path.exists():
            try:
                with self.model_path.open("rb") as f:
                    loaded = pickle.load(f)
                if isinstance(loaded, Pipeline):
                    return loaded
            except Exception:
                pass
        return self.train_and_save()

    def train_and_save(self) -> Pipeline:
        """Train RandomForest pose classifier on biomechanical vectors and persist it."""
        X, y = _generate_training_samples()
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=120,
                        max_depth=10,
                        random_state=42,
                        n_jobs=1,
                    ),
                ),
            ]
        )
        pipe.fit(X, y)
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        with self.model_path.open("wb") as f:
            pickle.dump(pipe, f)
        return pipe

    def predict(self, landmarks: Sequence[Landmark]) -> MLPrediction:
        """Predict the active exercise and confidence from 33 pose landmarks."""
        features = extract_pose_feature_vector(landmarks).reshape(1, -1)
        probs = self.pipeline.predict_proba(features)[0]
        classes = list(self.pipeline.classes_)
        prob_map = {cls: float(p) for cls, p in zip(classes, probs)}
        best_idx = int(np.argmax(probs))
        return MLPrediction(
            predicted_exercise=classes[best_idx],
            confidence=float(probs[best_idx]),
            class_probabilities=prob_map,
        )
