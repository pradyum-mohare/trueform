"""Scikit-learn exercise recognition, ML form-quality regression, and feature attribution."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from trueform.config import EXERCISE_ORDER, MODELS_DIR, ensure_directories
from trueform.core.angles import Landmark, extract_pose_feature_vector

FEATURE_LABELS: Tuple[str, ...] = (
    "Left Knee Angle",
    "Right Knee Angle",
    "Left Elbow Angle",
    "Right Elbow Angle",
    "Left Hip Angle",
    "Right Hip Angle",
    "Left Shoulder Angle",
    "Right Shoulder Angle",
    "Torso Lean",
    "Body Horizontal",
    "Body Alignment",
    "Knee Symmetry",
    "Stance Width",
    "Hip Height Ratio",
)

# Which features matter most when attributing form deviations for each exercise
EXERCISE_RELEVANT_FEATURES: Dict[str, Tuple[int, ...]] = {
    "squat": (0, 1, 8, 11, 13),
    "pushup": (2, 3, 10, 13),
    "lunge": (0, 1, 8, 12),
    "plank": (6, 7, 10, 13),
    "bicep_curl": (2, 3, 6, 7, 8),
}


@dataclass(frozen=True)
class MLPrediction:
    """Output from the ML pose classifier."""

    predicted_exercise: str
    confidence: float
    class_probabilities: Dict[str, float]


@dataclass(frozen=True)
class FormQualityMLResult:
    """Output from the ML form-quality regressor and centroid attribution."""

    ml_quality_score: float
    top_factor: str
    z_deviation: float
    summary_text: str


def _generate_training_samples(
    samples_per_class: int = 240,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Generate biomechanical feature vectors + quality labels for all 5 exercises."""
    rng = np.random.default_rng(seed)
    X_list: List[np.ndarray] = []
    y_list: List[str] = []
    quality_data: Dict[str, List[Tuple[np.ndarray, float, bool]]] = {ex: [] for ex in EXERCISE_ORDER}

    def squat_vec(r, faulty: bool) -> Tuple[np.ndarray, float]:
        phase = r.uniform(0.35, 1.0)
        depth_scale = r.uniform(0.45, 0.70) if faulty else 1.0
        knee = (175 - phase * 95 * depth_scale) / 180.0
        hip = (175 - phase * 100 * depth_scale) / 180.0
        lean_extra = r.uniform(16.0, 28.0) if faulty else 0.0
        lean = (12 + phase * 22 + lean_extra) / 90.0
        diff = r.uniform(0.10, 0.18) if faulty else 0.03
        vec = np.array([knee, knee, 0.85, 0.85, hip, hip, 0.25, 0.25, lean, 0.12, 0.72, diff, 0.22, 0.45], dtype=np.float32)
        score = r.uniform(52.0, 74.0) if faulty else r.uniform(86.0, 99.0)
        return vec, score

    def pushup_vec(r, faulty: bool) -> Tuple[np.ndarray, float]:
        phase = r.uniform(0.0, 1.0)
        depth_scale = r.uniform(0.45, 0.70) if faulty else 1.0
        elbow = (170 - phase * 85 * depth_scale) / 180.0
        sh = (45 - phase * 20) / 180.0
        align = r.uniform(0.76, 0.86) if faulty else r.uniform(0.94, 0.99)
        vec = np.array([0.96, 0.96, elbow, elbow, 0.95, 0.95, sh, sh, 0.88, 0.88, align, 0.02, 0.08, 0.18], dtype=np.float32)
        score = r.uniform(48.0, 72.0) if faulty else r.uniform(87.0, 99.0)
        return vec, score

    def lunge_vec(r, faulty: bool) -> Tuple[np.ndarray, float]:
        phase = r.uniform(0.3, 1.0)
        depth_scale = r.uniform(0.45, 0.72) if faulty else 1.0
        front_k = (170 - phase * 80 * depth_scale) / 180.0
        back_k = (170 - phase * 75 * depth_scale) / 180.0
        lk, rk = (front_k, back_k) if r.random() < 0.5 else (back_k, front_k)
        lean = r.uniform(0.32, 0.48) if faulty else 0.16
        vec = np.array([lk, rk, 0.88, 0.88, 0.62, 0.88, 0.18, 0.18, lean, 0.18, 0.82, 0.06, 0.42, 0.46], dtype=np.float32)
        score = r.uniform(54.0, 75.0) if faulty else r.uniform(86.0, 99.0)
        return vec, score

    def plank_vec(r, faulty: bool) -> Tuple[np.ndarray, float]:
        align = r.uniform(0.74, 0.85) if faulty else r.uniform(0.95, 1.0)
        sh = r.uniform(0.28, 0.36) if faulty else 0.48
        vec = np.array([0.97, 0.97, 0.50, 0.50, 0.96, 0.96, sh, sh, 0.92, 0.90, align, 0.02, 0.07, 0.16], dtype=np.float32)
        score = r.uniform(45.0, 72.0) if faulty else r.uniform(88.0, 99.0)
        return vec, score

    def curl_vec(r, faulty: bool) -> Tuple[np.ndarray, float]:
        phase = r.uniform(0.0, 1.0)
        range_scale = r.uniform(0.55, 0.74) if faulty else 1.0
        elbow = (165 - phase * 125 * range_scale) / 180.0
        sh = r.uniform(0.22, 0.35) if faulty else 0.12
        vec = np.array([0.97, 0.97, elbow, elbow, 0.96, 0.96, sh, sh, 0.08, 0.08, 0.97, 0.02, 0.16, 0.54], dtype=np.float32)
        score = r.uniform(52.0, 75.0) if faulty else r.uniform(87.0, 99.0)
        return vec, score

    generators = {
        "squat": squat_vec,
        "pushup": pushup_vec,
        "lunge": lunge_vec,
        "plank": plank_vec,
        "bicep_curl": curl_vec,
    }
    for ex_name in EXERCISE_ORDER:
        gen = generators[ex_name]
        for idx in range(samples_per_class):
            is_faulty = idx >= (samples_per_class // 2)
            base_vec, q_score = gen(rng, is_faulty)
            noise = rng.normal(0.0, 0.03, size=base_vec.shape)
            vec = np.clip(base_vec + noise, 0.0, 1.5).astype(np.float32)
            X_list.append(vec)
            y_list.append(ex_name)
            quality_data[ex_name].append((vec, q_score, not is_faulty))

    per_ex_arrays: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for ex_name, items in quality_data.items():
        qx = np.vstack([it[0] for it in items])
        qy = np.array([it[1] for it in items], dtype=np.float32)
        clean_mask = np.array([it[2] for it in items], dtype=bool)
        per_ex_arrays[ex_name] = (qx, qy, clean_mask)

    return np.vstack(X_list), np.array(y_list), per_ex_arrays


class ExerciseMLClassifier:
    """Scikit-learn classifier + per-exercise quality regressor & attribution."""

    def __init__(self, model_path: Optional[Path] = None) -> None:
        ensure_directories()
        self.model_path = model_path or (MODELS_DIR / "exercise_rf_v2.pkl")
        self.pipeline: Pipeline
        self.quality_models: Dict[str, RandomForestRegressor] = {}
        self.clean_centroids: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self._load_or_train()

    def _load_or_train(self) -> None:
        if self.model_path.exists():
            try:
                with self.model_path.open("rb") as f:
                    bundle = pickle.load(f)
                if isinstance(bundle, dict) and "classifier" in bundle and "quality_models" in bundle:
                    self.pipeline = bundle["classifier"]
                    self.quality_models = bundle["quality_models"]
                    self.clean_centroids = bundle["clean_centroids"]
                    return
            except Exception:
                pass
        self.train_and_save()

    def train_and_save(self) -> None:
        """Train classifier, per-exercise form quality regressors, and clean centroids."""
        X, y, per_ex = _generate_training_samples()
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
        self.pipeline = pipe

        self.quality_models = {}
        self.clean_centroids = {}
        for ex_name, (qx, qy, clean_mask) in per_ex.items():
            reg = RandomForestRegressor(n_estimators=70, max_depth=8, random_state=42, n_jobs=1)
            reg.fit(qx, qy)
            self.quality_models[ex_name] = reg
            clean_vecs = qx[clean_mask]
            mean = np.mean(clean_vecs, axis=0)
            std = np.maximum(np.std(clean_vecs, axis=0), 0.04)
            self.clean_centroids[ex_name] = (mean, std)

        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        with self.model_path.open("wb") as f:
            pickle.dump(
                {
                    "classifier": self.pipeline,
                    "quality_models": self.quality_models,
                    "clean_centroids": self.clean_centroids,
                },
                f,
            )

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

    def evaluate_form_quality(self, exercise: str, landmarks: Sequence[Landmark]) -> FormQualityMLResult:
        """Score holistic form quality via RandomForestRegressor and rank top deviating joint."""
        features = extract_pose_feature_vector(landmarks)
        reg = self.quality_models.get(exercise)
        if reg is None:
            return FormQualityMLResult(90.0, "Biomechanics", 0.0, "ML Quality: 90%")

        score = float(np.clip(reg.predict(features.reshape(1, -1))[0], 20.0, 100.0))
        mean, std = self.clean_centroids[exercise]
        z_scores = np.abs(features - mean) / std
        rel_indices = EXERCISE_RELEVANT_FEATURES.get(exercise, tuple(range(len(FEATURE_LABELS))))
        top_idx = max(rel_indices, key=lambda idx: float(z_scores[idx]))
        top_z = float(z_scores[top_idx])
        top_name = FEATURE_LABELS[top_idx]

        if score >= 84.0 or top_z < 1.2:
            summary = f"ML Quality: {score:.0f}% (Clean biomechanics)"
        else:
            summary = f"ML Quality: {score:.0f}% • Top factor: {top_name} ({top_z:.1f}σ)"

        return FormQualityMLResult(
            ml_quality_score=round(score, 1),
            top_factor=top_name,
            z_deviation=round(top_z, 2),
            summary_text=summary,
        )
