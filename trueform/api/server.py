"""FastAPI REST backend for TrueForm workout analysis, history, and recommendations."""

from __future__ import annotations

from typing import Dict, List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from trueform.config import EXERCISES
from trueform.core.angles import Landmark
from trueform.core.explainable_engine import ExplainableExerciseEngine
from trueform.core.ml_classifier import ExerciseMLClassifier
from trueform.services.database import Database
from trueform.services.recommendations import generate_recommendations

app = FastAPI(title="TrueForm AI Backend", version="1.1.0")
_db = Database()
_clf = ExerciseMLClassifier()
_engines: Dict[str, ExplainableExerciseEngine] = {}


class LandmarkPayload(BaseModel):
    x: float
    y: float
    z: float = 0.0
    visibility: float = 1.0


class AnalyzeRequest(BaseModel):
    session_key: str = "default"
    exercise: str = "squat"
    landmarks: List[LandmarkPayload]


@app.get("/health")
def health() -> Dict[str, str]:
    """Return service status."""
    return {"status": "ok", "service": "trueform-api"}


@app.get("/exercises")
def list_exercises() -> List[Dict[str, str]]:
    """List supported exercises and reference ranges."""
    return [
        {
            "key": spec.key,
            "display_name": spec.display_name,
            "category": spec.category,
            "target_range": spec.target_range_text,
            "summary": spec.summary,
        }
        for spec in EXERCISES.values()
    ]


@app.post("/analyze")
def analyze_landmarks(req: AnalyzeRequest) -> Dict[str, object]:
    """Analyze a single 33-landmark pose frame and return explainable feedback."""
    if req.exercise not in EXERCISES:
        raise HTTPException(status_code=400, detail=f"Unsupported exercise: {req.exercise}")
    engine = _engines.get(req.session_key)
    if engine is None or engine.exercise != req.exercise:
        engine = ExplainableExerciseEngine(req.exercise)
        _engines[req.session_key] = engine

    lms = [Landmark(p.x, p.y, p.z, p.visibility) for p in req.landmarks]
    res = engine.process_landmarks(lms)
    ml_q = _clf.evaluate_form_quality(req.exercise, lms) if len(lms) >= 33 else None
    return {
        "exercise": res.exercise,
        "rep_count": res.rep_count,
        "phase": res.phase,
        "primary_angle": res.primary_angle,
        "form_score": res.form_score,
        "status_message": res.status_message,
        "coach_message": res.coach_message,
        "issues": [
            {
                "code": i.code,
                "title": i.title,
                "detection_summary": i.detection_summary,
                "improvement_tip": i.improvement_tip,
            }
            for i in res.live_issues
        ],
        "improvement_trends": [t.summary_text for t in res.improvement_trends],
        "ml_quality": ml_q.__dict__ if ml_q else None,
        "fatigue_insight": res.fatigue_insight.summary_text if res.fatigue_insight else None,
        "cue_effectiveness": [c.summary_text for c in res.cue_stats],
    }


@app.get("/users/{user_id}/history")
def user_history(user_id: int) -> Dict[str, object]:
    """Return saved workout sessions and personalized recommendations."""
    user = _db.get_user_by_id(user_id)
    if user is None:
        raise HTTPException(status_code=404, detail="User not found")
    sessions = _db.get_user_sessions(user_id)
    recs = generate_recommendations(_db, user_id)
    return {
        "user": user.username,
        "sessions": [s.__dict__ for s in sessions],
        "recommendations": [r.__dict__ for r in recs],
    }
