"""Application configuration, paths, and exercise reference rules."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
SNAPSHOTS_DIR = DATA_DIR / "snapshots"
REPORTS_DIR = DATA_DIR / "reports"
ASSETS_DIR = ROOT_DIR / "assets"
MODELS_DIR = ASSETS_DIR / "models"
DB_PATH = DATA_DIR / "trueform.db"
FIREBASE_CONFIG_PATH = ROOT_DIR / "firebase_config.json"


def ensure_directories() -> None:
    """Create local data, snapshot, report, and model directories if they do not exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class ExerciseSpec:
    """Metadata and biomechanical reference thresholds for an exercise."""

    key: str
    display_name: str
    category: str  # "rep" or "hold"
    primary_angle_name: str
    target_range_text: str
    summary: str
    # Thresholds used by the explainable engine
    start_angle: float
    bottom_target_angle: float
    rep_trigger_angle: float
    tolerance_notes: str


EXERCISES: Dict[str, ExerciseSpec] = {
    "squat": ExerciseSpec(
        key="squat",
        display_name="Squat",
        category="rep",
        primary_angle_name="Knee Angle",
        target_range_text="Bottom knee angle <= 95 deg, torso lean <= 42 deg",
        summary="Lower hips until thighs are near parallel while keeping chest tall.",
        start_angle=155.0,
        bottom_target_angle=95.0,
        rep_trigger_angle=125.0,
        tolerance_notes="Detect insufficient depth, forward lean, and knee asymmetry.",
    ),
    "pushup": ExerciseSpec(
        key="pushup",
        display_name="Push-Up",
        category="rep",
        primary_angle_name="Elbow Angle",
        target_range_text="Bottom elbow angle <= 95 deg, body alignment 160-195 deg",
        summary="Maintain a straight plank line and lower chest to ~90 deg elbow bend.",
        start_angle=155.0,
        bottom_target_angle=95.0,
        rep_trigger_angle=125.0,
        tolerance_notes="Detect shallow push-ups, hip sag, and hip pike.",
    ),
    "lunge": ExerciseSpec(
        key="lunge",
        display_name="Lunge",
        category="rep",
        primary_angle_name="Front Knee Angle",
        target_range_text="Bottom front knee <= 100 deg, torso lean <= 25 deg",
        summary="Step smoothly and drop back knee while keeping torso upright.",
        start_angle=155.0,
        bottom_target_angle=100.0,
        rep_trigger_angle=130.0,
        tolerance_notes="Detect shallow lunge depth, torso lean, and knee collapse.",
    ),
    "plank": ExerciseSpec(
        key="plank",
        display_name="Plank",
        category="hold",
        primary_angle_name="Hip Alignment Angle",
        target_range_text="Shoulder-Hip-Ankle angle 162-192 deg",
        summary="Hold a rigid straight line from shoulders through hips to ankles.",
        start_angle=175.0,
        bottom_target_angle=175.0,
        rep_trigger_angle=175.0,
        tolerance_notes="Evaluated in 5-second hold intervals for consistent tracking.",
    ),
    "bicep_curl": ExerciseSpec(
        key="bicep_curl",
        display_name="Bicep Curl",
        category="rep",
        primary_angle_name="Elbow Angle",
        target_range_text="Peak curl <= 50 deg, bottom extension >= 150 deg, swing <= 25 deg",
        summary="Keep elbows pinned to your sides and curl through full range.",
        start_angle=145.0,
        bottom_target_angle=50.0,
        rep_trigger_angle=90.0,
        tolerance_notes="Detect incomplete curl, incomplete extension, and elbow swing.",
    ),
}

EXERCISE_ORDER: Tuple[str, ...] = (
    "squat",
    "pushup",
    "lunge",
    "plank",
    "bicep_curl",
)
