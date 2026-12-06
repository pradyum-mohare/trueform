"""Personal mobility and limb-proportion calibration for adaptive form targets."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from trueform.core.angles import LANDMARK_INDEX, Landmark, calculate_angle, has_required_visibility, midpoint


@dataclass(frozen=True)
class CalibrationProfile:
    """User-specific biomechanical proportions and safe adaptive thresholds."""

    femur_torso_ratio: float = 1.0
    squat_target_knee: float = 95.0
    squat_max_lean: float = 42.0
    lunge_target_knee: float = 100.0
    lunge_max_lean: float = 25.0
    pushup_target_elbow: float = 95.0
    curl_target_peak: float = 50.0
    notes: str = "Default biomechanical reference thresholds"

    def to_dict(self) -> Dict[str, object]:
        """Serialize calibration values for storage."""
        return {
            "femur_torso_ratio": round(self.femur_torso_ratio, 3),
            "squat_target_knee": round(self.squat_target_knee, 1),
            "squat_max_lean": round(self.squat_max_lean, 1),
            "lunge_target_knee": round(self.lunge_target_knee, 1),
            "lunge_max_lean": round(self.lunge_max_lean, 1),
            "pushup_target_elbow": round(self.pushup_target_elbow, 1),
            "curl_target_peak": round(self.curl_target_peak, 1),
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "CalibrationProfile":
        """Reconstruct CalibrationProfile from serialized dict."""
        return cls(
            femur_torso_ratio=float(data.get("femur_torso_ratio", 1.0)),
            squat_target_knee=float(data.get("squat_target_knee", 95.0)),
            squat_max_lean=float(data.get("squat_max_lean", 42.0)),
            lunge_target_knee=float(data.get("lunge_target_knee", 100.0)),
            lunge_max_lean=float(data.get("lunge_max_lean", 25.0)),
            pushup_target_elbow=float(data.get("pushup_target_elbow", 95.0)),
            curl_target_peak=float(data.get("curl_target_peak", 50.0)),
            notes=str(data.get("notes", "Calibrated profile")),
        )


def _dist(a: Landmark, b: Landmark) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


class BodyCalibrator:
    """Collects frames to measure limb proportions and comfortable range of motion."""

    def __init__(self) -> None:
        self._ratios: List[float] = []
        self._min_knees: List[float] = []
        self._min_elbows: List[float] = []

    def reset(self) -> None:
        """Clear accumulated calibration samples."""
        self._ratios.clear()
        self._min_knees.clear()
        self._min_elbows.clear()

    @property
    def sample_count(self) -> int:
        """Number of valid calibration frames collected."""
        return len(self._ratios)

    def add_frame(self, landmarks: Optional[Sequence[Landmark]]) -> bool:
        """Sample limb proportions and joint ROM from a visible pose frame."""
        req = ("left_shoulder", "right_shoulder", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle")
        if not has_required_visibility(landmarks, req, threshold=0.35):
            return False
        assert landmarks is not None

        mid_sh = midpoint(landmarks[LANDMARK_INDEX["left_shoulder"]], landmarks[LANDMARK_INDEX["right_shoulder"]])
        mid_hip = midpoint(landmarks[LANDMARK_INDEX["left_hip"]], landmarks[LANDMARK_INDEX["right_hip"]])
        mid_knee = midpoint(landmarks[LANDMARK_INDEX["left_knee"]], landmarks[LANDMARK_INDEX["right_knee"]])
        torso_len = max(_dist(mid_sh, mid_hip), 0.05)
        femur_len = max(_dist(mid_hip, mid_knee), 0.05)
        ratio = max(0.65, min(1.55, femur_len / torso_len))
        self._ratios.append(ratio)

        lk = calculate_angle(
            landmarks[LANDMARK_INDEX["left_hip"]],
            landmarks[LANDMARK_INDEX["left_knee"]],
            landmarks[LANDMARK_INDEX["left_ankle"]],
        )
        rk = calculate_angle(
            landmarks[LANDMARK_INDEX["right_hip"]],
            landmarks[LANDMARK_INDEX["right_knee"]],
            landmarks[LANDMARK_INDEX["right_ankle"]],
        )
        self._min_knees.append((lk + rk) * 0.5)

        le = calculate_angle(
            landmarks[LANDMARK_INDEX["left_shoulder"]],
            landmarks[LANDMARK_INDEX["left_elbow"]],
            landmarks[LANDMARK_INDEX["left_wrist"]],
        )
        self._min_elbows.append(le)
        return True

    def build_profile(self, exercise: str = "squat") -> CalibrationProfile:
        """Compute adaptive thresholds from collected frames."""
        if not self._ratios:
            return CalibrationProfile()

        avg_ratio = sum(self._ratios) / len(self._ratios)
        # Longer femurs relative to torso naturally require slightly greater forward lean
        lean_bonus = max(0.0, min(8.0, (avg_ratio - 1.0) * 32.0))
        squat_max_lean = round(42.0 + lean_bonus, 1)
        lunge_max_lean = round(25.0 + lean_bonus * 0.7, 1)

        min_knee = min(self._min_knees) if self._min_knees else 95.0
        # If user tested a comfortable squat/lunge during calibration, set progressive safe target
        if min_knee < 140.0 and exercise in ("squat", "lunge"):
            squat_target = round(max(85.0, min(108.0, min_knee - 3.0 if min_knee > 95.0 else 95.0)), 1)
            lunge_target = round(max(88.0, min(110.0, min_knee - 2.0 if min_knee > 100.0 else 100.0)), 1)
        else:
            squat_target = 95.0
            lunge_target = 100.0

        min_elbow = min(self._min_elbows) if self._min_elbows else 95.0
        pushup_target = round(max(88.0, min(105.0, min_elbow - 2.0 if 95.0 < min_elbow < 130.0 else 95.0)), 1)
        curl_target = round(max(40.0, min(58.0, min_elbow - 2.0 if 48.0 < min_elbow < 80.0 else 50.0)), 1)

        notes = (
            f"Calibrated femur/torso ratio {avg_ratio:.2f}; "
            f"Squat target <= {squat_target:.0f} deg, max torso lean <= {squat_max_lean:.0f} deg."
        )
        return CalibrationProfile(
            femur_torso_ratio=round(avg_ratio, 3),
            squat_target_knee=squat_target,
            squat_max_lean=squat_max_lean,
            lunge_target_knee=lunge_target,
            lunge_max_lean=lunge_max_lean,
            pushup_target_elbow=pushup_target,
            curl_target_peak=curl_target,
            notes=notes,
        )
