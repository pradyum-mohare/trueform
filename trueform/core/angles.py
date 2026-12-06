"""Joint landmark geometry, angle math, and temporal smoothing utilities."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np

# Standard MediaPipe Pose 33-landmark indices used across exercises
LANDMARK_INDEX: Dict[str, int] = {
    "nose": 0,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
    "left_heel": 29,
    "right_heel": 30,
    "left_foot_index": 31,
    "right_foot_index": 32,
}


@dataclass(frozen=True)
class Landmark:
    """Normalized body landmark in image coordinates [0, 1]."""

    x: float
    y: float
    z: float = 0.0
    visibility: float = 1.0


def calculate_angle(a: Landmark, b: Landmark, c: Landmark) -> float:
    """Return interior angle ABC in degrees in range [0, 180]."""
    ba = np.array([a.x - b.x, a.y - b.y], dtype=np.float64)
    bc = np.array([c.x - b.x, c.y - b.y], dtype=np.float64)
    norm_ba = float(np.linalg.norm(ba))
    norm_bc = float(np.linalg.norm(bc))
    if norm_ba < 1e-6 or norm_bc < 1e-6:
        return 180.0
    cosine = float(np.dot(ba, bc) / (norm_ba * norm_bc))
    cosine = max(-1.0, min(1.0, cosine))
    return math.degrees(math.acos(cosine))


def calculate_signed_alignment_angle(a: Landmark, b: Landmark, c: Landmark) -> float:
    """Return alignment angle at b from a->b->c where <180 means sagging down (larger y) in side plank/pushup."""
    base = calculate_angle(a, b, c)
    # Line from a to c evaluated at b.x (or midpoint projection)
    dx = c.x - a.x
    if abs(dx) < 1e-5:
        return base
    t = (b.x - a.x) / dx
    line_y = a.y + t * (c.y - a.y)
    # In image coords, larger y means lower on screen (hip sag)
    if b.y > line_y + 0.01:
        return base  # < 180 indicates sag
    if b.y < line_y - 0.01:
        return 360.0 - base  # > 180 indicates pike
    return 180.0


def vertical_inclination_angle(upper: Landmark, lower: Landmark) -> float:
    """Return angle in degrees between segment (lower -> upper) and vertical axis."""
    dx = abs(upper.x - lower.x)
    dy = abs(lower.y - upper.y)
    if dx < 1e-6 and dy < 1e-6:
        return 0.0
    return math.degrees(math.atan2(dx, max(dy, 1e-6)))


def midpoint(a: Landmark, b: Landmark) -> Landmark:
    """Return the midpoint of two landmarks."""
    return Landmark(
        x=(a.x + b.x) * 0.5,
        y=(a.y + b.y) * 0.5,
        z=(a.z + b.z) * 0.5,
        visibility=min(a.visibility, b.visibility),
    )


def pick_more_visible_side(
    landmarks: Sequence[Landmark],
    left_names: Iterable[str],
    right_names: Iterable[str],
) -> str:
    """Choose 'left' or 'right' based on average landmark visibility."""
    left_vis = sum(landmarks[LANDMARK_INDEX[n]].visibility for n in left_names)
    right_vis = sum(landmarks[LANDMARK_INDEX[n]].visibility for n in right_names)
    return "left" if left_vis >= right_vis else "right"


def has_required_visibility(
    landmarks: Optional[Sequence[Landmark]],
    names: Iterable[str],
    threshold: float = 0.45,
) -> bool:
    """Return True when all required landmarks exist and exceed visibility threshold."""
    if not landmarks or len(landmarks) < 33:
        return False
    return all(landmarks[LANDMARK_INDEX[name]].visibility >= threshold for name in names)


def extract_pose_feature_vector(landmarks: Sequence[Landmark]) -> np.ndarray:
    """Extract a translation- and scale-invariant 14-feature biomechanical vector for ML."""
    ls = landmarks[LANDMARK_INDEX["left_shoulder"]]
    rs = landmarks[LANDMARK_INDEX["right_shoulder"]]
    le = landmarks[LANDMARK_INDEX["left_elbow"]]
    re = landmarks[LANDMARK_INDEX["right_elbow"]]
    lw = landmarks[LANDMARK_INDEX["left_wrist"]]
    rw = landmarks[LANDMARK_INDEX["right_wrist"]]
    lh = landmarks[LANDMARK_INDEX["left_hip"]]
    rh = landmarks[LANDMARK_INDEX["right_hip"]]
    lk = landmarks[LANDMARK_INDEX["left_knee"]]
    rk = landmarks[LANDMARK_INDEX["right_knee"]]
    la = landmarks[LANDMARK_INDEX["left_ankle"]]
    ra = landmarks[LANDMARK_INDEX["right_ankle"]]

    mid_sh = midpoint(ls, rs)
    mid_hip = midpoint(lh, rh)
    mid_ankle = midpoint(la, ra)

    left_knee_angle = calculate_angle(lh, lk, la) / 180.0
    right_knee_angle = calculate_angle(rh, rk, ra) / 180.0
    left_elbow_angle = calculate_angle(ls, le, lw) / 180.0
    right_elbow_angle = calculate_angle(rs, re, rw) / 180.0
    left_hip_angle = calculate_angle(ls, lh, lk) / 180.0
    right_hip_angle = calculate_angle(rs, rh, rk) / 180.0
    left_shoulder_angle = calculate_angle(lh, ls, le) / 180.0
    right_shoulder_angle = calculate_angle(rh, rs, re) / 180.0
    torso_lean = vertical_inclination_angle(mid_sh, mid_hip) / 90.0
    body_horiz = abs(mid_sh.x - mid_ankle.x) / max(
        abs(mid_sh.x - mid_ankle.x) + abs(mid_sh.y - mid_ankle.y), 1e-4
    )
    body_alignment = calculate_angle(mid_sh, mid_hip, mid_ankle) / 180.0
    knee_diff = abs(left_knee_angle - right_knee_angle)
    ankle_spread = abs(la.x - ra.x)
    hip_height_ratio = max(0.0, min(1.5, abs(mid_hip.y - mid_ankle.y) / max(abs(mid_sh.y - mid_ankle.y), 0.15)))

    return np.array(
        [
            left_knee_angle,
            right_knee_angle,
            left_elbow_angle,
            right_elbow_angle,
            left_hip_angle,
            right_hip_angle,
            left_shoulder_angle,
            right_shoulder_angle,
            torso_lean,
            body_horiz,
            body_alignment,
            knee_diff,
            ankle_spread,
            hip_height_ratio,
        ],
        dtype=np.float32,
    )


class AngleSmoother:
    """Exponential moving average smoother keyed by metric name."""

    def __init__(self, alpha: float = 0.45) -> None:
        self.alpha = alpha
        self._values: Dict[str, float] = {}

    def update(self, key: str, value: float) -> float:
        """Smooth and return the latest angle value."""
        if key not in self._values:
            self._values[key] = value
        else:
            self._values[key] = self.alpha * value + (1.0 - self.alpha) * self._values[key]
        return self._values[key]

    def reset(self) -> None:
        """Clear smoothed state."""
        self._values.clear()


def landmarks_summary(landmarks: Sequence[Landmark]) -> Tuple[float, float]:
    """Return average visibility and bounding height for diagnostics."""
    if not landmarks:
        return 0.0, 0.0
    avg_vis = sum(lm.visibility for lm in landmarks) / len(landmarks)
    ys = [lm.y for lm in landmarks]
    return avg_vis, max(ys) - min(ys)
