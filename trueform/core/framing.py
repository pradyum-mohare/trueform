"""Camera framing, distance, and viewing-angle setup assistant."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

from trueform.core.angles import LANDMARK_INDEX, Landmark, landmarks_summary


@dataclass(frozen=True)
class FramingStatus:
    """Result of evaluating whether the user is properly framed for an exercise."""

    is_ready: bool
    score: int  # 0-100
    issues: List[str]
    guidance: str


def check_camera_framing(
    landmarks: Optional[Sequence[Landmark]],
    exercise: str,
) -> FramingStatus:
    """Analyze landmark visibility, margins, distance, and angle for setup coaching."""
    if not landmarks or len(landmarks) < 33:
        return FramingStatus(
            is_ready=False,
            score=0,
            issues=["No person detected in frame"],
            guidance="Step into the camera view with good front/side lighting.",
        )

    issues: List[str] = []
    avg_vis, body_height = landmarks_summary(landmarks)

    if avg_vis < 0.40:
        issues.append("Low landmark confidence — improve room lighting or contrast")

    if exercise in ("squat", "lunge"):
        req = ("left_shoulder", "right_shoulder", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle")
    elif exercise == "bicep_curl":
        req = ("left_shoulder", "right_shoulder", "left_elbow", "left_wrist", "left_hip")
    else:  # pushup / plank
        req = ("left_shoulder", "left_hip", "left_ankle")

    missing = [name.replace("_", " ") for name in req if landmarks[LANDMARK_INDEX[name]].visibility < 0.35]
    if missing:
        issues.append(f"Hard to see: {', '.join(missing[:3])}")

    # Check edge clipping on visible required points
    clipped_bottom = any(
        landmarks[LANDMARK_INDEX[n]].visibility >= 0.35 and landmarks[LANDMARK_INDEX[n]].y > 0.96
        for n in req
    )
    clipped_top = any(
        landmarks[LANDMARK_INDEX[n]].visibility >= 0.35 and landmarks[LANDMARK_INDEX[n]].y < 0.04
        for n in req
    )
    if clipped_bottom:
        issues.append("Lower joints are near the bottom edge — tilt camera down or step back")
    if clipped_top:
        issues.append("Head/shoulders are near the top edge — step back or raise camera")

    # Distance check (especially full-body exercises)
    if exercise in ("squat", "lunge"):
        if body_height < 0.28:
            issues.append("You appear far from the camera — move 2-3 feet closer")
        elif body_height > 0.92:
            issues.append("You are very close — step back so ankles and head fit comfortably")

    # Angle check for side-oriented movements (plank / pushup)
    if exercise in ("plank", "pushup"):
        ls = landmarks[LANDMARK_INDEX["left_shoulder"]]
        rs = landmarks[LANDMARK_INDEX["right_shoulder"]]
        la = landmarks[LANDMARK_INDEX["left_ankle"]]
        shoulder_span = abs(ls.x - rs.x)
        body_horiz = abs(ls.x - la.x)
        if body_horiz < 0.20 and shoulder_span > 0.14:
            issues.append("Turn ~45-90 deg sideways so hip alignment is clearly visible")

    score = max(10, 100 - len(issues) * 25)
    if not issues:
        return FramingStatus(
            is_ready=True,
            score=100,
            issues=[],
            guidance="Framing looks great! All key joints are clear and centered.",
        )

    return FramingStatus(
        is_ready=False,
        score=score,
        issues=issues,
        guidance=issues[0],
    )
