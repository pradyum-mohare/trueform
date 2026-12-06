"""OpenCV pose skeleton, joint highlight, and explainable HUD renderer."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from trueform.config import EXERCISES
from trueform.core.angles import LANDMARK_INDEX, Landmark
from trueform.core.explainable_engine import FrameAnalysis

SKELETON_CONNECTIONS: Tuple[Tuple[str, str], ...] = (
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
)

JOINT_GROUP_POINTS: Dict[str, Tuple[str, ...]] = {
    "knee": ("left_knee", "right_knee"),
    "hip": ("left_hip", "right_hip"),
    "torso": ("left_shoulder", "right_shoulder", "left_hip", "right_hip"),
    "elbow": ("left_elbow", "right_elbow"),
    "alignment": ("left_shoulder", "left_hip", "left_ankle", "right_shoulder", "right_hip", "right_ankle"),
}


def create_demo_canvas(width: int = 800, height: int = 520) -> np.ndarray:
    """Create a dark studio background canvas for Guided Demo simulation mode."""
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[:] = (24, 22, 18)  # BGR dark slate
    for x in range(0, width, 40):
        cv2.line(canvas, (x, 0), (x, height), (36, 33, 28), 1)
    for y in range(0, height, 40):
        cv2.line(canvas, (0, y), (width, y), (36, 33, 28), 1)
    # Floor line
    floor_y = int(height * 0.90)
    cv2.line(canvas, (40, floor_y), (width - 40, floor_y), (85, 80, 72), 2)
    return canvas


def draw_pose_overlay(
    frame_bgr: np.ndarray,
    landmarks: Optional[Sequence[Landmark]],
    analysis: FrameAnalysis,
    ml_label: Optional[str] = None,
    ml_confidence: Optional[float] = None,
) -> np.ndarray:
    """Render color-coded skeleton, joint highlights, and explainable HUD onto a frame."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]

    alert_joints = set()
    for group in analysis.highlighted_joints:
        alert_joints.update(JOINT_GROUP_POINTS.get(group, ()))

    has_issues = len(analysis.live_issues) > 0
    bone_color = (90, 175, 255) if has_issues else (120, 225, 135)  # Amber/Orange vs Mint Green

    if landmarks and len(landmarks) >= 33:
        def to_px(name: str) -> Tuple[int, int, float]:
            lm = landmarks[LANDMARK_INDEX[name]]
            return int(lm.x * w), int(lm.y * h), lm.visibility

        # Draw bones
        for a_name, b_name in SKELETON_CONNECTIONS:
            ax, ay, avis = to_px(a_name)
            bx, by, bvis = to_px(b_name)
            if avis >= 0.30 and bvis >= 0.30:
                seg_color = (70, 95, 255) if (a_name in alert_joints or b_name in alert_joints) else bone_color
                cv2.line(out, (ax, ay), (bx, by), seg_color, 4, cv2.LINE_AA)

        # Draw head marker
        nx, ny, nvis = to_px("nose")
        if nvis >= 0.30:
            cv2.circle(out, (nx, ny), 12, bone_color, 2, cv2.LINE_AA)

        # Draw joints
        drawn: Iterable[str] = (
            "left_shoulder", "right_shoulder",
            "left_elbow", "right_elbow",
            "left_wrist", "right_wrist",
            "left_hip", "right_hip",
            "left_knee", "right_knee",
            "left_ankle", "right_ankle",
        )
        for name in drawn:
            jx, jy, jvis = to_px(name)
            if jvis >= 0.30:
                is_alert = name in alert_joints
                color = (65, 75, 255) if is_alert else (235, 245, 240)
                radius = 9 if is_alert else 6
                cv2.circle(out, (jx, jy), radius, color, -1, cv2.LINE_AA)
                cv2.circle(out, (jx, jy), radius + 2, (20, 20, 20), 2, cv2.LINE_AA)

    # Top translucent HUD bar
    overlay = out.copy()
    cv2.rectangle(overlay, (12, 12), (w - 12, 76), (18, 20, 26), -1)
    cv2.addWeighted(overlay, 0.78, out, 0.22, 0, out)

    ex_spec = EXERCISES[analysis.exercise]
    cv2.putText(
        out,
        f"{ex_spec.display_name.upper()}  |  REPS: {analysis.rep_count}  |  PHASE: {analysis.phase.upper()}",
        (24, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (240, 244, 248),
        2,
        cv2.LINE_AA,
    )
    angle_text = f"{ex_spec.primary_angle_name}: {analysis.primary_angle:.0f} deg   Score: {analysis.form_score:.0f}%"
    if ml_label and ml_confidence is not None:
        ml_disp = EXERCISES.get(ml_label, ex_spec).display_name
        angle_text += f"   ML Pose: {ml_disp} ({ml_confidence * 100:.0f}%)"
    cv2.putText(
        out,
        angle_text,
        (24, 64),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (140, 225, 195),
        1,
        cv2.LINE_AA,
    )

    # Bottom Explainable Correction Banner
    banner_color = (35, 42, 145) if has_issues else (34, 92, 54)
    overlay_b = out.copy()
    cv2.rectangle(overlay_b, (12, h - 72), (w - 12, h - 12), banner_color, -1)
    cv2.addWeighted(overlay_b, 0.84, out, 0.16, 0, out)

    cv2.putText(
        out,
        analysis.status_message[:74],
        (24, h - 46),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        out,
        analysis.coach_message[:88],
        (24, h - 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        (230, 238, 244),
        1,
        cv2.LINE_AA,
    )
    return out
