"""OpenCV pose skeleton, Ghost Pose target overlay, joint highlight, and HUD renderer."""

from __future__ import annotations

import math
from typing import Dict, Iterable, Optional, Sequence, Tuple

import cv2
import numpy as np

from trueform.config import EXERCISES
from trueform.core.angles import LANDMARK_INDEX, Landmark, midpoint, pick_more_visible_side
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
    canvas[:] = (24, 22, 18)
    for x in range(0, width, 40):
        cv2.line(canvas, (x, 0), (x, height), (36, 33, 28), 1)
    for y in range(0, height, 40):
        cv2.line(canvas, (0, y), (width, y), (36, 33, 28), 1)
    floor_y = int(height * 0.90)
    cv2.line(canvas, (40, floor_y), (width - 40, floor_y), (85, 80, 72), 2)
    return canvas


def _draw_dashed_line(
    img: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    thickness: int = 2,
    dash_len: int = 10,
) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    dist = math.hypot(x2 - x1, y2 - y1)
    if dist < 2:
        return
    steps = max(1, int(dist // dash_len))
    for i in range(0, steps, 2):
        t0 = i / steps
        t1 = min(1.0, (i + 1) / steps)
        p0 = (int(x1 + (x2 - x1) * t0), int(y1 + (y2 - y1) * t0))
        p1 = (int(x1 + (x2 - x1) * t1), int(y1 + (y2 - y1) * t1))
        cv2.line(img, p0, p1, color, thickness, cv2.LINE_AA)


def draw_ghost_target_overlay(
    out: np.ndarray,
    landmarks: Sequence[Landmark],
    exercise: str,
) -> None:
    """Render translucent target alignment guides showing ideal form geometry."""
    h, w = out.shape[:2]
    ghost_color = (235, 220, 80)  # Cyan-aqua in BGR

    def px(name: str) -> Tuple[int, int]:
        lm = landmarks[LANDMARK_INDEX[name]]
        return int(lm.x * w), int(lm.y * h)

    if exercise in ("squat", "lunge"):
        lk = landmarks[LANDMARK_INDEX["left_knee"]]
        rk = landmarks[LANDMARK_INDEX["right_knee"]]
        target_y = int(((lk.y + rk.y) * 0.5) * h)
        _draw_dashed_line(out, (int(w * 0.25), target_y), (int(w * 0.75), target_y), ghost_color, 2, 10)
        cv2.putText(
            out,
            "GHOST TARGET: HIP DEPTH",
            (int(w * 0.25), max(92, target_y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            ghost_color,
            1,
            cv2.LINE_AA,
        )
        # Ideal upright torso guide from mid-hip upward
        mid_hip = midpoint(landmarks[LANDMARK_INDEX["left_hip"]], landmarks[LANDMARK_INDEX["right_hip"]])
        hx, hy = int(mid_hip.x * w), int(mid_hip.y * h)
        _draw_dashed_line(out, (hx, hy), (hx, max(86, hy - int(h * 0.24))), ghost_color, 2, 8)

    elif exercise in ("pushup", "plank"):
        side = pick_more_visible_side(
            landmarks,
            ("left_shoulder", "left_hip", "left_ankle"),
            ("right_shoulder", "right_hip", "right_ankle"),
        )
        sh_pt = px(f"{side}_shoulder")
        ank_pt = px(f"{side}_ankle")
        hip_pt = px(f"{side}_hip")
        _draw_dashed_line(out, sh_pt, ank_pt, ghost_color, 2, 10)
        # Draw projection from actual hip to ideal line
        ideal_hip_y = int((sh_pt[1] + ank_pt[1]) * 0.5)
        cv2.circle(out, (hip_pt[0], ideal_hip_y), 7, ghost_color, 2, cv2.LINE_AA)
        cv2.putText(
            out,
            "GHOST PLANK LINE",
            (sh_pt[0], max(92, min(sh_pt[1], ank_pt[1]) - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            ghost_color,
            1,
            cv2.LINE_AA,
        )

    elif exercise == "bicep_curl":
        side = pick_more_visible_side(
            landmarks,
            ("left_shoulder", "left_elbow", "left_wrist"),
            ("right_shoulder", "right_elbow", "right_wrist"),
        )
        sh_pt = px(f"{side}_shoulder")
        el_pt = px(f"{side}_elbow")
        pin_end = (sh_pt[0], min(h - 80, sh_pt[1] + int(h * 0.22)))
        _draw_dashed_line(out, sh_pt, pin_end, ghost_color, 2, 8)
        cv2.circle(out, (sh_pt[0], el_pt[1]), 6, ghost_color, 2, cv2.LINE_AA)
        cv2.putText(
            out,
            "PIN ELBOW",
            (sh_pt[0] + 8, el_pt[1]),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            ghost_color,
            1,
            cv2.LINE_AA,
        )


def draw_pose_overlay(
    frame_bgr: np.ndarray,
    landmarks: Optional[Sequence[Landmark]],
    analysis: FrameAnalysis,
    ml_label: Optional[str] = None,
    ml_confidence: Optional[float] = None,
    ml_quality_text: Optional[str] = None,
    show_ghost: bool = True,
) -> np.ndarray:
    """Render color-coded skeleton, Ghost Pose target, joint highlights, and HUD."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]

    alert_joints = set()
    for group in analysis.highlighted_joints:
        alert_joints.update(JOINT_GROUP_POINTS.get(group, ()))

    has_issues = len(analysis.live_issues) > 0
    bone_color = (90, 175, 255) if has_issues else (120, 225, 135)

    if landmarks and len(landmarks) >= 33:
        if show_ghost:
            draw_ghost_target_overlay(out, landmarks, analysis.exercise)

        def to_px(name: str) -> Tuple[int, int, float]:
            lm = landmarks[LANDMARK_INDEX[name]]
            return int(lm.x * w), int(lm.y * h), lm.visibility

        for a_name, b_name in SKELETON_CONNECTIONS:
            ax, ay, avis = to_px(a_name)
            bx, by, bvis = to_px(b_name)
            if avis >= 0.30 and bvis >= 0.30:
                seg_color = (70, 95, 255) if (a_name in alert_joints or b_name in alert_joints) else bone_color
                cv2.line(out, (ax, ay), (bx, by), seg_color, 4, cv2.LINE_AA)

        nx, ny, nvis = to_px("nose")
        if nvis >= 0.30:
            cv2.circle(out, (nx, ny), 12, bone_color, 2, cv2.LINE_AA)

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

    overlay = out.copy()
    cv2.rectangle(overlay, (12, 12), (w - 12, 78), (18, 20, 26), -1)
    cv2.addWeighted(overlay, 0.78, out, 0.22, 0, out)

    ex_spec = EXERCISES[analysis.exercise]
    cv2.putText(
        out,
        f"{ex_spec.display_name.upper()}  |  REPS: {analysis.rep_count}  |  PHASE: {analysis.phase.upper()}",
        (24, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (240, 244, 248),
        2,
        cv2.LINE_AA,
    )
    angle_text = f"{ex_spec.primary_angle_name}: {analysis.primary_angle:.0f} deg   Score: {analysis.form_score:.0f}%"
    if ml_quality_text:
        angle_text += f"   {ml_quality_text}"
    elif ml_label and ml_confidence is not None:
        ml_disp = EXERCISES.get(ml_label, ex_spec).display_name
        angle_text += f"   ML: {ml_disp} ({ml_confidence * 100:.0f}%)"
    cv2.putText(
        out,
        angle_text[:95],
        (24, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (140, 225, 195),
        1,
        cv2.LINE_AA,
    )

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


def render_reference_guide_frame(
    exercise: str,
    phase: str,
    phase_tick: int = 0,
    width: int = 320,
    height: int = 240,
) -> np.ndarray:
    """Render a side-by-side phase-synced ideal-form reference skeleton."""
    from trueform.core.explainable_engine import generate_demo_landmarks

    lower = phase.lower()
    if "bottom" in lower or "peak" in lower:
        phase_t = 0.50
    elif "descending" in lower or "lowering" in lower or "curling" in lower:
        phase_t = 0.30
    elif "ascending" in lower or "pressing" in lower or "rising" in lower:
        phase_t = 0.72
    elif "holding" in lower:
        phase_t = 0.50
    else:
        # Gentle breathing preview loop when standing/ready
        phase_t = (phase_tick % 48) / 48.0

    lms = generate_demo_landmarks(exercise, phase_t, fault_mode=False)
    canvas = create_demo_canvas(width, height)

    def to_px(name: str) -> Tuple[int, int]:
        lm = lms[LANDMARK_INDEX[name]]
        return int(lm.x * width), int(lm.y * height)

    guide_color = (180, 245, 130)
    for a_name, b_name in SKELETON_CONNECTIONS:
        cv2.line(canvas, to_px(a_name), to_px(b_name), guide_color, 3, cv2.LINE_AA)
    cv2.circle(canvas, to_px("nose"), 8, guide_color, 2, cv2.LINE_AA)

    for j_name in (
        "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
        "left_wrist", "right_wrist", "left_hip", "right_hip",
        "left_knee", "right_knee", "left_ankle", "right_ankle",
    ):
        cv2.circle(canvas, to_px(j_name), 4, (240, 250, 245), -1, cv2.LINE_AA)

    cv2.rectangle(canvas, (0, 0), (width, 32), (18, 28, 34), -1)
    ex_disp = EXERCISES[exercise].display_name if exercise in EXERCISES else exercise
    cv2.putText(
        canvas,
        f"IDEAL GUIDE: {ex_disp.upper()}",
        (10, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (130, 240, 200),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Phase: {phase[:22]}",
        (10, height - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (195, 215, 230),
        1,
        cv2.LINE_AA,
    )
    return canvas
