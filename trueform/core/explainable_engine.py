"""Explainable Exercise Correction Engine: Detect -> Explain -> Track Improvement."""

from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from trueform.config import EXERCISES
from trueform.core.angles import (
    LANDMARK_INDEX,
    AngleSmoother,
    Landmark,
    calculate_angle,
    calculate_signed_alignment_angle,
    has_required_visibility,
    midpoint,
    pick_more_visible_side,
    vertical_inclination_angle,
)
from trueform.core.calibration import CalibrationProfile


@dataclass(frozen=True)
class FormIssue:
    """A single detected form deviation with an actionable coaching explanation."""

    code: str
    title: str
    severity: str  # "warning" | "critical"
    joint_group: str  # "knee" | "hip" | "torso" | "elbow" | "alignment"
    observed_value: float
    reference_range: str
    detection_summary: str
    improvement_tip: str
    voice_cue: str


@dataclass(frozen=True)
class RepRecord:
    """Completed repetition (or plank hold interval) with explainable evaluation."""

    rep_index: int
    exercise: str
    is_clean: bool
    form_score: float
    issues: Tuple[FormIssue, ...]
    metrics: Dict[str, float]
    timestamp: float = field(default_factory=time.time)
    eccentric_sec: float = 0.0
    concentric_sec: float = 0.0
    duration_sec: float = 0.0


@dataclass(frozen=True)
class IssueTrend:
    """Comparison of how often a specific form issue occurred across rep blocks."""

    issue_code: str
    issue_title: str
    early_count: int
    early_total: int
    recent_count: int
    recent_total: int
    delta_rate: float  # negative means improved (fewer errors)
    summary_text: str


@dataclass(frozen=True)
class FatigueDriftInsight:
    """Detects tempo rushing and range-of-motion breakdown under fatigue."""

    early_eccentric_sec: float
    recent_eccentric_sec: float
    score_delta: float
    is_fatiguing: bool
    summary_text: str


@dataclass(frozen=True)
class CueEffectivenessStat:
    """Measures whether reps immediately after a corrective cue improved."""

    issue_code: str
    issue_title: str
    cue_text: str
    cue_rep_index: int
    improved_reps: int
    evaluated_reps: int
    effectiveness_pct: float
    summary_text: str


@dataclass
class FrameAnalysis:
    """Real-time output produced for each processed video frame."""

    exercise: str
    rep_count: int
    phase: str
    primary_angle: float
    secondary_angle: float
    form_score: float
    is_visible: bool
    live_issues: List[FormIssue]
    highlighted_joints: List[str]
    last_completed_rep: Optional[RepRecord]
    status_message: str
    coach_message: str
    voice_prompt: Optional[str]
    improvement_trends: List[IssueTrend]
    metrics: Dict[str, float]
    fatigue_insight: Optional[FatigueDriftInsight] = None
    cue_stats: List[CueEffectivenessStat] = field(default_factory=list)
    is_worst_moment: bool = False
    symmetry_pct: float = 100.0
    symmetry_bias: float = 0.0  # -1.0 (left bias) .. 0.0 (balanced) .. +1.0 (right bias)
    symmetry_label: str = "Balanced (100%)"
    clean_streak: int = 0
    best_clean_streak: int = 0


class ImprovementTracker:
    """Records per-rep errors, tempo, and cue responses to quantify progress."""

    def __init__(self, block_size: int = 5) -> None:
        self.block_size = block_size
        self.reps: List[RepRecord] = []
        self._cues_issued: List[Tuple[int, str, str, str]] = []  # (after_rep_index, issue_code, issue_title, cue_text)

    def add_rep(self, rep: RepRecord) -> None:
        """Append a completed repetition record."""
        self.reps.append(rep)

    def record_cue(self, after_rep_index: int, issue_code: str, issue_title: str, cue_text: str) -> None:
        """Record when a corrective cue was delivered so subsequent reps can be scored."""
        if self._cues_issued and self._cues_issued[-1][0] == after_rep_index and self._cues_issued[-1][1] == issue_code:
            return
        self._cues_issued.append((after_rep_index, issue_code, issue_title, cue_text))

    def reset(self) -> None:
        """Clear recorded repetitions and cues."""
        self.reps.clear()
        self._cues_issued.clear()

    def overall_clean_rate(self) -> float:
        """Return percentage [0, 100] of clean reps in the current session."""
        if not self.reps:
            return 100.0
        clean = sum(1 for r in self.reps if r.is_clean)
        return (clean / len(self.reps)) * 100.0

    def average_form_score(self) -> float:
        """Return mean form score [0, 100] across recorded reps."""
        if not self.reps:
            return 100.0
        return sum(r.form_score for r in self.reps) / len(self.reps)

    def current_clean_streak(self) -> int:
        """Return consecutive clean reps ending at the latest rep."""
        streak = 0
        for rep in reversed(self.reps):
            if rep.is_clean:
                streak += 1
            else:
                break
        return streak

    def best_clean_streak(self) -> int:
        """Return longest consecutive clean-rep streak in this session."""
        best = 0
        cur = 0
        for rep in self.reps:
            if rep.is_clean:
                cur += 1
                best = max(best, cur)
            else:
                cur = 0
        return best

    def issue_counts(self) -> Dict[str, int]:
        """Return total occurrences per issue code."""
        counts: Counter[str] = Counter()
        for rep in self.reps:
            for issue in rep.issues:
                counts[issue.code] += 1
        return dict(counts)

    def compute_trends(self) -> List[IssueTrend]:
        """Compare early vs recent rep blocks (e.g., first 5 vs next 5 reps)."""
        total = len(self.reps)
        if total < 2:
            return []

        if total >= self.block_size * 2:
            early_block = self.reps[-self.block_size * 2 : -self.block_size]
            recent_block = self.reps[-self.block_size :]
        else:
            split = total // 2
            early_block = self.reps[:split]
            recent_block = self.reps[split:]

        issue_titles: Dict[str, str] = {}
        early_counts: Counter[str] = Counter()
        recent_counts: Counter[str] = Counter()

        for rep in early_block:
            for issue in rep.issues:
                issue_titles[issue.code] = issue.title
                early_counts[issue.code] += 1

        for rep in recent_block:
            for issue in rep.issues:
                issue_titles[issue.code] = issue.title
                recent_counts[issue.code] += 1

        trends: List[IssueTrend] = []
        all_codes = sorted(
            set(early_counts.keys()) | set(recent_counts.keys()),
            key=lambda c: -(early_counts[c] + recent_counts[c]),
        )

        e_tot = len(early_block)
        r_tot = len(recent_block)
        for code in all_codes:
            e_cnt = early_counts[code]
            r_cnt = recent_counts[code]
            e_rate = e_cnt / max(e_tot, 1)
            r_rate = r_cnt / max(r_tot, 1)
            delta = r_rate - e_rate

            if delta < -0.05:
                verdict = "improving!"
            elif delta > 0.05:
                verdict = "needs focus."
            else:
                verdict = "steady."

            summary = (
                f"{issue_titles[code]} occurred in {e_cnt} of the first {e_tot} reps, "
                f"then {r_cnt} of the next {r_tot} — {verdict}"
            )
            trends.append(
                IssueTrend(
                    issue_code=code,
                    issue_title=issue_titles[code],
                    early_count=e_cnt,
                    early_total=e_tot,
                    recent_count=r_cnt,
                    recent_total=r_tot,
                    delta_rate=delta,
                    summary_text=summary,
                )
            )
        return trends

    def compute_fatigue_drift(self) -> Optional[FatigueDriftInsight]:
        """Detect tempo rushing and form-score drop between early and recent reps."""
        timed = [r for r in self.reps if r.eccentric_sec > 0.05]
        if len(timed) < 4:
            return None
        mid = len(timed) // 2
        early = timed[:mid]
        recent = timed[mid:]
        early_ecc = sum(r.eccentric_sec for r in early) / len(early)
        recent_ecc = sum(r.eccentric_sec for r in recent) / len(recent)
        early_score = sum(r.form_score for r in early) / len(early)
        recent_score = sum(r.form_score for r in recent) / len(recent)
        score_delta = recent_score - early_score

        rushing = early_ecc > 0.25 and (recent_ecc < early_ecc * 0.72)
        fatiguing = rushing and score_delta < -5.0
        if fatiguing:
            summary = (
                f"Fatigue drift detected: lowering tempo sped up from {early_ecc:.1f}s to "
                f"{recent_ecc:.1f}s and form score dropped {abs(score_delta):.0f}% — slow down."
            )
        elif score_delta >= 5.0:
            summary = (
                f"Steady pacing: eccentric tempo held at {recent_ecc:.1f}s while form score "
                f"improved by +{score_delta:.0f}%."
            )
        else:
            summary = f"Controlled tempo: averaging {recent_ecc:.1f}s descent across recent reps."

        return FatigueDriftInsight(
            early_eccentric_sec=round(early_ecc, 2),
            recent_eccentric_sec=round(recent_ecc, 2),
            score_delta=round(score_delta, 1),
            is_fatiguing=fatiguing,
            summary_text=summary,
        )

    def compute_cue_effectiveness(self) -> List[CueEffectivenessStat]:
        """Evaluate how often reps immediately following a corrective cue eliminated the issue."""
        if not self._cues_issued or len(self.reps) < 2:
            return []

        stats: List[CueEffectivenessStat] = []
        # Deduplicate by issue_code keeping the earliest cue that has follow-up reps
        seen_codes = set()
        for rep_idx, code, title, cue_text in self._cues_issued:
            if code in seen_codes:
                continue
            follow_ups = [r for r in self.reps if rep_idx < r.rep_index <= rep_idx + 3]
            if not follow_ups:
                continue
            seen_codes.add(code)
            improved = sum(1 for r in follow_ups if all(i.code != code for i in r.issues))
            pct = (improved / len(follow_ups)) * 100.0
            summary = (
                f"After '{cue_text}' on Rep {rep_idx}, {improved}/{len(follow_ups)} "
                f"next reps corrected {title} ({pct:.0f}% effective)."
            )
            stats.append(
                CueEffectivenessStat(
                    issue_code=code,
                    issue_title=title,
                    cue_text=cue_text,
                    cue_rep_index=rep_idx,
                    improved_reps=improved,
                    evaluated_reps=len(follow_ups),
                    effectiveness_pct=round(pct, 1),
                    summary_text=summary,
                )
            )
        return stats


def _make_issue(
    code: str,
    title: str,
    severity: str,
    joint_group: str,
    observed: float,
    ref_range: str,
    detection: str,
    tip: str,
    voice: str,
) -> FormIssue:
    return FormIssue(
        code=code,
        title=title,
        severity=severity,
        joint_group=joint_group,
        observed_value=round(observed, 1),
        reference_range=ref_range,
        detection_summary=detection,
        improvement_tip=tip,
        voice_cue=voice,
    )


class ExplainableExerciseEngine:
    """Real-time biomechanical analyzer, rep counter, and explainable coach."""

    def __init__(
        self,
        exercise: str = "squat",
        calibration: Optional[CalibrationProfile] = None,
    ) -> None:
        if exercise not in EXERCISES:
            raise ValueError(f"Unsupported exercise: {exercise}")
        self.exercise = exercise
        self.calibration = calibration or CalibrationProfile()
        self.smoother = AngleSmoother(alpha=0.45)
        self.tracker = ImprovementTracker(block_size=5)
        self.reset()

    def set_calibration(self, calibration: CalibrationProfile) -> None:
        """Apply personalized mobility and proportion thresholds."""
        self.calibration = calibration

    def set_exercise(self, exercise: str) -> None:
        """Switch the active exercise and reset rep state for the new set."""
        if exercise not in EXERCISES:
            raise ValueError(f"Unsupported exercise: {exercise}")
        self.exercise = exercise
        self.reset()

    def reset(self) -> None:
        """Reset counters, phase state, and tracker for a fresh set."""
        self.smoother.reset()
        self.tracker.reset()
        self.rep_count = 0
        self.phase = "ready"
        self._in_active_rep = False
        self._rep_min_primary = 180.0
        self._rep_max_primary = 0.0
        self._rep_max_lean = 0.0
        self._rep_min_align = 180.0
        self._rep_max_align = 180.0
        self._rep_max_knee_diff = 0.0
        self._rep_max_swing = 0.0
        self._rep_start_ext = 180.0
        self._rep_start_ts = 0.0
        self._rep_bottom_ts = 0.0
        self._frame_is_worst_moment = False
        self._plank_hold_start: Optional[float] = None
        self._plank_last_block_time: Optional[float] = None
        self._plank_block_issues: Dict[str, FormIssue] = {}
        self._last_voice_time = 0.0
        self._last_voice_code = ""
        self._last_rep_record: Optional[RepRecord] = None
        self._latest_landmarks: Optional[Sequence[Landmark]] = None

    def _reset_rep_extrema(self, current_primary: float, now: float = 0.0) -> None:
        self._rep_min_primary = current_primary
        self._rep_max_primary = current_primary
        self._rep_max_lean = 0.0
        self._rep_min_align = 180.0
        self._rep_max_align = 180.0
        self._rep_max_knee_diff = 0.0
        self._rep_max_swing = 0.0
        self._rep_start_ext = current_primary
        self._rep_start_ts = now
        self._rep_bottom_ts = now

    def process_landmarks(
        self,
        landmarks: Optional[Sequence[Landmark]],
        timestamp: Optional[float] = None,
    ) -> FrameAnalysis:
        """Analyze one pose frame and return live detection, guidance, and trends."""
        now = timestamp if timestamp is not None else time.time()
        self._latest_landmarks = landmarks

        if self.exercise == "squat":
            return self._analyze_squat(landmarks, now)
        if self.exercise == "pushup":
            return self._analyze_pushup(landmarks, now)
        if self.exercise == "lunge":
            return self._analyze_lunge(landmarks, now)
        if self.exercise == "plank":
            return self._analyze_plank(landmarks, now)
        return self._analyze_bicep_curl(landmarks, now)

    def _empty_frame(self, message: str) -> FrameAnalysis:
        return FrameAnalysis(
            exercise=self.exercise,
            rep_count=self.rep_count,
            phase=self.phase,
            primary_angle=0.0,
            secondary_angle=0.0,
            form_score=100.0 if not self.tracker.reps else self.tracker.average_form_score(),
            is_visible=False,
            live_issues=[],
            highlighted_joints=[],
            last_completed_rep=None,
            status_message=message,
            coach_message="Step back until your full relevant joints are visible in frame.",
            voice_prompt=None,
            improvement_trends=self.tracker.compute_trends(),
            metrics={},
        )

    def _pick_voice_prompt(
        self,
        issues: List[FormIssue],
        rep_completed: Optional[RepRecord],
        now: float,
    ) -> Optional[str]:
        if rep_completed is not None:
            if rep_completed.is_clean:
                streak = self.tracker.current_clean_streak()
                if streak in (3, 5, 10) and now - self._last_voice_time >= 2.2:
                    self._last_voice_time = now
                    self._last_voice_code = f"streak_{streak}"
                    return f"{streak} clean reps in a row! Keep it up."
                if now - self._last_voice_time >= 2.2:
                    self._last_voice_time = now
                    self._last_voice_code = "clean_rep"
                    return f"Rep {rep_completed.rep_index}, great form."
            else:
                top = rep_completed.issues[0]
                if now - self._last_voice_time >= 2.5:
                    self._last_voice_time = now
                    self._last_voice_code = top.code
                    return top.voice_cue
            return None

        if issues:
            top = issues[0]
            if now - self._last_voice_time >= 4.5 or (
                top.code != self._last_voice_code and now - self._last_voice_time >= 2.8
            ):
                self._last_voice_time = now
                self._last_voice_code = top.code
                return top.voice_cue
        return None

    def _finalize_rep(
        self,
        issues: List[FormIssue],
        metrics: Dict[str, float],
        now: float,
    ) -> RepRecord:
        self.rep_count += 1
        penalty = sum(25.0 if i.severity == "critical" else 15.0 for i in issues)
        score = max(20.0, min(100.0, 100.0 - penalty))

        duration = max(0.0, now - self._rep_start_ts) if self._rep_start_ts > 0 else 0.0
        eccentric = max(0.0, self._rep_bottom_ts - self._rep_start_ts) if self._rep_bottom_ts >= self._rep_start_ts > 0 else 0.0
        concentric = max(0.0, now - self._rep_bottom_ts) if self._rep_bottom_ts > 0 and now >= self._rep_bottom_ts else 0.0

        enriched = dict(metrics)
        if duration > 0:
            enriched["eccentric_sec"] = round(eccentric, 2)
            enriched["concentric_sec"] = round(concentric, 2)

        record = RepRecord(
            rep_index=self.rep_count,
            exercise=self.exercise,
            is_clean=(len(issues) == 0),
            form_score=round(score, 1),
            issues=tuple(issues),
            metrics={k: round(v, 2) for k, v in enriched.items()},
            timestamp=now,
            eccentric_sec=round(eccentric, 2),
            concentric_sec=round(concentric, 2),
            duration_sec=round(duration, 2),
        )
        self.tracker.add_rep(record)
        for issue in issues:
            self.tracker.record_cue(self.rep_count, issue.code, issue.title, issue.voice_cue)
        self._last_rep_record = record
        return record

    # ------------------------------------------------------------------ #
    # 1. SQUAT                                                           #
    # ------------------------------------------------------------------ #
    def _analyze_squat(self, landmarks: Optional[Sequence[Landmark]], now: float) -> FrameAnalysis:
        req = ("left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle", "left_shoulder", "right_shoulder")
        if not has_required_visibility(landmarks, req, threshold=0.35):
            return self._empty_frame("Waiting for full body view (hips, knees, ankles, shoulders)")

        assert landmarks is not None
        lh, rh = landmarks[LANDMARK_INDEX["left_hip"]], landmarks[LANDMARK_INDEX["right_hip"]]
        lk, rk = landmarks[LANDMARK_INDEX["left_knee"]], landmarks[LANDMARK_INDEX["right_knee"]]
        la, ra = landmarks[LANDMARK_INDEX["left_ankle"]], landmarks[LANDMARK_INDEX["right_ankle"]]
        ls, rs = landmarks[LANDMARK_INDEX["left_shoulder"]], landmarks[LANDMARK_INDEX["right_shoulder"]]

        left_knee = calculate_angle(lh, lk, la)
        right_knee = calculate_angle(rh, rk, ra)
        knee_angle = self.smoother.update("squat_knee", (left_knee + right_knee) * 0.5)
        knee_diff = self.smoother.update("squat_diff", abs(left_knee - right_knee))
        torso_lean = self.smoother.update("squat_lean", vertical_inclination_angle(midpoint(ls, rs), midpoint(lh, rh)))

        target_depth = self.calibration.squat_target_knee
        max_lean = self.calibration.squat_max_lean
        self._frame_is_worst_moment = False

        self._frame_is_worst_moment = False
        live_issues: List[FormIssue] = []
        if torso_lean > max_lean and knee_angle < 150.0:
            live_issues.append(
                _make_issue(
                    "excessive_forward_lean",
                    "Excessive Forward Lean",
                    "warning",
                    "torso",
                    torso_lean,
                    f"<= {max_lean:.0f} deg",
                    f"Torso leaned {torso_lean:.0f} deg forward (target <= {max_lean:.0f} deg).",
                    "Keep your chest proud and brace your core to stay more upright.",
                    "Keep your chest up and avoid leaning too far forward.",
                )
            )
        if knee_diff > 18.0 and knee_angle < 145.0:
            live_issues.append(
                _make_issue(
                    "asymmetric_stance",
                    "Uneven Knee Depth",
                    "warning",
                    "knee",
                    knee_diff,
                    "<= 18 deg diff",
                    f"Left and right knee angles differ by {knee_diff:.0f} deg.",
                    "Distribute your weight evenly across both feet.",
                    "Balance your weight evenly on both legs.",
                )
            )

        completed_rep: Optional[RepRecord] = None
        if knee_angle < 145.0:
            if not self._in_active_rep:
                self._in_active_rep = True
                self._reset_rep_extrema(knee_angle, now)
            self.phase = "descending" if knee_angle <= self._rep_min_primary + 3.0 else "ascending"
            if knee_angle < self._rep_min_primary:
                self._rep_min_primary = knee_angle
                self._rep_bottom_ts = now
                self._frame_is_worst_moment = True
            if torso_lean > self._rep_max_lean:
                self._rep_max_lean = torso_lean
                if torso_lean > max_lean:
                    self._frame_is_worst_moment = True
            self._rep_max_knee_diff = max(self._rep_max_knee_diff, knee_diff)
            if knee_angle <= target_depth:
                self.phase = "bottom (good depth)"
            elif knee_angle < 125.0 and self.phase == "descending":
                live_issues.insert(
                    0,
                    _make_issue(
                        "insufficient_depth",
                        "Shallow Squat Depth",
                        "warning",
                        "hip",
                        knee_angle,
                        f"<= {target_depth:.0f} deg",
                        f"Squat depth is below the selected reference range ({knee_angle:.0f} deg vs <= {target_depth:.0f} deg).",
                        "Try lowering your hips a little further, if comfortable.",
                        "Try lowering your hips a little further, if comfortable.",
                    ),
                )
        else:
            if self._in_active_rep and self._rep_min_primary < 138.0:
                rep_issues: List[FormIssue] = []
                if self._rep_min_primary > target_depth:
                    rep_issues.append(
                        _make_issue(
                            "insufficient_depth",
                            "Shallow Squat Depth",
                            "critical" if self._rep_min_primary > target_depth + 17.0 else "warning",
                            "hip",
                            self._rep_min_primary,
                            f"<= {target_depth:.0f} deg",
                            f"Squat depth is below the selected reference range (min knee {self._rep_min_primary:.0f} deg vs <= {target_depth:.0f} deg).",
                            "Try lowering your hips a little further, if comfortable.",
                            "Try lowering your hips a little further on the next rep, if comfortable.",
                        )
                    )
                if self._rep_max_lean > max_lean:
                    rep_issues.append(
                        _make_issue(
                            "excessive_forward_lean",
                            "Excessive Forward Lean",
                            "warning",
                            "torso",
                            self._rep_max_lean,
                            f"<= {max_lean:.0f} deg",
                            f"Torso leaned {self._rep_max_lean:.0f} deg forward during descent.",
                            "Keep your chest proud and drive knees outward as you descend.",
                            "Keep your chest proud and brace your core.",
                        )
                    )
                if self._rep_max_knee_diff > 18.0:
                    rep_issues.append(
                        _make_issue(
                            "asymmetric_stance",
                            "Uneven Knee Depth",
                            "warning",
                            "knee",
                            self._rep_max_knee_diff,
                            "<= 18 deg diff",
                            f"Left/right knee asymmetry reached {self._rep_max_knee_diff:.0f} deg.",
                            "Distribute your weight evenly across both feet.",
                            "Shift weight evenly between both feet.",
                        )
                    )
                completed_rep = self._finalize_rep(
                    rep_issues,
                    {"min_knee_angle": self._rep_min_primary, "max_torso_lean": self._rep_max_lean, "knee_diff": self._rep_max_knee_diff},
                    now,
                )
            self._in_active_rep = False
            self.phase = "standing"

        return self._build_frame_analysis(knee_angle, torso_lean, live_issues, completed_rep, now, {"knee_angle": knee_angle, "torso_lean": torso_lean, "knee_diff": knee_diff})

    # ------------------------------------------------------------------ #
    # 2. PUSH-UP                                                         #
    # ------------------------------------------------------------------ #
    def _analyze_pushup(self, landmarks: Optional[Sequence[Landmark]], now: float) -> FrameAnalysis:
        if not landmarks or len(landmarks) < 33:
            return self._empty_frame("Waiting for push-up side/front body view")
        side = pick_more_visible_side(landmarks, ("left_shoulder", "left_elbow", "left_wrist", "left_hip", "left_ankle"), ("right_shoulder", "right_elbow", "right_wrist", "right_hip", "right_ankle"))
        req = (f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist", f"{side}_hip", f"{side}_ankle")
        if not has_required_visibility(landmarks, req, threshold=0.35):
            return self._empty_frame("Position camera to see shoulder, elbow, wrist, hip, and ankle")

        sh = landmarks[LANDMARK_INDEX[f"{side}_shoulder"]]
        el = landmarks[LANDMARK_INDEX[f"{side}_elbow"]]
        wr = landmarks[LANDMARK_INDEX[f"{side}_wrist"]]
        hip = landmarks[LANDMARK_INDEX[f"{side}_hip"]]
        ank = landmarks[LANDMARK_INDEX[f"{side}_ankle"]]

        elbow_angle = self.smoother.update("pushup_elbow", calculate_angle(sh, el, wr))
        body_align = self.smoother.update("pushup_align", calculate_signed_alignment_angle(sh, hip, ank))

        self._frame_is_worst_moment = False
        live_issues: List[FormIssue] = []
        if body_align < 160.0:
            live_issues.append(
                _make_issue(
                    "hip_sag",
                    "Hip Sagging",
                    "critical",
                    "hip",
                    body_align,
                    "160-195 deg",
                    f"Hips dropped below neutral plank line ({body_align:.0f} deg vs 160-195 deg).",
                    "Squeeze your glutes and brace your core to keep a straight plank line.",
                    "Tighten your core and lift your hips slightly.",
                )
            )
        elif body_align > 195.0:
            live_issues.append(
                _make_issue(
                    "hip_pike",
                    "Hips Raised Too High",
                    "warning",
                    "hip",
                    body_align,
                    "160-195 deg",
                    f"Hips are piked high ({body_align:.0f} deg vs 160-195 deg).",
                    "Lower your hips slightly so shoulders, hips, and ankles align.",
                    "Lower your hips into a straight plank line.",
                )
            )

        target_elbow = self.calibration.pushup_target_elbow
        self._frame_is_worst_moment = False
        completed_rep: Optional[RepRecord] = None
        if elbow_angle < 145.0:
            if not self._in_active_rep:
                self._in_active_rep = True
                self._reset_rep_extrema(elbow_angle, now)
            self.phase = "lowering" if elbow_angle <= self._rep_min_primary + 3.0 else "pressing"
            if elbow_angle < self._rep_min_primary:
                self._rep_min_primary = elbow_angle
                self._rep_bottom_ts = now
                self._frame_is_worst_moment = True
            if body_align < self._rep_min_align:
                self._rep_min_align = body_align
                if body_align < 160.0:
                    self._frame_is_worst_moment = True
            self._rep_max_align = max(self._rep_max_align, body_align)
            if elbow_angle <= target_elbow:
                self.phase = "bottom (full depth)"
        else:
            if self._in_active_rep and self._rep_min_primary < 138.0:
                rep_issues: List[FormIssue] = []
                if self._rep_min_primary > target_elbow:
                    rep_issues.append(
                        _make_issue(
                            "insufficient_depth",
                            "Shallow Push-Up Depth",
                            "warning",
                            "elbow",
                            self._rep_min_primary,
                            f"<= {target_elbow:.0f} deg",
                            f"Push-up stopped early (min elbow {self._rep_min_primary:.0f} deg vs <= {target_elbow:.0f} deg).",
                            "Lower your chest closer to the floor until elbows bend near 90 degrees.",
                            "Lower your chest a little closer to the floor next rep.",
                        )
                    )
                if self._rep_min_align < 160.0:
                    rep_issues.append(
                        _make_issue(
                            "hip_sag",
                            "Hip Sagging",
                            "critical",
                            "hip",
                            self._rep_min_align,
                            "160-195 deg",
                            f"Hips sagged to {self._rep_min_align:.0f} deg during the push-up.",
                            "Squeeze your glutes and brace your core throughout the rep.",
                            "Keep your hips braced and level.",
                        )
                    )
                if self._rep_max_align > 195.0:
                    rep_issues.append(
                        _make_issue(
                            "hip_pike",
                            "Hips Piked High",
                            "warning",
                            "hip",
                            self._rep_max_align,
                            "160-195 deg",
                            f"Hips rose above neutral line ({self._rep_max_align:.0f} deg).",
                            "Keep your hips aligned with your shoulders and ankles.",
                            "Keep your hips down in a straight line.",
                        )
                    )
                completed_rep = self._finalize_rep(
                    rep_issues,
                    {"min_elbow_angle": self._rep_min_primary, "min_alignment": self._rep_min_align, "max_alignment": self._rep_max_align},
                    now,
                )
            self._in_active_rep = False
            self.phase = "top plank"

        return self._build_frame_analysis(elbow_angle, body_align, live_issues, completed_rep, now, {"elbow_angle": elbow_angle, "body_alignment": body_align})

    # ------------------------------------------------------------------ #
    # 3. LUNGE                                                           #
    # ------------------------------------------------------------------ #
    def _analyze_lunge(self, landmarks: Optional[Sequence[Landmark]], now: float) -> FrameAnalysis:
        req = ("left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle", "left_shoulder", "right_shoulder")
        if not has_required_visibility(landmarks, req, threshold=0.35):
            return self._empty_frame("Waiting for full body view for lunge analysis")

        assert landmarks is not None
        lh, rh = landmarks[LANDMARK_INDEX["left_hip"]], landmarks[LANDMARK_INDEX["right_hip"]]
        lk, rk = landmarks[LANDMARK_INDEX["left_knee"]], landmarks[LANDMARK_INDEX["right_knee"]]
        la, ra = landmarks[LANDMARK_INDEX["left_ankle"]], landmarks[LANDMARK_INDEX["right_ankle"]]
        ls, rs = landmarks[LANDMARK_INDEX["left_shoulder"]], landmarks[LANDMARK_INDEX["right_shoulder"]]

        left_knee = calculate_angle(lh, lk, la)
        right_knee = calculate_angle(rh, rk, ra)
        front_knee = self.smoother.update("lunge_knee", min(left_knee, right_knee))
        torso_lean = self.smoother.update("lunge_lean", vertical_inclination_angle(midpoint(ls, rs), midpoint(lh, rh)))

        target_knee = self.calibration.lunge_target_knee
        max_lean = self.calibration.lunge_max_lean
        self._frame_is_worst_moment = False

        self._frame_is_worst_moment = False
        live_issues: List[FormIssue] = []
        if torso_lean > max_lean and front_knee < 145.0:
            live_issues.append(
                _make_issue(
                    "forward_torso_lean",
                    "Forward Torso Lean",
                    "warning",
                    "torso",
                    torso_lean,
                    f"<= {max_lean:.0f} deg",
                    f"Torso leaned {torso_lean:.0f} deg forward during the lunge (target <= {max_lean:.0f} deg).",
                    "Keep your torso tall and stack your shoulders directly over your hips.",
                    "Keep your torso upright and shoulders back.",
                )
            )
        if front_knee < 68.0:
            live_issues.append(
                _make_issue(
                    "knee_over_toe",
                    "Excessive Knee Compression",
                    "warning",
                    "knee",
                    front_knee,
                    f"72-{target_knee:.0f} deg",
                    f"Front knee bent past 68 deg ({front_knee:.0f} deg), increasing joint stress.",
                    "Take a slightly longer step so your front shin stays closer to vertical.",
                    "Take a slightly longer step so your front knee stays behind your toes.",
                )
            )

        completed_rep: Optional[RepRecord] = None
        if front_knee < 145.0:
            if not self._in_active_rep:
                self._in_active_rep = True
                self._reset_rep_extrema(front_knee, now)
            self.phase = "lowering" if front_knee <= self._rep_min_primary + 3.0 else "rising"
            if front_knee < self._rep_min_primary:
                self._rep_min_primary = front_knee
                self._rep_bottom_ts = now
                self._frame_is_worst_moment = True
            self._rep_max_lean = max(self._rep_max_lean, torso_lean)
            if 72.0 <= front_knee <= target_knee:
                self.phase = "bottom lunge"
        else:
            if self._in_active_rep and self._rep_min_primary < 138.0:
                rep_issues: List[FormIssue] = []
                if self._rep_min_primary > target_knee:
                    rep_issues.append(
                        _make_issue(
                            "insufficient_depth",
                            "Shallow Lunge Depth",
                            "warning",
                            "knee",
                            self._rep_min_primary,
                            f"<= {target_knee:.0f} deg",
                            f"Front knee only reached {self._rep_min_primary:.0f} deg (target <= {target_knee:.0f} deg).",
                            "Drop your back knee a little closer to the floor for a deeper lunge.",
                            "Sink a little deeper into your next lunge.",
                        )
                    )
                if self._rep_max_lean > max_lean:
                    rep_issues.append(
                        _make_issue(
                            "forward_torso_lean",
                            "Forward Torso Lean",
                            "warning",
                            "torso",
                            self._rep_max_lean,
                            f"<= {max_lean:.0f} deg",
                            f"Torso leaned {self._rep_max_lean:.0f} deg forward during the lunge.",
                            "Keep your chest tall and shoulders stacked over your hips.",
                            "Stay tall through your torso.",
                        )
                    )
                if self._rep_min_primary < 68.0:
                    rep_issues.append(
                        _make_issue(
                            "knee_over_toe",
                            "Over-compressed Front Knee",
                            "warning",
                            "knee",
                            self._rep_min_primary,
                            "72-100 deg",
                            f"Front knee angle dropped to {self._rep_min_primary:.0f} deg.",
                            "Step slightly farther forward to keep your front shin vertical.",
                            "Step slightly farther forward next rep.",
                        )
                    )
                completed_rep = self._finalize_rep(
                    rep_issues,
                    {"min_front_knee": self._rep_min_primary, "max_torso_lean": self._rep_max_lean},
                    now,
                )
            self._in_active_rep = False
            self.phase = "standing"

        return self._build_frame_analysis(front_knee, torso_lean, live_issues, completed_rep, now, {"front_knee_angle": front_knee, "torso_lean": torso_lean})

    # ------------------------------------------------------------------ #
    # 4. PLANK (5-second hold intervals as tracked blocks)               #
    # ------------------------------------------------------------------ #
    def _analyze_plank(self, landmarks: Optional[Sequence[Landmark]], now: float) -> FrameAnalysis:
        if not landmarks or len(landmarks) < 33:
            return self._empty_frame("Waiting for side plank view")
        side = pick_more_visible_side(landmarks, ("left_shoulder", "left_elbow", "left_hip", "left_ankle"), ("right_shoulder", "right_elbow", "right_hip", "right_ankle"))
        req = (f"{side}_shoulder", f"{side}_elbow", f"{side}_hip", f"{side}_ankle")
        if not has_required_visibility(landmarks, req, threshold=0.35):
            return self._empty_frame("Position camera sideways to see shoulder, elbow, hip, and ankle")

        sh = landmarks[LANDMARK_INDEX[f"{side}_shoulder"]]
        el = landmarks[LANDMARK_INDEX[f"{side}_elbow"]]
        hip = landmarks[LANDMARK_INDEX[f"{side}_hip"]]
        ank = landmarks[LANDMARK_INDEX[f"{side}_ankle"]]

        body_align = self.smoother.update("plank_align", calculate_signed_alignment_angle(sh, hip, ank))
        elbow_stack = self.smoother.update("plank_stack", vertical_inclination_angle(sh, el))
        is_horizontal = abs(sh.x - ank.x) > abs(sh.y - ank.y) * 1.15

        self._frame_is_worst_moment = False
        live_issues: List[FormIssue] = []
        if is_horizontal:
            if body_align < 162.0:
                issue = _make_issue(
                    "hip_sag",
                    "Hip Sagging in Plank",
                    "critical",
                    "hip",
                    body_align,
                    "162-192 deg",
                    f"Hips dropped below neutral plank line ({body_align:.0f} deg vs 162-192 deg).",
                    "Pull your belly button toward your spine and squeeze your glutes.",
                    "Lift your hips slightly and brace your core.",
                )
                live_issues.append(issue)
                self._plank_block_issues[issue.code] = issue
            elif body_align > 192.0:
                issue = _make_issue(
                    "hip_pike",
                    "Hips Piked Too High",
                    "warning",
                    "hip",
                    body_align,
                    "162-192 deg",
                    f"Hips are raised too high ({body_align:.0f} deg vs 162-192 deg).",
                    "Lower your hips slightly until shoulders, hips, and ankles align.",
                    "Drop your hips slightly into a flat plank.",
                )
                live_issues.append(issue)
                self._plank_block_issues[issue.code] = issue
            if elbow_stack > 22.0:
                issue = _make_issue(
                    "shoulder_drift",
                    "Elbows Not Stacked Under Shoulders",
                    "warning",
                    "elbow",
                    elbow_stack,
                    "<= 22 deg",
                    f"Upper arm tilted {elbow_stack:.0f} deg away from vertical.",
                    "Stack your elbows directly beneath your shoulders.",
                    "Stack your elbows directly beneath your shoulders.",
                )
                live_issues.append(issue)
                self._plank_block_issues[issue.code] = issue

            self._frame_is_worst_moment = len(live_issues) > 0
            if self._plank_hold_start is None:
                self._plank_hold_start = now
                self._plank_last_block_time = now
                self._plank_block_issues.clear()
            hold_elapsed = now - self._plank_hold_start
            self.phase = f"holding ({hold_elapsed:.0f}s)"
        else:
            self._plank_hold_start = None
            self._plank_last_block_time = None
            self._plank_block_issues.clear()
            self.phase = "get into plank position"

        completed_rep: Optional[RepRecord] = None
        if is_horizontal and self._plank_last_block_time is not None and (now - self._plank_last_block_time) >= 5.0:
            completed_rep = self._finalize_rep(
                list(self._plank_block_issues.values()),
                {"body_alignment": body_align, "elbow_stack": elbow_stack},
                now,
            )
            self._plank_last_block_time = now
            self._plank_block_issues.clear()

        return self._build_frame_analysis(body_align, elbow_stack, live_issues, completed_rep, now, {"body_alignment": body_align, "elbow_stack": elbow_stack})

    # ------------------------------------------------------------------ #
    # 5. BICEP CURL                                                      #
    # ------------------------------------------------------------------ #
    def _analyze_bicep_curl(self, landmarks: Optional[Sequence[Landmark]], now: float) -> FrameAnalysis:
        if not landmarks or len(landmarks) < 33:
            return self._empty_frame("Waiting for upper-body view for bicep curls")
        side = pick_more_visible_side(landmarks, ("left_shoulder", "left_elbow", "left_wrist", "left_hip"), ("right_shoulder", "right_elbow", "right_wrist", "right_hip"))
        req = (f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist", f"{side}_hip")
        if not has_required_visibility(landmarks, req, threshold=0.35):
            return self._empty_frame("Show shoulder, elbow, wrist, and hip clearly in frame")

        sh = landmarks[LANDMARK_INDEX[f"{side}_shoulder"]]
        el = landmarks[LANDMARK_INDEX[f"{side}_elbow"]]
        wr = landmarks[LANDMARK_INDEX[f"{side}_wrist"]]
        hip = landmarks[LANDMARK_INDEX[f"{side}_hip"]]

        elbow_angle = self.smoother.update("curl_elbow", calculate_angle(sh, el, wr))
        upper_arm_swing = self.smoother.update("curl_swing", calculate_angle(hip, sh, el))

        self._frame_is_worst_moment = False
        live_issues: List[FormIssue] = []
        if upper_arm_swing > 25.0:
            live_issues.append(
                _make_issue(
                    "elbow_swing",
                    "Upper-Arm Swing",
                    "warning",
                    "elbow",
                    upper_arm_swing,
                    "<= 25 deg",
                    f"Upper arm swung {upper_arm_swing:.0f} deg forward (target <= 25 deg).",
                    "Pin your elbows close to your ribs and avoid using torso momentum.",
                    "Keep your elbows pinned at your sides.",
                )
            )

        target_peak = self.calibration.curl_target_peak
        self._frame_is_worst_moment = False
        completed_rep: Optional[RepRecord] = None
        if elbow_angle < 125.0:
            if not self._in_active_rep:
                self._in_active_rep = True
                start_ext = self._rep_max_primary if self._rep_max_primary > 0 else 160.0
                self._reset_rep_extrema(elbow_angle, now)
                self._rep_start_ext = start_ext
            self.phase = "curling up" if elbow_angle <= self._rep_min_primary + 3.0 else "lowering"
            if elbow_angle < self._rep_min_primary:
                self._rep_min_primary = elbow_angle
                self._rep_bottom_ts = now
                self._frame_is_worst_moment = True
            self._rep_max_swing = max(self._rep_max_swing, upper_arm_swing)
            if elbow_angle <= target_peak:
                self.phase = "peak contraction"
        else:
            self._rep_max_primary = max(self._rep_max_primary, elbow_angle)
            if self._in_active_rep and self._rep_min_primary < 95.0:
                rep_issues: List[FormIssue] = []
                if self._rep_min_primary > target_peak:
                    rep_issues.append(
                        _make_issue(
                            "incomplete_curl",
                            "Incomplete Curl Peak",
                            "warning",
                            "elbow",
                            self._rep_min_primary,
                            f"<= {target_peak:.0f} deg",
                            f"Curl stopped at {self._rep_min_primary:.0f} deg (target <= {target_peak:.0f} deg).",
                            "Curl the weight a little higher toward your shoulder to complete the contraction.",
                            "Curl a little higher at the top of the rep.",
                        )
                    )
                if self._rep_start_ext < 148.0:
                    rep_issues.append(
                        _make_issue(
                            "incomplete_extension",
                            "Incomplete Bottom Extension",
                            "warning",
                            "elbow",
                            self._rep_start_ext,
                            ">= 148 deg",
                            f"Arm only extended to {self._rep_start_ext:.0f} deg before starting the curl.",
                            "Lower the weight smoothly until your arm is nearly straight.",
                            "Extend your arm more fully at the bottom.",
                        )
                    )
                if self._rep_max_swing > 25.0:
                    rep_issues.append(
                        _make_issue(
                            "elbow_swing",
                            "Upper-Arm Swing",
                            "warning",
                            "elbow",
                            self._rep_max_swing,
                            "<= 25 deg",
                            f"Upper arm swung {self._rep_max_swing:.0f} deg during the curl.",
                            "Pin your elbows to your ribs and control the weight without swinging.",
                            "Keep your elbows pinned to your sides.",
                        )
                    )
                completed_rep = self._finalize_rep(
                    rep_issues,
                    {"min_elbow_angle": self._rep_min_primary, "max_swing": self._rep_max_swing, "start_extension": self._rep_start_ext},
                    now,
                )
            self._in_active_rep = False
            self.phase = "extended"

        return self._build_frame_analysis(elbow_angle, upper_arm_swing, live_issues, completed_rep, now, {"elbow_angle": elbow_angle, "upper_arm_swing": upper_arm_swing})

    def _compute_symmetry(self, landmarks: Optional[Sequence[Landmark]]) -> Tuple[float, float, str]:
        """Return (symmetry_pct, bias [-1..+1], label) comparing left vs right joint angles."""
        if not landmarks or len(landmarks) < 33:
            return 100.0, 0.0, "Waiting"

        if self.exercise in ("squat", "lunge"):
            req = ("left_hip", "left_knee", "left_ankle", "right_hip", "right_knee", "right_ankle")
            if not has_required_visibility(landmarks, req, threshold=0.35):
                return 100.0, 0.0, "Side View"
            lk = calculate_angle(landmarks[LANDMARK_INDEX["left_hip"]], landmarks[LANDMARK_INDEX["left_knee"]], landmarks[LANDMARK_INDEX["left_ankle"]])
            rk = calculate_angle(landmarks[LANDMARK_INDEX["right_hip"]], landmarks[LANDMARK_INDEX["right_knee"]], landmarks[LANDMARK_INDEX["right_ankle"]])
            diff = lk - rk  # >0 means right bent deeper (smaller angle)
            if self.exercise == "lunge":
                # In lunges front/back leg intentionally differ; compare hip level symmetry instead
                hip_y_diff = (landmarks[LANDMARK_INDEX["left_hip"]].y - landmarks[LANDMARK_INDEX["right_hip"]].y) * 180.0
                abs_d = abs(hip_y_diff)
                pct = max(40.0, min(100.0, 100.0 - abs_d * 2.5))
                bias = max(-1.0, min(1.0, hip_y_diff / 18.0))
                lbl = f"Hips Balanced ({pct:.0f}%)" if abs_d < 5.0 else f"Hip Tilt {abs_d:.0f}%"
                return round(pct, 1), round(bias, 2), lbl
            abs_d = abs(diff)
            pct = max(35.0, min(100.0, 100.0 - abs_d * 2.2))
            bias = max(-1.0, min(1.0, diff / 25.0))
            if abs_d <= 6.0:
                return round(pct, 1), round(bias, 2), f"Balanced ({pct:.0f}%)"
            side = "Right" if diff > 0 else "Left"
            return round(pct, 1), round(bias, 2), f"{side} deeper (+{abs_d:.0f} deg)"

        req = ("left_shoulder", "left_elbow", "left_wrist", "right_shoulder", "right_elbow", "right_wrist")
        if has_required_visibility(landmarks, req, threshold=0.35):
            le = calculate_angle(landmarks[LANDMARK_INDEX["left_shoulder"]], landmarks[LANDMARK_INDEX["left_elbow"]], landmarks[LANDMARK_INDEX["left_wrist"]])
            re = calculate_angle(landmarks[LANDMARK_INDEX["right_shoulder"]], landmarks[LANDMARK_INDEX["right_elbow"]], landmarks[LANDMARK_INDEX["right_wrist"]])
            diff = le - re
            abs_d = abs(diff)
            if self.exercise == "bicep_curl" and abs_d > 35.0:
                return 100.0, 0.0, "Single-Arm Mode"
            pct = max(35.0, min(100.0, 100.0 - abs_d * 2.0))
            bias = max(-1.0, min(1.0, diff / 25.0))
            lbl = f"Balanced ({pct:.0f}%)" if abs_d <= 7.0 else f"{'Right' if diff > 0 else 'Left'} +{abs_d:.0f} deg"
            return round(pct, 1), round(bias, 2), lbl
        return 100.0, 0.0, "Side View"

    def _build_frame_analysis(
        self,
        primary_angle: float,
        secondary_angle: float,
        live_issues: List[FormIssue],
        completed_rep: Optional[RepRecord],
        now: float,
        metrics: Dict[str, float],
    ) -> FrameAnalysis:
        trends = self.tracker.compute_trends()
        highlighted = sorted({issue.joint_group for issue in live_issues})
        voice_prompt = self._pick_voice_prompt(live_issues, completed_rep, now)
        sym_pct, sym_bias, sym_label = self._compute_symmetry(self._latest_landmarks)

        if completed_rep is not None:
            if completed_rep.is_clean:
                status_msg = f"Rep #{completed_rep.rep_index} Clean ({completed_rep.form_score:.0f}%)"
                coach_msg = "Great control and full range of motion!"
            else:
                top = completed_rep.issues[0]
                status_msg = f"Rep #{completed_rep.rep_index}: {top.title}"
                coach_msg = f"{top.detection_summary} {top.improvement_tip}"
        elif live_issues:
            top = live_issues[0]
            status_msg = f"Check: {top.title}"
            coach_msg = f"{top.detection_summary} {top.improvement_tip}"
        else:
            status_msg = f"{EXERCISES[self.exercise].display_name} — {self.phase.title()}"
            coach_msg = EXERCISES[self.exercise].summary

        if live_issues:
            live_penalty = sum(22.0 if i.severity == "critical" else 12.0 for i in live_issues)
            frame_score = max(25.0, 100.0 - live_penalty)
        else:
            frame_score = 100.0 if not self.tracker.reps else max(80.0, self.tracker.average_form_score())

        return FrameAnalysis(
            exercise=self.exercise,
            rep_count=self.rep_count,
            phase=self.phase,
            primary_angle=round(primary_angle, 1),
            secondary_angle=round(secondary_angle, 1),
            form_score=round(frame_score, 1),
            is_visible=True,
            live_issues=live_issues,
            highlighted_joints=highlighted,
            last_completed_rep=completed_rep,
            status_message=status_msg,
            coach_message=coach_msg,
            voice_prompt=voice_prompt,
            improvement_trends=trends,
            metrics={k: round(v, 1) for k, v in metrics.items()},
            fatigue_insight=self.tracker.compute_fatigue_drift(),
            cue_stats=self.tracker.compute_cue_effectiveness(),
            is_worst_moment=self._frame_is_worst_moment,
            symmetry_pct=sym_pct,
            symmetry_bias=sym_bias,
            symmetry_label=sym_label,
            clean_streak=self.tracker.current_clean_streak(),
            best_clean_streak=self.tracker.best_clean_streak(),
        )


# ------------------------------------------------------------------ #
# Synthetic Pose Generator for Guided PC Demo & Automated Tests      #
# ------------------------------------------------------------------ #
def generate_demo_landmarks(
    exercise: str,
    phase_t: float,
    fault_mode: bool = False,
) -> List[Landmark]:
    """Generate a valid 33-landmark pose frame for any exercise at cycle phase t in [0, 1]."""
    lms = [Landmark(0.5, 0.5, 0.0, 0.98) for _ in range(33)]
    cycle = 0.5 - 0.5 * math.cos(2.0 * math.pi * phase_t)  # 0 -> 1 -> 0

    def set_pt(name: str, x: float, y: float) -> None:
        lms[LANDMARK_INDEX[name]] = Landmark(x, y, 0.0, 0.99)

    if exercise == "squat":
        # Side-ish/front squat: depth reaches ~86 deg clean, or ~112 deg shallow if fault_mode
        drop = (0.14 if fault_mode else 0.23) * cycle
        lean_x = (0.12 if fault_mode else 0.04) * cycle
        hip_y = 0.48 + drop
        knee_x_off = 0.09 if not fault_mode else 0.06
        set_pt("nose", 0.50 - lean_x, 0.16 + drop * 0.9)
        set_pt("left_shoulder", 0.44 - lean_x, 0.25 + drop * 0.85)
        set_pt("right_shoulder", 0.56 - lean_x, 0.25 + drop * 0.85)
        set_pt("left_elbow", 0.40 - lean_x, 0.37 + drop * 0.7)
        set_pt("right_elbow", 0.60 - lean_x, 0.37 + drop * 0.7)
        set_pt("left_wrist", 0.42 - lean_x, 0.34 + drop * 0.6)
        set_pt("right_wrist", 0.58 - lean_x, 0.34 + drop * 0.6)
        set_pt("left_hip", 0.45, hip_y)
        set_pt("right_hip", 0.55, hip_y)
        set_pt("left_knee", 0.44 - knee_x_off * cycle, 0.68 + drop * 0.12)
        set_pt("right_knee", 0.56 + knee_x_off * cycle, 0.68 + drop * 0.12)
        set_pt("left_ankle", 0.45, 0.88)
        set_pt("right_ankle", 0.55, 0.88)

    elif exercise == "pushup":
        # Horizontal side view: straight arm (~170 deg) at top, ~84 deg clean / ~122 deg shallow at bottom
        chest_drop = (0.06 if fault_mode else 0.14) * cycle
        hip_sag = (0.10 if fault_mode else 0.0)
        sh_y = 0.42 + chest_drop
        hip_y = 0.56 + chest_drop * 0.5 + hip_sag
        el_x = 0.295 + (0.045 if fault_mode else 0.09) * cycle
        el_y = 0.57 + 0.01 * cycle
        set_pt("nose", 0.21, sh_y - 0.03)
        for s in ("left", "right"):
            set_pt(f"{s}_shoulder", 0.28, sh_y)
            set_pt(f"{s}_elbow", el_x, el_y)
            set_pt(f"{s}_wrist", 0.29, 0.72)
            set_pt(f"{s}_hip", 0.55, hip_y)
            set_pt(f"{s}_knee", 0.68, 0.63 + hip_sag * 0.3)
            set_pt(f"{s}_ankle", 0.82, 0.70)

    elif exercise == "lunge":
        drop = (0.10 if fault_mode else 0.21) * cycle
        lean_x = (0.11 if fault_mode else 0.02) * cycle
        hip_y = 0.48 + drop
        set_pt("nose", 0.50 + lean_x, 0.17 + drop)
        set_pt("left_shoulder", 0.46 + lean_x, 0.26 + drop)
        set_pt("right_shoulder", 0.54 + lean_x, 0.26 + drop)
        set_pt("left_elbow", 0.43 + lean_x, 0.39 + drop)
        set_pt("right_elbow", 0.57 + lean_x, 0.39 + drop)
        set_pt("left_wrist", 0.45 + lean_x, 0.48 + drop)
        set_pt("right_wrist", 0.55 + lean_x, 0.48 + drop)
        set_pt("left_hip", 0.47, hip_y)
        set_pt("right_hip", 0.53, hip_y)
        set_pt("left_knee", 0.48 + 0.16 * cycle, 0.68 + drop * 0.10)
        set_pt("left_ankle", 0.48 + 0.17 * cycle, 0.88)
        set_pt("right_knee", 0.52 - 0.14 * cycle, 0.68 + drop * 0.45)
        set_pt("right_ankle", 0.52 - 0.23 * cycle, 0.88)

    elif exercise == "plank":
        sag = 0.09 if fault_mode else 0.0
        for s in ("left", "right"):
            set_pt(f"{s}_shoulder", 0.26, 0.48)
            set_pt(f"{s}_elbow", 0.26 + (0.09 if fault_mode else 0.0), 0.65)
            set_pt(f"{s}_wrist", 0.19, 0.65)
            set_pt(f"{s}_hip", 0.53, 0.53 + sag)
            set_pt(f"{s}_knee", 0.69, 0.57 + sag * 0.4)
            set_pt(f"{s}_ankle", 0.84, 0.61)
        set_pt("nose", 0.18, 0.45)

    else:  # bicep_curl
        # Upright side/front view: curl wrist from bottom (165 deg) up to ~40 deg (clean) or ~70 deg (fault)
        max_rad = math.radians(115 if fault_mode else 142)
        theta = math.radians(10) + max_rad * cycle
        swing = (0.09 if fault_mode else 0.01) * cycle
        sh_x, sh_y = 0.48, 0.28
        el_x, el_y = sh_x + swing, 0.46
        forearm = 0.17
        wr_x = el_x + forearm * math.sin(theta)
        wr_y = el_y + forearm * math.cos(theta)
        set_pt("nose", 0.48, 0.16)
        set_pt("left_shoulder", sh_x, sh_y)
        set_pt("right_shoulder", sh_x + 0.10, sh_y)
        set_pt("left_elbow", el_x, el_y)
        set_pt("right_elbow", sh_x + 0.12, el_y)
        set_pt("left_wrist", wr_x, wr_y)
        set_pt("right_wrist", sh_x + 0.12, 0.63)
        set_pt("left_hip", 0.47, 0.55)
        set_pt("right_hip", 0.57, 0.55)
        set_pt("left_knee", 0.47, 0.73)
        set_pt("right_knee", 0.57, 0.73)
        set_pt("left_ankle", 0.47, 0.89)
        set_pt("right_ankle", 0.57, 0.89)

    return lms
