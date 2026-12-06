"""Personalized exercise and form-improvement recommendations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from trueform.config import EXERCISE_ORDER, EXERCISES
from trueform.services.database import Database


@dataclass(frozen=True)
class ExerciseRecommendation:
    """Actionable training recommendation tailored to the user's history."""

    exercise: str
    title: str
    reason: str
    suggested_target: str


def generate_recommendations(db: Database, user_id: int) -> List[ExerciseRecommendation]:
    """Build personalized recommendations from workout history and form-error patterns."""
    sessions = db.get_user_sessions(user_id, limit=50)
    issues = db.get_issue_breakdown(user_id)

    if not sessions:
        return [
            ExerciseRecommendation(
                exercise="squat",
                title="Start with Bodyweight Squats",
                reason="Establish a baseline across 10 reps so TrueForm can track depth and posture trends.",
                suggested_target="2 sets x 10 reps (aim for knee angle <= 95 deg)",
            ),
            ExerciseRecommendation(
                exercise="plank",
                title="Core Stability Baseline: Plank",
                reason="Stronger core bracing directly prevents hip sag and forward lean in squats and push-ups.",
                suggested_target="3 holds x 20 seconds",
            ),
            ExerciseRecommendation(
                exercise="pushup",
                title="Upper-Body Push-Up Form Check",
                reason="Analyze elbow depth and hip alignment with real-time voice coaching.",
                suggested_target="2 sets x 8-10 controlled reps",
            ),
        ]

    recs: List[ExerciseRecommendation] = []
    # 1. Address most frequent form error
    if issues:
        top = issues[0]
        recs.append(
            ExerciseRecommendation(
                exercise=sessions[0].exercise,
                title=f"Form Focus: Fix {top.issue_title}",
                reason=f"Detected {top.occurrences} times in recent sets. Cue: {top.last_tip}",
                suggested_target="Slow 3-second tempo for 10 clean reps",
            )
        )

    # 2. Recommend lowest-practiced exercise for balanced training
    counts: Dict[str, int] = {ex: 0 for ex in EXERCISE_ORDER}
    scores: Dict[str, List[float]] = {ex: [] for ex in EXERCISE_ORDER}
    for s in sessions:
        if s.exercise in counts:
            counts[s.exercise] += 1
            scores[s.exercise].append(s.avg_form_score)

    least_practiced = min(EXERCISE_ORDER, key=lambda ex: counts[ex])
    spec = EXERCISES[least_practiced]
    if counts[least_practiced] == 0:
        recs.append(
            ExerciseRecommendation(
                exercise=least_practiced,
                title=f"Try {spec.display_name} Today",
                reason="You haven't logged this movement yet — balance your training plan.",
                suggested_target=spec.target_range_text,
            )
        )
    else:
        weakest = min(
            (ex for ex in EXERCISE_ORDER if scores[ex]),
            key=lambda ex: sum(scores[ex]) / len(scores[ex]),
        )
        avg_w = sum(scores[weakest]) / len(scores[weakest])
        recs.append(
            ExerciseRecommendation(
                exercise=weakest,
                title=f"Polish {EXERCISES[weakest].display_name} Technique",
                reason=f"Current average form score is {avg_w:.0f}%. Aim to beat it on your next set.",
                suggested_target="Target >= 90% form score across 10 reps",
            )
        )

    # 3. Highlight highest-impact coaching cue from Cue-to-Correction tracking
    effective_cues = db.get_effective_cues(user_id)
    if effective_cues:
        best = effective_cues[0]
        recs.append(
            ExerciseRecommendation(
                exercise=sessions[0].exercise,
                title=f"Your Most Effective Cue ({best['avg_effectiveness']:.0f}% success)",
                reason=f"For {best['issue_title']}, you corrected fastest after hearing: \"{best['cue_text']}\".",
                suggested_target="Keep Voice Coach enabled to reinforce this cue",
            )
        )

    # 4. Core conditioning recommendation if push-up or squat issues involve hip/torso
    if any(i.issue_code in ("hip_sag", "excessive_forward_lean", "forward_torso_lean") for i in issues):
        recs.append(
            ExerciseRecommendation(
                exercise="plank",
                title="Add Plank Bracing Intervals",
                reason="Core stability reduces hip sag in push-ups and forward torso lean in squats/lunges.",
                suggested_target="3 intervals x 15-25s neutral alignment",
            )
        )

    return recs[:4]
