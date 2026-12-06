"""Guided Workout Circuit and Smart Rest Timer service."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from trueform.config import EXERCISES


@dataclass(frozen=True)
class CircuitStep:
    """Single stage in a multi-exercise guided circuit."""

    exercise: str
    target_reps: int
    rest_seconds: int


@dataclass(frozen=True)
class CircuitUpdate:
    """State transition emitted by CircuitRunner on each tick."""

    state: str  # "idle" | "working" | "resting" | "completed"
    active_exercise: str
    step_index: int
    total_steps: int
    target_reps: int
    rest_remaining: int
    status_text: str
    switched_exercise: Optional[str] = None
    voice_cue: Optional[str] = None


CIRCUIT_PRESETS: Dict[str, Tuple[CircuitStep, ...]] = {
    "Quick Full-Body": (
        CircuitStep("squat", target_reps=5, rest_seconds=15),
        CircuitStep("pushup", target_reps=5, rest_seconds=15),
        CircuitStep("plank", target_reps=2, rest_seconds=0),
    ),
    "Lower & Core Burn": (
        CircuitStep("squat", target_reps=10, rest_seconds=30),
        CircuitStep("lunge", target_reps=10, rest_seconds=30),
        CircuitStep("plank", target_reps=3, rest_seconds=0),
    ),
    "Upper Strength": (
        CircuitStep("pushup", target_reps=10, rest_seconds=30),
        CircuitStep("bicep_curl", target_reps=10, rest_seconds=30),
        CircuitStep("plank", target_reps=2, rest_seconds=0),
    ),
}


class CircuitRunner:
    """Coordinates exercise targets, rest countdowns, and automatic transitions."""

    def __init__(self) -> None:
        self.steps: List[CircuitStep] = []
        self.preset_name: str = ""
        self.step_index: int = 0
        self.state: str = "idle"
        self._rest_end_ts: float = 0.0
        self._last_announced_sec: int = -1

    def start(self, preset_name: str, now: Optional[float] = None) -> CircuitUpdate:
        """Start a named circuit preset."""
        if preset_name not in CIRCUIT_PRESETS:
            raise ValueError(f"Unknown circuit preset: {preset_name}")
        self.preset_name = preset_name
        self.steps = list(CIRCUIT_PRESETS[preset_name])
        self.step_index = 0
        self.state = "working"
        self._rest_end_ts = 0.0
        self._last_announced_sec = -1
        cur = self.steps[0]
        ex_name = EXERCISES[cur.exercise].display_name
        return CircuitUpdate(
            state="working",
            active_exercise=cur.exercise,
            step_index=0,
            total_steps=len(self.steps),
            target_reps=cur.target_reps,
            rest_remaining=0,
            status_text=f"Circuit [{preset_name}] 1/{len(self.steps)}: {ex_name} (0/{cur.target_reps})",
            switched_exercise=cur.exercise,
            voice_cue=f"Starting {preset_name} circuit. First up: {cur.target_reps} {ex_name}.",
        )

    def stop(self) -> None:
        """Abort the active circuit."""
        self.state = "idle"
        self.steps = []
        self.step_index = 0

    def update(self, current_reps: int, now: Optional[float] = None) -> Optional[CircuitUpdate]:
        """Advance circuit state given current exercise rep count and wall clock."""
        if self.state in ("idle", "completed") or not self.steps:
            return None

        ts = now if now is not None else time.time()
        cur = self.steps[self.step_index]
        ex_name = EXERCISES[cur.exercise].display_name

        if self.state == "working":
            if current_reps >= cur.target_reps:
                if self.step_index >= len(self.steps) - 1:
                    self.state = "completed"
                    return CircuitUpdate(
                        state="completed",
                        active_exercise=cur.exercise,
                        step_index=self.step_index,
                        total_steps=len(self.steps),
                        target_reps=cur.target_reps,
                        rest_remaining=0,
                        status_text=f"Circuit Complete! All {len(self.steps)} stages finished.",
                        voice_cue="Circuit complete! Amazing work.",
                    )
                if cur.rest_seconds > 0:
                    self.state = "resting"
                    self._rest_end_ts = ts + cur.rest_seconds
                    self._last_announced_sec = cur.rest_seconds
                    nxt = self.steps[self.step_index + 1]
                    nxt_name = EXERCISES[nxt.exercise].display_name
                    return CircuitUpdate(
                        state="resting",
                        active_exercise=cur.exercise,
                        step_index=self.step_index,
                        total_steps=len(self.steps),
                        target_reps=cur.target_reps,
                        rest_remaining=cur.rest_seconds,
                        status_text=f"Rest {cur.rest_seconds}s — Next: {nxt_name} ({nxt.target_reps} reps)",
                        voice_cue=f"Great set! Rest {cur.rest_seconds} seconds before {nxt_name}.",
                    )
                return self._advance_to_next()

            return CircuitUpdate(
                state="working",
                active_exercise=cur.exercise,
                step_index=self.step_index,
                total_steps=len(self.steps),
                target_reps=cur.target_reps,
                rest_remaining=0,
                status_text=f"Circuit {self.step_index + 1}/{len(self.steps)}: {ex_name} ({current_reps}/{cur.target_reps})",
            )

        if self.state == "resting":
            remaining = max(0, int(round(self._rest_end_ts - ts)))
            if remaining <= 0:
                return self._advance_to_next()
            voice = None
            if remaining in (10, 5, 3, 2, 1) and remaining != self._last_announced_sec:
                self._last_announced_sec = remaining
                voice = f"{remaining}" if remaining <= 3 else f"{remaining} seconds"
            nxt = self.steps[self.step_index + 1]
            nxt_name = EXERCISES[nxt.exercise].display_name
            return CircuitUpdate(
                state="resting",
                active_exercise=cur.exercise,
                step_index=self.step_index,
                total_steps=len(self.steps),
                target_reps=cur.target_reps,
                rest_remaining=remaining,
                status_text=f"Rest: {remaining}s remaining — Up next: {nxt_name}",
                voice_cue=voice,
            )
        return None

    def _advance_to_next(self) -> CircuitUpdate:
        self.step_index += 1
        self.state = "working"
        nxt = self.steps[self.step_index]
        nxt_name = EXERCISES[nxt.exercise].display_name
        return CircuitUpdate(
            state="working",
            active_exercise=nxt.exercise,
            step_index=self.step_index,
            total_steps=len(self.steps),
            target_reps=nxt.target_reps,
            rest_remaining=0,
            status_text=f"Circuit {self.step_index + 1}/{len(self.steps)}: {nxt_name} (0/{nxt.target_reps})",
            switched_exercise=nxt.exercise,
            voice_cue=f"Go! Begin {nxt.target_reps} {nxt_name}.",
        )
