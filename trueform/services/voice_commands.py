"""Hands-free voice command parser and optional Windows SAPI speech listener."""

from __future__ import annotations

import subprocess
import threading
from dataclasses import dataclass
from typing import Callable, Optional


@dataclass(frozen=True)
class VoiceAction:
    """Normalized command action parsed from speech or quick command text."""

    action: str  # "start_webcam" | "start_demo" | "stop" | "reset" | "save" | "calibrate" | "check_framing" | "start_circuit" | "switch_exercise"
    payload: Optional[str] = None
    label: str = ""


_EXERCISE_ALIASES = {
    "squat": "squat",
    "squats": "squat",
    "pushup": "pushup",
    "push-up": "pushup",
    "pushups": "pushup",
    "push up": "pushup",
    "push ups": "pushup",
    "lunge": "lunge",
    "lunges": "lunge",
    "plank": "plank",
    "planks": "plank",
    "curl": "bicep_curl",
    "curls": "bicep_curl",
    "bicep": "bicep_curl",
    "bicep curl": "bicep_curl",
    "bicep curls": "bicep_curl",
}


def parse_voice_command(transcript: str) -> Optional[VoiceAction]:
    """Parse a spoken or typed command phrase into a VoiceAction."""
    text = " ".join(transcript.lower().strip().split())
    if not text:
        return None

    if "webcam" in text or "camera" in text or text in ("start", "start set", "begin"):
        return VoiceAction("start_webcam", label="Start Webcam")
    if "demo" in text:
        return VoiceAction("start_demo", label="Start Guided Demo")
    if "circuit" in text:
        return VoiceAction("start_circuit", label="Start Guided Circuit")
    if "stop" in text or "pause" in text:
        return VoiceAction("stop", label="Stop Session")
    if "reset" in text or "clear" in text:
        return VoiceAction("reset", label="Reset Set")
    if "save" in text:
        return VoiceAction("save", label="Save Workout")
    if "calibrat" in text:
        return VoiceAction("calibrate", label="Calibrate Form")
    if "fram" in text or "setup" in text:
        return VoiceAction("check_framing", label="Check Camera Framing")

    for alias, ex_key in sorted(_EXERCISE_ALIASES.items(), key=lambda kv: -len(kv[0])):
        if alias in text:
            return VoiceAction("switch_exercise", payload=ex_key, label=f"Switch to {ex_key}")

    return None


class WindowsSpeechListener:
    """Optional background Windows System.Speech recognizer when a speech pack is installed."""

    def __init__(self, on_command: Callable[[str], None]) -> None:
        self._on_command = on_command
        self._proc: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False

    @staticmethod
    def has_windows_recognizer() -> bool:
        """Return True if at least one System.Speech recognizer is installed."""
        try:
            res = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "Add-Type -AssemblyName System.Speech; "
                    "[System.Speech.Recognition.SpeechRecognitionEngine]::InstalledRecognizers().Count",
                ],
                capture_output=True,
                text=True,
                timeout=3,
            )
            return res.returncode == 0 and int((res.stdout or "0").strip() or "0") > 0
        except Exception:
            return False

    def start(self) -> bool:
        """Start listening via Windows System.Speech if an installed recognizer exists."""
        if self._running or not self.has_windows_recognizer():
            return False

        ps_script = (
            "Add-Type -AssemblyName System.Speech; "
            "$rec = New-Object System.Speech.Recognition.SpeechRecognitionEngine; "
            "$c = New-Object System.Speech.Recognition.Choices('start webcam','start demo','start circuit',"
            "'stop workout','reset set','save workout','calibrate form','check framing',"
            "'switch to squat','switch to push up','switch to lunge','switch to plank','switch to bicep curl'); "
            "$gb = New-Object System.Speech.Recognition.GrammarBuilder($c); "
            "$rec.LoadGrammar((New-Object System.Speech.Recognition.Grammar($gb))); "
            "$rec.SetInputToDefaultAudioDevice(); "
            "while ($true) { $r = $rec.Recognize(); if ($r) { [Console]::Out.WriteLine($r.Text); [Console]::Out.Flush() } }"
        )
        try:
            self._proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-Command", ps_script],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            self._running = True
            self._thread = threading.Thread(target=self._read_loop, daemon=True, name="TrueFormVoiceCmd")
            self._thread.start()
            return True
        except Exception:
            self._running = False
            return False

    def _read_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        while self._running:
            line = self._proc.stdout.readline()
            if not line:
                break
            cleaned = line.strip()
            if cleaned:
                self._on_command(cleaned)

    def stop(self) -> None:
        """Stop the background speech listener."""
        self._running = False
        if self._proc is not None:
            try:
                self._proc.terminate()
            except Exception:
                pass
            self._proc = None
