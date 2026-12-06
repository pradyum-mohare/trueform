"""Non-blocking offline Windows TTS voice coach built on pyttsx3."""

from __future__ import annotations

import queue
import threading
import time
from typing import Optional


class VoiceCoach:
    """Dedicated background TTS worker so voice cues never stall the video loop."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._queue: "queue.Queue[Optional[str]]" = queue.Queue(maxsize=3)
        self._stop_event = threading.Event()
        self._last_spoken = ""
        self._last_time = 0.0
        self._thread = threading.Thread(target=self._worker, daemon=True, name="TrueFormTTS")
        self._thread.start()

    def set_enabled(self, enabled: bool) -> None:
        """Enable or mute voice coaching."""
        self.enabled = enabled

    def speak(self, text: str) -> None:
        """Queue a coaching instruction if voice is enabled and cooldown elapsed."""
        if not self.enabled or not text.strip():
            return
        now = time.time()
        if text == self._last_spoken and (now - self._last_time) < 4.0:
            return
        self._last_spoken = text
        self._last_time = now
        # Drop stale pending prompts so the newest cue is spoken promptly
        while self._queue.full():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        try:
            self._queue.put_nowait(text)
        except queue.Full:
            pass

    def _worker(self) -> None:
        engine = None
        try:
            import pyttsx3  # type: ignore

            engine = pyttsx3.init()
            engine.setProperty("rate", 172)
            engine.setProperty("volume", 0.92)
        except Exception:
            engine = None

        while not self._stop_event.is_set():
            try:
                msg = self._queue.get(timeout=0.3)
            except queue.Empty:
                continue
            if msg is None:
                break
            if engine is not None and self.enabled:
                try:
                    engine.say(msg)
                    engine.runAndWait()
                except Exception:
                    pass

    def shutdown(self) -> None:
        """Stop the TTS background thread cleanly."""
        self._stop_event.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
