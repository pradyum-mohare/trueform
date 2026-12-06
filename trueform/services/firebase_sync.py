"""Optional Firebase Firestore REST sync adapter (offline-first by default)."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

from trueform.config import FIREBASE_CONFIG_PATH


class FirebaseSyncAdapter:
    """Syncs session summaries to Firestore if firebase_config.json is provided."""

    def __init__(self, config_path: Optional[Path] = None) -> None:
        self.config_path = config_path or FIREBASE_CONFIG_PATH
        self.config: Optional[Dict[str, Any]] = self._load_config()

    def _load_config(self) -> Optional[Dict[str, Any]]:
        if not self.config_path.exists():
            return None
        try:
            data = json.loads(self.config_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("projectId"):
                return data
        except Exception:
            return None
        return None

    @property
    def is_configured(self) -> bool:
        """Return True when a valid Firebase projectId configuration is present."""
        return self.config is not None

    def sync_session_summary(self, username: str, payload: Dict[str, Any]) -> bool:
        """Push a workout session summary to Firestore REST API when configured."""
        if not self.config:
            return False
        project_id = self.config["projectId"]
        api_key = self.config.get("apiKey", "")
        url = (
            f"https://firestore.googleapis.com/v1/projects/{project_id}"
            f"/databases/(default)/documents/workouts"
        )
        if api_key:
            url += f"?key={api_key}"

        firestore_doc = {
            "fields": {
                "username": {"stringValue": username},
                "exercise": {"stringValue": str(payload.get("exercise", ""))},
                "totalReps": {"integerValue": str(int(payload.get("total_reps", 0)))},
                "cleanReps": {"integerValue": str(int(payload.get("clean_reps", 0)))},
                "avgFormScore": {"doubleValue": float(payload.get("avg_form_score", 0.0))},
                "improvementNote": {"stringValue": str(payload.get("improvement_note", ""))},
            }
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(firestore_doc).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=4.0) as resp:
                return 200 <= resp.status < 300
        except Exception:
            return False
