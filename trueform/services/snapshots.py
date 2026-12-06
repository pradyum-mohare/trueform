"""Automatic mistake snapshot buffer and JPEG persistence for faulty reps."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np

from trueform.config import SNAPSHOTS_DIR, ensure_directories


class SnapshotManager:
    """Buffers annotated worst-moment frames per rep and saves JPEGs for faulty reps."""

    def __init__(self, snapshots_dir: Optional[Path] = None) -> None:
        ensure_directories()
        self.snapshots_dir = snapshots_dir or SNAPSHOTS_DIR
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self._pending_frame: Optional[np.ndarray] = None
        self._rep_snapshots: Dict[int, Path] = {}

    def reset(self) -> None:
        """Clear pending frame and rep snapshot map for a new set."""
        self._pending_frame = None
        self._rep_snapshots.clear()

    def record_candidate_frame(self, annotated_bgr: np.ndarray, force: bool = False) -> None:
        """Store the worst/peak annotated frame during an active repetition."""
        if force or self._pending_frame is None:
            self._pending_frame = annotated_bgr.copy()

    def finalize_rep_snapshot(
        self,
        rep_index: int,
        exercise: str,
        has_issue: bool,
    ) -> Optional[Path]:
        """Persist the buffered frame as a JPEG when the completed rep has a form issue."""
        frame = self._pending_frame
        self._pending_frame = None
        if not has_issue or frame is None:
            return None

        stamp = int(time.time() * 1000)
        out_path = self.snapshots_dir / f"{exercise}_rep{rep_index}_{stamp}.jpg"
        cv2.imwrite(str(out_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
        self._rep_snapshots[rep_index] = out_path
        return out_path

    def get_snapshot(self, rep_index: int) -> Optional[Path]:
        """Return saved snapshot path for a given rep index, if any."""
        return self._rep_snapshots.get(rep_index)

    def all_snapshots(self) -> Dict[int, Path]:
        """Return mapping of rep_index -> saved JPEG path."""
        return dict(self._rep_snapshots)
