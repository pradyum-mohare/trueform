"""MediaPipe Pose detector wrapper with dual API support (solutions & tasks)."""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from trueform.config import MODELS_DIR, ensure_directories
from trueform.core.angles import Landmark

POSE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)


class PoseDetector:
    """Detects 33 body landmarks from BGR video frames using MediaPipe Pose."""

    def __init__(
        self,
        min_detection_confidence: float = 0.55,
        min_tracking_confidence: float = 0.55,
        lazy: bool = False,
    ) -> None:
        self._det_conf = min_detection_confidence
        self._track_conf = min_tracking_confidence
        self._mode = "lazy" if lazy else "unavailable"
        self._pose = None
        self._landmarker = None
        self._mp_image_cls = None
        self._mp_image_format = None
        self._init_error: Optional[str] = None
        if not lazy:
            self._initialize(min_detection_confidence, min_tracking_confidence)

    def ensure_ready(self) -> bool:
        """Initialize MediaPipe Pose on demand if constructed with lazy=True."""
        if self._mode == "lazy":
            self._initialize(self._det_conf, self._track_conf)
        return self.is_ready

    def _initialize(self, det_conf: float, track_conf: float) -> None:
        try:
            import mediapipe as mp  # type: ignore

            if hasattr(mp, "solutions") and hasattr(mp.solutions, "pose"):
                self._pose = mp.solutions.pose.Pose(
                    static_image_mode=False,
                    model_complexity=1,
                    smooth_landmarks=True,
                    min_detection_confidence=det_conf,
                    min_tracking_confidence=track_conf,
                )
                self._mode = "solutions"
                return

            # Fallback for newer MediaPipe builds (>=0.10.30) that expose tasks API only
            from mediapipe.tasks import python as mp_python  # type: ignore
            from mediapipe.tasks.python import vision as mp_vision  # type: ignore

            ensure_directories()
            model_path = MODELS_DIR / "pose_landmarker_lite.task"
            if not model_path.exists():
                urllib.request.urlretrieve(POSE_LANDMARKER_URL, str(model_path))

            options = mp_vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_poses=1,
                min_pose_detection_confidence=det_conf,
                min_pose_presence_confidence=track_conf,
                min_tracking_confidence=track_conf,
            )
            self._landmarker = mp_vision.PoseLandmarker.create_from_options(options)
            self._mp_image_cls = mp.Image
            self._mp_image_format = mp.ImageFormat.SRGB
            self._mode = "tasks"
        except Exception as exc:
            self._init_error = str(exc)
            self._mode = "unavailable"

    @property
    def is_ready(self) -> bool:
        """Return True if MediaPipe Pose initialized successfully."""
        return self._mode in ("solutions", "tasks")

    @property
    def backend_name(self) -> str:
        """Return active pose backend identifier."""
        return self._mode

    @property
    def init_error(self) -> Optional[str]:
        """Return initialization error details, if any."""
        return self._init_error

    def detect(self, frame_bgr: np.ndarray) -> Optional[List[Landmark]]:
        """Run pose estimation on a BGR frame and return 33 normalized Landmarks."""
        if not self.ensure_ready():
            return None

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if self._mode == "solutions" and self._pose is not None:
            results = self._pose.process(rgb)
            if not results.pose_landmarks:
                return None
            return [
                Landmark(
                    x=float(lm.x),
                    y=float(lm.y),
                    z=float(lm.z),
                    visibility=float(getattr(lm, "visibility", 1.0)),
                )
                for lm in results.pose_landmarks.landmark
            ]

        if self._mode == "tasks" and self._landmarker is not None:
            mp_img = self._mp_image_cls(image_format=self._mp_image_format, data=rgb)
            result = self._landmarker.detect(mp_img)
            if not result.pose_landmarks:
                return None
            pose_lms = result.pose_landmarks[0]
            return [
                Landmark(
                    x=float(lm.x),
                    y=float(lm.y),
                    z=float(lm.z),
                    visibility=float(getattr(lm, "visibility", 1.0)),
                )
                for lm in pose_lms
            ]
        return None

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        if self._pose is not None:
            self._pose.close()
            self._pose = None
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
