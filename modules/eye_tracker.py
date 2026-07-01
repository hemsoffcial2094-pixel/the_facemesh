"""
modules/eye_tracker.py
------------------------
Estimates gaze direction (left/right/up/down/center) by comparing
iris position to eye socket boundaries.

REQUIRES: cfg.face_mesh.refine_landmarks must be True in config.json,
otherwise iris landmarks (indices 468-477) won't be available.

CONCEPT: Enums
    Instead of using raw strings like "left" or "right" (which are
    error-prone — typos like "Left" vs "left" cause silent bugs),
    we use an Enum. This gives us autocomplete, type safety, and
    a single source of truth for valid directions.
"""

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple

from modules.face_mesh import FaceMeshResult, Landmarks
from modules.utils import euclidean_distance

logger = logging.getLogger(__name__)


class GazeDirection(Enum):
    """
    All possible gaze directions.

    WHY ENUM INSTEAD OF STRING?
        GazeDirection.LEFT is type-checked by your IDE — typing
        GazeDirection.LFET would show a red squiggle immediately.
        A plain string "lfet" would fail silently at runtime instead.
    """
    CENTER = "Center"
    LEFT = "Left"
    RIGHT = "Right"
    UP = "Up"
    DOWN = "Down"
    UNKNOWN = "Unknown"


# ── Iris landmark indices (only valid when refine_landmarks=True) ──────────
class IrisLandmarks:
    """Landmark indices for iris tracking (requires refine_landmarks=True)."""
    LEFT_IRIS_CENTER = 468
    RIGHT_IRIS_CENTER = 473


@dataclass
class GazeState:
    """
    Current gaze tracking result for one frame.

    Attributes:
        valid:              True if iris landmarks were available.
        direction:          Detected GazeDirection.
        horizontal_ratio:   0.0 (full left) to 1.0 (full right), 0.5=center.
        vertical_ratio:     0.0 (full up) to 1.0 (full down), 0.5=center.
    """
    valid: bool = False
    direction: GazeDirection = GazeDirection.UNKNOWN
    horizontal_ratio: float = 0.5
    vertical_ratio: float = 0.5


class EyeTracker:
    """
    Tracks gaze direction using iris position relative to eye socket.

    Usage:
        tracker = EyeTracker()
        gaze = tracker.track(face_mesh_result)
        print(gaze.direction)  # GazeDirection.LEFT
    """

    # ── Thresholds for classifying direction ─────────────────────────────
    # These define how far the ratio must deviate from 0.5 (center)
    # before we classify it as looking in that direction.
    HORIZONTAL_THRESHOLD = 0.15   # ratio < 0.35 or > 0.65 = left/right
    VERTICAL_THRESHOLD = 0.15     # ratio < 0.35 or > 0.65 = up/down

    def track(self, result: FaceMeshResult) -> GazeState:
        """
        Determine gaze direction for the current frame.

        Args:
            result: Output from FaceMeshDetector.process().
                    Must have been created with refine_landmarks=True.

        Returns:
            GazeState with direction and ratio details.
        """
        if not result.face_found:
            return GazeState(valid=False)

        # ── Average both eyes for a more stable reading ──────────────────
        left_h, left_v = self._get_eye_ratios(
            result,
            iris_idx=IrisLandmarks.LEFT_IRIS_CENTER,
            eye_outer_idx=Landmarks.LEFT_EYE_OUTER,
            eye_inner_idx=Landmarks.LEFT_EYE_INNER,
            eye_top_idx=Landmarks.LEFT_EYE_TOP,
            eye_bottom_idx=Landmarks.LEFT_EYE_BOTTOM,
        )
        right_h, right_v = self._get_eye_ratios(
            result,
            iris_idx=IrisLandmarks.RIGHT_IRIS_CENTER,
            eye_outer_idx=Landmarks.RIGHT_EYE_OUTER,
            eye_inner_idx=Landmarks.RIGHT_EYE_INNER,
            eye_top_idx=Landmarks.RIGHT_EYE_TOP,
            eye_bottom_idx=Landmarks.RIGHT_EYE_BOTTOM,
        )

        if left_h is None or right_h is None:
            # Iris landmarks not available — likely refine_landmarks=False
            return GazeState(valid=False)

        # Average left and right eye readings for stability
        avg_horizontal = (left_h + right_h) / 2.0
        avg_vertical = (left_v + right_v) / 2.0

        direction = self._classify_direction(avg_horizontal, avg_vertical)

        return GazeState(
            valid=True,
            direction=direction,
            horizontal_ratio=round(avg_horizontal, 3),
            vertical_ratio=round(avg_vertical, 3),
        )

    def _get_eye_ratios(
        self,
        result: FaceMeshResult,
        iris_idx: int,
        eye_outer_idx: int,
        eye_inner_idx: int,
        eye_top_idx: int,
        eye_bottom_idx: int,
    ) -> Tuple[Optional[float], Optional[float]]:
        """
        Calculate horizontal and vertical iris position ratio for one eye.

        Args:
            result:         FaceMeshResult with landmark data.
            iris_idx:       Index of the iris center landmark.
            eye_outer_idx:  Index of the outer eye corner.
            eye_inner_idx:  Index of the inner eye corner.
            eye_top_idx:    Index of the top eyelid point.
            eye_bottom_idx: Index of the bottom eyelid point.

        Returns:
            (horizontal_ratio, vertical_ratio) or (None, None) if
            landmarks unavailable.
        """
        iris = result.get_point(iris_idx)
        eye_outer = result.get_point(eye_outer_idx)
        eye_inner = result.get_point(eye_inner_idx)
        eye_top = result.get_point(eye_top_idx)
        eye_bottom = result.get_point(eye_bottom_idx)

        if any(p is None for p in [iris, eye_outer, eye_inner, eye_top, eye_bottom]):
            return None, None

        # ── Horizontal ratio ───────────────────────────────────────────
        # We don't know which corner is "left" vs "right" in screen space
        # (depends on left/right eye and mirroring), so we use min/max
        # to always get a consistent 0.0-1.0 range regardless of orientation.
        eye_left_x = min(eye_outer[0], eye_inner[0])
        eye_right_x = max(eye_outer[0], eye_inner[0])
        eye_width = eye_right_x - eye_left_x

        if eye_width == 0:
            return None, None

        horizontal_ratio = (iris[0] - eye_left_x) / eye_width
        horizontal_ratio = max(0.0, min(1.0, horizontal_ratio))  # clamp to [0,1]

        # ── Vertical ratio ─────────────────────────────────────────────
        eye_top_y = eye_top[1]
        eye_bottom_y = eye_bottom[1]
        eye_height = eye_bottom_y - eye_top_y

        if eye_height == 0:
            return None, None

        vertical_ratio = (iris[1] - eye_top_y) / eye_height
        vertical_ratio = max(0.0, min(1.0, vertical_ratio))  # clamp to [0,1]

        return horizontal_ratio, vertical_ratio

    def _classify_direction(
        self,
        horizontal_ratio: float,
        vertical_ratio: float,
    ) -> GazeDirection:
        """
        Convert horizontal/vertical ratios into a GazeDirection enum.

        PRIORITY: We check horizontal first, then vertical. This means
        diagonal gazes (e.g. up-and-left) get classified by whichever
        axis deviates more from center — a reasonable simplification
        for a beginner project.

        Args:
            horizontal_ratio: 0.0 (left) to 1.0 (right).
            vertical_ratio:   0.0 (up) to 1.0 (down).

        Returns:
            Classified GazeDirection.
        """
        h_deviation = horizontal_ratio - 0.5
        v_deviation = vertical_ratio - 0.5

        # Determine which axis has the larger deviation from center
        if abs(h_deviation) > abs(v_deviation):
            if h_deviation < -self.HORIZONTAL_THRESHOLD:
                return GazeDirection.LEFT
            elif h_deviation > self.HORIZONTAL_THRESHOLD:
                return GazeDirection.RIGHT
        else:
            if v_deviation < -self.VERTICAL_THRESHOLD:
                return GazeDirection.UP
            elif v_deviation > self.VERTICAL_THRESHOLD:
                return GazeDirection.DOWN

        return GazeDirection.CENTER