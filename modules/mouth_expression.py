"""
modules/mouth_expression.py
-----------------------------
Detects mouth state (open/closed/yawning) and estimates simple facial
expressions using landmark geometry heuristics.

IMPORTANT DISTINCTION:
    This module uses GEOMETRIC HEURISTICS, not machine learning.
    Real-world expression/emotion detection systems (e.g. DeepFace,
    Affectiva) use neural networks trained on labeled emotion datasets.
    This approach is educational — it demonstrates how far you can get
    with pure geometry, and shows clear limitations you should be able
    to articulate in a technical interview.
"""

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from modules.face_mesh import FaceMeshResult, Landmarks
from modules.utils import euclidean_distance

logger = logging.getLogger(__name__)


class MouthState(Enum):
    """Classified mouth state."""
    CLOSED = "Closed"
    OPEN = "Open"
    YAWNING = "Yawning"
    UNKNOWN = "Unknown"


class Expression(Enum):
    """Classified facial expression (heuristic-based, not ML-based)."""
    NEUTRAL = "Neutral"
    HAPPY = "Happy"
    SURPRISED = "Surprised"
    UNKNOWN = "Unknown"


# ── Additional landmarks needed for expression detection ───────────────────
class ExpressionLandmarks:
    """Landmark indices specifically for mouth/eyebrow expression analysis."""
    # Inner mouth points (for accurate open/closed measurement)
    MOUTH_INNER_TOP = 13
    MOUTH_INNER_BOTTOM = 14

    # Mouth corners (already in Landmarks, referenced here for clarity)
    MOUTH_CORNER_LEFT = 61
    MOUTH_CORNER_RIGHT = 291

    # Mouth center top/bottom (for smile detection — comparing corner
    # height to center height)
    MOUTH_CENTER_TOP = 0

    # Eyebrow points (for surprise detection)
    LEFT_EYEBROW_TOP = 105
    RIGHT_EYEBROW_TOP = 334

    # Eye reference for eyebrow-raise ratio (normalize against eye position)
    LEFT_EYE_TOP = 159
    RIGHT_EYE_TOP = 386


@dataclass
class MouthExpressionState:
    """
    Combined mouth and expression detection result for one frame.

    Attributes:
        valid:           True if measurements were calculated successfully.
        mar:             Mouth Aspect Ratio (raw value).
        mouth_state:      Classified MouthState.
        expression:       Classified Expression.
        eyebrow_raise:    Normalized eyebrow raise ratio (higher = more raised).
    """
    valid: bool = False
    mar: float = 0.0
    mouth_state: MouthState = MouthState.UNKNOWN
    expression: Expression = Expression.UNKNOWN
    eyebrow_raise: float = 0.0


class MouthExpressionAnalyzer:
    """
    Analyzes mouth state and estimates simple expressions from landmarks.

    Usage:
        analyzer = MouthExpressionAnalyzer()
        state = analyzer.analyze(face_mesh_result)
        print(state.mouth_state, state.expression)
    """

    # ── MAR thresholds ────────────────────────────────────────────────────
    MAR_OPEN_THRESHOLD = 0.4
    MAR_YAWN_THRESHOLD = 0.7

    # ── Expression thresholds ─────────────────────────────────────────────
    SMILE_CORNER_RAISE_THRESHOLD = 0.02   # normalized corner lift
    EYEBROW_RAISE_THRESHOLD = 0.35        # normalized eyebrow-eye distance

    def analyze(self, result: FaceMeshResult) -> MouthExpressionState:
        """
        Analyze mouth state and expression for the current frame.

        Args:
            result: Output from FaceMeshDetector.process().

        Returns:
            MouthExpressionState with mouth/expression classification.
        """
        if not result.face_found:
            return MouthExpressionState(valid=False)

        mar = self._calculate_mar(result)
        if mar is None:
            return MouthExpressionState(valid=False)

        mouth_state = self._classify_mouth_state(mar)
        eyebrow_raise = self._calculate_eyebrow_raise(result)
        expression = self._classify_expression(result, mar, eyebrow_raise)

        return MouthExpressionState(
            valid=True,
            mar=round(mar, 3),
            mouth_state=mouth_state,
            expression=expression,
            eyebrow_raise=round(eyebrow_raise, 3) if eyebrow_raise else 0.0,
        )

    def _calculate_mar(self, result: FaceMeshResult) -> Optional[float]:
        """
        Calculate Mouth Aspect Ratio (MAR) — same concept as EAR,
        applied to the mouth.

        MAR = vertical_mouth_gap / horizontal_mouth_width

        Args:
            result: FaceMeshResult with landmark data.

        Returns:
            MAR value, or None if landmarks unavailable.
        """
        top = result.get_point(ExpressionLandmarks.MOUTH_INNER_TOP)
        bottom = result.get_point(ExpressionLandmarks.MOUTH_INNER_BOTTOM)
        left = result.get_point(Landmarks.MOUTH_LEFT)
        right = result.get_point(Landmarks.MOUTH_RIGHT)

        if any(p is None for p in [top, bottom, left, right]):
            return None

        vertical_gap = euclidean_distance(top, bottom)
        horizontal_width = euclidean_distance(left, right)

        if horizontal_width == 0:
            return None

        return vertical_gap / horizontal_width

    def _classify_mouth_state(self, mar: float) -> MouthState:
        """
        Classify mouth state based on MAR thresholds.

        Args:
            mar: Calculated Mouth Aspect Ratio.

        Returns:
            Classified MouthState.
        """
        if mar >= self.MAR_YAWN_THRESHOLD:
            return MouthState.YAWNING
        elif mar >= self.MAR_OPEN_THRESHOLD:
            return MouthState.OPEN
        else:
            return MouthState.CLOSED

    def _calculate_eyebrow_raise(self, result: FaceMeshResult) -> Optional[float]:
        """
        Calculate how "raised" the eyebrows are, normalized against
        face proportions.

        WHY NORMALIZE AGAINST EYE-TO-EYEBROW DISTANCE?
            Raw pixel distance changes with camera distance. By dividing
            by a baseline measurement (here, mouth width as a proxy for
            face scale), we get a value that's comparable regardless of
            how close you are to the camera.

        Args:
            result: FaceMeshResult with landmark data.

        Returns:
            Normalized eyebrow raise ratio, or None if landmarks unavailable.
        """
        left_brow = result.get_point(ExpressionLandmarks.LEFT_EYEBROW_TOP)
        right_brow = result.get_point(ExpressionLandmarks.RIGHT_EYEBROW_TOP)
        left_eye = result.get_point(ExpressionLandmarks.LEFT_EYE_TOP)
        right_eye = result.get_point(ExpressionLandmarks.RIGHT_EYE_TOP)
        mouth_left = result.get_point(Landmarks.MOUTH_LEFT)
        mouth_right = result.get_point(Landmarks.MOUTH_RIGHT)

        if any(p is None for p in [left_brow, right_brow, left_eye, right_eye,
                                     mouth_left, mouth_right]):
            return None

        # Average the eyebrow-to-eye distance for both sides
        left_distance = euclidean_distance(left_brow, left_eye)
        right_distance = euclidean_distance(right_brow, right_eye)
        avg_distance = (left_distance + right_distance) / 2.0

        # Normalize against mouth width (a stable face-scale reference)
        mouth_width = euclidean_distance(mouth_left, mouth_right)
        if mouth_width == 0:
            return None

        return avg_distance / mouth_width

    def _classify_expression(
        self,
        result: FaceMeshResult,
        mar: float,
        eyebrow_raise: Optional[float],
    ) -> Expression:
        """
        Classify a simple expression using mouth and eyebrow geometry.

        HEURISTIC RULES (in priority order):
            1. SURPRISED: eyebrows significantly raised AND mouth open
            2. HAPPY: mouth corners raised above mouth center
               (simplified smile detection)
            3. NEUTRAL: none of the above

        Args:
            result:        FaceMeshResult with landmark data.
            mar:           Calculated Mouth Aspect Ratio.
            eyebrow_raise: Calculated eyebrow raise ratio.

        Returns:
            Classified Expression.
        """
        # ── Check for SURPRISED first (most distinctive combination) ──────
        if eyebrow_raise is not None and eyebrow_raise > self.EYEBROW_RAISE_THRESHOLD:
            if mar > self.MAR_OPEN_THRESHOLD * 0.7:
                return Expression.SURPRISED

        # ── Check for HAPPY (smile detection via mouth corner height) ─────
        is_smiling = self._detect_smile(result)
        if is_smiling:
            return Expression.HAPPY

        return Expression.NEUTRAL

    def _detect_smile(self, result: FaceMeshResult) -> bool:
        """
        Simplified smile detection: checks if mouth corners are
        positioned higher (smaller y value) than the mouth center top.

        REMEMBER: In image coordinates, Y increases DOWNWARD.
        So "corners raised" means corner_y < center_y (smaller y = higher up).

        Args:
            result: FaceMeshResult with landmark data.

        Returns:
            True if a smile pattern is detected.
        """
        mouth_left = result.get_point(Landmarks.MOUTH_LEFT)
        mouth_right = result.get_point(Landmarks.MOUTH_RIGHT)
        mouth_center_top = result.get_point(ExpressionLandmarks.MOUTH_CENTER_TOP)

        if any(p is None for p in [mouth_left, mouth_right, mouth_center_top]):
            return False

        # Average corner height vs center height
        avg_corner_y = (mouth_left[1] + mouth_right[1]) / 2.0
        center_y = mouth_center_top[1]

        # Normalize against mouth width so this works at any distance
        mouth_width = euclidean_distance(mouth_left, mouth_right)
        if mouth_width == 0:
            return False

        # Positive value = corners are higher than center (smile shape)
        raise_ratio = (center_y - avg_corner_y) / mouth_width

        return raise_ratio > self.SMILE_CORNER_RAISE_THRESHOLD