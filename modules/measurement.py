"""
modules/measurement.py
-----------------------
Calculates real facial measurements (distances, ratios) from landmark data.

CONCEPT: Single Responsibility Principle
    This module does ONE thing: turn landmarks into measurements.
    It doesn't draw anything, doesn't touch the camera, doesn't know
    about MediaPipe internals. This makes it easy to test and reuse.
"""

import logging
import numpy as np
from dataclasses import dataclass
from typing import Optional

from modules.face_mesh import FaceMeshResult, Landmarks
from modules.utils import euclidean_distance

logger = logging.getLogger(__name__)


@dataclass
class FaceMeasurements:
    """
    Container for all calculated facial measurements (in pixels).

    Attributes:
        valid:          True if measurements were successfully calculated.
        eye_distance:   Distance between outer corners of both eyes.
        face_width:     Distance across the widest part of the face.
        face_height:    Distance from forehead to chin.
        nose_length:    Distance from nose bridge to nose tip.
        mouth_width:    Distance between mouth corners.
        symmetry_score: 0-100, how symmetric the face appears (100=perfect).
    """
    valid: bool = False
    eye_distance: float = 0.0
    face_width: float = 0.0
    face_height: float = 0.0
    nose_length: float = 0.0
    mouth_width: float = 0.0
    symmetry_score: float = 0.0


class MeasurementAnalyzer:
    """
    Computes geometric measurements from face mesh landmarks.

    Usage:
        analyzer = MeasurementAnalyzer()
        measurements = analyzer.analyze(face_mesh_result)
        print(measurements.eye_distance)
    """

    def analyze(self, result: FaceMeshResult) -> FaceMeasurements:
        """
        Calculate all facial measurements from a FaceMeshResult.

        Args:
            result: Output from FaceMeshDetector.process().

        Returns:
            FaceMeasurements with valid=False if no face was detected.
        """
        if not result.face_found:
            return FaceMeasurements(valid=False)

        # ── Fetch the key landmark points we need ────────────────────────
        # Using result.get_point() — safe, returns None if index invalid
        left_eye = result.get_point(Landmarks.LEFT_EYE_OUTER)
        right_eye = result.get_point(Landmarks.RIGHT_EYE_OUTER)
        face_left = result.get_point(Landmarks.FACE_LEFT)
        face_right = result.get_point(Landmarks.FACE_RIGHT)
        face_top = result.get_point(Landmarks.FACE_TOP)
        face_bottom = result.get_point(Landmarks.FACE_BOTTOM)
        nose_bridge = result.get_point(Landmarks.NOSE_BRIDGE_TOP)
        nose_tip = result.get_point(Landmarks.NOSE_TIP)
        mouth_left = result.get_point(Landmarks.MOUTH_LEFT)
        mouth_right = result.get_point(Landmarks.MOUTH_RIGHT)

        # ── Defensive check ───────────────────────────────────────────────
        # If ANY required point is missing (None), we can't measure safely.
        required_points = [
            left_eye, right_eye, face_left, face_right,
            face_top, face_bottom, nose_bridge, nose_tip,
            mouth_left, mouth_right
        ]
        if any(p is None for p in required_points):
            logger.warning("Missing landmark points — cannot calculate measurements.")
            return FaceMeasurements(valid=False)

        # ── Calculate each distance using our shared utility function ─────
        eye_distance = euclidean_distance(left_eye, right_eye)
        face_width = euclidean_distance(face_left, face_right)
        face_height = euclidean_distance(face_top, face_bottom)
        nose_length = euclidean_distance(nose_bridge, nose_tip)
        mouth_width = euclidean_distance(mouth_left, mouth_right)

        # ── Symmetry estimation ────────────────────────────────────────────
        symmetry_score = self._calculate_symmetry(result, face_left, face_right)

        return FaceMeasurements(
            valid=True,
            eye_distance=round(eye_distance, 1),
            face_width=round(face_width, 1),
            face_height=round(face_height, 1),
            nose_length=round(nose_length, 1),
            mouth_width=round(mouth_width, 1),
            symmetry_score=round(symmetry_score, 1),
        )

    @staticmethod
    def _calculate_symmetry(
        result: FaceMeshResult,
        face_left: tuple,
        face_right: tuple,
    ) -> float:
        """
        Estimate face symmetry by comparing left-side vs right-side
        distances from the nose tip to mirrored landmark pairs.

        WHY STATIC METHOD?
            This calculation doesn't need 'self' — it's a pure function
            of its inputs. Marking it @staticmethod signals that clearly
            and slightly improves performance (no implicit self lookup).

        HOW IT WORKS:
            We measure the nose tip's horizontal position relative to
            the midpoint between the face's left and right edges.
            Perfect symmetry = nose exactly in the middle = 100 score.

        Args:
            result:     FaceMeshResult with landmark data.
            face_left:  Left face boundary point.
            face_right: Right face boundary point.

        Returns:
            Symmetry score from 0 (very asymmetric) to 100 (perfectly symmetric).
        """
        nose_tip = result.get_point(Landmarks.NOSE_TIP)
        if nose_tip is None:
            return 0.0

        face_center_x = (face_left[0] + face_right[0]) / 2
        face_width = abs(face_right[0] - face_left[0])

        if face_width == 0:
            return 0.0

        # How far the nose deviates from the true center, as a percentage
        # of total face width
        deviation = abs(nose_tip[0] - face_center_x)
        deviation_ratio = deviation / face_width

        # Convert deviation into a 0-100 score (less deviation = higher score)
        symmetry = max(0.0, 100.0 - (deviation_ratio * 200))

        return symmetry