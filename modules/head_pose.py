"""
modules/head_pose.py
----------------------
Estimates 3D head orientation (pitch, yaw, roll) from 2D facial landmarks
using OpenCV's solvePnP (Perspective-n-Point) algorithm.

CONCEPT: solvePnP
    Given a known 3D object shape and its 2D projection in an image,
    solvePnP calculates the rotation and translation that explains
    that projection. This is the same core technique used in AR apps,
    robotics (object pose estimation), and camera calibration.

TERMINOLOGY:
    Pitch = nodding "yes" (up/down rotation)
    Yaw   = shaking "no" (left/right rotation)
    Roll  = tilting ear-to-shoulder (clockwise/counterclockwise)
"""

import cv2
import logging
import numpy as np
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple

from modules.face_mesh import FaceMeshResult, Landmarks

logger = logging.getLogger(__name__)


class HeadDirection(Enum):
    """Classified head pose direction."""
    STRAIGHT = "Straight"
    LEFT = "Left"
    RIGHT = "Right"
    UP = "Up"
    DOWN = "Down"
    UNKNOWN = "Unknown"


@dataclass
class HeadPoseState:
    """
    Current head pose estimation result for one frame.

    Attributes:
        valid:      True if pose was successfully calculated.
        pitch:      Up/down rotation in degrees (+ = looking up).
        yaw:        Left/right rotation in degrees (+ = turning right).
        roll:       Tilt rotation in degrees (+ = tilting right).
        direction:  Classified HeadDirection label.
    """
    valid: bool = False
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0
    direction: HeadDirection = HeadDirection.UNKNOWN


class HeadPoseEstimator:
    """
    Estimates head pose (pitch/yaw/roll) using solvePnP.

    Usage:
        estimator = HeadPoseEstimator(frame_width=1280, frame_height=720)
        pose = estimator.estimate(face_mesh_result)
        print(pose.direction)  # HeadDirection.LEFT
    """

    # ── Thresholds for classifying direction (in degrees) ────────────────
    YAW_THRESHOLD = 15.0     # degrees before classifying as left/right
    PITCH_THRESHOLD = 12.0   # degrees before classifying as up/down

    # ── 3D Reference Face Model ───────────────────────────────────────────
    # These are APPROXIMATE 3D coordinates of key facial points on a
    # generic human face, measured in arbitrary units (millimeters-ish).
    # The exact scale doesn't matter — only the RELATIVE proportions do,
    # since solvePnP solves for rotation regardless of absolute scale.
    #
    # Coordinate system: X=right, Y=down, Z=away from camera
    # Origin (0,0,0) is roughly at the nose tip.
    MODEL_POINTS_3D = np.array([
        (0.0, 0.0, 0.0),         # Nose tip
        (0.0, -63.6, -12.5),     # Chin
        (-43.3, 32.7, -26.0),    # Left eye left corner
        (43.3, 32.7, -26.0),     # Right eye right corner
        (-28.9, -28.9, -24.1),   # Left mouth corner
        (28.9, -28.9, -24.1),    # Right mouth corner
    ], dtype=np.float64)

    # Corresponding MediaPipe landmark indices, in the SAME ORDER as above.
    # This order MUST match MODEL_POINTS_3D exactly, or angles will be garbage.
    LANDMARK_INDICES = [
        Landmarks.NOSE_TIP,           # 1
        Landmarks.CHIN,               # 152
        Landmarks.LEFT_EYE_OUTER,     # 33
        Landmarks.RIGHT_EYE_OUTER,    # 263
        Landmarks.MOUTH_LEFT,         # 61
        Landmarks.MOUTH_RIGHT,        # 291
    ]

    def __init__(self, frame_width: int, frame_height: int) -> None:
        """
        Initialize the head pose estimator with camera parameters.

        WHY DO WE NEED FRAME DIMENSIONS?
            solvePnP requires a "camera matrix" describing how the camera
            projects 3D points onto the 2D image. Without real camera
            calibration data, we APPROXIMATE this using the frame size
            and assuming no lens distortion — a common simplification
            that works well enough for direction classification (not
            precise enough for AR-grade tracking, but perfect for this).

        Args:
            frame_width:  Width of camera frames in pixels.
            frame_height: Height of camera frames in pixels.
        """
        self._frame_width = frame_width
        self._frame_height = frame_height

        # ── Approximate camera matrix ─────────────────────────────────
        # Focal length approximated as frame width (a common heuristic
        # when true camera calibration isn't available)
        focal_length = frame_width
        center = (frame_width / 2, frame_height / 2)

        self._camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype=np.float64)

        # Assume no lens distortion (reasonable for most webcams)
        self._dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        logger.info(
            f"HeadPoseEstimator initialized for {frame_width}x{frame_height} frames"
        )

    def estimate(self, result: FaceMeshResult) -> HeadPoseState:
        """
        Estimate head pose from facial landmarks.

        Args:
            result: Output from FaceMeshDetector.process().

        Returns:
            HeadPoseState with pitch/yaw/roll and classified direction.
        """
        if not result.face_found:
            return HeadPoseState(valid=False)

        # ── Gather the 2D points matching our 3D model ────────────────
        image_points = []
        for idx in self.LANDMARK_INDICES:
            point = result.get_point(idx)
            if point is None:
                return HeadPoseState(valid=False)
            image_points.append(point)

        image_points_np = np.array(image_points, dtype=np.float64)

        # ── Solve for rotation using solvePnP ──────────────────────────
        success, rotation_vector, translation_vector = cv2.solvePnP(
            self.MODEL_POINTS_3D,
            image_points_np,
            self._camera_matrix,
            self._dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

        if not success:
            logger.warning("solvePnP failed to converge.")
            return HeadPoseState(valid=False)

        # ── Convert rotation vector to pitch/yaw/roll angles ───────────
        pitch, yaw, roll = self._rotation_vector_to_angles(rotation_vector)

        direction = self._classify_direction(pitch, yaw)

        return HeadPoseState(
            valid=True,
            pitch=round(pitch, 1),
            yaw=round(yaw, 1),
            roll=round(roll, 1),
            direction=direction,
        )

    def _rotation_vector_to_angles(
        self,
        rotation_vector: np.ndarray,
    ) -> Tuple[float, float, float]:
        """
        Convert OpenCV's rotation vector into human-readable Euler angles.

        STEPS:
            1. cv2.Rodrigues() converts the compact rotation vector
               (3 values) into a full 3x3 rotation matrix.
            2. We decompose that matrix into pitch/yaw/roll using
               standard trigonometric formulas.

        WHY THIS IS NEEDED:
            solvePnP returns rotation as a "Rodrigues vector" — a
            mathematically efficient but not human-readable format.
            We convert it to degrees so it's meaningful to display.

        Args:
            rotation_vector: 3x1 rotation vector from solvePnP.

        Returns:
            (pitch, yaw, roll) in degrees.
        """
        # Convert rotation vector → 3x3 rotation matrix
        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)

        # Decompose rotation matrix into Euler angles
        # This uses the standard XYZ decomposition formula
        sy = np.sqrt(
            rotation_matrix[0, 0] ** 2 + rotation_matrix[1, 0] ** 2
        )
        singular = sy < 1e-6

        if not singular:
            pitch = np.arctan2(rotation_matrix[2, 1], rotation_matrix[2, 2])
            yaw = np.arctan2(-rotation_matrix[2, 0], sy)
            roll = np.arctan2(rotation_matrix[1, 0], rotation_matrix[0, 0])
        else:
            # Gimbal lock edge case — rare but must be handled
            pitch = np.arctan2(-rotation_matrix[1, 2], rotation_matrix[1, 1])
            yaw = np.arctan2(-rotation_matrix[2, 0], sy)
            roll = 0

        # Convert radians → degrees for human readability
        pitch_deg = np.degrees(pitch)
        yaw_deg = np.degrees(yaw)
        roll_deg = np.degrees(roll)

        return pitch_deg, yaw_deg, roll_deg

    def _classify_direction(self, pitch: float, yaw: float) -> HeadDirection:
        """
        Classify pitch/yaw angles into a simple direction label.

        Args:
            pitch: Up/down angle in degrees.
            yaw:   Left/right angle in degrees.

        Returns:
            Classified HeadDirection.
        """
        # Check the dominant axis of rotation first
        if abs(yaw) > abs(pitch):
            if yaw < -self.YAW_THRESHOLD:
                return HeadDirection.LEFT
            elif yaw > self.YAW_THRESHOLD:
                return HeadDirection.RIGHT
        else:
            if pitch > self.PITCH_THRESHOLD:
                return HeadDirection.UP
            elif pitch < -self.PITCH_THRESHOLD:
                return HeadDirection.DOWN

        return HeadDirection.STRAIGHT