"""
modules/face_mesh.py
--------------------
Wraps MediaPipe's Face Mesh solution to detect 468 facial landmarks
in real time and provides clean access to the results.

CONCEPT: Wrapping a Third-Party Library
    MediaPipe's raw API is powerful but verbose and easy to misuse.
    We wrap it in our own class so the REST of our app never touches
    MediaPipe directly — it just calls detector.process(frame) and
    gets back clean, predictable data. This is called an "Adapter"
    or "Facade" pattern.

CONCEPT: Dataclasses
    Instead of returning a raw tuple or dict, we return a structured
    FaceMeshResult object. This makes code self-documenting:
        result.face_found   (clear)
    vs.
        result[0]            (unclear — what is index 0?)
"""

import cv2
import logging
import numpy as np
import mediapipe as mp
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from config import cfg
from modules.utils import landmark_to_pixel, draw_landmark_point, draw_line_between_points

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────
# DATA STRUCTURE FOR RESULTS
# ──────────────────────────────────────────────────────────────────────────

@dataclass
class FaceMeshResult:
    """
    Structured container for one frame's face detection results.

    WHY A DATACLASS?
        @dataclass automatically generates __init__, __repr__, etc.
        for us based on the fields below. Saves boilerplate code.

    Attributes:
        face_found:    True if at least one face was detected.
        landmarks_px:  List of (x, y) pixel coordinates for all 468 points,
                       empty list if no face found.
        raw_landmarks: The original MediaPipe landmark object (has .x, .y, .z
                       normalized values) — used by modules that need
                       sub-pixel precision (head pose, etc.)
        frame_width:   Width of the processed frame, needed for conversions.
        frame_height:  Height of the processed frame.
    """
    face_found: bool = False
    landmarks_px: List[Tuple[int, int]] = field(default_factory=list)
    raw_landmarks: Optional[object] = None
    frame_width: int = 0
    frame_height: int = 0

    def get_point(self, index: int) -> Optional[Tuple[int, int]]:
        """
        Safely get a single landmark's pixel coordinate by index.

        Args:
            index: MediaPipe landmark index (0-467).

        Returns:
            (x, y) pixel tuple, or None if index invalid / no face found.

        WHY THIS METHOD EXISTS:
            Every other module (blink_detector, eye_tracker, etc.) needs
            to fetch specific landmarks by index constantly. Instead of
            each module reimplementing bounds-checking, they all call
            this one safe method.
        """
        if not self.face_found or index >= len(self.landmarks_px):
            return None
        return self.landmarks_px[index]


# ──────────────────────────────────────────────────────────────────────────
# KEY LANDMARK INDEX CONSTANTS
# ──────────────────────────────────────────────────────────────────────────
# MediaPipe's 468 landmarks are numbered consistently across every face.
# These constants give meaningful names to the indices we'll use often.
# Defining them here means every module imports from ONE place —
# if MediaPipe ever changes indices, we fix it in one spot.

class Landmarks:
    """Named constants for important MediaPipe Face Mesh landmark indices."""

    # Left eye (person's actual left, appears on right side of mirrored frame)
    LEFT_EYE_OUTER = 33
    LEFT_EYE_INNER = 133
    LEFT_EYE_TOP = 159
    LEFT_EYE_BOTTOM = 145

    # Right eye
    RIGHT_EYE_OUTER = 263
    RIGHT_EYE_INNER = 362
    RIGHT_EYE_TOP = 386
    RIGHT_EYE_BOTTOM = 374

    # Full eye contours (6 points each) — used for Eye Aspect Ratio (EAR)
    LEFT_EYE_EAR_POINTS = [33, 160, 158, 133, 153, 144]
    RIGHT_EYE_EAR_POINTS = [362, 385, 387, 263, 373, 380]

    # Nose
    NOSE_TIP = 1
    NOSE_BRIDGE_TOP = 6

    # Mouth
    MOUTH_LEFT = 61
    MOUTH_RIGHT = 291
    MOUTH_TOP = 13
    MOUTH_BOTTOM = 14

    # Face boundary (for width/height measurements)
    FACE_LEFT = 234
    FACE_RIGHT = 454
    FACE_TOP = 10
    FACE_BOTTOM = 152  # Chin

    # Head pose reference points (used for solvePnP)
    CHIN = 152
    FOREHEAD = 10
    LEFT_EYE_CORNER = 33
    RIGHT_EYE_CORNER = 263


# ──────────────────────────────────────────────────────────────────────────
# MAIN DETECTOR CLASS
# ──────────────────────────────────────────────────────────────────────────

class FaceMeshDetector:
    """
    Detects facial landmarks using MediaPipe Face Mesh and provides
    drawing utilities for visualization.

    Usage:
        detector = FaceMeshDetector()
        result = detector.process(frame)
        if result.face_found:
            detector.draw_mesh(frame, result)
        detector.close()
    """

    def __init__(self) -> None:
        """
        Initialize the MediaPipe Face Mesh model.

        IMPORTANT: This is expensive to create (~100-300ms), so we do it
        ONCE in __init__, never inside process(). Creating it every frame
        would make the app unusably slow.
        """
        # mp.solutions.face_mesh is MediaPipe's pre-trained face mesh module
        self._mp_face_mesh = mp.solutions.face_mesh
        self._mp_drawing = mp.solutions.drawing_utils
        self._mp_drawing_styles = mp.solutions.drawing_styles

        # Create the actual detector with settings from config.json
        self._face_mesh = self._mp_face_mesh.FaceMesh(
            static_image_mode=False,          # False = video stream (uses tracking, faster)
            max_num_faces=cfg.face_mesh.max_faces,
            refine_landmarks=cfg.face_mesh.refine_landmarks,  # adds iris landmarks
            min_detection_confidence=cfg.face_mesh.min_detection_confidence,
            min_tracking_confidence=cfg.face_mesh.min_tracking_confidence,
        )

        # Pre-fetch the connection sets for drawing (avoids repeated lookups)
        self._tesselation = self._mp_face_mesh.FACEMESH_TESSELATION
        self._contours = self._mp_face_mesh.FACEMESH_CONTOURS

        logger.info(
            f"FaceMeshDetector initialized | max_faces={cfg.face_mesh.max_faces} | "
            f"refine_landmarks={cfg.face_mesh.refine_landmarks}"
        )

    # ──────────────────────────────────────────────────────────────────────
    # CORE DETECTION
    # ──────────────────────────────────────────────────────────────────────

    def process(self, frame: np.ndarray) -> FaceMeshResult:
        """
        Run face mesh detection on a single frame.

        This is called ONCE PER FRAME in the main loop.

        Args:
            frame: BGR image from OpenCV (the webcam frame).

        Returns:
            FaceMeshResult containing detection status and landmark data.
        """
        height, width = frame.shape[:2]

        # ── STEP 1: Convert BGR → RGB ────────────────────────────────────
        # WHY: OpenCV uses BGR color order, but MediaPipe was trained
        # expecting RGB. Skipping this step gives technically "valid"
        # but completely wrong results (colors confuse the model).
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # ── STEP 2: Performance optimization ─────────────────────────────
        # Marking the array as non-writeable lets MediaPipe skip an
        # internal copy step, giving a small speed boost.
        rgb_frame.flags.writeable = False
        mp_results = self._face_mesh.process(rgb_frame)
        rgb_frame.flags.writeable = True

        # ── STEP 3: Handle "no face detected" case ───────────────────────
        if not mp_results.multi_face_landmarks:
            return FaceMeshResult(
                face_found=False,
                frame_width=width,
                frame_height=height,
            )

        # ── STEP 4: Extract first detected face ──────────────────────────
        # We configured max_num_faces=1 typically, so index [0] is safe.
        # multi_face_landmarks is a list because MediaPipe CAN detect
        # multiple faces if max_num_faces > 1.
        face_landmarks = mp_results.multi_face_landmarks[0]

        # ── STEP 5: Convert all 468 normalized landmarks to pixel coords ──
        landmarks_px = [
            landmark_to_pixel(lm, width, height)
            for lm in face_landmarks.landmark
        ]

        return FaceMeshResult(
            face_found=True,
            landmarks_px=landmarks_px,
            raw_landmarks=face_landmarks,
            frame_width=width,
            frame_height=height,
        )

    # ──────────────────────────────────────────────────────────────────────
    # DRAWING METHODS
    # ──────────────────────────────────────────────────────────────────────

    def draw_mesh(
        self,
        frame: np.ndarray,
        result: FaceMeshResult,
        color: Tuple[int, int, int] = (0, 128, 255),
        thickness: int = 1,
    ) -> None:
        """
        Draw the full triangular mesh (tesselation) over the detected face.

        WHAT IS TESSELATION?
            MediaPipe connects landmarks into hundreds of small triangles
            covering the entire face surface — like a 3D wireframe model
            flattened onto 2D. This gives the "AI face scan" visual effect.

        Args:
            frame:     Frame to draw on (modified in place).
            result:    FaceMeshResult from process().
            color:     BGR line color.
            thickness: Line thickness in pixels.
        """
        if not result.face_found or result.raw_landmarks is None:
            return

        # MediaPipe's built-in drawing utility handles the mesh efficiently
        self._mp_drawing.draw_landmarks(
            image=frame,
            landmark_list=result.raw_landmarks,
            connections=self._tesselation,
            landmark_drawing_spec=None,  # None = don't draw dots, just lines
            connection_drawing_spec=self._mp_drawing_styles
                .get_default_face_mesh_tesselation_style(),
        )

    def draw_contours(
        self,
        frame: np.ndarray,
        result: FaceMeshResult,
    ) -> None:
        """
        Draw only the major facial contours (eyes, eyebrows, lips, face oval)
        — a cleaner look than the full mesh, good for highlighting features.

        Args:
            frame:  Frame to draw on.
            result: FaceMeshResult from process().
        """
        if not result.face_found or result.raw_landmarks is None:
            return

        self._mp_drawing.draw_landmarks(
            image=frame,
            landmark_list=result.raw_landmarks,
            connections=self._contours,
            landmark_drawing_spec=None,
            connection_drawing_spec=self._mp_drawing_styles
                .get_default_face_mesh_contours_style(),
        )

    def draw_points(
        self,
        frame: np.ndarray,
        result: FaceMeshResult,
        color: Tuple[int, int, int] = (0, 255, 0),
        radius: int = 1,
    ) -> None:
        """
        Draw a small dot at every detected landmark point.

        WHY SEPARATE FROM draw_mesh()?
            Sometimes you want JUST the dots (cleaner look) without the
            triangular mesh lines. Keeping these as separate toggleable
            methods matches our config.json feature flags
            (show_landmarks vs show_mesh).

        Args:
            frame:  Frame to draw on.
            result: FaceMeshResult from process().
            color:  BGR dot color.
            radius: Dot radius in pixels.
        """
        if not result.face_found:
            return

        for (x, y) in result.landmarks_px:
            draw_landmark_point(frame, x, y, color=color, radius=radius)

    def draw_face_box(
        self,
        frame: np.ndarray,
        result: FaceMeshResult,
        color: Tuple[int, int, int] = (255, 255, 0),
    ) -> None:
        """
        Draw a bounding box around the detected face.

        Useful as a simple visual confirmation that detection is working,
        and gives other modules a quick reference rectangle.

        Args:
            frame:  Frame to draw on.
            result: FaceMeshResult from process().
            color:  BGR box color.
        """
        if not result.face_found or not result.landmarks_px:
            return

        # Find the min/max x and y across ALL landmarks to form a box
        xs = [p[0] for p in result.landmarks_px]
        ys = [p[1] for p in result.landmarks_px]

        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)

        cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), color, 2)

    # ──────────────────────────────────────────────────────────────────────
    # CLEANUP
    # ──────────────────────────────────────────────────────────────────────

    def close(self) -> None:
        """
        Release MediaPipe resources.

        Call this once when the application shuts down — not every frame.
        """
        self._face_mesh.close()
        logger.info("FaceMeshDetector closed.")

    def __enter__(self) -> "FaceMeshDetector":
        """Support 'with FaceMeshDetector() as detector:' usage."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        """Auto-cleanup when exiting a with-block."""
        self.close()
        return False