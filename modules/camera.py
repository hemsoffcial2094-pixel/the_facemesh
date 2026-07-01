"""
modules/camera.py
-----------------
Manages webcam capture: opening, reading frames, FPS tracking, and cleanup.

CONCEPT: Resource Management
    A webcam is a hardware resource. Like a file, it must be:
    - Opened before use
    - Read carefully (checking for errors)
    - Released when done

    If you forget to release it, the webcam light stays on even after
    your program closes, and the next run may fail to open it.

CONCEPT: Context Manager Protocol
    By implementing __enter__ and __exit__, this class supports:

        with CameraManager() as cam:p
            ret, frame = cam.read()

    Python GUARANTEES __exit__ runs even if an exception occurs inside
    the with block. This means the webcam is ALWAYS released cleanly.
"""

import cv2
import time
import logging
import numpy as np
from typing import Tuple, Optional

# Import our config singleton — same object used everywhere
from config import cfg

# Get a named logger for this module
# __name__ = "modules.camera" — shows in log which file logged the message
logger = logging.getLogger(__name__)


class CameraManager:
    """
    Handles all webcam operations for the AI Face Mesh Assistant.

    Usage (recommended — context manager):
        with CameraManager() as cam:
            ret, frame = cam.read()

    Usage (manual):
        cam = CameraManager()
        cam.open()
        ret, frame = cam.read()
        cam.release()
    """

    def __init__(self) -> None:
        """
        Initialize camera settings from config.

        WHY NOT OPEN THE CAMERA HERE?
            __init__ should only set up data — not perform actions.
            Opening the camera is a side effect that belongs in open().
            This makes the class easier to test and reuse.
        """
        # Read settings from config.json via our cfg singleton
        self._device_index: int = cfg.camera.device_index
        self._target_width: int = cfg.camera.width
        self._target_height: int = cfg.camera.height
        self._target_fps: int = cfg.camera.fps

        # The actual OpenCV capture object (None until open() is called)
        self._cap: Optional[cv2.VideoCapture] = None

        # ── FPS Tracking ──────────────────────────────────────────────
        # We track real FPS by timing how long each frame takes
        self._fps: float = 0.0
        self._frame_count: int = 0
        self._fps_start_time: float = time.time()
        self._fps_update_interval: float = 0.5  # recalculate every 0.5s

        # ── Frame dimensions (set after opening) ──────────────────────
        self._actual_width: int = 0
        self._actual_height: int = 0

        logger.debug(
            f"CameraManager initialized | device={self._device_index} | "
            f"target={self._target_width}x{self._target_height}@{self._target_fps}fps"
        )

    # ──────────────────────────────────────────────────────────────────────────
    # PUBLIC INTERFACE
    # ──────────────────────────────────────────────────────────────────────────

    def open(self) -> bool:
        """
        Open the webcam and configure resolution and FPS.

        WHY cv2.CAP_DSHOW on Windows?
            DirectShow is Windows' native video capture API.
            Using it avoids a ~2 second delay when opening the camera.
            On Mac/Linux it's ignored safely.

        Returns:
            True if camera opened successfully, False otherwise.
        """
        logger.info(f"Opening camera device {self._device_index}...")

        # cv2.CAP_DSHOW = DirectShow backend (faster on Windows)
        self._cap = cv2.VideoCapture(self._device_index, cv2.CAP_DSHOW)

        if not self._cap.isOpened():
            logger.error(
                f"Failed to open camera device {self._device_index}. "
                f"Try changing 'device_index' in config.json to 1 or 2."
            )
            return False

        # Request specific resolution from the camera
        # NOTE: The camera may not support the exact resolution —
        # it picks the closest available one
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._target_width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._target_height)
        self._cap.set(cv2.CAP_PROP_FPS, self._target_fps)

        # Read back the actual values the camera chose
        # (may differ from what we requested)
        self._actual_width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._actual_height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = self._cap.get(cv2.CAP_PROP_FPS)

        logger.info(
            f"Camera opened | actual resolution: "
            f"{self._actual_width}x{self._actual_height} @ {actual_fps:.1f}fps"
        )

        # Reset FPS timer now that camera is open
        self._fps_start_time = time.time()
        self._frame_count = 0

        return True

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Capture the next frame from the webcam.

        This is called ONCE PER FRAME in the main loop — typically 30x/second.

        HOW .read() WORKS INTERNALLY:
            OpenCV keeps a small internal buffer of frames.
            .read() grabs the newest frame from that buffer.
            If the camera disconnected, ret=False and frame=None.

        Returns:
            Tuple of:
                ret   (bool)           — True if frame is valid
                frame (np.ndarray)     — BGR image array, or None on failure
                                         shape: (height, width, 3)
        """
        if self._cap is None or not self._cap.isOpened():
            logger.warning("read() called but camera is not open.")
            return False, None

        ret, frame = self._cap.read()

        if not ret or frame is None:
            logger.warning("Failed to read frame from camera.")
            return False, None

        # ── FPS Calculation ───────────────────────────────────────────
        # Count frames and recalculate FPS every 0.5 seconds
        self._frame_count += 1
        elapsed = time.time() - self._fps_start_time

        if elapsed >= self._fps_update_interval:
            # FPS = number of frames captured / time taken
            self._fps = self._frame_count / elapsed
            self._frame_count = 0
            self._fps_start_time = time.time()

        # ── Flip frame horizontally ───────────────────────────────────
        # Without this, the image is mirrored (like a true mirror).
        # Flipping makes it feel like a selfie camera — more natural.
        # flipCode=1 means horizontal flip
        frame = cv2.flip(frame, 1)

        return True, frame

    def release(self) -> None:
        """
        Release the webcam and free hardware resources.

        ALWAYS call this when done — even if an error occurred.
        The context manager (__exit__) calls this automatically.
        """
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            logger.info("Camera released successfully.")

    # ──────────────────────────────────────────────────────────────────────────
    # PROPERTIES — read-only access to camera state
    # ──────────────────────────────────────────────────────────────────────────

    @property
    def fps(self) -> float:
        """Currently measured frames per second."""
        return round(self._fps, 1)

    @property
    def width(self) -> int:
        """Actual frame width in pixels."""
        return self._actual_width

    @property
    def height(self) -> int:
        """Actual frame height in pixels."""
        return self._actual_height

    @property
    def is_open(self) -> bool:
        """True if the camera is currently open and capturing."""
        return self._cap is not None and self._cap.isOpened()

    @property
    def resolution(self) -> Tuple[int, int]:
        """(width, height) tuple of actual camera resolution."""
        return (self._actual_width, self._actual_height)

    # ──────────────────────────────────────────────────────────────────────────
    # CONTEXT MANAGER PROTOCOL
    # ──────────────────────────────────────────────────────────────────────────

    def __enter__(self) -> "CameraManager":
        """
        Called when entering a 'with' block.

        Allows:
            with CameraManager() as cam:
                ...

        Python calls __enter__ at the start of the with block.
        We open the camera here and return self so the 'as cam'
        variable gets this object.
        """
        success = self.open()
        if not success:
            raise RuntimeError(
                f"Could not open camera device {self._device_index}. "
                "Check that your webcam is connected and not used by another app."
            )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        """
        Called when leaving a 'with' block — even if an exception occurred.

        Args:
            exc_type: Exception class (None if no exception)
            exc_val:  Exception instance (None if no exception)
            exc_tb:   Traceback (None if no exception)

        Returns:
            False — we don't suppress exceptions, just clean up.
        """
        self.release()

        # Log if we're exiting due to an exception
        if exc_type is not None:
            logger.error(
                f"Camera context exited with error: {exc_type.__name__}: {exc_val}"
            )

        # Returning False means: don't suppress the exception,
        # let it propagate normally after cleanup
        return False

    def __repr__(self) -> str:
        """String representation — useful for debugging."""
        status = "open" if self.is_open else "closed"
        return (
            f"CameraManager(device={self._device_index}, "
            f"resolution={self._actual_width}x{self._actual_height}, "
            f"status={status})"
        )