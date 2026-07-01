"""
modules/recorder.py
---------------------
Handles screenshot capture and video recording for the application.

CONCEPT: Resource Lifecycle Management
    Just like CameraManager manages a webcam's lifecycle, this module
    manages a VideoWriter's lifecycle: create it when recording starts,
    write frames while active, release it when recording stops.
    Forgetting release() corrupts the output file — same lesson as camera.
"""

import cv2
import logging
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Optional

from config import cfg

logger = logging.getLogger(__name__)


class Recorder:
    """
    Manages screenshots and video recording for the application.

    Usage:
        recorder = Recorder(frame_width=1280, frame_height=720, fps=30)

        # Screenshot (instant)
        recorder.take_screenshot(frame)

        # Recording (toggle on/off)
        recorder.toggle_recording()   # starts
        recorder.write_frame(frame)   # call every loop iteration
        recorder.toggle_recording()   # stops, saves file
    """

    def __init__(self, frame_width: int, frame_height: int, fps: int = 30) -> None:
        """
        Initialize the recorder with frame dimensions.

        Args:
            frame_width:  Width of frames that will be recorded.
            frame_height: Height of frames that will be recorded.
            fps:          Frames per second for video output.
        """
        self._frame_width = frame_width
        self._frame_height = frame_height
        self._fps = fps

        self._screenshot_dir = Path(cfg.paths.screenshots)
        self._recording_dir = Path(cfg.paths.recordings)
        self._codec = cfg.recording.codec
        self._extension = cfg.recording.extension

        # ── Recording state ───────────────────────────────────────────
        self._writer: Optional[cv2.VideoWriter] = None
        self._is_recording: bool = False
        self._current_recording_path: Optional[Path] = None
        self._frames_written: int = 0

        logger.info(
            f"Recorder initialized | resolution={frame_width}x{frame_height} | "
            f"fps={fps} | codec={self._codec}"
        )

    # ──────────────────────────────────────────────────────────────────────
    # SCREENSHOT
    # ──────────────────────────────────────────────────────────────────────

    def take_screenshot(self, frame: np.ndarray) -> Optional[Path]:
        """
        Save the current frame as a PNG screenshot.

        Args:
            frame: The frame to save (BGR format from OpenCV).

        Returns:
            Path to the saved file, or None if saving failed.
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"screenshot_{timestamp}.png"
        filepath = self._screenshot_dir / filename

        success = cv2.imwrite(str(filepath), frame)

        if success:
            logger.info(f"Screenshot saved: {filepath}")
            return filepath
        else:
            logger.error(f"Failed to save screenshot to {filepath}")
            return None

    # ──────────────────────────────────────────────────────────────────────
    # RECORDING
    # ──────────────────────────────────────────────────────────────────────

    def toggle_recording(self) -> bool:
        """
        Start recording if currently stopped, or stop if currently recording.

        This is the method the 'R' keyboard shortcut calls — it flips
        between the two states on each press.

        Returns:
            True if now recording, False if recording just stopped.
        """
        if self._is_recording:
            self._stop_recording()
            return False
        else:
            self._start_recording()
            return True

    def _start_recording(self) -> None:
        """
        Begin a new video recording session.

        Creates a new VideoWriter with a timestamped filename.
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"recording_{timestamp}{self._extension}"
        filepath = self._recording_dir / filename

        # fourcc identifies which video codec to use for encoding
        fourcc = cv2.VideoWriter_fourcc(*self._codec)

        self._writer = cv2.VideoWriter(
            str(filepath),
            fourcc,
            self._fps,
            (self._frame_width, self._frame_height),
        )

        if not self._writer.isOpened():
            logger.error(f"Failed to open VideoWriter for {filepath}")
            self._writer = None
            return

        self._is_recording = True
        self._current_recording_path = filepath
        self._frames_written = 0

        logger.info(f"Recording started: {filepath}")

    def _stop_recording(self) -> None:
        """
        Stop the current recording and release the VideoWriter.

        CRITICAL: release() must be called or the video file will be
        corrupted and unplayable — this is the same lesson as camera
        release, applied to a different resource type.
        """
        if self._writer is not None:
            self._writer.release()
            logger.info(
                f"Recording stopped: {self._current_recording_path} "
                f"({self._frames_written} frames written)"
            )
            self._writer = None

        self._is_recording = False
        self._current_recording_path = None

    def write_frame(self, frame: np.ndarray) -> None:
        """
        Write a single frame to the active recording.

        Call this EVERY frame in your main loop — it's a no-op if
        recording isn't currently active, so it's always safe to call.

        Args:
            frame: The frame to write (must match initialized resolution).
        """
        if not self._is_recording or self._writer is None:
            return

        # Defensive check: VideoWriter requires EXACT matching dimensions
        h, w = frame.shape[:2]
        if w != self._frame_width or h != self._frame_height:
            logger.warning(
                f"Frame size mismatch: expected "
                f"{self._frame_width}x{self._frame_height}, got {w}x{h}. "
                "Skipping frame."
            )
            return

        self._writer.write(frame)
        self._frames_written += 1

    def stop(self) -> None:
        """
        Force-stop any active recording. Call this during app shutdown
        to ensure no recording is left dangling/corrupted.
        """
        if self._is_recording:
            self._stop_recording()

    # ──────────────────────────────────────────────────────────────────────
    # PROPERTIES
    # ──────────────────────────────────────────────────────────────────────

    @property
    def is_recording(self) -> bool:
        """True if a recording is currently in progress."""
        return self._is_recording

    @property
    def frames_written(self) -> int:
        """Number of frames written in the current recording session."""
        return self._frames_written