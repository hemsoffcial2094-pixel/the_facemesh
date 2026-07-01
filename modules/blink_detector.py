"""
modules/blink_detector.py
--------------------------
Detects eye blinks in real time using the Eye Aspect Ratio (EAR) algorithm.

REFERENCE: Soukupová & Čech, "Real-Time Eye Blink Detection using
Facial Landmarks" (2016) — the standard technique used across the
computer vision industry for blink detection.

CONCEPT: State Machines
    A state machine tracks "what mode are we in right now" and defines
    rules for moving between modes. Here we track: is the eye OPEN or
    CLOSING, and only count a blink once enough consecutive frames
    confirm the eye actually closed (not just camera noise).
"""

import time
import logging
from dataclasses import dataclass
from typing import Optional

from config import cfg
from modules.face_mesh import FaceMeshResult, Landmarks
from modules.utils import euclidean_distance

logger = logging.getLogger(__name__)


@dataclass
class BlinkState:
    """
    Current blink detection state for a single frame.

    Attributes:
        valid:              True if eye landmarks were available.
        left_ear:           Eye Aspect Ratio for left eye.
        right_ear:          Eye Aspect Ratio for right eye.
        avg_ear:            Average of both eyes' EAR.
        is_blinking:        True if eyes are CURRENTLY closed this frame.
        total_blinks:       Cumulative blink count for the session.
        blink_rate_per_min: Estimated blinks per minute.
    """
    valid: bool = False
    left_ear: float = 0.0
    right_ear: float = 0.0
    avg_ear: float = 0.0
    is_blinking: bool = False
    total_blinks: int = 0
    blink_rate_per_min: float = 0.0


class BlinkDetector:
    """
    Tracks eye blinks across video frames using EAR thresholding
    with consecutive-frame confirmation to avoid false positives.

    Usage:
        detector = BlinkDetector()
        state = detector.update(face_mesh_result)
        print(state.total_blinks)
    """

    def __init__(self) -> None:
        """
        Initialize blink detection state and load thresholds from config.
        """
        # ── Config-driven thresholds ──────────────────────────────────
        self._ear_threshold: float = cfg.blink.ear_threshold
        self._consecutive_frames_required: int = cfg.blink.consecutive_frames

        # ── Persistent state across frames ────────────────────────────
        self._total_blinks: int = 0
        self._consecutive_closed_count: int = 0
        self._is_currently_blinking: bool = False

        # ── Blink rate tracking ───────────────────────────────────────
        # We track blink TIMESTAMPS in a rolling list, then count how
        # many happened in the last 60 seconds to get blinks/minute.
        self._blink_timestamps: list = []

        logger.info(
            f"BlinkDetector initialized | ear_threshold={self._ear_threshold} | "
            f"consecutive_frames={self._consecutive_frames_required}"
        )

    def update(self, result: FaceMeshResult) -> BlinkState:
        """
        Process one frame and update blink detection state.

        Call this ONCE PER FRAME — the internal state persists between
        calls, which is how we detect blinks across multiple frames.

        Args:
            result: Output from FaceMeshDetector.process().

        Returns:
            BlinkState with current EAR values and cumulative blink count.
        """
        if not result.face_found:
            return BlinkState(
                valid=False,
                total_blinks=self._total_blinks,
            )

        # ── Calculate EAR for both eyes ───────────────────────────────
        left_ear = self._calculate_ear(result, Landmarks.LEFT_EYE_EAR_POINTS)
        right_ear = self._calculate_ear(result, Landmarks.RIGHT_EYE_EAR_POINTS)

        if left_ear is None or right_ear is None:
            return BlinkState(valid=False, total_blinks=self._total_blinks)

        avg_ear = (left_ear + right_ear) / 2.0

        # ── State machine logic ───────────────────────────────────────
        self._process_blink_state(avg_ear)

        # ── Calculate current blink rate ──────────────────────────────
        blink_rate = self._calculate_blink_rate()

        return BlinkState(
            valid=True,
            left_ear=round(left_ear, 3),
            right_ear=round(right_ear, 3),
            avg_ear=round(avg_ear, 3),
            is_blinking=self._is_currently_blinking,
            total_blinks=self._total_blinks,
            blink_rate_per_min=round(blink_rate, 1),
        )

    def _calculate_ear(
        self,
        result: FaceMeshResult,
        eye_points: list,
    ) -> Optional[float]:
        """
        Calculate the Eye Aspect Ratio for one eye using 6 landmark points.

        EAR formula:
            EAR = (‖P2-P6‖ + ‖P3-P5‖) / (2 × ‖P1-P4‖)

        Args:
            result:     FaceMeshResult with landmark data.
            eye_points: List of 6 landmark indices [P1, P2, P3, P4, P5, P6]
                        in the specific order required by the EAR formula.

        Returns:
            EAR value (typically 0.15-0.35), or None if points unavailable.
        """
        # Fetch all 6 points for this eye
        points = [result.get_point(idx) for idx in eye_points]

        if any(p is None for p in points):
            return None

        p1, p2, p3, p4, p5, p6 = points

        # Vertical eye distances (eyelid opening height)
        vertical_1 = euclidean_distance(p2, p6)
        vertical_2 = euclidean_distance(p3, p5)

        # Horizontal eye distance (eye corner to corner)
        horizontal = euclidean_distance(p1, p4)

        # Avoid division by zero (shouldn't normally happen, but defensive)
        if horizontal == 0:
            return None

        ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
        return ear

    def _process_blink_state(self, avg_ear: float) -> None:
        """
        Run the blink state machine for one frame.

        LOGIC:
            1. If EAR drops below threshold, increment consecutive counter.
            2. If consecutive counter reaches required frames, mark as
               "currently blinking" (eye is confirmed closed).
            3. If EAR rises back above threshold AFTER a confirmed blink,
               count it as one completed blink and reset.

        WHY CONSECUTIVE FRAMES MATTER:
            A single noisy frame with low EAR (camera glitch, fast head
            movement) shouldn't count as a blink. Requiring 2-3 consecutive
            low-EAR frames filters out noise while still catching real,
            fast blinks (which typically last 100-400ms = 3-12 frames
            at 30fps).

        Args:
            avg_ear: Average EAR across both eyes for this frame.
        """
        if avg_ear < self._ear_threshold:
            # Eye appears closed this frame
            self._consecutive_closed_count += 1

            if self._consecutive_closed_count >= self._consecutive_frames_required:
                self._is_currently_blinking = True
        else:
            # Eye appears open this frame
            if self._is_currently_blinking:
                # We just transitioned from closed → open = one complete blink!
                self._total_blinks += 1
                self._blink_timestamps.append(time.time())
                logger.debug(f"Blink detected! Total: {self._total_blinks}")

            # Reset state for next potential blink
            self._is_currently_blinking = False
            self._consecutive_closed_count = 0

    def _calculate_blink_rate(self) -> float:
        """
        Calculate blinks per minute based on recent blink timestamps.

        We keep a rolling window of the last 60 seconds and count how
        many blinks happened in that window, which gives an accurate
        "current" rate rather than an average since the app started.

        Returns:
            Estimated blinks per minute.
        """
        now = time.time()
        window_seconds = 60.0

        # Remove timestamps older than our window (cleanup old data)
        self._blink_timestamps = [
            t for t in self._blink_timestamps
            if now - t <= window_seconds
        ]

        # If we don't have a full minute of data yet, scale up what we have
        # Example: 3 blinks in the last 20 seconds → estimate 9 blinks/min
        if not self._blink_timestamps:
            return 0.0

        oldest_timestamp = self._blink_timestamps[0]
        elapsed = max(now - oldest_timestamp, 1.0)  # avoid div by zero
        elapsed = min(elapsed, window_seconds)

        rate = (len(self._blink_timestamps) / elapsed) * 60.0
        return rate

    def reset(self) -> None:
        """Reset all blink statistics (useful for a 'new session' button)."""
        self._total_blinks = 0
        self._consecutive_closed_count = 0
        self._is_currently_blinking = False
        self._blink_timestamps = []
        logger.info("Blink statistics reset.")