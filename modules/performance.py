"""
modules/performance.py
------------------------
Monitors application performance: FPS, CPU usage, memory usage,
and detection confidence — displayed on the dashboard overlay.

CONCEPT: Throttling Expensive Operations
    Some operations (like reading CPU usage) are too expensive to run
    every single frame without impacting performance themselves. We
    sample periodically and cache the result, which is a common
    pattern in real-time systems (game engines do this constantly).
"""

import logging
import psutil
import os
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class PerformanceStats:
    """
    Snapshot of current application performance metrics.

    Attributes:
        fps:                  Current frames per second (from camera).
        cpu_percent:          CPU usage of THIS process (not system-wide).
        memory_mb:            Memory used by this process, in megabytes.
        detection_confidence: Last known face detection confidence (0-1).
        face_detected:        Whether a face is currently detected.
    """
    fps: float = 0.0
    cpu_percent: float = 0.0
    memory_mb: float = 0.0
    detection_confidence: float = 0.0
    face_detected: bool = False


class PerformanceMonitor:
    """
    Tracks and reports application performance metrics with throttled
    system resource sampling.

    Usage:
        monitor = PerformanceMonitor()
        stats = monitor.update(fps=cam.fps, face_detected=result.face_found)
    """

    # Only check CPU/memory every N calls to update() — these are
    # expensive operations relative to a single frame's processing time.
    SAMPLE_INTERVAL_FRAMES = 15

    def __init__(self) -> None:
        """
        Initialize the performance monitor and bind to the current process.
        """
        # psutil.Process() with no args refers to the CURRENT running
        # process (our own app), not the whole system. This is what we
        # want — we care about OUR app's resource usage.
        self._process = psutil.Process(os.getpid())

        # ── Cached values (updated only every SAMPLE_INTERVAL_FRAMES) ────
        self._cached_cpu: float = 0.0
        self._cached_memory_mb: float = 0.0
        self._frame_counter: int = 0

        # Prime the CPU percent calculation — the first call to
        # cpu_percent() always returns 0.0 because it needs a baseline
        # to compare against on the NEXT call.
        self._process.cpu_percent(interval=None)

        logger.info("PerformanceMonitor initialized.")

    def update(
        self,
        fps: float,
        face_detected: bool = False,
        detection_confidence: float = 0.0,
    ) -> PerformanceStats:
        """
        Update performance statistics for the current frame.

        Call this ONCE PER FRAME — internally it throttles expensive
        system calls so it's always safe and cheap to call.

        Args:
            fps:                   Current FPS (typically from CameraManager).
            face_detected:         Whether a face is currently detected.
            detection_confidence:  Detection confidence score (0.0-1.0).

        Returns:
            PerformanceStats with current metrics.
        """
        self._frame_counter += 1

        # ── Throttled sampling ────────────────────────────────────────
        # Only hit psutil every N frames — this keeps overhead minimal
        if self._frame_counter % self.SAMPLE_INTERVAL_FRAMES == 0:
            self._sample_system_resources()

        return PerformanceStats(
            fps=round(fps, 1),
            cpu_percent=self._cached_cpu,
            memory_mb=self._cached_memory_mb,
            detection_confidence=round(detection_confidence, 2),
            face_detected=face_detected,
        )

    def _sample_system_resources(self) -> None:
        """
        Query actual CPU and memory usage and cache the results.

        This is the "expensive" call we throttle — psutil queries the
        OS for real resource statistics, which has measurable overhead.
        """
        try:
            # cpu_percent(interval=None) is non-blocking — it compares
            # against the last call rather than sleeping to measure,
            # which is why we "primed" it once in __init__.
            self._cached_cpu = round(self._process.cpu_percent(interval=None), 1)

            # memory_info().rss = Resident Set Size, the actual physical
            # RAM currently used by this process, in bytes
            memory_bytes = self._process.memory_info().rss
            self._cached_memory_mb = round(memory_bytes / (1024 * 1024), 1)

        except psutil.NoSuchProcess:
            # Extremely rare edge case — process disappeared mid-check
            logger.warning("Could not sample process resources.")