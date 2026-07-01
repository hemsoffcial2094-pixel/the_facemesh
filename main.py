"""
main.py
-------
Application entry point — the Composition Root.

CONCEPT: Composition Root
    This is the ONE place in the entire application where all modules
    get instantiated and wired together. Every other module stays
    independent and reusable; only main.py knows about all of them
    at once. This makes the codebase easy to test (modules in isolation)
    and easy to understand (one file shows the whole picture).
"""

import cv2
import logging
import sys

from config import cfg
from modules.logger_setup import setup_logger
from modules.camera import CameraManager
from modules.face_mesh import FaceMeshDetector
from modules.measurement import MeasurementAnalyzer
from modules.blink_detector import BlinkDetector
from modules.eye_tracker import EyeTracker
from modules.head_pose import HeadPoseEstimator
from modules.mouth_expression import MouthExpressionAnalyzer
from modules.recorder import Recorder
from modules.performance import PerformanceMonitor
from modules.utils import draw_dashboard, draw_text, put_status_badge

logger = setup_logger()


class FaceMeshApp:
    """
    The main application class — owns the run loop and coordinates
    every feature module.

    Usage:
        app = FaceMeshApp()
        app.run()
    """

    def __init__(self) -> None:
        """
        Set up all modules. Camera is opened here so we know the real
        resolution before initializing modules that need it
        (HeadPoseEstimator, Recorder).
        """
        logger.info("Initializing AI Face Mesh Smart Assistant...")

        # ── Core pipeline modules ───────────────────────────────────────
        self.camera = CameraManager()
        if not self.camera.open():
            logger.critical("Could not open camera. Exiting.")
            sys.exit(1)

        self.detector = FaceMeshDetector()

        # ── Feature analyzers (need real camera resolution) ──────────────
        self.measurement_analyzer = MeasurementAnalyzer()
        self.blink_detector = BlinkDetector()
        self.eye_tracker = EyeTracker()
        self.head_pose_estimator = HeadPoseEstimator(
            self.camera.width, self.camera.height
        )
        self.mouth_expression_analyzer = MouthExpressionAnalyzer()
        self.recorder = Recorder(
            self.camera.width, self.camera.height, fps=cfg.camera.fps
        )
        self.performance_monitor = PerformanceMonitor()

        # ── Feature toggle flags (loaded from config, mutable at runtime)─
        self.show_landmarks = cfg.features.show_landmarks
        self.show_mesh = cfg.features.show_mesh
        self.show_fps = cfg.features.show_fps
        self.show_measurements = cfg.features.show_measurements
        self.blink_enabled = cfg.features.blink_detection
        self.eye_tracking_enabled = cfg.features.eye_tracking
        self.head_pose_enabled = cfg.features.head_pose
        self.expression_enabled = cfg.features.expression_detection

        self._running = False

        logger.info("Initialization complete. Ready to run.")

    # ──────────────────────────────────────────────────────────────────────
    # MAIN LOOP
    # ──────────────────────────────────────────────────────────────────────

    def run(self) -> None:
        """
        Start the main application loop.

        WHY try/finally?
            If ANYTHING goes wrong inside the loop (exception, Ctrl+C),
            we still want the camera released and any active recording
            properly closed. finally guarantees this cleanup runs no
            matter how the loop exits.
        """
        self._running = True
        logger.info("Starting main loop. Press ESC to exit.")

        try:
            while self._running:
                self._process_frame()
        except KeyboardInterrupt:
            logger.info("Interrupted by user (Ctrl+C).")
        finally:
            self._shutdown()

    def _process_frame(self) -> None:
        """
        Process and display a single frame. This is the heart of the
        per-frame pipeline — called continuously while the app runs.
        """
        ret, frame = self.camera.read()
        if not ret:
            logger.warning("Frame read failed — skipping.")
            return

        # ── Step 1: Detect face landmarks ─────────────────────────────────
        result = self.detector.process(frame)

        # ── Step 2: Run enabled feature analyzers ──────────────────────────
        # WHY CHECK THE FLAG FIRST? Skipping disabled features entirely
        # (not just skipping their drawing) saves real CPU — there's no
        # point calculating blink EAR if blink detection is turned off.
        if result.face_found:
            if self.show_mesh:
                self.detector.draw_mesh(frame, result)
            elif self.show_landmarks:
                self.detector.draw_points(frame, result)

            measurements = None
            if self.show_measurements:
                measurements = self.measurement_analyzer.analyze(result)

            blink_state = None
            if self.blink_enabled:
                blink_state = self.blink_detector.update(result)

            gaze_state = None
            if self.eye_tracking_enabled:
                gaze_state = self.eye_tracker.track(result)

            pose_state = None
            if self.head_pose_enabled:
                pose_state = self.head_pose_estimator.estimate(result)

            expression_state = None
            if self.expression_enabled:
                expression_state = self.mouth_expression_analyzer.analyze(result)

            # ── Step 3: Draw feature overlays ──────────────────────────────
            self._draw_feature_overlays(
                frame, measurements, blink_state, gaze_state,
                pose_state, expression_state
            )
        else:
            draw_text(frame, "No Face Detected", (10, 30), color=(0, 0, 255))

        # ── Step 4: Draw performance dashboard ─────────────────────────────
        if self.show_fps:
            stats = self.performance_monitor.update(
                fps=self.camera.fps,
                face_detected=result.face_found,
                detection_confidence=0.95 if result.face_found else 0.0,
            )
            self._draw_performance_panel(frame, stats)

        # ── Step 5: Recording status + write frame ─────────────────────────
        put_status_badge(
            frame,
            "REC" if self.recorder.is_recording else "Standby",
            (frame.shape[1] - 120, 30),
            active=self.recorder.is_recording,
        )
        self.recorder.write_frame(frame)

        # ── Step 6: Display ──────────────────────────────────────────────
        cv2.imshow("AI Face Mesh Smart Assistant", frame)

        # ── Step 7: Handle keyboard input ──────────────────────────────────
        self._handle_keyboard(frame)

    def _draw_feature_overlays(
        self, frame, measurements, blink_state, gaze_state,
        pose_state, expression_state
    ) -> None:
        """
        Draw a consolidated dashboard combining all active feature results.

        Args:
            frame:            Frame to draw on.
            measurements:     FaceMeasurements or None.
            blink_state:      BlinkState or None.
            gaze_state:        GazeState or None.
            pose_state:        HeadPoseState or None.
            expression_state:  MouthExpressionState or None.
        """
        info = {}

        if measurements and measurements.valid:
            info["Face Width"] = f"{measurements.face_width}px"
            info["Symmetry"] = f"{measurements.symmetry_score}%"

        if blink_state and blink_state.valid:
            info["Blinks"] = blink_state.total_blinks
            info["Blink Rate"] = f"{blink_state.blink_rate_per_min}/min"

        if gaze_state and gaze_state.valid:
            info["Gaze"] = gaze_state.direction.value

        if pose_state and pose_state.valid:
            info["Head"] = pose_state.direction.value

        if expression_state and expression_state.valid:
            info["Mouth"] = expression_state.mouth_state.value
            info["Expression"] = expression_state.expression.value

        if info:
            draw_dashboard(frame, info, position=(10, 30))

    def _draw_performance_panel(self, frame, stats) -> None:
        """
        Draw the performance stats panel in the top-right corner,
        separate from the feature dashboard (top-left) to avoid clutter.
        """
        x_position = frame.shape[1] - 200
        draw_dashboard(
            frame,
            {
                "FPS": stats.fps,
                "CPU": f"{stats.cpu_percent}%",
                "Mem": f"{stats.memory_mb}MB",
            },
            position=(x_position, 30),
        )

    # ──────────────────────────────────────────────────────────────────────
    # KEYBOARD HANDLING
    # ──────────────────────────────────────────────────────────────────────

    def _handle_keyboard(self, frame) -> None:
        """
        Process keyboard shortcuts for this frame.

        Args:
            frame: Current frame (needed for screenshot saving).
        """
        key = cv2.waitKey(1) & 0xFF

        if key == 27:  # ESC key
            logger.info("ESC pressed — exiting.")
            self._running = False

        elif key == ord('s'):
            self.recorder.take_screenshot(frame)

        elif key == ord('r'):
            self.recorder.toggle_recording()

        elif key == ord('l'):
            self.show_landmarks = not self.show_landmarks
            logger.info(f"Landmarks toggled: {self.show_landmarks}")

        elif key == ord('m'):
            self.show_mesh = not self.show_mesh
            logger.info(f"Mesh toggled: {self.show_mesh}")

        elif key == ord('f'):
            self.show_fps = not self.show_fps
            logger.info(f"FPS display toggled: {self.show_fps}")

    # ──────────────────────────────────────────────────────────────────────
    # SHUTDOWN
    # ──────────────────────────────────────────────────────────────────────

    def _shutdown(self) -> None:
        """
        Gracefully release all resources. Called automatically by the
        finally block in run(), regardless of how the loop exits.
        """
        logger.info("Shutting down...")

        self.recorder.stop()
        self.camera.release()
        self.detector.close()
        cv2.destroyAllWindows()

        logger.info("Shutdown complete. Goodbye!")


def main() -> None:
    """Application entry point."""
    app = FaceMeshApp()
    app.run()


if __name__ == "__main__":
    # WHY THIS GUARD?
    # This ensures main() only runs when this file is executed directly
    # (python main.py), not when it's imported by another module (e.g.
    # for testing). Standard Python convention you'll see everywhere.
    main()