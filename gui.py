"""
gui.py
------
CustomTkinter desktop GUI shell wrapping the Face Mesh Assistant.

CONCEPT: Event-Driven Loop via .after()
    Unlike our OpenCV test scripts which used `while True`, Tkinter
    requires giving control back to ITS event loop (mainloop()) so it
    can process button clicks, window resizing, etc. We achieve a
    "continuous" video feed by scheduling self._update_frame() to call
    itself again via self.after(), creating a loop WITHOUT blocking.
"""

import cv2
import logging
import customtkinter as ctk
from PIL import Image, ImageTk
from tkinter import messagebox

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

# Set CustomTkinter appearance — dark mode looks more "professional app"
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class FaceMeshGUI(ctk.CTk):
    """
    Main desktop application window for the AI Face Mesh Smart Assistant.

    Combines the OpenCV/MediaPipe processing pipeline with a proper
    Tkinter GUI shell — video feed on the left, settings panel on the
    right, matching a typical desktop app layout.
    """

    def __init__(self) -> None:
        """Initialize the window, camera pipeline, and all UI widgets."""
        super().__init__()

        self.title("AI Face Mesh Smart Assistant")
        self.geometry("1280x720")
        self.minsize(1000, 600)

        # ── Initialize the CV pipeline (same as main.py) ──────────────────
        self._init_pipeline()

        # ── Feature toggle state (BooleanVar = reactive Tkinter variable) ─
        self.var_landmarks = ctk.BooleanVar(value=cfg.features.show_landmarks)
        self.var_mesh = ctk.BooleanVar(value=cfg.features.show_mesh)
        self.var_blink = ctk.BooleanVar(value=cfg.features.blink_detection)
        self.var_eye_tracking = ctk.BooleanVar(value=cfg.features.eye_tracking)
        self.var_head_pose = ctk.BooleanVar(value=cfg.features.head_pose)
        self.var_expression = ctk.BooleanVar(value=cfg.features.expression_detection)
        self.var_performance = ctk.BooleanVar(value=cfg.features.show_fps)

        # ── Build the UI layout ───────────────────────────────────────────
        self._build_layout()

        # ── Handle window close button properly (release camera!) ────────
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        # ── Keep a reference to prevent garbage collection ────────────────
        # CLASSIC TKINTER GOTCHA: if we don't store this, Python's garbage
        # collector deletes the image right after assigning it to the
        # label, and the video feed appears blank/frozen.
        self._current_photo_image = None

        # ── Start the update loop ──────────────────────────────────────────
        self._update_frame()

        logger.info("GUI initialized successfully.")

    # ──────────────────────────────────────────────────────────────────────
    # PIPELINE SETUP
    # ──────────────────────────────────────────────────────────────────────

    def _init_pipeline(self) -> None:
        """Initialize camera and all analyzer modules (same as main.py)."""
        self.camera = CameraManager()
        if not self.camera.open():
            messagebox.showerror("Camera Error", "Could not open webcam.")
            self.destroy()
            return

        self.detector = FaceMeshDetector()
        self.measurement_analyzer = MeasurementAnalyzer()
        self.blink_detector = BlinkDetector()
        self.eye_tracker = EyeTracker()
        self.head_pose_estimator = HeadPoseEstimator(self.camera.width, self.camera.height)
        self.mouth_expression_analyzer = MouthExpressionAnalyzer()
        self.recorder = Recorder(self.camera.width, self.camera.height, fps=cfg.camera.fps)
        self.performance_monitor = PerformanceMonitor()

    # ──────────────────────────────────────────────────────────────────────
    # UI LAYOUT
    # ──────────────────────────────────────────────────────────────────────

    def _build_layout(self) -> None:
        """
        Build the two-panel layout: video feed (left) + controls (right).

        CONCEPT: Grid Layout Manager
            Tkinter's grid() places widgets in a row/column grid system,
            similar to CSS Grid. weight=1 on a column means it expands
            to fill available space — this is how we make the video
            panel resize with the window while the sidebar stays fixed.
        """
        # Configure the main window grid: video column expands, sidebar doesn't
        self.grid_columnconfigure(0, weight=1)  # video feed — expands
        self.grid_columnconfigure(1, weight=0)  # sidebar — fixed width
        self.grid_rowconfigure(0, weight=1)

        # ── Video feed panel (left) ────────────────────────────────────────
        self.video_label = ctk.CTkLabel(self, text="")
        self.video_label.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)

        # ── Sidebar panel (right) ──────────────────────────────────────────
        self.sidebar = ctk.CTkFrame(self, width=260)
        self.sidebar.grid(row=0, column=1, sticky="ns", padx=(0, 10), pady=10)

        self._build_sidebar()

    def _build_sidebar(self) -> None:
        """Build all sidebar widgets: title, toggles, action buttons."""
        title = ctk.CTkLabel(
            self.sidebar, text="Settings", font=ctk.CTkFont(size=18, weight="bold")
        )
        title.pack(pady=(15, 10), padx=15, anchor="w")

        # ── Feature toggle checkboxes ───────────────────────────────────
        toggles = [
            ("Landmarks", self.var_landmarks),
            ("Mesh", self.var_mesh),
            ("Blink Detection", self.var_blink),
            ("Eye Tracking", self.var_eye_tracking),
            ("Head Pose", self.var_head_pose),
            ("Expression", self.var_expression),
            ("Performance Panel", self.var_performance),
        ]

        for label, variable in toggles:
            checkbox = ctk.CTkCheckBox(self.sidebar, text=label, variable=variable)
            checkbox.pack(pady=6, padx=15, anchor="w")

        # ── Separator ──────────────────────────────────────────────────
        separator = ctk.CTkFrame(self.sidebar, height=2, fg_color="gray30")
        separator.pack(fill="x", padx=15, pady=15)

        # ── Action buttons ─────────────────────────────────────────────
        screenshot_btn = ctk.CTkButton(
            self.sidebar, text="📸 Screenshot", command=self._on_screenshot
        )
        screenshot_btn.pack(pady=6, padx=15, fill="x")

        self.record_btn = ctk.CTkButton(
            self.sidebar, text="🔴 Start Recording",
            command=self._on_toggle_recording, fg_color="#c0392b"
        )
        self.record_btn.pack(pady=6, padx=15, fill="x")

        # ── Status label (shows blink count, FPS summary, etc.) ──────────
        self.status_label = ctk.CTkLabel(
            self.sidebar, text="", justify="left", anchor="w",
            font=ctk.CTkFont(size=12)
        )
        self.status_label.pack(pady=(15, 10), padx=15, anchor="w", fill="x")

    # ──────────────────────────────────────────────────────────────────────
    # MAIN UPDATE LOOP (Tkinter-friendly, non-blocking)
    # ──────────────────────────────────────────────────────────────────────

    def _update_frame(self) -> None:
        """
        Process one frame and schedule the next call.

        This REPLACES the `while True` loop from our OpenCV tests.
        Tkinter calls this once, it does its work, then schedules
        ITSELF to run again in ~15ms via self.after() — giving control
        back to Tkinter's event loop in between so the GUI stays responsive.
        """
        ret, frame = self.camera.read()

        if ret:
            frame = self._process_and_annotate(frame)
            self._display_frame(frame)
            self._update_status_text()

        # Schedule this method to run again in 15ms (~60fps update attempts,
        # actual rate limited by camera/processing speed)
        self.after(15, self._update_frame)

    def _process_and_annotate(self, frame):
        """
        Run the full detection pipeline and draw all enabled overlays.

        This mirrors main.py's _process_frame logic, adapted to read
        toggle states from Tkinter variables instead of keyboard input.
        """
        result = self.detector.process(frame)

        if result.face_found:
            if self.var_mesh.get():
                self.detector.draw_mesh(frame, result)
            elif self.var_landmarks.get():
                self.detector.draw_points(frame, result)

            info = {}

            if self.var_blink.get():
                self._last_blink = self.blink_detector.update(result)
                info["Blinks"] = self._last_blink.total_blinks

            if self.var_eye_tracking.get():
                gaze = self.eye_tracker.track(result)
                if gaze.valid:
                    info["Gaze"] = gaze.direction.value

            if self.var_head_pose.get():
                pose = self.head_pose_estimator.estimate(result)
                if pose.valid:
                    info["Head"] = pose.direction.value

            if self.var_expression.get():
                expr = self.mouth_expression_analyzer.analyze(result)
                if expr.valid:
                    info["Expression"] = expr.expression.value

            if info:
                draw_dashboard(frame, info, position=(10, 30))
        else:
            draw_text(frame, "No Face Detected", (10, 30), color=(0, 0, 255))

        if self.var_performance.get():
            stats = self.performance_monitor.update(
                fps=self.camera.fps, face_detected=result.face_found
            )
            draw_dashboard(
                frame,
                {"FPS": stats.fps, "CPU": f"{stats.cpu_percent}%"},
                position=(frame.shape[1] - 160, 30),
            )

        put_status_badge(
            frame, "REC" if self.recorder.is_recording else "Standby",
            (frame.shape[1] - 120, frame.shape[0] - 30),
            active=self.recorder.is_recording,
        )
        self.recorder.write_frame(frame)

        return frame

    def _display_frame(self, frame) -> None:
        """
        Convert an OpenCV BGR frame into a Tkinter-displayable image
        and update the video label widget.

        Args:
            frame: BGR NumPy array from OpenCV.
        """
        # OpenCV → RGB → PIL → Tkinter PhotoImage
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_frame)
        photo_image = ImageTk.PhotoImage(image=pil_image)

        # IMPORTANT: store reference on self, not just a local variable,
        # or Python garbage-collects it and the feed goes blank
        self._current_photo_image = photo_image
        self.video_label.configure(image=photo_image)

    def _update_status_text(self) -> None:
        """Update the sidebar status text with live stats."""
        blinks = getattr(self, "_last_blink", None)
        blink_count = blinks.total_blinks if blinks and blinks.valid else 0

        rec_frames = self.recorder.frames_written if self.recorder.is_recording else 0

        self.status_label.configure(
            text=f"Total Blinks: {blink_count}\nFrames Recorded: {rec_frames}"
        )

    # ──────────────────────────────────────────────────────────────────────
    # BUTTON CALLBACKS
    # ──────────────────────────────────────────────────────────────────────

    def _on_screenshot(self) -> None:
        """Handle Screenshot button click."""
        ret, frame = self.camera.read()
        if ret:
            path = self.recorder.take_screenshot(frame)
            if path:
                logger.info(f"Screenshot saved via GUI: {path}")

    def _on_toggle_recording(self) -> None:
        """Handle Start/Stop Recording button click — updates button label too."""
        is_now_recording = self.recorder.toggle_recording()

        if is_now_recording:
            self.record_btn.configure(text="⬛ Stop Recording", fg_color="#27ae60")
        else:
            self.record_btn.configure(text="🔴 Start Recording", fg_color="#c0392b")

    def _on_close(self) -> None:
        """
        Handle window close (X button) — release all resources before
        destroying the window.

        WHY THIS MATTERS: Without overriding WM_DELETE_WINDOW, clicking
        the X button just destroys the Tkinter window WITHOUT releasing
        the camera — leaving your webcam light on and locked.
        """
        logger.info("GUI closing — releasing resources...")
        self.recorder.stop()
        self.camera.release()
        self.detector.close()
        self.destroy()


def main() -> None:
    """GUI application entry point."""
    app = FaceMeshGUI()
    app.mainloop()


if __name__ == "__main__":
    main()