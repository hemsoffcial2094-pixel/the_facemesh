"""
modules/utils.py
----------------
Shared drawing and helper utilities used across all modules.

CONCEPT: Utility Module (DRY Principle)
    Instead of writing cv2.putText(...) with 8 arguments everywhere,
    we wrap it in a clean function once. Every module then calls
    draw_text(...) with just the essentials.

OPENCV COLOR FORMAT: BGR (Blue, Green, Red) — NOT RGB.
    White = (255, 255, 255)
    Green = (0, 255, 0)
    Red   = (0, 0, 255)
    Blue  = (255, 0, 0)
"""

import cv2
import numpy as np
from typing import Tuple, Optional


# ── Type aliases for readability ──────────────────────────────────────────────
Color = Tuple[int, int, int]   # BGR color, e.g. (0, 255, 0)
Point = Tuple[int, int]        # Pixel coordinate, e.g. (320, 240)


def draw_text(
    frame: np.ndarray,
    text: str,
    position: Point,
    font_scale: float = 0.55,
    color: Color = (255, 255, 255),
    thickness: int = 1,
    background: bool = True,
    bg_color: Color = (0, 0, 0),
    bg_alpha: float = 0.5,
) -> None:
    """
    Draw anti-aliased text with an optional semi-transparent background.

    WHY BACKGROUND: Pure text on a busy webcam feed is unreadable.
    A dark background pill behind text makes it legible.

    Args:
        frame:      The OpenCV image array to draw on (modified in place).
        text:       String to display.
        position:   (x, y) top-left pixel of the text.
        font_scale: Size multiplier. 0.5 is small, 1.0 is large.
        color:      BGR text color.
        thickness:  Stroke width in pixels.
        background: Whether to draw a dark background rectangle.
        bg_color:   BGR color for the background box.
        bg_alpha:   Transparency of background (0=invisible, 1=solid).
    """
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Measure how large the text will be BEFORE drawing it
    # getTextSize returns ((width, height), baseline)
    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)

    x, y = position
    padding = 4  # pixels of breathing room around text

    if background:
        # Draw a semi-transparent rectangle behind the text
        # We do this by creating a copy, drawing on it, then blending
        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (x - padding, y - text_h - padding),
            (x + text_w + padding, y + baseline + padding),
            bg_color,
            thickness=-1,  # -1 means filled
        )
        # Alpha blending: result = alpha * overlay + (1 - alpha) * original
        cv2.addWeighted(overlay, bg_alpha, frame, 1 - bg_alpha, 0, frame)

    # Draw the actual text on top of the blended background
    cv2.putText(
        frame, text, (x, y),
        font, font_scale, color, thickness,
        cv2.LINE_AA  # Anti-aliased edges — always use this
    )


def draw_dashboard(
    frame: np.ndarray,
    data: dict,
    position: Point = (10, 30),
    line_height: int = 28,
    font_scale: float = 0.55,
    panel_color: Color = (20, 20, 20),
    alpha: float = 0.55,
) -> None:
    """
    Draw a multi-line information dashboard panel (like an HUD overlay).

    Args:
        frame:       Frame to draw on.
        data:        Dict of {label: value} pairs to display.
        position:    Top-left corner of the dashboard.
        line_height: Vertical gap between rows in pixels.
        font_scale:  Text size.
        panel_color: Background color of the whole panel.
        alpha:       Panel transparency.
    """
    if not data:
        return

    font = cv2.FONT_HERSHEY_SIMPLEX
    padding = 10
    max_text_w = 0

    # First pass: find the widest row so we can size the panel correctly
    for label, value in data.items():
        line = f"{label}: {value}"
        (w, _), _ = cv2.getTextSize(line, font, font_scale, 1)
        max_text_w = max(max_text_w, w)

    panel_w = max_text_w + padding * 2
    panel_h = len(data) * line_height + padding * 2
    x, y = position

    # Draw the semi-transparent panel background
    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (x, y - padding),
        (x + panel_w, y + panel_h),
        panel_color,
        -1
    )
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    # Second pass: draw each row of text
    for i, (label, value) in enumerate(data.items()):
        text_y = y + i * line_height + line_height // 2

        # Color the value differently from the label for readability
        label_text = f"{label}:"
        value_text = f" {value}"

        (lw, _), _ = cv2.getTextSize(label_text, font, font_scale, 1)

        # Draw label in light gray
        cv2.putText(frame, label_text, (x + padding, text_y),
                    font, font_scale, (180, 180, 180), 1, cv2.LINE_AA)
        # Draw value in white
        cv2.putText(frame, value_text, (x + padding + lw, text_y),
                    font, font_scale, (255, 255, 255), 1, cv2.LINE_AA)


def draw_landmark_point(
    frame: np.ndarray,
    x: int,
    y: int,
    color: Color = (0, 255, 0),
    radius: int = 1,
) -> None:
    """Draw a single landmark dot on the frame."""
    cv2.circle(frame, (x, y), radius, color, -1, cv2.LINE_AA)


def draw_line_between_points(
    frame: np.ndarray,
    p1: Point,
    p2: Point,
    color: Color = (0, 128, 255),
    thickness: int = 1,
) -> None:
    """Draw a line connecting two pixel coordinates."""
    cv2.line(frame, p1, p2, color, thickness, cv2.LINE_AA)


def landmark_to_pixel(landmark, frame_w: int, frame_h: int) -> Point:
    """
    Convert a MediaPipe normalized landmark to pixel coordinates.

    WHY NORMALIZED?
        MediaPipe returns landmark positions as values between 0.0 and 1.0,
        relative to the frame size. This makes them resolution-independent.
        We multiply by width/height to get actual pixel positions.

    Args:
        landmark: A MediaPipe NormalizedLandmark object (has .x, .y, .z).
        frame_w:  Frame width in pixels.
        frame_h:  Frame height in pixels.

    Returns:
        (x, y) integer pixel coordinates.
    """
    x = int(landmark.x * frame_w)
    y = int(landmark.y * frame_h)
    return (x, y)


def euclidean_distance(p1: Point, p2: Point) -> float:
    """
    Calculate the straight-line distance between two 2D points.

    Uses the Pythagorean theorem: dist = sqrt((x2-x1)² + (y2-y1)²)

    This is used EVERYWHERE in face analysis — eye width, mouth width,
    blink detection, symmetry, etc.
    """
    return float(np.linalg.norm(np.array(p1) - np.array(p2)))


def put_status_badge(
    frame: np.ndarray,
    text: str,
    position: Point,
    active: bool = True,
) -> None:
    """
    Draw a colored status badge (green = active, red = inactive).

    Used for showing ON/OFF state of toggleable features.
    """
    color = (0, 220, 0) if active else (0, 0, 220)
    bg = (0, 60, 0) if active else (0, 0, 60)
    draw_text(frame, f"[{text}]", position,
              color=color, bg_color=bg, bg_alpha=0.7, font_scale=0.5)