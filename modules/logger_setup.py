"""
modules/logger_setup.py
-----------------------
Configures application-wide logging to both console and file.

LOG LEVELS (from least to most severe):
    DEBUG    → Detailed diagnostic info (disabled in production)
    INFO     → Normal operational messages ("Camera opened")
    WARNING  → Something unexpected but not fatal ("Low FPS")
    ERROR    → A feature failed but app continues ("Face not detected")
    CRITICAL → App cannot continue ("Camera not found")

BEST PRACTICE: Always use a named logger (logging.getLogger(__name__))
    instead of the root logger. This lets you control logging per module.
"""

import logging
import os
from logging.handlers import RotatingFileHandler
from datetime import datetime
from pathlib import Path


def setup_logger(
    name: str = "FaceMeshApp",
    log_dir: str = "assets/logs",
    level: int = logging.DEBUG,
) -> logging.Logger:
    """
    Create and configure a logger that writes to both console and file.

    The log filename includes the date so each day gets its own file.
    RotatingFileHandler limits file size so logs don't fill your disk.

    Args:
        name:    Logger name (shown in every log line).
        log_dir: Directory to store .log files.
        level:   Minimum severity to capture.

    Returns:
        Configured logging.Logger instance.
    """
    os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Avoid adding duplicate handlers if setup_logger is called twice
    if logger.handlers:
        return logger

    # ── FORMAT ────────────────────────────────────────────────────────────────
    # Each log line looks like:
    # 2025-01-15 14:32:01 | INFO     | camera.py:42 | Camera opened
    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(filename)s:%(lineno)d | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # ── FILE HANDLER ──────────────────────────────────────────────────────────
    today = datetime.now().strftime("%Y-%m-%d")
    log_file = Path(log_dir) / f"facemesh_{today}.log"

    # RotatingFileHandler: max 5MB per file, keep 3 backup files
    file_handler = RotatingFileHandler(
        log_file,
        maxBytes=5 * 1024 * 1024,  # 5 MB
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(fmt)

    # ── CONSOLE HANDLER ───────────────────────────────────────────────────────
    # Only show INFO and above in the terminal (less noise)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(fmt)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    logger.info("=" * 60)
    logger.info("AI Face Mesh Smart Assistant — Session Started")
    logger.info("=" * 60)

    return logger


# Module-level logger for use across the app
app_logger = setup_logger()