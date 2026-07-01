"""
config.py
---------
Loads and provides access to all application settings from config.json.

CONCEPT: Singleton Pattern
    We want exactly ONE config object shared across the whole app.
    Python modules are naturally singletons — once imported, the same
    object is reused everywhere. So putting our config loader here
    means every module that does `from config import cfg` gets the
    SAME config object.
"""

import json
import logging
import os
import sys
from pathlib import Path


class Config:
    """
    Loads config.json and provides dot-notation access to all settings.

    Example:
        cfg = Config("config.json")
        print(cfg.camera.width)       # 1280
        print(cfg.features.show_fps)  # True
    """

    def __init__(self, path: str = "config.json") -> None:
        """
        Initialize the Config object by loading the JSON file.

        Args:
            path: Relative or absolute path to the config JSON file.

        Raises:
            FileNotFoundError: If config.json does not exist.
            json.JSONDecodeError: If the file contains invalid JSON.
        """
        self._path = Path(path)
        self._data: dict = self._load()
        self._ensure_directories()

    def _load(self) -> dict:
        """
        Read and parse config.json.

        Returns:
            Parsed dictionary of all settings.
        """
        if not self._path.exists():
            # If config.json is missing, we cannot run — stop immediately.
            print(f"[FATAL] config.json not found at: {self._path.resolve()}")
            sys.exit(1)

        with open(self._path, "r", encoding="utf-8") as f:
            try:
                return json.load(f)
            except json.JSONDecodeError as e:
                print(f"[FATAL] config.json is invalid JSON: {e}")
                sys.exit(1)

    def _ensure_directories(self) -> None:
        """
        Create all required folders (logs, screenshots, recordings)
        if they do not already exist.

        WHY: The app needs these folders before it can write to them.
        os.makedirs with exist_ok=True is safe — it won't crash if
        the folder already exists.
        """
        paths = self._data.get("paths", {})
        for key, folder_path in paths.items():
            os.makedirs(folder_path, exist_ok=True)

    def get(self, section: str) -> "ConfigSection":
        """
        Retrieve a top-level config section as a dot-accessible object.

        Args:
            section: Top-level key in config.json (e.g. "camera").

        Returns:
            ConfigSection object with dot-notation access.
        """
        if section not in self._data:
            raise KeyError(f"Config section '{section}' not found in config.json")
        return ConfigSection(self._data[section])

    def __getattr__(self, name: str) -> "ConfigSection":
        """
        Magic method: allows cfg.camera instead of cfg.get("camera").

        Python calls __getattr__ when normal attribute lookup fails,
        so cfg.camera automatically calls this.
        """
        # Avoid infinite recursion for private/dunder attributes
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return ConfigSection(self._data[name])
        except KeyError:
            raise AttributeError(
                f"Config has no section '{name}'. "
                f"Available: {list(self._data.keys())}"
            )

    def update_feature(self, feature: str, value: bool) -> None:
        """
        Toggle a feature flag at runtime AND save it to config.json.

        This means if you restart the app, your toggle is remembered.

        Args:
            feature: Key inside the 'features' section.
            value:   True to enable, False to disable.
        """
        if feature in self._data["features"]:
            self._data["features"][feature] = value
            self._save()

    def _save(self) -> None:
        """Persist current settings back to config.json."""
        with open(self._path, "w", encoding="utf-8") as f:
            json.dump(self._data, f, indent=2)


class ConfigSection:
    """
    Wraps a dictionary section so you can use dot-notation.

    Example:
        section = ConfigSection({"width": 1280, "height": 720})
        print(section.width)   # 1280
        print(section.height)  # 720

    WHY THIS EXISTS:
        config["camera"]["width"] is verbose and error-prone.
        config.camera.width is clean and readable.
    """

    def __init__(self, data: dict) -> None:
        # Store in __dict__ directly to avoid triggering __getattr__
        object.__setattr__(self, "_data", data)

    def __getattr__(self, name: str):
        data = object.__getattribute__(self, "_data")
        if name in data:
            value = data[name]
            # If the value is itself a dict, wrap it recursively
            # so cfg.display.colors.landmark also works
            if isinstance(value, dict):
                return ConfigSection(value)
            return value
        raise AttributeError(
            f"Config key '{name}' not found. Available: {list(data.keys())}"
        )

    def __repr__(self) -> str:
        data = object.__getattribute__(self, "_data")
        return f"ConfigSection({data})"


# ─────────────────────────────────────────────
# MODULE-LEVEL SINGLETON
# ─────────────────────────────────────────────
# Any module that does `from config import cfg` gets this shared object.
# This is the Python way of implementing a singleton.
cfg = Config("config.json")