"""Use the installed uBlock Origin Lite extension in AGATA's Chromium contexts."""

import os
from pathlib import Path

VERSION = "2026.1124.1811"


def install_directory():
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_DATA_HOME")
    return (
        (Path(base) if base else Path.home() / ".local/share")
        / "Agata/extensions/ubol"
        / VERSION
    )


def extension_path():
    path = install_directory()
    return path if (path / "manifest.json").is_file() else None


def launch_options():
    path = extension_path()
    if path is None:
        return {}
    return {
        "channel": "chromium",
        "chromium_sandbox": True,
        "ignore_default_args": ["--disable-extensions"],
        "args": [f"--disable-extensions-except={path}", f"--load-extension={path}"],
    }
