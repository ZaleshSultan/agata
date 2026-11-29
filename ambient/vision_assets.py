"""Verified MobileNet-SSD resources shared by the offline runtime and explicit installer."""

import hashlib
import os
from pathlib import Path

REVISION = "bb17b6c3eef36d80be441ae8e5339be66e8e3b7a"
ASSETS = {
    "deploy.prototxt": (
        44667,
        "2d180f723b3109e21f8287f6b3c691390d07b60eed998327cd3259ffa0e50608",
    ),
    "mobilenet_iter_73000.caffemodel": (
        23306119,
        "52eed8be80522c152a17fb56740de705b79881bde1a167e0e747310523685fc7",
    ),
}


def model_directory():
    root = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".local" / "share")
    return root / "AGATA" / "ambient" / "mobilenet-ssd"


def checked(path, size, expected):
    if not path.is_file() or path.stat().st_size != size:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as src:
        while chunk := src.read(256 * 1024):
            digest.update(chunk)
    return digest.hexdigest() == expected
