"""Install the official, checksum-pinned Chromium release for AGATA's browser."""

import hashlib
import io
import json
import os
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from browser.adblock import VERSION, install_directory

ASSET = f"uBOLite_{VERSION}.chromium.zip"
URL = f"https://github.com/uBlockOrigin/uBOL-home/releases/download/{VERSION}/{ASSET}"
SHA256 = "b0472c07028ced638cc0ae7c57403dd95ad6cdfc7391a37f9fa7aaf6239dfc55"


def install():
    target = install_directory()
    if (target / "manifest.json").is_file():
        return target
    with urllib.request.urlopen(URL, timeout=30) as response:
        data = response.read(32 * 1024 * 1024)
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Контрольная сумма архива uBlock Origin Lite не совпала.")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        unpacked = Path(temp) / "extension"
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            archive.extractall(unpacked)
        manifest = json.loads((unpacked / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("manifest_version") != 3 or manifest.get("version") != VERSION:
            raise ValueError("Неожиданная версия расширения.")
        try:
            os.rename(unpacked, target)
        except FileExistsError:
            if not (target / "manifest.json").is_file():
                raise
    return target


if __name__ == "__main__":
    print(install())
