"""Enumerate DirectShow without opening a camera. Never expose raw hardware paths."""

import hashlib
import re
import shutil
import subprocess


def parse_inventory(listing):
    devices = []
    legacy = False
    index = -1
    candidate = None
    for line in listing.decode("utf-8", "replace").splitlines():
        if "DirectShow video devices" in line:
            legacy = True
        elif "DirectShow audio devices" in line:
            legacy = False
        alt = re.search(r'Alternative name "([^"]+)"', line)
        if alt:
            path = alt[1].casefold()
            if candidate and path.startswith("@device_pnp_"):
                devices.append(
                    {
                        "device": index,
                        "name": candidate,
                        "device_uid": hashlib.sha256(path.encode()).hexdigest(),
                    }
                )
            candidate = None
            continue
        name = re.search(r'\]\s*"([^"]+)"\s*\(video\)\s*$', line)
        if name is None and legacy:
            name = re.search(r'\]\s*"([^"]+)"\s*$', line)
        if name:
            index += 1
            candidate = name[1]
        elif "DirectShow audio devices" in line or "(audio)" in line:
            candidate = None
    return devices


def physical_devices():
    binary = shutil.which("ffmpeg")
    if not binary:
        raise ValueError("Нужен FFmpeg с поддержкой DirectShow.")
    result = subprocess.run(
        [
            binary,
            "-hide_banner",
            "-nostdin",
            "-list_devices",
            "true",
            "-f",
            "dshow",
            "-i",
            "dummy",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=False,  # The enumeration-only dummy input intentionally exits with an error.
        timeout=4,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return parse_inventory(result.stderr)


def resolve_device(source, inventory):
    matches = [d for d in inventory if d["device_uid"] == source.get("device_uid")]
    if len(matches) != 1:
        raise ValueError("Выбранная физическая камера отключена или изменилась.")
    return matches[0]
