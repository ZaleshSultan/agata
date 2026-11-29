"""Install the two pinned MobileNet-SSD assets outside the project, verifying SHA-256."""

import os
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

from ambient.vision_assets import ASSETS, REVISION, checked, model_directory

BASE = f"https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/{REVISION}/"


def install():
    root = model_directory()
    root.mkdir(parents=True, exist_ok=True)
    for name, (size, expected) in ASSETS.items():
        target = root / name
        if checked(target, size, expected):
            continue
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as temp:
            partial = Path(temp.name)
        try:
            with partial.open("wb") as out:
                # Small, addressable ranges can be retried without trusting a partial model.
                for offset in range(0, size, 1024 * 1024):
                    end = min(size, offset + 1024 * 1024) - 1
                    request = Request(
                        BASE + name + f"?offset={offset}",
                        headers={"Range": f"bytes={offset}-{end}"},
                    )
                    with urlopen(request, timeout=90) as response:
                        if response.status == 200 and offset == 0:
                            chunk = response.read(size + 1)
                            if len(chunk) != size:
                                raise OSError("Incomplete detector download.")
                            out.write(chunk)
                            break
                        chunk = response.read(end - offset + 2)
                        if response.status != 206 or len(chunk) != end - offset + 1:
                            raise OSError("Incomplete detector range.")
                        out.write(chunk)
            if not checked(partial, size, expected):
                raise ValueError(
                    "Downloaded detector failed its pinned revision check."
                )
            os.replace(partial, target)
        finally:
            partial.unlink(missing_ok=True)
    print(root)


if __name__ == "__main__":
    install()
