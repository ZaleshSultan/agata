"""Take one camera photo only while a cancellable local preview is on screen."""

import asyncio
import io
import math
import os
import re
import shutil
import subprocess
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import config
from vision.windows_desktop import interactive_desktop_available

PHOTO_LIMIT = 8 * 1024 * 1024
_LIST_TIMEOUT = 8
DEVICE_TIMEOUT = 10
_CANCELLED = "Снимок с камеры отменён."
_DESKTOP = (
    "Для снимка с камеры разблокируй компьютер и открой Агату в своём сеансе Windows."
)
_PREVIEW = "Не удалось показать окно камеры на компьютере."
_UNAVAILABLE = "Камера не дала кадр. Проверь шторку, доступ к камере в Windows и другие приложения."


class CameraCaptureError(RuntimeError):
    """A user-facing capture or preview failure; contains no native device diagnostics."""


async def _stop(process):
    if process.returncode is None:
        try:
            process.kill()
        except ProcessLookupError:
            pass
    # Drain streams even if the previous communicate() was cancelled with buffered JPEG data.
    await process.communicate()


@asynccontextmanager
async def _child(*args, **options):
    launch = asyncio.create_task(
        asyncio.create_subprocess_exec(
            *args, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), **options
        )
    )
    try:
        process = await asyncio.shield(launch)
    except asyncio.CancelledError:
        await _stop(await launch)
        raise
    try:
        yield process
    finally:
        await _stop(process)


def _video_devices(listing):
    """Return DirectShow names and occurrence numbers, including identical USB models."""
    devices = []
    software = set()
    occurrences = {}
    pending = None
    legacy_video_section = False
    for line in listing.decode("utf-8", errors="replace").splitlines():
        if 'Alternative name "' in line:
            if pending is not None and 'Alternative name "@device_sw_' in line:
                software.add(pending)
            pending = None
            continue
        pending = None
        if "DirectShow video devices" in line:
            legacy_video_section = True
        elif "DirectShow audio devices" in line:
            legacy_video_section = False
        candidate = re.search(r'\]\s+"([^"]+)"\s*\(video\)\s*$', line)
        if candidate is None and legacy_video_section:
            candidate = re.search(r'\]\s+"([^"]+)"\s*$', line)
        if candidate:
            name = candidate[1]
            # DirectShow treats ':' as a device separator inside an input URL.
            if ":" in name or not name.isprintable() or "\ufffd" in name:
                continue
            occurrence = occurrences.get(name, 0)
            occurrences[name] = occurrence + 1
            pending = len(devices)
            devices.append((name, occurrence))
    if not devices:
        raise CameraCaptureError("Windows не показала доступную видеокамеру.")
    return [dev for i, dev in enumerate(devices) if i not in software] or devices


async def _list_cameras(binary):
    async with _child(
        binary,
        "-hide_banner",
        "-nostdin",
        "-list_devices",
        "true",
        "-f",
        "dshow",
        "-i",
        "dummy",
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    ) as lookup:
        _, listing = await lookup.communicate()
    return _video_devices(listing)


async def _read_device(binary, name, occurrence):
    # Exactly one encoded video frame, no audio device, no output file.
    async with _child(
        binary,
        "-hide_banner",
        "-nostdin",
        "-loglevel",
        "error",
        "-f",
        "dshow",
        "-video_device_number",
        str(occurrence),
        "-i",
        f"video={name}",
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
        "-frames:v",
        "1",
        "-vf",
        "scale=w='min(iw,1600)':h='min(ih,1200)':force_original_aspect_ratio=decrease:force_divisible_by=2",
        "-c:v",
        "mjpeg",
        "-q:v",
        "3",
        "-f",
        "image2pipe",
        "pipe:1",
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    ) as camera:
        photo, _ = await camera.communicate()
        if camera.returncode or not photo or len(photo) > PHOTO_LIMIT:
            raise CameraCaptureError(_UNAVAILABLE)
    from PIL import Image

    try:
        with Image.open(io.BytesIO(photo), formats=("JPEG",)) as image:
            if (
                not (1 < image.width <= 1600 and 1 < image.height <= 1200)
                or image.getbbox() is None
            ):
                raise CameraCaptureError(_UNAVAILABLE)
    except (OSError, ValueError) as exc:
        raise CameraCaptureError(_UNAVAILABLE) from exc
    return photo


def _contact_sheet(frames):
    from PIL import Image, ImageDraw, ImageFont, ImageOps

    if not any(raw for _, raw in frames):
        raise CameraCaptureError(_UNAVAILABLE)
    if len(frames) == 1:
        return frames[0][1]
    columns = math.ceil(math.sqrt(len(frames)))
    rows = math.ceil(len(frames) / columns)
    cell_w, cell_h = min(1280, 2560 // columns), min(780, 1920 // rows)
    result = Image.new("RGB", (columns * cell_w, rows * cell_h), "#16191c")
    draw = ImageDraw.Draw(result)
    size = min(36, max(14, cell_w // 28))
    try:
        font = ImageFont.truetype("segoeui.ttf", size)
    except OSError:
        font = ImageFont.load_default(size)
    header = size + 18
    for i, ((name, occurrence), raw) in enumerate(frames):
        x, y = i % columns * cell_w, i // columns * cell_h
        label = name if not occurrence else f"{name} ({occurrence + 1})"
        if raw is None:
            label = "Нет кадра • " + label
        if font.getlength(label) > cell_w - 16:
            label = label[:70]
            while label and font.getlength(label + "…") > cell_w - 16:
                label = label[:-1]
            label += "…"
        draw.text((x + 8, y + 4), label, font=font, fill="white")
        if raw is not None:
            with Image.open(io.BytesIO(raw)) as photo:
                tile = ImageOps.contain(
                    photo, (cell_w, cell_h - header), Image.Resampling.LANCZOS
                )
                result.paste(
                    tile,
                    (
                        x + (cell_w - tile.width) // 2,
                        y + header + (cell_h - header - tile.height) // 2,
                    ),
                )
    output = io.BytesIO()
    result.save(output, "JPEG", quality=88)
    if output.tell() > PHOTO_LIMIT:
        raise CameraCaptureError(_UNAVAILABLE)
    return output.getvalue()


async def _read_cameras(binary, devices):
    frames = []
    # Release each DirectShow graph before opening the next camera on the USB bus.
    for device in devices:
        if not interactive_desktop_available():
            raise CameraCaptureError(_DESKTOP)
        try:
            async with asyncio.timeout(DEVICE_TIMEOUT):
                raw = await _read_device(binary, *device)
        except TimeoutError:
            if len(devices) == 1:
                raise CameraCaptureError(
                    "Камера не успела подготовить снимок. Попробуй ещё раз."
                ) from None
            raw = None
        except CameraCaptureError:
            raw = None
        frames.append((device, raw))
    return _contact_sheet(frames)


async def _while_visible(preview, binary, devices):
    camera = asyncio.create_task(_read_cameras(binary, devices))
    closed = asyncio.create_task(preview.wait())
    try:
        done, _ = await asyncio.wait(
            (camera, closed), return_when=asyncio.FIRST_COMPLETED
        )
        if closed in done:
            raise CameraCaptureError(_CANCELLED if closed.result() == 2 else _PREVIEW)
        return camera.result()
    finally:
        for task in (camera, closed):
            if not task.done():
                task.cancel()
        await asyncio.gather(camera, closed, return_exceptions=True)


async def capture_camera_photo() -> bytes:
    """Return the locally previewed JPEG; external cancellation closes camera and window."""
    ambient = Path(os.getenv("AGATA_HOME") or Path.home() / ".agata-telegram") / "private" / "ambient"
    def restricted():
        return any((ambient / name).exists() for name in ("privacy.stop", "observation.active"))
    if restricted():
        raise CameraCaptureError("Для этого сеанса действует режим приватности или наблюдения с масками.")
    async def watch():
        while not restricted():
            await asyncio.sleep(.15)
    capture = asyncio.create_task(_capture_camera_photo())
    guard = asyncio.create_task(watch())
    try:
        await asyncio.wait((capture, guard), return_when=asyncio.FIRST_COMPLETED)
        if restricted():
            raise CameraCaptureError(_CANCELLED)
        return await capture
    finally:
        capture.cancel()
        guard.cancel()
        await asyncio.gather(capture, guard, return_exceptions=True)


async def _capture_camera_photo() -> bytes:
    if not config.VISION_ENABLED:
        raise CameraCaptureError(
            "Съёмка выключена в настройках Агаты (VISION_ENABLED)."
        )
    if not interactive_desktop_available():
        raise CameraCaptureError(_DESKTOP)
    binary = shutil.which("ffmpeg")
    if not binary:
        raise CameraCaptureError(
            "Для снимка с камеры нужен FFmpeg с поддержкой DirectShow."
        )
    try:
        # Listing reads device metadata only. Refresh it for every request after hot-plug.
        async with asyncio.timeout(_LIST_TIMEOUT):
            devices = await _list_cameras(binary)
        async with (
            asyncio.timeout(24 + DEVICE_TIMEOUT * len(devices)),
            _child(
                sys.executable,
                "-m",
                "vision.camera_preview",
                str(len(devices)),
                cwd=Path(__file__).resolve().parents[1],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            ) as preview,
        ):
            notice = await preview.stdout.readline()
            if notice.rstrip(b"\r\n") != b"OPEN":
                cancelled = not notice and await preview.wait() == 2
                raise CameraCaptureError(_CANCELLED if cancelled else _PREVIEW)
            photo = await _while_visible(preview, binary, devices)
            if not interactive_desktop_available():
                raise CameraCaptureError(_DESKTOP)
            preview.stdin.write(len(photo).to_bytes(4, "big") + photo)
            await preview.stdin.drain()
            accepted = await preview.stdout.readline()
            if accepted.rstrip(b"\r\n") != b"ACCEPT" or await preview.wait() != 0:
                raise CameraCaptureError(_CANCELLED)
            if not interactive_desktop_available():
                raise CameraCaptureError(_DESKTOP)
            return photo
    except TimeoutError:
        raise CameraCaptureError(
            "Камера не успела подготовить снимок. Попробуй ещё раз."
        ) from None
    except (BrokenPipeError, ConnectionResetError):
        raise CameraCaptureError(_CANCELLED) from None
    except (ImportError, OSError):
        raise CameraCaptureError(_UNAVAILABLE) from None
