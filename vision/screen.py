"""Screen capture only; vision inference belongs to a provider implementation."""

from __future__ import annotations

import io

import config
from vision.windows_desktop import interactive_desktop_available


class ScreenCaptureError(RuntimeError):
    """A user-facing, provider-independent capture failure."""


MAX_PHOTO_BYTES = 8 * 1024 * 1024
_DESKTOP_UNAVAILABLE = "Не вижу активного рабочего стола. Разблокируй компьютер и открой Агату в своём сеансе Windows."


def capture_screen() -> bytes:
    """Capture all visible screens as PNG bytes suitable for a vision provider."""
    if not config.VISION_ENABLED:
        raise ScreenCaptureError("Vision is disabled by VISION_ENABLED.")
    try:
        from PIL import ImageGrab

        image = ImageGrab.grab(all_screens=True)
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return buffer.getvalue()
    except ImportError as exc:
        raise ScreenCaptureError(
            "Pillow is not installed. Run: pip install -r requirements.txt"
        ) from exc
    except Exception as exc:
        raise ScreenCaptureError(f"Screen capture failed: {exc}") from exc


def _encode_desktop_photo(image):
    from PIL import Image, ImageOps

    if min(image.size) <= 1 or image.getbbox() is None:
        raise ScreenCaptureError(
            "Windows вернула пустой кадр. Проверь, что экран включён и компьютер разблокирован."
        )
    # Resize the same captured frame if necessary. Padding preserves extreme aspect ratios without cropping.
    for edge in (4096, 2560, 1600):
        image.thumbnail((edge, edge), Image.Resampling.LANCZOS)
        width, height = image.size
        size = (max(width, (height + 19) // 20), max(height, (width + 19) // 20))
        frame = ImageOps.pad(image, size) if size != image.size else image
        try:
            with io.BytesIO() as output:
                frame.save(output, format="JPEG", quality=88, subsampling=0)
                if output.tell() <= MAX_PHOTO_BYTES:
                    return output.getvalue()
        finally:
            if frame is not image:
                frame.close()
    raise ScreenCaptureError("Снимок слишком большой для отправки фотографией.")


def capture_desktop_photo() -> bytes:
    """Capture one JPEG from this user's primary Windows monitor, entirely in memory."""
    if not config.VISION_ENABLED:
        raise ScreenCaptureError(
            "Захват экрана выключен в настройках Агаты (VISION_ENABLED)."
        )
    try:
        from PIL import ImageGrab

        if not interactive_desktop_available():
            raise ScreenCaptureError(_DESKTOP_UNAVAILABLE)
        with ImageGrab.grab(
            all_screens=False, include_layered_windows=True
        ) as captured:
            if not interactive_desktop_available():
                raise ScreenCaptureError(_DESKTOP_UNAVAILABLE)
            with captured.convert("RGB") as rgb:
                return _encode_desktop_photo(rgb)
    except ScreenCaptureError:
        raise
    except ImportError:
        raise ScreenCaptureError(
            "Для снимка экрана на компьютере Агаты нужен Pillow."
        ) from None
    except (OSError, RuntimeError, ValueError, MemoryError):
        raise ScreenCaptureError(
            "Windows не дала прочитать экран. Проверь, что компьютер разблокирован."
        ) from None
