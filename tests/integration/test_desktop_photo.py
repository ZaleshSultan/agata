"""Verify the one-shot camera-free desktop photo path with synthetic pixels only."""

import ctypes
from ctypes import wintypes
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from PIL import Image

from vision import screen, windows_desktop


def test_one_primary_capture_returns_a_bounded_jpeg():
    fixture = Image.new("RGB", (5000, 80), "teal")
    with (
        patch.object(screen.config, "VISION_ENABLED", True),
        patch.object(
            screen, "interactive_desktop_available", side_effect=[True, True]
        ) as state,
        patch("PIL.ImageGrab.grab", return_value=fixture) as grab,
    ):
        photo = screen.capture_desktop_photo()
    grab.assert_called_once_with(all_screens=False, include_layered_windows=True)
    assert state.call_count == 2
    assert len(photo) <= screen.MAX_PHOTO_BYTES
    with Image.open(BytesIO(photo)) as result:
        assert result.format == "JPEG"
        assert result.width == 4096
        assert result.width / result.height <= 20
        assert result.getpixel((result.width // 2, result.height // 2))[1] > 100


@pytest.mark.parametrize(
    ("enabled", "states", "captures"),
    [
        (False, [], 0),
        (True, [False], 0),
        (True, [True, False], 1),
    ],
)
def test_no_photo_when_disabled_or_desktop_switches(enabled, states, captures):
    with (
        patch.object(screen.config, "VISION_ENABLED", enabled),
        patch.object(screen, "interactive_desktop_available", side_effect=states),
        patch(
            "PIL.ImageGrab.grab", return_value=Image.new("RGB", (16, 12), "teal")
        ) as grab,
        patch.object(screen, "_encode_desktop_photo") as encode,
        pytest.raises(screen.ScreenCaptureError),
    ):
        screen.capture_desktop_photo()
    assert grab.call_count == captures
    encode.assert_not_called()


def test_empty_frame_and_backend_errors_are_not_pictures():
    with (
        patch.object(screen.config, "VISION_ENABLED", True),
        patch.object(screen, "interactive_desktop_available", return_value=True),
        patch(
            "PIL.ImageGrab.grab",
            side_effect=[Image.new("RGB", (8, 8)), OSError("private-path")],
        ),
    ):
        with pytest.raises(screen.ScreenCaptureError, match="пустой кадр"):
            screen.capture_desktop_photo()
        with pytest.raises(screen.ScreenCaptureError, match="Windows") as error:
            screen.capture_desktop_photo()
        assert "private-path" not in str(error.value)


def test_over_budget_photo_is_resized_without_taking_another_screenshot():
    with Image.effect_noise((2800, 140), 90).convert("RGB") as fixture:
        with fixture.copy() as original:
            limit = len(screen._encode_desktop_photo(original)) - 1
        with (
            patch.object(screen.config, "VISION_ENABLED", True),
            patch.object(screen, "interactive_desktop_available", return_value=True),
            patch.object(screen, "MAX_PHOTO_BYTES", limit),
            patch("PIL.ImageGrab.grab", return_value=fixture.copy()) as grab,
        ):
            photo = screen.capture_desktop_photo()
    grab.assert_called_once()
    assert len(photo) <= limit
    with Image.open(BytesIO(photo)) as result:
        assert result.width == 2560


@pytest.mark.parametrize(
    ("session", "connection", "lock", "allowed"),
    [
        (2, 0, 1, True),
        (0, 0, 1, False),
        (1, 4, 1, False),
        (1, 0, 0, False),
        (1, 0, -1, False),
    ],
)
def test_only_active_unlocked_non_service_session_can_capture(
    session, connection, lock, allowed
):
    # ABI layout of the WTSINFOEXW prefix: level, aligned level-one union, then the three state fields.
    raw = (ctypes.c_uint32 * 6)(1, 0, session, connection, lock & 0xFFFFFFFF, 0)

    def query(server, current_session, info_class, buffer, size):
        assert (server, current_session, info_class) == (None, 0xFFFFFFFF, 25)
        ctypes.cast(buffer, ctypes.POINTER(ctypes.c_void_p))[0] = ctypes.addressof(raw)
        ctypes.cast(size, ctypes.POINTER(wintypes.DWORD))[0] = ctypes.sizeof(raw)
        return True

    api = SimpleNamespace(
        WTSQuerySessionInformationW=Mock(side_effect=query), WTSFreeMemory=Mock()
    )
    assert windows_desktop._session_unlocked(api) is allowed
    api.WTSFreeMemory.assert_called_once()
