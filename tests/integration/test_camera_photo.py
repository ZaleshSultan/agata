"""Exercise the Windows camera protocol using fake child programs and generated pixels."""

import asyncio
import io
import queue
import sys
from collections import deque
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from PIL import Image

from vision import camera, camera_preview

_LISTING = (
    '[dshow @ 000] "Synthetic Camera" (video)\n[dshow @ 000] "Synthetic Audio" (audio)'
)
_PREVIEW = """
import sys
sys.stdout.buffer.write(b'OPEN\\n')
sys.stdout.buffer.flush()
size = int.from_bytes(sys.stdin.buffer.read(4), 'big')
photo = sys.stdin.buffer.read(size)
assert size > 0 and photo.startswith(b'\\xff\\xd8')
sys.stdout.buffer.write(b'ACCEPT\\n')
sys.stdout.buffer.flush()
"""
_FRAME = """
import sys
from PIL import Image
Image.new('RGB', (64, 48), 'green').save(sys.stdout.buffer, 'JPEG')
"""


class CameraRig:
    def __init__(self):
        self.spawn = camera._child
        self.preview = _PREVIEW
        self.capture = _FRAME
        self.listing = _LISTING
        self.extra_cameras = {}
        self.processes = {}
        self.arguments = {}
        self.opened = asyncio.Event()

    @asynccontextmanager
    async def child(self, executable, *args, **options):
        if args[:2] == ("-m", "vision.camera_preview"):
            role, script = "preview", self.preview
        elif "-list_devices" in args:
            role, script = "list", f"import sys; sys.stderr.write({self.listing!r})"
        else:
            role, script = "camera", self.capture
            name = args[args.index("-i") + 1]
            if name in self.extra_cameras:
                role, script = name, self.extra_cameras[name]
        assert role not in self.processes
        self.arguments[role] = args
        # Always replace *both* the camera binary and the graphical program.
        async with self.spawn(sys.executable, "-u", "-c", script, **options) as process:
            self.processes[role] = process
            if role == "camera":
                self.opened.set()
            yield process


@pytest.fixture
def rig(monkeypatch, tmp_path):
    rig = CameraRig()
    # Capture checks this directory throughout the request, including during timeout.
    monkeypatch.setenv("AGATA_HOME", str(tmp_path))
    monkeypatch.setattr(camera, "_child", rig.child)
    monkeypatch.setattr(camera, "interactive_desktop_available", lambda: True)
    monkeypatch.setattr(camera.config, "VISION_ENABLED", True)
    monkeypatch.setattr(camera.shutil, "which", lambda _: "synthetic-ffmpeg")
    return rig


def test_current_and_legacy_dshow_lists_only_select_video_devices():
    assert camera._video_devices(_LISTING.encode()) == [("Synthetic Camera", 0)]
    legacy = b'''[dshow @ 1] DirectShow video devices (some may be both video and audio devices)
[dshow @ 1]  "Synthetic Webcam"
[dshow @ 1]     Alternative name "@device_pnp_example"
[dshow @ 1]  "Other Camera"
[dshow @ 1]  "Synthetic Webcam"
[dshow @ 1]  "Software Camera"
[dshow @ 1]     Alternative name "@device_sw_example"
[dshow @ 1] DirectShow audio devices
[dshow @ 1]  "Microphone"'''
    assert camera._video_devices(legacy) == [
        ("Synthetic Webcam", 0),
        ("Other Camera", 0),
        ("Synthetic Webcam", 1),
    ]
    virtual_only = (
        b'[dshow @ 1] "Virtual" (video)\n[dshow @ 1] Alternative name "@device_sw_id"'
    )
    assert camera._video_devices(virtual_only) == [("Virtual", 0)]
    for listing in (
        b'[dshow @ 1] "Microphone" (audio)',
        b'[dshow @ 1] "x:audio=m" (video)',
    ):
        with pytest.raises(camera.CameraCaptureError):
            camera._video_devices(listing)


@pytest.mark.asyncio
async def test_one_frame_only_and_previewed_bytes_are_returned(rig):
    photo = await camera.capture_camera_photo()
    with Image.open(io.BytesIO(photo)) as image:
        assert image.format == "JPEG" and image.size == (64, 48)
    args = rig.arguments["camera"]
    assert args[args.index("-i") + 1] == "video=Synthetic Camera"
    assert args[args.index("-frames:v") + 1] == "1"
    assert "-an" in args and not any("audio=" in arg for arg in args)
    assert args[-1] == "pipe:1"
    assert all(p.returncode is not None for p in rig.processes.values())


@pytest.mark.asyncio
@pytest.mark.parametrize("other", ["blue", "failed", "stalled"])
async def test_hotplug_includes_both_views_or_marks_an_unavailable_camera(
    rig, monkeypatch, other
):
    await camera.capture_camera_photo()
    rig.processes.clear()
    rig.listing += '\n[dshow @ 0] "External" (video)'
    rig.extra_cameras["video=External"] = {
        "blue": _FRAME.replace("green", "blue"),
        "failed": "raise SystemExit(1)",
        "stalled": "import time; time.sleep(15)",
    }[other]
    if other == "stalled":
        monkeypatch.setattr(camera, "DEVICE_TIMEOUT", 1.5)
    contact = await camera.capture_camera_photo()
    assert rig.arguments["preview"][-1] == "2"
    assert rig.arguments["video=External"][-1] == "pipe:1"
    assert all(p.returncode is not None for p in rig.processes.values())
    with Image.open(io.BytesIO(contact)) as sheet:
        left = sheet.getpixel((sheet.width // 4, sheet.height // 2))
        right = sheet.getpixel((3 * sheet.width // 4, sheet.height // 2))
        assert left[1] > 100 and left[0] < 10
        if other == "blue":
            assert right[2] > 245 and right[0] < 10
        else:
            assert max(right) < 40
        for start in (0, sheet.width // 2):
            # Both device tiles carry a visible heading, including the failed device.
            assert (
                sheet.crop((start, 0, start + sheet.width // 2, 50)).getextrema()[0][1]
                > 200
            )


@pytest.mark.asyncio
async def test_can_cancel_before_device_open_and_after_preview(rig):
    rig.preview = "raise SystemExit(2)"
    with pytest.raises(camera.CameraCaptureError, match="отменён"):
        await camera.capture_camera_photo()
    assert set(rig.processes) == {"list", "preview"}
    rig.processes.clear()
    rig.preview = _PREVIEW.replace(
        "sys.stdout.buffer.write(b'ACCEPT\\n')", "raise SystemExit(2)"
    )
    with pytest.raises(camera.CameraCaptureError, match="отменён"):
        await camera.capture_camera_photo()
    assert all(p.returncode is not None for p in rig.processes.values())


@pytest.mark.asyncio
async def test_telegram_cancel_or_local_cancel_releases_a_stalled_camera(rig):
    rig.capture = "import time; time.sleep(15)"
    task = asyncio.create_task(camera.capture_camera_photo())
    await asyncio.wait_for(rig.opened.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert all(p.returncode is not None for p in rig.processes.values())
    rig.processes.clear()
    rig.opened.clear()
    rig.preview = "import sys; print('OPEN', flush=True); sys.stdin.buffer.read(1); raise SystemExit(2)"
    task = asyncio.create_task(camera.capture_camera_photo())
    await asyncio.wait_for(rig.opened.wait(), timeout=5)
    control = rig.processes["preview"].stdin
    control.write(b"x")
    await control.drain()
    with pytest.raises(camera.CameraCaptureError, match="отменён"):
        await task
    assert all(p.returncode is not None for p in rig.processes.values())


@pytest.mark.asyncio
async def test_timeout_driver_failure_and_locked_session_return_no_photo(
    rig, monkeypatch
):
    rig.capture = "raise SystemExit(1)"
    with pytest.raises(camera.CameraCaptureError, match="не дала кадр"):
        await camera.capture_camera_photo()
    assert all(p.returncode is not None for p in rig.processes.values())
    rig.processes.clear()
    rig.capture = "import time; time.sleep(15)"
    monkeypatch.setattr(camera, "DEVICE_TIMEOUT", 0.8)
    with pytest.raises(camera.CameraCaptureError, match="не успела"):
        await camera.capture_camera_photo()
    assert all(p.returncode is not None for p in rig.processes.values())
    rig.processes.clear()
    with (
        patch.object(camera, "interactive_desktop_available", return_value=False),
        pytest.raises(camera.CameraCaptureError, match="разблокируй"),
    ):
        await camera.capture_camera_photo()
    assert not rig.processes


@pytest.mark.parametrize("hide", ["never", "before_camera", "after_frame"])
def test_notice_before_open_and_cancellable_preview_before_accept(monkeypatch, hide):
    tk = pytest.importorskip("tkinter")
    ttk = pytest.importorskip("tkinter.ttk")
    image_tk = pytest.importorskip("PIL.ImageTk")
    root = Mock()
    root.winfo_screenwidth.return_value, root.winfo_screenheight.return_value = (
        1024,
        768,
    )
    root.state.return_value = "normal"
    events, pending, inbox = [], deque(), queue.SimpleQueue()
    seconds = 0
    stopped = False
    photo = io.BytesIO()
    Image.new("RGB", (16, 12), "navy").save(photo, "JPEG")

    def signal(message):
        events.append((message.strip(), seconds))
        if message == b"OPEN\n":
            inbox.put(photo.getvalue())

    def mainloop():
        nonlocal seconds
        while not stopped and seconds < 30:
            delay, callback = pending.popleft()
            seconds += delay / 1000
            callback()
        assert stopped

    def finish():
        nonlocal stopped
        stopped = True

    def viewable():
        if hide == "before_camera" and seconds > 2:
            return False
        return not (
            hide == "after_frame" and any(name == b"rendered" for name, _ in events)
        )

    root.destroy.side_effect = finish
    root.winfo_viewable.side_effect = viewable
    root.after.side_effect = lambda delay, cb: pending.append((delay, cb))
    root.mainloop.side_effect = mainloop
    monkeypatch.setattr(tk, "Tk", Mock(return_value=root))
    for widget in ("Frame", "Label", "Button"):
        monkeypatch.setattr(ttk, widget, Mock())
    monkeypatch.setattr(
        image_tk,
        "PhotoImage",
        lambda *a, **k: events.append((b"rendered", seconds)) or object(),
    )
    monkeypatch.setattr(camera_preview, "interactive_desktop_available", lambda: True)
    monkeypatch.setattr(
        camera_preview, "time", SimpleNamespace(monotonic=lambda: seconds)
    )
    monkeypatch.setattr(camera_preview, "threading", SimpleNamespace(Thread=Mock()))
    monkeypatch.setattr(
        camera_preview,
        "queue",
        SimpleNamespace(SimpleQueue=lambda: inbox, Empty=queue.Empty),
    )
    stream = Mock()
    stream.write.side_effect = signal
    monkeypatch.setattr(
        camera_preview, "sys", SimpleNamespace(stdout=SimpleNamespace(buffer=stream))
    )
    result = camera_preview.main()
    if hide == "never":
        assert result == 0
        assert [name for name, _ in events] == [b"OPEN", b"rendered", b"ACCEPT"]
        assert events[0][1] >= camera_preview._NOTICE_SECONDS
        assert events[-1][1] - events[1][1] >= camera_preview._PREVIEW_SECONDS
    else:
        assert result == 2
        assert b"ACCEPT" not in dict(events)
        assert (b"OPEN" in dict(events)) == (hide == "after_frame")
