"""Synthetic privacy, camera lifecycle and deterministic visual-change checks."""

import asyncio
import time

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from ambient.camera import CameraManager, IndicatorClosed, validate_source
from ambient.vision import (
    Detection,
    DoorState,
    RoomObjects,
    SceneChanges,
    VisionPipeline,
    _gray,
    mask_frame,
)


def fixture_scene():
    return np.full((240, 320, 3), 70, np.uint8)


def changed():
    img = fixture_scene()
    cv2.rectangle(img, (70, 55), (175, 170), (210, 200, 190), -1)
    return img


def types(events):
    return [e.type for e in events]


def test_motion_requires_confirmation_light_exposure_and_shadows():
    cv2.setNumThreads(1)
    scene = SceneChanges()
    baseline = _gray(fixture_scene())
    assert not scene.update(baseline)
    for shift in (25, 25, 24, 25):
        assert set(types(scene.update(baseline + shift))) <= {"vision.lighting_changed"}
    shadow = np.tile(np.linspace(0, 25, 128, dtype=np.uint8), (96, 1))
    assert not scene.update(baseline + shadow)
    assert not scene.update(_gray(changed()))
    assert types(scene.update(_gray(changed()))) == ["vision.motion_detected"]
    assert types(scene.update(_gray(changed()))) == ["vision.scene_changed"]
    assert not scene.update(_gray(changed()))


def test_hidden_zones_are_removed_before_any_analysis():
    a = fixture_scene()
    b = changed()
    zone = [(0, 0, 0.6, 0.8)]
    assert np.array_equal(mask_frame(a, zone), mask_frame(b, zone))


def test_confirmed_objects_occlusion_and_departure():
    tracker = RoomObjects((0, 0, 1, 1))
    empty = _gray(fixture_scene())
    occupied = _gray(changed())
    chair = Detection("chair", (0.22, 0.23, 0.55, 0.70), 0.91)
    person = Detection("person", (0.19, 0.15, 0.62, 0.80), 0.87)
    tracker.update(empty, [])
    assert not tracker.update(occupied, [chair])
    assert types(tracker.update(occupied, [chair])) == ["vision.object_appeared"]
    overlap = [e for _ in range(6) for e in tracker.update(occupied, [person])]
    assert types(overlap) == ["presence.person_detected"]
    assert overlap[0].details["in_entry_zone"] is True
    clear = [e for _ in range(3) for e in tracker.update(empty, [])]
    assert set(types(clear)) == {"vision.object_missing", "presence.person_left"}
    assert next(e.details for e in clear if e.type == "presence.person_left")[
        "room_clear"
    ]


def test_missing_requires_visible_background_and_interior():
    empty = _gray(fixture_scene())
    item = Detection("chair", (0.0, 0.15, 0.21, 0.55), 0.90)
    tracker = RoomObjects()
    sequence = [[], [item], [item], [], [], [], [], []]
    types_seen = [e.type for hits in sequence for e in tracker.update(empty, hits)]
    assert types_seen == ["vision.object_appeared"]
    tracker = RoomObjects()
    item = Detection("chair", (0.20, 0.23, 0.57, 0.71), 0.90)
    for _ in range(3):
        tracker.update(empty, [item])
    assert not any(tracker.update(empty, []) for _ in range(4))


def test_move_stationary_furniture_and_calibrated_door(tmp_path):
    tracker = RoomObjects()
    before = Detection("sofa", (0.1, 0.1, 0.3, 0.4), 0.99)
    after = Detection("sofa", (0.42, 0.12, 0.61, 0.41), 0.92)
    grey = _gray(changed())
    seen = [
        e.type
        for det in [before, before, after, after]
        for e in tracker.update(grey, [det])
    ]
    assert seen == ["vision.object_appeared", "vision.object_moved"]
    a, b = fixture_scene(), fixture_scene()
    a[:, :150] = 220
    b[:120, :] = 220
    for name, image in (("open", a), ("closed", b)):
        cv2.imwrite(str(tmp_path / (name + ".png")), image)
    door = DoorState(
        {
            "roi": [0, 0, 1, 1],
            **{k: str(tmp_path / (k + ".png")) for k in ("open", "closed")},
        }
    )
    actual = [e.type for f in [b, b, b, a, a, a, b, b, b] for e in door.update(f, [])]
    assert actual == ["vision.door_opened", "vision.door_closed"]


SOURCE = {"id": "test", "device": 0, "zone": "test fixture", "consent": True}


def test_config_rejects_unauthorized_capture(monkeypatch):
    for override in (
        {"consent": False},
        {"consent": "false"},
        {"zone": ""},
        {"device": -1},
        {"masks": [[0, 0, 1.5, 1]]},
    ):
        with pytest.raises(ValueError):
            validate_source({**SOURCE, **override})
    rtsp = {k: v for k, v in SOURCE.items() if k != "device"}
    monkeypatch.setenv("AGATA_CAMERA_TEST", "rtsp://alice:private@8.8.8.8/video")
    with pytest.raises(ValueError, match="локальные"):
        validate_source({**rtsp, "rtsp_env": "AGATA_CAMERA_TEST"})
    monkeypatch.setenv("AGATA_CAMERA_TEST", "rtsp://alice:private@192.168.1.20/video")
    validate_source({**rtsp, "rtsp_env": "AGATA_CAMERA_TEST"})


def test_real_opencv_video_decoding_without_private_footage(tmp_path):
    path = str(tmp_path / "fixture.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 4, (320, 240))
    assert writer.isOpened()
    for frame in [fixture_scene()] * 4 + [changed()] * 5:
        writer.write(frame)
    writer.release()
    cap = cv2.VideoCapture(path)
    observed = []
    pipeline = VisionPipeline({})
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            observed.extend(types(pipeline.update(frame)))
    finally:
        cap.release()
    assert observed == ["vision.motion_detected", "vision.scene_changed"]


def test_disconnect_reconnect_privacy_capture_and_photo_gate():
    async def scenario():
        log, reads = [], []
        stopped = asyncio.Event()
        reconnect = asyncio.Event()
        jpeg = cv2.imencode(".jpg", fixture_scene())[1].tobytes()

        class Detector:
            def detect(self, frame):
                return []

        class Feed:
            closed = False

            def __init__(self, source):
                pass

            async def open(self):
                pass

            async def read(self):
                reads.append(time.monotonic())
                if len(reads) == 2:
                    return b""
                if len(reads) >= 4:
                    raise IndicatorClosed
                return jpeg

            async def close(self):
                self.closed = True

        async def emit(kind, *rest):
            log.append(kind)
            if log.count("camera.connected") == 2:
                reconnect.set()

        async def local():
            stopped.set()

        manager = CameraManager(
            {
                "cameras": [SOURCE],
                "photos_enabled": True,
                "vision": {
                    "active_interval": 0.1,
                    "idle_interval": 0.15,
                    "vlm_model": None,
                    "max_cpu_percent": 100,
                },
            },
            emit,
            local,
            frames_factory=Feed,
            detector_factory=Detector,
        )
        assert not manager.active and not reads
        try:
            await manager.start()
            manager._remember(SOURCE, jpeg)
            assert manager.photo("test") is None
            manager._remember({**SOURCE, "photo_consent": True}, jpeg)
            assert manager.photo("test") == jpeg
            await asyncio.wait_for(reconnect.wait(), 4)
            assert manager.photo("test") is None
            await asyncio.wait_for(stopped.wait(), 2)
            assert not manager.active
            total = len(reads)
            await asyncio.sleep(0.2)
            assert len(reads) == total
            assert log[:3] == [
                "camera.connected",
                "camera.disconnected",
                "camera.connected",
            ]
            assert manager.vlm_calls == 0
        finally:
            await manager.stop()

    asyncio.run(scenario())


def test_indicator_fails_closed_for_lock_minimize_or_unavailable_desktop():
    from ambient.camera_worker import indicator_visible

    class Window:
        def state(self):
            return "normal"

        def winfo_viewable(self):
            return True

    win = Window()
    assert indicator_visible(win, lambda: True)
    assert not indicator_visible(win, lambda: False)

    def unavailable():
        raise OSError

    assert not indicator_visible(win, unavailable)
    win.state = lambda: "iconic"
    assert not indicator_visible(win, lambda: True)


def test_local_stop_while_disconnected_also_releases_other_cameras():
    async def scenario():
        disconnected, local_close, stopped = (
            asyncio.Event(),
            asyncio.Event(),
            asyncio.Event(),
        )
        releases = set()

        class Adapter:
            def __init__(self, source):
                self.id = source["id"]

            async def open(self):
                pass

            async def read(self):
                if self.id == "left":
                    return b""
                await asyncio.Event().wait()

            async def close(self):
                releases.add(self.id)

            async def locally_closed(self):
                if self.id == "left":
                    await local_close.wait()
                    return True
                await asyncio.Event().wait()

        async def emit(kind, *args):
            if kind == "camera.disconnected":
                disconnected.set()

        async def shutdown():
            stopped.set()

        cameras = [{**SOURCE, "id": k} for k in ("left", "right")]
        manager = CameraManager(
            {"cameras": cameras},
            emit,
            shutdown,
            detector_factory=object,
            frames_factory=Adapter,
        )
        try:
            await manager.start()
            await asyncio.wait_for(disconnected.wait(), 2)
            assert manager.active and manager.signals == {"left": False, "right": None}
            local_close.set()
            await asyncio.wait_for(stopped.wait(), 0.8)
            assert not manager.active and releases == {"left", "right"}
        finally:
            await manager.stop()

    asyncio.run(scenario())


def test_model_resources_checked_before_dnn_loading(tmp_path):
    from ambient.vision import MobileNetSSD

    (tmp_path / "deploy.prototxt").write_bytes(b"wrong")
    (tmp_path / "mobilenet_iter_73000.caffemodel").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="setup_ambient_detector"):
        MobileNetSSD(tmp_path)


def test_budget_exceeded_cancels_an_outstanding_model_request(monkeypatch):
    from ambient import vision

    async def scenario():
        cancelled = asyncio.Event()

        async def stall(*args):
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        monkeypatch.setattr(vision, "assess_scene", stall)
        manager = CameraManager({}, None)

        async def over_budget():
            return 4200, 1024

        manager._gpu_memory = over_budget
        manager.vram_limit = 4000
        manager.vlm_model = "qwen3-vl:2b"
        manager.threads = 2
        with pytest.raises(ValueError, match="лимит"):
            await manager._bounded_assessment(b"test")
        assert cancelled.is_set()

    asyncio.run(scenario())
