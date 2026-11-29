import asyncio
import time
from types import SimpleNamespace

import pytest

from ambient.calibrate_entry import capture, save
from ambient.entry_gate import EntryGate, Passage, gate_from_poses
from ambient.store import Store
from ambient.vision import Detection, VisionPipeline

GATE = {"line": [[0.25, 0.5], [0.76, 0.5]], "inside": [0.5, 0.8]}
SOURCE = {"id": "room", "device": 0, "zone": "Комната", "consent": True}


def person(x, y):
    return Detection("person", (x - 0.07, y - 0.28, x + 0.07, y), 0.93)


def test_two_pose_gate_bisects_the_path_and_orients_room_side():
    door = (0.35, 0.35, 0.51, 0.95)
    room = (0.56, 0.42, 0.76, 1.0)
    gate = gate_from_poses(door, room)
    near, far = gate.position(door), gate.position(room)
    assert gate.anchor == "center" and gate.side(near) == -1 and gate.side(far) == 1
    assert gate.crosses_segment(near, far)
    assert gate.distance(near) == pytest.approx(-gate.distance(far))
    assert tuple((a + b) / 2 for a, b in zip(gate.start, gate.end)) == pytest.approx(
        tuple((a + b) / 2 for a, b in zip(near, far))
    )
    assert all(0.014 < c < 0.986 for point in (gate.start, gate.end) for c in point)
    assert gate_from_poses(room, door).side(far) == -1
    assert EntryGate.parse(gate.value()) == gate


def test_two_pose_gate_selects_visible_feet_for_depth_and_accepts_short_center_travel():
    assert gate_from_poses((0.4, 0.2, 0.6, 0.6), (0.4, 0.1, 0.6, 0.85)).anchor == "feet"
    assert (
        gate_from_poses((0.30, 0.4, 0.50, 1), (0.391, 0.4, 0.591, 1)).anchor == "center"
    )


@pytest.mark.parametrize(
    "second", [(0.31, 0.2, 0.5, 0.8), (0.4, 0.1, 0.3, 0.9), (0, 0, 1, float("nan"))]
)
def test_two_pose_gate_rejects_indistinguishable_and_invalid_boxes(second):
    with pytest.raises(ValueError):
        gate_from_poses((0.3, 0.2, 0.5, 0.8), second)


def test_entry_requires_a_continuous_single_person_crossing_in_both_directions():
    rect = EntryGate.parse(GATE)
    observer = Passage(rect)
    positions = [0.32, 0.35, 0.44, 0.50, 0.56, 0.62, 0.65, 0.57, 0.50, 0.43, 0.37, 0.34]
    assert [e for y in positions if (e := observer.update([person(0.5, y)]))] == [
        "in",
        "out",
    ]
    assert rect.value() == GATE


@pytest.mark.parametrize(
    "value",
    [
        {"line": [[0.5, 0.5], [0.51, 0.51]], "inside": [0.9, 0.65]},
        {"line": GATE["line"], "inside": [0.5, 0.5]},
        {"line": GATE["line"], "inside": [float("nan"), 0.8]},
    ],
)
def test_rejects_invalid_threshold(value):
    with pytest.raises(ValueError):
        EntryGate.parse(value)


@pytest.mark.parametrize(
    "sequence",
    [
        [[person(0.5, y)] for y in [0.56, 0.56, 0.55, 0.6, 0.54]],
        [[person(0.88, y)] for y in [0.35, 0.35, 0.47, 0.55, 0.62]],
        [[person(0.5, y)] for y in [0.35, 0.35, 0.49, 0.51, 0.49, 0.51, 0.47]],
        [
            [person(0.5, 0.36)],
            [person(0.5, 0.38)],
            [],
            [person(0.5, 0.56)],
            [person(0.5, 0.57)],
        ],
        [
            [person(0.5, 0.36)],
            [person(0.5, 0.38)],
            [person(0.48, 0.46), person(0.52, 0.55)],
            [person(0.5, 0.56)],
            [person(0.5, 0.6)],
        ],
        [
            [person(0.5, 0.31)],
            [person(0.5, 0.32)],
            [person(0.5, 0.83)],
            [person(0.5, 0.84)],
        ],
    ],
)
def test_edges_jitter_occlusion_ambiguity_and_jump_do_not_cross(sequence):
    tracker = Passage(EntryGate.parse(GATE))
    assert not any(tracker.update(boxes) for boxes in sequence)


def test_pipeline_reports_real_direction_and_volatile_occupancy(monkeypatch):
    import numpy as np

    from ambient import vision

    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    clock = [100.0]
    monkeypatch.setattr(vision.time, "monotonic", lambda: clock[0])
    pipe = VisionPipeline({**SOURCE, "entry_gate": GATE})
    detector = SimpleNamespace(detect=lambda _: [person(0.5, location[0])])
    location = [0.36]
    events = []
    for y in [0.32, 0.35, 0.43, 0.5, 0.56, 0.62, 0.62]:
        location[0] = y
        events.extend(pipe.update(frame, detector))
        clock[0] += 0.2
    assert [e.details for e in events if e.type == "presence.entry_crossed"] == [
        {"direction": "in", "person_detected": True, "confident_single_person": True}
    ]
    assert [e.details for e in events if e.type == "presence.camera_occupancy"] == [
        {"count": 1}
    ]
    clock[0] += 8.1
    assert [e.type for e in pipe.update(frame, detector)] == [
        "presence.camera_occupancy"
    ]


def make_runtime(path):
    store = Store(path)
    profile = {"cameras": [dict(SOURCE)], "sensors": {"windows_session": True}}
    store.set("profile", profile)
    return SimpleNamespace(
        store=store,
        profile=profile,
        toggle_lock=asyncio.Lock(),
        armed=False,
        privacy_file=path / "privacy.stop",
        legacy_guard=path / "observation.active",
    )


class Feed:
    def __init__(self, source):
        self.closed = False

    async def open(self):
        pass

    async def read(self):
        return b"synthetic masked JPEG bytes"

    async def close(self):
        self.closed = True


def request():
    return {"request_id": "1" * 32, "camera": "room", "_sent_at": time.time()}


def test_calibration_challenge_preserves_new_sensor_settings_and_discards_frame(
    tmp_path,
):
    async def run():
        rt = make_runtime(tmp_path)
        ready = await capture(rt, request(), feed_factory=Feed)
        assert ready["image"] and not rt.legacy_guard.exists()
        fresh = rt.store.get("profile")
        fresh["sensors"]["door"] = True
        rt.store.set("profile", fresh)
        data = {"camera": "room", "challenge": ready["challenge"], "entry_gate": GATE}
        assert (await save(rt, data))["ok"]
        assert rt.store.get("profile") == {
            "cameras": [{**SOURCE, "entry_gate": GATE}],
            "sensors": {"windows_session": True, "door": True},
        }
        assert "error" in await save(rt, data)

    asyncio.run(run())


def test_in_flight_calibration_revocation_releases_camera(tmp_path):
    async def run():
        rt = make_runtime(tmp_path)
        opening = asyncio.Event()
        release = asyncio.Event()

        class Slow(Feed):
            async def open(self):
                opening.set()
                await asyncio.Event().wait()

            async def close(self):
                release.set()

        pending = asyncio.create_task(capture(rt, request(), feed_factory=Slow))
        await opening.wait()
        rt.privacy_file.touch()
        assert "error" in await asyncio.wait_for(pending, 0.5)
        assert release.is_set() and not rt.legacy_guard.exists()
        assert "error" in await capture(rt, request(), feed_factory=Feed)

    asyncio.run(run())


def test_cancel_owns_only_its_snapshot_and_stale_geometry_rejected(tmp_path):
    async def run():
        rt = make_runtime(tmp_path)
        args = request()
        ready = await capture(rt, args, feed_factory=Feed)
        data = {"camera": "room", "challenge": ready["challenge"], "entry_gate": GATE}
        await capture(rt, {**args, "cancel": True})
        assert "error" in await save(rt, data)
        ready = await capture(rt, request(), feed_factory=Feed)
        changed = rt.store.get("profile")
        changed["cameras"][0]["masks"] = [[0.0, 0.0, 0.25, 0.25]]
        rt.store.set("profile", changed)
        assert "error" in await save(rt, {**data, "challenge": ready["challenge"]})

    asyncio.run(run())


def test_selected_camera_is_committed_only_with_its_own_calibration(
    tmp_path, monkeypatch
):
    from ambient import calibrate_entry
    from ambient.camera_devices import resolve_device

    target = {"device": 1, "device_uid": "a" * 64, "name": "Second camera"}
    monkeypatch.setattr(calibrate_entry, "physical_devices", lambda: [target])

    async def run():
        rt = make_runtime(tmp_path)
        rt.profile["cameras"][0].update(photo_consent=True, entry_zone=[0, 0, 1, 1])
        rt.store.set("profile", rt.profile)
        requested = {**request(), **target, "allow_capture": True}
        before = rt.store.get("profile")
        assert "error" in await capture(
            rt, {**requested, "allow_capture": False}, feed_factory=Feed
        )
        ready = await capture(rt, requested, feed_factory=Feed)
        assert ready.get("image") and rt.store.get("profile") == before
        await save(
            rt, {"camera": "room", "challenge": ready["challenge"], "entry_gate": GATE}
        )
        updated = rt.store.get("profile")["cameras"][0]
        assert updated["device"] == 1 and updated["device_uid"] == target["device_uid"]
        assert not updated["photo_consent"] and "entry_zone" not in updated
        assert resolve_device(updated, [{**target, "device": 0}])["device"] == 0
        with pytest.raises(ValueError):
            resolve_device(updated, [])

    asyncio.run(run())


def test_device_inventory_preserves_indexes_including_skipped_virtual_cameras():
    from ambient.camera_devices import parse_inventory

    sample = b"""[dshow] DirectShow video devices (some may be both video and audio devices)
[dshow] "Virtual input"
[dshow] Alternative name "@device_sw_X"
[dshow] "USB camera"
[dshow] Alternative name "@device_pnp_Y"
[dshow] DirectShow audio devices
[dshow] "Microphone"
[dshow] Alternative name "@device_cm_Z"
"""
    inventory = parse_inventory(sample)
    assert len(inventory) == 1 and inventory[0]["device"] == 1
    assert (
        inventory[0]["name"] == "USB camera" and len(inventory[0]["device_uid"]) == 64
    )


def test_following_threshold_then_leaving_beyond_endpoint_does_not_cross():
    tracker = Passage(EntryGate.parse(GATE))
    path = [
        (0.5, 0.38),
        (0.5, 0.4),
        (0.5, 0.5),
        (0.65, 0.5),
        (0.82, 0.5),
        (0.84, 0.56),
        (0.84, 0.60),
    ]
    assert not any(tracker.update([person(x, y)]) for x, y in path)


def test_center_mode_tracks_a_real_trajectory_even_when_feet_are_clipped():
    geometry = {
        "line": [[0.5, 0.22], [0.5, 0.9]],
        "inside": [0.75, 0.5],
        "anchor": "center",
    }
    torso = Passage(EntryGate.parse(geometry))
    feet = Passage(EntryGate.parse({**geometry, "anchor": "feet"}))
    outputs = []
    for x in [0.30, 0.31, 0.4, 0.48, 0.52, 0.58, 0.59]:
        boxes = [Detection("person", (x - 0.07, 0.10, x + 0.07, 1.0), 0.9)]
        assert feet.update(boxes) is None
        outputs.append(torso.update(boxes))
    assert outputs.count("in") == 1
    assert torso.summary()["in"] == 1 and feet.summary()["feet_clipped_samples"] == 7
    assert torso.gate.value() == geometry


def test_short_empty_sample_preserves_approach_but_must_not_bridge_threshold():
    def exercise(after_gap):
        now = [0.0]
        track = Passage(EntryGate.parse(GATE), clock=lambda: now[0])
        outcomes = []
        for y in [0.32, 0.35, None, *after_gap]:
            outcomes.append(track.update([] if y is None else [person(0.50, y)]))
            now[0] += 0.21
        return outcomes, track

    outcomes, tracker = exercise([0.40, 0.48, 0.54, 0.57, 0.62])
    assert outcomes.count("in") == 1 and tracker.summary()["track_breaks"] == 0
    outcomes, tracker = exercise([0.56, 0.60, 0.61])
    assert outcomes.count("in") == 0 and tracker.summary()["track_breaks"] == 1


def test_diagnostics_never_include_points_or_history():
    from ambient.camera import CameraManager

    tracker = Passage(EntryGate.parse(GATE))
    tracker.update([person(0.52, 0.61)])
    manager = CameraManager({}, None)
    manager._gate_metrics["room"] = tracker.summary()
    metrics = manager.gate_diagnostics["room"]
    assert metrics["count"] == 1 and metrics["anchor"] == "inside"
    assert "last_seen_s" in metrics and "last_sample_s" in metrics
    assert not any(
        k.startswith("_") or k in {"position", "point", "box"} for k in metrics
    )


def test_feedback_waits_for_a_detector_measurement_and_reports_real_samples_only():
    import cv2
    import numpy as np

    from ambient.camera import CameraManager

    async def scenario():
        sample_jpeg = cv2.imencode(".jpg", np.zeros((64, 80, 3), dtype=np.uint8))[
            1
        ].tobytes()
        heights = iter([0.33, 0.35, 0.45, 0.55, 0.59])
        detector = SimpleNamespace(detect=lambda _: [person(0.5, next(heights, 0.62))])
        sent = []
        crossed = asyncio.Event()

        class Feed:
            def __init__(self, source):
                assert source["entry_feedback"] is True

            async def open(self):
                pass

            async def read(self):
                return sample_jpeg

            async def feedback(self, metrics, point):
                sent.append((metrics, point))

            async def close(self):
                pass

        async def emit(kind, *_):
            if kind == "presence.entry_crossed":
                crossed.set()

        source = {**SOURCE, "entry_gate": GATE, "entry_feedback": True}
        manager = CameraManager(
            {"cameras": [source], "vision": {"entry_interval": 0.1, "vlm_model": None}},
            emit,
            frames_factory=Feed,
            detector_factory=lambda: detector,
        )
        # The start check succeeds, then the first captured image exceeds the budget.
        budgets = iter([True, False])
        manager._budget_ok = lambda: next(budgets, True)
        try:
            await manager.start()
            await asyncio.wait_for(crossed.wait(), 4)
            metrics = manager.gate_diagnostics["room"]
            assert metrics["in"] == 1 and metrics["skipped_budget"] == 1
            assert len(sent) == metrics["detector_samples"] == metrics["frames"] - 1
            assert all(item["count"] == 1 and point is not None for item, point in sent)
        finally:
            await manager.stop()
        assert manager.gate_diagnostics == {}

    asyncio.run(scenario())
