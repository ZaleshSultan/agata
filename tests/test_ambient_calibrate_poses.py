import asyncio
import base64
import io
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from ambient.calibrate_poses import detect_pose, run_guided
from ambient.vision import Detection


def test_uses_latest_lease_and_saves_only_geometry():
    requests = []
    boxes = iter(
        [
            None,
            (0.2, 0.2, 0.4, 0.85),
            (0.21, 0.2, 0.4, 0.86),
            (0.52, 0.1, 0.72, 0.89),
            (0.525, 0.1, 0.73, 0.9),
        ]
    )

    async def call(op, args):
        requests.append((op, args))
        if op == "set_entry_gate":
            return {"ok": True}
        return {"image": "masked-fixture", "challenge": str(len(requests)).zfill(32)}

    gate = asyncio.run(
        run_guided(
            {"camera": "room", "device_uid": "bound"},
            call,
            lambda _: next(boxes),
            AsyncMock(),
            lambda: None,
            settle=0,
            sample_gap=0,
        )
    )
    shots = [args for op, args in requests if op == "calibration_frame"]
    assert len(shots) == 5 and all(a["device_uid"] == "bound" for a in shots)
    assert len({s["request_id"] for s in shots}) == 5
    assert requests[-1] == (
        "set_entry_gate",
        {"camera": "room", "entry_gate": gate.value(), "challenge": "5".zfill(32)},
    )


def test_cancel_on_stale_source_or_missing_consistent_person():
    ops = []

    def change_source():
        if ops:
            raise ValueError("source changed")

    async def call(op, args):
        ops.append((op, args))
        return {"image": "masked", "challenge": str(len(ops)).zfill(32)}

    for guard, error in (
        (change_source, "source changed"),
        (lambda: None, "неподвижную"),
    ):
        ops.clear()
        with pytest.raises(ValueError, match=error):
            asyncio.run(
                run_guided(
                    {"camera": "room"},
                    call,
                    lambda _: None,
                    AsyncMock(),
                    guard,
                    settle=0,
                    sample_gap=0,
                )
            )
        assert ops[-1][1].get("cancel") and all(op != "set_entry_gate" for op, _ in ops)


def test_jpeg_is_masked_before_local_detection_and_two_people_are_ambiguous():
    stream = io.BytesIO()
    Image.new("RGB", (64, 48), "white").save(stream, "JPEG")
    jpeg = base64.b64encode(stream.getvalue()).decode()

    class Detector:
        def detect(self, image):
            assert not image[:12, :16].any()
            return [Detection("person", (0.2, 0.2, 0.4, 0.8), 0.9)] * 2

    assert detect_pose(jpeg, Detector(), [[0, 0, 0.5, 0.5]]) is None
