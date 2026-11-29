import json
from io import BytesIO

import pytest

from ambient.camera_worker import _read_feedback


def packet(value):
    payload = json.dumps(value).encode()
    return BytesIO(len(payload).to_bytes(4, "big") + payload)


def test_overlay_reads_one_bounded_measurement_and_preserves_next_request():
    value = {"point": [0.2, 0.7], "hz": 3.2, "count": 1, "anchor": "inside"}
    stream = BytesIO(packet(value).getvalue() + b"F")
    assert _read_feedback(stream) == ([0.2, 0.7], "в комнате", 3.2, 1)
    assert stream.read() == b"F"


def test_overlay_never_displays_untrusted_text_or_out_of_frame_anchor():
    value = {"point": None, "hz": 0, "count": 0, "anchor": "untrusted"}
    assert _read_feedback(packet(value))[1] == "ожидание оценки"
    for invalid in ({"point": [9, 0.5]}, {"count": -2}, {"hz": float("nan")}):
        with pytest.raises(ValueError):
            _read_feedback(packet({**value, **invalid}))
    with pytest.raises(ValueError):
        _read_feedback(BytesIO((1025).to_bytes(4, "big")))
