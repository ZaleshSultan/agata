import time
from types import SimpleNamespace

import pytest

from ambient.ipc import directory
from ambient.return_readiness import room_return_hint
from ambient.runtime import Runtime
from ambient.store import Store


def calibrated_camera():
    return {
        "id": "door",
        "device": 0,
        "device_name": "FaceCam",
        "consent": True,
        "entry_gate": {"line": [[0.2, 0.5], [0.8, 0.5]], "inside": [0.5, 0.8]},
    }


@pytest.fixture
def room(tmp_path):
    presence = SimpleNamespace(
        room_cycle=None,
        room_pending=False,
        entry_wait=None,
        awaiting_empty=False,
        awaiting_room_confirmation=False,
        entry_wait_ready=False,
    )
    return SimpleNamespace(
        armed=False,
        camera=None,
        return_watch_deadline=None,
        privacy_file=tmp_path / "privacy.stop",
        profile={"cameras": [calibrated_camera()], "sensors": {"wifi": True}},
        engine=SimpleNamespace(presence=presence),
    )


def test_booking_while_idle_has_an_actionable_next_step_without_recreating_rule(room):
    hint = room_return_hint(room)
    assert "выключена" in hint and "Я вышел из комнаты" in hint
    assert "/ambient return_watch on" in hint
    room.profile["return_watch_camera"] = "door"
    assert "/ambient return_watch on" not in room_return_hint(room)
    room.privacy_file.with_name("observation.stop").touch()
    assert "остановки" in room_return_hint(room)
    room.privacy_file.touch()
    assert "/ambient unlock" in room_return_hint(room)
    assert not room.armed


def test_sensors_only_disconnected_and_warming_are_distinct(room):
    room.armed = True
    assert "только датчики" in room_return_hint(room)
    room.camera = SimpleNamespace(signals={"door": None})
    assert "первый кадр" in room_return_hint(room)
    room.camera.signals["door"] = False
    assert "потеряла сигнал" in room_return_hint(room)


def test_entry_wait_phase_and_expiry_do_not_reuse_a_completed_trip(room, monkeypatch):
    room.armed = True
    room.camera = SimpleNamespace(signals={"door": True})
    p = room.engine.presence
    p.room_cycle = {"camera": "old_camera", "entered": True}
    assert "выход ещё не отмечен" in room_return_hint(room)
    p.room_pending = True
    p.room_cycle["entered"] = False
    assert "больше не настроена" in room_return_hint(room)
    p.room_pending = False
    p.entry_wait = SimpleNamespace(camera="door")
    p.awaiting_empty = True
    assert "проход освободится" in room_return_hint(room)
    p.awaiting_empty = False
    p.entry_wait_ready = True
    monkeypatch.setattr("ambient.return_readiness.time.monotonic", lambda: 100)
    room.return_watch_deadline = 220
    hint = room_return_hint(room)
    assert "Жду прохода внутрь" in hint and "Я в комнате" in hint and "2 мин" in hint
    p.awaiting_room_confirmation = True
    assert "увидела проход внутрь" in room_return_hint(room)
    room.return_watch_deadline = 99
    assert "закончился" in room_return_hint(room)


@pytest.mark.asyncio
async def test_idle_rule_creation_and_show_report_camera_off(tmp_path):
    store = Store(directory(tmp_path, "101"))
    store.set("profile", {"cameras": [calibrated_camera()]})
    runtime = Runtime(
        tmp_path,
        store,
        "101",
        camera_factory=lambda *_args, **_kwargs: pytest.fail("unexpected capture"),
    )
    try:
        reply = await runtime.handle(
            "create",
            {
                "scope": "room",
                "query": "Тест",
                "_channel": "telegram",
                "_sent_at": int(time.time()),
                "_message_id": 5,
            },
        )
        [rule] = runtime.engine.rules()
        assert rule["status"] == "active" and rule["id"] in reply["text"]
        assert "Я вышел из комнаты" in reply["text"]
        detail = await runtime.handle("show", {"id": rule["id"]})
        assert "выключена" in detail["text"] and "Я вышел из комнаты" in detail["text"]
        assert not runtime.armed
        await runtime.handle("cancel", {"id": rule["id"]})
        detail = await runtime.handle("show", {"id": rule["id"]})
        assert (
            "cancelled" in detail["text"] and "Я вышел из комнаты" not in detail["text"]
        )
    finally:
        await runtime.close()
