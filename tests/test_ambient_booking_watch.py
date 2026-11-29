"""Booking from outside with a cold observer; only local device adapters are simulated."""

import asyncio
import os
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from ambient.ipc import Server, directory
from ambient.runtime import Runtime
from ambient.store import Store
from telegram_agata.entry import create_handler

OWNER = 101
REQUEST = (
    "Когда я приду в комнату, включи лбист 7 сезон 2 серия "
    "https://yupikex.com/serial/ledi-bag-i-kot-nuar"
)


@pytest.fixture
def booking(tmp_path, monkeypatch):
    monkeypatch.setenv("AGATA_HOME", str(tmp_path))
    monkeypatch.setenv("TELEGRAM_OWNER_USER_ID", str(OWNER))
    monkeypatch.setenv("TELEGRAM_ASSISTANT_ACCOUNT_ID", "202")
    monkeypatch.setattr(
        "vision.windows_desktop.interactive_desktop_available", lambda: True
    )
    monkeypatch.setattr(
        "telegram_agata.entry.App.converse", lambda *args: pytest.fail("cloud call")
    )
    clock = [int(time.time()) - 16 + 0.25]
    store = Store(directory(tmp_path, OWNER), clock=lambda: clock[0])
    store.set(
        "profile",
        {
            "cameras": [
                {"id": "other", "consent": True, "device": 0, "zone": "Another room"},
                {
                    "id": "room",
                    "consent": True,
                    "device": 1,
                    "device_uid": "1" * 64,
                    "device_name": "Fixture FaceCam",
                    "zone": "Door",
                    "entry_gate": {
                        "line": [[0.2, 0.5], [0.8, 0.5]],
                        "inside": [0.5, 0.8],
                    },
                },
            ],
            "sensors": {"wifi": {"ip": "192.168.0.14", "mac": "02:00:00:00:00:01"}},
            "return_watch_camera": "room",
            "photos_enabled": True,
        },
    )
    launched, actions = [], []

    class Camera:
        def __init__(self, config, *_args, **_kwargs):
            launched.append(config)
            self.signals = {c["id"]: True for c in config["cameras"]}

        async def start(self):
            pass

        async def stop(self):
            self.signals.clear()

    class Actions:
        def __init__(self, *, stop_observation, **_kw):
            self.stop = stop_observation

        def execute(self, action):
            actions.append(action["type"])
            if action["type"] == "stop_observation":
                self.stop()
            return {"ok": True, "detail": "verified", "position_seconds": 1.25}

    @asynccontextmanager
    async def session():
        app = Runtime(
            tmp_path, store, OWNER, camera_factory=Camera, actions_factory=Actions
        )
        handler = create_handler()

        async def send(text, **fields):
            clock[0] += 1
            return await handler(
                {
                    "chat_id": OWNER,
                    "messages": [
                        {
                            "id": int(clock[0]),
                            "text": text,
                            "sent_at": int(clock[0]),
                            "owner_typed": True,
                            **fields,
                        }
                    ],
                }
            )

        async def camera(kind, details, *, after=1):
            clock[0] += after
            await app.camera_event(kind, "room", 0.96, "Синтетическая камера.", details)
            await asyncio.gather(*list(app.pending_events))

        try:
            async with Server(store, app.handle):
                yield SimpleNamespace(app=app, send=send, camera=camera)
        finally:
            await app.close()

    return SimpleNamespace(
        session=session, store=store, launched=launched, actions=actions
    )


@pytest.mark.asyncio
async def test_booking_outside_waits_for_fresh_evidence(booking):
    async with booking.session() as rig:
        await rig.send(REQUEST, sent_at=1)
        await rig.send(REQUEST, indirect=True)
        assert not booking.launched
        reply = await rig.send(REQUEST)
        [rule] = rig.app.engine.rules()
        assert rule["id"] in reply["text"]
        repeated = await rig.send(REQUEST)
        assert rule["id"] in repeated["text"]
        assert [r["id"] for r in rig.app.engine.rules()] == [rule["id"]]
        [config] = booking.launched
        assert [src["id"] for src in config["cameras"]] == ["room"]
        assert not config["photos_enabled"]
        assert rig.app.armed and rig.app.return_watch_deadline is not None
        await rig.app.core(rig.app.engine.signal, "wifi", True)
        await rig.send("Я в комнате")
        await rig.camera("presence.camera_occupancy", {"count": 0})
        await rig.camera("presence.camera_occupancy", {"count": 0}, after=3)
        await rig.camera("presence.camera_occupancy", {"count": 1})
        await rig.camera(
            "presence.entry_crossed",
            {
                "direction": "in",
                "confident_single_person": True,
                "person_detected": True,
            },
        )
        assert not booking.actions
        await rig.send("Я в комнате")
        assert booking.actions == ["stop_observation", "greet", "play_web_video"]
        assert not rig.app.armed
        [done] = rig.app.engine.rules()
        assert done["id"] == rule["id"] and done["status"] == "completed"
        events = booking.store.events()
        assert "owner.left_room" not in {e.type for e in events}
        [entered] = [e for e in events if e.type == "owner.entered_room"]
        [ready] = [e for e in events if e.type == "presence.entry_wait_ready"]
        assert ready.at < entered.at
        assert {"wifi", "camera.entry_crossed", "owner.confirmation"} <= set(
            entered.data["evidence"]
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["opt_out", "privacy", "off", "sensors"])
async def test_cold_booking_respects_existing_mode(booking, mode):
    if mode == "opt_out":
        profile = booking.store.get("profile")
        del profile["return_watch_camera"]
        booking.store.set("profile", profile)
    async with booking.session() as rig:
        stop = None
        if mode in ("privacy", "off"):
            stop = (
                rig.app.privacy_file
                if mode == "privacy"
                else rig.app.privacy_file.with_name("observation.stop")
            )
            stop.touch()
            # A later reservation must not implicitly withdraw the explicit stop.
            os.utime(stop, (booking.store.clock() - 120,) * 2)
        if mode == "sensors":
            await rig.send("/ambient sensors")
        await rig.send(REQUEST)
        [rule] = rig.app.engine.rules()
        assert (
            rule["status"] == "active" and not booking.launched and not booking.actions
        )
        assert rig.app.armed == (mode == "sensors")
        if stop is not None:
            assert stop.exists()


@pytest.mark.asyncio
async def test_existing_booking_can_be_armed_after_owner_leaves(booking):
    profile = booking.store.get("profile")
    del profile["return_watch_camera"]
    booking.store.set("profile", profile)
    async with booking.session() as rig:
        await rig.send(REQUEST)
        [saved] = rig.app.engine.rules()
        assert not rig.app.armed
        await rig.send("Я вышел из комнаты")
        assert rig.app.armed and rig.app.engine.presence.room_pending
        await rig.camera(
            "presence.entry_crossed",
            {
                "direction": "in",
                "confident_single_person": True,
                "person_detected": True,
            },
        )
        await rig.send("Я в комнате")
        assert not booking.actions
        await rig.app.core(rig.app.engine.signal, "wifi", True)
        [result] = rig.app.engine.rules()
        assert result["id"] == saved["id"] and result["status"] == "completed"
        assert booking.actions.count("play_web_video") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ["cancel", "timeout"])
async def test_bounded_watch_releases_camera_and_does_not_restart(booking, end):
    async with booking.session() as rig:
        await rig.send(REQUEST)
        [rule] = rig.app.engine.rules()
        assert rig.app.armed
        if end == "cancel":
            await rig.send("Отмени автоматизацию " + rule["id"])
        else:
            rig.app.return_watch_deadline = rig.app.loop.time() - 1
        guard = asyncio.create_task(rig.app.guard())
        try:
            async with asyncio.timeout(3):
                while rig.app.armed:
                    await asyncio.sleep(0.03)
        finally:
            guard.cancel()
            await asyncio.gather(guard, return_exceptions=True)
        assert rig.app.camera is None and not booking.actions
    async with booking.session() as restarted:
        [old] = restarted.app.engine.rules()
        assert old["id"] == rule["id"]
        assert old["status"] == ("cancelled" if end == "cancel" else "active")
        assert not restarted.app.armed and len(booking.launched) == 1
        assert not booking.actions
        if end == "timeout":
            ack = await restarted.send(REQUEST)
            assert old["id"] in ack["text"]
            assert restarted.app.armed and len(booking.launched) == 2
            assert len(restarted.app.engine.rules()) == 1 and not booking.actions
