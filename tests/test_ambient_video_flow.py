"""Owner messages through local IPC and room fusion, using a simulated video endpoint."""

import asyncio
import time
from functools import partial
from types import SimpleNamespace

import pytest
import pytest_asyncio

from ambient.actions import DesktopActions
from ambient.ipc import Server, directory
from ambient.runtime import Runtime
from ambient.store import Store
from telegram_agata.entry import create_handler

URL = "https://yupikex.com/serial/ledi-bag-i-kot-nuar"
TARGET = "лбист 7 сезон 2 серия " + URL
REQUEST = "Когда я приду в комнату включи " + TARGET
VIDEO = {
    "type": "play_web_video",
    "provider": "url",
    "query": "лбист",
    "url": URL,
    "season": 7,
    "episode": 2,
}


@pytest_asyncio.fixture
async def rig(tmp_path, monkeypatch):
    owner = 101
    monkeypatch.setenv("AGATA_HOME", str(tmp_path))
    monkeypatch.setenv("TELEGRAM_OWNER_USER_ID", str(owner))
    monkeypatch.setenv("TELEGRAM_ASSISTANT_ACCOUNT_ID", "202")
    monkeypatch.setattr(
        "vision.windows_desktop.interactive_desktop_available", lambda: True
    )
    monkeypatch.setattr(
        "telegram_agata.entry.App.converse",
        lambda *args: pytest.fail("unexpected cloud request"),
    )

    now = [int(time.time()) - 25 + 0.25]
    store = Store(directory(tmp_path, owner), clock=lambda: now[0])
    store.set(
        "profile",
        {
            "cameras": [
                {
                    "id": "entry",
                    "entry_gate": {
                        "line": [[0.2, 0.5], [0.8, 0.5]],
                        "inside": [0.5, 0.8],
                    },
                }
            ]
        },
    )
    effects = []
    result = {"ok": True, "detail": "verified", "position_seconds": 3.21}

    class Camera:
        def __init__(self, *_args, **_kwargs):
            pass

        async def start(self):
            pass

        async def stop(self):
            effects.append("stop")

    async def play(url, *, season=None, episode=None, **_options):
        effects.append((url, season, episode))
        return dict(result)

    monkeypatch.setattr("ambient.web_video.play_url", play)
    monkeypatch.setattr(
        "browser.manager.run_browser_coro", lambda task, timeout: asyncio.run(task)
    )
    actions = partial(DesktopActions, speaker=lambda _text: effects.append("greet"))
    app = Runtime(
        tmp_path, store, owner, camera_factory=Camera, actions_factory=actions
    )
    receive = create_handler()

    async def send(text, *, chat=owner, **message):
        now[0] += 1
        envelope = {
            "id": int(now[0]),
            "text": text,
            "sent_at": int(now[0]),
            "owner_typed": True,
            **message,
        }
        return await receive({"chat_id": chat, "messages": [envelope]})

    async def camera(kind, data):
        now[0] += 1
        await app.camera_event(kind, "entry", 0.98, "Сигнал тестовой камеры.", data)
        await asyncio.gather(*list(app.pending_events))

    async def cross(direction):
        await camera(
            "presence.entry_crossed",
            {
                "direction": direction,
                "person_detected": True,
                "confident_single_person": True,
            },
        )

    async def leave():
        await send("Готовлюсь выйти из комнаты")
        await app.core(app.engine.signal, "wifi", True)
        await camera("presence.camera_occupancy", {"count": 1})
        assert app.engine.presence.state == "IN_ROOM"
        await cross("out")
        assert app.engine.presence.room_pending

    try:
        async with Server(store, app.handle):
            yield SimpleNamespace(
                app=app,
                store=store,
                send=send,
                cross=cross,
                leave=leave,
                effects=effects,
                result=result,
            )
    finally:
        await app.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "verified", [True, False], ids=["playing-episode", "episode-unavailable"]
)
async def test_requested_episode_runs_after_its_owners_return(rig, verified):
    if not verified:
        rig.result.clear()
        rig.result.update(ok=False, detail="episode_unavailable")
    await rig.leave()
    await rig.send(REQUEST, sent_at=1)
    await rig.send(REQUEST, indirect=True)
    assert not rig.app.engine.rules()
    response = await rig.send(REQUEST)
    [saved] = rig.app.engine.rules()
    ident = saved["id"]
    assert ident in response["text"]
    assert saved["conditions"]["after_room_absence"] and not saved["repeat"]
    assert saved["actions"] == [{"type": "stop_observation"}, {"type": "greet"}, VIDEO]
    assert ident in (await rig.send("Покажи ожидающие автоматизации"))["text"]
    assert (
        "сезон 7"
        in (await rig.send("Покажи автоматизацию " + ident))["text"].casefold()
    )

    await rig.send(
        f"Измени автоматизацию {ident} на Леди Баг 7 сезон 3 серия на Киного"
    )
    [edited] = rig.app.engine.rules()
    assert edited["actions"][:-1] == saved["actions"][:-1]
    assert edited["actions"][-1] == {
        "type": "play_web_video",
        "provider": "kinogo",
        "query": "Леди Баг",
        "season": 7,
        "episode": 3,
    }
    await rig.send(f"/ambient edit {ident} {TARGET}")
    await rig.send(REQUEST)
    duplicate = next(r["id"] for r in rig.app.engine.rules() if r["id"] != ident)
    await rig.send("Отмени автоматизацию " + duplicate)
    assert duplicate not in (await rig.send("Покажи ожидающие автоматизации"))["text"]

    await rig.send(
        "Я в комнате"
    )  # An owner message preceding the entry cannot authorize it.
    await rig.cross("in")
    assert rig.app.engine.presence.state == "UNKNOWN" and rig.effects == []
    await rig.send("Я в комнате")
    await rig.send("Я в комнате")
    assert rig.effects == ["stop", "greet", (URL, 7, 2)]
    assert not rig.app.armed

    journal = Store(rig.store.root, read_only=True)
    with journal.db() as db:
        rule = journal.rule(db, "101", ident)
        assert journal.rule(db, "101", duplicate)["status"] == "cancelled"
    assert rule["status"] == ("completed" if verified else "failed")
    assert rule["last_result"]["ok"] is verified
    record = rule["last_result"]["actions"][-1]
    assert record["type"] == "play_web_video" and record["ok"] is verified
    if verified:
        assert record["position_seconds"] == 3.21
    else:
        assert record["reason"] == "episode_unavailable"
        assert "position_seconds" not in record


@pytest.mark.asyncio
async def test_direct_link_is_played_without_arming_an_observer(rig):
    command = "Включи " + TARGET
    await rig.send(command, chat=999)
    await rig.send(command, indirect=True)
    await rig.send(command, sent_at=1)
    assert not rig.effects
    await rig.send(command, id=55)
    await rig.send(command, id=55)
    assert rig.effects == [(URL, 7, 2)]
    assert not rig.app.armed and not rig.app.engine.rules()
