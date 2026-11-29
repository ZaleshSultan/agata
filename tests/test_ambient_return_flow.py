"""Exercise the Telegram-to-journal return protocol with no live sensors or media."""

import asyncio
import sqlite3
import time
from functools import partial
from types import SimpleNamespace

import pytest

from ambient.actions import DesktopActions
from ambient.ipc import Server, directory
from ambient.runtime import Runtime
from ambient.store import Store
from scripts.check_ambient_return import inspect_return, matches_rule
from telegram_agata.entry import create_handler

REQUEST = "Когда я вернусь в комнату, включи Монеточку — Монополия"
GATE = {"line": [[0.25, 0.5], [0.76, 0.5]], "inside": [0.5, 0.8]}


def test_journal_accepts_the_dash_typed_on_a_phone():
    rule = {
        "repeat": False,
        "conditions": {"after_room_absence": True},
        "actions": [{"type": "play_youtube", "query": "Монеточку - Монополия"}],
    }
    assert matches_rule(rule)
    rule["actions"][0]["query"] = "Монеточку - Другой трек"
    assert not matches_rule(rule)


@pytest.mark.parametrize(
    "verified", [True, False], ids=["verified-film", "player-only-opened"]
)
def test_return_uses_stable_phone_and_fresh_owner_confirmation(
    tmp_path, monkeypatch, verified
):
    owner = 101
    monkeypatch.setenv("AGATA_HOME", str(tmp_path))
    monkeypatch.setenv("TELEGRAM_OWNER_USER_ID", str(owner))
    monkeypatch.setenv("TELEGRAM_ASSISTANT_ACCOUNT_ID", "202")
    monkeypatch.setattr(
        "vision.windows_desktop.interactive_desktop_available", lambda: True
    )
    monkeypatch.setattr(
        "telegram_agata.entry.App.converse", lambda *args: pytest.fail("Cloud call")
    )

    # Only the endpoint adapters are replaced. Real parser, Telegram boundary, encrypted
    # IPC, room fusion, rule dispatcher, media matching, action receipts and watcher run.
    # TDLib dates have second precision and precede IPC delivery/arming.
    clock = [int(time.time()) - 25 + 0.4]
    since = clock[0]
    store = Store(directory(tmp_path, owner), clock=lambda: clock[0])
    store.set(
        "profile",
        {
            "cameras": [{"id": "fixture", "entry_gate": GATE}],
            "sensors": {"wifi": {"ip": "192.168.1.42", "mac": "02:00:00:00:00:01"}},
        },
    )
    effects, queries, speech = [], [], []

    class Camera:
        def __init__(self, config, emit, on_local_stop=None):
            self.active = False

        async def start(self):
            self.active = True

        async def stop(self):
            self.active = False
            effects.append("stop")

    class Video:
        async def search(self, _, *, query_artist, query_title, **opts):
            queries.append((query_artist, query_title))
            if query_artist != "Монеточка":
                return []
            return [
                SimpleNamespace(
                    title="Монополия",
                    channel="Монеточка",
                    url="https://www.youtube.com/watch?v=1234567890A",
                )
            ]

        async def play(self, item):
            effects.append("play")
            return SimpleNamespace(
                verification="verified" if verified else "started",
                playback_status=SimpleNamespace(
                    navigation=True, playing=True, current_time=1.53 if verified else 0
                ),
            )

    def speak(text):
        effects.append("greet")
        speech.append(text)

    monkeypatch.setattr("media.youtube.YouTubeProvider", Video)
    monkeypatch.setattr(
        "browser.manager.run_browser_coro", lambda task, timeout: asyncio.run(task)
    )

    async def scenario():
        app = Runtime(
            tmp_path,
            store,
            owner,
            camera_factory=Camera,
            actions_factory=partial(DesktopActions, speaker=speak),
        )
        handler = create_handler()
        message_id = 10

        async def send(text):
            nonlocal message_id
            message_id += 1
            clock[0] += 1
            return await handler(
                {
                    "chat_id": owner,
                    "messages": [
                        {
                            "id": message_id,
                            "text": text,
                            "owner_typed": True,
                            "sent_at": int(clock[0]),
                        }
                    ],
                }
            )

        async def camera(event, details):
            clock[0] += 1
            await app.camera_event(
                event, "fixture", 0.98, "Синтетический сигнал.", details
            )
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

        try:
            async with Server(store, app.handle):
                await send("Агата, готовлюсь выйти из комнаты")
                assert app.armed and app.camera.active
                await app.core(app.engine.signal, "wifi", True)
                await camera("presence.camera_occupancy", {"count": 1})
                assert app.engine.presence.state == "IN_ROOM"
                await cross("out")
                assert app.engine.presence.room_pending and not effects
                assert "Создала" in (await send(REQUEST))["text"]
                cancelled = app.engine.rules()[0]["id"]
                await send("Отмени автоматизацию " + cancelled)
                assert "Создала" in (await send(REQUEST))["text"]
                request_id = message_id
                # Another eligible welcome subscriber receives the same return.
                await app.core(
                    app.engine.create,
                    "Приветствие",
                    "owner.entered_room",
                    [{"type": "greet"}],
                    conditions={"after_room_absence": True},
                )
                assert not inspect_return(store, str(owner), since)["observed"]
                await send("Агата, это я, я в комнате")  # No inward crossing yet.
                await cross("in")
                assert app.engine.presence.state == "UNKNOWN" and not effects
                assert app.armed
                await send("Агата, это я, я в комнате")
                await send("Агата, это я, я в комнате")
                assert not app.armed and app.camera is None
                assert effects == ["stop", "greet", "play"] and len(speech) == 1
                assert app.welcome_context["scope"] == "room"
                assert queries == [
                    ("Монеточку", "Монополия"),
                    ("Монеточка", "Монополия"),
                ]
                events = store.events(since)
                rules = app.engine.rules()
                assert (
                    next(r for r in rules if r["id"] == cancelled)["status"]
                    == "cancelled"
                )
                rule = next(
                    r
                    for r in rules
                    if r["id"] != cancelled
                    and any(a["type"] == "play_youtube" for a in r["actions"])
                )
                extra_greet = next(
                    r for r in rules if r["actions"] == [{"type": "greet"}]
                )
                assert extra_greet["last_result"]["actions"] == [
                    {"type": "greet", "ok": True, "reason": "already_claimed"}
                ]
                request = next(
                    e
                    for e in events
                    if e.type == "ambient.rule_requested"
                    and e.data.get("rule_id") == rule["id"]
                )
                entered = next(e for e in events if e.type == "owner.entered_room")
                assert (
                    request.source == "telegram"
                    and request.data["message_id"] == request_id
                )
                assert entered.data["return_id"] == request.data["return_id"]
                assert (
                    "owner.confirmation" in entered.data["evidence"]
                    and "wifi" in entered.data["phone_at"]
                )
                assert rule["status"] == ("completed" if verified else "failed")
                assert rule["last_result"]["event_id"] == entered.id
                assert (
                    len(
                        [
                            e
                            for e in events
                            if e.type.startswith("automation.")
                            and e.data.get("rule_id") == rule["id"]
                            and e.type in {"automation.completed", "automation.failed"}
                        ]
                    )
                    == 1
                )
                reader = Store(store.root, read_only=True)
                proof = inspect_return(reader, str(owner), since)
                assert proof["observed"] is verified, proof
                if verified:
                    assert (
                        proof["rule_id"] == rule["id"]
                        and proof["playback_seconds"] == 1.53
                    )
                else:
                    assert "playback_seconds" not in proof
                await send("Агата, готовлюсь выйти из комнаты")
                await app.core(app.engine.signal, "wifi", True)
                await camera("presence.camera_occupancy", {"count": 1})
                current = inspect_return(reader, str(owner), since)
                assert not current["observed"] and [
                    s["type"] for s in current["stages"]
                ] == ["presence.baseline_confirmed"]
                assert [p["rule_id"] for p in current.get("earlier_completed", [])] == (
                    [rule["id"]] if verified else []
                )
                assert "earlier_completed" not in inspect_return(
                    reader, str(owner), current["stages"][0]["at"]
                )
        finally:
            await app.close()

    asyncio.run(scenario())


def test_return_reader_never_initializes_or_writes_journal(tmp_path):
    root = tmp_path / "unconfigured"
    with pytest.raises(FileNotFoundError):
        Store(root, read_only=True)
    assert not root.exists()
    writer = Store(root)
    writer.set("marker", True)
    reader = Store(root, read_only=True)
    assert reader.get("marker") is True
    with pytest.raises(PermissionError):
        reader.set("marker", False)
    with reader.db() as db, pytest.raises(sqlite3.OperationalError, match="readonly"):
        db.execute("DELETE FROM local_state")
    assert writer.get("marker") is True
