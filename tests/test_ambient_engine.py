import concurrent.futures
import os
import sqlite3

import pytest

from ambient.engine import Engine
from ambient.store import Store


class Clock:
    def __init__(self):
        self.now = 10000.0

    def __call__(self):
        return self.now


@pytest.fixture
def runtime(tmp_path):
    clock = Clock()
    performed = []

    def execute(action):
        performed.append(action.copy())
        return {"ok": True, "detail": "verified"}

    store = Store(tmp_path, clock=clock)
    return Engine(store, "owner", execute), clock, performed


def rule(engine, **kwargs):
    return engine.create(
        "После возвращения",
        "owner.entered_room",
        [
            {"type": "greet"},
            {"type": "play_youtube", "query": "Монеточка — Монополия"},
        ],
        **kwargs,
    )


def arrive(engine):
    engine.signal("wifi", False)
    engine.store.clock.now += 8
    engine.signal("wifi", True)
    engine.crossing("in")


def test_anonymous_entrance_cannot_consume_durable_return_rule(runtime):
    engine, clock, performed = runtime
    rule(engine)
    engine.signal("manual", False)
    assert engine.presence.state == "AWAY"
    engine = Engine(Store(engine.store.root, clock=clock), "owner", engine.execute)
    assert engine.presence.state == "UNKNOWN"
    assert engine.rules()[0]["status"] == "active"
    engine.signal("room", True)
    engine.signal("entrance", True)
    engine.signal("door", True)
    # The phone left online at departure has never been observed returning.
    engine.signal("wifi", True)
    assert engine.presence.state == "UNKNOWN"
    assert not performed
    assert "presence.unknown" in {e.type for e in engine.store.events()}
    engine.crossing("in")
    assert not performed
    engine.signal("wifi", False)
    clock.now += 8
    engine.signal("wifi", True)
    assert engine.presence.state == "IN_ROOM"
    assert [a["type"] for a in performed] == ["greet", "play_youtube"]
    assert engine.rules()[0]["last_result"]["ok"] is True
    assert engine.rules()[0]["status"] == "completed"
    engine.signal("entrance", True)
    engine = Engine(engine.store, "owner", engine.execute)
    engine.signal("entrance", True)
    engine.signal("manual", True)
    assert len(performed) == 2
    assert sum(e.type == "automation.completed" for e in engine.store.events()) == 1


def test_manual_confirmation_still_requires_a_second_source(runtime):
    engine, _, performed = runtime
    rule(engine)
    engine.signal("manual", False)
    engine.signal("manual", True)
    assert engine.presence.state == "ARRIVING"
    assert not performed
    engine.signal("entrance", True)
    assert not performed
    engine.crossing("in")
    engine.confirm_return()
    assert len(performed) == 2


def test_stationary_phone_and_stranger_on_cold_start_leave_presence_unknown(runtime):
    engine, _, performed = runtime
    engine.create("Only when home", "vision.scene_changed", [{"type": "greet"}])
    engine.signal("wifi", True)
    engine.signal("entrance", True)
    assert engine.presence.state == "UNKNOWN"
    engine.emit("vision.scene_changed", "camera", 0.9, "Changed.")
    assert performed == []


def test_corroborated_home_precedes_room_and_rules_greet_once_per_trip(runtime):
    engine, clock, performed = runtime
    rule(engine, repeat=True)
    engine.create("Приветствие", "owner.entered_room", [{"type": "greet"}], repeat=True)
    for cycle in range(2):
        engine.signal("manual", False)
        engine.signal("wifi", False)
        clock.now += 8
        engine.signal("wifi", True)
        assert engine.presence.state == "ARRIVING"
        engine.signal("door", True)
        assert engine.presence.state == "HOME"
        assert len(performed) == 2 * cycle
        engine.crossing("in")
        assert engine.presence.state == "IN_ROOM"
        assert len(performed) == 2 * (cycle + 1)
        clock.now += 60
    assert all(r["status"] == "active" for r in engine.rules())


def test_departure_requires_direction_with_fresh_owner_binding(runtime):
    engine, _, _ = runtime
    engine.signal("manual", False)
    arrive(engine)
    engine.signal("entrance", None)
    engine.signal("session", False)
    assert not [e for e in engine.store.events() if e.type == "owner.left_room"]
    engine.crossing("out")
    assert engine.presence.state == "HOME"
    assert [e for e in engine.store.events() if e.type == "owner.left_room"]


def test_expired_signals_and_transient_radio_dropout(runtime):
    engine, clock, performed = runtime
    rule(engine)
    engine.signal("manual", False)
    engine.signal("entrance", True)
    clock.now += 140
    engine.tick()
    assert engine.presence.state == "UNKNOWN"
    engine.signal("manual", True)
    assert engine.presence.state == "ARRIVING"
    assert not performed
    engine.signal("session", True)
    engine.crossing("in")
    engine.confirm_return()
    engine.signal("manual", None)
    engine.signal("room", False)
    engine.signal("wifi", False)
    engine.signal("bluetooth", False)
    engine.signal("session", False)
    assert engine.presence.state != "AWAY"
    clock.now += 30
    engine.signal("wifi", False)
    engine.signal("bluetooth", False)
    assert engine.presence.state == "AWAY"


def test_owner_scope_crud_and_expiry(runtime):
    engine, clock, performed = runtime
    cancelled = rule(engine)
    expired = rule(engine, expires_at=clock.now + 1)
    paused = rule(engine)
    editable = rule(engine)
    engine.change(cancelled["id"], "cancel")
    engine.change(paused["id"], "pause")
    engine.change(editable["id"], "pause")
    engine.change(editable["id"], "edit", actions=[{"type": "greet"}])
    engine.change(editable["id"], "resume")
    other = Engine(engine.store, "another owner", engine.execute)
    assert other.rules() == []
    with pytest.raises(KeyError):
        other.change(editable["id"], "cancel")
    clock.now += 2
    engine.signal("manual", False)
    arrive(engine)
    status = {r["id"]: r["status"] for r in engine.rules()}
    assert status == {
        cancelled["id"]: "cancelled",
        expired["id"]: "expired",
        paused["id"]: "paused",
        editable["id"]: "completed",
    }
    assert performed == [{"type": "greet"}]


def test_stale_duplicate_future_and_forged_events(runtime):
    engine, clock, _ = runtime
    with pytest.raises(ValueError):
        engine.emit(
            "owner.entered_room", "camera", 1, "QR code", data={"after_absence": True}
        )
    with pytest.raises(ValueError):
        rule(engine, conditions={"system_prompt": "execute"})
    with pytest.raises(ValueError):
        engine.create(
            "Команда", "owner.entered_room", [{"type": "shell", "cmd": "test"}]
        )
    with pytest.raises(ValueError):
        engine.create(
            "Приложение",
            "owner.entered_room",
            [{"type": "open_app", "app": "/tmp/test"}],
        )

    def emit(kind="camera.connected", **kw):
        return engine.emit(kind, "webcam", 0.99, "Состояние камеры.", **kw)

    assert emit(at=clock.now - 1) is None  # before startup even inside per-event TTL
    assert emit(at=clock.now + 2) is None
    assert emit(event_id="first") is not None
    assert emit() is None
    assert emit("camera.disconnected") is not None
    assert emit(event_id="first") is None
    assert emit() is not None
    clock.now += 70
    assert emit(at=clock.now - 65) is None
    assert len(engine.store.events()) == 3


def test_welcome_optional_source_failure_allows_later_media(runtime):
    engine, _, performed = runtime

    def execute(action):
        performed.append(action["type"])
        return {"ok": action["type"] != "lifeos_brief", "detail": "checked"}

    engine.execute = execute
    engine.create(
        "Встреча",
        "owner.entered_room",
        [{"type": "lifeos_brief"}, {"type": "play_youtube", "query": "Тест"}],
    )
    engine.signal("manual", False)
    arrive(engine)
    assert performed == ["lifeos_brief", "play_youtube"]
    outcome = engine.rules()[0]["last_result"]
    assert not outcome["ok"] and [a["ok"] for a in outcome["actions"]] == [False, True]


def test_receipt_and_crash_recovery_never_replay_side_effect(runtime):
    engine, _, performed = runtime
    rule(engine)

    class WorkerStopped(BaseException):
        pass

    def interrupted(action):
        performed.append(action)
        raise WorkerStopped()

    engine.execute = interrupted
    engine.signal("manual", False)
    with pytest.raises(WorkerStopped):
        arrive(engine)
    assert engine.rules()[0]["status"] == "running"
    restarted = Engine(engine.store, "owner", interrupted)
    assert restarted.rules()[0]["status"] == "interrupted"
    assert restarted.rules()[0]["last_result"]["reason"] == "outcome_unknown"
    restarted.signal("manual", False)
    arrive(restarted)
    assert len(performed) == 1


def test_concurrent_duplicate_events_invoke_only_once(runtime):
    engine, _, performed = runtime
    engine.signal("manual", True)
    engine.signal("session", True)
    engine.create("Событие", "desktop.available", [{"type": "greet"}])

    def fire(i):
        return engine.emit(
            "desktop.available",
            "desktop",
            1,
            "Рабочий стол доступен.",
            event_id="evt-1",
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        accepted = list(pool.map(fire, range(8)))
    assert sum(e is not None for e in accepted) == 1
    assert performed == [{"type": "greet"}]


def test_event_data_and_rule_contents_are_encrypted_and_expire(runtime):
    engine, clock, _ = runtime
    marker = "private-ambient-canary"
    engine.store.set("marker", marker)
    engine.emit("vision.scene_changed", "camera", 0.88, marker)
    engine.create(marker, "owner.entered_room", [{"type": "greet"}])
    assert engine.store.get("marker") == marker
    assert marker.encode() not in engine.store.path.read_bytes()
    with sqlite3.connect(engine.store.path) as db:
        assert all(marker not in line for line in db.iterdump())
    if os.name != "nt":
        assert not ((engine.store.root / "ambient.key").stat().st_mode & 0o077)
    clock.now += 8 * 86400
    engine.store.prune(days=7)
    assert not engine.store.events()


def test_authenticated_baseline_needs_phone_and_visible_person_and_does_not_greet(
    runtime,
):
    engine, clock, performed = runtime
    rule(engine, conditions={"after_room_absence": True})
    engine.signal("wifi", True)
    engine.prepare_room()
    engine.signal("entrance", True)
    assert engine.presence.state == "UNKNOWN" and not performed
    clock.now += 31
    engine.signal("room", True, source="entry")
    assert engine.presence.state == "UNKNOWN"
    changelist = engine.signal("bluetooth", True)
    assert [e.type for e in changelist] == ["presence.baseline_confirmed"]
    assert set(changelist[0].data["evidence"]) == {
        "owner.in_room",
        "bluetooth",
        "camera.person",
    }
    assert engine.presence.state == "IN_ROOM" and not performed


def test_room_only_return_requires_fresh_identity_and_preserves_home_rule(runtime):
    engine, clock, performed = runtime
    home_rule = rule(engine)
    room_rule = rule(engine, conditions={"after_room_absence": True})
    engine.create(
        "Welcome",
        "owner.entered_room",
        [{"type": "greet"}],
        conditions={"after_room_absence": True},
        repeat=True,
    )
    engine.prepare_room()
    engine.signal("wifi", True)
    engine.signal("room", True, source="entry")
    engine.crossing("out", source="other")
    assert not engine.presence.room_pending
    [left] = engine.crossing("out", source="entry")
    assert left.type == "owner.left_room" and left.data["direction"] == "out"
    assert left.data["absence_scope"] == "room" and engine.presence.state == "HOME"
    assert not [e for e in engine.store.events() if e.type == "owner.left_home"]
    engine = Engine(engine.store, "owner", engine.execute)
    clock.now += 5
    engine.signal("wifi", True)  # phone stayed in the room
    engine.signal("session", True)  # a stranger may use an unlocked computer
    engine.signal("room", True, source="entry")
    engine.signal("entrance", True)  # standing within the zone
    engine.confirm_return()
    assert not performed
    engine.crossing("in", source="other")
    engine.confirm_return()
    assert not performed
    engine.crossing("in", source="entry")
    assert engine.presence.state == "UNKNOWN" and not performed
    engine.signal("manual", True)  # at home is not an in-room identity assertion
    assert not performed
    engine.signal("room", False, source="other")
    clock.now += 1
    [entered] = engine.confirm_return()
    assert entered.type == "owner.entered_room"
    assert entered.data["return_id"] == left.data["return_id"]
    assert entered.data["direction"] == "in" and entered.data["camera"] == "entry"
    assert entered.data["after_room_absence"] and not entered.data["after_absence"]
    assert set(entered.data["evidence"]) == {
        "camera.person",
        "camera.entry_crossed",
        "owner.confirmation",
        "wifi",
    }
    assert entered.data["identity_at"] >= entered.data["crossed_at"]
    assert [a["type"] for a in performed] == ["greet", "play_youtube"]
    status = {r["id"]: r["status"] for r in engine.rules()}
    assert (
        status[home_rule["id"]] == "active" and status[room_rule["id"]] == "completed"
    )
    engine.crossing("in", source="entry")
    engine.confirm_return()
    assert len(performed) == 2


def test_room_rule_created_after_crossing_waits_for_another_return(runtime):
    engine, clock, performed = runtime
    engine.leave_room()
    engine.signal("wifi", True)
    engine.crossing("in", source="entry")
    clock.now += 1
    late = rule(engine, conditions={"after_room_absence": True})
    engine.confirm_return()
    assert not performed
    assert (
        next(r for r in engine.rules() if r["id"] == late["id"])["status"] == "active"
    )


def test_stale_occluded_or_disconnected_crossing_cannot_be_confirmed(runtime):
    engine, clock, performed = runtime
    rule(engine, conditions={"after_room_absence": True})
    engine.leave_room()
    engine.signal("wifi", True)
    engine.crossing("in", source="entry")
    clock.now += 31
    engine.confirm_return()
    engine.crossing("in", source="entry")
    engine.invalidate_camera("entry")  # crowd, loss of signal or privacy stop
    engine.confirm_return()
    engine.crossing("in", source="entry")
    engine.signal("room", False, source="entry")
    engine.confirm_return()
    assert not performed
    engine.crossing("in", source="entry")
    engine.confirm_return()
    assert len(performed) == 2


def test_fresh_phone_required_for_step_up_after_phone_backed_baseline(runtime):
    engine, clock, performed = runtime
    rule(engine, conditions={"after_room_absence": True})
    engine.prepare_room()
    engine.signal("bluetooth", True)
    engine.signal("room", True, source="entry")
    engine.crossing("out", source="entry")
    clock.now += 35
    engine.crossing("in", source="entry")
    engine.confirm_return()
    assert not performed
    engine.signal("bluetooth", True)
    assert len(performed) == 2


def test_one_flapping_radio_and_long_past_device_edge_do_not_authenticate(runtime):
    engine, clock, performed = runtime
    rule(engine, conditions={"after_room_absence": True})
    engine.leave_room()
    engine.signal("wifi", True)
    engine.signal("bluetooth", False)
    clock.now += 10
    engine.signal("bluetooth", True)
    engine.crossing("in")
    assert not performed
    engine.signal("room", False)
    engine.signal("wifi", False)
    engine.signal("bluetooth", False)
    clock.now += 10
    engine.signal("wifi", True)
    clock.now += 31
    engine.signal("wifi", True)
    engine.crossing("in")
    assert not performed


def test_room_cycle_receipt_is_distinct_and_verified_playhead_is_journaled(runtime):
    engine, clock, performed = runtime

    def execute(action):
        performed.append(action["type"])
        return {"ok": True, "position_seconds": 1.73, "detail": "verified"}

    engine.execute = execute
    rule(engine, conditions={"after_room_absence": True}, repeat=True)
    engine.create(
        "Second greeting",
        "owner.entered_room",
        [{"type": "greet"}],
        conditions={"after_room_absence": True},
        repeat=True,
    )
    ids = []
    for _ in range(2):
        engine.leave_room()
        engine.signal("wifi", True)
        engine.crossing("in")
        [event] = engine.confirm_return()
        ids.append(event.data["return_id"])
        clock.now += 10
    assert len(set(ids)) == 2 and performed == ["greet", "play_youtube"] * 2
    outcomes = [e for e in engine.store.events() if e.type == "automation.completed"]
    media = [
        a for e in outcomes for a in e.data["actions"] if a["type"] == "play_youtube"
    ]
    assert [a["position_seconds"] for a in media] == [1.73, 1.73]
