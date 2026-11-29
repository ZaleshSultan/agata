"""Cold monitoring after a room-return request. All camera/phone readings are synthetic."""

import pytest

from ambient.engine import Engine
from ambient.store import Store


@pytest.fixture
def rig(tmp_path):
    now, played = [1000.0], []

    def execute(action):
        played.append(action["type"])
        return {"ok": True, "detail": "verified", "position_seconds": 1.4}

    engine = Engine(Store(tmp_path, clock=lambda: now[0]), "owner", execute)
    engine.create(
        "По возвращении",
        "owner.entered_room",
        [{"type": "play_youtube", "query": "Серия"}],
        conditions={"after_room_absence": True},
    )
    return engine, now, played


def empty_interval(engine, now):
    engine.signal("room", False, source="gate")
    now[0] += 2.1
    return engine.signal("room", False, source="gate")


def test_request_after_exit_needs_empty_single_inward_phone_and_owner(rig):
    engine, now, played = rig
    engine.await_entry("gate")
    ident = engine.presence.return_id
    assert ident and engine.presence.awaiting_empty and not engine.presence.room_pending
    engine.signal("wifi", False)
    engine.signal("room", False, source="other")
    engine.crossing("in", source="gate")
    engine.confirm_return()
    assert engine.presence.awaiting_empty and not played
    assert [e.type for e in empty_interval(engine, now)] == [
        "presence.entry_wait_ready"
    ]
    engine.await_entry("gate")  # A second queued rule preserves the same wait.
    assert engine.presence.entry_wait_ready and engine.presence.return_id == ident
    now[0] += 5
    engine.signal("wifi", True)  # Genuine rising edge, still not identity on this path.
    engine.confirm_return()  # Before the authorised camera's inward crossing.
    engine.crossing("in", source="other")
    engine.confirm_return()
    assert not played
    now[0] += 1
    engine.crossing("in", source="gate")
    engine.signal("session", True)
    engine.confirm_return(at=now[0] - 1)
    assert not played
    (entered,) = engine.confirm_return()
    assert entered.type == "owner.entered_room" and entered.data["return_id"] == ident
    assert entered.data["evidence"] == [
        "camera.empty",
        "camera.entry_crossed",
        "camera.person",
        "owner.confirmation",
        "wifi",
    ]
    assert not any(e.type == "owner.left_room" for e in engine.store.events())
    assert engine.presence.state == "IN_ROOM" and engine.presence.return_id is None
    engine.confirm_return()
    assert played == ["play_youtube"]


def test_two_empty_samples_must_be_consecutive_and_fresh(rig):
    engine, now, _ = rig
    engine.await_entry("gate")
    for delay, present in [(0, False), (1, True), (1, False), (1, False), (20, False)]:
        now[0] += delay
        engine.signal("room", present, source="gate")
        assert engine.presence.awaiting_empty
    now[0] += 3
    engine.signal("room", False, source="gate")
    assert engine.presence.entry_wait_ready
    now[0] += 31
    engine.tick()
    assert engine.presence.awaiting_empty


def test_candidate_revoked_on_camera_loss_crowd_stop_and_restart(rig):
    engine, now, played = rig
    engine.await_entry("gate")
    engine.signal("wifi", True)
    for cause in ("disconnect", "multiple", "stop"):
        empty_interval(engine, now)
        now[0] += 1
        engine.crossing("in", source="gate")
        if cause == "multiple":
            engine.signal("room", None, source="gate")
        else:
            engine.invalidate_camera("gate" if cause == "disconnect" else None)
        engine.confirm_return()
        assert not played and not engine.presence.entry_wait_ready
    assert not engine.presence.awaiting_empty and engine.presence.return_id is None
    engine.await_entry("gate")
    empty_interval(engine, now)
    restarted = Engine(engine.store, "owner", engine.execute)
    assert (
        restarted.presence.entry_wait is None and restarted.presence.return_id is None
    )
    restarted.signal("wifi", True)
    restarted.crossing("in", source="gate")
    restarted.confirm_return()
    assert not played


def test_explicit_departure_replaces_provisional_wait_and_keeps_enrolled_phone_required(
    rig,
):
    engine, now, played = rig
    engine.await_entry("gate")
    partial = engine.presence.return_id
    (left,) = engine.leave_room(phone_required=True, expected_camera="gate")
    assert engine.presence.room_pending and engine.presence.entry_wait is None
    assert (
        left.data["evidence"] == ["owner.declaration"]
        and left.data["crossed_at"] is None
    )
    assert left.data["camera"] is None and left.data["return_id"] != partial
    engine.await_entry("other")
    assert engine.presence.return_id == left.data["return_id"]
    engine.crossing("in", source="other")
    engine.confirm_return()
    assert not played
    now[0] += 1
    engine.crossing("in", source="gate")
    engine.confirm_return()
    assert not played
    engine.signal("bluetooth", True)
    assert played == ["play_youtube"]


def test_reconnection_does_not_reuse_yesterdays_empty_frame_or_prereturn_message(rig):
    engine, now, played = rig
    engine.await_entry("gate")
    empty_interval(engine, now)
    now[0] += 35
    engine.crossing("in", source="gate")
    engine.signal("wifi", True)
    engine.confirm_return()
    assert not played
    empty_interval(engine, now)
    now[0] += 1
    engine.crossing("in", source="gate")
    now[0] += 31
    engine.signal("wifi", True)
    engine.confirm_return()
    assert not played and engine.rules()[0]["status"] == "active"
