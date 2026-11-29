import json
import subprocess

import pytest

from ambient.engine import Engine
from ambient.remote import RemoteScheduler, consume
from ambient.store import Store


def test_remote_matches_encrypted_mirror_and_never_receives_personal_text(tmp_path):
    local = Store(tmp_path / "windows", clock=lambda: 20000.0)
    remote = RemoteScheduler([])
    requests = []

    def exchange(req):
        requests.append(req)
        return consume(req, root=tmp_path / "debian", clock=local.clock)

    remote._call = exchange
    fired = []

    def execute(action):
        fired.append(action)
        return True

    engine = Engine(local, "private-owner", execute, remote=remote)
    engine.create(
        "private-description",
        "owner.entered_room",
        [{"type": "play_youtube", "query": "private-track"}],
    )
    engine.signal("manual", False)
    engine.crossing("in")
    assert not fired
    engine.signal("manual", True)
    assert fired == [{"type": "play_youtube", "query": "private-track"}]
    assert "private-" not in json.dumps(requests)
    packet = next(r for r in requests if r["event"]["type"] == "owner.entered_room")
    assert (
        consume(packet, root=tmp_path / "debian", clock=local.clock)["candidates"] == []
    )
    remote_store = Store(tmp_path / "debian" / packet["owner"], clock=local.clock)
    assert remote_store.get("rules") == []  # completed one-shot has left the mirror
    assert any(e.type == "owner.entered_room" for e in remote_store.events())
    assert b"owner.entered_room" not in remote_store.path.read_bytes()
    assert remote.online


def test_disconnect_falls_back_and_backoff_does_not_delay_next_event(tmp_path):
    local = Store(tmp_path / "windows")
    remote = RemoteScheduler([])
    called = []

    def offline(req):
        called.append(req)
        raise subprocess.TimeoutExpired("ssh", 3)

    remote._call = offline
    fired = []
    engine = Engine(local, "owner", lambda a: fired.append(a) or True, remote=remote)
    engine.create("Welcome", "owner.entered_room", [{"type": "greet"}])
    engine.signal("manual", False)
    engine.crossing("in")
    engine.signal("manual", True)
    assert fired == [{"type": "greet"}]
    assert len(called) == 1 and remote.online is False


def test_peer_cannot_invent_owner_events_or_execute_wrong_candidate(tmp_path):
    local = Store(tmp_path / "windows")
    remote = RemoteScheduler([])

    def hostile(req):
        return {
            "v": 1,
            "event": req["event"]["id"],
            "candidates": [r["id"] for r in req["rules"]],
        }

    remote._call = hostile
    fired = []
    engine = Engine(local, "owner", lambda a: fired.append(a) or True, remote=remote)
    engine.create("Возвращение", "owner.entered_room", [{"type": "greet"}])
    engine.signal("manual", False)
    engine.emit("vision.scene_changed", "camera", 0.99, "Изменение сцены.")
    engine.crossing("in")
    assert not fired


def test_remote_rejects_stale_packets_and_unsolicited_frame_fields(tmp_path):
    packet = {
        "v": 1,
        "owner": "a" * 64,
        "days": 7,
        "rules": [],
        "event": {
            "id": "b" * 64,
            "type": "vision.scene_changed",
            "at": 100.0,
            "confidence": 0.8,
            "after_absence": False,
        },
    }
    with pytest.raises(ValueError):
        consume(packet, root=tmp_path, clock=lambda: 200)
    packet["event"]["image"] = "private-frame"
    with pytest.raises(ValueError):
        consume(packet, root=tmp_path, clock=lambda: 100)
    assert not list(tmp_path.iterdir())


def test_fixed_ssh_command_and_keys(tmp_path):
    key = tmp_path / "example"
    key.touch()
    config = {
        "enabled": True,
        "host": "agata@192.168.1.20",
        "remote_python": "/opt/agata/bin/python",
        "known_hosts": str(key),
        "identity_file": str(key),
    }
    cmd = RemoteScheduler.from_config(config)
    assert (
        "StrictHostKeyChecking=yes" in cmd.argv
        and "GlobalKnownHostsFile=none" in cmd.argv
    )
    assert cmd.argv[-4:] == ["-I", "-m", "ambient.remote", "serve"]
    with pytest.raises(ValueError):
        RemoteScheduler.from_config({**config, "host": "-oProxyCommand=pwn"})
    with pytest.raises(ValueError):
        RemoteScheduler.from_config({**config, "remote_python": "/bin/python; rm"})
    assert RemoteScheduler.from_config({"enabled": False}) is None


def test_legacy_remote_routes_room_only_candidates_for_strict_local_recheck(tmp_path):
    local = Store(tmp_path / "local", clock=lambda: 1000.0)
    remote = RemoteScheduler([])
    packets = []

    def old_peer(request):
        packets.append(request)
        return consume(request, root=tmp_path / "peer", clock=local.clock)

    remote._call = old_peer
    seen = []
    engine = Engine(
        local, "owner", lambda a: seen.append(a["type"]) or True, remote=remote
    )
    engine.create("Home only", "owner.entered_room", [{"type": "away_summary"}])
    engine.create(
        "Room only",
        "owner.entered_room",
        [{"type": "greet"}],
        conditions={"after_room_absence": True},
    )
    engine.leave_room()
    engine.signal("wifi", True)
    engine.crossing("in")
    assert not seen
    engine.confirm_return()
    assert seen == ["greet"]
    packet = next(p for p in packets if p["event"]["type"] == "owner.entered_room")
    assert packet["event"]["after_absence"] is False
    assert all("after_room_absence" not in r for r in packet["rules"])
    assert remote.online is True
