"""Optional Debian journal and rule matcher over one pinned SSH stdio request per event."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from .engine import MAX_AGE, TRIGGERS
from .store import Event, Store

LIMIT = 65536
REMOTE_EVENTS = TRIGGERS | {
    "presence.unknown",
    "presence.person_left",
    "vision.scene_assessed",
    "vision.analysis_unavailable",
    "vision.lighting_changed",
    "automation.created",
    "automation.changed",
    "automation.started",
    "automation.completed",
    "automation.failed",
    "ambient.mode_changed",
}
HEX64 = re.compile("[a-f0-9]{64}")
HEX16 = re.compile("[a-f0-9]{16}")


def _unix_number(value):
    return type(value) in (int, float) and 0 <= value < 253402300800


def _strict_id(value, pattern):
    return isinstance(value, str) and pattern.fullmatch(value) is not None


class RemoteScheduler:
    def __init__(self, argv, *, retention_days=7):
        self.argv = argv
        self.retention_days = retention_days
        self.next_attempt = 0.0
        self.online = None

    @classmethod
    def from_config(cls, config, *, retention_days=7):
        if config is None or config == {}:
            return None
        if (
            not isinstance(config, dict)
            or type(config.get("enabled", False)) is not bool
        ):
            raise ValueError("debian_configuration_invalid")
        if not config.get("enabled"):
            return None
        host = config.get("host", "")
        python = config.get("remote_python", "")
        if not isinstance(host, str) or not re.fullmatch(
            r"[A-Za-z_][A-Za-z0-9_-]{0,31}@[A-Za-z0-9][A-Za-z0-9.:-]{0,250}", host
        ):
            raise ValueError("debian_ssh_user_host_required")
        if (
            not isinstance(python, str)
            or not re.fullmatch(r"/[a-zA-Z0-9_/.-]+", python)
            or ".." in python.split("/")
        ):
            raise ValueError("debian_absolute_python_path_required")
        paths = {}
        for name in ("known_hosts", "identity_file"):
            if name == "identity_file" and name not in config:
                continue
            path = Path(config.get(name) or "").expanduser()
            if (
                not path.is_absolute()
                or not path.is_file()
                or re.search(r'[%$"\r\n]', str(path))
            ):
                raise ValueError("debian_key_path_invalid:" + name)
            paths[name] = path.as_posix()
        hosts = paths["known_hosts"]
        identity = (
            ["-o", "IdentitiesOnly=yes", "-i", paths["identity_file"]]
            if "identity_file" in paths
            else []
        )
        port = config.get("port", 22)
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("debian_invalid_port")
        return cls(
            [
                "ssh",
                "-F",
                "none",
                "-T",
                "-a",
                "-x",
                "-o",
                "BatchMode=yes",
                "-o",
                "StrictHostKeyChecking=yes",
                "-o",
                "GlobalKnownHostsFile=none",
                "-o",
                f'UserKnownHostsFile="{hosts}"',
                "-o",
                "ClearAllForwardings=yes",
                "-o",
                "ConnectTimeout=2",
                "-p",
                str(port),
                *identity,
                host,
                python,
                "-I",
                "-m",
                "ambient.remote",
                "serve",
            ],
            retention_days=retention_days,
        )

    def _call(self, request):
        wire = json.dumps(request, allow_nan=False, separators=(",", ":")).encode()
        if len(wire) >= LIMIT:
            raise ValueError("request_too_large")
        proc = subprocess.run(
            self.argv,
            input=wire,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if len(proc.stdout) > LIMIT:
            raise ValueError("response_too_large")
        return json.loads(proc.stdout)

    def select(self, store, owner, event, rules):
        if event.type not in REMOTE_EVENTS or time.monotonic() < self.next_attempt:
            return None
        owner_id = store.token("remote-owner:" + owner)
        eid = store.token("remote-event:" + owner + ":" + event.id)
        # Descriptions, actions, query strings, sensor names, user IDs and images
        # never cross this boundary. Only typed routing data reaches Debian.
        request = {
            "v": 1,
            "owner": owner_id,
            "days": self.retention_days,
            "event": {
                "id": eid,
                "type": event.type,
                "at": event.at,
                "confidence": event.confidence,
                "after_absence": event.data.get("after_absence") is True,
            },
            "rules": [
                {
                    "id": r["id"],
                    "trigger": r["trigger"],
                    "created_at": r["created_at"],
                    "expires_at": r["expires_at"],
                    "confidence": r["conditions"].get("min_confidence", 0),
                    "after_absence": r["conditions"].get("after_absence", False),
                }
                for r in rules
            ],
        }
        try:
            reply = self._call(request)
            if (
                not isinstance(reply, dict)
                or reply.keys() != {"v", "event", "candidates"}
                or reply["v"] != 1
                or reply["event"] != eid
            ):
                raise ValueError("invalid_response")
            candidates = reply["candidates"]
            if (
                not isinstance(candidates, list)
                or len(candidates) > len(rules)
                or not all(_strict_id(i, HEX16) for i in candidates)
                or set(candidates) - {r["id"] for r in rules}
            ):
                raise ValueError("unknown_remote_candidate")
        except (OSError, subprocess.SubprocessError, ValueError, TypeError):
            self.online = False
            self.next_attempt = time.monotonic() + 30
            return None
        self.online = True
        return set(candidates)


def _root():
    return Path(
        os.environ.get(
            "AGATA_AMBIENT_REMOTE_HOME", Path.home() / ".local/state/agata-ambient"
        )
    )


def _check(request, now):
    if not isinstance(request, dict) or request.keys() != {
        "v",
        "owner",
        "days",
        "event",
        "rules",
    }:
        raise ValueError("invalid_payload")
    if request["v"] != 1 or not _strict_id(request["owner"], HEX64):
        raise ValueError("invalid_owner")
    if type(request["days"]) is not int or not 1 <= request["days"] <= 30:
        raise ValueError("retention")
    event, rules = request["event"], request["rules"]
    if not isinstance(event, dict) or event.keys() != {
        "id",
        "at",
        "type",
        "confidence",
        "after_absence",
    }:
        raise ValueError("invalid_event")
    if (
        not _strict_id(event["id"], HEX64)
        or event["type"] not in REMOTE_EVENTS
        or not _unix_number(event["at"])
        or not -1 <= now - event["at"] < MAX_AGE
        or not _unix_number(event["confidence"])
        or event["confidence"] > 1
        or type(event["after_absence"]) is not bool
    ):
        raise ValueError("stale_or_invalid_event")
    if not isinstance(rules, list) or len(rules) > 256:
        raise ValueError("rule_count")
    for rule in rules:
        if not isinstance(rule, dict) or rule.keys() != {
            "id",
            "trigger",
            "confidence",
            "after_absence",
            "created_at",
            "expires_at",
        }:
            raise ValueError("invalid_rule")
        if (
            not _strict_id(rule["id"], HEX16)
            or rule["trigger"] not in TRIGGERS
            or not _unix_number(rule["created_at"])
            or not _unix_number(rule["expires_at"])
            or rule["created_at"] >= rule["expires_at"]
            or not _unix_number(rule["confidence"])
            or rule["confidence"] > 1
            or type(rule["after_absence"]) is not bool
        ):
            raise ValueError("invalid_rule_fields")


def consume(request, *, root=None, clock=time.time):
    now = clock()
    _check(request, now)
    owner = request["owner"]
    store = Store((root if root is not None else _root()) / owner, clock=clock)
    e = request["event"]
    event = Event(
        e["id"],
        e["type"],
        "windows",
        e["at"],
        e["confidence"],
        e["type"],
        {"after_absence": e["after_absence"]},
    )
    with store.db(write=True) as db:
        # Atomic mirror snapshot, receipt and decision. There is no replay queue.
        seen = db.execute("SELECT 1 FROM events WHERE id=?", (event.id,)).fetchone()
        candidates = []
        if not seen:
            from dataclasses import asdict

            db.execute(
                "INSERT INTO events VALUES (?,?,?)",
                (event.id, event.at, store.seal(asdict(event), "event:" + event.id)),
            )
            for key, value in (("rules", request["rules"]), ("days", request["days"])):
                db.execute(
                    "INSERT OR REPLACE INTO local_state VALUES (?,?)",
                    (store.token(key), store.seal(value, "state:" + key)),
                )
            candidates = [
                r["id"]
                for r in request["rules"]
                if r["trigger"] == event.type
                and r["created_at"] <= event.at
                and now < r["expires_at"]
                and event.at < r["expires_at"]
                and event.confidence >= r["confidence"]
                and (not r["after_absence"] or event.data["after_absence"])
            ]
    store.prune(request["days"])
    return {"v": 1, "event": event.id, "candidates": candidates}


def prune():
    root = _root()
    if not root.is_dir():
        return
    for directory in root.iterdir():
        if (
            _strict_id(directory.name, HEX64)
            and not directory.is_symlink()
            and directory.is_dir()
        ):
            store = Store(directory)
            days = store.get("days", 7)
            store.prune(days)
            # Remove obsolete mirror content even if the laptop never reconnects.
            now = store.clock()
            with store.db(write=True) as db:
                row = db.execute(
                    "SELECT body FROM local_state WHERE key=?", (store.token("rules"),)
                ).fetchone()
                if row:
                    active = [
                        r
                        for r in store.read(row[0], "state:rules")
                        if r["expires_at"] > now
                    ]
                    db.execute(
                        "UPDATE local_state SET body=? WHERE key=?",
                        (store.seal(active, "state:rules"), store.token("rules")),
                    )


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["prune"]:
        prune()
        return 0
    if argv != ["serve"]:
        return 2
    try:
        wire = sys.stdin.buffer.read(LIMIT + 1)
        if len(wire) > LIMIT:
            return 2
        reply = consume(json.loads(wire))
        sys.stdout.write(json.dumps(reply, separators=(",", ":")))
    except (ValueError, TypeError, KeyError, OSError):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
