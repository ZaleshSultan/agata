"""Local synchronous bus, typed condition evaluation and crash-conservative execution."""

from __future__ import annotations

import json
import logging
import math
import re
import threading
from functools import partial
from uuid import uuid4

from filelock import FileLock, Timeout

from .media_request import MEDIA_TYPES, valid_media
from .presence import Presence
from .store import Event, Store

log = logging.getLogger(__name__)
NAME = re.compile(r"[a-z][a-z0-9_]{0,31}\.[a-z][a-z0-9_]{0,47}")
TRIGGERS = frozenset(
    {
        "owner.arrived_home",
        "owner.left_home",
        "owner.entered_room",
        "owner.left_room",
        "presence.person_detected",
        "vision.motion_detected",
        "vision.scene_changed",
        "vision.object_appeared",
        "vision.object_missing",
        "vision.door_opened",
        "vision.door_closed",
        "vision.object_moved",
        "camera.connected",
        "camera.disconnected",
        "desktop.available",
        "desktop.unavailable",
        "lifeos.deadline_approaching",
    }
)
SIMPLE = {
    "greet",
    "speak_reminders",
    "lifeos_brief",
    "away_summary",
    "stop_observation",
}
MAX_AGE = 60


def _string(value, size=256):
    return (
        isinstance(value, str)
        and 0 < len(value.strip()) <= size
        and all(ord(c) >= 32 for c in value)
    )


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _validate(rule):
    if not _string(rule["description"], 512) or rule["trigger"] not in TRIGGERS:
        raise ValueError("invalid_rule")
    conditions = rule["conditions"]
    if not isinstance(conditions, dict) or conditions.keys() - {
        "after_absence",
        "after_room_absence",
        "min_confidence",
    }:
        raise ValueError("invalid_conditions")
    if type(conditions.get("after_absence", False)) is not bool:
        raise ValueError("invalid_after_absence")
    if type(conditions.get("after_room_absence", False)) is not bool or (
        conditions.get("after_room_absence") and rule["trigger"] != "owner.entered_room"
    ):
        raise ValueError("invalid_after_room_absence")
    confidence = conditions.get("min_confidence", 0)
    if not _number(confidence) or not 0 <= confidence <= 1:
        raise ValueError("invalid_min_confidence")
    if type(rule["repeat"]) is not bool or not _number(rule["expires_at"]):
        raise ValueError("invalid_rule_policy")
    actions = rule["actions"]
    if not isinstance(actions, list) or not 1 <= len(actions) <= 12:
        raise ValueError("invalid_actions")
    for action in actions:
        if not isinstance(action, dict) or not isinstance(action.get("type"), str):
            raise TypeError("invalid_action")
        kind = action["type"]
        if kind in SIMPLE and set(action) == {"type"}:
            continue
        if valid_media(action):
            continue
        if (
            kind == "open_app"
            and set(action) == {"type", "app"}
            and _string(action["app"])
        ):
            from tools.system_control import ALLOWED_APPS

            if action["app"] in ALLOWED_APPS:
                continue
        raise ValueError("action_not_allowed")


def _ok(result):
    return result is True or (isinstance(result, dict) and result.get("ok") is True)


class Engine:
    def __init__(self, store: Store, owner: str, execute=None, remote=None):
        if not _string(str(owner)):
            raise ValueError("owner_required")
        self.store, self.owner, self.execute = store, str(owner), execute
        self.remote = remote
        self.started = store.clock()
        self.presence = Presence(store, self.owner)
        self._subscribers = []
        self._signals = threading.RLock()
        self._execution_lock = FileLock(
            str(store.root / "dispatch.lock"), timeout=MAX_AGE
        )
        try:
            with self._execution_lock.acquire(timeout=0):
                self._recover()
        except Timeout:
            pass  # A live process still owns the physical action.

    def _recover(self):
        with self.store.db(write=True) as db:
            for rule in self.store.rules(db, self.owner):
                if rule["status"] == "running":
                    rule.update(
                        status="interrupted",
                        last_result={
                            **rule["last_result"],
                            "ok": False,
                            "reason": "outcome_unknown",
                        },
                    )
                    self.store.write_rule(db, rule)

    def subscribe(self, callback):
        self._subscribers.append(callback)
        return lambda: self._subscribers.remove(callback)

    def emit(
        self,
        type,
        source,
        confidence,
        description,
        *,
        data=None,
        at=None,
        event_id=None,
    ):
        if type.startswith(("owner.", "automation.")) or type in {
            "presence.unknown",
            "presence.baseline_confirmed",
            "presence.entry_wait_ready",
        }:
            raise ValueError("reserved_event")
        return self._publish(type, source, confidence, description, data, at, event_id)

    def _publish(
        self, kind, source, confidence, description, data=None, at=None, event_id=None
    ):
        now = self.store.clock()
        at = now if at is None else at
        if not _number(at) or at < self.started or not -1 <= now - at < MAX_AGE:
            return None
        if (
            not NAME.fullmatch(kind)
            or not _string(source, 100)
            or not _string(description, 1024)
        ):
            raise ValueError("invalid_event")
        if not _number(confidence) or not 0 <= confidence <= 1:
            raise ValueError("invalid_confidence")
        if data is None:
            data = {}
        if not isinstance(data, dict):
            raise TypeError("invalid_event_data")
        encoded = json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True)
        if len(encoded) > 4096:
            raise ValueError("event_data_too_large")
        event_id = uuid4().hex if event_id is None else event_id
        if not _string(event_id, 100):
            raise ValueError("invalid_event_id")
        event = Event(
            event_id, kind, source, at, confidence, description, json.loads(encoded)
        )
        # Opposite edges reset deduplication immediately, including rapid camera recovery.
        group = {
            "camera.connected": "camera.signal",
            "camera.disconnected": "camera.signal",
            "desktop.available": "desktop.signal",
            "desktop.unavailable": "desktop.signal",
            "vision.door_opened": "door.signal",
            "vision.door_closed": "door.signal",
            "vision.object_missing": "object.signal",
            "vision.object_appeared": "object.signal",
            "owner.arrived_home": "home.signal",
            "owner.left_home": "home.signal",
            "owner.entered_room": "room.signal",
            "owner.left_room": "room.signal",
        }.get(kind, kind)
        subject = [
            data.get(k)
            for k in (
                "object",
                "label",
                "zone",
                "rule_id",
                "trip",
                "return_id",
                "direction",
                "crossing_pending",
                "event_id",
            )
        ]
        stream = json.dumps([self.owner, source, group, subject], sort_keys=True)
        if not self.store.append(
            event, stream, kind, 0 if kind.startswith("automation.") else 8
        ):
            return None
        for callback in tuple(self._subscribers):
            try:
                callback(event)
            except Exception as exc:  # noqa: BLE001 - isolate subscriber failures
                log.error("Ambient subscriber failed (%s)", exc.__class__.__name__)
        remote_candidates = None
        if self.remote is not None:
            remote_candidates = self.remote.select(
                self.store, self.owner, event, self.rules(active_only=True)
            )
        if self.execute and kind in TRIGGERS:
            self._dispatch(event, remote_candidates)
        return event

    def _derived(self, changes):
        return [
            self._publish(kind, "presence", confidence, description, data)
            for kind, confidence, description, data in changes
        ]

    def _presence_time(self, at):
        now = self.store.clock()
        at = now if at is None else at
        if not _number(at):
            raise ValueError("invalid_signal_time")
        return now, at

    def signal(self, kind, present, *, at=None, source=None):
        now, at = self._presence_time(at)
        with self._signals:
            changes = self.presence.signal(kind, present, now, at, source=source)
        return self._derived(changes)

    def crossing(self, direction, *, source="camera", at=None):
        now, at = self._presence_time(at)
        with self._signals:
            changes = self.presence.crossing(direction, source, now, at)
        return self._derived(changes)

    def prepare_room(self, *, at=None):
        now, at = self._presence_time(at)
        with self._signals:
            changes = self.presence.prepare_room(now, at)
        return self._derived(changes)

    def await_entry(self, camera, *, at=None):
        now, at = self._presence_time(at)
        with self._signals:
            changes = self.presence.await_entry(camera, now, at)
        return self._derived(changes)

    def leave_room(self, *, at=None, phone_required=False, expected_camera=None):
        now, at = self._presence_time(at)
        with self._signals:
            changes = self.presence.leave_room(
                now, at, phone_required=phone_required, expected_camera=expected_camera
            )
        return self._derived(changes)

    def confirm_return(self, *, at=None):
        now, at = self._presence_time(at)
        with self._signals:
            changes = self.presence.confirm_return(now, at)
        return self._derived(changes)

    def invalidate_camera(self, source=None, *, preserve_confirmed=False):
        with self._signals:
            self.presence.invalidate_camera(
                source, preserve_confirmed=preserve_confirmed
            )

    def tick(self):
        with self._signals:
            changes = self.presence.evaluate(self.store.clock())
        self._derived(changes)
        self.rules(active_only=True)

    def create(
        self,
        description,
        trigger,
        actions,
        *,
        conditions=None,
        repeat=False,
        expires_at=None,
        reuse_active=False,
    ):
        now = self.store.clock()
        if conditions is None:
            conditions = {"after_absence": trigger == "owner.entered_room"}
        rule = {
            "id": uuid4().hex[:16],
            "owner": self.owner,
            "description": description,
            "trigger": trigger,
            "actions": actions,
            "conditions": conditions,
            "repeat": repeat,
            "status": "active",
            "created_at": now,
            "expires_at": expires_at if expires_at is not None else now + 30 * 86400,
            "last_result": None,
        }
        _validate(rule)
        if rule["expires_at"] <= now:
            raise ValueError("expiration_must_be_future")
        with self.store.db(write=True) as db:
            if reuse_active:
                for previous in self.store.rules(db, self.owner):
                    if (
                        previous["status"] == "active"
                        and previous["expires_at"] > now
                        and previous["trigger"] == trigger
                        and previous["actions"] == actions
                        and previous["conditions"] == conditions
                        and previous["repeat"] == repeat
                    ):
                        return previous
            self.store.write_rule(db, rule)
        self._publish(
            "automation.created",
            "automation",
            1,
            "Автоматизация создана.",
            {"rule_id": rule["id"]},
        )
        return rule

    def _expire(self, db, rule):
        if (
            rule["status"] in ("active", "paused")
            and self.store.clock() >= rule["expires_at"]
        ):
            rule["status"] = "expired"
            self.store.write_rule(db, rule)

    def rules(self, active_only=False):
        with self.store.db(write=True) as db:
            rules = self.store.rules(db, self.owner)
            for rule in rules:
                self._expire(db, rule)
        return [r for r in rules if not active_only or r["status"] == "active"]

    def change(self, id, operation, **fields):
        with self.store.db(write=True) as db:
            rule = self.store.rule(db, self.owner, id)
            self._expire(db, rule)
            if rule["status"] not in ("active", "paused"):
                raise ValueError("rule_not_editable")
            if (
                operation == "edit"
                and fields
                and not fields.keys()
                - {
                    "description",
                    "trigger",
                    "actions",
                    "conditions",
                    "repeat",
                    "expires_at",
                }
            ):
                rule.update(fields)
                _validate(rule)
                if rule["expires_at"] <= self.store.clock():
                    raise ValueError("expiration_must_be_future")
            elif not fields and (operation, rule["status"]) in {
                ("pause", "active"),
                ("resume", "paused"),
                ("cancel", "active"),
                ("cancel", "paused"),
            }:
                rule["status"] = {
                    "pause": "paused",
                    "resume": "active",
                    "cancel": "cancelled",
                }[operation]
            else:
                raise ValueError("invalid_rule_change")
            self.store.write_rule(db, rule)
        self._publish(
            "automation.changed",
            "automation",
            1,
            "Настройки автоматизации изменены.",
            {"rule_id": id, "operation": operation},
        )
        return rule

    def _eligible(self, rule, event):
        now = self.store.clock()
        cond = rule["conditions"]
        if (
            rule["status"] != "active"
            or rule["trigger"] != event.type
            or not rule["created_at"] <= event.at < rule["expires_at"]
            or now >= rule["expires_at"]
            or now - event.at >= MAX_AGE
            or event.confidence < cond.get("min_confidence", 0)
            or (cond.get("after_absence") and not event.data.get("after_absence"))
            or (
                cond.get("after_room_absence")
                and (
                    not event.data.get("after_room_absence")
                    or not _number(event.data.get("crossed_at"))
                    or event.data["crossed_at"] < rule["created_at"]
                )
            )
        ):
            return False
        if cond.get("after_absence") and event.type not in (
            "owner.arrived_home",
            "owner.entered_room",
        ):
            return False
        if (
            event.type.startswith("owner.")
            and event.data.get("trip")
            and (
                not self.presence.trip or self.presence.trip["id"] != event.data["trip"]
            )
        ):
            return False
        if event.type == "owner.entered_room" and (
            self.presence.state != "IN_ROOM"
            or not self.presence.room_cycle
            or event.data.get("return_id") != self.presence.room_cycle["id"]
        ):
            return False
        if any(a["type"] != "stop_observation" for a in rule["actions"]):
            return self._personal_allowed(event)
        return True

    def _personal_allowed(self, event):
        return self.presence.state in ("IN_ROOM", "HOME") and (
            not self.presence.room_pending or event.type == "owner.arrived_home"
        )

    def greet_once(self, event, fn):
        cycle = event.data.get("return_id") or event.data.get("trip") or event.id
        key = "greet:" + self.owner + ":" + cycle
        with self.store.db(write=True) as db:
            if not self.store.receipt(key, db):
                return {
                    "ok": self.store.receipt_ok(key, db),
                    "reason": "already_claimed",
                }
        result = fn()
        self.store.finish_receipt(key, _ok(result))
        return result

    def _dispatch(self, event, remote_candidates):
        candidates = [
            r["id"]
            for r in self.rules(active_only=True)
            if (remote_candidates is None or r["id"] in remote_candidates)
            and self._eligible(r, event)
        ]
        if not candidates:
            return
        try:
            with self._execution_lock:
                for ident in candidates:
                    self._run(ident, event)
        except Timeout:
            log.warning("Ambient dispatch timed out")

    def _run(self, ident, event):
        with self.store.db(write=True) as db:
            rule = self.store.rule(db, self.owner, ident)
            if not self._eligible(rule, event):
                return
            # Persist the claim BEFORE the first external side effect. After process death
            # the outcome is unknown, and replaying a desktop action would be unsafe.
            if not self.store.receipt("run:" + ident + ":" + event.id, db):
                return
            rule.update(
                status="running", last_result={"ok": None, "event_id": event.id}
            )
            self.store.write_rule(db, rule)

        self._publish(
            "automation.started",
            "automation",
            1.0,
            "Запущена автоматизация.",
            {"rule_id": ident, "event_id": event.id},
        )
        results = []
        for action in rule["actions"]:
            try:
                now = self.store.clock()
                if now >= rule["expires_at"] or now - event.at >= MAX_AGE:
                    result = {"ok": False, "reason": "deadline"}
                elif action[
                    "type"
                ] != "stop_observation" and not self._personal_allowed(event):
                    result = {"ok": False, "reason": "presence_unconfirmed"}
                elif action["type"] == "greet":
                    result = self.greet_once(event, partial(self.execute, action))
                else:
                    result = self.execute(action)
            except Exception as exc:  # noqa: BLE001 - journal adapter errors without exposing their messages
                result = {"ok": False, "reason": exc.__class__.__name__}
            record = {"type": action["type"], "ok": _ok(result)}
            if isinstance(result, dict):
                seconds = result.get("position_seconds")
                if (
                    action["type"] in MEDIA_TYPES
                    and record["ok"]
                    and _number(seconds)
                    and 0 < seconds <= 86400
                ):
                    record["position_seconds"] = round(seconds, 2)
                reason = (
                    result.get("reason") or result.get("error") or result.get("detail")
                )
                if _string(reason, 200):
                    record["reason"] = reason
            results.append(record)
            rule["last_result"]["actions"] = results
            with self.store.db(write=True) as db:
                self.store.write_rule(db, rule)
            if not record["ok"] and action["type"] not in {
                "speak_reminders",
                "lifeos_brief",
                "away_summary",
            }:
                break
        success = all(x["ok"] for x in results)
        outcome = {
            "ok": success,
            "event_id": event.id,
            "at": self.store.clock(),
            "actions": results,
        }
        rule.update(
            status=(
                "active" if rule["repeat"] else ("completed" if success else "failed")
            ),
            last_result=outcome,
        )
        with self.store.db(write=True) as db:
            self.store.write_rule(db, rule)
        self._publish(
            "automation.completed" if success else "automation.failed",
            "automation",
            1.0,
            "Автоматизация выполнена."
            if success
            else "Автоматизация завершилась ошибкой.",
            {"rule_id": ident, "event_id": event.id, "actions": results},
        )
