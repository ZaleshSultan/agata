"""Owner presence. Anonymous direction, device continuity and owner statements have separate roles."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import ClassVar
from uuid import uuid4


@dataclass(frozen=True)
class Reading:
    present: bool
    at: float
    since: float
    rose: float | None = None
    source: str | None = None


@dataclass(frozen=True)
class Crossing:
    direction: str
    at: float
    camera: str


@dataclass
class EntryWait:
    """Volatile observations for a request made before a departure was witnessed."""

    camera: str
    id: str
    started: float
    empty_since: float | None = None
    last_empty: float | None = None
    ready_at: float | None = None

    def reset(self):
        self.empty_since = self.last_empty = self.ready_at = None


class Presence:
    TTL: ClassVar[dict[str, int]] = {
        "wifi": 90,
        "bluetooth": 90,
        "entrance": 30,
        "door": 45,
        "session": 90,
        "manual": 120,
        "room": 60,
    }
    RADIOS = frozenset({"wifi", "bluetooth"})
    DEPARTURE_HOLD = 25
    DEVICE_ABSENCE = 6
    FUSION_WINDOW = 30
    BASELINE_WINDOW = 90

    def __init__(self, store, owner):
        self.store = store
        self.key = "presence:context:" + owner
        context = store.get(self.key)
        if context is None:
            # Original installations kept only a home trip. Preserve a pending rule,
            # but never restore an observation, an identity proof or a pending crossing.
            self.trip = store.get("presence:trip:" + owner)
            self.room_cycle = (
                None
                if not self.trip
                else {
                    "id": self.trip["id"],
                    "at": self.trip["at"],
                    "scope": "home",
                    "entered": self.trip["entered"],
                }
            )
        else:
            self.trip = context["trip"]
            self.room_cycle = context["room"]
        self.state = "UNKNOWN"
        self.readings: dict[str, Reading] = {}
        self.last_seen: dict[str, float] = {}
        self.started = store.clock()
        self._owner_room_at = None
        self._owner_camera = None
        self._baseline_at = None
        self._step_up = None
        self._cross = None
        self._last_cross_at = {}
        self._notice_times = {}
        self.entry_wait: EntryWait | None = None

    def _save(self):
        self.store.set(self.key, {"trip": self.trip, "room": self.room_cycle})

    @property
    def room_pending(self):
        return bool(self.room_cycle and not self.room_cycle["entered"])

    @property
    def awaiting_empty(self):
        return self.entry_wait is not None and self.entry_wait.ready_at is None

    @property
    def entry_wait_ready(self):
        return self.entry_wait is not None and self.entry_wait.ready_at is not None

    @property
    def awaiting_room_confirmation(self):
        return (
            (self.room_pending or self.entry_wait_ready)
            and self._cross is not None
            and self._cross.direction == "in"
            and self._step_up is None
            and self._is_current(self._cross.at, self.store.clock(), self.FUSION_WINDOW)
        )

    @property
    def return_id(self):
        if self.entry_wait is not None:
            return self.entry_wait.id
        return self.room_cycle["id"] if self.room_pending else None

    def _event(self, kind, confidence, description, *, evidence=(), **data):
        data.update(
            state=self.state,
            trip=self.trip["id"] if self.trip else None,
            return_id=self.room_cycle["id"]
            if kind in {"owner.entered_room", "owner.arrived_home"} and self.room_cycle
            else self.return_id,
            absence_scope="room"
            if self.entry_wait
            else self.room_cycle["scope"]
            if self.room_cycle
            else None,
            evidence=sorted(set(evidence)),
        )
        return kind, confidence, description, data

    def _is_current(self, at, now, ttl):
        return self.started <= at <= now + 1 and now - at < ttl

    def _recent_radios(self, now):
        return {
            k
            for k in self.RADIOS
            if k in self.readings
            and self.readings[k].present
            and self._is_current(self.readings[k].at, now, self.FUSION_WINDOW)
        }

    def _reset_after_departure(self):
        self.readings = {
            k: Reading(v.present, v.at, v.since)
            for k, v in self.readings.items()
            if k in self.RADIOS
        }
        self._owner_room_at = self._baseline_at = self._step_up = self._cross = None
        self._owner_camera = None
        self.entry_wait = None
        self._notice_times.clear()

    def leave_room(
        self, now, at, *, camera=None, phone_required=False, expected_camera=None
    ):
        if not self._is_current(at, now, self.FUSION_WINDOW):
            return []
        if expected_camera is not None and (
            not isinstance(expected_camera, str)
            or not re.fullmatch(r"[a-zA-Z0-9_-]{1,40}", expected_camera)
        ):
            raise ValueError("invalid_camera_id")
        confirmed_home = self.state in ("IN_ROOM", "HOME")
        if self.room_pending:
            # Repeating "I've left" invalidates any intervening candidate but keeps
            # the cycle ID, home/room scope and one-shot receipts.
            self._reset_after_departure()
            self.room_cycle["at"] = at
            if phone_required:
                self.room_cycle["phone_required"] = True
            if expected_camera and not self.room_cycle.get("camera"):
                self.room_cycle["camera"] = expected_camera
            self._save()
            return []
        expected_camera = camera or expected_camera or self._owner_camera
        phones = self._recent_radios(now)
        identity_at = self._owner_room_at
        self._reset_after_departure()
        self.state = "HOME" if confirmed_home else "UNKNOWN"
        self.room_cycle = {
            "id": uuid4().hex,
            "at": at,
            "scope": "room",
            "entered": False,
            "camera": expected_camera,
            "phone_required": phone_required or bool(phones) or camera is not None,
            "known_home": confirmed_home,
        }
        self._save()
        proof = (
            ["owner.declaration"]
            if camera is None
            else ["camera.person", "camera.entry_crossed", "owner.recent_in_room"]
        )
        return [
            self._event(
                "owner.left_room",
                0.97,
                "Подтверждён выход владельца из комнаты.",
                evidence=[*proof, *phones],
                direction="out" if camera else None,
                camera=camera,
                crossed_at=at if camera else None,
                identity_at=identity_at,
            )
        ]

    def _away(self, now, *, declared):
        same_absence = (
            self.trip
            and not self.trip["arrived"]
            and self.room_pending
            and self.room_cycle["scope"] == "home"
        )
        confirmed_room = self._owner_room_at is not None
        self.state = "AWAY"
        if same_absence and not declared:
            return []
        self._reset_after_departure()
        if same_absence:
            self.trip["at"] = self.room_cycle["at"] = now
            self._save()
            return []
        self.trip = {"id": uuid4().hex, "at": now, "arrived": False, "entered": False}
        self.room_cycle = {
            "id": self.trip["id"],
            "at": now,
            "scope": "home",
            "entered": False,
        }
        self._save()
        proof = (
            ["owner.declaration"] if declared else ["wifi.absent", "bluetooth.absent"]
        )
        events = [
            self._event(
                "owner.left_home",
                0.97,
                "Подтверждено отсутствие владельца.",
                evidence=proof,
            )
        ]
        if confirmed_room:
            events.insert(
                0,
                self._event(
                    "owner.left_room", 0.96, "Владелец покинул комнату.", evidence=proof
                ),
            )
        return events

    def prepare_room(self, now, at):
        if not self._is_current(at, now, self.FUSION_WINDOW):
            return []
        self._baseline_at = at
        self.entry_wait = None
        self._owner_camera = None
        self._owner_room_at = self._cross = self._step_up = None
        self.state = "UNKNOWN"
        return self.evaluate(now)

    def await_entry(self, camera, now, at):
        if not isinstance(camera, str) or not re.fullmatch(
            r"[a-zA-Z0-9_-]{1,40}", camera
        ):
            raise ValueError("invalid_camera_id")
        if (
            self.room_pending
            or self.entry_wait
            or self._baseline_at is not None
            or self._owner_camera == camera
            and self._owner_room_at is not None
            and self._is_current(self._owner_room_at, now, self.BASELINE_WINDOW)
            or not self._is_current(at, now, self.FUSION_WINDOW)
        ):
            return []
        self.entry_wait = EntryWait(camera, uuid4().hex, at)
        self._cross = self._step_up = None
        return []

    def _observe_empty_entry(self, present, at):
        wait = self.entry_wait
        if wait is None or at < wait.started:
            return []
        if present is not False:
            wait.empty_since = None
            return []
        if wait.last_empty is not None and at - wait.last_empty > 12:
            wait.reset()
        if wait.empty_since is None:
            wait.empty_since = at
        wait.last_empty = at
        if wait.ready_at is not None or at - wait.empty_since < 2:
            return []
        wait.ready_at = at
        return [
            self._event(
                "presence.entry_wait_ready",
                0.9,
                "У входа никого. Ожидаю проход внутрь.",
                evidence=["camera.empty"],
                camera=wait.camera,
                empty_since=wait.empty_since,
            )
        ]

    def confirm_return(self, now, at):
        if (
            not (self.room_pending or self.entry_wait_ready)
            or not self._cross
            or self._cross.direction != "in"
            or at < self._cross.at
            or not self._is_current(at, now, self.FUSION_WINDOW)
            or now - self._cross.at >= self.FUSION_WINDOW
        ):
            return []
        self._step_up = at
        return self.evaluate(now)

    def invalidate_camera(
        self, camera=None, *, preserve_confirmed=False, empty_sample=False
    ):
        if self.entry_wait and not empty_sample:
            if camera is None:
                self.entry_wait = None
            elif self.entry_wait.camera == camera:
                self.entry_wait.reset()
        if camera is None:
            self._baseline_at = None
        room = self.readings.get("room")
        if room and (camera is None or room.source == camera):
            self.readings.pop("room", None)
        if not preserve_confirmed and (camera is None or self._owner_camera == camera):
            self._owner_room_at = None
            self._owner_camera = None
        if self._cross and (camera is None or self._cross.camera == camera):
            self._cross = self._step_up = None
        if self.state == "IN_ROOM" and self._owner_room_at is None:
            self.state = "UNKNOWN"

    def crossing(self, direction, camera, now, at):
        if (
            direction not in ("in", "out")
            or not isinstance(camera, str)
            or not re.fullmatch(r"[a-zA-Z0-9_-]{1,40}", camera)
        ):
            raise ValueError("invalid_camera_crossing")
        if not self._is_current(
            at, now, self.FUSION_WINDOW
        ) or at < self._last_cross_at.get(camera, self.started):
            return []
        self._last_cross_at[camera] = at
        if self.room_pending and at < self.room_cycle["at"]:
            return []
        bound = (
            self.room_cycle.get("camera") if self.room_pending else self._owner_camera
        )
        if self.entry_wait:
            bound = self.entry_wait.camera
        if bound and bound != camera:
            return []
        if direction == "out":
            self._cross = self._step_up = None
            if (
                self._owner_room_at is not None
                and self._owner_camera == camera
                and 0 <= at - self._owner_room_at <= self.BASELINE_WINDOW
            ):
                return self.leave_room(now, at, camera=camera)
            self.readings.pop("room", None)
            self._owner_room_at = None
            self.state = "UNKNOWN"
            return []
        # The tracker produces this event only for a continuous single PERSON track
        # crossing the calibrated boundary. Merely standing inside the polygon cannot call this path.
        if self.entry_wait and (
            self.entry_wait.ready_at is None
            or at <= self.entry_wait.ready_at
            or not self._is_current(self.entry_wait.last_empty, now, self.FUSION_WINDOW)
        ):
            return []
        self._cross = Crossing(direction, at, camera)
        self._step_up = None
        self.readings["room"] = Reading(True, at, at, source=camera)
        return self.evaluate(now, candidate=True)

    def signal(self, kind, present, now, at, *, source=None):
        if kind not in self.TTL or (present is not None and type(present) is not bool):
            raise ValueError("invalid_presence_signal")
        key = (kind, source or "camera") if kind == "room" else kind
        latest = self.last_seen.get(key, self.started)
        observations = []
        if kind == "room":
            latest = max(
                latest, self._last_cross_at.get(source or "camera", self.started)
            )
        if not self._is_current(at, now, self.TTL[kind]) or at < latest:
            return []
        if kind == "room":
            source = source or "camera"
            if not isinstance(source, str) or not re.fullmatch(
                r"[a-zA-Z0-9_-]{1,40}", source
            ):
                raise ValueError("invalid_camera_id")
            bound = self._cross.camera if self._cross else self._owner_camera
            if self.room_pending:
                bound = self.room_cycle.get("camera") or bound
            if self.entry_wait:
                bound = self.entry_wait.camera
            if bound and source != bound:
                return []
            prev = self.readings.get("room")
            if (
                present
                and self._owner_camera == source
                and self._owner_room_at is not None
                and (
                    prev
                    and prev.present
                    and 0 <= at - prev.at <= 20
                    and self._is_current(self._owner_room_at, now, self.BASELINE_WINDOW)
                    and self._recent_radios(now)
                )
            ):
                self._owner_room_at = at
            if present is not True:
                self.invalidate_camera(source, empty_sample=present is False)
            observations = self._observe_empty_entry(present, at)
        self.last_seen[key] = at
        if present is None:
            self.readings.pop(kind, None)
        else:
            previous = self.readings.get(kind)
            continuous = previous and 0 <= at - previous.at < self.TTL[kind]
            same = continuous and previous.present == present
            rose = previous.rose if same else None
            # A dropout on one transport of a phone still seen on another
            # cannot serve as identity evidence for the person at the threshold.
            if (
                kind in self.RADIOS
                and present
                and continuous
                and not previous.present
                and at - previous.since >= self.DEVICE_ABSENCE
                and (not self.room_pending or previous.at >= self.room_cycle["at"])
                and not (self._recent_radios(now) - {kind})
            ):
                rose = at
            self.readings[kind] = Reading(
                present, at, previous.since if same else at, rose, source
            )
        if kind == "manual" and present is False:
            return self._away(now, declared=True)
        if (
            kind == "manual"
            and present
            and self.room_pending
            and self.room_cycle["scope"] == "home"
        ):
            confirmed = self.confirm_return(now, at)
            if confirmed:
                return confirmed
        if kind == "room" and present is False:
            self._cross = self._step_up = None
        return observations + self.evaluate(
            now, candidate=kind in ("room", "entrance") and present is True
        )

    def _entered(self, now, evidence):
        waited = self.entry_wait
        if waited:
            self.room_cycle = {
                "id": waited.id,
                "at": waited.ready_at,
                "scope": "room",
                "entered": False,
                "camera": waited.camera,
                "phone_required": True,
            }
            self.entry_wait = None
        home_return = self.room_cycle["scope"] == "home"
        events = []
        self.state = "IN_ROOM"
        self._owner_room_at = now
        self._owner_camera = self._cross.camera
        self.room_cycle["entered"] = True
        if home_return:
            if not self.trip["arrived"]:
                self.trip["arrived"] = True
                events.append(
                    self._event(
                        "owner.arrived_home",
                        0.95,
                        "Возвращение владельца подтверждено.",
                        evidence=evidence,
                        after_absence=True,
                    )
                )
            self.trip["entered"] = True
        self._save()
        events.append(
            self._event(
                "owner.entered_room",
                0.96,
                "Подтверждено возвращение владельца в комнату.",
                evidence=evidence,
                camera=self._cross.camera,
                direction="in",
                crossed_at=self._cross.at,
                phone_at={k: self.readings[k].at for k in self._recent_radios(now)},
                identity_at=self._step_up
                if self._step_up is not None
                else max(
                    (
                        self.readings[k].rose
                        for k in self._recent_radios(now)
                        if self.readings[k].rose is not None
                    ),
                    default=None,
                ),
                after_absence=home_return,
                after_room_absence=True,
                **({"entry_wait_ready_at": waited.ready_at} if waited else {}),
            )
        )
        self._step_up = self._cross = None
        return events

    def _request(self, now, candidate):
        actionable = (
            self.room_pending or self.entry_wait_ready
        ) and self._cross is not None
        if (
            not candidate
            or now - self._notice_times.get(actionable, float("-inf"))
            < self.FUSION_WINDOW
        ):
            return []
        self._notice_times[actionable] = now
        return [
            self._event(
                "presence.unknown",
                0.4,
                "Нужно подтверждение владельца после пересечения входа."
                if actionable
                else "В зоне есть человек. Личность не установлена.",
                confirmation_requested=actionable,
                crossing_pending=actionable,
            )
        ]

    def evaluate(self, now, *, candidate=False):
        fresh = {
            k: v
            for k, v in self.readings.items()
            if self._is_current(v.at, now, self.TTL[k])
        }
        yes, no = (
            {k for k, v in fresh.items() if v.present},
            {k for k, v in fresh.items() if not v.present},
        )
        phones = self._recent_radios(now)
        room = fresh.get("room")
        if self._cross and now - self._cross.at >= self.FUSION_WINDOW:
            self._cross = self._step_up = None

        if (
            self._baseline_at is not None
            and now - self._baseline_at < self.BASELINE_WINDOW
        ):
            if phones and room and room.present and 0 <= now - room.at < 15:
                self._owner_room_at, self._baseline_at = now, None
                self._owner_camera = room.source
                self._step_up = self._cross = None
                self.state = "IN_ROOM"
                if self.room_cycle:
                    self.room_cycle["entered"] = True
                if self.trip:
                    self.trip.update(arrived=True, entered=True)
                self._save()
                return [
                    self._event(
                        "presence.baseline_confirmed",
                        0.96,
                        "Исходное присутствие владельца подтверждено.",
                        evidence=["owner.in_room", "camera.person", *phones],
                        camera=room.source,
                    )
                ]
            self.state = "UNKNOWN"
            return []
        self._baseline_at = None

        if self.entry_wait:
            if self._cross and self._step_up is not None and phones:
                return self._entered(
                    now,
                    [
                        "camera.empty",
                        "camera.person",
                        "camera.entry_crossed",
                        "owner.confirmation",
                        *phones,
                    ],
                )
            if (
                self.entry_wait_ready
                and not self._cross
                and not self._is_current(
                    self.entry_wait.last_empty, now, self.FUSION_WINDOW
                )
            ):
                self.entry_wait.reset()
            self.state = "UNKNOWN"
            return self._request(now, candidate)

        if (
            self.RADIOS <= no
            and all(now - fresh[k].since >= self.DEPARTURE_HOLD for k in self.RADIOS)
            and not ({"manual", "room", "session", "entrance"} & yes)
        ):
            return self._away(now, declared=False)

        if self.room_pending:
            start = self.room_cycle["at"]
            edges = {
                k
                for k in phones
                if fresh[k].rose is not None
                and fresh[k].rose >= start
                and now - fresh[k].rose < self.FUSION_WINDOW
            }
            explicit = "manual" in yes and fresh["manual"].at >= start
            if self._cross:
                if edges or (
                    self._step_up is not None
                    and (phones or not self.room_cycle.get("phone_required"))
                ):
                    proof = ["camera.person", "camera.entry_crossed", *phones]
                    proof += (
                        ["owner.confirmation"]
                        if self._step_up is not None
                        else [k + ".returned" for k in edges]
                    )
                    return self._entered(now, proof)
                self.state = "UNKNOWN"
                return self._request(now, True)
            if self.room_cycle["scope"] == "home":
                home_proof = (edges or explicit) and (
                    "door" in yes or bool(phones) and explicit or len(phones) == 2
                )
                if home_proof and not self.trip["arrived"]:
                    self.state = "HOME"
                    self.trip["arrived"] = True
                    self._save()
                    return [
                        self._event(
                            "owner.arrived_home",
                            0.93,
                            "Возвращение домой подтверждено.",
                            evidence=[
                                *phones,
                                *(["owner.confirmation"] if explicit else []),
                                *(["door"] if "door" in yes else []),
                            ],
                            after_absence=True,
                        )
                    ]
                if self.trip["arrived"] and (phones or explicit):
                    self.state = "HOME"
                elif edges or explicit:
                    self.state = "ARRIVING"
                elif not ({"room", "entrance", "session", "door"} & yes) and (
                    self.RADIOS <= no
                    or self.state == "AWAY"
                    and now - start < self.TTL["manual"]
                ):
                    self.state = "AWAY"
                else:
                    self.state = "UNKNOWN"
            else:
                self.state = (
                    "HOME"
                    if phones
                    and (
                        explicit
                        or self.room_cycle.get("known_home")
                        and now - start < self.BASELINE_WINDOW
                    )
                    and not candidate
                    and "room" not in yes
                    else "UNKNOWN"
                )
            return self._request(now, candidate)

        active = "manual" in yes or bool(phones)
        if (
            self._owner_room_at is not None
            and now - self._owner_room_at < self.BASELINE_WINDOW
            and (phones or "manual" in yes or "room" in yes)
        ):
            self.state = "IN_ROOM" if not ({"room", "session"} <= no) else "UNKNOWN"
        elif "manual" in yes and "session" in yes:
            self.state = "IN_ROOM"
            self._owner_room_at = now
        elif active and (
            "manual" in yes and (phones or "door" in yes) or phones and "session" in yes
        ):
            self.state = "HOME"
        else:
            self.state = "UNKNOWN"
        return self._request(now, candidate and self.state == "UNKNOWN")
