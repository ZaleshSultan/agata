"""Directed, finite doorway threshold, calibrated in the current camera image."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from numbers import Real


def _point(value):
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError("Укажи точку на изображении.")
    if any(type(v) not in (int, float) or not 0 <= v <= 1 for v in value):
        raise ValueError("Точка должна находиться в пределах кадра.")
    return tuple(float(v) for v in value)


@dataclass(frozen=True)
class EntryGate:
    start: tuple
    end: tuple
    inside: tuple
    anchor: str = "feet"

    @classmethod
    def parse(cls, value):
        if (
            not isinstance(value, dict)
            or set(value) - {"line", "inside", "anchor"}
            or not {"line", "inside"} <= value.keys()
        ):
            raise ValueError("Для входа нужны граница прохода и сторона комнаты.")
        line = value["line"]
        if not isinstance(line, (tuple, list)) or len(line) != 2:
            raise ValueError("Отметь два края прохода.")
        anchor = value.get("anchor", "feet")
        if anchor not in ("feet", "center"):
            raise ValueError("Выбери ступни или центр видимой фигуры.")
        gate = cls(_point(line[0]), _point(line[1]), _point(value["inside"]), anchor)
        if math.dist(gate.start, gate.end) < 0.08:
            raise ValueError("Отметь края прохода дальше друг от друга.")
        if abs(gate.distance(gate.inside)) < 0.045:
            raise ValueError("Отметь точку глубже внутри комнаты, дальше от линии.")
        return gate

    def value(self):
        value = {
            "line": [list(self.start), list(self.end)],
            "inside": list(self.inside),
        }
        if self.anchor != "feet":
            value["anchor"] = self.anchor
        return value

    def position(self, box):
        y = box[3] if self.anchor == "feet" else (box[1] + box[3]) / 2
        return (box[0] + box[2]) / 2, y

    def distance(self, point):
        ax, ay = self.start
        dx, dy = self.end[0] - ax, self.end[1] - ay
        return (dx * (point[1] - ay) - dy * (point[0] - ax)) / math.hypot(dx, dy)

    def side(self, point):
        distance = self.distance(point)
        if abs(distance) < 0.022:
            return 0
        return 1 if distance * self.distance(self.inside) > 0 else -1

    def crosses_segment(self, before, after):
        a, b = self.distance(before), self.distance(after)
        if a == b or a * b > 0:
            return False
        fraction = a / (a - b)
        hit = (
            before[0] + fraction * (after[0] - before[0]),
            before[1] + fraction * (after[1] - before[1]),
        )
        return self.within_span(hit)

    def within_span(self, point):
        dx, dy = self.end[0] - self.start[0], self.end[1] - self.start[1]
        along = ((point[0] - self.start[0]) * dx + (point[1] - self.start[1]) * dy) / (
            dx * dx + dy * dy
        )
        return 0 <= along <= 1


def gate_from_poses(door_box, room_box):
    """Build a finite perpendicular bisector from two observed person boxes."""
    centers, feet, sizes = [], [], []
    for box in (door_box, room_box):
        if (
            not isinstance(box, (tuple, list))
            or len(box) != 4
            or any(isinstance(v, bool) or not isinstance(v, Real) for v in box)
        ):
            raise ValueError("Для каждой позы нужна видимая фигура человека.")
        left, top, right, bottom = map(float, box)
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            raise ValueError("Фигура человека должна находиться в кадре.")
        x = (left + right) / 2
        centers.append((x, (top + bottom) / 2))
        feet.append((x, bottom))
        sizes.append((right - left, bottom - top))

    door, room = centers
    anchor = "center"
    separation = math.dist(door, room)
    feet_gap = math.dist(*feet)
    if (
        max(y for _, y in feet) < 0.98
        and feet_gap > 0.09
        and (separation <= 0.09 or feet_gap > separation * 1.25)
    ):
        door, room = feet
        anchor = "feet"
        separation = feet_gap
    if separation <= 0.09:
        raise ValueError("Позы слишком близко. Сделай ещё шаг вглубь комнаты и замри.")

    mid = ((door[0] + room[0]) / 2, (door[1] + room[1]) / 2)
    tangent = ((room[1] - door[1]) / separation, (door[0] - room[0]) / separation)
    # Give the path space on both sides, bounded by the observed person's size.
    span = max(abs(tangent[0]) * w + abs(tangent[1]) * h for w, h in sizes)
    half = min(0.32, max(0.12, 0.85 * span))
    for coord, component in zip(mid, tangent):
        if abs(component) > 1e-9:
            half = min(half, (min(coord, 1 - coord) - 0.015) / abs(component))
    if half < 0.065:
        raise ValueError("Проход у края кадра. Встань чуть ближе к центру изображения.")
    start = [c - half * t for c, t in zip(mid, tangent)]
    end = [c + half * t for c, t in zip(mid, tangent)]
    return EntryGate.parse({"line": [start, end], "inside": room, "anchor": anchor})


class Passage:
    """A short-lived single-person trajectory. Nothing here identifies a person."""

    def __init__(self, gate, *, clock=time.monotonic):
        self.gate = gate
        self.clock = clock
        self.anchor_label = "waiting"
        self.point = None
        self.people = None
        self.samples = self.enters = self.exits = self.clipped = self.beyond = (
            self.breaks
        ) = 0
        self.sample_at = self.seen_at = None
        self.gap = self.max_gap = self.smooth_gap = 0.0
        self.reset()

    def reset(self):
        self.box = None
        self.last = 0.0
        self.side = self.candidate = self.count = 0
        self.raw_side = 0
        self.crossed = False
        self.missed = False

    def summary(self):
        return {
            "detector_samples": self.samples,
            "detector_gap_s": round(self.gap, 2),
            "max_gap_s": round(self.max_gap, 2),
            "hz": round(1 / self.smooth_gap, 1) if self.smooth_gap else 0.0,
            "count": self.people,
            "anchor": self.anchor_label,
            "stable_side": self.side,
            "in": self.enters,
            "out": self.exits,
            "feet_clipped_samples": self.clipped,
            "beyond_end_samples": self.beyond,
            "track_breaks": self.breaks,
            "_seen_at": self.seen_at,
            "_sample_at": self.sample_at,
        }

    def update(self, people):
        now = self.clock()
        if self.sample_at is not None:
            self.gap = max(0.0, now - self.sample_at)
            self.smooth_gap = (
                0.2 * self.gap + 0.8 * self.smooth_gap if self.smooth_gap else self.gap
            )
            self.max_gap = max(self.gap, self.max_gap)
        self.sample_at = now
        self.samples += 1
        self.people = min(2, len(people))
        self.point = None
        if not people:
            self.anchor_label = "empty"
            if self.box and not self.missed and now - self.last < 0.8:
                self.missed = True
                return None
            self.reset()
            return None
        self.seen_at = now
        if len(people) > 1:
            self.anchor_label = "multiple"
            self.reset()
            return None
        box = people[0].box
        self.point = point = self.gate.position(box)
        if self.gate.anchor == "feet" and box[3] >= 0.995:
            self.clipped += 1
            self.anchor_label = "feet_clipped"
            self.reset()
            return None
        distance = self.gate.distance(point)
        side = self.gate.side(point)
        self.anchor_label = {0: "threshold", 1: "inside", -1: "outside"}[side]
        if abs(distance) < 0.075 and not self.gate.within_span(point):
            self.anchor_label = "beyond_end"
            self.beyond += 1
        raw_side = 1 if distance > 0 else -1 if distance < 0 else 0
        if self.box is not None:
            previous = self.gate.position(self.box)
            height, old_height = box[3] - box[1], self.box[3] - self.box[1]
            after_gap = self.missed and not (
                0 <= now - self.last <= 0.8
                and math.dist(previous, point) <= 0.14
                and 0.75 <= height / old_height <= 1.35
                and side
                and self.gate.side(previous) == side
            )
            if (
                after_gap
                or not 0 <= now - self.last <= 1.25
                or math.dist(previous, point) > 0.30
                or not 0.5 <= height / old_height <= 2
            ):
                self.breaks += 1
                self.reset()
            elif raw_side and self.raw_side and raw_side != self.raw_side:
                # Touching the line and walking around an endpoint is not a passage.
                self.crossed = self.gate.crosses_segment(previous, point)
        self.box, self.last = box, now
        self.missed = False
        if raw_side:
            self.raw_side = raw_side
        if not side:
            self.count = 0
            return None
        if side == self.side:
            self.crossed = False
        self.count = self.count + 1 if self.candidate == side else 1
        self.candidate = side
        if self.count < 2 or self.side == side:
            return None
        confirmed = bool(self.side and self.crossed)
        self.side, self.crossed = side, False
        if not confirmed:
            return None
        if side == 1:
            self.enters += 1
            return "in"
        self.exits += 1
        return "out"
