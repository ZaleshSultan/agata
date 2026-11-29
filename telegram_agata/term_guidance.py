"""Time-sensitive advice from the owner's academic calendar and deadlines."""

import os
from datetime import date, datetime, time, timedelta

from .academic_summary import _SUBJECT_NAMES, _date, _text, _time, _title, _zone


def _read(envelope):
    if not isinstance(envelope, dict) or envelope.get("status") not in (
        "success",
        "partial",
    ):
        return None
    data = envelope.get("data")
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        return None
    observed = _time(envelope.get("retrieved_at"), None)
    if observed is None:
        return None
    zone = _zone(data) or _zone(
        {"timezone": os.getenv("AGATA_TIMEZONE", "Asia/Qyzylorda")}
    )
    rows = [row for row in data["items"] if isinstance(row, dict)]
    return rows, observed, zone


def active_period(calendar):
    snapshot = _read(calendar)
    if not snapshot:
        return ""
    rows, observed, owner_zone = snapshot
    periods = {"exam_session": set(), "teaching": set()}
    for row in rows:
        if row.get("kind") != "calendar_period" or row.get("status") != "confirmed":
            continue
        kind = _text(row.get("period")).casefold()
        if kind not in periods:
            continue
        zone = _zone(row) or owner_zone
        if not zone:
            continue
        today = observed.astimezone(zone).date()
        try:
            start = date.fromisoformat(row["starts_on"])
            end = date.fromisoformat(row["ends_on"])
        except (KeyError, ValueError, TypeError):
            continue
        if start <= today <= end:
            periods[kind].add(end)
    for kind, label in (
        ("exam_session", "экзаменационная сессия"),
        ("teaching", "учебная часть триместра"),
    ):
        ends = periods[kind]
        if ends:
            sentence = "По академическому календарю сейчас идёт " + label
            if len(ends) == 1:
                sentence += (
                    " до "
                    + _date(next(iter(ends)), clock=False, now=observed)
                    + " включительно"
                )
            return sentence + "."
    return ""


def _course_name(value):
    course, separator, section = _text(value).partition("|")
    course = _SUBJECT_NAMES.get(course.strip().casefold(), course.strip())
    return course + (f" | {section.strip()}" if separator and section.strip() else "")


def upcoming_work(deadlines, *, priority_courses=()):
    """Suggest up to two actions due within the next week in the owner's timezone."""
    snapshot = _read(deadlines)
    if not snapshot:
        return ""
    rows, observed, zone = snapshot
    if not zone:
        return ""
    now = observed.astimezone(zone)
    priorities = {_course_name(course).casefold() for course in priority_courses}
    open_states = {"open", "pending", "not_submitted"}
    closed_states = {
        "submitted",
        "graded",
        "completed",
        "done",
        "cancelled",
        "canceled",
    }
    closed = set()
    candidates = {}
    for row in rows:
        raw_due = row.get("due_at")
        due = _time(raw_due, zone)
        if not due or not _text(row.get("title")):
            continue
        date_only = len(raw_due) == 10
        if date_only:
            # A due date without an hour remains actionable throughout that local day.
            due = datetime.combine(due.date(), time.max, zone)
        if due < now or due.date() > now.date() + timedelta(days=7):
            continue
        course = _course_name(row.get("course"))
        title = _title(row, compact=False)
        key = (course.casefold(), title.casefold(), due)
        state = _text(row.get("state")).casefold()
        if state in closed_states:
            closed.add(key)
            continue
        known_open = state in open_states
        if not known_open and state not in ("", "unknown"):
            continue
        preferred = (
            course.casefold() in priorities
            or course.partition("|")[0].strip().casefold() in priorities
        )
        rank = (
            due.date(),
            not preferred,
            due,
            not known_open,
            title.casefold(),
            course.casefold(),
        )
        if key not in candidates or rank < candidates[key][0]:
            action = "Сдай"
            if not known_open:
                action = "Проверь статус сдачи"
            elif row.get("kind") in ("exam", "midterm"):
                action = "Подготовься к контролю"
            label = f"{action} «{_title(row, compact=True)}»"
            if course:
                label += f" ({course})"
            deadline = _date(due, now=now, clock=not date_only)
            candidates[key] = (rank, f"• {label}. Срок — {deadline}.")
    chosen = sorted(item for key, item in candidates.items() if key not in closed)[:2]
    return "\n".join(text for _, text in chosen)
