"""Find the next scheduled class using the owner's dated LifeOS timetable."""

from collections import deque
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

# Four contiguous dates include Monday when a student asks on Friday evening.
SEARCH_DAYS = 4
_SUBJECTS = {"пара", "пару", "пары", "занятие", "занятия", "урок"}
_NEXT = {
    "ближайшая",
    "ближайшую",
    "ближайшей",
    "ближайшее",
    "ближайший",
    "следующая",
    "следующую",
    "следующей",
    "следующее",
    "следующий",
    "дальше",
}
_WORDS = (
    {
        "агата",
        "а",
        "и",
        "скажи",
        "подскажи",
        "напомни",
        "посмотри",
        "покажи",
        "проверь",
        "пожалуйста",
        "ответь",
        "голосом",
        "текстом",
        "мне",
        "меня",
        "у",
        "моя",
        "мое",
        "мой",
        "мою",
        "какая",
        "какую",
        "какое",
        "какой",
        "когда",
        "где",
        "во",
        "сколько",
        "что",
        "за",
        "по",
        "моему",
        "расписанию",
        "расписании",
        "в",
        "из",
        "lifeos",
        "будет",
        "начнется",
        "начинается",
        "идет",
        "на",
        "сейчас",
        "сегодня",
        "завтра",
        "послезавтра",
    }
    | _NEXT
    | _SUBJECTS
)


def next_class_request(question):
    """Return 'upcoming' or an explicit day; keep photo, quoted and compound requests on their usual path."""
    words = question.casefold().replace("ё", "е").strip(" \t\r\n.,?!").split()
    words = [word.strip(",.!?") for word in words]
    vocabulary = set(words)
    if (
        len(words) > 24
        or not vocabulary <= _WORDS
        or not vocabulary & _SUBJECTS
        or not vocabulary & _NEXT
    ):
        return None
    days = vocabulary & {"сегодня", "завтра", "послезавтра"}
    if len(days) > 1:
        return None
    return next(iter(days), "upcoming")


def _retrieved(value):
    stamp = datetime.fromisoformat(value["retrieved_at"])
    if stamp.tzinfo is None:
        raise ValueError("missing server offset")
    return stamp.astimezone(UTC)


def _candidates(items, day, zone, now):
    upcoming = []
    incomplete = False
    for row in items:
        try:
            raw = row["starts_at"]
            if not isinstance(raw, str) or "T" not in raw:
                raise ValueError
            start = datetime.fromisoformat(raw)
            if start.tzinfo is None:
                start = start.replace(tzinfo=zone)
                if start.utcoffset() != start.replace(fold=1).utcoffset():
                    raise ValueError  # Ambiguous or skipped local time at a DST change.
            start = start.astimezone(zone)
            if (
                start.date() != day
                or not isinstance(row["title"], str)
                or not row["title"].strip()
            ):
                raise ValueError
            instant = start.astimezone(UTC)
            if instant >= now:
                upcoming.append((instant, row))
        except (KeyError, TypeError, ValueError, OverflowError):
            incomplete = True
    upcoming.sort(key=lambda pair: pair[0])
    return upcoming, incomplete


def _coverage(days):
    intervals = []
    for day in days:
        if intervals and (day - intervals[-1][1]).days == 1:
            intervals[-1][1] = day
        else:
            intervals.append([day, day])
    return ", ".join(
        f"{start:%d.%m.%Y}" if start == end else f"{start:%d.%m.%Y}–{end:%d.%m.%Y}"
        for start, end in intervals
    )


async def _next_teaching_period(registry, after, today):
    # Calendar supplies a date to check. Keep /schedule as the topic of follow-ups.
    context = registry.app.state.setting("lifeos_context")
    try:
        value = await registry.call(
            "lifeos_read", {"operation": "calendar"}, explicit=True
        )
    finally:
        registry.app.state.configure("lifeos_context", context)
    data = value.get("data") or {}
    if value["status"] not in ("success", "empty", "partial") or not isinstance(
        data.get("items"), list
    ):
        return None, "Академический календарь LifeOS недоступен."
    starts = []
    for row in data["items"]:
        if (
            not isinstance(row, dict)
            or row.get("kind") != "calendar_period"
            or row.get("period") != "teaching"
            or row.get("status") != "confirmed"
        ):
            continue
        try:
            start = date.fromisoformat(row["starts_on"])
            end = date.fromisoformat(row["ends_on"])
        except (KeyError, TypeError, ValueError):
            continue
        if after < start <= end and (start - today).days <= 366:
            starts.append(start)
    if not starts:
        return (
            None,
            "В доступном календаре LifeOS не найден более поздний подтверждённый учебный период в пределах года.",
        )
    start = min(starts)
    return (
        start,
        f"В академическом календаре LifeOS подтверждено начало учебного периода {start:%d.%m.%Y}.",
    )


def _connection_problem(value):
    detail = {
        "invalid_or_revoked_grant": "Доступ к профилю отклонён.",
        "scope_or_profile_denied": "Нет разрешения на чтение расписания этого профиля.",
        "connection_failed": "Не удалось соединиться с сервером.",
        "route_unavailable": "Сервер не предоставляет маршрут расписания.",
        "not_configured": "Доступ к источнику не настроен.",
        "Доступ LifeOS не настроен.": "Доступ к источнику не настроен.",
    }.get(value.get("detail"), "")
    return " ".join(
        filter(
            None,
            (
                "Расписание LifeOS недоступно.",
                detail,
                "Ближайшую пару подтвердить не могу.",
            ),
        )
    )


async def next_class_answer(registry, request):
    async def schedule(day=None):
        args = {"operation": "schedule"}
        if day is not None:
            args["date"] = day.isoformat()
        return await registry.call("lifeos_read", args, explicit=True)

    value = await schedule()  # Server default is the owner's current date.
    invalid = "Не удалось подтвердить дату, время или полноту расписания LifeOS."
    if value["status"] == "error" or not (value.get("data") or {}).get("date"):
        return _connection_problem(value)
    try:
        zone = ZoneInfo(value["data"]["timezone"])
        today = _retrieved(value).astimezone(zone).date()
        server_day = date.fromisoformat(value["data"]["date"])
    except (KeyError, TypeError, ValueError, OverflowError, ZoneInfoNotFoundError):
        return invalid
    first = today + timedelta(days={"завтра": 1, "послезавтра": 2}.get(request, 0))
    days = SEARCH_DAYS if request == "upcoming" else 1
    pending = deque(first + timedelta(days=i) for i in range(days))
    checked = []
    warnings = []
    calendar_note = ""
    period_start = None
    while pending:
        day = pending.popleft()
        if checked or day != server_day:
            value = await schedule(day)
        if value["status"] == "error" or not (value.get("data") or {}).get("date"):
            return "\n".join(
                filter(
                    None,
                    [
                        *warnings,
                        calendar_note,
                        _connection_problem(value),
                        f"Не удалось прочитать {day:%d.%m.%Y}.",
                    ],
                )
            )
        try:
            data = value["data"]
            if (
                data["date"] != day.isoformat()
                or data["timezone"] != zone.key
                or not isinstance(data["items"], list)
            ):
                return invalid
            now = _retrieved(value)
            upcoming, incomplete = _candidates(data["items"], day, zone, now)
        except (KeyError, TypeError, ValueError, OverflowError):
            return invalid
        status = value["status"]
        if incomplete or data.get("truncated"):
            status = "partial" if status != "stale" else status
        if status not in ("success", "empty", "stale", "partial", "unavailable"):
            return invalid
        checked.append(day)
        source = (
            f"Расписание LifeOS за {_coverage(checked)}. Запрошено "
            f"{now.astimezone(zone):%d.%m.%Y в %H:%M} ({zone.key})."
        )
        if value.get("updated_at"):
            try:
                verified = datetime.fromisoformat(value["updated_at"])
                if verified.tzinfo is not None:
                    source += f" Последняя проверка расписания — {verified.astimezone(zone):%d.%m.%Y в %H:%M}."
            except (TypeError, ValueError, OverflowError):
                pass
        uncertain = status in ("stale", "partial", "unavailable")
        if uncertain:
            reason = {
                "stale": "устарели",
                "partial": "неполны",
                "unavailable": "недоступны",
            }[status]
            warning = f"Данные расписания за {day:%d.%m.%Y} {reason}."
            if value.get("detail"):
                warning += " " + value["detail"]
            if not warnings or upcoming or day == period_start:
                warnings.append(warning)
        if upcoming:
            instant = upcoming[0][0]
            classes = [
                row["title"] + (f" (ауд. {row['room']})" if row.get("room") else "")
                for start, row in upcoming
                if start == instant
            ]
            if uncertain:
                label = "В расписании указано"
            elif warnings:
                label = (
                    "Ближайшая найденная пара"
                    if len(classes) == 1
                    else "Ближайшие найденные пары"
                )
            else:
                label = (
                    "Ближайшая пара" if len(classes) == 1 else "Одновременно начинаются"
                )
            answer = f"{label} — {', '.join(classes)}, {instant.astimezone(zone):%d.%m.%Y в %H:%M}."
            caveat = (
                "Ближайшую пару подтвердить не могу."
                if uncertain
                else "Более ранние пары подтвердить не удалось."
            )
            return "\n".join(
                filter(
                    None,
                    [
                        answer,
                        *warnings,
                        calendar_note,
                        caveat if warnings else "",
                        source,
                    ],
                )
            )
        if uncertain and request == "upcoming" and not calendar_note:
            period_start, calendar_note = await _next_teaching_period(
                registry, day, today
            )
            if period_start:
                pending = deque(
                    period_start + timedelta(days=i)
                    for i in range(SEARCH_DAYS)
                    if (period_start - today).days + i <= 366
                )
            elif not data.get("teaching_period"):
                break
    if warnings:
        return "\n".join(
            filter(
                None,
                [
                    *warnings,
                    calendar_note,
                    "Ближайшую пару подтвердить не могу.",
                    source,
                ],
            )
        )
    return f"В проверенном расписании предстоящих пар за {_coverage(checked)} нет.\n{source}"
