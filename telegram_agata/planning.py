"""Recover the effective subject and date for short owner follow-ups."""

from datetime import datetime, timedelta
import json
import os
import re
from zoneinfo import ZoneInfo

from .academic_routing import scholarship_request


def planning_query(question, previous):
    text = question.casefold().strip(" ?.!")
    after = bool(re.fullmatch(r"(?:а\s+)?(?:что\s+)?(?:у меня\s+)?после обеда", text))
    if after:
        if previous:
            old = json.loads(previous)
            if old["operation"] in ("day", "schedule", "deadlines") and old.get("date"):
                return old, True
        return None, True
    if len(text) > 180 or re.search(
        r"фото|картин|сравни|исправ|создай|добавь|запиши", text
    ):
        return None, False
    matches = [
        op
        for op, pattern in (
            ("schedule", r"расписани|(?:какие|когда|есть ли) (?:у меня )?пар[ыа]"),
            ("calendar", r"академическ\w+ календар"),
            ("day", r"план (?:дня|на сегодня|на завтра)|мой день|^что у меня (?:сегодня|завтра|послезавтра)$"),
            ("grades", r"мои оценки|какие у меня оценки|моя успеваемость"),
            ("deadlines", r"дедлайн|учебн\w+ задач"),
            ("sources", r"свежесть источников|статус источников|(?:состояние|статус) life\s*os|работает ли life\s*os"),
            ("workouts", r"мои тренировки|истори\w* тренировок"),
            ("workout_plan", r"следующ\w+ тренировк|ближайш\w+ тренировк|next workout"),
            ("projects", r"мо(?:и|ими|их) проект|что (?:там|происходит) с tastama|my projects"),
            ("tasks", r"(?:мои|какие) задачи|невыполненн\w+ задач|my (?:open )?tasks"),
            ("goals", r"мои цели|цел\w+ (?:по фитнесу|тренировок)|my goals"),
            ("habits", r"мои привычки|my habits"),
            ("progress", r"статистик\w+ (?:моего )?(?:развития|саморазвития)|my progress"),
            ("finance", r"мои финанс|мои расход|сколько я потратил|my expenses"),
            ("academic_results", r"\bgpa\b|regterm|регтерм|результат\w* экзамен"),
        )
        if re.search(pattern, text) or (op == "academic_results" and scholarship_request(question) == "scholarship")
    ]
    if len(matches) != 1:
        return None, False
    op = matches[0]
    args = {"operation": op}
    if op in ("day", "schedule", "deadlines"):
        iso = re.search(r"\b\d{4}-\d{2}-\d{2}\b", text)
        rel = next(
            (
                (k, n)
                for k, n in (
                    ("послезавтра", 2),
                    ("завтра", 1),
                    ("сегодня", 0),
                    ("вчера", -1),
                )
                if k in text
            ),
            None,
        )
        if iso:
            args["date"] = iso[0]
        elif rel:
            current = datetime.now(
                ZoneInfo(os.getenv("AGATA_TIMEZONE", "Asia/Qyzylorda"))
            ).date()
            args["date"] = (current + timedelta(days=rel[1])).isoformat()
        elif re.search(
            r"понедельник|вторник|сред[уа]|четверг|пятниц|суббот|воскресень|недел|месяц|\d",
            text,
        ):
            return None, False
    return args, False


def select_items(value, operation, question):
    data = value.get("data")
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        return value
    text = question.casefold()
    items = data["items"]
    omitted = data.get("truncated") or value.get("status") in {"partial", "stale"}
    detail = ""
    if operation == "deadlines" and re.search(r"ближайш|следующ|upcoming|next deadline", text):
        zone = ZoneInfo(data.get("timezone") or os.getenv("AGATA_TIMEZONE", "Asia/Almaty"))
        current = datetime.now(zone)
        future = []
        for row in items:
            if str(row.get("state", "")).casefold() in {"graded", "submitted", "done", "completed"}:
                continue
            try:
                due = datetime.fromisoformat(row["due_at"])
                due = due if due.tzinfo else due.replace(tzinfo=zone)
            except (KeyError, ValueError, TypeError):
                continue
            if due >= current:
                future.append((due, row))
        items = [row for _, row in sorted(future, key=lambda pair: pair[0])[:8]]
        if not items:
            detail = "В полученных записях нет будущих сроков с указанной датой."
    elif operation == "projects" and "tastama" in text:
        items = [r for r in items if "tastama" in str(r.get("title", "")).casefold()]
        if not items:
            detail = "TASTAMA не найден среди полученных активных проектов."
    elif operation == "academic_results":
        key = next((needle for pattern, needle in [
            (r"gpa", r"gpa"), (r"регтерм|regterm", r"регтерм|regterm"),
            (r"экзамен", r"экзамен|exam|final"),
        ] if re.search(pattern, text)), None)
        if not key and scholarship_request(question) == "scholarship":
            key = r"стипенди|scholarship"
        if not key:
            return value
        items = [r for r in items if re.search(key, str(r.get("title") or "") + " " + str(r.get("kind") or ""), re.I)]
        if not items:
            detail = "Источник не вернул подтверждённого результата для этого вопроса."
    else:
        return value
    if detail and omitted:
        detail += " Данные могут быть неполными."
    return {**value, "data": {**data, "items": items}, "detail": " ".join(filter(None, [detail, value.get("detail")]))}


def describe(value, afternoon=False):
    data = value.get("data") or {}
    status = value["status"]
    prefix = {
        "success": "По данным LifeOS",
        "empty": "На выбранную дату записей нет",
        "partial": "Данные неполные",
        "stale": "Данные устарели",
        "unavailable": "Источник недоступен",
        "error": "Не удалось прочитать LifeOS",
    }.get(status, status)
    lines = [prefix + (" · " + data["date"] if data.get("date") else "")]
    summary = data.get("summary", {})
    if summary:
        labels = {
            "available_records": "Записей",
            "courses": "Курсов",
            "numeric_scores": "Числовых оценок",
        }
        lines.extend(
            f"{label}: {summary[k]}" for k, label in labels.items() if k in summary
        )
    items = data.get("items", [])
    zone = ZoneInfo(
        data.get("timezone") or os.getenv("AGATA_TIMEZONE", "Asia/Qyzylorda")
    )
    found = 0
    for item in items:
        at = next(
            (
                item.get(k)
                for k in ("starts_at", "due_at", "at", "starts_on", "scheduled_for")
                if item.get(k)
            ),
            None,
        )
        if at:
            try:
                moment = datetime.fromisoformat(at)
                if moment.tzinfo:
                    moment = moment.astimezone(zone)
                if afternoon and moment.hour < 12:
                    continue
                at = moment.strftime("%Y-%m-%d %H:%M")
            except ValueError:
                pass
        elif afternoon:
            continue
        label = str(
            item.get("title") or item.get("source") or item.get("kind") or "Запись"
        )
        labels = {
            "course": "курс",
            "room": "аудитория",
            "score": "балл",
            "maximum": "максимум",
            "percent": "процент",
            "value": "результат",
            "state": "состояние",
            "updated_at": "обновлено",
            "freshness": "свежесть",
            "unit": "единица", "study_minutes": "минут учёбы", "adherence": "выполнение плана",
        }
        fields = [
            f"{label}: {item[k]}"
            for k, label in labels.items()
            if item.get(k) is not None
        ]
        lines.append(" · ".join(str(x) for x in (at, label, *fields) if x))
        found += 1
    if afternoon and not found and status in ("success", "empty"):
        lines.append("С 12:00 записей с указанным временем нет.")
    lines.append("Источник: " + value.get("source", "LifeOS"))
    if value.get("updated_at"):
        lines.append("Обновлено: " + value["updated_at"])
    if value.get("retrieved_at"):
        lines.append("Запрошено: " + value["retrieved_at"])
    if value.get("detail"):
        lines.append({"route_unavailable": "На подключённом сервере этот маршрут ещё недоступен.",
                      "scope_or_profile_denied": "Нет отдельного разрешения на эту операцию.",
                      "invalid_or_revoked_grant": "Разрешение истекло или отозвано.",
                      "not_configured": "Подключение к LifeOS не настроено.",
                      "connection_failed": "Не удалось связаться с сервером."
                      }.get(value["detail"], str(value["detail"])))
    return "\n".join(lines)
