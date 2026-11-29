"""Present owner-scoped LifeOS records without inferring grades or report delivery."""

import os
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from math import isclose, isfinite
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


@dataclass
class AcademicBrief:
    lead: str
    subjects: list[tuple[str, str]]
    notes: list[str]

    def text(self):
        paragraphs = [self.lead]
        if self.subjects:
            paragraphs.append(
                "\n".join(f"• {name} — {facts}" for name, facts in self.subjects)
            )
        if self.notes:
            paragraphs.append(" ".join(self.notes))
        return "\n\n".join(paragraphs)


# These are explicit Moodle / LifeOS spelling pairs. Level and lab markers
# belong to the name; unrelated cohorts must never be joined by a prefix.
_TITLES = (
    ("computer networks", "Компьютерные сети", "компьютерным сетям"),
    ("operating systems", "Операционные системы", "операционным системам"),
    (
        "database management systems",
        "Системы управления базами данных",
        "системам управления базами данных",
    ),
    (
        "digital logic design (lab.)",
        "Цифровой логический дизайн",
        "цифровому логическому дизайну",
    ),
    (
        "kazakh (russian) language 1 (c1)",
        "Казахский (русский) язык 1 (С1)",
        "казахскому (русскому) языку 1 (С1)",
    ),
)
_SUBJECT_NAMES = {english: title for english, title, _ in _TITLES}
_DATIVE = {title.casefold(): dative for _, title, dative in _TITLES}


def subject_in_dative(name):
    return _DATIVE.get(name.casefold())


def _merge_translations(grouped, names):
    candidates = defaultdict(list)
    aliases = {}
    russian_names = {name.casefold() for name in _SUBJECT_NAMES.values()}
    for key, name in names.items():
        base, sep, teacher = name.partition("|")
        base, teacher = base.strip().casefold(), teacher.strip()
        if base not in _SUBJECT_NAMES and base not in russian_names:
            continue
        words = re.split(r"[ .’'\-]+", teacher.strip("."))
        safe_suffix = all(word.isalpha() for word in words) and not (
            {"group", "section", "lab", "поток", "группа", "секция"}
            & set(teacher.lower().split())
            or (teacher.isupper() and len(teacher) <= 6)
        )
        candidates[base].append(key if not sep or safe_suffix else None)
    for english, name in _SUBJECT_NAMES.items():
        russian = name.casefold()
        keys = candidates[english]
        if len(keys) != 1 or not keys[0] or candidates[russian] != [russian]:
            continue
        (english_key,) = keys
        grades, work = grouped.pop(english_key)
        grouped[russian][0].extend(grades)
        grouped[russian][1].extend(work)
        aliases[english] = aliases[english_key] = russian
    return aliases


def _text(value):
    return " ".join(value.split()) if isinstance(value, str) else ""


def _number(value):
    if type(value) is int:
        return str(value)
    if type(value) is not float or not isfinite(value):
        return ""
    return str(int(value)) if value.is_integer() else str(value).replace(".", ",")


def _title(row, compact):
    title = _text(row.get("title")) or "Работа без названия"
    title = re.sub(
        r"^(?:calculated grade\s+|calculated\s+(?=register\b|course total\b))",
        "",
        title,
        flags=re.IGNORECASE,
    )
    labels = {
        "register midterm": "промежуточный контроль",
        "register endterm": "контроль в конце периода",
        "register final": "финальный контроль",
        "register term": "учебный период",
        "course total": "итог за курс",
        "assignment endterm": "задание к концу периода",
        "assignment final exam fx": "задание к экзамену FX",
        "final exam": "итоговый экзамен",
        "final examination": "итоговый экзамен",
        "examination": "экзамен",
    }
    title = labels.get(title.casefold(), title)
    title = re.sub(
        r"^assignment(?:\s+|$)", "задание ", title, flags=re.IGNORECASE
    ).strip()
    title = re.sub(r"^quiz(?:\s+|$)", "тест ", title, flags=re.IGNORECASE).strip()
    return title[:64].rstrip() + "…" if compact and len(title) > 65 else title


def _normalized_mark(text):
    def trim_decimal(match):
        return match[0].replace(",", ".").rstrip("0").rstrip(".")

    return re.sub(r"\d+[.,]\d+", trim_decimal, text.replace(" ", ""))


def _grade(row, compact):
    score = _number(row.get("score"))
    maximum = _number(row.get("maximum"))
    percent = _number(row.get("percent"))
    parts = []
    if score:
        parts.append(f"{score}/{maximum}" if maximum else score)
    same_percent = bool(
        score
        and maximum
        and row["maximum"] > 0
        and percent
        and isclose(row["score"] / row["maximum"] * 100, row["percent"], abs_tol=0.005)
    )
    if percent and not same_percent:
        parts.append(f"{percent}%")
    value = _text(row.get("value"))
    if value:
        shown = [score, *parts]
        if percent:
            shown.extend([f"{percent}%", *(f"{part} ({percent}%)" for part in parts)])
        if _normalized_mark(value) not in {_normalized_mark(part) for part in shown}:
            parts.append(value)
    title = _title(row, compact)
    value = ", ".join(parts)
    if title == "итог за курс":
        return f"итог за курс — {value}" if value else "итог за курс пока не выставлен"
    known = {
        "промежуточный контроль",
        "контроль в конце периода",
        "финальный контроль",
        "учебный период",
        "экзамен",
        "итоговый экзамен",
    }
    work = title if title in known else f"«{title}»"
    return f"{value} за {work}" if value else f"оценки за {work} пока нет"


def _time(value, zone):
    if not isinstance(value, str):
        return None
    try:
        stamp = datetime.fromisoformat(value)
        if stamp.tzinfo is None:
            return stamp.replace(tzinfo=zone) if zone else None
        return stamp.astimezone(zone or UTC)
    except (ValueError, OverflowError):
        return None


def _zone(data):
    try:
        return ZoneInfo(data["timezone"])
    except (TypeError, KeyError, ValueError, ZoneInfoNotFoundError):
        return None


_MONTHS = (
    "января",
    "февраля",
    "марта",
    "апреля",
    "мая",
    "июня",
    "июля",
    "августа",
    "сентября",
    "октября",
    "ноября",
    "декабря",
)


def _date(stamp, *, now=None, clock=True):
    day = f"{stamp.day} {_MONTHS[stamp.month - 1]}"
    if now is None or now.year != stamp.year:
        day += f" {stamp.year}"
    return day + (f" в {stamp:%H:%M}" if clock else "")


def _zone_label(zone):
    return {
        "Asia/Qyzylorda": "по времени Кызылорды",
        "Asia/Almaty": "по времени Алматы",
    }.get(str(zone), f"({zone})")


def _deadline(row, zone, now, compact):
    due = _time(row.get("due_at"), zone)
    planned = _time(row.get("scheduled_for"), zone) if not due else None
    if due:
        label = "до " + _date(due, now=now, clock=len(row["due_at"]) != 10)
    elif planned:
        label = (
            "в плане на " + _date(planned, now=now, clock=False) + ", без срока сдачи"
        )
    else:
        label = ""
    state = {
        "submitted": "сдано",
        "graded": "оценено",
        "not_submitted": "в журнале отмечено как несданное",
        "open": "открыто",
        "unknown": "отметки о сдаче не вижу",
    }.get(row.get("state"))
    if state:
        label = ", ".join(filter(None, (label, state)))
    upcoming = due and (not now or due >= now)
    if upcoming:
        rank = (0, due.timestamp())
    elif due:
        rank = (1, -due.timestamp())
    else:
        rank = (2, 0)
    title = _title(row, compact)
    useful = bool(
        due or planned or row.get("state") in ("submitted", "graded", "not_submitted")
    )
    return (
        (row.get("state") in ("submitted", "graded"), *rank),
        f"«{title}» — {label or 'срок не указан'}",
        useful,
    )


def _coverage(label, response, rows, data):
    status = response.get("status")
    if status not in ("success", "empty", "partial", "stale"):
        return f"{label} сейчас недоступны."
    notes = []
    summary = data.get("summary") or {}
    total = summary.get("available_records")
    kind = "оценок" if label == "Оценки" else "записей о сроках"
    if type(total) is int and total > len(rows):
        notes.append(f"Вижу {len(rows)} из {total} {kind}.")
    elif data.get("truncated"):
        notes.append(f"Портал показал только часть {kind}.")
    if label == "Оценки":
        total_courses = summary.get("courses")
        present = len({r["course"] for r in rows if _text(r.get("course"))})
        if type(total_courses) is int and total_courses > present:
            notes.append(
                f"Предметов с видимыми оценками — {present} из {total_courses}."
            )
    if not rows and not notes:
        notes.append(f"В учебном портале пока нет {kind}.")
    return " ".join(notes)


def _examples(values, limit):
    result = " · ".join(values[:limit])
    if len(values) > limit:
        result += f" (ещё {len(values) - limit})"
    return result


def build_academic_summary(
    grades, deadlines, *, course=None, reports=None
) -> AcademicBrief:
    """Keep each subject, its observed facts and the source caveats separate."""
    if reports is not None and has_course_reports(reports, course=course):
        return build_course_reports(reports, course=course)
    grouped = defaultdict(lambda: [[], []])
    names = {}
    coverage = []
    syncs = []
    statuses = defaultdict(list)
    for index, (label, response) in enumerate(
        (("Оценки", grades), ("Сроки", deadlines))
    ):
        data = response.get("data") or {}
        usable = response.get("status") in {"success", "partial", "empty", "stale"}
        if response.get("status") != "partial" or not data.get("truncated"):
            statuses[response.get("status")].append(label.lower())
        rows = (
            [r for r in (data.get("items") or []) if isinstance(r, dict)]
            if usable
            else []
        )
        note = _coverage(label, response, rows, data)
        if note:
            coverage.append(note)
        zone = _zone(data)
        now = _time(response.get("retrieved_at"), zone)
        synced = _time(response.get("updated_at"), zone)
        if synced:
            when = f"{_date(synced, now=now)} {_zone_label(zone or UTC)}"
            syncs.append((label, when))
        for row in rows:
            name = _text(row.get("course"))
            key = name.casefold()
            names.setdefault(key, name)
            if index == 0:
                kind = row.get("kind")
                priority = {
                    "course_total": 0,
                    "total": 0,
                    "final": 1,
                    "exam": 1,
                    "midterm": 2,
                }.get(kind, 3)
                updated = _time(row.get("updated_at"), zone)
                rank = (priority, -updated.timestamp() if updated else float("inf"))
                grouped[key][0].append((rank, _grade(row, not course)))
            else:
                grouped[key][1].append(_deadline(row, zone, now, not course))
    aliases = _merge_translations(grouped, names)
    requested = _text(course).casefold()
    requested = aliases.get(requested, requested)
    keys = sorted(grouped, key=lambda key: (not key, key))
    if requested:
        keys = (
            [requested]
            if requested in grouped
            else [key for key in keys if requested in key]
        )
    lead = (
        "Посмотрела твои оценки и сроки в LifeOS."
        if keys
        else "Проверила данные об учёбе в LifeOS."
    )
    subjects = []
    undated = []
    for key in keys:
        marks, work = grouped[key]
        subject = names[key] or "Записи без указанного предмета"
        evidence = []
        if marks:
            examples = [entry[1] for entry in sorted(marks, key=lambda item: item[0])]
            evidence.append(_examples(examples, 5) if requested else examples[0])
        if work:
            examples = [item[1] for item in sorted(work) if requested or item[2]]
            if examples:
                evidence.append(_examples(examples, 4) if requested else examples[0])
        if evidence:
            subjects.append((subject, ". ".join(evidence)))
        else:
            undated.append(subject)
    if undated:
        coverage.insert(
            0,
            "Ещё вижу работы без срока и отметки о сдаче по предметам «"
            + "», «".join(undated)
            + "».",
        )
    if not keys:
        about = f" по запросу «{_text(course)}»" if requested else ""
        coverage.insert(
            0, f"Пока нет записей{about}, по которым можно назвать оценки или сроки."
        )
    for status, note in (("stale", "устарели"), ("partial", "неполны")):
        if statuses[status]:
            sources = {
                "оценки": "об оценках",
                "сроки": "о сроках",
                "оценки и сроки": "об оценках и сроках",
            }
            coverage.append(f"Данные {sources[' и '.join(statuses[status])]} {note}.")
    if len(syncs) == 2 and syncs[0][1] == syncs[1][1]:
        coverage.append("Портал обновлялся " + syncs[0][1] + ".")
    else:
        coverage.extend(f"{label} обновлялись {when}." for label, when in syncs)
    if reports is not None:
        coverage.append(_missing_report(reports, course))
    return AcademicBrief(lead, subjects, coverage)


def format_academic_summary(grades, deadlines, *, course=None, reports=None):
    return build_academic_summary(
        grades, deadlines, course=course, reports=reports
    ).text()


_REPORT_STATES = {
    "reported": "отчёт отправлен в Telegram",
    "ready": "отчёт готов",
    "awaiting_exam": "ждём экзамен",
    "awaiting_grades": "ждём оценки",
    "unconfirmed": "статус не подтверждён",
}
_READABLE_REPORTS = {"success", "partial", "stale"}


def _report_rows(envelope, course):
    if not envelope or envelope.get("status") not in _READABLE_REPORTS:
        return []
    rows = (envelope.get("data") or {}).get("items")
    if not isinstance(rows, list):
        return []
    requested = _text(course).casefold()
    matched = []
    exact = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        # The production list may append a teacher's name after '|'.
        full_name = _text(row.get("course"))
        original = full_name.partition("|")[0].strip()
        if not original:
            continue
        name = _SUBJECT_NAMES.get(original.casefold(), original)
        aliases = (original.casefold(), name.casefold())
        exact_label = requested in (*aliases, full_name.casefold())
        if not requested or exact_label or any(requested in alias for alias in aliases):
            matched.append((name, row))
            if exact_label:
                exact.append((name, row))
    return sorted(exact or matched, key=lambda item: item[0].casefold())


def has_course_reports(envelope, *, course=None):
    return bool(_report_rows(envelope, course))


def _missing_report(envelope, course):
    envelope = envelope or {}
    subject = f" по запросу «{_text(course)}»" if course else ""
    status = envelope.get("status")
    if status == "empty":
        return "В сохранённой ведомости LifeOS «Итоги по предметам» нет записей."
    if status in _READABLE_REPORTS:
        text = f"В полученной ведомости LifeOS «Итоги по предметам»{subject} нет подходящих записей."
        if status == "stale":
            text += " Данные устарели."
        if status == "partial" or (envelope.get("data") or {}).get("truncated"):
            text += " Источник вернул неполные данные."
        return text
    detail = {
        "scope_or_profile_denied": "У меня пока нет доступа к ведомости с итогами в LifeOS.",
        "invalid_or_revoked_grant": "LifeOS отклонил доступ к ведомости с итогами.",
        "not_configured": "Подключение к ведомости с итогами пока не настроено.",
        "Доступ LifeOS не настроен.": "Подключение к ведомости с итогами пока не настроено.",
        "connection_failed": "LifeOS не ответил на запрос ведомости с итогами.",
    }.get(envelope.get("detail"))
    return detail or "Ведомость с итогами пока не открывается в LifeOS."


def _mark(value):
    value = _text(value) if isinstance(value, str) else _number(value)
    return "" if value in ("-", "—") else value


def _subject_terms(value):
    return " ".join(re.findall(r"[\w]+", value.casefold().replace("ё", "е")))


def _total_candidates(envelope, subject):
    rows = _report_rows(envelope, None)
    wanted = _subject_terms(subject)
    if not wanted:
        return []
    exact = [
        item
        for item in rows
        if wanted
        in {
            _subject_terms(item[0]),
            _subject_terms(item[1]["course"]),
            _subject_terms(item[1]["course"].partition("|")[0]),
            _subject_terms(subject_in_dative(item[0]) or ""),
        }
    ]
    if exact:
        return exact
    language = re.fullmatch(
        r"(русск|казахск)(?:ий|ого|ому|ом)(?: язык(?:у|а|е)?)?|russian(?: language)?|kazakh(?: language)?",
        wanted,
    )
    if language:
        course_title = (
            r"^(?:(?:kazakh )?russian(?: kazakh)? language|(?:казахский )?русский(?: казахский)? язык)\b"
            if wanted.startswith(("русск", "russian"))
            else r"^(?:(?:russian )?kazakh(?: russian)? language|(?:русский )?казахский(?: русский)? язык)\b"
        )
        return [
            (name, row)
            for name, row in rows
            if any(
                re.search(course_title, _subject_terms(label))
                for label in (name, row["course"].partition("|")[0])
            )
        ]
    return _report_rows(envelope, subject)


def _fresh_overview(row, retrieved):
    score = row.get("overview_grade")
    seen = _time(row.get("overview_synced_at"), None)
    if (
        row.get("overview_source") != "moodle_grade_overview"
        or type(score) not in {float, int}
        or not isfinite(score)
        or score < 0
        or not seen
        or not retrieved
        or not -300 <= (retrieved - seen).total_seconds() < 86400
    ):
        return None
    return _number(score), seen


def course_total_answer(envelope, subject):
    if not envelope or envelope.get("status") not in _READABLE_REPORTS:
        return (
            "Сейчас не могу проверить оценку за курс в ведомости Moodle через LifeOS."
        )
    matches = _total_candidates(envelope, subject)
    if len(matches) != 1:
        return (
            "По этому названию нашлось несколько курсов. Уточни полное название из Moodle."
            if matches
            else "Не нашла этот курс в доступной ведомости. Как он называется в Moodle?"
        )
    name, row = matches[0]
    data = envelope.get("data") or {}
    zone = _zone(data) or UTC
    # The overview is independent of the term/exam registers and report delivery state.
    read = _time(envelope.get("retrieved_at"), None)
    overview = _fresh_overview(row, read)
    if overview:
        score, seen = overview
        return f"В Moodle по курсу «{name}» в столбце «Оценка» — {score}. Данные на {_date(seen.astimezone(zone), now=read)} {_zone_label(zone)}."
    total = _mark(row.get("total"))
    if (
        total
        and row.get("report_status") in {"ready", "reported"}
        and row.get("freshness") == "current"
        and row.get("coverage") == "complete"
        and envelope.get("status") != "stale"
    ):
        stamp = _time(row.get("synced_at"), None)
        if stamp and read and -300 <= (read - stamp).total_seconds() < 86400:
            return f"По ведомости LifeOS итог за курс «{name}» — {total}. Данные на {_date(stamp.astimezone(zone), now=read)} {_zone_label(zone)}."
    return (
        f"В LifeOS пока нет подтверждённой актуальной оценки за курс «{name}». "
        "Её можно посмотреть в Moodle: «Оценки» → «Курсы, на которых я учусь»."
    )


def build_course_reports(envelope, *, course=None) -> AcademicBrief:
    """Render only the fields published by the native course report list."""
    rows = _report_rows(envelope, course)
    if not rows:
        return AcademicBrief(_missing_report(envelope, course), [], [])
    data = envelope.get("data") or {}
    zone = (
        _zone(data)
        or _zone({"timezone": os.getenv("AGATA_TIMEZONE", "Asia/Qyzylorda")})
        or UTC
    )
    syncs = [_time(row.get("synced_at"), zone) for _, row in rows]
    now = _time(envelope.get("retrieved_at"), zone)
    same_sync = len(set(syncs)) == 1
    quality = []
    for _, row in rows:
        flags = []
        if row.get("freshness") == "stale":
            flags.append("данные устарели")
        elif row.get("freshness") != "current":
            flags.append("свежесть неизвестна")
        if row.get("coverage") == "partial":
            flags.append("данные неполные")
        elif row.get("coverage") in (None, "", "unknown"):
            flags.append("полнота неизвестна")
        quality.append(flags)
    common = [flag for flag in quality[0] if all(flag in flags for flags in quality)]
    subjects = []
    for (name, row), flags, stamp in zip(rows, quality, syncs, strict=True):
        fields = []
        overview = _fresh_overview(row, now)
        if overview:
            fields.append(f"оценка в обзоре Moodle {overview[0]}")
        for key, label in (("final", "финальный контроль"), ("total", "итог за курс")):
            if key == "total" and (
                overview or row.get("report_status") == "unconfirmed"
            ):
                continue
            mark = _mark(row.get(key))
            if mark:
                fields.append(f"{label} {mark}")
        if not fields:
            fields.append("баллы не указаны")
        fields.append(_REPORT_STATES.get(row.get("report_status"), "статус неизвестен"))
        fields.extend(flag for flag in flags if flag not in common)
        if not same_sync:
            fields.append(
                f"обновлено {_date(stamp, now=now)}"
                if stamp
                else "время синхронизации неизвестно"
            )
        subjects.append((name, ", ".join(fields) + "."))
    if envelope["status"] == "stale" and "данные устарели" not in common:
        common.append("источник пометил ведомость как устаревшую")
    if data.get("coverage") == "partial" and "данные неполные" not in common:
        common.append("охват ведомости частичный")
    elif data.get("coverage") == "unknown" and "полнота неизвестна" not in common:
        common.append("полнота ведомости неизвестна")
    elif envelope["status"] == "partial" and not any(quality):
        common.append("источник пометил данные как неполные")
    if data.get("truncated"):
        common.append("получена только часть списка предметов")
    notes = [", ".join(common).capitalize() + "."] if common else []
    if same_sync:
        stamp = syncs[0]
        notes.append(
            f"Портал обновлялся {_date(stamp, now=now)} {_zone_label(zone)}."
            if stamp
            else "Время синхронизации неизвестно."
        )
    else:
        notes.append(f"Даты и часы приведены {_zone_label(zone)}.")
    return AcademicBrief(
        "Посмотрела твою ведомость «Итоги по предметам» в LifeOS.", subjects, notes
    )


def format_course_reports(envelope, *, course=None):
    return build_course_reports(envelope, course=course).text()
