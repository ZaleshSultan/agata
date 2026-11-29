"""Answer scholarship questions from the owner's course totals and academic calendar."""

import re
from dataclasses import dataclass
from math import isclose, isfinite

from .academic_summary import (
    _SUBJECT_NAMES,
    _fresh_overview,
    _number,
    _report_rows,
    _text,
    _time,
    _title,
)
from .term_guidance import active_period, upcoming_work

# The owner's LifeOS scholarship planner uses 70/100 per course as its default goal.
_TARGET = 70
_DECIMAL = r"\d{1,3}(?:[.,]\d+)?"


@dataclass(frozen=True)
class Course:
    name: str
    score: float | None
    final: bool = False
    conflicting: bool = False


def _percent(mark):
    if isinstance(mark, str):
        match = re.fullmatch(rf"({_DECIMAL})\s*(?:%|/\s*({_DECIMAL}))?", mark.strip())
        if not match:
            return None
        score = float(match[1].replace(",", "."))
        maximum = float(match[2].replace(",", ".")) if match[2] else 100
        mark = score * 100 / maximum if maximum > 0 else None
    if type(mark) in (float, int) and isfinite(mark) and 0 <= mark <= 100:
        return mark
    return None


def _standings(reports):
    rows = _report_rows(reports, None)
    now = _time(reports.get("retrieved_at"), None)
    courses = []
    for name, row in rows:
        overview = _fresh_overview(row, now)
        current = _percent(row.get("overview_grade")) if overview else None
        synced = _time(row.get("synced_at"), None)
        published = (
            reports.get("status") != "stale"
            and row.get("freshness") == "current"
            and row.get("report_status") in {"ready", "reported"}
            and now
            and synced
            and -300 <= (now - synced).total_seconds() < 86400
        )
        total = _percent(row.get("total")) if published else None
        # An incomplete register can still be corroborated by the independent Moodle overview.
        corroborated = (
            total is not None and current is not None and isclose(total, current)
        )
        if total is not None and current is not None and not corroborated:
            courses.append(Course(name, None, conflicting=True))
            continue
        final = total is not None and (
            corroborated or (row.get("coverage") == "complete" and current is None)
        )
        courses.append(Course(name, total if final else current, final))
    data = reports.get("data") or {}
    complete = (
        reports.get("status") == "success"
        and data.get("coverage") == "complete"
        and not data.get("truncated")
        and bool(courses)
        and len(courses) == len(data.get("items") or [])
        and all(c.final for c in courses)
    )
    return courses, complete


def _gradebook_courses(grades):
    """A running Moodle course total can guide a plan, but cannot certify completion."""
    if grades.get("status") not in {"success", "partial"}:
        return {}
    marks = {}
    for row in (grades.get("data") or {}).get("items", []):
        if not isinstance(row, dict) or not (name := _text(row.get("course"))):
            continue
        if row.get("kind") != "course_total" and _title(row, False) != "итог за курс":
            continue
        score = _percent(row.get("percent"))
        maximum = row.get("maximum")
        if (
            score is None
            and type(row.get("score")) in (int, float)
            and type(maximum) in (int, float)
            and isfinite(maximum)
            and maximum > 0
        ):
            score = _percent(100 * row["score"] / maximum)
        if score is not None:
            marks.setdefault(name, set()).add(score)
    return {
        name.casefold(): Course(
            _SUBJECT_NAMES.get(name.casefold(), name),
            next(iter(values)) if len(values) == 1 else None,
        )
        for name, values in marks.items()
    }


def _award(results):
    """Keep a recorded decision verbatim, including a denial or pending status."""
    if results.get("status") not in {"success", "partial", "stale"}:
        return ""
    decisions = []
    for row in (results.get("data") or {}).get("items", []):
        if not isinstance(row, dict):
            continue
        label = _text(row.get("kind")) + " " + _text(row.get("title"))
        value = _text(row.get("value"))
        if re.search(r"стипенди|\bscholarship\b", label, re.IGNORECASE) and re.search(
            r"назнач|восстанов|отказ|отклон|лиш[её]н|приостанов|ожида|на рассмотрении|"
            r"одобрен|сохранена|\b(?:awarded|approved|denied|pending|revoked|да|нет)\b",
            value,
            re.IGNORECASE,
        ):
            decisions.append((_time(row.get("updated_at"), None), value))
    if not decisions:
        return ""
    latest = max((stamp for stamp, _ in decisions if stamp), default=None)
    # An undated conflicting decision cannot safely be sorted after or before the others.
    values = {value for stamp, value in decisions if stamp is None or stamp == latest}
    if len(values) != 1:
        return "В LifeOS есть разные записи о назначении стипендии. Сверь последнее решение в личном кабинете."
    when = f" от {latest:%d.%m.%Y}" if latest else ""
    note = " Данные о решении устарели." if results.get("status") == "stale" else ""
    return f"В записи LifeOS о стипендии{when} указано «{values.pop()}».{note}"


def _owner_statement(text):
    """Only relay a direct assertion, never a hypothetical, quotation or question."""
    text = re.sub(
        r'«[^»]*»|"[^"]*"|“[^”]*”|`[^`]*`', "", text.casefold().replace("ё", "е")
    )
    if re.search(
        r"\b(?:если|когда|представ\w*|допустим|вдруг|не|ли|бы|говорит|сказал\w*)\b",
        text,
    ):
        return None, False
    subjects = r"(?:все\s+предметы|всем\s+предметам)"
    grade = rf"(?:выше|больше|более)\s+({_DECIMAL})\s*(?:%|процент\w*)"
    prefix = r"^(?:(?:ну|да|и|я|у меня|по|уже|точно|получается)[ ,]+)*"
    restored = False
    floor = None
    for clause in re.split(r"(?<=[?!.])\s+|[,;](?!\d)\s*", text):
        if "?" in clause:
            continue
        if re.match(
            prefix
            + r"(?:вернул[аи]?|восстановил[аи]?)\s+(?:себе\s+)?(?:ст[ие]пенд\w*|степу)\b",
            clause.strip(),
        ):
            restored = True
        match = re.match(
            prefix
            + rf"(?:закрыл[аи]?\s+|сдал[аи]?\s+)?{subjects}\s+(?:(?:закрыл[аи]?|сдал[аи]?|итоги|баллы)\s+)?(?:на\s+)?{grade}",
            clause.strip(),
        )
        if match:
            floor = _percent(match[1])
    return floor, restored


def _score_summary(courses, complete):
    scored = sorted((c for c in courses if c.score is not None), key=lambda c: c.score)
    if not scored:
        return "В LifeOS пока не вижу актуальных оценок за курсы, чтобы проверить порог 70%."
    lowest = scored[0]
    below = [c for c in scored if c.score < _TARGET]
    if below:
        names = ", ".join(f"«{c.name}» ({_number(c.score)}%)" for c in below[:4])
        return f"Ниже порога 70% в ведомости Moodle — {names}."
    if len(scored) < len(courses):
        return (
            "Пока рано говорить, хватает ли баллов на стипендию. "
            f"В Moodle вижу оценки за {len(scored)} из {len(courses)} курсов, "
            f"все они от {_number(lowest.score)}%."
        )
    lead = (
        "По итоговым баллам ты проходишь на стипендию."
        if complete
        else "По видимым оценкам Moodle баллов на стипендию хватает."
    )
    return (
        f"{lead} Проверила все доступные оценки ({len(scored)}). "
        f"При пороге {_TARGET}% у тебя минимум {_number(lowest.score)}% по курсу «{lowest.name}»."
    )


def _next_step(courses, work):
    low = sorted(
        (c for c in courses if c.score is not None and c.score < _TARGET),
        key=lambda c: c.score,
    )
    missing = [c for c in courses if not c.final]
    parts = []
    if low:
        first = low[0]
        gap = _number(round(_TARGET - first.score, 6))
        if first.final:
            parts.append(
                f"По курсу «{first.name}» итог уже выставлен. Уточни у преподавателя, можно ли его исправить."
            )
        else:
            parts.append(
                f"Начни с курса «{first.name}». До цели не хватает {gap} п. п. в итоге за курс. "
                "По силабусу посмотри, какая из оставшихся работ даст наибольшую прибавку."
            )
    if missing and not low:
        names = ", ".join(f"«{c.name}»" for c in missing[:3])
        parts.append(
            f"Проверь итоговую ведомость по курсу {names} — там ещё нет подтверждённого итога."
            if len(missing) == 1
            else f"По предметам {names} пока нет подтверждённых итогов. Проверь их в итоговой ведомости."
        )
    if work:
        parts.append(work)
    if not parts:
        parts.append(
            "Сверь баллы по каждому предмету с порогом 70%. Для предмета ниже порога "
            "посмотри в силабусе вес оставшихся работ. Начни с ближайшей из тех, что сильнее влияют на итог."
        )
    return "\n".join(parts)


async def scholarship_answer(reg, question, intent, *, previous=""):
    async def read(operation):
        return await reg.call("lifeos_read", {"operation": operation}, explicit=True)

    plan = intent == "trimester_plan"
    floor, restored = _owner_statement(question)
    if restored and floor is not None and not plan and "?" not in question:
        return f"Поздравляю с возвращением стипендии! Ты закрыл все предметы выше {_number(floor)}%."
    if floor is None and previous:
        floor, _ = _owner_statement(previous)

    reports = await read("course_reports")
    courses, complete = _standings(reports)
    if not courses or any(c.score is None and not c.conflicting for c in courses):
        fallback = _gradebook_courses(await read("grades"))
        if courses:
            for index, (_, row) in enumerate(_report_rows(reports, None)):
                current = fallback.get(_text(row["course"]).casefold())
                if (
                    courses[index].score is None
                    and not courses[index].conflicting
                    and current
                ):
                    courses[index] = Course(courses[index].name, current.score)
        else:
            courses = list(fallback.values())

    summary = _score_summary(courses, complete)
    if floor is not None and not complete:
        fact = f"По твоим словам, все предметы закрыты выше {_number(floor)}%."
        if floor >= _TARGET and not any(c.score is not None for c in courses):
            summary = f"{fact} По баллам этого хватает для твоей цели."
        else:
            summary = f"{fact} {summary}"
    parts = []
    decision = ""
    if not plan:
        decision = _award(await read("academic_results"))
        if decision:
            parts.append(decision)
    parts.append(summary)
    if conflicts := [c.name for c in courses if c.conflicting]:
        parts.append(
            f"Оценки в обзоре Moodle и в ведомости расходятся по курсу «{conflicts[0]}»."
        )
    if (reports.get("data") or {}).get("truncated"):
        parts.append("Ведомость показала только часть списка предметов.")

    needs_work = not courses or any(not c.final or c.score < _TARGET for c in courses)
    if plan or needs_work:
        period = active_period(await read("calendar"))
        if period:
            parts.append(period)
        if plan or (period and needs_work):
            priorities = [
                c.name for c in courses if c.score is None or c.score < _TARGET
            ]
            work = upcoming_work(await read("deadlines"), priority_courses=priorities)
            if needs_work:
                parts.append(_next_step(courses, work))
            elif work:
                parts.append(work)
        elif any(not c.final for c in courses):
            names = ", ".join([f"«{c.name}»" for c in courses if not c.final][:3])
            parts.append(f"Итоги пока не подтверждены по предметам {names}.")
    if not plan and not decision:
        parts.append(
            "Отдельного подтверждения о назначении стипендии в LifeOS пока не вижу."
        )
    return "\n".join(parts)
