from unittest.mock import AsyncMock, Mock

import pytest

from telegram_agata.scholarship import scholarship_answer

NOW = "2026-11-26T06:00:00Z"
TODAY = "2026-11-26T03:00:00Z"
OLD = "2026-09-30T03:00:00Z"


def read(*items, status="success", **metadata):
    return {
        "status": status,
        "retrieved_at": NOW,
        "data": {"coverage": "complete", "items": list(items), **metadata},
    }


def course(name, total, **fields):
    return {
        "course": name,
        "report_status": "reported",
        "total": total,
        "synced_at": TODAY,
        "coverage": "complete",
        "freshness": "current",
        **fields,
    }


def pending(name, estimate, **fields):
    return course(
        name,
        None,
        report_status="awaiting_exam",
        overview_source="moodle_grade_overview",
        overview_grade=estimate,
        overview_synced_at=TODAY,
        **fields,
    )


def registry(**reads):
    async def dispatch(name, args, *, explicit):
        assert name == "lifeos_read" and explicit
        return reads.get(args["operation"], read(status="unavailable"))

    return Mock(call=AsyncMock(side_effect=dispatch))


QUESTION = "Я вернул степу ?"


@pytest.mark.asyncio
async def test_all_published_course_totals_pass_including_exactly_seventy():
    reg = registry(course_reports=read(course("А", "35 / 50"), course("Б", 95)))
    text = await scholarship_answer(reg, QUESTION, "scholarship")
    assert "По итоговым баллам ты проходишь" in text
    assert "минимум 70%" in text
    assert "подтверждения о назначении" in text
    assert [c.args[1]["operation"] for c in reg.call.await_args_list] == [
        "course_reports",
        "academic_results",
    ]


@pytest.mark.asyncio
async def test_overview_is_useful_while_the_partial_report_awaits_confirmation():
    reg = registry(
        course_reports=read(
            course("А", 91),
            pending("Б", 72, final=40),
            status="partial",
            coverage="partial",
            truncated=True,
        )
    )
    text = await scholarship_answer(reg, QUESTION, "scholarship")
    assert "По видимым оценкам" in text and "минимум 72%" in text
    assert "часть списка" in text and "не подтверждены" in text
    assert "40" not in text and "по итоговым баллам" not in text.lower()


@pytest.mark.asyncio
async def test_ongoing_trimester_uses_running_course_grades_and_upcoming_work():
    reg = registry(
        course_reports=read(pending("История", 64), pending("Физика", 88)),
        calendar=read(
            {
                "kind": "calendar_period",
                "status": "confirmed",
                "period": "teaching",
                "starts_on": "2026-09-01",
                "ends_on": "2026-12-11",
            }
        ),
        deadlines=read(
            {
                "course": "История",
                "title": "Эссе",
                "state": "open",
                "due_at": "2026-11-28",
            },
            {
                "course": "Физика",
                "title": "Лаба",
                "state": "graded",
                "due_at": "2026-11-27",
            },
        ),
    )
    for intent in ["scholarship", "trimester_plan"]:
        text = await scholarship_answer(reg, QUESTION, intent)
        assert "учебная часть триместра" in text
        assert "Начни с курса «История»" in text and "6 п. п." in text
        assert "Эссе" in text and "28 ноября" in text and "Лаба" not in text


@pytest.mark.asyncio
async def test_partial_grades_fallback_only_uses_course_totals_and_preserves_zero():
    reg = registry(
        grades=read(
            {"course": "Физика", "title": "Course total", "score": 0, "maximum": 20},
            {"course": "Химия", "title": "Register Final", "percent": 100},
            status="partial",
        )
    )
    text = await scholarship_answer(reg, QUESTION, "trimester_plan")
    assert "Физика" in text and "0%" in text and "70 п. п." in text
    assert "Химия" not in text


@pytest.mark.asyncio
async def test_conflicting_final_and_overview_are_not_replaced_by_a_third_grade():
    reg = registry(
        course_reports=read(
            course(
                "А",
                64,
                overview_grade=88,
                overview_source="moodle_grade_overview",
                overview_synced_at=TODAY,
            ),
            pending("Б", None),
        ),
        grades=read({"course": "А", "kind": "course_total", "percent": 89}),
    )
    text = await scholarship_answer(reg, QUESTION, "scholarship")
    assert "расходятся по курсу «А»" in text
    assert all(grade not in text for grade in ("88", "89", "хватает."))


@pytest.mark.asyncio
async def test_missing_total_never_turns_subset_into_a_positive_answer():
    reg = registry(course_reports=read(course("А", 92), pending("Б", None)))
    text = await scholarship_answer(reg, QUESTION, "scholarship")
    assert "1 из 2" in text and "рано" in text
    assert "хватает." not in text


@pytest.mark.asyncio
async def test_stale_totals_and_an_exam_never_certify_a_scholarship():
    reg = registry(
        course_reports=read(course("А", 99, synced_at=OLD, final=100)),
        grades=read({"course": "А", "kind": "exam", "percent": 100}),
    )
    text = await scholarship_answer(reg, QUESTION, "scholarship")
    assert "не вижу актуальных" in text and "99" not in text and "100" not in text


@pytest.mark.asyncio
async def test_most_recent_explicit_decision_is_distinct_from_passing_marks():
    reg = registry(
        course_reports=read(course("История", 87)),
        academic_results=read(
            {
                "kind": "scholarship",
                "title": "Стипендия",
                "value": "Назначена",
                "updated_at": OLD,
            },
            {
                "kind": "scholarship",
                "title": "Стипендия",
                "value": "Отказано",
                "updated_at": TODAY,
            },
            {"kind": "final", "title": "Exam", "value": "Назначен", "updated_at": NOW},
        ),
    )
    text = await scholarship_answer(reg, QUESTION, "scholarship")
    assert "«Отказано»" in text.split(". ", 1)[0] and "«Назначена»" not in text
    assert "итоговым баллам" in text


@pytest.mark.asyncio
async def test_owner_report_is_attributed_and_never_inferred_from_a_question():
    statement = (
        "Ну я вернул степу(степеньдия), я закрыл все предметы выше 70 процентов."
    )
    reg = registry()
    assert "Поздравляю" in await scholarship_answer(reg, statement, "scholarship")
    reg.call.assert_not_awaited()
    text = await scholarship_answer(reg, QUESTION, "scholarship", previous=statement)
    assert "По твоим словам" in text and "По баллам этого хватает" in text
    for previous in [
        "Я закрыл все предметы выше 70%?",
        "Если я закрыл все предметы выше 70%",
        "Он написал «я закрыл все предметы выше 70%».",
    ]:
        text = await scholarship_answer(reg, QUESTION, "scholarship", previous=previous)
        assert "По твоим словам" not in text and "Поздравляю" not in text
