import pytest

from telegram_agata.term_guidance import active_period, upcoming_work


def read(rows, status="success", **metadata):
    return {
        "retrieved_at": "2026-11-25T21:30:00Z",
        "status": status,
        "data": {"items": rows, "timezone": "Asia/Qyzylorda", **metadata},
    }


def period(kind, start="2026-11-26", end="2026-11-28", **override):
    return dict(
        {
            "kind": "calendar_period",
            "status": "confirmed",
            "period": kind,
            "starts_on": start,
            "ends_on": end,
        },
        **override,
    )


def work(title, due, state="open", course="Графика", **fields):
    return dict(title=title, due_at=due, state=state, course=course, **fields)


def test_calendar_uses_local_dates_and_confirmed_periods_including_the_last_day():
    teaching = period("teaching", "2026-09-01", "2026-11-30")
    exams = period("exam_session", end="2026-11-26")
    assert active_period(read([teaching, exams], status="partial")) == (
        "По академическому календарю сейчас идёт экзаменационная сессия до 26 ноября включительно."
    )
    assert "учебная часть триместра" in active_period(
        read([teaching, {**exams, "status": "proposed"}])
    )
    assert (
        active_period(
            read(
                [
                    period("vacation"),
                    period("exam_session", timezone="America/New_York"),
                    period("teaching", end="вчера"),
                ]
            )
        )
        == ""
    )
    assert active_period(read([teaching], status="stale")) == ""
    assert " до " not in active_period(read([exams, period("exam_session")]))


def test_open_work_prioritizes_urgent_dates_and_ties_by_course_and_preserves_date_only():
    rows = [
        work("Просроченная", "2026-11-25T10:00Z"),
        work("Через месяц", "2026-12-26"),
        work("Реферат", "2026-11-27T04:00Z"),
        work("Assignment проект", "2026-11-27T05:15Z", course="Computer Networks"),
        work("Нужно сегодня", "2026-11-26"),
        work("Давно сдано", "2026-11-26", "graded"),
        work("Нет срока", None),
    ]
    answer = upcoming_work(
        read(rows, status="partial"), priority_courses=["Компьютерные сети"]
    )
    assert answer.splitlines() == [
        "• Сдай «Нужно сегодня» (Графика). Срок — 26 ноября.",
        "• Сдай «задание проект» (Компьютерные сети). Срок — 27 ноября в 10:15.",
    ]


def test_duplicate_submission_suppresses_stale_open_copy_and_unknown_state_is_not_a_debt():
    rows = [
        work("Диплом", "2026-11-26T18:00Z", "pending", course="Operating Systems"),
        work(
            "Диплом",
            "2026-11-26T23:00+05:00",
            "submitted",
            course="Операционные системы",
        ),
        work("Этюд", "2026-11-26T19:00Z", "unknown"),
        work("Этюд", "2026-11-26T19:00Z", "unknown"),
        work("Коллоквиум", "2026-11-27", "not_submitted", kind="midterm"),
    ]
    answer = upcoming_work(read(rows))
    assert "Диплом" not in answer
    assert answer.count("Этюд") == 1
    assert "Проверь статус сдачи «Этюд»" in answer
    assert "Подготовься к контролю «Коллоквиум»" in answer
    assert upcoming_work(read(rows, "stale")) == ""


@pytest.mark.parametrize(
    "value",
    [
        None,
        {},
        {"status": "unavailable", "data": None},
        {**read([]), "retrieved_at": None},
        read([None, {"due_at": 3}]),
    ],
)
def test_unusable_envelopes_have_no_guidance(value):
    assert active_period(value) == upcoming_work(value) == ""
