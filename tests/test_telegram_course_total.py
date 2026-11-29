"""Owner dialogue regressions with synthetic Moodle report rows and timestamps."""

import time
from unittest.mock import AsyncMock, Mock, call

import pytest
from PIL import Image

from telegram_agata.academic_routing import total_subject
from telegram_agata.academic_summary import course_total_answer
from telegram_agata.entry import App

QUESTION = "Какой тотал за русский язык ?"
COURSE = "Kazakh (Russian) Language 1 (C1) | Example teacher"
READ_AT = "2026-02-11T08:30:00Z"
FRESH = "2026-02-11T05:42:00Z"
OLD = "2026-02-08T01:12:00Z"


def row(**changes):
    return {
        "course": COURSE,
        "report_status": "unconfirmed",
        "freshness": "current",
        "coverage": "complete",
        "synced_at": FRESH,
        "regterm": 83,
        "final": 56,
        "total": 83,
        **(
            {"overview_source": "moodle_grade_overview"}
            if "overview_grade" in changes
            else {}
        ),
        **changes,
    }


def report(*rows, status="success"):
    return {
        "status": status,
        "source": "LifeOS · Moodle",
        "retrieved_at": READ_AT,
        "updated_at": FRESH,
        "data": {
            "items": list(rows),
            "coverage": "complete",
            "timezone": "Asia/Almaty",
        },
    }


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("AGATA_HOME", str(tmp_path))
    monkeypatch.setenv("AGATA_REPLY_MODE", "text")
    monkeypatch.setenv("AGATA_LOCAL_EMBEDDINGS", "0")
    provider = Mock(
        infer=AsyncMock(
            return_value=[
                {
                    "type": "message",
                    "content": [
                        {"type": "output_text", "text": "Ответ на другой вопрос."}
                    ],
                },
            ]
        )
    )
    owner = App(tmp_path, provider=provider)
    owner.lifeos = Mock(configured=True)
    owner.lifeos.read.return_value = report(status="empty")
    return owner


async def send(app, ident, question, **fields):
    message = {
        "id": ident,
        "text": question,
        "owner_typed": True,
        "sent_at": int(time.time()),
        **fields,
    }
    return (await app.handle({"messages": [message]}))["text"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (QUESTION, "русский язык"),
        ("Какой итоговый балл по курсу «Алгебра»?", "алгебра"),
        ("А какой тотал?", ""),
        ("Посчитай итоги по всем предметам", None),
        ("Что значит тотал по матчу?", None),
        ("Какой итог по договору?", None),
        ("Она спросила «какой тотал за русский язык?»", None),
        ("Какая оценка по «Алгебре»?", "алгебре"),
        ("Покажи мои оценки", None),
        ("Объясни, как рассчитывается итог по русскому языку", None),
    ],
)
def test_owner_intent_preserves_other_requests(text, expected):
    assert total_subject(text) == expected
    assert total_subject(text, has_images=True) is None


@pytest.mark.asyncio
async def test_original_question_does_not_reuse_register_old_answer_or_memory(app):
    app.state.turn(10, QUESTION, "В прошлый раз я назвала 91.")
    app.state.save("В тестовом сообщении раньше фигурировало 91.", "semantic")
    app.lifeos.read.return_value = report(row())
    text = await send(app, 11, QUESTION)
    assert "Moodle" in text and "подтвержд" in text.casefold()
    assert all(value not in text for value in ("83", "91", "56", "Example teacher"))
    app.lifeos.read.assert_called_once_with("course_reports", None)
    app.provider.infer.assert_not_awaited()


def test_recent_overview_uses_its_own_time_even_when_report_is_stale():
    item = row(
        overview_grade=74.5,
        overview_synced_at=FRESH,
        synced_at=OLD,
        coverage="partial",
        freshness="stale",
    )
    result = course_total_answer(report(item, status="stale"), "русский язык")
    assert "Moodle" in result and "74,5" in result
    assert "10:42" in result and "Алматы" in result
    assert all(value not in result for value in ("83", "56", "Example teacher"))


@pytest.mark.parametrize(
    "bad_time", [None, OLD, "2026-02-11T05:42:00", "2026-02-12T08:30:00Z"]
)
def test_fresh_term_timestamp_cannot_refresh_unverified_overview(bad_time):
    result = course_total_answer(
        report(row(overview_grade=97, overview_synced_at=bad_time)), "русский язык"
    )
    assert "подтвержд" in result.casefold()
    assert all(value not in result for value in ("97", "83", "56"))


@pytest.mark.parametrize("invalid", [True, float("nan"), -1, "74,50"])
def test_only_numeric_moodle_projection_is_eligible(invalid):
    result = course_total_answer(
        report(row(overview_grade=invalid, overview_synced_at=FRESH)), "русский язык"
    )
    assert "подтвержд" in result.casefold()


def test_register_provenance_cannot_confirm_overview():
    result = course_total_answer(
        report(
            row(
                overview_grade=94,
                overview_synced_at=FRESH,
                overview_source="register_term",
            )
        ),
        "русский язык",
    )
    assert "94" not in result and "подтвержд" in result.casefold()


@pytest.mark.parametrize("source", ["overview", "reported"])
def test_zero_is_a_grade_in_either_confirmed_source(source):
    item = (
        row(overview_grade=0, overview_synced_at=FRESH)
        if source == "overview"
        else row(
            report_status="reported",
            total=0,
        )
    )
    result = course_total_answer(report(item), "русский язык")
    assert "— 0." in result
    assert "10:42" in result


def test_language_alias_does_not_match_an_unrelated_course_title():
    result = course_total_answer(
        report(
            row(course="Russian History", overview_grade=94, overview_synced_at=FRESH)
        ),
        "русский язык",
    )
    assert "94" not in result and "Russian History" not in result


@pytest.mark.asyncio
async def test_general_grades_request_keeps_the_grades_operation(app):
    app.lifeos.read.return_value = report(
        {"course": "Пример курса", "title": "Учебная работа", "score": 7, "maximum": 10}
    )
    text = await send(app, 12, "Покажи мои оценки")
    assert "Учебная работа" in text and "7" in text
    app.lifeos.read.assert_called_once_with("grades", None)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (
            report(
                row(overview_grade=94, overview_synced_at=FRESH), status="unavailable"
            ),
            "не могу проверить",
        ),
        (report(row(total=94, report_status="ready"), status="stale"), "подтвержд"),
        (report(row(total=94, report_status="ready", synced_at=OLD)), "подтвержд"),
        (
            report(
                row(course="Russian Language A", total=94),
                row(course="Russian Language B"),
            ),
            "несколько курсов",
        ),
    ],
)
def test_denied_stale_or_ambiguous_results_do_not_disclose_a_total(data, message):
    result = course_total_answer(data, "русский язык")
    assert message in result.casefold()
    assert all(value not in result for value in ("94", "83", "56"))


@pytest.mark.asyncio
async def test_reply_restores_subject_and_rereads_source_instead_of_previous_grade(app):
    app.state.turn(40, QUESTION, "Раньше был 91.")
    app.state.turn(41, "Какой итог по алгебре?", "В старой таблице был 99.")
    app.lifeos.read.side_effect = [
        report(row(overview_grade=75, overview_synced_at=FRESH)),
        report(row(overview_grade=76, overview_synced_at=FRESH)),
    ]
    texts = [
        await send(app, 42, "А какой тотал?", reply_to=40),
        await send(app, 43, "А какой тотал?", reply_to=90, reply_origin=40),
    ]
    assert "75" in texts[0] and "76" in texts[1]
    assert all("91" not in t and "99" not in t for t in texts)
    assert app.lifeos.read.call_args_list == [call("course_reports", None)] * 2
    app.provider.infer.assert_not_awaited()
    missing = await send(app, 44, "А какой тотал?", reply_to=1001)
    assert "предмет" in missing.casefold()
    assert app.lifeos.read.call_count == 2


@pytest.mark.asyncio
async def test_attached_grade_question_uses_image_entry_point(app):
    folder = app.state.root / "telegram" / "files"
    folder.mkdir(parents=True)
    picture = folder / "sample.png"
    Image.new("RGB", (24, 24), "white").save(picture)
    await send(
        app,
        5,
        QUESTION,
        owner_typed=False,
        attachments=[
            {"kind": "image", "id": "image-5", "path": str(picture)},
        ],
    )
    app.lifeos.read.assert_not_called()
    assert app.provider.infer.await_args.kwargs["image"] is True
    await send(app, 6, QUESTION, reply_to=5)
    app.lifeos.read.assert_not_called()
    assert app.provider.infer.await_count == 2
    assert app.provider.infer.await_args.kwargs["image"] is True
