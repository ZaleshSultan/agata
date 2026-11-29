from unittest.mock import AsyncMock, Mock, patch

import pytest
from PIL import Image

from telegram_agata.academic_routing import lifeos_tool_requested, scholarship_request
from telegram_agata.entry import App
from telegram_agata.planning import planning_query


@pytest.mark.parametrize(
    ("question", "intent"),
    [
        ("Я вернул степу ?", "scholarship"),
        ("Ну я вернул степу(степеньдия), я закрыл все предметы выше 70 процентов.", "scholarship"),
        ("Сохранилась ли у меня стипендия?", "scholarship"),
        ("Вышел ли я на стипуху?", "scholarship"),
        ("Я получу степендию?", "scholarship"),
        ("Как у меня дела со стипендией?", "scholarship"),
        ("Мне хватит баллов на степу?", "scholarship"),
        ("Я на степе?", "scholarship"),
        ("А со степой у меня всё в порядке?", "scholarship"),
        ("У меня будет стипендия в следующем триместре?", "scholarship"),
        ("Как правильно закрыть триместр?", "trimester_plan"),
        ("Как составить план на триместр?", "trimester_plan"),
        ("Что мне ещё сдать в этом семестре?", "trimester_plan"),
        ("Посоветуй, как мне сохранить степу", "trimester_plan"),
        ("Что подтянуть, чтобы не потерять стипуху?", "trimester_plan"),
        ("Сколько баллов добрать до стипендии?", "trimester_plan"),
        ("Что сделать, чтобы закрыть триместр на стипендию?", "trimester_plan"),
        ("Я вернул Стёпу?", None),
        ("Я вернул Степу домой?", None),
        ("Я вернул степу из школы?", None),
        ("Я вернул деньги степе?", None),
        ("У Стёпы будет стипендия?", None),
        ("Стёпа вернул стипендию?", None),
        ("Как закрыть сессию в браузере?", None),
        ("Как в Python закрыть сессию?", None),
        ("Как закрыть все курсы на Coursera?", None),
        ("Позвони Стёпе", None),
        ("Кто такой Степа?", None),
        ("Переведи: я вернул степу?", None),
        ("Она спросила «Я вернул степу?»", None),
        ("Прочитай на фото, получу ли я стипендию", None),
        ("Что такое стипендия?", None),
        ("Когда стипендия поступит на карту?", None),
        ("Как подать заявку на стипендию за границей?", None),
        ("Когда начинается триместр?", None),
    ],
)
def test_scholarship_is_resolved_in_context(question, intent):
    assert scholarship_request(question) == intent
    assert scholarship_request(question, has_images=True) is None
    if intent:
        assert lifeos_tool_requested(question)


def test_followup_uses_only_a_linked_study_topic():
    assert scholarship_request("А что мне подтянуть?", previous="Я вернул степу?") == "trimester_plan"
    assert scholarship_request("А что мне подтянуть?", previous="Я закрыл все предметы выше 70%") == "trimester_plan"
    assert scholarship_request("Я закрыл все предметы выше 70%", previous="Я вернул степу?") == "scholarship"
    assert scholarship_request("Ну я её вернул?", previous="Моя стипендия сохранилась?") == "scholarship"
    assert scholarship_request("А что мне подтянуть?", previous="Я вернул Стёпу домой") is None
    assert scholarship_request("А что мне подтянуть?") is None
    assert scholarship_request("Что подтянуть на велосипеде?", previous="Я вернул степу?") is None


def test_hypothetical_score_goes_to_conversation_with_available_academic_data():
    question = "Если я получу 50% за экзамен, у меня будет степа?"
    assert scholarship_request(question) is None
    assert lifeos_tool_requested(question)
    assert planning_query(question, None) == (None, False)


def test_general_or_quoted_question_does_not_read_personal_results():
    for question in ["Переведи «Я получу стипендию?»", "Что такое стипендия?", "Я вернул Степу?"]:
        assert planning_query(question, None) == (None, False)
        assert not lifeos_tool_requested(question)


@pytest.mark.asyncio
async def test_followup_restores_owner_topic_and_photo_stays_visual(tmp_path, monkeypatch):
    monkeypatch.setenv("AGATA_HOME", str(tmp_path))
    monkeypatch.setenv("AGATA_REPLY_MODE", "text")
    provider = Mock(infer=AsyncMock(return_value=[
        {"type": "message", "content": [{"type": "output_text", "text": "Вижу оценку."}]}
    ]))
    app = App(tmp_path, provider)
    app.lifeos = Mock(configured=True)
    statement = "Я закрыл все предметы выше 70 процентов."
    app.state.turn(10, statement, "Поздравляю!")
    app.state.turn(11, "Какая погода?", "Солнечно.")
    with patch("telegram_agata.entry.scholarship_answer", AsyncMock(return_value="Учебный ответ.")) as answer:
        async def send(ident, question, **fields):
            return await app.handle({"messages": [{"id": ident, "text": question, **fields}]})

        result = await send(12, "Я вернул степу ?", reply_origin=10, reply_to=20)
        assert result["text"] == "Учебный ответ."
        assert answer.await_args.args[1:] == ("Я вернул степу ?", "scholarship")
        assert answer.await_args.kwargs["previous"] == statement
        await send(13, "А что мне подтянуть?")
        assert answer.await_args.args[2] == "trimester_plan"
        result = await send(14, "А что мне подтянуть?", reply_to=11)
        assert result["text"] == "Вижу оценку."
        folder = tmp_path / "telegram" / "files"
        folder.mkdir(exist_ok=True, parents=True)
        photo = folder / "report.png"
        Image.new("RGB", (8, 8)).save(photo)
        await send(15, "Я вернул степу?", attachments=[{"id": "photo15", "kind": "image", "path": str(photo)}])
        await send(16, "Я вернул степу?", reply_to=15)
        assert provider.infer.await_args.kwargs["image"] is True
        assert answer.await_count == 2
        app.lifeos.read.assert_not_called()
