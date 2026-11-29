import asyncio
import json
import re

import pytest

from telegram_agata.entry import App
from telegram_agata.memory_attribution import AnswerSources, followup
from telegram_agata.state import State


def remember(state, content):
    ident = state.save(content, "preference", "telegram")
    return ident, state.repository.get(ident).updated_at


def ask(state, text, ident, target=None, **kwargs):
    item = {"id": ident, "text": text}
    if target is not None:
        item.update(reply_to=target + 999, reply_origin=target)
    return followup(state, text, item, direct=kwargs.get("direct", True),
                    writable=kwargs.get("writable", True), surface="telegram")


def test_answer_citations_exclude_uncited_and_nonexistent_records():
    sources = AnswerSources()
    rows = [{"id": 3, "updated_at": "a", "content": "Я предпочитаю бумажные карты"},
            {"id": 9, "updated_at": "b", "content": "Я выбираю вечерние рейсы"}]
    sources.include(rows)
    text, refs = sources.finish(f"Любишь карты.\n[[{sources.marker}:3,3,999]]")
    assert text == "Любишь карты." and refs == [(3, "a")]
    assert sources.finish("Вчера я смотрела карту.")[1] == []
    assert sources.finish("В записи «Я выбираю вечерние рейсы».")[1] == [(9, "b")]
    assert sources.finish("Ответ.\n[[AGATA_MEMORY_f00:9]]") == ("Ответ.", [])


def test_followup_targets_version_through_restart_then_clarifies_and_changes_one(tmp_path):
    state = State(tmp_path)
    first = remember(state, "Я выбираю утренние поезда")
    other = remember(state, "Я беру бумажный билет")
    state.turn(10, "Как я езжу?", "Поездом с билетом.", memory_refs=[first, other])
    state.turn(11, "Другая тема", "Привет")
    state = State(tmp_path)
    why = ask(state, "Откуда ты это помнишь?", 12, target=10)
    assert "в Telegram" in why and "сохранена" in why and "бумажный билет" in why
    assert "Какую запись" in ask(state, "Это уже не так", 13)
    assert len(state.records()) == 2
    assert "теперь" in ask(state, "Запись 2: исправь на: Я беру электронный билет", 14).casefold()
    assert {r["content"] for r in state.records()} == {"Я выбираю утренние поезда", "Я беру электронный билет"}
    assert "изменилась" in ask(state, "Запись 2: это уже не так", 15, target=10)
    assert "Поездом" in state.referenced_turn(10, True)


def test_time_limit_inference_outdated_and_guardrails(tmp_path):
    state = State(tmp_path)
    source = remember(state, "Мне удобнее вечерняя доставка")
    with state.db() as db:
        db.execute("UPDATE memories SET source='CONSOLIDATION' WHERE id=?", (source[0],))
    state.turn(5, "Когда удобно?", "Вечером.", memory_refs=[source])
    assert "Мой вывод" in ask(state, "Откуда ты это помнишь?", 6)
    assert "своим сообщением" in ask(state, "Это уже не так", 7, target=5, direct=False)
    assert "отключено" in ask(state, "Это уже не так", 8, target=5, writable=False)
    assert "к неделе" in ask(state, "Это было только на прошлой неделе", 9, target=5)
    expired = state.repository.get(source[0])
    assert expired.status == "EXPIRED" and expired.metadata["valid_from"] and expired.expires_at
    assert state.records() == []
    before_clear = ask(state, "Откуда ты это помнишь?", 10, target=5)
    assert "изменилась" in before_clear and "доставка" not in before_clear
    state.clear()
    assert "не связана" in ask(state, "Откуда ты это помнишь?", 11, target=5)


def test_correction_and_receipt_are_atomic_and_retryable(tmp_path, monkeypatch):
    state = State(tmp_path)
    source = remember(state, "Мне удобна среда")
    state.turn(1, "Какой день?", "Среда.", memory_refs=[source])
    correction = "Это уже не так, теперь мне удобна пятница"
    with monkeypatch.context() as patch:
        def fail(*args, **kwargs):
            raise OSError("simulated write failure")

        patch.setattr(state, "turn", fail)
        with pytest.raises(OSError):
            ask(state, correction, 2, target=1)
    assert state.records()[0]["content"] == "Мне удобна среда"
    answer = ask(state, correction, 2, target=1)
    assert "мне удобна пятница" in answer
    assert ask(state, correction, 2, target=1) == answer
    assert len(state.records()) == 1


def test_real_chat_routes_attach_only_model_cited_fact_and_preserve_reply_target(tmp_path, monkeypatch):
    class CitingProvider:
        verified = frozenset()

        async def infer(self, system, items, *args, **kwargs):
            marker = re.search(r"\[\[(AGATA_MEMORY_[a-f0-9]+):ID", system)[1]
            rows = json.loads(items[0]["content"].split(": ", 1)[1])
            return [{"type": "message", "content": [{"type": "output_text",
                    "text": f"Предпочитаешь утренние рейсы.\n[[{marker}:{rows[0]['id']}]]"}]}]

    app = App(tmp_path, CitingProvider())
    source = remember(app.state, "Я люблю синтетические утренние рейсы")
    decoy = remember(app.state, "В командировки беру бумажный билет")

    async def recall(*_):
        return [app.state.records(ids=[ident])[0] for ident, _ in [source, decoy]]

    monkeypatch.setattr(app, "recall", recall)

    def chat(ident, text, **fields):
        return asyncio.run(app.handle({"messages": [{"id": ident, "text": text, "owner_typed": True, **fields}]}))["text"]

    assert chat(10, "Какие рейсы я люблю?") == "Предпочитаешь утренние рейсы."
    chat(11, "/help")
    assert "не связана" in chat(12, "Откуда ты это помнишь?")
    answer = chat(13, "Откуда ты это помнишь?", reply_to=100, reply_origin=10)
    assert "утренние рейсы" in answer and "бумажный билет" not in answer
    assert "не связана" in chat(14, "Это уже не так", reply_to=10)
    audio_dir = tmp_path / "telegram" / "files"
    audio_dir.mkdir(parents=True, exist_ok=True)
    voice = audio_dir / "fixture.ogg"
    voice.write_bytes(b"fixture")

    async def transcribe(_):
        return {"status": "success", "text": "Это уже не так", "raw_text": "Это уже не так", "language": "ru"}

    monkeypatch.setattr(app.media, "transcribe", transcribe)
    spoken = chat(15, "", reply_to=101, reply_origin=13, owner_typed=False, owner_voice=True,
                  attachments=[{"kind": "voice", "id": "voice15", "path": str(voice)}])
    assert "неактуальную" in spoken
    assert app.state.referenced_turn(15, False) == "Это уже не так"
    assert [r["id"] for r in app.state.records()] == [decoy[0]]
