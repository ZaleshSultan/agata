import asyncio
import io
import json
import sqlite3
from contextlib import closing

from telegram_agata.input_origin import active_input_kind, input_kind, input_label
from telegram_agata.state import State


def test_transport_metadata_determines_kind():
    assert input_kind([{"text": "Я говорю в микрофон", "owner_typed": True}]) == "text"
    assert input_kind([{"owner_voice": True}]) == "voice"
    assert input_kind([{"attachments": [{"kind": "voice"}], "indirect": True}]) == "indirect_voice"
    assert input_kind([{"text": "подпись", "attachments": [{"kind": "image"}]}]) == "image"
    assert input_kind([{"attachments": [{"kind": "audio"}, {"kind": "image"}]}]) == "mixed"
    assert input_kind([{"input_kind": "voice", "text": "текст"}], desktop=True) == "voice"
    assert input_kind([{"text": "голос"}], desktop=True) == "text"
    assert "private-marker" not in input_label("telegram", "private-marker")


def test_existing_database_keeps_unknown_input_and_persists_new_kinds(tmp_path):
    with closing(sqlite3.connect(tmp_path / "agata.db")) as db, db:
        db.execute("""CREATE TABLE owner_turns(sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                   message_id INTEGER NOT NULL UNIQUE, surface TEXT NOT NULL, question TEXT NOT NULL,
                   answer TEXT NOT NULL, recorded_at TEXT)""")
        db.execute("INSERT INTO owner_turns VALUES(1,17,'telegram','До обновления','Да',NULL)")
    state = State(tmp_path)
    token = active_input_kind.set("voice")
    try:
        state.turn(-1, "Я говорю", "Слышу")
        state.turn(18, "Я пишу", "Вижу", input_kind="text")
    finally:
        active_input_kind.reset(token)
    state = State(tmp_path)
    history = state.history(include_input=True)
    assert [m["content"] for m in history[::2]] == [
        "[Telegram · способ ввода неизвестен]\nДо обновления",
        "[ПК · голос с микрофона]\nЯ говорю",
        "[Telegram · текстовое сообщение]\nЯ пишу",
    ]
    assert [m["content"] for m in state.history()[::2]] == ["До обновления", "Я говорю", "Я пишу"]
    for ident in range(20, 31):
        state.turn(ident, "q" * 7000, str(ident) + "a" * 7000, input_kind="text")
    capped = state.history(include_input=True)
    assert sum(len(m["content"]) for m in capped) <= 24_000
    assert capped[-1]["content"].startswith("30")


def test_local_protocol_rejects_invalid_origin_and_preserves_old_requests(monkeypatch):
    from telegram_agata import owner_desktop

    class Stub:
        async def owner_request(self, *, text, local_answer, input_kind="text"):
            return {"text": f"{input_kind}/{text}"}

    monkeypatch.setattr(owner_desktop, "App", lambda *args, **kwargs: Stub())
    monkeypatch.setattr(owner_desktop, "load_settings", lambda: None)
    requests = [{"text": "старый"}, {"text": "новый", "input_kind": "voice"},
                {"text": "новый", "input_kind": "text"}]
    requests.extend({"text": "неверный", "input_kind": k} for k in (None, "image", [], False))
    reader = io.StringIO("".join(json.dumps(r) + "\n" for r in requests))
    writer = io.StringIO()
    asyncio.run(owner_desktop.serve(True, reader, writer))
    responses = [json.loads(line)["text"] for line in writer.getvalue().splitlines()]
    assert responses[:3] == ["text/старый", "voice/новый", "text/новый"]
    assert responses[3:] == ["Не удалось прочитать запрос с ноутбука."] * 4
