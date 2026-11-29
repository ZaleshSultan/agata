import pytest

from telegram_agata import pending_image
from telegram_agata.state import State


@pytest.mark.parametrize(("text", "kind", "promised"), [
    ("Сейчас скину скрин в Telegram, прочитай ошибку", "screenshot", True),
    ("Посмотри фото, которое я потом отправлю", "photo", True),
    ("Я позже прикреплю изображение", "image", True),
    ("Что на последнем скриншоте?", "screenshot", False),
    ("Я не пришлю фотографию", "photo", False),
    ("Что будет, если я отправлю фото?", "photo", False),
])
def test_future_image_wording(text, kind, promised):
    assert pending_image.expected_image_kind(text) == kind
    assert pending_image.expects_future_image(text) is promised
    assert "Telegram" in pending_image.image_prompt(kind)
    assert "текст ошибки" in pending_image.image_prompt(kind, "текст ошибки")


def test_image_prompt_does_not_repeat_an_upload_request_from_model_focus():
    focus = "Пришли фото комнаты или свежий кадр с веб-камеры — посмотрю, что происходит."
    assert pending_image.image_prompt("photo", focus) == "Пришли фото в наш личный чат в Telegram."


def test_pending_album_binding_survives_restart_and_is_consumed_once(tmp_path, monkeypatch):
    now = 1770000000
    monkeypatch.setattr(pending_image.time, "time", lambda: now)
    state = State(tmp_path)
    with state.db() as db:
        old = pending_image.create_pending(db, 5, "Первый вопрос", "image")
        later = pending_image.create_pending(db, -1, "Что написано в ошибке?", "screenshot")
        pending_image.clear_pending(db, old)
    state = State(tmp_path)
    first = {"id": 12, "sent_at": now, "attachments": [{"kind": "image"}], "album_id": "8"}
    second = {**first, "id": 13, "text": "ошибка при входе"}
    assert pending_image.matching_pending(state, [first, second]) == later
    for bad in ({"indirect": True}, {"sent_at": now - 1}, {"sent_at": True},
                {"sent_at": None}, {"reply_to": 98}, {"text": "/new"}, {"attachments": [{"kind": "audio"}]}):
        assert pending_image.matching_pending(state, [first, {**second, **bad}]) is None
    with state.db() as db:
        attached = pending_image.create_pending(db, 10, "Что на фото?", "photo")
    assert pending_image.matching_pending(state, [{**first, "reply_to": 25, "reply_origin": 10}]) == attached
    assert pending_image.matching_pending(state, [{**first, "id": 8}]) is None
    now += 3600
    assert pending_image.matching_pending(state, [{**first, "sent_at": now}]) is None
    with state.db() as db:
        pending_image.clear_pending(db, attached)
    assert state.setting("pending_image_request") is None


def test_voice_return_transaction_and_retention(tmp_path):
    state = State(tmp_path)
    with state.db() as db:
        db.execute("INSERT INTO desktop_voice_replies VALUES(-10,'expired',0)")
        pending = pending_image.create_pending(db, -1, "Прочитай строку", "screenshot", return_voice=True)

    with pytest.raises(RuntimeError), state.db() as db:
        state.turn(11, "Строка", "Текст", connection=db)
        pending_image.clear_pending(db, pending, answer="Текст")
        raise RuntimeError("simulate interrupted commit")
    assert not state.history()
    assert pending_image.read_pending(state) == pending
    with state.db() as db:
        assert db.execute("select text from desktop_voice_replies where request_id=-1").fetchone() is None
        pending_image.clear_pending(db, pending, answer="А" * 9000)
        pending_image.clear_pending(db, pending, answer="Другой ответ")
        retried = pending_image.create_pending(db, -1, "Повтор", "screenshot", return_voice=True)
        pending_image.clear_pending(db, retried, answer="Другой ответ")
        legacy = pending_image.create_pending(db, -2, "По старому запросу", "photo")
        assert "return_voice" not in legacy
        pending_image.clear_pending(db, legacy, answer="Только Telegram")
        rows = [tuple(row) for row in db.execute("select request_id,text from desktop_voice_replies")]
        assert rows == [(-1, "А" * 8000)]
