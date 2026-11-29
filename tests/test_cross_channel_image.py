"""Exercise the shared owner dialogue with local PNGs and a scripted model."""
import base64
import io
import json
import time
from unittest.mock import AsyncMock, Mock

from PIL import Image
import pytest

from telegram_agata.auth import ServiceError
from telegram_agata.entry import App


def answer(text):
    return [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}]


@pytest.mark.asyncio
async def test_text_request_and_voice_acknowledgement_keep_original_task(tmp_path, monkeypatch):
    monkeypatch.setenv("AGATA_HOME", str(tmp_path))
    monkeypatch.setenv("AGATA_LOCAL_EMBEDDINGS", "0")
    monkeypatch.setenv("AGATA_REPLY_MODE", "text")
    provider = Mock(infer=AsyncMock(return_value=answer("Пришли скриншот окна ошибки.")))
    app = App(tmp_path, provider=provider, save_facts=False)
    question = "Почему установка прерывается сразу после запуска?"

    reply = await app.owner_request(event={"messages": [{
        "id": 5, "owner_typed": True, "sent_at": int(time.time()), "text": question,
    }]})
    assert "Telegram" in reply["text"]
    assert "Telegram · текстовое сообщение" in provider.infer.await_args.args[0]
    assert json.loads(app.state.setting("pending_image_request"))["kind"] == "screenshot"

    ack = await app.owner_request(text="Да, сейчас пришлю скриншот", input_kind="voice")
    assert "скриншот" in ack["text"]
    confirmed = json.loads(app.state.setting("pending_image_request"))
    assert confirmed["question"] == question and "return_voice" not in confirmed
    assert provider.infer.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_first_image", [False, True])
async def test_desktop_voice_request_continues_with_telegram_photo_after_restart(tmp_path, monkeypatch, fail_first_image):
    monkeypatch.setenv("AGATA_HOME", str(tmp_path))
    monkeypatch.setenv("AGATA_LOCAL_EMBEDDINGS", "0")
    monkeypatch.setenv("AGATA_REPLY_MODE", "text")
    monkeypatch.setenv("AGATA_LIFEOS_BASE_URL", "")
    monkeypatch.setenv("AGATA_LIFEOS_TOKEN_FILE", "")
    question = "Какой из двух разъёмов подходит к моей панели?"
    caption = "Крайний справа, рядом с зелёной меткой."
    picture_answer = "Подходит разъём рядом с зелёной меткой."
    request = [{"type": "function_call", "name": "request_image", "call_id": "panel",
                "arguments": json.dumps({"kind": "photo", "focus": "разъёмы на панели"})}]
    desktop_provider = Mock(infer=AsyncMock(return_value=request))
    desktop = App(tmp_path, provider=desktop_provider, save_facts=False)

    asked = await desktop.owner_request(text=question, input_kind="voice")
    assert "фото" in asked["text"] and "Telegram" in asked["text"] and "разъёмы" in asked["text"]
    initial = desktop_provider.infer.await_args
    assert "ПК · голос с микрофона" in initial.args[0]
    assert any(tool["name"] == "request_image" for tool in initial.args[2])
    assert initial.kwargs["image"] is False
    pending = desktop.state.setting("pending_image_request")
    assert json.loads(pending)["question"] == question
    origin = json.loads(pending)["id"]
    assert origin < 0 and json.loads(pending)["return_voice"] is True

    outputs = [answer(picture_answer), answer("Мы обсуждали разъёмы панели.")]
    if fail_first_image:
        outputs.insert(0, ServiceError("vision_unavailable"))
    provider = Mock(infer=AsyncMock(side_effect=outputs))
    chat = App(tmp_path, provider=provider, save_facts=False)
    ack = await chat.owner_request(event={"messages": [{
        "id": 31, "owner_typed": True, "sent_at": int(time.time()), "text": "Да, сейчас пришлю фото",
    }]})
    assert "Telegram" in ack["text"]
    pending = chat.state.setting("pending_image_request")
    assert json.loads(pending)["id"] == origin and json.loads(pending)["return_voice"] is True
    files = tmp_path / "telegram" / "files"
    files.mkdir(parents=True, exist_ok=True)
    path = files / "panel.png"
    pixels = Image.new("RGB", (12, 8), "navy")
    pixels.putpixel((9, 3), (0, 220, 10))
    pixels.save(path)
    message = {"id": 34, "sent_at": int(time.time()), "text": caption, "reply_to": 150, "reply_origin": 31,
               "attachments": [{"id": "panel-photo", "kind": "image", "path": str(path)}]}
    if fail_first_image:
        failed = await chat.owner_request(event={"messages": [message]})
        assert failed["text"] != picture_answer
        assert chat.state.setting("pending_image_request") == pending
        with chat.state.db() as db:
            assert db.execute("select count(*) from desktop_voice_replies").fetchone()[0] == 0
        assert not any(caption in m["content"] for m in chat.state.history())
        message = {**message, "id": 35, "sent_at": int(time.time())}

    assert await chat.owner_request(event={"messages": [message]}) == {"text": picture_answer}
    actual = provider.infer.await_args
    assert "Telegram · изображение" in actual.args[0] and actual.kwargs["image"] is True
    body = actual.args[1][-1]["content"]
    assert body[0]["text"] == f"{question}\n{caption}"
    assert any(caption in item.get("text", "") for item in body[1:])
    image_url, = [item["image_url"] for item in body if item["type"] == "input_image"]
    header, data = image_url.split(",", 1)
    assert header == "data:image/png;base64"
    with Image.open(io.BytesIO(base64.b64decode(data, validate=True))) as decoded:
        assert decoded.size == pixels.size and decoded.tobytes() == pixels.tobytes()
    assert chat.state.setting("pending_image_request") is None
    with chat.state.db() as db:
        queued, = db.execute("select request_id,text,expires_at from desktop_voice_replies").fetchall()
        assert queued["request_id"] == origin and queued["text"] == picture_answer
        assert abs(queued["expires_at"] - int(time.time()) - 3600) < 5

    returned = App(tmp_path, provider=provider, save_facts=False)
    out = await returned.owner_request(text="О чём мы только что говорили?", input_kind="text")
    assert out == {"text": "Мы обсуждали разъёмы панели."}
    latest = provider.infer.await_args
    assert "ПК · текст с клавиатуры" in latest.args[0] and latest.kwargs["image"] is False
    prior = [item["content"] for item in latest.args[1] if isinstance(item.get("content"), str)]
    assert any("ПК · голос с микрофона" in line and question in line for line in prior)
    assert any("Telegram · изображение" in line and caption in line for line in prior)
    assert picture_answer in prior
    assert returned.state.setting("pending_image_request") is None
    await returned.owner_request(text="/new")
    with returned.state.db() as db:
        assert db.execute("select count(*) from desktop_voice_replies").fetchone()[0] == 0


@pytest.mark.asyncio
async def test_unsolicited_image_does_not_trigger_a_pending_voice_return(tmp_path, monkeypatch):
    monkeypatch.setenv("AGATA_HOME", str(tmp_path))
    monkeypatch.setenv("AGATA_LOCAL_EMBEDDINGS", "0")
    monkeypatch.setenv("AGATA_REPLY_MODE", "text")
    provider = Mock(infer=AsyncMock(return_value=answer("Это красное поле.")))
    app = App(tmp_path, provider=provider, save_facts=False)
    await app.owner_request(text="Сейчас пришлю фото, найди код ошибки.", input_kind="voice")
    pending = app.state.setting("pending_image_request")
    assert json.loads(pending)["return_voice"] is True
    path = tmp_path / "telegram" / "files" / "forward.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), "red").save(path)
    out = await app.owner_request(event={"messages": [{
        "id": 16, "sent_at": int(time.time()), "indirect": True, "text": "Из другой переписки",
        "attachments": [{"id": "red", "kind": "image", "path": str(path)}],
    }]})
    assert out["text"] == "Это красное поле."
    assert app.state.setting("pending_image_request") == pending
    with app.state.db() as db:
        assert db.execute("select count(*) from desktop_voice_replies").fetchone()[0] == 0
