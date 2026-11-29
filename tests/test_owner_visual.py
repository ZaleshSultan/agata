import io
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from PIL import Image
from telegram_agata.auth import ServiceError
from telegram_agata.entry import App


class VisualOwnerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.app = App(Path(folder))
        self.app.provider.infer = AsyncMock(
            return_value=[
                {
                    "type": "message",
                    "content": [
                        {"type": "output_text", "text": "Вижу красный квадрат."}
                    ],
                }
            ]
        )
        data = io.BytesIO()
        Image.new("RGB", (64, 64), "red").save(data, "JPEG")
        self.capture = self.enterContext(
            patch("telegram_agata.visual_request.take_frame", new_callable=AsyncMock)
        )
        self.capture.return_value = data.getvalue()

    async def request(self, text, **fields):
        return await self.app.handle(
            {
                "messages": [
                    {
                        "id": 3,
                        "text": text,
                        "owner_typed": True,
                        "sent_at": int(time.time()),
                        **fields,
                    }
                ]
            }
        )

    async def test_camera_and_screen_each_take_one_frame(self):
        for surface, phrase in (
            ("camera", "Через вебку посмотри что у меня происходит в комнате"),
            ("camera", "Чекни что у меня в комнате"),
            ("desktop", "Что у меня на экране?"),
        ):
            with self.subTest(phrase=phrase):
                self.capture.reset_mock()
                out = await self.request(phrase)
                if surface == "camera":
                    self.assertIn("красный", out["photo_caption"])
                    self.assertEqual(Path(out["camera_photo_path"]).read_bytes(), self.capture.return_value)
                else:
                    self.assertIn("красный", out["text"])
                self.capture.assert_awaited_once_with(surface)
                args, kwargs = self.app.provider.infer.call_args
                self.assertTrue(
                    args[1][0]["content"][1]["image_url"].startswith("data:image/")
                )
                self.assertEqual(kwargs, {"tools": (), "image": True})
        self.assertEqual(self.app.state.history(), [])

    async def test_delivery_preference_uses_recent_camera_context_and_survives_restart(self):
        self.app.state.turn(101, "Прежний разговор", "Прежний ответ")
        no_context = await self.request("В следующий раз присылай фото тоже")
        self.assertIn("источника", no_context["text"])
        await self.request("Посмотри через вебку")
        saved = await self.request("В следующий раз присылай только описание")
        self.assertIn("Запомнила", saved["text"])
        self.app = App(self.app.state.root, provider=self.app.provider)
        again = await self.request("Посмотри через вебку ещё раз")
        self.assertEqual(again, {"text":"Вижу красный квадрат."})
        await self.request("В следующий раз присылай фото тоже")
        self.assertIn("camera_photo_path", await self.request("Посмотри через вебку ещё раз"))
        self.assertTrue(any(t["content"] == "Прежний разговор" for t in self.app.state.history()))

    async def test_indirect_and_replayed_request_does_not_capture(self):
        for fields in (
            {"owner_typed": False},
            {"indirect": True},
            {"album_id": 3},
            {"sent_at": 0},
            {"attachments": [{}]},
        ):
            for phrase, command in (
                ("Что у меня на экране?", "/desktop"),
                ("Чекни что у меня в комнате", "/camera"),
            ):
                result = await self.request(phrase, **fields)
                self.assertIn(command, result["text"])
        self.capture.assert_not_awaited()
        self.app.provider.infer.assert_not_awaited()

    async def test_model_failure_does_not_capture_twice(self):
        self.app.provider.infer.side_effect = ServiceError("usage_limit")
        out = await self.request("Что у меня на экране?")
        self.assertIn("Снимок с экрана получен", out["text"])
        self.capture.assert_awaited_once()
