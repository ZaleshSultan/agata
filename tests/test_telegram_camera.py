import asyncio
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

from telegram_agata.desktop import camera_requested
from telegram_agata.entry import App
from vision.camera import CameraCaptureError


class CameraReplyTests(IsolatedAsyncioTestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.app = App(self.root, provider=Mock(infer=AsyncMock()))
        self.app.state.configure("mode", "both")
        self.capture = self.enterContext(
            patch("vision.camera.capture_camera_photo", new_callable=AsyncMock)
        )
        self.capture.return_value = b"synthetic frame"

    async def send(self, text, **fields):
        item = {
            "id": 1,
            "text": text,
            "owner_typed": True,
            "sent_at": int(time.time()),
            **fields,
        }
        return await self.app.handle({"messages": [item]})

    async def test_one_photo_and_no_text_voice_or_memory(self):
        reply = await self.send("Агата, пришли фото с веб-камеры, пожалуйста!")
        self.assertEqual(set(reply), {"camera_photo_path"})
        file = Path(reply["camera_photo_path"])
        self.assertEqual(file.parent, self.root / "private" / "camera")
        self.assertRegex(file.name, r"^[0-9a-f]{32}\.jpg$")
        self.assertEqual(file.read_bytes(), b"synthetic frame")
        self.assertEqual(self.app.state.history(), [])
        self.app.provider.infer.assert_not_awaited()
        self.capture.assert_awaited_once_with()

    def test_names_are_explicit_camera_photo_requests(self):
        for phrase in (
            "/camera",
            "/webcam",
            "Сфоткай меня на вебку",
            "Выведи изображение веб камеры ?",
            "Сделай один снимок с моей веб-камеры",
            "Покажи, что видит веб-камера",
        ):
            self.assertTrue(camera_requested(phrase), phrase)
        for phrase in (
            "Сделай фото",
            "Включи камеру",
            "Как сделать фото с веб-камеры?",
            "Каждую минуту присылай фото с веб-камеры",
            "Она сказала «пришли фото с веб-камеры»",
            "Покажи фото с камеры друга",
            "/desktop",
        ):
            self.assertFalse(camera_requested(phrase), phrase)

    async def test_stale_forwarded_or_undated_command_does_not_open_camera(self):
        now = int(time.time())
        for fields in (
            {"owner_typed": False},
            {"owner_typed": None},
            {"attachments": [{"kind": "image"}]},
            {"sent_at": now - 601},
            {"sent_at": None},
            {"sent_at": now + 300},
        ):
            with self.subTest(fields=fields):
                reply = await self.send("/camera", **fields)
                self.assertEqual(set(reply), {"text"})
                self.assertIn("/camera", reply["text"])
        self.capture.assert_not_awaited()

    async def test_busy_or_cancelled_camera_leaves_no_image(self):
        self.capture.side_effect = CameraCaptureError("Камера занята.")
        self.assertEqual(await self.send("/camera"), {"text": "Камера занята."})
        self.capture.side_effect = asyncio.CancelledError
        with self.assertRaises(asyncio.CancelledError):
            await self.send("/camera")
        self.assertFalse((self.root / "private" / "camera").exists())
