import asyncio
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

from telegram_agata.desktop import desktop_requested
from telegram_agata.entry import App, create_handler
from vision.screen import ScreenCaptureError


class DesktopPhotoTests(IsolatedAsyncioTestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.app = App(self.root, provider=Mock(infer=AsyncMock()))
        self.capture = self.enterContext(
            patch("telegram_agata.desktop.capture_desktop_photo")
        )
        self.capture.return_value = b"fixture photo"

    async def send(self, text, **fields):
        item = {"id": 7, "text": text, "owner_typed": True, "sent_at": int(time.time()), **fields}
        return await self.app.handle({"messages": [item]})

    async def test_direct_owner_gets_one_private_photo_even_in_voice_mode(self):
        self.app.state.configure("mode", "both")
        for command in (
            "/desktop",
            "Выведи изображение рабочего стола ?",
            "Агаточка, покажи мой экран!",
        ):
            with self.subTest(command=command):
                reply = await self.send(command, reply_to=19)
                self.assertEqual(set(reply), {"photo_path"})
                path = Path(reply["photo_path"])
                self.assertEqual(path.parent, self.root / "private" / "screenshots")
                self.assertRegex(path.name, r"^[a-f0-9]{32}\.jpg$")
                self.assertEqual(path.read_bytes(), b"fixture photo")
        self.assertEqual(self.capture.call_count, 3)
        self.app.provider.infer.assert_not_awaited()
        self.assertEqual(self.app.state.history(), [])

    async def test_only_the_message_just_typed_can_take_a_photo(self):
        for fields in (
            {"owner_typed": False},
            {"owner_typed": None},
            {"sent_at": None},
            {"sent_at": 1},
            {"attachments": [{"kind": "image"}]},
        ):
            self.assertEqual(set(await self.send("/desktop", **fields)), {"text"})
        with patch.dict(
            os.environ,
            {"TELEGRAM_OWNER_USER_ID": "21", "TELEGRAM_ASSISTANT_ACCOUNT_ID": "32"},
        ):
            result = await create_handler()(
                {
                    "chat_id": 99,
                    "messages": [{"id": 3, "text": "/desktop", "owner_typed": True}],
                }
            )
            self.assertEqual(result, {})
        self.capture.assert_not_called()

    def test_examples_and_existing_images_do_not_request_a_capture(self):
        for request in (
            "Она сказала «покажи рабочий стол»",
            "Не показывай рабочий стол",
            "Как сделать скриншот рабочего стола?",
            "Покажи скриншот",
            "Посмотри фото рабочего стола",
            "Каждый час присылай скриншот",
        ):
            self.assertFalse(desktop_requested(request), request)
        for request in (
            "/screenshot",
            "Сделай скриншот и пришли его сюда",
            "Покажи рабочий стол",
        ):
            self.assertTrue(desktop_requested(request), request)

    async def test_unavailable_desktop_returns_only_an_explanation(self):
        self.capture.side_effect = ScreenCaptureError("Разблокируй экран компьютера.")
        self.assertEqual(
            await self.send("/desktop"), {"text": "Разблокируй экран компьютера."}
        )
        self.assertFalse((self.root / "private" / "screenshots").exists())

    async def test_cancel_during_capture_leaves_no_file(self):
        import threading

        started, finish = threading.Event(), threading.Event()

        def held_capture():
            started.set()
            finish.wait(3)
            return b"fixture photo"

        self.capture.side_effect = held_capture
        task = asyncio.create_task(self.send("/desktop"))
        try:
            self.assertTrue(await asyncio.to_thread(started.wait, 2))
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        finally:
            finish.set()
        self.assertFalse((self.root / "private" / "screenshots").exists())
