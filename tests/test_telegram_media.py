import asyncio
import base64
import io
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
import wave

from file_stt import transcribe_speech
from telegram_agata.media import MAX_AUDIO_SECONDS, MediaService, _run, prepare_image
from telegram_agata.media_worker import phrases


class MediaContract(unittest.TestCase):
    def test_image_round_trip_removes_private_metadata(self):
        from PIL import Image, PngImagePlugin
        source = io.BytesIO()
        meta = PngImagePlugin.PngInfo()
        meta.add_text("Author", "private metadata")
        Image.new("RGB", (20, 13), "red").save(source, "PNG", pnginfo=meta)
        result = prepare_image(source.getvalue())
        self.assertEqual(result["status"], "success")
        payload = base64.b64decode(result["data_url"].split(",")[1], validate=True)
        with Image.open(io.BytesIO(payload)) as image:
            self.assertEqual(image.size, (20, 13))
            self.assertEqual(image.getpixel((0, 0)), (255, 0, 0))
            self.assertNotIn("Author", image.info)

    def test_invalid_and_animated_images(self):
        from PIL import Image
        self.assertEqual(prepare_image(b"x.png")["status"], "error")
        stream = io.BytesIO()
        frames = [Image.new("RGB", (3, 4), c) for c in ("red", "blue")]
        frames[0].save(stream, "PNG", save_all=True, append_images=frames[1:])
        self.assertEqual(prepare_image(stream.getvalue())["status"], "error")

    def test_language_and_quality_do_not_change_speech_into_commands(self):
        info = SimpleNamespace(language="fr", language_probability=.9)
        high = SimpleNamespace(text=" bonjour,  académie", avg_logprob=-.4, compression_ratio=1.2, no_speech_prob=.1)
        low = SimpleNamespace(text=" une commande", avg_logprob=-3., compression_ratio=1.2, no_speech_prob=.1)
        model = Mock()
        model.transcribe.return_value = ([high, low], info)
        result = transcribe_speech(model, "test")
        self.assertEqual((result["status"], result["text"], result["raw_text"]),
                         ("partial", "bonjour, académie", " bonjour,  académie"))
        self.assertEqual(model.transcribe.call_args.kwargs["task"], "transcribe")
        self.assertIsNone(model.transcribe.call_args.kwargs["language"])
        info.language_probability = .22
        self.assertEqual(transcribe_speech(model, "test")["text"], "")

    def test_long_text_preserved_across_phrase_boundaries(self):
        text = ("Казалось бы, всё. C'est la vie! " * 20) + "Z" * 245
        chunks = list(phrases(text))
        self.assertTrue(all(len(c) <= 140 for c in chunks))
        self.assertEqual("".join("".join(chunks).split()), "".join(text.split()))


def silent_wav(seconds):
    audio = io.BytesIO()
    with wave.open(audio, "wb") as writer:
        writer.setparams((1, 2, 8000, 0, "NONE", ""))
        writer.writeframes(b"\x00" * (16000 * seconds))
    return audio.getvalue()


class LocalDecoding(unittest.IsolatedAsyncioTestCase):
    @unittest.skipUnless(shutil.which("ffmpeg"), "local ffmpeg required")
    async def test_silence_corrupt_and_overlong_do_not_reach_stt(self):
        service = MediaService()
        with patch.object(service, "status", return_value={"stt": {"configured": True}}), \
                patch("telegram_agata.media._infer", side_effect=AssertionError("model called")):
            self.assertEqual((await service.transcribe(silent_wav(1)))["status"], "empty")
            self.assertEqual((await service.transcribe(b"bad ogg"))["status"], "error")
            self.assertEqual((await service.transcribe(silent_wav(MAX_AUDIO_SECONDS + 2)))["status"], "error")

    async def test_cancelling_worker_reaps_process(self):
        with tempfile.TemporaryDirectory() as temp:
            marker = Path(temp) / "pid.txt"
            code = ("import os, pathlib, sys, time; pathlib.Path(sys.argv[1]).write_text(str(os.getpid())); "
                    "time.sleep(30)")
            task = asyncio.create_task(_run([sys.executable, "-c", code, marker]))
            try:
                for _ in range(200):
                    if marker.exists() and marker.stat().st_size:
                        break
                    await asyncio.sleep(.02)
                self.assertTrue(marker.is_file())
                pid = int(marker.read_text())
            finally:
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(task, 3)
            if sys.platform != "win32":
                with self.assertRaises(ProcessLookupError):
                    os.kill(pid, 0)
