"""Real entry point, memory, image preparation and calculator. Model responses are fixtures."""

import copy
import json
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from PIL import Image

from prompts import SYSTEM_PROMPT, WEB_SYNTHESIS_SECTION
from telegram_agata.entry import App, create_handler
from telegram_agata.state import State, migrate


def message(ident, text="", *, attachments=None, **references):
    return {
        "id": ident,
        "text": text,
        "attachments": attachments or [],
        "reply_to": None,
        **references,
    }


def answer(value):
    return [
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": value}],
        }
    ]


class RecordingModel:
    """Record the actual provider input. Fixtures never make network requests."""

    def __init__(self):
        self.calls = []
        self.outputs = []

    async def infer(self, system, items, tools=None, image=False):
        self.calls.append((system, copy.deepcopy(items), copy.deepcopy(tools), image))
        return self.outputs.pop(0) if self.outputs else answer("Ответ на вопрос.")

    def last_images(self):
        return [
            p["image_url"]
            for p in self.calls[-1][1][-1]["content"]
            if p["type"] == "input_image"
        ]


class Dialogue(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.root = Path(self.work.name) / "data"
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "AGATA_HOME": str(self.root),
                    "AGATA_AUTH_DIR": str(self.root.parent / "private-auth"),
                    "AGATA_LIFEOS_BASE_URL": "",
                    "AGATA_LIFEOS_TOKEN_FILE": "",
                    "TELEGRAM_OWNER_USER_ID": "71",
                    "TELEGRAM_ASSISTANT_ACCOUNT_ID": "72",
                },
            )
        )
        self.model = RecordingModel()
        self.app = App(self.root, self.model)

    async def send(self, *messages):
        return await self.app.handle({"chat_id": 71, "messages": list(messages)})

    def photo(self, ident, color, caption="", **references):
        files = self.root / "telegram" / "files"
        files.mkdir(parents=True, exist_ok=True)
        path = files / f"{ident}.png"
        Image.new("RGB", (10, 9), color).save(path)
        return message(
            ident,
            caption,
            attachments=[{"id": f"image{ident}", "path": str(path), "kind": "image"}],
            **references,
        )

    async def test_persona_in_normal_serious_tool_and_spoken_modes(self):
        for ident, text in enumerate(
            (
                "Привезли совсем другую пиццу",
                "Я жутко устал и ничего не успеваю",
                "Объясни подробно, как устроены классы",
            ),
            start=1,
        ):
            await self.send(message(ident, text))
            self.assertTrue(self.model.calls[-1][0].startswith(SYSTEM_PROMPT))
            self.assertNotIn("Kuni", self.model.calls[-1][0])
        self.model.outputs = [
            [
                {
                    "type": "function_call",
                    "call_id": "lookup",
                    "name": "web_search",
                    "arguments": json.dumps({"query": "прогноз"}),
                }
            ],
            answer("Результат поиска."),
        ]
        with patch(
            "telegram_agata.registry.search",
            new=AsyncMock(
                return_value={
                    "status": "success",
                    "data": [
                        {
                            "title": "погода",
                            "snippet": "данные",
                            "url": "https://example.org",
                        }
                    ],
                    "source": "fixture",
                    "retrieved_at": "2026-11-24T12:00:00Z",
                }
            ),
        ) as search:
            result = await self.send(message(4, "Найди прогноз", owner_typed=True))
        search.assert_awaited_once_with("прогноз")
        self.assertIn("Результат поиска.", result["text"])
        self.assertIn("https://example.org", result["text"])
        self.assertIn(SYSTEM_PROMPT, self.model.calls[-1][0])
        self.assertIn(WEB_SYNTHESIS_SECTION.strip(), self.model.calls[-1][0])
        self.assertEqual(self.model.calls[-1][2], [])
        self.assertEqual(len(self.model.calls[-1][1]), 1)
        self.assertIn("https://example.org", self.model.calls[-1][1][0]["content"])
        self.model.outputs = [answer("Уже рассказываю.")]
        with patch.object(
            self.app.media,
            "synthesize",
            new=AsyncMock(
                return_value={
                    "status": "success",
                    "duration": 2,
                    "data": b"recorded-result",
                }
            ),
        ) as synth:
            voiced = await self.send(message(5, "Ответь голосом, как проходит день?"))
        self.assertTrue(self.model.calls[-1][0].startswith(SYSTEM_PROMPT))
        synth.assert_awaited_once_with("Уже рассказываю.", "ru")
        self.assertEqual(b"recorded-result", Path(voiced["voice_path"]).read_bytes())
        self.assertNotIn("text", voiced)

    async def test_exact_author_calculation_and_unconfigured_lifeos(self):
        value = await self.send(message(1, "Сколько будет 847 умножить на 23?"))
        self.assertEqual("19481", value["text"])
        schedule = await self.send(message(2, "Какое у меня расписание на завтра?"))
        self.assertIn("LifeOS", schedule["text"])
        self.assertIn("недоступен", schedule["text"].lower())
        self.assertNotIn("записей нет", schedule["text"].lower())
        self.assertFalse(self.model.calls)

    async def test_personal_next_class_uses_lifeos_even_after_photo_and_on_reply(self):
        self.model.outputs = [answer("На старом снимке ближайшая пара — Алгебра.")]
        await self.send(self.photo(1, "blue", "Моё прежнее расписание"))
        [original] = self.model.last_images()
        self.app.lifeos = Mock(configured=True)
        self.app.lifeos.read.return_value = {
            "status": "success",
            "retrieved_at": "2026-11-27T06:30:00Z",
            "updated_at": "2026-11-25T09:00:00Z",
            "data": {
                "date": "2026-11-27",
                "timezone": "Asia/Qyzylorda",
                "items": [
                    {
                        "title": "Программирование",
                        "starts_at": "2026-11-27T12:10",
                        "room": "204",
                    },
                    {"title": "Утренняя пара", "starts_at": "2026-11-27T10:00"},
                ],
            },
        }
        for ident, refs in [(2, {}), (3, {"reply_to": 1})]:
            result = await self.send(
                message(ident, "Какая у меня ближайшая пара?", **refs)
            )
            for expected in (
                "Программирование",
                "12:10",
                "204",
                "LifeOS",
                "Asia/Qyzylorda",
            ):
                self.assertIn(expected, result["text"])
            for absent in ("Алгебра", "Утренняя пара"):
                self.assertNotIn(absent, result["text"])
        self.assertEqual(
            [(("schedule", None), {})] * 2, self.app.lifeos.read.call_args_list
        )
        self.assertEqual(1, len(self.model.calls))
        self.app.lifeos.configured = False
        result = await self.send(
            message(4, "Когда у меня следующее занятие?", reply_to=1)
        )
        self.assertIn("LifeOS недоступно", result["text"])
        self.assertEqual(1, len(self.model.calls))
        await self.send(message(5, "Какая ближайшая пара на этом фото?", reply_to=1))
        self.assertEqual([original], self.model.last_images())
        self.assertEqual(2, len(self.model.calls))

    async def test_failed_new_date_does_not_reuse_older_day_on_followup(self):
        life = Mock(configured=True)

        def envelope(date, items):
            return {
                "status": "success" if items else "empty",
                "data": {"date": date, "timezone": "Asia/Qyzylorda", "items": items},
                "source": "fixture",
                "retrieved_at": "2026-11-24T12:00:00Z",
            }

        life.read.side_effect = [
            envelope("2026-11-30", []),
            {
                "status": "unavailable",
                "detail": "connection_failed",
                "data": None,
                "source": "fixture",
            },
            envelope(
                "2026-12-01",
                [
                    {"title": "Morning", "starts_at": "2026-12-01T03:00:00Z"},
                    {"title": "Afternoon", "starts_at": "2026-12-01T09:00:00Z"},
                ],
            ),
        ]
        self.app.lifeos = life
        await self.send(message(1, "Расписание 2026-11-30"))
        await self.send(message(2, "Расписание 2026-12-01"))
        restored = App(self.root, self.model)
        restored.lifeos = life
        self.app = restored
        result = await self.send(message(3, "А после обеда?"))
        self.assertEqual(("schedule", "2026-12-01"), life.read.call_args.args)
        self.assertIn("Afternoon", result["text"])
        self.assertNotIn("Morning", result["text"])
        self.assertFalse(self.model.calls)

    async def test_unauthorized_entry_does_not_initialize_agent_or_inspect_body(self):
        with patch(
            "telegram_agata.entry.App",
            side_effect=AssertionError("private state accessed"),
        ):
            self.assertEqual({}, await create_handler()({"chat_id": 999}))
            with patch.dict(os.environ, {"TELEGRAM_OWNER_USER_ID": ""}):
                self.assertEqual({}, await create_handler()({"chat_id": 71}))

    async def test_untrusted_memory_fiction_and_false_action_claim(self):
        self.app.state.save("Тестовая справка о проекте.", "working")
        self.app.state.save("В придуманном эпизоде луна зелёная.", "fiction")
        self.model.outputs = [answer("Записала напоминание.")]
        result = await self.send(message(1, "Напомни про встречу по теме «Тестовая справка»"))
        system, items, tools, _ = self.model.calls[-1]
        self.assertNotIn("Тестовая справка", system)
        self.assertIn("Тестовая справка", json.dumps(items, ensure_ascii=False))
        self.assertNotIn("луна зелёная", json.dumps(items, ensure_ascii=False))
        names = {spec["name"] for spec in tools}
        self.assertFalse(
            {"write_diary", "forget_memory", "create_reminder", "osint_investigate"}
            & names
        )
        self.assertNotIn("Записала напоминание", result["text"])

    async def test_album_images_captions_and_explicit_followups_after_restart(self):
        first = self.photo(10, "red", "Первое расписание", album_id="234")
        second = self.photo(11, "blue", "Второе расписание", album_id="234")
        await self.send(first, second)
        pics = self.model.last_images()
        self.assertEqual(2, len(set(pics)))
        self.assertTrue(all(p.startswith("data:image/png;base64,") for p in pics))
        serialized = json.dumps(self.model.calls[-1][1], ensure_ascii=False)
        self.assertIn("Первое расписание", serialized)
        self.assertIn("Второе расписание", serialized)
        self.assertNotIn(str(self.root), serialized)
        self.app = App(self.root, self.model)
        await self.send(message(12, "Какое время указано?", reply_to=10))
        self.assertEqual([pics[0]], self.model.last_images())
        # The transport resolves a reply to the outgoing response to an inbound message.
        await self.send(
            message(13, "Повтори вторую строку", reply_to=50, reply_origin=12)
        )
        self.assertEqual([pics[0]], self.model.last_images())
        await self.send(
            message(14, "А на втором изображении?", reply_to=51, reply_origin=11)
        )
        self.assertEqual([pics[1]], self.model.last_images())
        count = len(self.model.calls)
        ambiguous = await self.send(
            message(15, "Что там написано?", reply_to=51, reply_origin=11)
        )
        self.assertEqual(count, len(self.model.calls))
        self.assertRegex(ambiguous["text"].lower(), r"несколько|уточни|нужн")

    async def test_no_image_disclosure_for_ambiguous_followup_or_arithmetic(self):
        await self.send(self.photo(1, "green", "Одна картинка"))
        await self.send(self.photo(2, "blue", "Другая картинка"))
        count = len(self.model.calls)
        response = await self.send(message(3, "Что на картинке?"))
        self.assertRegex(response["text"].lower(), r"несколько|уточни|нужн")
        self.assertEqual(count, len(self.model.calls))
        await self.send(message(4, "Чему равно 2 * 3?"))
        if len(self.model.calls) > count:
            self.assertFalse(self.model.last_images())

    async def test_voice_question_about_replied_photo_preserves_original_transcript(
        self,
    ):
        await self.send(self.photo(1, "green", "страница"))
        [pic] = self.model.last_images()
        voice = self.root / "telegram/files/msg.ogg"
        voice.write_bytes(b"synthetic input delegated to media tests")
        transcript = {
            "status": "success",
            "raw_text": "  what is here?",
            "text": "what is here?",
            "language": "en",
        }
        with patch.object(
            self.app.media, "transcribe", new=AsyncMock(return_value=transcript)
        ):
            await self.send(
                message(
                    2,
                    reply_to=1,
                    attachments=[{"id": "audio2", "path": str(voice), "kind": "voice"}],
                )
            )
        self.assertEqual([pic], self.model.last_images())
        self.assertIn("what is here?", json.dumps(self.model.calls[-1][1]))
        with self.app.state.db() as db:
            row = db.execute(
                "select raw,normalized,language from telegram_transcripts where id='audio2'"
            ).fetchone()
            self.assertEqual(("  what is here?", "what is here?", "en"), tuple(row))


class MemoryRecovery(unittest.TestCase):
    def test_independent_corrections_forgetting_and_seed_restart(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            seed = root / "private.json"
            seed.write_text(
                json.dumps(
                    {
                        "id": "fixture-v1",
                        "as_of": "2001-02-03",
                        "records": [
                            {
                                "id": "item-a",
                                "group": "working",
                                "text": "Fact alpha original.",
                            },
                            {
                                "id": "item-b",
                                "group": "project",
                                "text": "Fact beta original.",
                            },
                        ],
                    }
                ),
                encoding="utf8",
            )
            state = State(root)
            self.assertEqual(2, state.seed(seed))
            self.assertEqual(0, state.seed(seed))
            a, b = state.records("alpha")[0], state.records("beta")[0]
            self.assertEqual("2001-02-03", a["as_of"])
            a2 = state.change(a["id"], "Fact alpha corrected.")
            b2 = state.change(b["id"], "Fact beta corrected.")
            self.assertEqual(a["id"], state.records("alpha")[0]["supersedes_id"])
            # A summary may have different text and an explicit link to its source.
            summary = state.save("Derived observation.")
            with state.db() as db:
                db.execute(
                    "update memories set metadata=? where id=?",
                    (json.dumps({"episode_ids": [a2]}), summary),
                )
            state.turn(1, "question about alpha", "Fact alpha corrected.")
            state.image("abc", 1, "Fact alpha corrected.", "data:image/png;base64,AA==")
            state.transcript(
                "voice",
                2,
                {
                    "raw_text": "Fact alpha corrected.",
                    "text": "Fact alpha corrected.",
                    "language": "en",
                },
            )
            self.assertEqual(a2, state.change(a2))
            restored = State(root)
            self.assertEqual(0, restored.seed(seed))
            self.assertFalse(restored.records("alpha"))
            self.assertFalse(restored.records("Derived observation"))
            self.assertEqual([b2], [r["id"] for r in restored.records("beta")])
            self.assertEqual([], restored.history())
            self.assertEqual([], restored.images())
            with restored.db() as db:
                self.assertEqual(
                    0,
                    db.execute("select count(*) from telegram_transcripts").fetchone()[
                        0
                    ],
                )

    def test_migration_preserves_backup_and_forgetting_legacy_survives_restart(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, dst = root / "legacy", root / "telegram"
            src.mkdir()
            with closing(sqlite3.connect(src / "agata.db")) as db, db:
                db.execute(
                    "create table diary(id integer primary key, text, embedding, created_at, tags, consolidated)"
                )
                db.execute(
                    "insert into diary values(1,'Legacy datum',null,'2000-02-03','',0)"
                )
            (src / "working_memory.md").write_text("- Unfinished task", encoding="utf8")
            backup = migrate(src, dst)
            self.assertEqual(
                (src / "working_memory.md").read_bytes(),
                (backup / "working_memory.md").read_bytes(),
            )
            for parent in (src, backup):
                with closing(sqlite3.connect(parent / "agata.db")) as db:
                    self.assertEqual(
                        "Legacy datum",
                        db.execute("select text from diary").fetchone()[0],
                    )
            state = State(dst)
            self.assertEqual("working", state.records("Unfinished")[0]["group"])
            self.assertEqual(-1, state.change(-1))
            self.assertFalse(State(dst).records("Legacy datum"))
            with self.assertRaises(ValueError):
                migrate(src, dst)
