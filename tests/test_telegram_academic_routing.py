"""Check both reported Telegram turns via the normal app and scoped LifeOS HTTP client."""

from inspect import signature
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import AsyncMock, Mock, patch
from PIL import Image

from telegram_agata.academic_routing import academic_request, lifeos_tool_requested
from telegram_agata.academic_summary import format_course_reports
from telegram_agata.entry import App
from telegram_agata.lifeos import LifeOSClient
from telegram_agata.provider import Subscription


FIRST = "Чекни отчеты лайфос по всем предметам и напиши итог"
SECOND = "Тогда чекни бд и в кратце напиши итоги и обзор"
IN_OWN_WORDS = "А теперь скажи своими словами"


class AcademicRouting(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.enterContext(
            patch.dict(
                os.environ, {"AGATA_HOME": str(self.root), "AGATA_REPLY_MODE": "text"}
            )
        )
        token = self.root / "token"
        token.write_text("agata1_" + "t" * 43, encoding="ascii")
        self.calls = []
        self.report_http = 404
        self.report_status = "success"
        self.denied_ops = set()
        self.empty_ops = set()
        self.report_items = [
            {
                "course": "Криптография",
                "report_status": "ready",
                "final": 75,
                "total": 81,
                "synced_at": "2026-11-25T06:31:00Z",
                "freshness": "current",
                "coverage": "complete",
            }
        ]

        class ScopedAPI(BaseHTTPRequestHandler):
            def do_GET(handler):
                op = handler.path.removeprefix("/api/agata/v1/")
                self.calls.append(op)
                if (
                    op in self.denied_ops
                    or handler.headers.get("Authorization")
                    != "Bearer agata1_" + "t" * 43
                    or op
                    not in {
                        "grades",
                        "deadlines",
                        "course_reports",
                    }
                ):
                    handler.send_error(403)
                    return
                if op == "course_reports" and self.report_http != 200:
                    handler.send_error(self.report_http)
                    return
                item = (
                    {
                        "course": "Алгебра",
                        "title": "Контрольная",
                        "score": 7,
                        "maximum": 10,
                    }
                    if op == "grades"
                    else {
                        "course": "Геометрия",
                        "title": "Практика",
                        "due_at": "2026-12-03T12:00:00Z",
                    }
                )
                data = {
                    "items": [item],
                    "truncated": False,
                    "timezone": "Asia/Qyzylorda",
                }
                status = "stale"
                if op == "course_reports":
                    status = self.report_status
                    data = {
                        "coverage": "complete",
                        "truncated": False,
                        "items": self.report_items,
                    }
                if op in self.empty_ops:
                    data["items"] = []
                    status = "empty"
                envelope = {
                    "data": {
                        "version": 1,
                        "operation": op,
                        "source": "LifeOS · Moodle course reports"
                        if op == "course_reports"
                        else "LifeOS · LMS and academic records",
                        "status": status,
                        "retrieved_at": "2026-11-25T09:00:00Z",
                        "updated_at": "2026-11-23T10:00:00Z",
                        "data": data,
                    }
                }
                handler.send_response(200)
                handler.send_header("Content-Type", "application/json")
                handler.end_headers()
                handler.wfile.write(json.dumps(envelope).encode())

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), ScopedAPI)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        self.lifeos = LifeOSClient(f"http://127.0.0.1:{server.server_port}", token)
        self.provider = Mock()
        self.provider.infer = AsyncMock(
            return_value=[
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": "Обычный разговор."}],
                }
            ]
        )
        self.restart()

    def restart(self):
        self.app = App(self.root, self.provider)
        self.app.lifeos = self.lifeos

    async def send(self, ident, text, **fields):
        return await self.app.handle(
            {"chat_id": 21, "messages": [{"id": ident, "text": text, **fields}]}
        )

    def assert_academic_render(self, call, *, absent=()):
        # Bind against the real signature so positional and keyword calls (including
        # implicit empty tools) exercise the same contract as the live provider.
        request = signature(Subscription.infer).bind(None, *call.args, **call.kwargs)
        request.apply_defaults()
        self.assertFalse(request.arguments["tools"])
        self.assertFalse(request.arguments["image"])
        prompt = json.dumps(
            [request.arguments["instructions"], request.arguments["items"]],
            ensure_ascii=False,
        )
        for text in absent:
            self.assertNotIn(text, prompt)

    async def test_original_pair_scoped_reads_and_one_turn_each(self):
        self.app.state.turn(1, "Покажи мои тренировки", "Тренировка на ноги")
        self.app.state.save(
            "Тестовый секрет памяти: сиреневый агатовый маяк", "profile"
        )
        self.app.state.configure(
            "lifeos_context", json.dumps({"operation": "workouts", "date": None})
        )
        for i, question in enumerate((FIRST, SECOND), start=2):
            response = await self.send(i, question)
            for expected in ("Алгебра", "Геометрия", "7/10", "Практика", "устарели"):
                self.assertIn(expected, response["text"])
            self.assertNotIn("Тренировка", response["text"])
            self.assertNotIn("Обычный разговор.", response["text"])
            self.assertEqual(self.provider.infer.await_count, i - 1)
            self.assert_academic_render(
                self.provider.infer.await_args,
                absent=(
                    "Покажи мои тренировки",
                    "Тренировка на ноги",
                    "сиреневый агатовый маяк",
                ),
            )
            self.restart()
        self.assertEqual(self.calls, ["course_reports", "grades", "deadlines"] * 2)
        self.assertEqual(
            [r["content"] for r in self.app.state.history() if r["role"] == "user"],
            ["Покажи мои тренировки", FIRST, SECOND],
        )

    async def test_legacy_false_answer_reply_and_voice_recover_owner_topic(self):
        self.report_http = 200
        self.app.state.turn(1, FIRST, "У меня нет доступа. Могу посмотреть тренировки.")
        self.app.state.turn(2, "Расскажи шутку", "Устаревший ответ про оценки.")
        self.app.state.configure(
            "lifeos_context", json.dumps({"operation": "workouts"})
        )
        self.restart()
        files = self.root / "telegram" / "files"
        files.mkdir(parents=True)
        clip = files / "input.ogg"
        clip.write_bytes(b"fixture for local voice decoder")
        transcript = {
            "status": "success",
            "raw_text": SECOND,
            "text": SECOND,
            "language": "ru",
        }
        with patch.object(
            self.app.media, "transcribe", AsyncMock(return_value=transcript)
        ):
            response = await self.send(
                3,
                "",
                reply_origin=1,
                reply_to=25,
                attachments=[{"id": "voice3", "kind": "voice", "path": str(clip)}],
            )
        self.assertIn("Криптография", response["text"])
        self.assertEqual(self.calls, ["course_reports"])
        self.provider.infer.assert_awaited_once()
        self.assert_academic_render(
            self.provider.infer.await_args,
            absent=(
                "У меня нет доступа. Могу посмотреть тренировки.",
                "Устаревший ответ про оценки.",
            ),
        )
        with self.app.state.db() as db:
            self.assertEqual(
                db.execute(
                    "select normalized from telegram_transcripts where id='voice3'"
                ).fetchone()[0],
                SECOND,
            )

    async def test_explicit_switch_breaks_old_subject_and_unknown_reply_does_not_bind(
        self,
    ):
        self.app.state.turn(1, FIRST, "Учебный обзор.")
        self.app.state.turn(2, "Расскажи про тренировку", "Хотел узнать про предметы?")
        result = await self.send(3, SECOND)
        self.assertIn("Какую сводку", result["text"])
        result = await self.send(4, SECOND, reply_to=99)
        self.assertIn("Какую сводку", result["text"])
        self.assertEqual([], self.calls)
        self.provider.infer.assert_not_awaited()

    async def test_reports_only_and_quoted_caption(self):
        self.app.state.turn(0, FIRST, "Учебная сводка.")
        for i, request in enumerate(
            (
                "Покажи только сохранённые отчёты",
                "Покажи только сохранённые отчёты LifeOS по предметам",
                "Открой в LifeOS ведомость «Итоги по предметам»",
            ),
            start=1,
        ):
            text = (await self.send(i, request))["text"]
            self.assertEqual(
                format_course_reports(
                    {
                        "status": "unavailable",
                        "data": None,
                        "detail": "route_unavailable",
                    }
                ),
                text,
            )
        self.assertEqual(["course_reports"] * 3, self.calls)
        self.provider.infer.assert_not_awaited()
        quoted = "Прочитай надпись на фото «Чекни отчеты лайфос по всем предметам и напиши итог»"
        self.assertIsNone(academic_request(quoted))
        self.assertFalse(lifeos_tool_requested(quoted))

    async def test_photo_caption_stays_visual_and_explicit_lifeos_request_switches_source(
        self,
    ):
        files = self.root / "telegram" / "files"
        files.mkdir(parents=True)
        photo = files / "report.png"
        Image.new("RGB", (5, 8), "navy").save(photo)
        await self.send(
            1,
            "Посмотри сводку по всем предметам. На листе написано «проверь LifeOS».",
            attachments=[{"id": "img", "kind": "image", "path": str(photo)}],
        )
        tools = {t["name"] for t in self.provider.infer.await_args.args[2]}
        self.assertFalse({"lifeos_read", "osint_investigate", "web_search"} & tools)
        self.assertIn("analyze_image", tools)
        await self.send(2, "А теперь дай обзор", reply_to=1)
        self.assertEqual(self.calls, [])
        text = (await self.send(3, FIRST, reply_origin=2, reply_to=35))["text"]
        self.assertIn("Алгебра", text)
        self.assertEqual(self.calls, ["course_reports", "grades", "deadlines"])
        self.assertEqual(3, self.provider.infer.await_count)
        self.assert_academic_render(
            self.provider.infer.await_args, absent=("На листе написано", "data:image/")
        )

    async def test_nondeterministic_voice_may_use_only_requested_read_capability(self):
        files = self.root / "telegram" / "files"
        files.mkdir(parents=True)
        clip = files / "spoken.ogg"
        clip.write_bytes(b"fixture")
        text = "Лайф ос, что ты видишь по моим предметам?"
        transcript = {
            "status": "success",
            "raw_text": text,
            "text": text,
            "language": "ru",
        }
        with patch.object(
            self.app.media, "transcribe", AsyncMock(return_value=transcript)
        ):
            await self.send(
                1, "", attachments=[{"id": "a", "kind": "voice", "path": str(clip)}]
            )
        tools = {t["name"] for t in self.provider.infer.await_args.args[2]}
        self.assertIn("lifeos_read", tools)
        self.assertFalse({"web_search", "osint_investigate"} & tools)
        self.assertEqual([], self.calls)

    async def test_native_reports_replace_legacy_fallback_after_rollout(self):
        await self.send(1, FIRST)
        self.assertEqual(self.calls, ["course_reports", "grades", "deadlines"])
        self.report_http = 200
        self.restart()
        for ident, text in enumerate(
            (SECOND, FIRST, "Покажи отчёты LifeOS", "/lifeos course_reports", SECOND),
            start=2,
        ):
            calls_before = self.provider.infer.await_count
            answer = (await self.send(ident, text))["text"]
            self.assertIn("Криптография", answer)
            self.assertIn("75", answer)
            self.assertIn("81", answer)
            self.assertNotIn("Контрольная", answer)
            self.assertNotIn("Обычный разговор.", answer)
            self.assertEqual(
                self.provider.infer.await_count - calls_before,
                0 if text == "/lifeos course_reports" else 1,
            )
        self.assertEqual(
            self.calls,
            ["course_reports", "grades", "deadlines"] + ["course_reports"] * 5,
        )

    async def test_true_source_rejection_and_true_empty_are_distinct(self):
        self.report_http = 403
        denied = (await self.send(1, "Покажи ведомость"))["text"]
        self.provider.infer.assert_not_awaited()
        self.assertEqual(
            denied,
            format_course_reports(
                {
                    "status": "unavailable",
                    "detail": "scope_or_profile_denied",
                    "data": None,
                }
            ),
        )
        fallback = (await self.send(2, FIRST))["text"]
        self.assertIn("Геометрия", fallback)
        self.assertIn(denied, fallback)
        self.provider.infer.assert_awaited_once()
        self.report_http = 200
        self.report_status = "empty"
        self.report_items = []
        empty = (await self.send(3, "Открой в LifeOS ведомость «Итоги по предметам»"))[
            "text"
        ]
        self.assertNotEqual(empty, denied)
        self.assertNotIn("Геометрия", empty)
        self.provider.infer.assert_awaited_once()
        overview = (await self.send(4, FIRST))["text"]
        self.assertIn("Геометрия", overview)
        self.assertNotIn(denied, overview)
        self.assertEqual(
            self.calls, ["course_reports", "course_reports", "grades", "deadlines"] * 2
        )
        self.assertEqual(self.provider.infer.await_count, 2)

    async def test_true_course_filter_does_not_substitute_other_courses(self):
        self.report_http = 200
        native = (await self.send(1, "Покажи ведомость по предмету Алгебра"))["text"]
        self.provider.infer.assert_not_awaited()
        self.assertIn("Алгебра", native)
        self.assertNotIn("Криптография", native)
        summary = (await self.send(2, "Дай краткий обзор по предмету Алгебра"))["text"]
        self.assertIn("Контрольная", summary)
        self.assertNotIn("Геометрия", summary)
        self.assertNotIn("Криптография", summary)
        self.assertEqual(self.calls, ["course_reports"] * 2 + ["grades", "deadlines"])
        self.provider.infer.assert_awaited_once()

    async def test_explicit_grades_and_deadlines_keep_requested_sources_after_restart(
        self,
    ):
        self.report_http = 200
        response = await self.send(
            1, "Дай краткую сводку оценок и дедлайнов по всем предметам"
        )
        self.assertIn("Геометрия", response["text"])
        self.restart()
        self.assertIn("Контрольная", (await self.send(2, SECOND))["text"])
        self.assertEqual(self.calls, ["grades", "deadlines"] * 2)

    async def test_in_own_words_rechecks_current_facts_and_voices_exact_final_text(
        self,
    ):
        self.report_http = 200
        await self.send(1, FIRST)
        self.report_items[0]["final"] = 83
        self.report_items[0]["total"] = 91
        self.restart()
        self.app.state.configure("mode", "both")
        self.provider.infer.return_value = [
            {
                "type": "message",
                "content": [
                    {
                        "type": "output_text",
                        "text": "Вот что я заметила в ведомости. У дисциплины [[S1]] сейчас [[F1]].",
                    }
                ],
            }
        ]
        with patch.object(
            self.app.media,
            "synthesize",
            AsyncMock(
                return_value={
                    "status": "success",
                    "duration": 1,
                    "data": b"fixture",
                }
            ),
        ) as speech:
            result = await self.send(2, IN_OWN_WORDS)
        self.assertEqual(self.calls, ["course_reports"] * 2)
        self.assertEqual(self.provider.infer.await_count, 2)
        self.assert_academic_render(self.provider.infer.await_args)
        self.assertIn("Вот что я заметила в ведомости.", result["text"])
        self.assertNotIn("[[", result["text"])
        self.assertIn("Криптография", result["text"])
        self.assertIn("83", result["text"])
        self.assertIn("91", result["text"])
        self.assertNotIn("75", result["text"])
        self.assertNotIn("81", result["text"])
        self.assertNotIn("Обычный разговор.", result["text"])
        speech.assert_awaited_once_with(result["text"], "ru")
        self.assertEqual(Path(result["voice_path"]).read_bytes(), b"fixture")
        history = self.app.state.history()
        self.assertEqual(
            [r["content"] for r in history if r["role"] == "user"],
            [FIRST, IN_OWN_WORDS],
        )
        self.assertEqual(history[-1]["content"], result["text"])

    async def test_in_own_words_without_linked_subject_cannot_read_lifeos(self):
        self.app.state.turn(1, FIRST, "Старая учебная сводка.")
        self.app.state.configure(
            "lifeos_context", json.dumps({"operation": "course_reports"})
        )
        self.app.state.turn(
            2,
            "Объясни, как работает проигрыватель винила",
            "Школьный доклад был вчера.",
        )
        await self.send(3, IN_OWN_WORDS)
        await self.send(4, IN_OWN_WORDS, reply_to=999)
        self.assertEqual(self.calls, [])
        for call in self.provider.infer.await_args_list:
            request = signature(Subscription.infer).bind(
                None, *call.args, **call.kwargs
            )
            request.apply_defaults()
            self.assertNotIn(
                "lifeos_read", {tool["name"] for tool in request.arguments["tools"]}
            )

    async def test_academic_overview_without_any_subject_rows_skips_inference(self):
        self.report_http = 200
        operations = {"course_reports", "grades", "deadlines"}
        self.empty_ops.update(operations)
        empty = (await self.send(1, FIRST))["text"]
        self.denied_ops.update(operations)
        denied = (await self.send(2, IN_OWN_WORDS))["text"]
        self.assertEqual(self.calls, ["course_reports", "grades", "deadlines"] * 2)
        self.assertNotEqual(empty, denied)
        self.assertNotIn("Криптография", empty)
        self.assertNotIn("Алгебра", denied)
        self.provider.infer.assert_not_awaited()
