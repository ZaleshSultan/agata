"""Exercise the same Telegram handler factory and HTTP reader used by the Windows worker."""
import json
import os
import tempfile
import threading
import unittest
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import AsyncMock, patch

from telegram_agata.entry import create_handler


class EcosystemHandler(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name) / "profile"
        token = "synthetic-agata-readonly-test-key-12345"
        self.study = {
            "course": {"title": "Учебный курс"},
            "lesson": {"title": "Тестовый урок", "openedAt": "2024-01-02T12:00:00Z",
                       "sections": [{"text": "Объяснение учебного примера."}]},
            "cards": [{"front": "Учебный пример карточки"}],
            "result": {"lessonId": "lesson-1", "correct": 2, "total": 3,
                       "occurredAt": "2024-01-02T13:00:00Z"},
            "notes": [{"lessonId": "lesson-1", "body": "Только выбранная запись."}],
            "difficulties": [{"lessonId": "lesson-1", "difficulty": "Трудный термин"}],
        }
        self.authorized = True
        self.requests = 0
        self.fresh = True
        test = self

        class Source(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                test.requests += 1
                allowed = (test.authorized and self.path == "/api/agata/context"
                           and self.headers.get("Authorization") == "Bearer " + token)
                self.send_response(200 if allowed else 403)
                self.end_headers()
                if allowed:
                    now = datetime.now(timezone.utc)
                    if not test.fresh:
                        now -= timedelta(minutes=10)
                    self.wfile.write(json.dumps({
                        "source": "Ecosystem", "schema": "ecosystem.study-context.v1",
                        "asOf": now.isoformat(), "expiresAt": (now + timedelta(minutes=5)).isoformat(),
                        "study": test.study,
                    }).encode())

        server = ThreadingHTTPServer(("127.0.0.1", 0), Source)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        private = root / "private"
        private.mkdir(parents=True)
        self.origin = f"http://127.0.0.1:{server.server_port}"
        (private / "ecosystem-origin.txt").write_text(self.origin, encoding="utf8")
        (private / "ecosystem.key").write_text(token, encoding="utf8")
        self.enterContext(patch.dict(os.environ, {
            "AGATA_HOME": str(root), "AGATA_AUTH_DIR": str(root.parent / "test-auth"),
            "TELEGRAM_OWNER_USER_ID": "71", "TELEGRAM_ASSISTANT_ACCOUNT_ID": "72",
            "AGATA_ECOSYSTEM_ALLOW_MODEL": "", "AGATA_REPLY_MODE": "text",
            "ECOSYSTEM_CONTEXT_URL": "", "ECOSYSTEM_CONTEXT_TOKEN_FILE": "",
            "AGATA_LIFEOS_BASE_URL": "", "AGATA_LIFEOS_TOKEN_FILE": "",
        }))
        self.handler = create_handler()

    async def ask(self, text, chat=71):
        return await self.handler({"chat_id": chat, "messages": [
            {"id": self.requests + 1, "owner_typed": True, "text": text}
        ]})

    async def test_owner_questions_use_current_source(self):
        for question, expected in (
            ("На чём я остановился?", "2 из 3"),
            ("Что мне сегодня повторить?", "Учебный пример карточки"),
            ("Объясни тему последнего урока", "Объяснение учебного примера."),
            ("/ecosystem заметки", "Только выбранная запись."),
            ("/ecosystem затруднения", "Трудный термин"),
        ):
            answer = (await self.ask(question))["text"]
            self.assertIn(expected, answer)
            self.assertIn("Источник — Ecosystem, срез ", answer)
        self.assertEqual(self.requests, 5)

    async def test_next_lesson_and_explicit_course_completions(self):
        next_question = "Что мне изучать дальше?"
        done_question = "Что я уже прошёл по нейробиологии?"
        for question in (next_question, done_question):
            answer = (await self.ask(question))["text"]
            self.assertIn("разрешение", answer)
            self.assertIn("Источник — Ecosystem, срез", answer)
        current = {"id": "neuroscience", "title": "Нейробиология", "completedLessons": []}
        self.study["progress"] = {
            "activeCourseId": "math",
            "nextLesson": {"id": "m2", "title": "Следующая тема"},
            "courses": [{"id": "math", "title": "Математика", "completedLessons": [
                {"id": "m1", "title": "Начало математики", "completedAt": "2026-01-01"}
            ]}, current],
        }
        self.assertIn("Следующая тема", (await self.ask(next_question))["text"])
        self.assertIn("пока нет отмеченных", (await self.ask(done_question))["text"])
        current["completedLessons"].append({
            "id": "n1", "title": "Учебный нейрон", "completedAt": "2026-01-02",
        })
        result = (await self.ask(done_question))["text"]
        self.assertIn("Учебный нейрон", result)
        self.assertNotIn("Начало математики", result)
        self.assertNotIn("Тестовый урок", result)
        self.study["progress"]["nextLesson"] = None
        self.assertIn("нет рекомендованного", (await self.ask(next_question))["text"])

    async def test_due_cards_distinguish_scopes_empty_and_scheduled(self):
        question = "Есть ли карточки для повторения?"
        self.study = {"cards": []}
        self.assertIn("нет карточек с наступившим сроком", (await self.ask(question))["text"])
        self.study = {}
        self.assertIn("Чтение карточек выключено", (await self.ask(question))["text"])
        for counts, expected in (
            ({"total": 0, "due": 0}, "пока нет учебных карточек"),
            ({"total": 4, "due": 0}, "ни у одной не наступил срок"),
            ({"total": 4, "due": 2}, "пора повторить 2 из 4"),
        ):
            self.study["cardCounts"] = counts
            answer = (await self.ask(question))["text"]
            self.assertIn(expected, answer)
            self.assertIn("Источник — Ecosystem, срез", answer)
        self.study["cards"] = [{"front": "Пример"}]
        answer = (await self.ask(question))["text"]
        self.assertIn("Пример", answer)
        self.assertIn("2 из 4", answer)
        self.study["cardCounts"] = {"total": 2, "due": 3}
        self.assertIn("нет свежего ответа", (await self.ask(question))["text"])

    async def test_revocation_empty_scopes_and_staleness(self):
        question = "Что мне сегодня повторить?"
        self.assertEqual(await self.ask(question, chat=1111), {})
        self.assertEqual(self.requests, 0)
        self.study = {}
        self.assertIn("выключено", (await self.ask(question))["text"])
        self.authorized = False
        self.assertIn("отклонил ключ", (await self.ask(question))["text"])
        self.authorized = True
        self.fresh = False
        self.assertIn("нет свежего ответа", (await self.ask(question))["text"])

    async def test_study_model_never_receives_tools_or_unrelated_notes(self):
        with patch.dict(os.environ, {"AGATA_ECOSYSTEM_ALLOW_MODEL": "1"}):
            from telegram_agata import entry
            provider = AsyncMock()
            provider.infer.return_value = [{"type":"function_call", "name":"example"}]
            with patch.object(entry, "selected_provider", return_value=provider):
                answer = (await self.ask("Объясни тему последнего урока"))["text"]
        self.assertIn("Объяснение учебного примера.", answer)
        _, items, tools = provider.infer.await_args.args
        self.assertFalse(tools)
        self.assertNotIn("Только выбранная запись.", json.dumps(items, ensure_ascii=False))
