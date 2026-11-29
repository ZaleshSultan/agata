import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx

from telegram_agata.brain import Ollama, ollama_messages, selected_provider
from telegram_agata.capabilities import osint_lookup_followup, osint_status_question
from telegram_agata.entry import App
from telegram_agata.monitoring_report import LoadReport
from telegram_agata.osint_server import READY_WITH_GITHUB, READY_WITHOUT_GITHUB


class OwnerRuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_telegram_load_report_and_laptop_followup_use_live_probes(self):
        question = (
            "Посмотри нагрузку на ноуте и сервере и в кратце скажи что "
            "нагрузку, и скажи ничего не взорвётся ?"
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, AGATA_REPLY_MODE="text", AGATA_LOCAL_EMBEDDINGS="0"),
            patch(
                "telegram_agata.desktop_actions.system_report",
                side_effect=[
                    LoadReport("success", "CPU 14%. RAM 86%.", cpu_percent=14),
                    LoadReport("success", "CPU 17%. RAM 84%.", cpu_percent=17),
                ],
            ) as laptop,
            patch(
                "telegram_agata.server_monitor.inspect_report",
                new_callable=AsyncMock,
                return_value=LoadReport("success", "Debian отвечает. CPU 8%.", cpu_percent=8),
            ) as server,
        ):
            app = App(Path(tmp), provider=AsyncMock())
            app.provider.infer.return_value = [
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": "Обычный ответ."}],
                }
            ]
            request = {
                "id": 3,
                "text": question,
                "owner_typed": True,
                "sent_at": int(time.time()),
            }
            for ident, fields in [(1, {"sent_at": 0}), (2, {"indirect": True})]:
                with self.subTest(fields=fields):
                    await app.handle({"messages": [{**request, "id": ident, **fields}]})
                    laptop.assert_not_called()
                    server.assert_not_awaited()
            app.provider.infer.reset_mock()

            report = (await app.handle({"messages": [request]}))["text"]
            self.assertIn("CPU 14%. RAM 86%.", report)
            self.assertIn("Debian отвечает. CPU 8%.", report)
            laptop.assert_called_once_with(brief=True)
            server.assert_awaited_once_with()

            followup = {**request, "id": 4, "text": "Тогда что по моему ноуте ?"}
            reply = (await app.handle({"messages": [followup]}))["text"]
            self.assertIn("CPU 17%. RAM 84%.", reply)
            self.assertNotIn("Debian отвечает", reply)
            self.assertEqual(laptop.call_count, 2)
            server.assert_awaited_once_with()
            app.provider.infer.assert_not_awaited()

    async def test_telegram_safety_followup_reuses_the_latest_load_report(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, AGATA_REPLY_MODE="text", AGATA_LOCAL_EMBEDDINGS="0"),
            patch("telegram_agata.monitoring.time", wraps=time) as clock,
            patch(
                "telegram_agata.desktop_actions.system_report",
                return_value=LoadReport(
                    "success",
                    "CPU 6%. RAM 12.1 из 15.7 ГиБ (77%).\n"
                    "GPU — NVIDIA GeForce RTX 4050 Laptop GPU — 0%, VRAM 16/6141 МиБ, 41 °C.",
                    cpu_percent=6,
                    gpu_temperatures=(41,),
                ),
            ) as laptop,
            patch(
                "telegram_agata.server_monitor.inspect_report",
                new_callable=AsyncMock,
                return_value=LoadReport(
                    "success",
                    "Debian отвечает. CPU 1% (4 логических ядер), RAM 1.2 из 8.0 ГиБ. "
                    "На корневом диске свободно 152.0 ГиБ.",
                    cpu_percent=1,
                ),
            ) as server,
        ):
            app = App(Path(tmp), provider=AsyncMock())
            now = int(time.time())
            clock.time.return_value = now
            request = {
                "id": 1,
                "text": (
                    "Посмотри нагрузку на ноуте и сервере и коротко скажи, "
                    "ничего не взорвётся?"
                ),
                "owner_typed": True,
                "sent_at": now,
            }
            report = (await app.handle({"messages": [request]}))["text"]
            laptop.assert_called_once_with(brief=True)
            server.assert_awaited_once_with()

            clock.time.return_value = now + 60
            followup = {
                **request,
                "id": 2,
                "text": "ничего не взорвётся ?",
                "sent_at": now + 60,
            }
            reply = (await app.handle({"messages": [followup]}))["text"]
            self.assertIn("CPU ноутбука 6%", reply)
            self.assertIn("CPU сервера 1%", reply)
            self.assertIn("GPU ноутбука 41 °C", reply)
            self.assertIn("Данных о температуре процессора ноутбука и сервера нет.", reply)

            clock.time.return_value = now + 301
            expired = {**followup, "id": 3, "sent_at": now + 301}
            reply = (await app.handle({"messages": [expired]}))["text"]
            self.assertIn("Замеру уже больше пяти минут", reply)

            laptop.assert_called_once_with(brief=True)
            server.assert_awaited_once_with()
            app.provider.infer.assert_not_awaited()

            self.assertIn("Нагрузка на процессоры невысокая", report)

    async def test_osint_status_and_scope_followup(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("telegram_agata.entry.osint_server_reply", new_callable=AsyncMock) as check,
        ):
            app = App(Path(tmp), provider=AsyncMock())
            lookup = "Попробуй через него найти всю информацию по ФИО"
            self.assertFalse(osint_lookup_followup(lookup, app.state))
            for question, reply, outcome in [
                ("Осинт модуль работает ?", READY_WITH_GITHUB, "success"),
                ("Работает ли модуль OSINT?", READY_WITHOUT_GITHUB, "partial"),
                ("/osint_server status", "Сервер Agata OSINT не ответил вовремя.", "unavailable"),
            ]:
                check.return_value = reply
                self.assertEqual((await app.owner_request(text=question))["text"], reply)
                self.assertEqual(app.state.tool_health()["osint_server_status"]["outcome"], outcome)
            self.assertEqual(check.await_count, 3)
            self.assertIn("по ФИО", (await app.owner_request(text=lookup))["text"])
            self.assertEqual(check.await_count, 3)
            app.provider.infer.assert_not_awaited()
            self.assertFalse(osint_status_question("Проверь через OSINT организацию example"))

    async def test_server_alias_requires_current_owner_request(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, AGATA_OSINT_ENABLED="1"),
            patch(
                "telegram_agata.desktop_actions.osint_server_reply",
                new_callable=AsyncMock,
                return_value="Отчёт в очереди.",
            ) as submit,
        ):
            app = App(Path(tmp))
            message = {
                "id": 5,
                "text": "/osint repository owner/project quick",
                "owner_typed": True,
            }
            await app.handle({"messages": [message]})
            await app.handle(
                {
                    "messages": [
                        {**message, "sent_at": int(time.time()), "indirect": True}
                    ]
                }
            )
            submit.assert_not_awaited()
            out = await app.handle(
                {"messages": [{**message, "sent_at": int(time.time())}]}
            )
            self.assertIn("очереди", out["text"])
            self.assertEqual(app.state.history(), [])
            submit.assert_awaited_once_with("repository owner/project")

    async def test_browse_never_passes_external_text_into_context(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch(
                "telegram_agata.obscura.read_page",
                new_callable=AsyncMock,
                return_value="external-marker",
            ) as read,
        ):
            app = App(Path(tmp))
            out = await app.owner_request(text="Открой сайт example.org")
            self.assertEqual(out["text"], "external-marker")
            read.assert_awaited_once_with("https://example.org")
            self.assertNotIn("external-marker", str(app.state.history()))

    async def test_local_model_through_conversation_entry(self):
        def local(request):
            import json

            self.assertEqual(request.url.host, "127.0.0.1")
            body = json.loads(request.content)
            if body["messages"][-1]["role"] == "tool":
                self.assertEqual(
                    body["messages"][-1]["tool_name"], "get_current_datetime"
                )
                return httpx.Response(
                    200, json={"message": {"content": "Проверила время."}}
                )
            self.assertTrue(
                any(
                    t["function"]["name"] == "get_current_datetime"
                    for t in body["tools"]
                )
            )
            return httpx.Response(
                200,
                json={
                    "message": {
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "get_current_datetime",
                                    "arguments": {},
                                }
                            }
                        ]
                    }
                },
            )

        client = httpx.AsyncClient
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, AGATA_BRAIN="ollama"),
            patch(
                "telegram_agata.brain.httpx.AsyncClient",
                side_effect=lambda **kw: client(
                    transport=httpx.MockTransport(local), **kw
                ),
            ),
        ):
            app = App(Path(tmp))
            self.assertEqual(
                (await app.owner_request(text="Который час?"))["text"],
                "Проверила время.",
            )
            self.assertEqual(app.provider.verified, {"inference"})

    async def test_cross_channel_context_and_local_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            laptop, chat = App(Path(tmp)), App(Path(tmp))
            chat.state.configure("mode", "both")
            first = await laptop.owner_request(text="сколько будет 8 плюс 4")
            self.assertIn("12", first["text"])
            self.assertNotIn("voice_path", first)
            self.assertIn("12", str(chat.state.history()))
            chat.state.configure("mode", "text")
            await chat.owner_request(
                event={"messages": [{"id": 16, "text": "сколько будет 3 плюс 5"}]}
            )
            self.assertIn("3 плюс 5", str(laptop.state.history()))
            await laptop.owner_request(text="/new")
            self.assertEqual(chat.state.history(), [])

    async def test_no_memory_save(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = App(Path(tmp), save_facts=False)
            await app.owner_request(text="запомни цвет двери зелёный")
            self.assertFalse(app.state.records())

    def test_local_tool_response(self):
        with patch.dict(os.environ, AGATA_BRAIN="ollama"):
            self.assertIsInstance(selected_provider(), Ollama)
        messages = ollama_messages(
            "system",
            [
                {"role": "user", "content": [{"type": "input_text", "text": "время"}]},
                {
                    "type": "function_call",
                    "call_id": "a",
                    "name": "clock",
                    "arguments": "{}",
                },
                {"type": "function_call_output", "call_id": "a", "output": "15:00"},
            ],
        )
        self.assertEqual(
            messages[-1], {"role": "tool", "tool_name": "clock", "content": "15:00"}
        )
