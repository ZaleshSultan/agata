import copy
import os
import unittest
from unittest.mock import patch

from telegram_agata.task_updates import task_update_reply


class Settings:
    def __init__(self):
        self.values = {}

    def configure(self, key, value):
        self.values[key] = value

    def setting(self, key):
        return self.values.get(key)

    def observe_tool(self, *args):
        pass


class Client:
    def __init__(self):
        self.tasks = [
            {"ref": "a" * 64, "title": "Лабораторная по базам данных", "updated_at": "2026-11-26T01:00:00Z"},
            {"ref": "b" * 64, "title": "Подготовка доклада", "updated_at": "2026-11-26T02:00:00Z"},
        ]
        self.writes = []
        self.error = None

    def read(self, op):
        assert op == "tasks"
        return {"status": "success", "data": {"items": copy.deepcopy(self.tasks), "date": "2026-11-26"}}

    def update_task(self, op, ref, revision, date):
        self.writes.append((op, ref, revision, date))
        if self.error and ref.startswith("b"):
            return {"status": "error", "detail": self.error}
        return {"status": "success"}


class TaskEdits(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        env = patch.dict(os.environ, AGATA_LIFEOS_TASK_WRITE="1")
        env.start()
        self.addCleanup(env.stop)
        self.client, self.state = Client(), Settings()

    async def say(self, text, key):
        return await task_update_reply(self.state, self.client, text, key)

    async def test_compound_uses_pinned_records_and_relative_date(self):
        text = "Лабу по базам сдал, а подготовку доклада перенеси на пятницу"
        answer = await self.say(text, 10)
        self.assertIn("Закрыла", answer)
        self.assertIn("2026-11-27", answer)
        self.assertEqual([a[0] for a in self.client.writes], ["task_complete", "task_reschedule"])
        self.assertEqual(await self.say(text, 10), answer)
        self.assertEqual(len(self.client.writes), 2)

    async def test_ambiguous_requires_choice_before_either_write(self):
        self.client.tasks.append({**self.client.tasks[0], "ref": "c" * 64, "title": "Лаба по базам № 2"})
        text = "Лабу по базам сдал, а подготовку доклада перенеси на пятницу"
        answer = await self.say(text, 10)
        self.assertIn("2.", answer)
        self.assertFalse(self.client.writes)
        done = await self.say("вторую", 11)
        self.assertIn("Лаба по базам № 2", done)
        self.assertEqual([w[1][0] for w in self.client.writes], ["c", "b"])
        self.assertEqual(await self.say("вторую", 11), done)

    async def test_network_retry_does_not_resolve_again_or_repeat_previous_step(self):
        self.client.error = "connection_failed"
        text = "Лабу по базам сдал, а подготовку доклада перенеси на пятницу"
        answer = await self.say(text, 10)
        self.assertIn("не подтверждено", answer)
        self.client.tasks = []
        self.client.error = None
        self.assertIn("Перенесла", await self.say("повтори изменение", 12))
        self.assertEqual([w[1][0] for w in self.client.writes], ["a", "b", "b"])
        self.assertEqual(self.client.writes[1], self.client.writes[2])

    async def test_conflict_and_unsupported_date_do_not_claim_completion(self):
        self.client.error = "task_changed"
        self.assertIn("изменилась", await self.say("Перенеси подготовку доклада на завтра", 1))
        self.assertIn("Укажи дату", await self.say("Перенеси подготовку доклада на конец семестра", 2))
        self.assertEqual(len(self.client.writes), 1)

    async def test_readonly_negation_and_unknown_records(self):
        self.assertIsNone(await self.say("Лабу по базам не сдал", 1))
        self.assertIsNone(await self.say("Я сдал лабу?", 2))
        self.assertIsNone(await self.say("Закрой хром", 3))
        self.assertIn("не нашла", await self.say("Закрой задачу другую", 4))
        with patch.dict(os.environ, AGATA_LIFEOS_TASK_WRITE="0"):
            self.assertIn("выключена", await self.say("Лабу по базам сдал", 5))
        self.assertFalse(self.client.writes)
