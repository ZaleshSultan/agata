import tempfile
import unittest
from pathlib import Path

from telegram_agata.entry import App
from telegram_agata.state import State


class UpgradedMemory(unittest.IsolatedAsyncioTestCase):
    async def test_categories_and_owner_confirmation_survive_restart(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            app = App(root)
            for group in (
                "semantic",
                "episodic",
                "working",
                "preference",
                "procedural",
                "project",
            ):
                app.state.save(f"synthetic {group}", group)
            old = app.state.save("Same data", "profile")
            self.assertEqual(old, app.state.save("Same  data", "semantic"))
            self.assertEqual(6, len({r["category"] for r in app.state.records()}))

            async def message(text, direct=True):
                return (
                    await app.handle(
                        {
                            "messages": [
                                {
                                    "id": 77,
                                    "text": text,
                                    "owner_typed": direct,
                                    "indirect": not direct,
                                }
                            ]
                        }
                    )
                )["text"]

            self.assertNotIn("/confirm", await message(f"/forget {old}", False))
            code = (await message(f"/forget {old}")).split("/confirm ")[1].split(".")[0]
            app = App(root)
            self.assertTrue(app.state.records(ids=[old]))
            await message("/confirm " + code, False)
            self.assertTrue(app.state.records(ids=[old]))
            await message("/confirm " + code)
            self.assertEqual([], app.state.records(ids=[old]))

    async def test_health_keeps_last_success_after_an_outage(self):
        with tempfile.TemporaryDirectory() as folder:
            state = State(Path(folder))
            state.observe_tool("web_search", "success")
            success = state.tool_health()["web_search"]["last_success"]
            state.observe_tool("web_search", "unavailable")
            row = State(Path(folder)).tool_health()["web_search"]
            self.assertEqual(success, row["last_success"])
            self.assertEqual("unavailable", row["outcome"])
