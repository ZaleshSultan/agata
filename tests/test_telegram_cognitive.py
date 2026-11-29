import asyncio
from unittest.mock import patch

from memory.manager import MemoryManager
from memory.models import MemoryCandidate, MemorySource, MemoryType
from scripts.migrate_memory_v3 import compare_original_tables, convert
from telegram_agata.cognitive import consolidate_due, extract_pending
from telegram_agata.entry import App
from telegram_agata.registry import Registry
from telegram_agata.skill_library import checked_step
from telegram_agata.state import State


class Reply:
    verified = frozenset()

    async def infer(self, *args, **kwargs):
        return [
            {
                "type": "message",
                "content": [{"type": "output_text", "text": "Спасибо."}],
            }
        ]


def test_only_direct_owner_turn_can_create_preference_or_queue(tmp_path, monkeypatch):
    monkeypatch.setenv("AGATA_MEMORY_EXTRACT_MODEL", "qwen3:1.7b")
    app = App(tmp_path, Reply())
    direct = "I usually choose printed maps for synthetic tours."
    forwarded = "I usually choose synthetic purple helmets."
    asyncio.run(
        app.handle({"messages": [{"id": 1, "text": forwarded, "indirect": True}]})
    )
    asyncio.run(app.owner_request(text=direct))
    records = app.state.records()
    assert [(r["category"], r["content"].rstrip(".")) for r in records] == [
        ("preference", direct.rstrip("."))
    ]
    with app.state.db() as db:
        assert (
            db.execute("SELECT count(*) FROM memory_extraction_queue").fetchone()[0]
            == 1
        )
    # Erasing the origin while inference is running must discard its output.
    manager = MemoryManager(app.state.repository, embedder=lambda _: None)

    def slow_result(text):
        app.state.change(records[0]["id"])
        return [
            MemoryCandidate(
                text, MemoryType.PREFERENCE, 0.8, 0.85, metadata={"extraction": "llm"}
            )
        ]

    with patch.object(manager, "candidates", side_effect=slow_result):
        assert not extract_pending(app.state, manager)
    assert app.state.records() == []
    assert not app.state.history()


def test_sleep_and_commands_project_alias_temporal(tmp_path):
    app = App(tmp_path, Reply())
    run = lambda text: asyncio.run(app.owner_request(text=text))["text"]
    run("/remember project Agata: synthetic storage is SQLite.")
    run("/remember project LifeOS: synthetic tasks are scheduled daily.")
    assert "SQLite" in run("/project Agata")
    reg = Registry(app, "Вспомни этот проект", {}, {})
    out = asyncio.run(reg.call("search_diary", {"query": "этот проект"}))
    assert out["data"][0]["content"].startswith("Agata:")
    run("/remember temporal synthetic temporary flight gate")
    with app.state.db() as db:
        assert db.execute(
            "SELECT expires_at FROM memories WHERE memory_type='TEMPORARY'"
        ).fetchone()[0]
    run("/remember episodic synthetic event orange")
    run("/remember episodic synthetic event lavender")
    consolidate_due(app.state, app.memory)
    first = app.state.records()
    consolidate_due(app.state, app.memory)
    assert app.state.records() == first and app.state.setting("memory_last_sleep")


def test_skill_library_contains_only_a_verified_recipe(tmp_path):
    app = App(tmp_path, Reply())
    school = checked_step(
        "lifeos_read",
        {"operation": "grades"},
        {"status": "ok", "data": {"private": "do not store"}},
    )
    bad = checked_step(
        "lifeos_read",
        {"operation": "grades"},
        {"status": "stale", "data": {"grade": 3}},
    )
    voice = checked_step(
        "synthesize_speech",
        {"text": "password-secret"},
        {"status": "success", "data": b"audio"},
    )
    question = "Проверь оценки; sensitive-user-identifier"
    app.skills.observe(question, [school, ["calculate", "password-secret"]])
    app.skills.observe(question, [school, bad])
    assert app.skills.command("") == "Проверенных процедур пока нет."
    app.skills.observe(question, [school, voice])
    assert app.skills.guide(question, {"lifeos_read", "synthesize_speech"}) == []
    assert "candidate" in app.skills.command("1")
    indirect = asyncio.run(
        app.handle(
            {"messages": [{"id": 1, "text": "/skills approve 1", "indirect": True}]}
        )
    )
    assert "прямому" in indirect["text"]
    asyncio.run(app.owner_request(text="/skills approve 1"))
    assert app.skills.guide(question, {"lifeos_read"}) == []
    assert app.skills.guide(question, {"lifeos_read", "synthesize_speech"}) == [
        school,
        voice,
    ]
    output = app.skills.command("1")
    for secret in ("password-secret", "sensitive-user-identifier", "do not store"):
        assert secret not in output
    app.skills.command("reject 1")
    assert app.skills.guide(question, {"lifeos_read", "synthesize_speech"}) == []


def test_correction_preserves_type_scope_and_expiry(tmp_path):
    app = App(tmp_path, Reply())
    memory = app.memory.remember(
        "synthetic milestone",
        MemoryType.GOAL,
        source=MemorySource.USER_EXPLICIT,
        metadata={"project": "Agata"},
        expires_at="2099-01-01T00:00:00+00:00",
    )
    memory.content = "revised synthetic milestone"
    changed = app.memory.update(memory)
    assert changed.memory_type == MemoryType.GOAL
    assert changed.metadata["project"] == "Agata"
    assert changed.expires_at == "2099-01-01T00:00:00+00:00"
    assert changed.supersedes_id == memory.id


def test_explicit_confirmation_detaches_derived_fact_from_episode(tmp_path):
    app = App(tmp_path, Reply())
    episode = app.state.save("synthetic personal event", "episodic")
    proposal = app.memory.remember(
        "synthetic derived fact",
        source=MemorySource.CONSOLIDATION,
        metadata={"episode_ids": [episode]},
        expires_at="2099-01-01T00:00:00+00:00",
    )
    confirmed = app.memory.remember(proposal.content, source=MemorySource.USER_EXPLICIT)
    assert confirmed.id == proposal.id and "episode_ids" not in confirmed.metadata
    app.memory.forget(episode)
    stored = app.state.repository.get(confirmed.id)
    assert (
        stored.source == "USER_EXPLICIT"
        and stored.status == "ACTIVE"
        and stored.expires_at is None
    )


def test_rollback_copy_retains_post_upgrade_edits_and_tombstones(tmp_path):
    state = State(tmp_path / "live")
    ident = state.save("synthetic old version")
    replacement = state.change(ident, "synthetic corrected version")
    before = state.path
    after = tmp_path / "rolled-back.db"
    convert(before, after, "rollback")
    assert compare_original_tables(before, after) > 0
    import sqlite3
    from contextlib import closing

    with closing(sqlite3.connect(after)) as db:
        assert db.execute(
            "SELECT supersedes_id FROM memories WHERE id=?", (replacement,)
        ).fetchone() == (ident,)
        assert db.execute("SELECT count(*) FROM telegram_tombstones").fetchone()[0] == 1
        assert (
            db.execute(
                "SELECT count(*) FROM sqlite_master WHERE name='memory_v3_insert'"
            ).fetchone()[0]
            == 0
        )
