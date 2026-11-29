import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import pytest

import config
from memory.llm_extraction import LLMMemoryExtractor
from memory.manager import MemoryManager
from memory.models import Memory, MemorySource, MemoryStatus, MemoryType
from memory.repository import MemoryRepository


def manager(tmp_path, embed=lambda _: None, extractor=False):
    return MemoryManager(MemoryRepository(tmp_path / "owner.db"), embed, extractor)


def test_indexed_recall_including_old_semantic_and_raw_sql_changes(
    tmp_path, monkeypatch
):
    m = manager(tmp_path, lambda _: [1, 0])
    target = m.remember("Плотник", MemoryType.PERSON)
    with m.repository.transaction() as db:
        for i in range(310):
            m.repository.create(Memory(None, f"шум {i}", embedding=[0, 1]))
    monkeypatch.setattr(
        m.repository, "list_active", lambda: pytest.fail("unbounded retrieval")
    )
    assert m.search("carpenter")[0].id == target.id
    # Legacy raw SQL edits update FTS and invalidate the old text's vector.
    with m.repository.transaction() as db:
        db.execute("UPDATE memories SET content='Ағаш шебері' WHERE id=?", (target.id,))
    assert m.repository.get(target.id).embedding is None
    assert not m.search("carpenter")
    assert m.repository.lexical_ids("шебері") == [target.id]
    assert m.repository.lexical_ids("плотник") == []
    assert m.repository.get(target.id).last_recalled_at is None
    with m.repository.transaction() as db:
        db.execute("UPDATE memories SET status='ARCHIVED' WHERE id=?", (target.id,))
    assert not m.search("carpenter")


def test_list_types_scope_expiry_and_explicit_reauthorization(tmp_path):
    m = manager(tmp_path)
    expired = m.remember(
        "Событие завершено",
        MemoryType.EVENT,
        expires_at=(datetime.now(UTC) - timedelta(minutes=1)).isoformat(),
    )
    m.remember("Я люблю джаз", MemoryType.PREFERENCE, metadata={"group": "fiction"})
    real = m.extract("Я люблю джаз")[0]
    assert m.repository.list_by_types([MemoryType.PREFERENCE]) == [
        m.repository.get(real.id)
    ]
    assert not m.search("завершено")
    m.consolidate()
    assert m.repository.get(expired.id).status is MemoryStatus.EXPIRED
    m.forget(real.id)
    assert m.extract("Запомни, что Я люблю джаз") == []
    restored = m.remember(
        "Я люблю джаз", MemoryType.PREFERENCE, source=MemorySource.USER_EXPLICIT
    )
    assert restored.id != real.id


def test_llm_grounding_and_outage(tmp_path):
    model = Mock()
    model.chat.return_value = {
        "type": "text",
        "content": """{"memories":[
      {"content":"My home town is Oxford","memory_type":"FACT","importance":0.8,"confidence":0.92},
      {"content":"My secret code is purple","memory_type":"FACT","importance":0.9,"confidence":0.99}
    ]}""",
    }
    m = manager(tmp_path, extractor=LLMMemoryExtractor(model))
    stored = m.extract("My home town is Oxford.", "My secret code is purple")
    assert [row.content for row in stored] == ["My home town is Oxford"]
    assert stored[0].source is MemorySource.CONVERSATION
    assert "My secret code" not in repr(model.chat.call_args)
    model.chat.side_effect = TimeoutError
    assert (
        m.extract("Мне удобнее читать списки.")[0].memory_type is MemoryType.PREFERENCE
    )
    assert not m.extract("My password is sample-no-value")


def test_embedding_matches_selected_content_and_edit(tmp_path):
    m = manager(tmp_path, lambda text: [1, 0.001 * len(text)])
    longer = m.remember("I work on project Clover.", MemoryType.PROJECT)
    shorter = m.remember("I work on Clover", MemoryType.PROJECT)
    assert longer.id == shorter.id
    assert shorter.embedding == pytest.approx(m._embed(shorter.content))
    shorter.content = "I develop Clover in Rust"
    m.update(shorter)
    assert m.repository.get(shorter.id).embedding == pytest.approx(
        m._embed(shorter.content)
    )


def test_duplicate_serialization_and_supersede_rollback(tmp_path):
    m = manager(tmp_path)
    with ThreadPoolExecutor(max_workers=6) as pool:
        ids = list(
            pool.map(
                lambda _: m.remember("Я работаю над проектом Z", MemoryType.PROJECT).id,
                range(16),
            )
        )
    assert len(set(ids)) == 1
    with m.repository.transaction() as db:
        db.execute("""CREATE TRIGGER fail_revision BEFORE INSERT ON memories
                      WHEN NEW.supersedes_id IS NOT NULL BEGIN SELECT RAISE(ABORT,'simulated'); END""")
    with pytest.raises(sqlite3.IntegrityError):
        m.remember("Я больше не работаю над проектом Z", MemoryType.PROJECT)
    assert m.repository.get(ids[0]).status is MemoryStatus.ACTIVE


def test_digest_matches_provenance_and_forget_invalidates_it(tmp_path):
    m = manager(tmp_path)
    events = [m.remember(f"Delivery item {i}", MemoryType.EVENT) for i in range(9)]
    m.consolidate()
    digests = m.repository.list_by_types([MemoryType.FACT])
    assert len(digests) == 3
    linked = [i for group in digests for i in group.metadata["episode_ids"]]
    assert sorted(linked) == [m.id for m in events]
    for group in digests:
        assert all(
            m.repository.get(i).content in group.content
            for i in group.metadata["episode_ids"]
        )
    assert m.consolidate() == []
    m.forget(events[0].id)
    assert all(
        events[0].content not in item.content for item in m.repository.list_active()
    )


def test_exact_duplicate_does_not_cross_projects(tmp_path):
    m = manager(tmp_path)
    a, b = [
        m.remember("Uses SQLite", MemoryType.PROJECT, metadata={"project": p})
        for p in ["Agata", "LifeOS"]
    ]
    assert a.id != b.id


def test_corrected_and_erased_content_cannot_replay(tmp_path):
    m = manager(tmp_path)
    previous = "Я предпочитаю зелёный чай"
    explicit = m.remember(
        previous,
        MemoryType.PREFERENCE,
        source=MemorySource.USER_EXPLICIT,
        metadata={"group": "preference"},
    )
    changed = m.extract("Я больше не предпочитаю зелёный чай")[0]
    assert changed.supersedes_id == explicit.id
    assert m.extract(previous) == []
    before_edit = changed.content
    changed.content = "Я теперь предпочитаю белый чай"
    m.update(changed)
    assert m.extract(before_edit) == []
    duplicate = m.repository.create(Memory(None, changed.content, MemoryType.FACT))
    m.forget(changed.id)
    assert m.repository.get(duplicate.id).content == ""


def test_consolidation_classifies_only_owner_evidence_and_tracks_revisions(tmp_path):
    model = Mock()
    model.chat.return_value = {
        "type": "text",
        "content": """{"memories":[
      {"content":"My home town is Reading","memory_type":"FACT","importance":0.8,"confidence":0.93}
    ]}""",
    }
    m = manager(tmp_path, extractor=LLMMemoryExtractor(model))
    own = m.remember(
        "My home town is Reading.", MemoryType.EVENT, source=MemorySource.USER_EXPLICIT
    )
    imported = m.remember(
        "I prefer no salt.", MemoryType.EVENT, source=MemorySource.IMPORT
    )
    m.consolidate()
    model.chat.assert_called_once()
    facts = m.repository.list_by_types([MemoryType.FACT])
    learned = next(f for f in facts if f.metadata.get("extraction") == "event_llm")
    assert learned.content == "My home town is Reading"
    assert learned.metadata["episode_ids"] == [own.id]
    assert not m.repository.list_by_types([MemoryType.PREFERENCE])
    m.forget(own.id)
    assert m.repository.get(learned.id).content == ""
    assert m.repository.get(imported.id).consolidated_at is None
    assert [r.id for r in m.consolidate()] == [imported.id]


def test_owner_confirmation_detaches_derived_memory_and_source_expiry(tmp_path):
    m = manager(tmp_path)
    expiry = (datetime.now(UTC) + timedelta(days=1)).isoformat()
    event = m.remember(
        "Yesterday I visited the cafe. I prefer cinnamon.",
        MemoryType.EVENT,
        source=MemorySource.USER_EXPLICIT,
        expires_at=expiry,
    )
    m.consolidate()
    (learned,) = m.repository.list_by_types([MemoryType.PREFERENCE])
    assert learned.expires_at == expiry
    confirmed = m.remember(
        learned.content,
        MemoryType.PREFERENCE,
        source=MemorySource.USER_EXPLICIT,
        metadata={"origin": "owner_confirmation"},
    )
    assert confirmed.id == learned.id and confirmed.expires_at is None
    assert "episode_ids" not in confirmed.metadata
    m.extract("I prefer cinnamon.")
    m.forget(event.id)
    live = m.repository.get(confirmed.id)
    assert live.status == MemoryStatus.ACTIVE and live.metadata == {
        "origin": "owner_confirmation"
    }


def test_forgotten_duplicate_excluded_from_legacy_working_context(
    tmp_path, monkeypatch
):
    path = tmp_path / "working_memory.md"
    monkeypatch.setattr(config, "WORKING_MEMORY_PATH", path)
    path.write_text(
        "# Notes\n- I prefer cinnamon.\n- I prefer paper books.", encoding="utf-8"
    )
    m = manager(tmp_path)
    (record,) = m.extract("I prefer cinnamon.")
    m.forget(record.id)
    assert m.get_working_context() == "# Notes\n- I prefer paper books."
