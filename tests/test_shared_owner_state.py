import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Event
from unittest.mock import patch

from memory.models import Memory, MemorySource, MemoryStatus, MemoryType
from memory.repository import MemoryRepository
from memory.working_memory import _TEMPLATE
from telegram_agata.state import State, merge_desktop_memory, snapshot


def test_history_survives_upgrade_retention_and_restart(tmp_path):
    with closing(sqlite3.connect(tmp_path / "agata.db")) as old, old:
        old.execute(
            "create table telegram_turns(id integer primary key,question text,answer text)"
        )
        old.executemany(
            "insert into telegram_turns values(?,?,?)",
            [(10, "First", "A"), (12, "Second", "B")],
        )
    shared = State(tmp_path)
    shared.turn(shared.reserve_desktop_id(), "Third", "C", ["sample-image"])
    shared.turn(8, "Fourth", "D")
    shared.turn(-2, "Fifth", "E")
    assert [r["content"] for r in shared.history() if r["role"] == "user"] == [
        "First",
        "Second",
        "Third",
        "Fourth",
        "Fifth",
    ]
    through = shared.recent_owner_questions(through=-1)
    assert [(r["question"], r["has_images"]) for r in through] == [
        ("Third", 1),
        ("Second", 0),
        ("First", 0),
    ]
    assert not shared.recent_owner_questions(through=99)
    # An existing worker using its old INSERT/prune statements during transition.
    with shared.db() as old:
        old.execute(
            "insert or replace into telegram_turns values(12,'Second edited','B2')"
        )
        old.execute("insert or replace into telegram_turns values(31,'Sixth','F')")
        old.execute(
            "delete from telegram_turns where id not in (select id from telegram_turns order by id desc limit 20)"
        )
    assert shared.referenced_turn(12, True) == "B2"
    for n in range(40, 80):
        shared.turn(n, str(n), "Reply")
    restored = State(tmp_path)
    assert restored.referenced_turn(-1, True) == "C"
    assert restored.referenced_turn(10, False) == "First"
    assert len(restored.history()) == 20
    with restored.db() as db:
        assert db.execute("select count(*) from telegram_turns").fetchone()[0] == 20
        assert db.execute("select count(*) from owner_turns").fetchone()[0] == 46
        row = db.execute(
            "select surface,recorded_at from owner_turns where message_id=-1"
        ).fetchone()
        assert row["surface"] == "desktop" and row["recorded_at"]
    with ThreadPoolExecutor(max_workers=6) as pool:
        allocated = list(pool.map(lambda _: restored.reserve_desktop_id(), range(20)))
    assert set(allocated) == set(range(-22, -2))
    with restored.db() as old:
        old.execute("delete from telegram_turns")
    assert not restored.history()
    assert State(tmp_path).reserve_desktop_id() == -23


def test_merge_preserves_types_versions_aliases_and_forgotten_rows(tmp_path):
    src, dst = tmp_path / "source", tmp_path / "owner"
    src.mkdir()
    typed = MemoryRepository(src / "agata.db")
    old = typed.create(
        Memory(None, "Old synthetic plan", status=MemoryStatus.SUPERSEDED)
    )
    item = typed.create(
        Memory(
            None,
            "Fresh synthetic plan",
            MemoryType.PROJECT,
            source=MemorySource.CONVERSATION,
            supersedes_id=old.id,
            metadata={"as_of": "2020-01-01"},
        )
    )
    episode = typed.create(
        Memory(None, "Synthetic group", metadata={"episode_ids": [item.id]})
    )
    typed.create(Memory(None, "Shared duplicate"))
    typed.create(Memory(None, "Owner already deleted"))
    (src / "working_memory.md").write_text(
        _TEMPLATE + "\n- Finish synthetic task\n", encoding="utf-8"
    )
    state = State(dst)
    state.save("Shared duplicate")
    state.change(state.save("Owner already deleted"))
    state.turn(35, "Latest owner query", "Answer")
    first = merge_desktop_memory(src, dst)
    assert (
        first["added"],
        first["duplicate"],
        first["blocked"],
        first["conflicts"],
    ) == (4, 1, 1, 0)
    assert (first["backup"] / "shared-before.db").is_file()
    assert (first["backup"] / "source.db").is_file()
    assert (first["backup"] / "working_memory.md").is_file()
    again = merge_desktop_memory(src, dst)
    assert again["added"] == again["duplicate"] == 0
    assert again["backup"] == first["backup"]
    assert len(list((dst / "backups").iterdir())) == 1
    imported = state.records("Fresh synthetic plan")[0]
    assert (imported["group"], imported["source"], imported["as_of"]) == (
        "project",
        "CONVERSATION",
        "2020-01-01",
    )
    with state.db() as db:
        links = dict(
            db.execute("select source_row,target_id from owner_memory_imports")
        )
        assert imported["supersedes_id"] == links[str(old.id)]
        assert json.loads(
            db.execute(
                "select metadata from memories where id=?", (links[str(episode.id)],)
            ).fetchone()[0]
        )["episode_ids"] == [imported["id"]]
    assert state.referenced_turn(35, True) == "Answer"
    assert len([r for r in state.records() if r["content"] == "Shared duplicate"]) == 1
    assert state.records("Finish synthetic task")[0]["group"] == "working"
    state.change(imported["id"])
    typed.create(Memory(None, "Later source addition"))
    assert merge_desktop_memory(src, dst)["added"] == 1
    visible = {r["content"] for r in state.records()}
    assert "Later source addition" in visible
    assert (
        not {"Fresh synthetic plan", "Owner already deleted", "Synthetic group"}
        & visible
    )
    assert typed.get(item.id).content == "Fresh synthetic plan"


def test_archived_source_deduplication_and_concurrent_live_writes(tmp_path):
    src, dst = tmp_path / "source", tmp_path / "owner"
    src.mkdir()
    typed = MemoryRepository(src / "agata.db")
    item = typed.create(Memory(None, "Synthetic pending"))
    state = State(dst)
    state.save("Synthetic pending")
    assert merge_desktop_memory(src, dst)["duplicate"] == 1
    item.status = MemoryStatus.ARCHIVED
    typed.update(item)
    typed.create(Memory(None, "Current synthetic source"))
    ready = Event()
    release = Event()

    def paused_snapshot(source, dest):
        if dest.name == "shared-before.db":
            ready.set()
            assert release.wait(5)
        snapshot(source, dest)

    with (
        patch("telegram_agata.memory_merge.snapshot", side_effect=paused_snapshot),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        merging = pool.submit(merge_desktop_memory, src, dst)
        assert ready.wait(5)
        writing = pool.submit(state.save, "Interleaved canonical fact")
        release.set()
        merging.result(timeout=10)
        writing.result(timeout=10)
    assert {r["content"] for r in state.records()} == {
        "Current synthetic source",
        "Interleaved canonical fact",
    }


def test_changed_legacy_id_cannot_overwrite_canonical_correction(tmp_path):
    src, dst = tmp_path / "source", tmp_path / "owner"
    src.mkdir()
    typed = MemoryRepository(src / "agata.db")
    item = typed.create(Memory(None, "Original synthetic marker"))
    merge_desktop_memory(src, dst)
    state = State(dst)
    state.change(state.records()[0]["id"], "New owner revision", origin="desktop")
    item.content = "Changed in an old desktop instance"
    typed.update(item)
    second = merge_desktop_memory(src, dst)
    assert second["conflicts"] == 1
    assert {r["content"] for r in state.records()} == {"New owner revision"}
    assert (state.records()[0]["origin"], state.records()[0]["source"]) == (
        "desktop",
        "USER_EXPLICIT",
    )


def test_source_diary_only_is_upgraded_on_copy(tmp_path):
    src, dst = tmp_path / "source", tmp_path / "owner"
    src.mkdir()
    with closing(sqlite3.connect(src / "agata.db")) as old, old:
        old.execute(
            "create table diary(id integer primary key,text text,embedding blob,created_at text,tags text,consolidated integer)"
        )
        old.execute(
            "insert into diary values(1,'Diary fixture',null,'2020-01-02T00:00:00+00:00','test',0)"
        )
    (src / "working_memory.md").write_text(_TEMPLATE, encoding="utf-8")
    result = merge_desktop_memory(src, dst)
    assert result["added"] == 1
    assert [(r["content"], r["origin"]) for r in State(dst).records()] == [
        ("Diary fixture", "desktop/IMPORT")
    ]
    with closing(sqlite3.connect(src / "agata.db")) as old:
        assert (
            old.execute("select 1 from sqlite_master where name='memories'").fetchone()
            is None
        )
