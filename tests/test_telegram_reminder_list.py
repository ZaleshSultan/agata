import sqlite3
from contextlib import closing
from datetime import datetime

import pytest

from telegram_agata import reminder_list as reminders
from telegram_agata.state import State


def test_explicit_add_and_list_use_the_same_store_and_preserve_local_time(tmp_path):
    state = State(tmp_path / "shared")
    assert reminders.reminder_list_reply(state, "напомни позвонить через час") is None
    assert (
        reminders.reminder_list_reply(state, "как устроен список напоминаний?") is None
    )
    assert "Нет активных" in reminders.reminder_list_reply(state, "/reminders")["text"]
    assert (
        "Укажи"
        in reminders.reminder_list_reply(state, "/reminders add только текст")["text"]
    )
    assert (
        "Укажи"
        in reminders.reminder_list_reply(
            state, "/reminders add 2026-02-30 12:00 ошибка"
        )["text"]
    )
    reply = reminders.reminder_list_reply(
        state, "/reminders add 2026-12-15T09:05:00Z Подготовить тест"
    )
    assert "Уведомления не отправляются" in reply["text"]
    assert (
        "Добавила"
        in reminders.reminder_list_reply(
            state, "Добавь в список напоминаний «Второй пример» на завтра в 17:45"
        )["text"]
    )
    with state.db() as db:
        rows = db.execute(
            "select title,due_datetime,datetime_iso from reminders order by id"
        ).fetchall()
        assert len(rows) == 2
        assert rows[0][0] == "Подготовить тест"
        assert datetime.fromisoformat(rows[0][1]) == datetime.fromisoformat(
            "2026-12-15T09:05:00+00:00"
        )
        assert rows[1][1] == rows[1][2]
        assert datetime.fromisoformat(rows[1][1]).hour == 17
        db.execute("update reminders set is_done=1,done=1 where title=?", (rows[0][0],))
    reply = reminders.reminder_list_reply(
        State(state.root), "Покажи мне список напоминаний"
    )["text"]
    assert "Второй пример" in reply and "Подготовить тест" not in reply


def test_closed_and_missing_pages_and_legacy_table_shape(tmp_path):
    state = State(tmp_path)
    with state.db() as db:
        db.execute(
            "create table reminders(id integer primary key, title text, datetime_iso text not null, done integer default 0)"
        )
        db.executemany(
            "insert into reminders(title,datetime_iso) values(?,?)",
            [(f"item {n}", "2026-12-10T09:00") for n in range(13)],
        )
    assert "list 2" in reminders.reminder_list_reply(state, "/reminders")["text"]
    assert (
        "item 12" in reminders.reminder_list_reply(state, "/reminders list 2")["text"]
    )
    assert "нет" in reminders.reminder_list_reply(state, "/reminders list 10")["text"]
    assert (
        "Добавила"
        in reminders.reminder_list_reply(
            state, "/reminders add example | 2027-01-01 08:30"
        )["text"]
    )
    with state.db() as db:
        assert db.execute("select count(*) from reminders").fetchone()[0] == 14


def legacy(tmp_path):
    source = tmp_path / "snapshot.db"
    with closing(sqlite3.connect(source)) as db, db:
        db.execute(
            "create table reminders(id integer primary key,title text,datetime_iso text not null,done integer default 0)"
        )
        db.executemany(
            "insert into reminders values(?,?,?,?)",
            [
                (1, "  Same   Title ", "2026-12-10T10:00+05:00", 0),
                (2, "Distinct", "2026-12-11T10:00+05:00", 1),
                (3, "active conflict", "2026-12-12T10:00+05:00", 1),
            ],
        )
    return source


def test_merge_comparison_backup_repeat_and_preservation_of_local_changes(tmp_path):
    source = legacy(tmp_path)
    initial = source.read_bytes()
    shared = State(tmp_path / "shared")
    reminders.reminder_list_reply(shared, "/reminders add 2026-12-10T05:00Z Same Title")
    reminders.reminder_list_reply(
        shared, "/reminders add 2026-12-12T05:00Z active conflict"
    )
    assert reminders.merge_reminders(source, shared.root) == {
        "added": 1,
        "dedup": 1,
        "conflicts": 1,
    }
    assert reminders.merge_reminders(source, shared.root) == {
        "added": 0,
        "dedup": 2,
        "conflicts": 1,
    }
    backups = list((shared.root / "backups").glob("reminders-*"))
    assert len(backups) == 1
    with closing(sqlite3.connect(backups[0] / "shared-before.db")) as db:
        assert db.execute("select count(*) from reminders").fetchone()[0] == 2
    with shared.db() as db:
        assert (
            db.execute("select done from reminders where title='Distinct'").fetchone()[
                0
            ]
            == 1
        )
        db.execute("update reminders set title='edited' where title='Distinct'")
    assert reminders.merge_reminders(source, shared.root) == {
        "added": 0,
        "dedup": 1,
        "conflicts": 2,
    }
    assert source.read_bytes() == initial


def test_backup_failure_leaves_target_unmodified(tmp_path, monkeypatch):
    source = legacy(tmp_path)
    shared = State(tmp_path / "shared")

    def fail(*args):
        raise OSError("fixture")

    monkeypatch.setattr(reminders, "snapshot", fail)
    with pytest.raises(OSError):
        reminders.merge_reminders(source, shared.root)
    with shared.db() as db:
        assert not db.execute(
            "select name from sqlite_master where name in ('reminders','owner_reminder_imports')"
        ).fetchall()
