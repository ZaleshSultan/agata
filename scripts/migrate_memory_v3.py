"""Build and verify a separate upgraded or rollback copy of Telegram SQLite memory."""

import argparse
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from telegram_agata.__main__ import install_snapshot
from telegram_agata.skill_library import SkillLibrary
from telegram_agata.state import State, snapshot


def identifier(name):
    return '"' + name.replace('"', '""') + '"'


def compare_original_tables(before, after):
    """Compare all retained authoritative rows, including blobs, history and revision links."""
    with closing(
        sqlite3.connect(before.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        db.execute(
            "ATTACH DATABASE ? AS migrated", (after.resolve().as_uri() + "?mode=ro",)
        )
        for schema in ("main", "migrated"):
            if db.execute(f"PRAGMA {schema}.integrity_check").fetchall() != [("ok",)]:
                raise ValueError("SQLite integrity check failed")
        names = [
            r[0]
            for r in db.execute(
                "SELECT name FROM main.sqlite_master WHERE type='table'"
            )
        ]
        retained = [n for n in names if not n.startswith("memory_v3_")]
        for name in retained:
            table = identifier(name)
            for left, right in (("main", "migrated"), ("migrated", "main")):
                different = db.execute(
                    f"SELECT * FROM {left}.{table} EXCEPT SELECT * FROM {right}.{table} LIMIT 1"
                )
                if different.fetchone() is not None:
                    raise ValueError(f"Row mismatch in {name}")
            counts = db.execute(
                f"SELECT (SELECT count(*) FROM main.{table}), (SELECT count(*) FROM migrated.{table})"
            ).fetchone()
            if counts[0] != counts[1]:
                raise ValueError(f"Count mismatch in {name}")
        return len(retained)


def remove_indexes(path):
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        objects = db.execute("""SELECT type,name FROM sqlite_master WHERE type IN ('trigger','index')
                                AND (name GLOB 'memory_v3_*' OR name='tg_missing_embedding')""").fetchall()
        for kind, name in objects:
            db.execute(f"DROP {kind} {identifier(name)}")
        for name in (
            "memory_v3_fts",
            "memory_v3_vectors",
            "memory_v3_pending",
            "memory_v3_links",
        ):
            db.execute(f"DROP TABLE IF EXISTS {identifier(name)}")


def convert(source, destination, direction):
    source, destination = Path(source).resolve(strict=True), Path(destination).resolve()
    if destination.exists():
        raise FileExistsError("Choose a new file inside the private backup directory.")
    # Temporary files inherit the destination directory's private ACL.
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        root = Path(temp)
        before, after = root / "original.db", root / "agata.db"
        snapshot(source, before)
        snapshot(before, after)
        if direction == "upgrade":
            SkillLibrary(State(root))
        elif direction == "rollback":
            remove_indexes(after)
        else:
            raise ValueError("Expected upgrade or rollback")
        count = compare_original_tables(before, after)
        install_snapshot(after, destination)
        return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("direction", choices=("upgrade", "rollback"))
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(
        "Verified original tables:",
        convert(args.source, args.destination, args.direction),
    )
