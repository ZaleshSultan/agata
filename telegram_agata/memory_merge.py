"""One-way cutover from a desktop data folder to the shared owner store."""

import hashlib
import json
import re
import shutil
import sqlite3
import tempfile
import uuid
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from filelock import FileLock

from memory.repository import MemoryRepository
from memory.working_memory import _TEMPLATE

from .state import State, digest, snapshot

FIELDS = (
    "content",
    "memory_type",
    "importance",
    "confidence",
    "status",
    "source",
    "created_at",
    "updated_at",
    "last_recalled_at",
    "expires_at",
    "consolidated_at",
    "embedding",
)


def working_facts(path):
    if not path.exists():
        return []
    placeholders = {line.strip() for line in _TEMPLATE.splitlines()}
    facts = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line in placeholders:
            continue
        fact = re.sub(r"^[-*+]\s+", "", line).strip()
        if fact:
            facts.append(fact)
    return facts


def source_digest(stage):
    parts = []
    for name in ("source.db", "working_memory.md"):
        path = stage / name
        if path.exists():
            with path.open("rb") as stream:
                parts.append(
                    name + ":" + hashlib.file_digest(stream, "sha256").hexdigest()
                )
    return digest(" ".join(parts))


def group(row, metadata):
    return metadata.get(
        "group", "project" if row["memory_type"] == "PROJECT" else "profile"
    )


def blocked_ids(rows, tombstones, metadata):
    blocked = {
        i
        for i, row in rows.items()
        if row["content"] and digest(row["content"]) in tombstones
    }
    # A forgotten source episode may already be a content-free revision.
    erased = {
        i for i, row in rows.items() if not row["content"] and row["status"] != "ACTIVE"
    }
    while True:
        derived = {
            i
            for i in rows
            if (blocked | erased).intersection(metadata[i].get("episode_ids", []))
        }
        if derived.issubset(blocked):
            return blocked
        blocked.update(derived)


def copy_rows(db, source, key, state, stats):
    rows = {r["id"]: r for r in source.execute("select * from memories order by id")}
    metadata = {i: json.loads(row["metadata"] or "{}") for i, row in rows.items()}
    # In the desktop MemoryManager "forget" is represented by ARCHIVED.
    active_hashes = {
        digest(row["content"]) for row in rows.values() if row["status"] == "ACTIVE"
    }
    source_tombstones = {
        digest(row["content"]) for row in rows.values() if row["status"] == "ARCHIVED"
    } - active_hashes
    if source.execute(
        "select 1 from sqlite_master where name='telegram_tombstones'"
    ).fetchone():
        source_tombstones.update(
            r[0] for r in source.execute("select hash from telegram_tombstones")
        )
    known = {r[0] for r in db.execute("select hash from telegram_tombstones")}
    new_tombstones = source_tombstones - known
    if new_tombstones:
        db.executemany(
            "insert into telegram_tombstones values(?)", ((v,) for v in new_tombstones)
        )
        existing = {r["id"]: r for r in db.execute("select * from memories")}
        erased = {
            i
            for i, r in existing.items()
            if r["content"] and digest(r["content"]) in new_tombstones
        }
        if erased:
            state._redact(db, existing, erased)
            state._clear(db)
    tombstones = {r[0] for r in db.execute("select hash from telegram_tombstones")}
    blocked = blocked_ids(rows, tombstones, metadata)
    matches = {
        (group(r, json.loads(r["metadata"])), digest(r["content"])): r["id"]
        for r in db.execute("select * from memories where status='ACTIVE'")
    }
    mapping = {}
    created = set()
    for i, row in rows.items():
        prior = db.execute(
            "select target_id, content_hash, source_status from owner_memory_imports where source_key=? and source_row=?",
            (key, str(i)),
        ).fetchone()
        text_hash = digest(row["content"])
        if prior:
            # A locally forgotten mapped row stays forgotten, even if an old source is replayed.
            # Mutable legacy IDs are not permission to overwrite live canonical edits.
            mapping[i] = prior["target_id"]
            if i in blocked:
                continue
            if (
                text_hash == prior["content_hash"]
                and prior["source_status"] == "ACTIVE"
                and row["status"] in {"SUPERSEDED", "EXPIRED"}
            ):
                # A legacy correction creates a new linked row and retires its old identity.
                live = db.execute(
                    "select content,status from memories where id=?", (mapping[i],)
                ).fetchone()
                if (
                    live
                    and live["status"] == "ACTIVE"
                    and digest(live["content"]) == text_hash
                ):
                    db.execute(
                        "update memories set status=?,updated_at=? where id=?",
                        (row["status"], row["updated_at"], mapping[i]),
                    )
                    db.execute(
                        "update owner_memory_imports set source_status=? where source_key=? and source_row=?",
                        (row["status"], key, str(i)),
                    )
            elif (text_hash, row["status"]) != (
                prior["content_hash"],
                prior["source_status"],
            ):
                stats["conflicts"] += 1
            continue
        identity = (group(row, metadata[i]), text_hash)
        if i in blocked:
            mapping[i] = None
            stats["blocked"] += 1
        elif row["status"] == "ACTIVE" and identity in matches:
            mapping[i] = matches[identity]
            stats["duplicate"] += 1
        else:
            fields = ",".join(FIELDS)
            placeholders = ",".join("?" for _ in FIELDS)
            mapping[i] = db.execute(
                f"insert into memories({fields}) values({placeholders})",
                tuple(row[f] for f in FIELDS),
            ).lastrowid
            if row["status"] == "ACTIVE":
                matches[identity] = mapping[i]
            stats["added"] += 1
            created.add(i)
        db.execute(
            "insert into owner_memory_imports values(?,?,?,?,?)",
            (key, str(i), mapping[i], text_hash, row["status"]),
        )
    for i in created:
        meta = metadata[i]
        if "episode_ids" in meta:
            meta["episode_ids"] = [
                mapping[j] for j in meta["episode_ids"] if mapping.get(j) is not None
            ]
        if rows[i]["content"]:
            meta.setdefault("origin", key + "/" + rows[i]["source"])
        db.execute(
            "update memories set supersedes_id=?,metadata=? where id=?",
            (
                mapping.get(rows[i]["supersedes_id"]),
                json.dumps(meta, ensure_ascii=False),
                mapping[i],
            ),
        )


def copy_working(db, state, key, working, stats):
    for fact in working_facts(working):
        text_hash = digest(fact)
        marker = "working:" + text_hash
        if db.execute(
            "select 1 from owner_memory_imports where source_key=? and source_row=?",
            (key, marker),
        ).fetchone():
            continue
        if db.execute(
            "select 1 from telegram_tombstones where hash=?", (text_hash,)
        ).fetchone():
            target = None
            stats["blocked"] += 1
        else:
            existing = {r[0] for r in db.execute("select id from memories")}
            as_of = datetime.fromtimestamp(working.stat().st_mtime, tz=UTC).isoformat()
            target = state._insert(
                db, fact, "working", key + "/working_memory.md", as_of
            )
            stats["duplicate" if target in existing else "added"] += 1
        db.execute(
            "insert into owner_memory_imports values(?,?,?,?,?)",
            (key, marker, target, text_hash, "ACTIVE"),
        )


def merge(source_dir: Path, root: Path, key: str):
    """Back up and merge desktop memory while either shared client can keep writing."""
    if not re.fullmatch(r"[a-zA-Z0-9._-]{1,64}", key):
        raise ValueError("Нужен постоянный идентификатор источника памяти.")
    origin = source_dir / "agata.db"
    working = source_dir / "working_memory.md"
    if source_dir.resolve() == root.resolve():
        raise ValueError("Источник уже является общей памятью.")
    if not origin.is_file() and not working.is_file():
        raise ValueError("В указанной папке нет файла памяти Агаты.")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    stats = {"added": 0, "duplicate": 0, "blocked": 0, "conflicts": 0}
    with (
        FileLock(str(root / "memory-init.lock")),
        tempfile.TemporaryDirectory(dir=root) as temporary,
    ):
        stage = Path(temporary)
        if origin.is_file():
            snapshot(origin, stage / "source.db")
        if working.is_file():
            shutil.copy2(working, stage / working.name)
        fingerprint = source_digest(stage)
        if (stage / "source.db").exists():
            with closing(sqlite3.connect(stage / "source.db")) as src:
                if not src.execute(
                    "select 1 from sqlite_master where type='table' and name in ('memories','diary')"
                ).fetchone():
                    raise ValueError("В базе нет таблиц настольной памяти Агаты.")
            snapshot(stage / "source.db", stage / "normalized.db")
        # Convert legacy diary entries only in this disposable copy.
        MemoryRepository(stage / "normalized.db")
        state = State(root)
        with state.db() as db:
            db.execute("begin immediate")
            db.execute("""create table if not exists owner_memory_imports(
                source_key text not null, source_row text not null, target_id integer, content_hash text not null,
                source_status text not null, primary key(source_key, source_row))""")
            db.execute("""create table if not exists owner_memory_batches(
                source_key text not null, fingerprint text not null, backup text not null, conflicts integer not null,
                primary key(source_key, fingerprint))""")
            prior = db.execute(
                "select backup,conflicts from owner_memory_batches where source_key=? and fingerprint=?",
                (key, fingerprint),
            ).fetchone()
            if prior:
                return {
                    **stats,
                    "conflicts": prior["conflicts"],
                    "backup": root / "backups" / prior["backup"],
                }
            backup = root / "backups" / ("desktop-" + uuid.uuid4().hex)
            backup.mkdir(mode=0o700, parents=True)
            # The writer lock keeps both surface sessions out until this before-image and import are complete.
            snapshot(state.path, backup / "shared-before.db")
            for name in ("source.db", working.name):
                if (stage / name).exists():
                    shutil.copy2(stage / name, backup / name)
            with closing(sqlite3.connect(stage / "normalized.db")) as src:
                src.row_factory = sqlite3.Row
                copy_rows(db, src, key, state, stats)
            copy_working(db, state, key, stage / working.name, stats)
            db.execute(
                "insert into owner_memory_batches values(?,?,?,?)",
                (key, fingerprint, backup.name, stats["conflicts"]),
            )
        return {**stats, "backup": backup}
