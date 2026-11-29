"""Owner conversations and the local memory provider share one SQLite database."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
import tempfile
import uuid
from contextlib import closing, contextmanager, nullcontext
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta
from pathlib import Path

from filelock import FileLock

import config
from memory.models import MemoryType
from memory.repository import MemoryRepository
from .input_origin import active_input_kind, input_label

GROUP_TYPES = {
    "profile": "FACT", "semantic": "FACT", "episodic": "EVENT", "working": "TEMPORARY",
    "preference": "PREFERENCE", "procedural": "ROUTINE", "project": "PROJECT", "fiction": "FACT",
    "persona": "PERSON", "temporal": "TEMPORARY",
}
active_request = ContextVar("agata_request", default=None)


def memory_category(group, kind):
    if group == "profile":
        return {"EVENT": "episodic", "PREFERENCE": "preference", "ROUTINE": "procedural",
                "PROJECT": "project", "PERSON": "persona", "TEMPORARY": "working"}.get(kind, "semantic")
    return group


def now():
    return datetime.now(UTC).isoformat()


def home():
    return (
        Path(os.environ.get("AGATA_HOME", Path.home() / ".agata-telegram"))
        .expanduser()
        .resolve()
    )


def digest(value):
    return hashlib.sha256(" ".join(value.casefold().split()).encode()).hexdigest()


def snapshot(source, dest):
    with (
        closing(
            sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)
        ) as src,
        closing(sqlite3.connect(dest)) as dst,
    ):
        src.backup(dst)
        if dst.execute("pragma integrity_check").fetchone()[0] != "ok":
            raise ValueError("Проверка SQLite не пройдена")


def merge_desktop_memory(source, root, *, source_key="desktop"):
    """Merge a legacy desktop data directory into an existing shared owner store."""
    from .memory_merge import merge

    return merge(Path(source), Path(root), source_key)


def migrate(source, root):
    """Immutable backup precedes all conversion. Only install into a fresh destination."""
    source, root = Path(source), Path(root)
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    with FileLock(str(root / "memory-init.lock")):
        if (root / "agata.db").exists():
            raise ValueError("Целевая память уже существует. Используй новую папку.")
        backup = root / "backups" / ("legacy-" + uuid.uuid4().hex)
        backup.mkdir(parents=True, mode=0o700)
        snapshot(source / "agata.db", backup / "agata.db")
        working = backup / "working_memory.md"
        if (source / working.name).exists():
            shutil.copy2(source / working.name, working)
        with tempfile.TemporaryDirectory(dir=root) as temp:
            stage = Path(temp)
            snapshot(backup / "agata.db", stage / "agata.db")
            state = State(stage)
            if working.exists():
                for line in working.read_text(encoding="utf-8-sig").splitlines():
                    fact = line.strip().lstrip("-* ").strip()
                    if fact and not fact.startswith(("#", "(")):
                        state.save(fact, "working", "working_memory.md", None)
            snapshot(stage / "agata.db", stage / "install.db")
            (stage / "install.db").replace(root / "agata.db")
    return backup


class State:
    def __init__(self, root):
        from .embeddings import LocalEmbeddings

        self.embeddings = LocalEmbeddings()
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.path = self.root / "agata.db"
        self.repository = MemoryRepository(self.path)
        with self.db() as db:
            db.executescript("""
            BEGIN IMMEDIATE;
            CREATE TABLE IF NOT EXISTS telegram_imports(key TEXT PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS telegram_tombstones(hash TEXT PRIMARY KEY);
            CREATE INDEX IF NOT EXISTS tg_missing_embedding ON memories(id)
                WHERE status='ACTIVE' AND embedding IS NULL;
            CREATE TABLE IF NOT EXISTS telegram_settings(key TEXT PRIMARY KEY,value TEXT);
            CREATE TABLE IF NOT EXISTS desktop_voice_replies(
                request_id INTEGER PRIMARY KEY, text TEXT NOT NULL, expires_at INTEGER NOT NULL
            );
            DELETE FROM desktop_voice_replies WHERE expires_at <= CAST(strftime('%s','now') AS INTEGER);
            CREATE TABLE IF NOT EXISTS tool_health(
                name TEXT PRIMARY KEY, outcome TEXT NOT NULL, checked_at TEXT NOT NULL, last_success TEXT
            );
            CREATE TABLE IF NOT EXISTS tool_events(
                seq INTEGER PRIMARY KEY, request_id INTEGER, name TEXT NOT NULL, outcome TEXT NOT NULL,
                checked_at TEXT NOT NULL, elapsed_ms INTEGER
            );
            CREATE TABLE IF NOT EXISTS telegram_turns(id INTEGER PRIMARY KEY, question TEXT, answer TEXT);
            CREATE TABLE IF NOT EXISTS telegram_images(id TEXT PRIMARY KEY,message INTEGER, caption TEXT, url TEXT);
            CREATE TABLE IF NOT EXISTS telegram_transcripts(id TEXT PRIMARY KEY,message INTEGER, raw TEXT, normalized TEXT,language TEXT);
            CREATE TABLE IF NOT EXISTS telegram_replies(id INTEGER PRIMARY KEY, origin INTEGER);
            CREATE TABLE IF NOT EXISTS telegram_visual_context(message INTEGER PRIMARY KEY, attachments TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS owner_turns(
                sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                message_id INTEGER NOT NULL UNIQUE,
                surface TEXT NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                recorded_at TEXT,
                input_kind TEXT
            );
            CREATE TABLE IF NOT EXISTS owner_desktop_counter(
                singleton INTEGER PRIMARY KEY CHECK(singleton=1),
                last_id INTEGER NOT NULL CHECK(last_id<=0)
            );
            CREATE TABLE IF NOT EXISTS answer_memory_refs(
                message INTEGER NOT NULL, position INTEGER NOT NULL, memory INTEGER NOT NULL,
                version TEXT NOT NULL, PRIMARY KEY(message,position), UNIQUE(message,memory)
            );
            CREATE TRIGGER IF NOT EXISTS clear_answer_memory_refs AFTER DELETE ON owner_turns BEGIN
                DELETE FROM answer_memory_refs WHERE message=OLD.message_id;
            END;
            CREATE TRIGGER IF NOT EXISTS replace_answer_memory_refs AFTER UPDATE OF answer ON owner_turns
            WHEN NEW.answer<>OLD.answer BEGIN
                DELETE FROM answer_memory_refs WHERE message=OLD.message_id;
            END;
            CREATE TABLE IF NOT EXISTS memory_extraction_queue(
                sequence INTEGER PRIMARY KEY, evidence_hash TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
                next_attempt REAL NOT NULL DEFAULT 0
            );
            INSERT INTO owner_turns(message_id, surface, question, answer)
                SELECT id, CASE WHEN id < 0 THEN 'desktop' ELSE 'telegram' END, question, answer
                FROM telegram_turns WHERE id NOT IN (SELECT message_id FROM owner_turns) ORDER BY id;
            INSERT OR IGNORE INTO owner_desktop_counter VALUES(
                1, min(0,coalesce((SELECT min(message_id) FROM owner_turns),0))
            );
            -- A Telegram worker already running during the upgrade can still use its previous table.
            CREATE TRIGGER IF NOT EXISTS owner_turn_from_telegram AFTER INSERT ON telegram_turns BEGIN
                INSERT INTO owner_turns(message_id, surface, question, answer, recorded_at)
                VALUES(NEW.id, CASE WHEN NEW.id < 0 THEN 'desktop' ELSE 'telegram' END,
                       NEW.question, NEW.answer, strftime('%Y-%m-%dT%H:%M:%fZ','now'))
                ON CONFLICT(message_id) DO UPDATE SET question=excluded.question, answer=excluded.answer;
                UPDATE owner_desktop_counter SET last_id=NEW.id WHERE NEW.id < last_id;
            END;
            CREATE TRIGGER IF NOT EXISTS owner_clear_from_telegram AFTER DELETE ON telegram_turns
            WHEN NOT EXISTS (SELECT 1 FROM telegram_turns) BEGIN
                DELETE FROM owner_turns;
            END;
            """)
            # The schema check and upgrade share the BEGIN IMMEDIATE above.
            if not any(col["name"] == "input_kind" for col in db.execute("PRAGMA table_info(owner_turns)")):
                db.execute("ALTER TABLE owner_turns ADD COLUMN input_kind TEXT")

    @contextmanager
    def db(self):
        with closing(sqlite3.connect(self.path, timeout=15)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA secure_delete=ON")
            with db:
                yield db

    def setting(self, key, default=None):
        with self.db() as db:
            row = db.execute(
                "select value from telegram_settings where key=?", (key,)
            ).fetchone()
            return row[0] if row else default

    def configure(self, key, value):
        with self.db() as db:
            db.execute(
                "insert or replace into telegram_settings values(?,?)", (key, value)
            )

    def observe_tool(self, name, outcome, elapsed_ms=None):
        instant = now()
        with self.db() as db:
            db.execute("insert into tool_events(request_id,name,outcome,checked_at,elapsed_ms) values(?,?,?,?,?)",
                       (active_request.get(), name, outcome, instant, elapsed_ms))
            db.execute("delete from tool_events where seq <= (select max(seq)-500 from tool_events)")
            db.execute("""INSERT INTO tool_health VALUES(?,?,?,?)
                          ON CONFLICT(name) DO UPDATE SET outcome=excluded.outcome,
                          checked_at=excluded.checked_at,
                          last_success=coalesce(excluded.last_success,tool_health.last_success)""",
                       (name, outcome, instant, instant if outcome in {"success", "ok", "empty"} else None))

    def tool_health(self):
        with self.db() as db:
            return {r["name"]: dict(r) for r in db.execute("select * from tool_health")}

    def _insert(self, db, text, group, origin, as_of, supersedes=None, *, kind=None, metadata=None, expires_at=None):
        if (
            group not in GROUP_TYPES
            or not 0 < len(text.strip()) <= 5000
        ):
            raise ValueError("Неверный раздел или размер записи")
        text = text.strip()
        kind = MemoryType(kind or GROUP_TYPES[group])
        explicit = origin in {"telegram", "desktop"}
        meta = {**(metadata or {}), "group": group, "origin": origin, "as_of": as_of}
        if explicit:
            meta.pop("episode_ids", None)
            meta.pop("extraction", None)
        if group == "project" and not meta.get("project") and (label := re.match(r"^([\w-]{1,64}):\s+\S", text)):
            meta["project"] = label[1]
        if group == "temporal" and expires_at is None:
            expires_at = (datetime.now(UTC) + timedelta(days=config.MEMORY_TEMPORARY_TTL_DAYS)).isoformat()
        for existing in self.repository.exact_matches(text, conn=db):
            if (kind == existing.memory_type and memory_category(existing.metadata.get("group", "profile"), kind)
                    == memory_category(group, kind) and existing.metadata.get("project") in (None, meta.get("project"))):
                if explicit and existing.source != "USER_EXPLICIT":
                    confirmed = {**existing.metadata, **meta}
                    confirmed.pop("episode_ids", None)
                    confirmed.pop("extraction", None)
                    db.execute("""UPDATE memories SET source='USER_EXPLICIT',confidence=max(confidence,.98),
                                  importance=max(importance,.95),metadata=?,expires_at=?,updated_at=? WHERE id=?""",
                               (json.dumps(confirmed, ensure_ascii=False), expires_at, now(), existing.id))
                return existing.id
        cur = db.execute(
            """insert into memories(content,memory_type,importance,confidence,status,source,
                created_at,updated_at,supersedes_id,metadata,expires_at) values(?,?,?,?,'ACTIVE',?,?,?,?,?,?)""",
            (
                text,
                kind,
                .95 if explicit else .7,
                .98 if explicit else .9,
                "USER_EXPLICIT" if explicit else "IMPORT",
                now(),
                now(),
                supersedes,
                json.dumps(meta, ensure_ascii=False),
                expires_at,
            ),
        )
        return cur.lastrowid

    def save(self, text, group="profile", origin="telegram", as_of=None, *, kind=None, metadata=None, expires_at=None):
        with self.db() as db:
            db.execute("begin immediate")
            return self._insert(db, text, group, origin, as_of, kind=kind, metadata=metadata, expires_at=expires_at)

    def select_preference(self, selected, choices):
        """Replace an explicit, enumerated preference without erasing unrelated turns."""
        if selected not in choices:
            raise ValueError("Неизвестный вариант предпочтения")
        with self.db() as db:
            db.execute("begin immediate")
            marks = ",".join("?" for _ in choices)
            previous = db.execute(
                f"""SELECT id FROM memories WHERE status='ACTIVE' AND memory_type=?
                    AND content IN ({marks}) AND content<>? ORDER BY id DESC""",
                (GROUP_TYPES["preference"], *choices, selected),
            ).fetchall()
            db.executemany("UPDATE memories SET status='SUPERSEDED', embedding=NULL, updated_at=? WHERE id=?",
                           [(now(), row["id"]) for row in previous])
            return self._insert(db, selected, "preference", "telegram", now(), previous[0]["id"] if previous else None)

    def seed(self, seedfile):
        seed = json.loads(Path(seedfile).read_text(encoding="utf-8-sig"))
        added = 0
        with self.db() as db:
            db.execute("begin immediate")
            for item in seed["records"]:
                key = "seed:" + seed["id"] + ":" + item["id"]
                if not db.execute(
                    "insert or ignore into telegram_imports values(?)", (key,)
                ).rowcount:
                    continue
                if db.execute(
                    "select 1 from telegram_tombstones where hash=?",
                    (digest(item["text"]),),
                ).fetchone():
                    continue
                self._insert(
                    db,
                    item["text"],
                    item["group"],
                    "user-provided/" + seed["id"],
                    seed["as_of"],
                )
                added += 1
        return added

    async def recall(self, query):
        return await self.embeddings.recall(self, query)

    def records(self, query="", fiction=False, ids=None):
        ranked_ids = None
        if query.strip():
            ranked_ids = self.repository.lexical_ids(query, 100, fiction=fiction)
            if ids is not None:
                allowed = set(ids)
                ranked_ids = [ident for ident in ranked_ids if ident in allowed]
            ids = ranked_ids
        if ids is not None and not ids:
            return []
        with self.db() as db:
            rows = db.execute(
                """select id,content,metadata,source,created_at,updated_at,supersedes_id,memory_type
                                from memories where status='ACTIVE' and (expires_at is null or julianday(expires_at)>julianday('now'))
                                """
                + (
                    " and id in (" + ",".join("?" for _ in ids) + ")"
                    if ids is not None
                    else ""
                )
                + " order by id desc",
                ids or (),
            ).fetchall()
        results = []
        for row in rows:
            entry = dict(row)
            meta = json.loads(entry.pop("metadata"))
            entry.update(
                group=meta.get(
                    "group",
                    "project" if entry["memory_type"] == "PROJECT" else "profile",
                ),
                as_of=meta.get("as_of"),
                origin=meta.get("origin", entry["source"]),
            )
            if entry["group"] == "fiction" and not fiction:
                continue
            entry["category"] = memory_category(entry["group"], entry["memory_type"])
            results.append(entry)
        if ranked_ids is not None:
            positions = {ident: pos for pos, ident in enumerate(ranked_ids)}
            results.sort(key=lambda row: positions[row["id"]])
        return results

    def change(self, ident, text=None, *, origin="telegram", expected_updated_at=None):
        with self.db() as db:
            db.execute("begin immediate")
            rows = {
                r["id"]: r
                for r in db.execute(
                    "select id,content,metadata,source,memory_type,supersedes_id,status,updated_at,expires_at from memories"
                )
            }
            if ident not in rows or rows[ident]["status"] != "ACTIVE":
                return None
            previous = rows[ident]
            if expected_updated_at and previous["updated_at"] != expected_updated_at:
                return None
            metadata = json.loads(previous["metadata"])
            group = metadata.get("group", "project" if previous["memory_type"] == "PROJECT" else "profile")
            self._redact(db, rows, {ident})
            self._clear(db)
            return (
                self._insert(db, text, group, origin, now(), ident, kind=previous["memory_type"],
                             metadata=metadata, expires_at=previous["expires_at"] if previous["source"] != "CONSOLIDATION" else None)
                if text
                else ident
            )

    def _redact(self, db, rows, ids):
        # Remove the entire version chain, derived summaries and legacy duplicate text.
        while True:
            size = len(ids)
            hashes = {digest(rows[i]["content"]) for i in ids if rows[i]["content"]}
            for i, row in rows.items():
                meta = json.loads(row["metadata"])
                if (
                    row["supersedes_id"] in ids
                    or (row["content"] and digest(row["content"]) in hashes)
                    or ids.intersection(meta.get("episode_ids", []))
                ):
                    ids.add(i)
                if i in ids and row["supersedes_id"] in rows:
                    ids.add(row["supersedes_id"])
            if len(ids) == size:
                break
        has_diary = db.execute("select 1 from sqlite_master where name='diary'").fetchone()
        for i in ids:
            if rows[i]["content"]:
                db.execute("insert or ignore into telegram_tombstones values(?)", (digest(rows[i]["content"]),))
            if has_diary and i < 0:
                db.execute("delete from diary where id=?", (-i,))
            # Keep a content-free revision ID for provenance and to block legacy re-import.
            db.execute(
                """update memories set content='',metadata='{}',embedding=null,status='SUPERSEDED',
                   updated_at=? where id=?""", (now(), i)
            )

    def _clear(self, db):
        for table in (
            "telegram_turns",
            "owner_turns",
            "telegram_transcripts",
            "telegram_images",
            "telegram_replies",
            "telegram_visual_context",
            "desktop_voice_replies",
            "memory_extraction_queue",
        ):
            db.execute("delete from " + table)
        db.execute("""delete from telegram_settings where key in
                      ('lifeos_context','last_public_search','last_camera_request','pending_forget',
                       'current_project','pending_project_checkpoint','last_owner_reply_id','pending_image_request',
                       'lifeos_task_edits','last_load_assessment')""")

    def clear(self):
        with self.db() as db:
            self._clear(db)

    def history(self, *, include_input=False):
        with self.db() as db:
            pairs = db.execute(
                "select question,answer,surface,input_kind from owner_turns order by sequence desc limit 10"
            ).fetchall()
        turns = []
        used = 0
        for row in pairs:
            question = row["question"][:8000]
            answer = row["answer"][:8000]
            if include_input:
                label = input_label(row["surface"], row["input_kind"])
                question = f"[{label}]\n{question}"[:8000]
                used += len(question) + len(answer)
                if used > 24_000:
                    break
            turns.append(({"role": "user", "content": question}, {"role": "assistant", "content": answer}))
        return [message for turn in reversed(turns) for message in turn]

    def recent_owner_questions(self, through=None):
        with self.db() as db:
            # An unknown reply ID supplies no evidence about the topic.
            return db.execute(
                """select t.question, coalesce(v.attachments, '[]') != '[]' as has_images
                   from owner_turns t left join telegram_visual_context v on v.message=t.message_id
                   where ? is null or t.sequence <= (select sequence from owner_turns where message_id=?)
                   order by t.sequence desc limit 10""",
                (through, through),
            ).fetchall()

    def referenced_turn(self, ident, outgoing):
        with self.db() as db:
            row = db.execute(
                "select question,answer from owner_turns where message_id=?", (ident,)
            ).fetchone()
        if not row:
            return None
        return row["answer" if outgoing else "question"][:8000]

    def reserve_desktop_id(self):
        """Negative desktop IDs are never reused, even after clearing the conversation."""
        with self.db() as db:
            return db.execute(
                "update owner_desktop_counter set last_id=last_id-1 where singleton=1 returning last_id"
            ).fetchone()[0]

    def turn(self, ident, question, answer, attachments=(), *, extract_later=False, memory_refs=(),
             connection=None, input_kind=None):
        with self.db() if connection is None else nullcontext(connection) as db:
            db.execute(
                "insert or replace into telegram_turns values(?,?,?)",
                (ident, question, answer),
            )
            db.execute(
                "delete from telegram_turns where id not in (select message_id from owner_turns order by sequence desc limit 20)"
            )
            kind = active_input_kind.get() if input_kind is None else input_kind
            sequence = db.execute(
                """UPDATE owner_turns SET input_kind=coalesce(?,input_kind)
                   WHERE message_id=? RETURNING sequence""", (kind, ident),
            ).fetchone()[0]
            db.execute("DELETE FROM answer_memory_refs WHERE message=?", (ident,))
            db.executemany("INSERT INTO answer_memory_refs VALUES(?,?,?,?)",
                           [(ident, i, mid, version) for i, (mid, version) in enumerate(memory_refs)])
            db.execute("INSERT OR REPLACE INTO telegram_settings VALUES('last_owner_reply_id',?)", (str(ident),))
            db.execute("DELETE FROM memory_extraction_queue WHERE sequence=?", (sequence,))
            if extract_later:
                db.execute("INSERT INTO memory_extraction_queue(sequence,evidence_hash) VALUES(?,?)",
                           (sequence, digest(question)))
            if attachments:
                db.execute(
                    "insert or replace into telegram_visual_context values(?,?)",
                    (ident, json.dumps(list(attachments))),
                )
            else:
                db.execute("delete from telegram_visual_context where message=?", (ident,))

    def image(self, ident, message, caption, url):
        with self.db() as db:
            db.execute(
                "insert or replace into telegram_images values(?,?,?,?)",
                (ident, message, caption, url),
            )
            db.execute(
                "delete from telegram_images where rowid not in (select rowid from telegram_images order by rowid desc limit 12)"
            )

    def images(self, reply=None, origin=False):
        with self.db() as db:
            if reply:
                rows = db.execute(
                    "select * from telegram_images where message=? order by rowid",
                    (reply,),
                ).fetchall()
                if origin or not rows:
                    turn = db.execute(
                        "select attachments from telegram_visual_context where message=?",
                        (reply,),
                    ).fetchone()
                    if turn:
                        keys = json.loads(turn[0])
                        rows = [
                            row
                            for k in keys
                            if (
                                row := db.execute(
                                    "select * from telegram_images where id=?", (k,)
                                ).fetchone()
                            )
                        ]
            else:
                rows = db.execute(
                    "select id,message,caption,url from (select rowid as arrival,* from telegram_images order by rowid desc limit 10) order by arrival"
                ).fetchall()
        return [dict(r) for r in rows]

    def transcript(self, ident, msg, r):
        with self.db() as db:
            db.execute(
                "insert or replace into telegram_transcripts values(?,?,?,?,?)",
                (ident, msg, r["raw_text"], r["text"], r.get("language")),
            )
