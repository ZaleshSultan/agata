"""SQLite persistence and migration for Memory v2."""

import hashlib
import json
import sqlite3
from collections.abc import Iterable
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np

import config
from memory import search_index
from memory.models import Memory, MemorySource, MemoryStatus, MemoryType


def user_timezone():
    """Configured timezone with a Windows-safe fallback when tzdata is absent."""
    try:
        return ZoneInfo(config.USER_TIMEZONE)
    except (ZoneInfoNotFoundError, ValueError):
        # Kazakhstan uses UTC+05:00.  This keeps all new timestamps aware even
        # in Python environments without the IANA timezone database.
        return timezone(timedelta(hours=5), config.USER_TIMEZONE)


def _now() -> str:
    return datetime.now(user_timezone()).isoformat()


def _pack(embedding: list[float] | None) -> bytes | None:
    return (
        None if embedding is None else np.asarray(embedding, dtype=np.float32).tobytes()
    )


def _unpack(blob: bytes | None) -> list[float] | None:
    return (
        None
        if not blob or len(blob) % 4
        else np.frombuffer(blob, dtype=np.float32).tolist()
    )


def content_digest(text: str) -> str:
    return hashlib.sha256(" ".join(text.casefold().split()).encode()).hexdigest()


class MemoryRepository:
    def __init__(self, db_path=None) -> None:
        self.db_path = db_path or config.DB_PATH
        self._current = ContextVar("native_memory_transaction", default=None)
        self.initialize()

    def _connect(self) -> sqlite3.Connection:
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA secure_delete=ON")
        return conn

    @contextmanager
    def _connection(self):
        existing = self._current.get()
        if existing is not None:
            yield existing
            return
        conn = self._connect()
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    @contextmanager
    def transaction(self):
        """One write lock for deduplication, correction chains and consolidation."""
        if self._current.get() is not None:
            yield self._current.get()
            return
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            token = self._current.set(conn)
            try:
                yield conn
            finally:
                self._current.reset(token)

    def initialize(self) -> None:
        with self._connection() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    content TEXT NOT NULL,
                    memory_type TEXT NOT NULL,
                    importance REAL NOT NULL,
                    confidence REAL NOT NULL,
                    status TEXT NOT NULL,
                    source TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    last_recalled_at TEXT,
                    expires_at TEXT,
                    consolidated_at TEXT,
                    supersedes_id INTEGER,
                    embedding BLOB,
                    metadata TEXT NOT NULL DEFAULT '{}',
                    FOREIGN KEY(supersedes_id) REFERENCES memories(id)
                )
            """)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_status ON memories(status)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_created ON memories(created_at)"
            )
            self._migrate_diary(conn)
            search_index.install(conn)

    def _migrate_diary(self, conn: sqlite3.Connection) -> None:
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='diary'"
        ).fetchone()
        if not exists:
            return
        cols = {row[1] for row in conn.execute("PRAGMA table_info(diary)")}
        required = {"id", "text", "embedding", "created_at", "tags", "consolidated"}
        if not required.issubset(cols):
            return
        trigger = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name='memory_v3_diary_insert'"
        ).fetchone()
        index = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name='memory_v3_insert'"
        ).fetchone()
        if trigger and index:
            return
        # Stable negative IDs survive replay and cannot displace a redacted
        # tombstone. Subsequent legacy inserts update the index transactionally.
        insert = """INSERT OR IGNORE INTO memories
              (id,content,memory_type,importance,confidence,status,source,
               created_at,updated_at,consolidated_at,embedding,metadata)
              SELECT -d.id,d.text,'EVENT',.5,.7,'ACTIVE','IMPORT',
                COALESCE(d.created_at,datetime('now')),COALESCE(d.created_at,datetime('now')),
                CASE WHEN d.consolidated THEN d.created_at END,d.embedding,
                json_object('legacy_diary_id',d.id,'tags',COALESCE(d.tags,'')) FROM diary d"""
        conn.execute(insert)
        conn.execute(f"""CREATE TRIGGER IF NOT EXISTS memory_v3_diary_insert AFTER INSERT ON diary BEGIN
                        {insert} WHERE d.id=NEW.id; END""")
        conn.execute("""CREATE TRIGGER IF NOT EXISTS memory_v3_diary_consolidated AFTER UPDATE OF consolidated ON diary
                        WHEN NEW.consolidated AND NOT OLD.consolidated BEGIN
                        UPDATE memories SET consolidated_at=COALESCE(consolidated_at,datetime('now'))
                        WHERE id=-NEW.id AND status='ACTIVE'; END""")

    @staticmethod
    def _row(row: sqlite3.Row) -> Memory:
        return Memory(
            id=row["id"],
            content=row["content"],
            memory_type=MemoryType(row["memory_type"]),
            importance=row["importance"],
            confidence=row["confidence"],
            status=MemoryStatus(row["status"]),
            source=MemorySource(row["source"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            last_recalled_at=row["last_recalled_at"],
            expires_at=row["expires_at"],
            consolidated_at=row["consolidated_at"],
            supersedes_id=row["supersedes_id"],
            embedding=_unpack(row["embedding"]),
            metadata=json.loads(row["metadata"] or "{}"),
        )

    def create(self, memory: Memory) -> Memory:
        now = _now()
        with self._connection() as conn:
            cursor = conn.execute(
                """INSERT INTO memories
                (content,memory_type,importance,confidence,status,source,created_at,updated_at,
                 last_recalled_at,expires_at,consolidated_at,supersedes_id,embedding,metadata)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    memory.content,
                    memory.memory_type.value,
                    memory.importance,
                    memory.confidence,
                    memory.status.value,
                    memory.source.value,
                    memory.created_at or now,
                    memory.updated_at or now,
                    memory.last_recalled_at,
                    memory.expires_at,
                    memory.consolidated_at,
                    memory.supersedes_id,
                    _pack(memory.embedding),
                    json.dumps(memory.metadata, ensure_ascii=False),
                ),
            )
            memory.id = cursor.lastrowid
            if memory.status is MemoryStatus.ACTIVE and memory.embedding is not None:
                search_index.index_vector(conn, memory.id, memory.embedding)
            memory.created_at = memory.created_at or now
            memory.updated_at = memory.updated_at or now
        return memory

    def get(self, memory_id: int) -> Memory | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM memories WHERE id = ?", (memory_id,)
            ).fetchone()
        return self._row(row) if row else None

    def list_active(self) -> list[Memory]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM memories m WHERE " + search_index.ACTIVE,
            ).fetchall()
        return [self._row(row) for row in rows]

    def lexical_ids(self, query, limit=64, *, fiction=False):
        with self._connection() as conn:
            return search_index.lexical_ids(conn, query, limit, fiction)

    def by_ids(self, ids, *, fiction=False):
        if not ids:
            return []
        params = ",".join("?" for _ in ids)
        scope = search_index.ACTIVE
        if not fiction:
            scope += " AND " + search_index.NONFICTION
        with self._connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM memories m WHERE m.id IN ({params}) AND {scope}",
                tuple(ids),
            )
            memories = {r["id"]: self._row(r) for r in rows}
        return [memories[i] for i in ids if i in memories]

    def vector_candidates(
        self, embedding, limit=64, *, fiction=False, legacy_only=False
    ):
        if embedding is None:
            return []
        with self.transaction() as conn:
            search_index.index_pending(conn, 64)
            ids = search_index.vector_ids(conn, embedding, limit, fiction, legacy_only)
            return self.by_ids(ids, fiction=fiction)

    def exact_matches(self, text, *, conn=None):
        if conn is None:
            with self._connection() as db:
                return self.exact_matches(text, conn=db)
        scope = search_index.ACTIVE
        found = conn.execute(
            f"SELECT * FROM memories m WHERE content=? COLLATE NOCASE AND {scope}",
            (text,),
        ).fetchall()
        # unicode61 covers Unicode case variants and spacing beyond SQLite's
        # ASCII NOCASE. Exact text verification also distinguishes punctuation.
        words = search_index.TOKEN.findall(text)
        if words:
            phrase = '"' + " ".join(words[:32]) + '"'
            variants = conn.execute(
                f"""SELECT m.* FROM memory_v3_fts f JOIN memories m ON m.id=f.rowid
                WHERE memory_v3_fts MATCH ? AND {scope} ORDER BY rank LIMIT 64""",
                (phrase,),
            )
            found = {r["id"]: r for r in [*found, *variants]}.values()
        key = content_digest(text)
        return [self._row(r) for r in found if content_digest(r["content"]) == key]

    def list_by_types(self, types, limit=100):
        if not types or limit <= 0:
            return []
        marks = ",".join("?" for _ in types)
        with self._connection() as conn:
            rows = conn.execute(
                f"""SELECT * FROM memories m WHERE memory_type IN ({marks}) AND
                {search_index.ACTIVE} AND {search_index.NONFICTION} ORDER BY id DESC LIMIT ?""",
                (*types, limit),
            )
            return [self._row(row) for row in rows]

    def unconsolidated(self, cutoff, limit):
        with self._connection() as conn:
            rows = conn.execute(
                f"""SELECT * FROM memories m WHERE memory_type='EVENT' AND
                consolidated_at IS NULL AND julianday(created_at)>=julianday(?) AND
                {search_index.ACTIVE} AND {search_index.NONFICTION}
                ORDER BY julianday(created_at),id LIMIT ?""",
                (cutoff, limit),
            )
            return [self._row(row) for row in rows]

    def retire_expired(self):
        with self._connection() as conn:
            return conn.execute(
                """UPDATE memories SET status='EXPIRED',updated_at=? WHERE status='ACTIVE'
                AND expires_at IS NOT NULL AND julianday(expires_at)<=julianday('now')""",
                (_now(),),
            ).rowcount

    def forgotten(self, text):
        with self._connection() as conn:
            return bool(
                conn.execute(
                    "SELECT 1 FROM telegram_tombstones WHERE hash=?",
                    (content_digest(text),),
                ).fetchone()
            )

    def block_replay(self, text):
        with self._connection() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO telegram_tombstones VALUES(?)",
                (content_digest(text),),
            )

    def blocked_digests(self, hashes):
        if not hashes:
            return set()
        params = ",".join("?" for _ in hashes)
        with self._connection() as conn:
            return {
                row[0]
                for row in conn.execute(
                    f"SELECT hash FROM telegram_tombstones WHERE hash IN ({params})",
                    tuple(hashes),
                )
            }

    def forget(self, ident):
        with self.transaction() as conn:
            row = self.get(ident)
            if row is None or not row.content:
                return
            # Collect the whole closure before erasing a row. A summary or
            # duplicate may have a revision chain of its own.
            related, pending = {}, {ident}
            while pending:
                seed = pending.pop()
                if seed in related:
                    continue
                rows = conn.execute(
                    """WITH RECURSIVE chain(id) AS (
                    VALUES(?) UNION SELECT m.id FROM memories m JOIN chain c ON m.supersedes_id=c.id
                    UNION SELECT m.supersedes_id FROM memories m JOIN chain c ON m.id=c.id WHERE m.supersedes_id IS NOT NULL
                    UNION SELECT l.summary FROM memory_v3_links l JOIN chain c ON l.episode=c.id
                ) SELECT m.id,m.content FROM chain JOIN memories m USING(id)""",
                    (seed,),
                ).fetchall()
                for item in rows:
                    if item["id"] in related:
                        continue
                    related[item["id"]] = item
                    if item["content"]:
                        pending.update(
                            m.id
                            for m in self.exact_matches(item["content"], conn=conn)
                            if m.id not in related
                        )
            legacy = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='diary'"
            ).fetchone()
            for item in related.values():
                if item["content"]:
                    self.block_replay(item["content"])
                if legacy and item["id"] < 0:
                    conn.execute("DELETE FROM diary WHERE id=?", (-item["id"],))
                conn.execute(
                    """UPDATE memories SET content='',embedding=NULL,metadata='{}',status='ARCHIVED',
                                updated_at=? WHERE id=?""",
                    (_now(), item["id"]),
                )

    def update(self, memory: Memory, *, verified_embedding=False) -> Memory:
        if memory.id is None:
            raise ValueError("memory id is required for update")
        memory.updated_at = _now()
        with self._connection() as conn:
            changed = conn.execute(
                """UPDATE memories SET content=?, memory_type=?, importance=?, confidence=?, status=?, source=?,
                updated_at=?, last_recalled_at=?, expires_at=?, consolidated_at=?, supersedes_id=?, embedding=?, metadata=?
                WHERE id=? AND content<>'' AND (status='ACTIVE' OR status=?)""",
                (
                    memory.content,
                    memory.memory_type.value,
                    memory.importance,
                    memory.confidence,
                    memory.status.value,
                    memory.source.value,
                    memory.updated_at,
                    memory.last_recalled_at,
                    memory.expires_at,
                    memory.consolidated_at,
                    memory.supersedes_id,
                    _pack(memory.embedding),
                    json.dumps(memory.metadata, ensure_ascii=False),
                    memory.id,
                    memory.status.value,
                ),
            )
            if not changed.rowcount:
                raise ValueError("memory is missing or has been retired")
            if memory.status is MemoryStatus.ACTIVE and memory.embedding is not None:
                stored = conn.execute(
                    "SELECT embedding FROM memories WHERE id=?", (memory.id,)
                ).fetchone()[0]
                if stored is None and verified_embedding:
                    conn.execute(
                        "UPDATE memories SET embedding=? WHERE id=?",
                        (_pack(memory.embedding), memory.id),
                    )
                elif stored is None:
                    memory.embedding = None
                search_index.index_vector(conn, memory.id, memory.embedding)
        return memory

    def mark_recalled(self, ids: Iterable[int]) -> None:
        values = list(ids)
        if not values:
            return
        with self._connection() as conn:
            conn.executemany(
                "UPDATE memories SET last_recalled_at=? WHERE id=? AND status='ACTIVE'",
                [(_now(), i) for i in values],
            )

    def mark_consolidated(self, ids: Iterable[int]) -> None:
        values = list(ids)
        if values:
            with self._connection() as conn:
                conn.executemany(
                    "UPDATE memories SET consolidated_at=?, updated_at=? WHERE id=?",
                    [(_now(), _now(), i) for i in values],
                )
