"""Private local event journal and transactional rule storage (never opened by shared RAG)."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import tempfile
import time
from contextlib import closing, contextmanager, nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from filelock import FileLock


@dataclass(frozen=True, slots=True)
class Event:
    id: str
    type: str
    source: str
    at: float
    confidence: float
    description: str
    data: dict


class Store:
    def __init__(self, root: Path, *, clock=time.time, read_only=False):
        self.root = Path(root)
        self.clock = clock
        self.path = self.root / "ambient.sqlite3"
        self.read_only = read_only
        if read_only:
            if not self.path.is_file():
                raise FileNotFoundError("ambient_journal_missing")
        else:
            self.root.mkdir(parents=True, mode=0o700, exist_ok=True)
        with nullcontext() if read_only else FileLock(str(self.root / "init.lock")):
            key = self._load_key()
            self.cipher = AESGCM(key)
            self.index_key = hmac.digest(key, b"ambient private index v1", "sha256")
            with self.db() as db:
                if read_only:
                    # A read-only client cannot upgrade a partially initialized journal.
                    try:
                        db.execute("SELECT id, at, body FROM events LIMIT 0")
                        db.execute("SELECT id, owner, body FROM rules LIMIT 0")
                    except sqlite3.DatabaseError as exc:
                        raise ValueError("ambient_journal_schema_unavailable") from exc
                    return
                db.executescript("""
                    CREATE TABLE IF NOT EXISTS events(
                        id TEXT PRIMARY KEY, at REAL NOT NULL, body BLOB NOT NULL);
                    CREATE INDEX IF NOT EXISTS events_time ON events(at);
                    CREATE TABLE IF NOT EXISTS streams(
                        token TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, at REAL NOT NULL);
                    CREATE TABLE IF NOT EXISTS local_state(
                        key TEXT PRIMARY KEY, body BLOB NOT NULL);
                    CREATE TABLE IF NOT EXISTS rules(
                        id TEXT PRIMARY KEY, owner TEXT NOT NULL, body BLOB NOT NULL);
                    CREATE INDEX IF NOT EXISTS rules_owner ON rules(owner);
                    CREATE TABLE IF NOT EXISTS receipts(
                        token TEXT PRIMARY KEY, at REAL NOT NULL, ok INTEGER);
                """)
                if "ok" not in {
                    r[1] for r in db.execute("PRAGMA table_info(receipts)")
                }:
                    db.execute("ALTER TABLE receipts ADD COLUMN ok INTEGER")
            if os.name != "nt":
                self.path.chmod(0o600)

    def _load_key(self):
        path = self.root / "ambient.key"
        if not path.exists():
            if self.read_only or self.path.exists():
                raise RuntimeError("ambient_key_missing")
            key = secrets.token_bytes(32)
            encoded = key
            if os.name == "nt":
                from telegram_agata.auth import _dpapi

                encoded = _dpapi(key, True)
            fd, name = tempfile.mkstemp(dir=self.root)
            try:
                with os.fdopen(fd, "wb") as out:
                    out.write(encoded)
                    out.flush()
                    os.fsync(out.fileno())
                os.replace(name, path)
            finally:
                Path(name).unlink(missing_ok=True)
            return key
        if os.name == "nt":
            from telegram_agata.auth import _dpapi

            return _dpapi(path.read_bytes(), False)
        if path.stat().st_mode & 0o077:
            raise PermissionError("ambient_key_requires_mode_0600")
        return path.read_bytes()

    @contextmanager
    def db(self, *, write=False):
        if self.read_only and write:
            raise PermissionError("ambient_journal_read_only")
        target = (
            self.path.resolve().as_uri() + "?mode=ro" if self.read_only else self.path
        )
        with closing(sqlite3.connect(target, uri=self.read_only, timeout=8)) as db:
            if not self.read_only:
                db.execute("PRAGMA secure_delete=ON")
            if write:
                db.execute("BEGIN IMMEDIATE")
            with db:
                yield db

    def token(self, text):
        return hmac.new(self.index_key, text.encode(), hashlib.sha256).hexdigest()

    def seal(self, value: Any, context: str):
        raw = json.dumps(
            value, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode()
        nonce = secrets.token_bytes(12)
        return nonce + self.cipher.encrypt(nonce, raw, context.encode())

    def read(self, value: bytes, context: str):
        return json.loads(self.cipher.decrypt(value[:12], value[12:], context.encode()))

    def get(self, key, default=None):
        with self.db() as db:
            row = db.execute(
                "SELECT body FROM local_state WHERE key=?", (self.token(key),)
            ).fetchone()
        return self.read(row[0], "state:" + key) if row else default

    def set(self, key, value):
        with self.db(write=True) as db:
            db.execute(
                "INSERT OR REPLACE INTO local_state VALUES (?,?)",
                (self.token(key), self.seal(value, "state:" + key)),
            )

    def append(self, event: Event, stream: str, fingerprint: str, window: float):
        token, signature = self.token(stream), self.token(fingerprint)
        with self.db(write=True) as db:
            last = db.execute(
                "SELECT fingerprint,at FROM streams WHERE token=?", (token,)
            ).fetchone()
            if last and (
                event.at < last[1]
                or (last[0] == signature and event.at - last[1] < window)
            ):
                return False
            inserted = db.execute(
                "INSERT OR IGNORE INTO events VALUES (?,?,?)",
                (event.id, event.at, self.seal(asdict(event), "event:" + event.id)),
            )
            if not inserted.rowcount:
                return False
            db.execute(
                "INSERT OR REPLACE INTO streams VALUES (?,?,?)",
                (token, signature, event.at),
            )
        return True

    def events(self, since=0, limit=100):
        return self.events_between(since, float("inf"), limit)

    def events_between(self, since, until, limit=100):
        limit = min(10000, max(0, int(limit)))
        with self.db() as db:
            rows = db.execute(
                "SELECT id,body FROM events WHERE at BETWEEN ? AND ? ORDER BY at DESC,rowid DESC LIMIT ?",
                (since, until, limit),
            ).fetchall()
        return [
            Event(**self.read(body, "event:" + ident)) for ident, body in reversed(rows)
        ]

    def prune(self, days=7):
        if not 1 <= days <= 365:
            raise ValueError("retention_days_out_of_range")
        cutoff = self.clock() - days * 86400
        with self.db(write=True) as db:
            db.execute("DELETE FROM events WHERE at < ?", (cutoff,))
            db.execute("DELETE FROM streams WHERE at < ?", (cutoff,))
            db.execute("DELETE FROM receipts WHERE at < ?", (cutoff,))

    def receipt(self, key, db):
        return bool(
            db.execute(
                "INSERT OR IGNORE INTO receipts(token,at) VALUES (?,?)",
                (self.token(key), self.clock()),
            ).rowcount
        )

    def finish_receipt(self, key, ok):
        with self.db(write=True) as db:
            db.execute(
                "UPDATE receipts SET ok=? WHERE token=?", (int(ok), self.token(key))
            )

    def receipt_ok(self, key, db):
        row = db.execute(
            "SELECT ok FROM receipts WHERE token=?", (self.token(key),)
        ).fetchone()
        return bool(row and row[0])

    def rule(self, db, owner, ident):
        row = db.execute(
            "SELECT body FROM rules WHERE id=? AND owner=?", (ident, self.token(owner))
        ).fetchone()
        if not row:
            raise KeyError(ident)
        return self.read(row[0], "rule:" + ident)

    def write_rule(self, db, rule):
        db.execute(
            "INSERT OR REPLACE INTO rules VALUES (?,?,?)",
            (
                rule["id"],
                self.token(rule["owner"]),
                self.seal(rule, "rule:" + rule["id"]),
            ),
        )

    def rules(self, db, owner):
        rows = db.execute(
            "SELECT id, body FROM rules WHERE owner=? ORDER BY rowid",
            (self.token(owner),),
        ).fetchall()
        return [self.read(body, "rule:" + ident) for ident, body in rows]
