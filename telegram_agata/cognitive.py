"""Adapt the common provider to Telegram's owner-scoped edits and embedding settings."""

import asyncio
import logging
import os
import sqlite3
import time
from datetime import UTC, datetime, timedelta

from filelock import FileLock, Timeout

import config
from memory.extraction import EXPLICIT, PERSONAL, eligible
from memory.manager import MemoryManager
from memory.models import MemorySource, MemoryType
from memory.providers import NativeMemoryProvider, build_memory_provider

from .state import GROUP_TYPES, State, digest, home


class TelegramNativeMemoryProvider(NativeMemoryProvider):
    def __init__(self, state):
        self.state = state
        # The Telegram embedder controls model, port, batch size and opt-in.
        # Newly inserted documents are embedded lazily, outside the write lock.
        super().__init__(
            MemoryManager(
                repository=state.repository, embedder=lambda _: None, extractor=False
            )
        )

    def recall(self, query, top_k=None):
        limit = config.MEMORY_RECALL_LIMIT if top_k is None else max(0, top_k)
        if not limit:
            return []
        rows = asyncio.run(self.state.recall(query))[:limit]
        return self.state.repository.by_ids([row["id"] for row in rows])

    search = recall

    def get_working_context(self):
        rows = self.state.repository.list_by_types([MemoryType.TEMPORARY], 20)
        return "\n".join(r.content for r in rows)[
            : config.MEMORY_WORKING_CONTEXT_CHAR_BUDGET
        ]

    def prepare_context(self, user_message):
        facts = "\n".join(
            f"- [{m.memory_type}] {m.content}" for m in self.recall(user_message)
        )
        return {
            "working_memory": self.get_working_context(),
            "relevant_memories": facts[: config.MEMORY_CONTEXT_CHAR_BUDGET],
            "current_datetime": datetime.now(UTC).isoformat(),
        }

    build_context = prepare_context

    def remember(
        self,
        content,
        memory_type=MemoryType.FACT,
        importance=0.5,
        confidence=0.7,
        source=MemorySource.CONVERSATION,
        **kwargs,
    ):
        if source != MemorySource.USER_EXPLICIT:
            return super().remember(
                content, memory_type, importance, confidence, source, **kwargs
            )
        meta = kwargs.get("metadata") or {}
        group = meta.get("group") or next(
            (k for k, t in GROUP_TYPES.items() if t == memory_type), "profile"
        )
        ident = self.state.save(
            content,
            group,
            meta.get("origin", "telegram"),
            meta.get("as_of"),
            kind=memory_type,
            metadata=meta,
            expires_at=kwargs.get("expires_at"),
        )
        return self.state.repository.get(ident)

    def update(self, memory):
        ident = self.state.change(
            memory.id,
            memory.content,
            origin=memory.metadata.get("origin", "telegram"),
            expected_updated_at=memory.updated_at,
        )
        if ident is None:
            raise KeyError(memory.id)
        return self.state.repository.get(ident)

    def forget(self, memory_id):
        if self.state.change(memory_id) is None:
            raise KeyError(memory_id)


def owner_memory(state):
    return build_memory_provider(native=TelegramNativeMemoryProvider(state))


def queue_local_model(text):
    return bool(
        config.MEMORY_LLM_EXTRACTION_ENABLED
        and os.getenv("AGATA_MEMORY_EXTRACT_MODEL")
        and eligible(text)
        and PERSONAL.search(text)
        and not EXPLICIT.match(text)
    )


def extract_pending(state, manager):
    """Only commit suggestions while the exact, still-authorized source is present."""
    with state.db() as db:
        queued = db.execute(
            """SELECT q.sequence,q.evidence_hash,t.question FROM memory_extraction_queue q
            JOIN owner_turns t USING(sequence) WHERE q.next_attempt<=? ORDER BY q.sequence LIMIT 1""",
            (time.time(),),
        ).fetchone()
    if not queued or not os.getenv("AGATA_MEMORY_EXTRACT_MODEL"):
        return False
    if digest(queued["question"]) != queued["evidence_hash"] or not queue_local_model(
        queued["question"]
    ):
        with state.db() as db:
            db.execute(
                "DELETE FROM memory_extraction_queue WHERE sequence=? AND evidence_hash=?",
                (queued["sequence"], queued["evidence_hash"]),
            )
        return True
    candidates = manager.candidates(queued["question"])
    with state.repository.transaction() as db:
        current = db.execute(
            """SELECT t.question FROM memory_extraction_queue q JOIN owner_turns t USING(sequence)
            WHERE q.sequence=? AND q.evidence_hash=?""",
            (queued["sequence"], queued["evidence_hash"]),
        ).fetchone()
        if not current:
            return False
        if digest(current["question"]) != queued["evidence_hash"]:
            db.execute(
                "DELETE FROM memory_extraction_queue WHERE sequence=?",
                (queued["sequence"],),
            )
            return True
        # Rules already ran in the foreground. Replay only grounded model evidence.
        manager.store_candidates(
            [c for c in candidates if c.metadata.get("extraction") == "llm"]
        )
        if manager.extraction_unavailable:
            db.execute(
                """UPDATE memory_extraction_queue SET attempts=attempts+1,
                next_attempt=?+min(3600,60*(attempts+1)) WHERE sequence=?""",
                (time.time(), queued["sequence"]),
            )
        else:
            db.execute(
                "DELETE FROM memory_extraction_queue WHERE sequence=?",
                (queued["sequence"],),
            )
    return True


def consolidate_due(state, provider, *, interval=timedelta(hours=24)):
    # Serializes multiple workers and retries after a crash. The native
    # consolidator also checks source versions atomically before committing.
    try:
        with FileLock(state.root / "memory-sleep.lock", timeout=0):
            now = datetime.now(UTC)
            previous = state.setting("memory_last_sleep")
            if previous and now - datetime.fromisoformat(previous) < interval:
                return
            provider.consolidate()
            state.configure("memory_last_sleep", now.isoformat())
    except Timeout:
        return


async def sleep_worker():
    state = None
    while True:
        # Keep local inference out of the foreground request loop.
        await asyncio.sleep(60)
        try:

            def maintain():
                nonlocal state
                if state is None:
                    state = State(home())
                with FileLock(state.root / "memory-maintenance.lock", timeout=0):
                    extractor = MemoryManager(
                        repository=state.repository, embedder=lambda _: None
                    )
                    for _ in range(4):
                        if not extract_pending(state, extractor):
                            break
                    consolidate_due(state, extractor)

            await asyncio.to_thread(maintain)
        except Timeout:
            continue
        except (OSError, ValueError, RuntimeError, sqlite3.Error):
            logging.getLogger(__name__).warning("Local memory maintenance will retry")
