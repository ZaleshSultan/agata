"""Personal memory stays in the caller's native store, including in hybrid mode."""

from __future__ import annotations

import json
import logging
import os
from typing import Protocol, runtime_checkable

import config
from memory.models import Memory, MemorySource, MemoryType
from memory.tencent import TencentKnowledgeClient, TencentUnavailable

log = logging.getLogger(__name__)


@runtime_checkable
class MemoryProvider(Protocol):
    def remember(
        self,
        content: str,
        memory_type=MemoryType.FACT,
        importance=0.5,
        confidence=0.7,
        source=MemorySource.CONVERSATION,
        **kwargs,
    ) -> Memory: ...
    def recall(self, query: str, top_k: int | None = None) -> list[Memory]: ...
    def search(self, query: str, top_k: int | None = None) -> list[Memory]: ...
    def update(self, memory: Memory) -> Memory: ...
    def forget(self, memory_id: int) -> None: ...
    def extract(
        self, user_message: str, assistant_response: str = "", current_context: str = ""
    ) -> list[Memory]: ...
    def consolidate(self, days: int = config.CONSOLIDATION_DAYS) -> list[Memory]: ...
    def get_profile(self, top_k: int = 10) -> list[Memory]: ...
    def get_project_context(
        self, project: str, query: str = "", top_k: int = 5
    ) -> list[Memory]: ...
    def get_preferences(self, top_k: int = 10) -> list[Memory]: ...
    def healthcheck(self) -> dict: ...
    def is_forgotten(self, content: str) -> bool: ...


class _NativeOperations:
    """Explicit routing: conversations, mutations and personal views have one writer."""

    def remember(
        self,
        content,
        memory_type=MemoryType.FACT,
        importance=0.5,
        confidence=0.7,
        source=MemorySource.CONVERSATION,
        **kwargs,
    ):
        return self.native.remember(
            content, memory_type, importance, confidence, source, **kwargs
        )

    def recall(self, query, top_k=None):
        return self.native.recall(query, top_k)

    def search(self, query, top_k=None):
        return self.native.search(query, top_k)

    def update(self, memory):
        return self.native.update(memory)

    def forget(self, memory_id):
        return self.native.forget(memory_id)

    def extract(self, user_message, assistant_response="", current_context=""):
        return self.native.extract(user_message, assistant_response, current_context)

    def consolidate(self, days=config.CONSOLIDATION_DAYS):
        return self.native.consolidate(days)

    def get_profile(self, top_k=10):
        return self.native.get_profile(top_k)

    def get_preferences(self, top_k=10):
        return self.native.get_preferences(top_k)

    def is_forgotten(self, content):
        return self.native.is_forgotten(content)

    def get_working_context(self):
        return self.native.get_working_context()

    def prepare_context(self, user_message):
        return self.native.prepare_context(user_message)

    build_context = prepare_context


class NativeMemoryProvider(_NativeOperations):
    def __init__(self, manager=None):
        if manager is None:
            from memory.manager import MemoryManager

            manager = MemoryManager()
        self.manager = self.native = manager

    def search(self, query, top_k=None):
        return self.manager.search(query, top_k)

    def get_profile(self, top_k=10):
        return self.manager.repository.list_by_types(
            [MemoryType.FACT, MemoryType.PERSON, MemoryType.RELATIONSHIP],
            max(0, min(top_k, 100)),
        )

    def get_preferences(self, top_k=10):
        return self.manager.repository.list_by_types(
            [MemoryType.PREFERENCE], max(0, min(top_k, 100))
        )

    def get_project_context(self, project, query="", top_k=5):
        from memory.search_index import ACTIVE, NONFICTION, TOKEN, expression

        project = project.strip()
        limit = max(0, min(top_k, 100))
        tokens = TOKEN.findall(project)[:32]
        if not tokens or len(project) > 200 or not limit:
            return []
        repo = self.manager.repository
        scope = f"{ACTIVE} AND {NONFICTION}"
        tag = "json_extract(m.metadata,'$.project')"
        match = expression(query)
        # Older PROJECT entries store the project name only in content. Both
        # branches apply the project constraint before the rank/limit.
        project_phrase = '"' + " ".join(tokens) + '"'
        legacy_query = f"({project_phrase}) AND ({match})" if match else project_phrase
        sources = "memory_v3_fts f JOIN memories m ON m.id=f.rowid"
        with repo._connection() as db:
            if match:
                tagged = db.execute(
                    f"""SELECT m.* FROM {sources} WHERE memory_v3_fts MATCH ?
                    AND {tag} COLLATE NOCASE IN (?,?) AND {scope} ORDER BY rank LIMIT ?""",
                    (match, project, project.casefold(), limit),
                ).fetchall()
            else:
                tagged = db.execute(
                    f"""SELECT m.* FROM memories m WHERE {tag} COLLATE NOCASE IN (?,?)
                    AND {scope} ORDER BY m.id DESC LIMIT ?""",
                    (project, project.casefold(), limit),
                ).fetchall()
            legacy = db.execute(
                f"""SELECT m.* FROM {sources} WHERE memory_v3_fts MATCH ?
                AND {tag} IS NULL AND m.memory_type='PROJECT' AND {scope} ORDER BY rank LIMIT ?""",
                (legacy_query, limit),
            ).fetchall()
        return [repo._row(row) for row in (tagged + legacy)[:limit]]

    def is_forgotten(self, content):
        return self.manager.repository.forgotten(content)

    def healthcheck(self):
        with self.manager.repository._connection() as conn:
            conn.execute("SELECT id FROM memories LIMIT 1").fetchone()
        return {"ok": True, "provider": "native"}


class TencentMemoryProvider(_NativeOperations):
    """Read owner-selected upstream project assets. Personal methods stay native."""

    def __init__(
        self,
        core_url,
        knowledge_url,
        *,
        gateway_key,
        knowledge_key,
        user_key,
        service_id,
        team_id,
        agent_id,
        projects,
        timeout=1.0,
        native=None,
    ):
        self.client = TencentKnowledgeClient(
            core_url,
            knowledge_url,
            gateway_key=gateway_key,
            knowledge_key=knowledge_key,
            user_key=user_key,
            service_id=service_id,
            team_id=team_id,
            agent_id=agent_id,
            projects=projects,
            timeout=timeout,
        )
        self._native = native

    @property
    def native(self):
        if self._native is None:
            self._native = NativeMemoryProvider()
        return self._native

    def project_assets(self, project, query, top_k):
        return self.client.search(project, query, top_k)

    def get_project_context(self, project, query="", top_k=5):
        try:
            found = self.project_assets(project, query, top_k)
        except TencentUnavailable:
            found = []
        found = [m for m in found if not self.native.is_forgotten(m.content)]
        return found or self.native.get_project_context(project, query, top_k)

    def healthcheck(self):
        return {"provider": "tencent", "ok": self.client.healthy()}


class HybridMemoryProvider(_NativeOperations):
    def __init__(self, native, tencent):
        self.native = native
        self.tencent = tencent

    def get_project_context(self, project, query="", top_k=5):
        limit = max(0, min(top_k, 100))
        local = self.native.get_project_context(project, query, limit)
        if not limit:
            return []
        try:
            remote = self.tencent.project_assets(project, query, limit)
        except TencentUnavailable:
            return local
        remote = [m for m in remote if not self.native.is_forgotten(m.content)]
        # Allocate ranks to both channels with local priority on ties.
        merged, seen = [], set()
        for rank in range(max(len(local), len(remote))):
            for group in (local, remote):
                if rank >= len(group):
                    continue
                item = group[rank]
                key = " ".join(item.content.casefold().split())
                if key not in seen:
                    seen.add(key)
                    merged.append(item)
        return merged[:limit]

    def healthcheck(self):
        native = self.native.healthcheck()
        remote = self.tencent.healthcheck()
        return {
            "provider": "hybrid",
            "ok": native["ok"],
            "native": native,
            "tencent": remote,
        }


def build_memory_provider(manager=None, *, native=None) -> MemoryProvider:
    native = native if native is not None else NativeMemoryProvider(manager)
    mode = os.getenv("AGATA_MEMORY_PROVIDER", "native").strip().casefold()
    if mode == "native":
        return native
    if mode not in {"hybrid", "tencent"}:
        raise ValueError("Unknown AGATA_MEMORY_PROVIDER")
    try:
        args = {
            name: os.environ["AGATA_TENCENT_" + name.upper()]
            for name in (
                "core_url",
                "knowledge_url",
                "gateway_key",
                "knowledge_key",
                "user_key",
                "service_id",
                "team_id",
                "agent_id",
            )
        }
        projects = json.loads(os.environ["AGATA_TENCENT_PROJECTS"])
        tencent = TencentMemoryProvider(**args, projects=projects, native=native)
    except (KeyError, TypeError, ValueError):
        log.warning(
            "Tencent memory configuration is incomplete or invalid. Using native memory."
        )
        return native
    return HybridMemoryProvider(native, tencent) if mode == "hybrid" else tencent
