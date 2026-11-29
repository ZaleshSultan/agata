"""Owner-scoped memory, indexed retrieval and grounded local extraction."""

import logging
import math
import os
import re
from datetime import datetime, timedelta
from http.client import HTTPException
from time import monotonic

import numpy as np

import config
from memory import working_memory
from memory.extraction import (
    EXPLICIT,
    PERSONAL,
    eligible,
    extract_candidates,
    owner_preference,
)
from memory.llm_extraction import LLMMemoryExtractor
from memory.models import Memory, MemorySource, MemoryStatus, MemoryType
from memory.repository import MemoryRepository, content_digest, user_timezone
from memory.search_index import stem, terms

logger = logging.getLogger(__name__)

# Common scaffolding must not be evidence that two memories describe the same
# owner value, project, or event. Keep one-letter project identifiers such as X.
SCAFFOLD = set(
    """
    сейчас продолжаю работаю работать занимаюсь разработкой над проектом проекта
    больше перестал перестала не люблю предпочитаю work working project projects
    no longer like prefer am on currently үшін жоба жобада жұмыс істеймін енді
""".split()  # noqa: SIM905
)
CORRECTION = re.compile(
    r"\b(?:больше не (?:работаю|занимаюсь|хочу|предпочитаю|люблю)|перестал[аи]? (?:работать|заниматься|любить)|"
    r"(?:i )?no longer (?:work|want|prefer|like)|i (?:don't|do not) (?:work|like|prefer).+anymore|"
    r"енді .*\w+(?:маймын|меймін|баймын|беймін|паймын|пеймін))\b",
    re.IGNORECASE,
)
NEGATIVE = re.compile(
    r"\b(?:не|нет|без|no|not|without|never)\b|n['’]t\b", re.IGNORECASE
)


def _cosine(a, b):
    if a is None or b is None or not len(a) or len(a) != len(b):
        return 0.0
    va, vb = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    return float(np.dot(va, vb) / denom) if np.isfinite(denom) and denom > 0 else 0.0


def _scope(memory):
    group = memory.metadata.get("group", "profile")
    if group == "profile":
        group = {
            MemoryType.EVENT: "episodic",
            MemoryType.PREFERENCE: "preference",
            MemoryType.PROJECT: "project",
            MemoryType.ROUTINE: "procedural",
            MemoryType.TEMPORARY: "working",
        }.get(memory.memory_type, "semantic")
    project = memory.metadata.get("project")
    return (
        memory.memory_type,
        group,
        project.casefold() if isinstance(project, str) else project,
    )


def _subject(memory):
    # Prefix matching for project names with inflected case endings.
    return {
        # Kazakh agglutinates affirmative/negative first-person verb forms.
        word[:4] if re.search(r"(?:мын|мін)$", word) else stem(word)
        for word in terms(memory.content)
        if word not in SCAFFOLD
    }


def _equivalent(left, right):
    if bool(NEGATIVE.search(left.content)) != bool(NEGATIVE.search(right.content)):
        return False
    if _scope(left) != _scope(right) or bool(CORRECTION.search(left.content)) != bool(
        CORRECTION.search(right.content)
    ):
        return False
    if left.memory_type is MemoryType.EVENT:
        return False
    if _cosine(left.embedding, right.embedding) < config.MEMORY_DUPLICATE_THRESHOLD:
        return False
    # Matching a single topic is insufficient: a changed tool, number,
    # object or polarity may be a different fact about the same subject.
    tokens = set(terms(left.content))
    if tokens == set(terms(right.content)):
        return True
    if left.memory_type is MemoryType.PROJECT:
        subject = _subject(left)
        return bool(subject) and subject == _subject(right)
    return False


class MemoryManager:
    def __init__(self, repository=None, embedder=None, extractor=None):
        self.repository = repository or MemoryRepository()
        self._embedder = embedder
        self._extractor = extractor
        self._embed_retry = self._extract_retry = 0.0

    @property
    def extraction_unavailable(self):
        return monotonic() < self._extract_retry

    def _embed(self, text):
        if monotonic() < self._embed_retry:
            return None
        try:
            if self._embedder is None:
                from memory.local_model import OllamaMemoryClient

                self._embedder = OllamaMemoryClient().embed
            values = np.asarray(self._embedder(text), dtype=np.float32)
            if (
                values.ndim == 1
                and 0 < len(values) <= 8192
                and np.all(np.isfinite(values))
            ):
                return values.tolist()
        except (
            OSError,
            HTTPException,
            ValueError,
            TypeError,
            RuntimeError,
            KeyError,
            IndexError,
        ) as exc:
            self._embed_retry = monotonic() + 30
            logger.info("Local memory embeddings unavailable (%s)", type(exc).__name__)
        return None

    @staticmethod
    def _clamp(value):
        return max(0.0, min(1.0, value))

    @staticmethod
    def _conflicts(old, new):
        if (
            _scope(old) != _scope(new)
            or not CORRECTION.search(new.content)
            or CORRECTION.search(old.content)
        ):
            return False
        if (
            new.metadata.get("extraction") == "llm"
            or new.confidence < config.MEMORY_CONFLICT_MIN_CONFIDENCE
        ):
            return False
        old_subject = _subject(old)
        return bool(old_subject) and old_subject.issubset(_subject(new))

    def _merge(self, candidate, proposal):
        if (
            candidate.source is MemorySource.USER_EXPLICIT
            and proposal.source is not MemorySource.USER_EXPLICIT
        ):
            return candidate
        promoted = (
            candidate.source is MemorySource.CONSOLIDATION
            and proposal.source is MemorySource.USER_EXPLICIT
        )
        if promoted:
            # An owner restatement is an independent source. Expiration or
            # correction of an earlier episode must not retract that assertion.
            candidate.metadata.pop("episode_ids", None)
            candidate.metadata.pop("extraction", None)
            candidate.expires_at = proposal.expires_at
        if promoted or len(proposal.content) > len(candidate.content):
            candidate.content, candidate.embedding = (
                proposal.content,
                proposal.embedding,
            )
        elif proposal.content == candidate.content and candidate.embedding is None:
            candidate.embedding = proposal.embedding
        candidate.importance = max(candidate.importance, proposal.importance)
        candidate.confidence = max(candidate.confidence, proposal.confidence)
        if proposal.source is MemorySource.USER_EXPLICIT:
            candidate.source = proposal.source
        candidate.metadata.update(proposal.metadata)
        return self.repository.update(candidate, verified_embedding=True)

    def remember(
        self,
        content,
        memory_type=MemoryType.FACT,
        importance=0.5,
        confidence=0.7,
        source=MemorySource.CONVERSATION,
        **kwargs,
    ):
        if not content.strip():
            raise ValueError("memory content is empty")
        memory = Memory(
            None,
            content.strip(),
            MemoryType(memory_type),
            self._clamp(importance),
            self._clamp(confidence),
            source=MemorySource(source),
            **kwargs,
        )
        if memory.memory_type is MemoryType.TEMPORARY and memory.expires_at is None:
            memory.expires_at = (
                datetime.now(user_timezone())
                + timedelta(days=config.MEMORY_TEMPORARY_TTL_DAYS)
            ).isoformat()
        if memory.source is MemorySource.USER_EXPLICIT:
            memory.importance, memory.confidence = (
                max(0.95, memory.importance),
                max(0.98, memory.confidence),
            )
        memory.embedding = self._embed(memory.content)
        with self.repository.transaction():
            return self._store(
                memory, automated=memory.source is not MemorySource.USER_EXPLICIT
            )

    def _store(self, memory, *, automated):
        if automated and self.repository.forgotten(memory.content):
            raise ForgottenMemory("automatic replay of forgotten memory")
        for candidate in self.repository.exact_matches(memory.content):
            if _scope(candidate) == _scope(memory):
                return self._merge(candidate, memory)
        fiction = memory.metadata.get("group") == "fiction"
        ids = self.repository.lexical_ids(memory.content, 48, fiction=fiction)
        nearby = self.repository.by_ids(ids, fiction=fiction)
        for old in nearby:
            if self._conflicts(old, memory):
                return self.supersede(old.id, memory)
        for candidate in nearby:
            if _equivalent(candidate, memory):
                return self._merge(candidate, memory)
        return self.repository.create(memory)

    def _rank(self, query, limit, vector):
        candidates = min(256, max(48, limit * 6))
        lexical = self.repository.lexical_ids(query, candidates)
        vectors = self.repository.vector_candidates(vector, candidates)
        scores = {m.id: _cosine(vector, m.embedding) for m in vectors}
        vector_ids = sorted(
            (i for i in scores if scores[i] >= config.MEMORY_MIN_COSINE),
            key=scores.get,
            reverse=True,
        )
        fused = {}
        for ordered in (lexical, vector_ids):
            for position, ident in enumerate(ordered):
                fused[ident] = fused.get(ident, 0.0) + 1.0 / (20 + position)
        memories = self.repository.by_ids(list(fused))
        now = datetime.now(user_timezone())
        for memory in memories:
            # Personal priority and recency only break close retrieval scores;
            # neither can introduce an unrelated memory into the candidate set.
            try:
                created = datetime.fromisoformat(memory.created_at)
                age = (
                    now
                    - (
                        created
                        if created.tzinfo
                        else created.replace(tzinfo=user_timezone())
                    )
                ).days
            except (AttributeError, ValueError):
                age = 90
            recency = math.exp(-max(age, 0) / config.MEMORY_RECENCY_HALF_LIFE_DAYS)
            prior = (
                0.45 * memory.importance
                + 0.25 * memory.confidence
                + 0.2 * recency
                + 0.1 * (memory.source is MemorySource.USER_EXPLICIT)
            )
            memory.similarity = scores.get(memory.id, 0.0)
            memory.score = 10 * fused[memory.id] + 0.015 * prior
        return sorted(memories, key=lambda m: (-m.score, m.id))[:limit]

    def search(self, query, top_k=None):
        limit = config.MEMORY_RECALL_LIMIT if top_k is None else top_k
        if limit <= 0 or not terms(query):
            return []
        return self._rank(query, limit, self._embed(query))

    def recall(self, query, top_k=None):
        results = self.search(query, top_k)
        self.repository.mark_recalled(m.id for m in results)
        return results

    def update(self, memory):
        previous = self.repository.get(memory.id)
        if previous is None or previous.status != MemoryStatus.ACTIVE:
            raise ValueError("memory is missing or has been retired")
        if previous.content != memory.content:
            if not memory.content.strip():
                raise ValueError("memory content is empty")
            memory.embedding = self._embed(memory.content)
        with self.repository.transaction():
            live = self.repository.get(memory.id)
            if (
                live.updated_at != memory.updated_at
                or live.status != MemoryStatus.ACTIVE
            ):
                raise ValueError("memory changed since it was read")
            if live.content != memory.content:
                self.repository.block_replay(live.content)
            return self.repository.update(
                memory, verified_embedding=previous.content != memory.content
            )

    def supersede(self, old_id, replacement):
        if replacement.embedding is None:
            replacement.embedding = self._embed(replacement.content)
        with self.repository.transaction():
            old = self.repository.get(old_id)
            if old is None or old.status != MemoryStatus.ACTIVE:
                raise KeyError(old_id)
            if old.content != replacement.content:
                self.repository.block_replay(old.content)
            old.status = MemoryStatus.SUPERSEDED
            self.repository.update(old)
            replacement.supersedes_id, replacement.status = old_id, MemoryStatus.ACTIVE
            return self.repository.create(replacement)

    def forget(self, memory_id):
        self.repository.forget(memory_id)

    def candidates(
        self, user_message, assistant_response="", current_context="", *, use_llm=True
    ):
        proposed = extract_candidates(user_message, assistant_response, current_context)
        model_enabled = (
            self._extractor is not None
            or os.getenv("AGATA_MEMORY_EXTRACT_MODEL", "").strip()
        )
        if (
            not use_llm
            or not config.MEMORY_LLM_EXTRACTION_ENABLED
            or self._extractor is False
            or not model_enabled
            or not eligible(user_message)
            or not PERSONAL.search(user_message)
            or EXPLICIT.match(user_message)
            or monotonic() < self._extract_retry
        ):
            return proposed
        try:
            if self._extractor is None:
                self._extractor = LLMMemoryExtractor()
            suggestions = self._extractor.extract(user_message, "", {})
        except (
            OSError,
            HTTPException,
            ValueError,
            TypeError,
            RuntimeError,
            KeyError,
            IndexError,
        ) as exc:
            self._extract_retry = monotonic() + 30
            logger.info("Local memory extraction unavailable (%s)", type(exc).__name__)
            return proposed
        statements = {
            s.strip().rstrip(".!").casefold()
            for s in re.split(r"(?<=[.!])\s+|[\r\n]+", user_message)
        }
        seen = {c.content.casefold() for c in proposed}
        for item in suggestions:
            content = item.content.strip().rstrip(".!")
            if (
                content.casefold() not in statements
                or content.casefold() in seen
                or item.confidence < 0.75
                or item.temporary
            ):
                continue
            if not PERSONAL.search(content) or not eligible(content):
                continue
            if item.memory_type is MemoryType.PREFERENCE and not owner_preference(
                content
            ):
                continue
            item.content = content
            item.source, item.metadata = (
                MemorySource.CONVERSATION,
                {"extraction": "llm"},
            )
            # An inference cannot give itself explicit-owner priority, provenance or a TTL.
            item.confidence, item.expires_at = min(0.89, item.confidence), None
            proposed.append(item)
            seen.add(content.casefold())
        return proposed

    def extract(self, user_message, assistant_response="", current_context=""):
        return self.store_candidates(
            self.candidates(user_message, assistant_response, current_context)
        )

    def store_candidates(self, candidates):
        stored = []
        for c in candidates:
            item = Memory(
                None,
                c.content,
                c.memory_type,
                c.importance,
                c.confidence,
                source=c.source,
                metadata=c.metadata,
                expires_at=c.expires_at,
                embedding=self._embed(c.content),
            )
            with self.repository.transaction():
                try:
                    stored.append(self._store(item, automated=True))
                except ForgottenMemory:
                    continue
        return stored

    def _event_knowledge(self, episodes, *, use_llm):
        facts = []
        for episode in episodes:
            # Imported conversations and quoted accounts cannot establish
            # the owner's profile. Explicit facts retain their independent origin.
            owner_statement = episode.source is MemorySource.USER_EXPLICIT or (
                episode.source is MemorySource.CONVERSATION
                and episode.metadata.get("extraction") == "owner_statement"
            )
            if (
                not owner_statement
                or not PERSONAL.search(episode.content)
                or not eligible(episode.content)
            ):
                continue
            if re.search(
                r'["«»]|\b(?:said|quoted|сказал\w*|цитат\w*|деді)\b',
                episode.content,
                re.IGNORECASE,
            ):
                continue
            for c in self.candidates(episode.content, use_llm=episode.id in use_llm)[
                :2
            ]:
                if c.memory_type not in {
                    MemoryType.PREFERENCE,
                    MemoryType.PROJECT,
                    MemoryType.GOAL,
                    MemoryType.FACT,
                }:
                    continue
                metadata = {
                    "episode_ids": [episode.id],
                    "extraction": "event_" + c.metadata["extraction"],
                }
                if "project" in episode.metadata:
                    metadata["project"] = episode.metadata["project"]
                facts.append(
                    Memory(
                        None,
                        c.content,
                        c.memory_type,
                        c.importance,
                        min(0.85, c.confidence),
                        source=MemorySource.CONSOLIDATION,
                        metadata=metadata,
                        expires_at=episode.expires_at,
                        embedding=self._embed(c.content),
                    )
                )
        return facts

    def consolidate(self, days=config.CONSOLIDATION_DAYS):
        self.repository.retire_expired()
        cutoff = datetime.now(user_timezone()) - timedelta(days=days)
        batch = self.repository.unconsolidated(
            cutoff.isoformat(), config.MEMORY_CONSOLIDATION_MAX_EPISODES
        )
        processed = []
        # A sleep batch incurs at most two optional local chat calls.
        model_ids = [
            m.id
            for m in batch
            if m.source is MemorySource.USER_EXPLICIT and PERSONAL.search(m.content)
        ][:2]
        # Summaries are extractive, partitioned by project and ownership scope.
        # Keep individually unrelated events as separate dated entries within a digest.
        groups = {}
        for item in batch:
            groups.setdefault(_scope(item), []).append(item)
        for episodes in groups.values():
            for start in range(0, len(episodes), 4):
                chunk = episodes[start : start + 4]
                content = "Дневник событий\n" + "\n".join(
                    f"• {m.created_at[:10]} — {m.content}" for m in chunk
                )
                expiry = min(
                    (m.expires_at for m in chunk if m.expires_at),
                    key=lambda s: datetime.fromisoformat(s).timestamp(),
                    default=None,
                )
                metadata = {
                    k: v for k, v in chunk[0].metadata.items() if k == "project"
                }
                metadata["group"] = "semantic"
                metadata.update(
                    episode_ids=[m.id for m in chunk], extraction="event_digest"
                )
                semantic = Memory(
                    None,
                    content,
                    MemoryType.FACT,
                    max(m.importance for m in chunk),
                    min(m.confidence for m in chunk),
                    source=MemorySource.CONSOLIDATION,
                    embedding=self._embed(content),
                    metadata=metadata,
                    expires_at=expiry,
                )
                facts = self._event_knowledge(chunk, use_llm=model_ids)
                with self.repository.transaction():
                    active = self.repository.by_ids(metadata["episode_ids"])
                    if len(active) != len(chunk) or any(
                        m.consolidated_at
                        or (
                            m.updated_at,
                            m.content,
                            m.source,
                            m.expires_at,
                            m.metadata,
                            m.memory_type,
                        )
                        != (
                            old.updated_at,
                            old.content,
                            old.source,
                            old.expires_at,
                            old.metadata,
                            old.memory_type,
                        )
                        for m, old in zip(active, chunk)
                    ):
                        continue
                    if self.repository.forgotten(content):
                        continue
                    self.repository.create(semantic)
                    for fact in facts:
                        existing = self.repository.exact_matches(fact.content)
                        if not self.repository.forgotten(fact.content) and not any(
                            _scope(m) == _scope(fact) for m in existing
                        ):
                            self.repository.create(fact)
                    self.repository.mark_consolidated(metadata["episode_ids"])
                    processed.extend(chunk)
        return processed

    def get_working_context(self):
        try:
            budget = config.MEMORY_WORKING_CONTEXT_CHAR_BUDGET
            lines, used = [], 0
            for line in working_memory.read().splitlines()[:240]:
                value = re.sub(
                    r"^\s*(?:[-*+]\s+|\d+[.)]\s+|#{1,6}\s+)?", "", line
                ).strip()
                hashes = (
                    {content_digest(value), content_digest(value.rstrip(".!"))}
                    if value
                    else set()
                )
                lines.append((line, hashes))
                used += len(line) + 1
                if used >= budget:
                    break
            blocked = self.repository.blocked_digests(
                {h for _, keys in lines for h in keys}
            )
            return "\n".join(
                line for line, keys in lines if not keys.intersection(blocked)
            )[:budget]
        except OSError:
            return ""

    def prepare_context(self, user_message):
        chunks, used = [], 0
        for memory in self.recall(user_message):
            line = f"- [{memory.memory_type}] {memory.content}"
            if used + len(line) > config.MEMORY_CONTEXT_CHAR_BUDGET:
                continue
            chunks.append(line)
            used += len(line) + 1
        return {
            "working_memory": self.get_working_context(),
            "relevant_memories": "\n".join(chunks),
            "current_datetime": datetime.now(user_timezone()).isoformat(),
        }

    build_context = prepare_context


class ForgottenMemory(ValueError):
    """A replayed source attempted to restore an intentionally erased fact."""
