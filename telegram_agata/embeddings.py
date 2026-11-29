"""Optional semantic ranking against a CPU-only, loopback Ollama embedder."""

import asyncio
import json
import math
import os

import httpx
import numpy as np

import config
from memory.repository import _pack

MODEL = "nomic-embed-text"
DIMENSIONS = 768
MAX_CANDIDATES = 256
MAX_NEW_VECTORS = 8
MAX_CHARS = 2048
MAX_RESPONSE_BYTES = 512 * 1024


def finite_vector(values):
    try:
        arr = np.asarray(values, dtype=np.float32)
        if arr.shape != (DIMENSIONS,) or not np.isfinite(arr).all():
            return None
        size = float(np.linalg.norm(arr))
        return arr / size if math.isfinite(size) and size > 0 else None
    except (ValueError, TypeError, OverflowError):
        return None


class LocalEmbeddings:
    def __init__(self):
        from .settings import ollama_port

        self.enabled = os.getenv("AGATA_LOCAL_EMBEDDINGS", "").strip() == "1"
        self.port = ollama_port()
        self.verified = False
        self.min_cosine = config.MEMORY_MIN_COSINE
        self.last_detail = ""

    def status(self):
        configured = self.enabled and 0 < self.port <= 65535
        if not self.enabled:
            detail = "Векторный поиск выключен. Работает поиск по словам."
        elif not configured:
            detail = "Неверный AGATA_OLLAMA_PORT. Работает поиск по словам."
        else:
            detail = (
                self.last_detail
                or "Локальный Ollama настроен. Ожидается первый запрос."
            )
        return {
            "implemented": True,
            "configured": configured,
            "verified": self.verified,
            "detail": detail,
        }

    async def embed(self, inputs):
        # Port is an operator setting. Neither host, model nor path is accepted from a tool call.
        payload = {
            "model": MODEL,
            "input": inputs,
            "options": {"num_gpu": 0, "num_thread": 4},
            "keep_alive": "0s",
            "truncate": True,
        }
        async with (
            asyncio.timeout(15),
            httpx.AsyncClient(
                trust_env=False,
                follow_redirects=False,
                timeout=httpx.Timeout(12, connect=1.5),
            ) as client,
            client.stream(
                "POST",
                f"http://127.0.0.1:{self.port}/api/embed",
                json=payload,
                headers={"Accept-Encoding": "identity"},
            ) as res,
        ):
            if res.status_code != 200:
                raise ValueError("embed_unavailable")
            raw = bytearray()
            async for chunk in res.aiter_raw(chunk_size=8192):
                if len(raw) + len(chunk) > MAX_RESPONSE_BYTES:
                    raise ValueError("embed_response_size")
                raw.extend(chunk)
        result = json.loads(raw)
        if (
            not isinstance(result, dict)
            or result.get("model") not in (MODEL, MODEL + ":latest")
            or not isinstance(result.get("embeddings"), list)
            or len(result["embeddings"]) != len(inputs)
        ):
            raise ValueError("embed_response")
        vectors = [finite_vector(v) for v in result["embeddings"]]
        if any(v is None for v in vectors):
            raise ValueError("embed_vector")
        return vectors

    async def recall(self, state, query):
        if not query.strip():
            return []
        if not self.status()["configured"]:
            return state.records(query)[:12]
        with state.db() as db:
            missing = db.execute(
                """SELECT id,content FROM memories WHERE status='ACTIVE' AND embedding IS NULL
                   AND (expires_at IS NULL OR julianday(expires_at)>julianday('now'))
                   AND coalesce(json_extract(metadata,'$.group'),'profile')<>'fiction'
                   ORDER BY id LIMIT ?""", (MAX_NEW_VECTORS,),
            ).fetchall()
        try:
            query_vector, *new = await self.embed(
                [query[:MAX_CHARS], *(row["content"][:MAX_CHARS] for row in missing)]
            )
        except (httpx.HTTPError, TimeoutError, ValueError, RecursionError):
            self.verified = False
            self.last_detail = "Локальная модель недоступна или вернула ошибку. Работает поиск по словам."
            return state.records(query)[:12]
        self.verified = True
        self.last_detail = "Получены векторы nomic-embed-text через локальный Ollama."
        with state.db() as db:
            for row, vec in zip(missing, new):
                db.execute(
                    """UPDATE memories SET embedding=? WHERE id=? AND status='ACTIVE'
                                    AND content=? AND embedding IS NULL""",
                    (_pack(vec), row["id"], row["content"]),
                )
        # Refresh active rows after the await. A concurrent correction/forget must take effect.
        lexical = state.records(query)[:12]
        candidates = state.repository.vector_candidates(query_vector.tolist(), MAX_CANDIDATES)
        cosine = sorted(((float(np.dot(query_vector, vec)), row.id)
                         for row in candidates if (vec := finite_vector(row.embedding)) is not None), reverse=True)
        semantic_ids = [ident for score, ident in cosine if score >= self.min_cosine][:12]
        available = {r["id"]: r for r in state.records(ids=semantic_ids)}
        available.update((r["id"], r) for r in lexical)
        # Reciprocal rank fusion retains literal matches and relevant paraphrases.
        scores = {}
        for ordered in ([r["id"] for r in lexical], semantic_ids):
            for index, ident in enumerate(ordered):
                if ident in available:
                    scores[ident] = scores.get(ident, 0) + 1 / (20 + index)
        return [available[i] for i in sorted(scores, key=scores.get, reverse=True)[:12]]
