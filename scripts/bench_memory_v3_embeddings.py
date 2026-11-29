"""Measure Telegram search with actual local Nomic vectors on the synthetic benchmark."""

import argparse
import asyncio
import hashlib
import json
import os
import tempfile
import time
from http.client import HTTPConnection
from pathlib import Path

import numpy as np

from memory.repository import _pack
from scripts.bench_memory_v3 import load_corpus, retrieval, scores
from telegram_agata.embeddings import DIMENSIONS, MODEL
from telegram_agata.state import State


def encode(texts, port):
    vectors = {}
    for start in range(0, len(texts), 16):
        batch = texts[start : start + 16]
        conn = HTTPConnection("127.0.0.1", port, timeout=60)
        try:
            body = {
                "model": MODEL,
                "input": batch,
                "options": {"num_gpu": 0, "num_thread": 4},
                "keep_alive": "2m",
                "truncate": True,
            }
            conn.request(
                "POST",
                "/api/embed",
                json.dumps(body).encode(),
                {"Content-Type": "application/json"},
            )
            res = conn.getresponse()
            if res.status != 200:
                raise RuntimeError(f"Local embeddings HTTP {res.status}")
            values = np.asarray(json.loads(res.read())["embeddings"], dtype=np.float32)
            if (
                values.shape != (len(batch), DIMENSIONS)
                or not np.isfinite(values).all()
            ):
                raise ValueError("Unexpected vector batch")
            vectors.update(zip(batch, values, strict=True))
        finally:
            conn.close()
    return vectors


def run(port):
    docs, cases, _ = load_corpus()
    content = [d["content"] for d in docs]
    for i in range(288):
        batch = hashlib.blake2s(str(i).encode(), digest_size=6).hexdigest()
        content.append(
            f"Ledger item {batch} received; pallet {i:04d} released at depot delta."
        )
    queries = [case[2] for case in cases]
    start = time.monotonic()
    vectors = encode(list(dict.fromkeys(content + queries)), port)
    output = {
        "model": MODEL,
        "dimensions": DIMENSIONS,
        "passages": len(content),
        "queries": len(queries),
        "encoding_batch_seconds": round(time.monotonic() - start, 2),
        "paid_model_calls": 0,
        "metrics": {},
    }
    with tempfile.TemporaryDirectory() as tmp:
        state = State(Path(tmp))
        with state.db() as db:
            for value in content:
                ident = state._insert(db, value, "semantic", "fixture", None)
                db.execute(
                    "UPDATE memories SET embedding=? WHERE id=?",
                    (_pack(vectors[value]), ident),
                )

        async def cached(inputs):
            return [vectors[s] for s in inputs]

        state.embeddings.embed = cached
        state.embeddings.port = port
        # Drain the durable vector-index queue before measuring steady-state retrieval.
        from memory.search_index import index_pending

        with state.db() as db:
            while index_pending(db, 64):
                pass

        def search(query):
            return [m["content"] for m in asyncio.run(state.recall(query))]

        for threshold in (None, 0.55, 0.80, 0.85, 0.90):
            state.embeddings.enabled = threshold is not None
            state.embeddings.min_cosine = threshold
            rows = retrieval(docs, cases, search)
            output["metrics"][str(threshold) if threshold else "fts"] = scores(rows)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--port", type=int, default=int(os.getenv("AGATA_OLLAMA_PORT", "11434"))
    )
    parser.add_argument("--output", type=Path, required=True)
    opts = parser.parse_args()
    opts.output.write_text(
        json.dumps(run(opts.port), indent=2) + "\n", encoding="utf-8"
    )
