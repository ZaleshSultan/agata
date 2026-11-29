import asyncio
import json
import os
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest.mock import patch

import numpy as np

from memory.repository import _pack
from telegram_agata.embeddings import DIMENSIONS, MAX_CHARS, MAX_NEW_VECTORS
from telegram_agata.state import State


def axis(index):
    v = [0.0] * DIMENSIONS
    v[index] = 1.0
    return v


class SemanticMemory(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.requests = []
        calls = self.requests
        self.reply_status = 200
        fixture = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                calls.append((self.path, body, self.headers.get("Authorization")))
                self.send_response(fixture.reply_status)
                self.send_header("Content-Type", "application/json")
                if fixture.reply_status == 302:
                    self.send_header("Location", "/different-route")
                self.end_headers()
                self.wfile.write(
                    json.dumps(
                        {
                            "model": "nomic-embed-text",
                            "embeddings": [
                                axis(0)
                                if text in {"feline", "pet", "compound"}
                                else axis(1)
                                for text in body["input"]
                            ],
                        }
                    ).encode()
                )

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = Thread(
            target=self.server.serve_forever,
            kwargs={"poll_interval": 0.02},
            daemon=True,
        )
        self.thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.thread.join)
        self.addCleanup(self.server.shutdown)
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "AGATA_LOCAL_EMBEDDINGS": "1",
                    "AGATA_OLLAMA_PORT": str(self.server.server_port),
                },
            )
        )
        self.state = State(self.directory)

    async def test_cache_and_legacy_vectors_only_active_nonfiction(self):
        self.state.save("notebook")
        ident = self.state.save("feline")
        self.state.save("fictional animal", "fiction")
        deleted = self.state.save("deleted animal")
        self.state.change(deleted)
        with self.state.db() as db:
            db.execute(
                "UPDATE memories SET embedding=? WHERE id=?", (_pack(axis(0)), ident)
            )
        result = await self.state.recall("pet")
        self.assertEqual(["feline"], [r["content"] for r in result])
        self.assertTrue(self.state.embeddings.status()["verified"])
        path, body, auth = self.requests[0]
        self.assertEqual("/api/embed", path)
        self.assertIsNone(auth)
        self.assertEqual(["pet", "notebook"], body["input"])
        self.assertEqual(0, body["options"]["num_gpu"])
        self.assertEqual("nomic-embed-text", body["model"])
        await State(self.directory).recall("pet")
        self.assertEqual(["pet"], self.requests[-1][1]["input"])

    async def test_bounded_batch_and_fallback_after_failure(self):
        for index in range(30):
            self.state.save(f"record {index} " + "x" * 2500)
        await self.state.recall("q" * 2500)
        batch = self.requests[-1][1]["input"]
        self.assertEqual(MAX_NEW_VECTORS + 1, len(batch))
        self.assertTrue(all(len(s) <= MAX_CHARS for s in batch))
        self.reply_status = 302
        text = (await self.state.recall("record"))[0]["content"]
        self.assertIn("record", text)
        self.assertEqual(2, len(self.requests))
        self.assertFalse(self.state.embeddings.status()["verified"])
        self.assertEqual("/api/embed", self.requests[-1][0])

    async def test_opt_out_or_invalid_port_never_sends(self):
        self.state.save("match")
        for enabled, port in [
            ("0", str(self.server.server_port)),
            ("1", "example.org"),
            ("1", "65536"),
        ]:
            with patch.dict(
                os.environ,
                {"AGATA_LOCAL_EMBEDDINGS": enabled, "AGATA_OLLAMA_PORT": port},
            ):
                state = State(self.directory)
                self.assertFalse(state.embeddings.status()["configured"])
                self.assertEqual("match", (await state.recall("match"))[0]["content"])
        self.assertFalse(self.requests)

    async def test_forgetting_during_embedding_cannot_resurrect_content_or_cache(self):
        ident = self.state.save("compound")

        async def concurrent_forget(inputs):
            State(self.directory).change(ident)
            return [np.asarray(axis(0), dtype=np.float32) for _ in inputs]

        with patch.object(
            self.state.embeddings, "embed", side_effect=concurrent_forget
        ):
            self.assertEqual([], await self.state.recall("pet"))
        with self.state.db() as db:
            row = db.execute(
                "SELECT embedding,content FROM memories WHERE id=?", (ident,)
            ).fetchone()
        self.assertEqual((None, ""), tuple(row))

    async def test_cancellation_is_never_converted_to_lexical_success(self):
        self.state.save("feline")
        with (
            patch.object(
                self.state.embeddings, "embed", side_effect=asyncio.CancelledError
            ),
            self.assertRaises(asyncio.CancelledError),
        ):
            await self.state.recall("feline")
