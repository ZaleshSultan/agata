"""Local Ollama client for private memory inference, isolated from chat auth."""

import json
import os
import re
from http.client import HTTPConnection

import config


class OllamaMemoryClient:
    def __init__(self):
        port = (
            os.getenv("AGATA_OLLAMA_PORT")
            or os.getenv("AGATA_LOCAL_MODEL_PORT")
            or "11434"
        )
        self.port = int(port)
        if not 0 < self.port <= 65535:
            raise ValueError("invalid local model port")
        self.timeout = max(
            1, min(60, int(os.getenv("AGATA_MEMORY_MODEL_TIMEOUT", "8")))
        )
        self.model = os.getenv("AGATA_MEMORY_EXTRACT_MODEL", "").strip()

    def request(self, path, model, **args):
        # Ollama can route a ':cloud' model to its hosted service. Accept
        # local model names only, never follow HTTP redirects or proxy env.
        if (
            not re.fullmatch(r"[a-zA-Z0-9_.-]+(?::[a-zA-Z0-9_.-]+)?", model)
            or "cloud" in model.casefold()
        ):
            raise ValueError("invalid local memory model")
        conn = HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)
        try:
            conn.request(
                "POST",
                path,
                json.dumps({"model": model, **args}).encode(),
                {"Content-Type": "application/json"},
            )
            response = conn.getresponse()
            if response.status != 200:
                raise ValueError(f"local model unavailable ({response.status})")
            raw = response.read(524289)
            if len(raw) > 524288:
                raise ValueError("local model response too large")
            return json.loads(raw)
        finally:
            conn.close()

    def chat(self, messages, **kwargs):
        response = self.request(
            "/api/chat",
            self.model,
            messages=messages,
            stream=False,
            think=False,
            format="json",
            options={
                "temperature": 0,
                "num_predict": 420,
                "num_gpu": 0,
                "num_thread": 4,
            },
        )
        message = response.get("message", {})
        return {"type": "text", "content": message.get("content", "")}

    def embed(self, text):
        response = self.request(
            "/api/embed",
            config.EMBED_MODEL,
            input=text[:5000],
            truncate=True,
            options={"num_gpu": 0, "num_thread": 4},
        )
        return response["embeddings"][0]
