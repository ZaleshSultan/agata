"""Choose the common conversation provider for both owner interfaces."""

import json
import os
from uuid import uuid4

import httpx

from .auth import ServiceError
from .provider import Subscription
from .settings import ollama_port


def ollama_messages(instructions, items):
    messages = [{"role": "system", "content": instructions}]
    names = {}
    for item in items:
        kind = item.get("type")
        if kind == "function_call":
            names[item["call_id"]] = item["name"]
            call = {
                "function": {
                    "name": item["name"],
                    "arguments": json.loads(item["arguments"]),
                }
            }
            if "tool_calls" in messages[-1]:
                messages[-1]["tool_calls"].append(call)
            else:
                messages.append(
                    {"role": "assistant", "content": "", "tool_calls": [call]}
                )
        elif kind == "function_call_output":
            messages.append(
                {
                    "role": "tool",
                    "tool_name": names[item["call_id"]],
                    "content": item["output"],
                }
            )
        elif item.get("role") in {"user", "assistant"}:
            content = item.get("content", "")
            message = {"role": item["role"], "content": content}
            if isinstance(content, list):
                message["content"] = "\n".join(
                    p["text"] for p in content if "text" in p
                )
                images = [
                    p["image_url"].split(",", 1)[1]
                    for p in content
                    if p.get("type") == "input_image"
                ]
                if images:
                    message["images"] = images
            messages.append(message)
    return messages


class Ollama:
    name = "ollama"

    def __init__(self):
        self.model = os.getenv("AGATA_LOCAL_MODEL", "qwen3:1.7b")
        self.verified = set()
        self.port = ollama_port(for_brain=True)
        self.configured = bool(self.port)

    def resume(self):
        pass

    async def infer(self, instructions, items, tools=(), image=False):
        if not self.configured:
            raise ServiceError("local_model_unavailable")
        body = {
            "model": self.model,
            "messages": ollama_messages(instructions, items),
            "stream": False,
        }
        if tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        k: t[k] for k in ("name", "description", "parameters")
                    },
                }
                for t in tools
            ]
        try:
            async with httpx.AsyncClient(timeout=150, trust_env=False) as client:
                res = await client.post(
                    f"http://127.0.0.1:{self.port}/api/chat", json=body
                )
                res.raise_for_status()
                msg = res.json()["message"]
                calls = msg.get("tool_calls") or []
                output = [
                    {
                        "type": "function_call",
                        "call_id": uuid4().hex,
                        "name": c["function"]["name"],
                        "arguments": json.dumps(
                            c["function"]["arguments"], ensure_ascii=False
                        ),
                    }
                    for c in calls
                ]
                if (
                    not output
                    and isinstance(msg.get("content"), str)
                    and msg["content"].strip()
                ):
                    output.append(
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": msg["content"]}
                            ],
                        }
                    )
                if not output:
                    raise ServiceError("empty_response")
        except httpx.HTTPStatusError as exc:
            raise ServiceError(
                "local_model_missing"
                if exc.response.status_code == 404
                else "local_request_rejected"
            ) from exc
        except (
            httpx.HTTPError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
        ) as exc:
            raise ServiceError("local_model_unavailable") from exc
        self.verified.add("inference")
        if image:
            self.verified.add("vision")
        return output


def selected_provider():
    selection = os.getenv("AGATA_BRAIN", "chatgpt").strip().lower()
    if selection == "chatgpt":
        return Subscription()
    if selection == "ollama":
        return Ollama()
    raise ValueError("AGATA_BRAIN должен быть chatgpt или ollama.")
