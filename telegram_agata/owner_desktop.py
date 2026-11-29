"""Private local text transport. One UTF-8 JSON request and response per line."""

import argparse
import asyncio
import json
import logging
import sys
from contextlib import redirect_stdout

from .entry import App
from .settings import load_settings
from .state import home


async def serve(save_facts, reader, writer):
    load_settings()
    app = App(home(), save_facts=save_facts)
    while line := await asyncio.to_thread(reader.readline):
        try:
            request = json.loads(line)
            if not isinstance(request, dict) or set(request) - {"text", "local_answer", "input_kind"}:
                raise ValueError
            text = request.get("text")
            answer = request.get("local_answer")
            if not isinstance(text, str) or not 0 < len(text.strip()) <= 32000:
                raise ValueError
            if answer is not None and (
                not isinstance(answer, str) or len(answer) > 64000
            ):
                raise ValueError
            origin = {}
            if "input_kind" in request:
                if request["input_kind"] not in ("voice", "text"):
                    raise ValueError
                origin["input_kind"] = request["input_kind"]
            response = await app.owner_request(text=text, local_answer=answer, **origin)
        except (ValueError, TypeError):
            response = {"text": "Не удалось прочитать запрос с ноутбука."}
        except Exception:
            response = {
                "text": "Общая Агата не смогла завершить запрос. Проверь статус подключения."
            }
        writer.write(json.dumps(response, ensure_ascii=False) + "\n")
        writer.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-memory-save", action="store_true")
    options = parser.parse_args()
    for stream in (sys.stdin, sys.stdout):
        stream.reconfigure(encoding="utf-8")
    # Keep the machine-readable stdout channel separate from library diagnostics.
    logging.disable(logging.CRITICAL)
    writer = sys.stdout
    with redirect_stdout(sys.stderr):
        asyncio.run(serve(not options.no_memory_save, sys.stdin, writer))


if __name__ == "__main__":
    main()
