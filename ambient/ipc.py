"""Authenticated and encrypted, boot-scoped loopback IPC. No automatic retries of commands."""

import asyncio
import json
import os
import secrets
import struct
import time
from functools import lru_cache
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken


def directory(home, owner):
    if not str(owner).isascii() or not str(owner).isdecimal() or int(owner) <= 0:
        raise ValueError("Не задан владелец Telegram.")
    return Path(home) / "private" / "ambient" / str(owner)


def owner_id():
    return os.environ.get("TELEGRAM_OWNER_USER_ID", "")


def seal(cipher, value):
    payload = cipher.encrypt(
        json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
    )
    return struct.pack("!I", len(payload)) + payload


async def read_packet(reader, cipher, limit):
    length = struct.unpack("!I", await reader.readexactly(4))[0]
    if not 0 < length <= limit:
        raise ValueError("Invalid IPC frame size")
    token = await reader.readexactly(length)
    return json.loads(cipher.decrypt(token, ttl=30))


class Server:
    def __init__(self, store, handle):
        self.store, self.handle = store, handle
        self.key = Fernet.generate_key()
        self.cipher = Fernet(self.key)
        self.seen = {}
        self.pending = set()

    async def __aenter__(self):
        self.server = await asyncio.start_server(
            self.accept, host="127.0.0.1", port=0, backlog=12
        )
        self.store.set(
            "ipc",
            {"port": self.server.sockets[0].getsockname()[1], "key": self.key.decode()},
        )
        return self

    async def __aexit__(self, *exc):
        self.store.set("ipc", None)
        self.server.close()
        await self.server.wait_closed()
        for task in list(self.pending):
            task.cancel()
        await asyncio.gather(*self.pending, return_exceptions=True)

    async def accept(self, reader, writer):
        if len(self.pending) >= 24:
            writer.close()
            return
        task = asyncio.current_task()
        self.pending.add(task)
        try:
            async with asyncio.timeout(3):
                request = await read_packet(reader, self.cipher, 8192)
            ident = request.get("id")
            if not isinstance(ident, str) or len(ident) != 32:
                return
            now = time.monotonic()
            self.seen = {key: t for key, t in self.seen.items() if t + 65 > now}
            if ident in self.seen or len(self.seen) >= 2048:
                return
            self.seen[ident] = now
            try:
                reply = await self.handle(request["op"], request.get("args", {}))
            except (ValueError, KeyError, TypeError):
                reply = {
                    "error": "Проверь команду, ID, разрешения зоны и настройки сценария."
                }
            except Exception:  # noqa: BLE001 - redact native device and credential-bearing errors at IPC boundary
                reply = {
                    "error": "Компонент недоступен. Проверь состояние локальной службы."
                }
            writer.write(seal(self.cipher, {"id": ident, "reply": reply}))
            await asyncio.wait_for(writer.drain(), 3)
        except (
            InvalidToken,
            ValueError,
            OSError,
            EOFError,
            TimeoutError,
            KeyError,
            TypeError,
            AttributeError,
        ):
            pass
        finally:
            self.pending.discard(task)
            writer.close()


@lru_cache(maxsize=4)
def _store(path):
    from .store import Store

    return Store(path)


async def call(home, owner, op, args=None):
    path = directory(home, owner)
    if not path.is_dir():
        raise ConnectionError("Служба наблюдения ещё не запущена.")
    endpoint = await asyncio.to_thread(lambda: _store(path).get("ipc"))
    if not endpoint:
        raise ConnectionError("Служба наблюдения остановлена.")
    cipher = Fernet(endpoint["key"].encode())
    ident = secrets.token_hex(16)
    async with asyncio.timeout(120 if op in {"room_here", "home", "play_now"} else 25):
        reader, writer = await asyncio.open_connection("127.0.0.1", endpoint["port"])
        try:
            writer.write(seal(cipher, {"id": ident, "op": op, "args": args or {}}))
            await writer.drain()
            response = await read_packet(reader, cipher, 4 * 1024 * 1024)
            if response["id"] != ident:
                raise ValueError("Ответ другой операции.")
            return response["reply"]
        finally:
            writer.close()
            await writer.wait_closed()
