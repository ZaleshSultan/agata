"""Local operator and optional trusted door-sensor interface."""

import argparse
import asyncio
import getpass
import json
import os
import re
import sys
from pathlib import Path

from filelock import FileLock

from telegram_agata.settings import load_settings
from telegram_agata.state import home

from .ipc import Server, call, directory, owner_id
from .store import Store
from .switches import mark_stop


async def serve(root, owner):
    from .runtime import Runtime

    path = directory(root, owner)
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    with FileLock(path / "service.lock", timeout=0):
        store = Store(path)
        runtime = Runtime(root, store, owner)
        try:
            async with Server(store, runtime.handle):
                tasks = [
                    asyncio.create_task(coro)
                    for coro in (runtime.poll(), runtime.guard(), runtime.halt.wait())
                ]
                try:
                    done, _ = await asyncio.wait(
                        tasks, return_when=asyncio.FIRST_COMPLETED
                    )
                    for task in done:
                        task.result()
                finally:
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            await runtime.close()


async def main(args):
    load_settings()
    root, owner = home(), owner_id()
    path = directory(root, owner)
    if args.command == "serve":
        await serve(root, owner)
        return 0
    if args.command == "rtsp-secret":
        if not re.fullmatch(r"AGATA_RTSP_[A-Z0-9_]{1,60}", args.value):
            raise ValueError("AGATA_RTSP_NAME")
        from .camera import validate_source

        address = getpass.getpass("RTSP URL: ")
        os.environ[args.value] = address
        validate_source(
            {"id": "check", "consent": True, "zone": "setup", "rtsp_env": args.value}
        )
        Store(path).set("rtsp:" + args.value, address)
        return 0
    if args.command == "configure":
        from .camera import validate_source
        from .runtime import validate_profile

        profile = validate_profile(
            json.loads(Path(args.value).read_text(encoding="utf-8-sig"))
        )
        store = Store(path)
        for source in profile.get("cameras", []):
            key = source.get("rtsp_env")
            if key and (secret := store.get("rtsp:" + key)):
                os.environ[key] = secret
            validate_source(source)
        with FileLock(path / "service.lock", timeout=0):
            store.set("profile", profile)
        print("Профиль сохранён. Настройки применятся при запуске службы.")
        return 0
    if args.command == "privacy":
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        mark_stop(path.parent / "privacy.stop")
    if args.command == "door" and args.value not in {"open", "closed"}:
        raise ValueError("door open|closed")
    result = await call(
        root,
        owner,
        args.command,
        {"open": args.value == "open"} if args.command == "door" else {},
    )
    print(result.get("text") or result.get("error"))
    return int("error" in result)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description="AGATA Ambient")
    parser.add_argument(
        "command",
        choices=[
            "serve",
            "configure",
            "rtsp-secret",
            "shutdown",
            "status",
            "privacy",
            "unlock",
            "off",
            "away",
            "home",
            "watch",
            "rules",
            "memory",
            "summary",
            "door",
        ],
    )
    parser.add_argument("value", nargs="?", default="")
    try:
        sys.exit(asyncio.run(main(parser.parse_args())))
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, TypeError, TimeoutError, EOFError) as exc:
        print(
            "Операция не подтверждена. Проверь профиль, состояние службы и блокировку.",
            type(exc).__name__,
            file=sys.stderr,
        )
        sys.exit(2)
