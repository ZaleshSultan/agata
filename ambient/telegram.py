"""Adapter for Kuni's already verified private owner chat."""

import asyncio
import base64
import ctypes
import logging
import os
import stat
import tempfile
import time
from pathlib import Path

from .commands import HELP, parse
from .ipc import call, directory, owner_id
from .switches import mark_stop


def urgent_stop(home, text):
    intent = parse(text)
    if intent and intent[0] in {"photos off", "notify off"}:
        owner = owner_id()
        if owner.isascii() and owner.isdecimal() and int(owner) > 0:
            area = directory(home, owner)
            mark_stop(area / (intent[0].split()[0] + ".stop"))
    if intent and intent[0] in {"privacy", "off"}:
        path = home / "private" / "ambient"
        mark_stop(
            path / ("privacy.stop" if intent[0] == "privacy" else "observation.stop")
        )


async def command(home, event, direct, *, desktop=False):
    messages = event["messages"]
    parsed = parse("\n".join(m.get("text", "") or "" for m in messages))
    if not parsed:
        return None
    owner = owner_id()
    if (
        not direct
        or not owner.isdecimal()
        or (not desktop and event.get("chat_id") != int(owner))
    ):
        return {"text": "Нужна прямая команда владельца."}
    sent = messages[-1].get("sent_at")
    if type(sent) is not int or not -5 <= time.time() - sent < 60:
        return {"text": "Команда устарела. Напиши её ещё раз."}
    op, args = parsed
    if op == "help":
        return {"text": HELP}
    if event.get("checkpoint"):
        event["checkpoint"](False)
    try:
        result = await call(
            home,
            owner,
            op,
            {
                **args,
                "_sent_at": sent,
                "_channel": "desktop" if desktop else "telegram",
                "_message_id": messages[-1].get("id"),
            },
        )
        return {
            "text": result.get("text")
            or result.get("error", "Нет подтверждения от службы.")
        }
    except (OSError, TimeoutError, ValueError, EOFError):
        return {
            "text": "Служба наблюдения не подтвердила команду. Проверь /ambient status."
        }


def _private_folder(folder):
    info = folder.lstat()
    return (
        stat.S_ISDIR(info.st_mode)
        and folder.resolve() == folder.absolute()
        and (
            os.name == "nt" or (info.st_uid == os.getuid() and not info.st_mode & 0o077)
        )
    )


def _spool(folder, data):
    if not data.startswith(b"\xff\xd8\xff") or len(data) > 2 * 1024**2:
        raise ValueError("Invalid JPEG attachment")
    if os.name != "nt":
        # /dev/shm can be unmounted or replaced by a regular disk directory.
        mounts = Path("/proc/self/mountinfo").read_text().splitlines()
        if folder.parent != Path("/dev/shm") or not any(
            m.split()[4] == "/dev/shm"
            and m.partition(" - ")[2].split()[0] in {"tmpfs", "ramfs"}
            for m in mounts
        ):
            raise OSError("Private RAM filesystem unavailable")
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not _private_folder(folder):
        raise OSError("Private upload directory unavailable")
    fd, name = tempfile.mkstemp(suffix=".jpg", prefix="agata-", dir=folder)
    path = Path(name)
    try:
        if os.name == "nt":
            os.close(fd)
            if not ctypes.windll.advapi32.EncryptFileW(str(path)):
                raise OSError("EFS unavailable")
            with path.open("r+b") as stream:
                info = os.fstat(stream.fileno())
                if not info.st_file_attributes & stat.FILE_ATTRIBUTE_ENCRYPTED:
                    raise OSError("EFS not active")
                stream.write(data)
        else:
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
        return path
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def _sweep(folder, *, now, all_files=False):
    try:
        if not _private_folder(folder):
            return
    except OSError:
        return
    for p in folder.glob("agata-*.jpg"):
        try:
            if all_files or p.lstat().st_mtime <= now - 60:
                p.unlink(missing_ok=True)
        except OSError:
            continue


async def delivery_loop(bridge):
    owner = str(bridge.owner)
    folder = (
        directory(bridge.root, owner) / "uploads"
        if os.name == "nt"
        else Path("/dev/shm") / f"agata-{os.getuid()}-{owner}"
    )
    # The verified bridge holds Kuni's exclusive session lock. Previous uploads cannot resume.
    _sweep(folder, now=time.time(), all_files=True)
    try:
        while True:
            try:
                _sweep(folder, now=time.time())
                bridge.check()
                if (
                    bridge.client.connection_ready is True
                    and (directory(bridge.root, owner) / "ambient.sqlite3").exists()
                ):
                    async with asyncio.timeout(5):
                        notice = await call(bridge.root, owner, "notice")
                    if notice.get("text"):
                        await deliver(bridge, notice, folder)
            except (OSError, ValueError, TimeoutError, EOFError):
                pass
            except Exception as exc:  # noqa: BLE001 - TDLib/IPC are independent fault domains
                logging.getLogger(__name__).debug(
                    "Ambient delivery unavailable (%s)", type(exc).__name__
                )
            await asyncio.sleep(3)
    finally:
        _sweep(folder, now=time.time(), all_files=True)


def _can_send(bridge, owner, expires, photo=False):
    area = directory(bridge.root, owner)
    return (
        owner == bridge.owner
        and bridge.client.connection_ready is True
        and 0 < expires - time.time() <= 31
        and not (area.parent / "privacy.stop").exists()
        and not (area.parent / "observation.stop").exists()
        and not (area / "notify.stop").exists()
        and not (photo and (area / "photos.stop").exists())
    )


async def _permitted(bridge, owner, lease):
    bridge.check()
    if not _can_send(bridge, owner, lease["expires_at"], lease["photo"]):
        return False
    async with asyncio.timeout(min(3, lease["expires_at"] - time.time())):
        answer = await call(bridge.root, str(owner), "notice_valid", lease)
    bridge.check()
    return answer.get("valid") is True and _can_send(
        bridge, owner, lease["expires_at"], lease["photo"]
    )


async def _pending_photo(bridge, owner, message, lease):
    """Keep the source available only while TDLib still has this exact outgoing upload."""

    def pending(value):
        return (
            value.get("chat_id") == owner
            and value.get("is_outgoing") is True
            and (value.get("sending_state") or {}).get("@type")
            == "messageSendingStatePending"
        )

    if not pending(message) or type(message.get("id")) is not int:
        return
    temporary = message["id"]
    finished = False
    try:
        while await _permitted(bridge, owner, lease):
            await asyncio.sleep(min(0.5, max(0, lease["expires_at"] - time.time())))
            try:
                current = await bridge.client.request(
                    "getMessage", chat_id=owner, message_id=temporary, timeout=1
                )
            except Exception as exc:
                if getattr(exc, "code", None) == 404:
                    finished = True
                    return
                raise
            if current.get("id") != temporary or not pending(current):
                finished = True
                return
    finally:
        # Final IDs differ from pending IDs. Never address a final message for cancellation.
        if not finished and bridge.owner == owner and bridge.client.authorized:
            async with asyncio.timeout(1):
                await bridge.client.request(
                    "deleteMessages",
                    chat_id=owner,
                    message_ids=[temporary],
                    revoke=False,
                    timeout=1,
                )


async def deliver(bridge, notice, folder):
    owner = bridge.owner
    expires = notice.get("expires_at")
    if type(expires) not in (int, float) or not _can_send(bridge, owner, expires):
        return
    text = notice["text"]
    content = {
        "@type": "inputMessageText",
        "text": {"@type": "formattedText", "text": text},
    }
    path = None
    lease = {
        "epoch": notice["epoch"],
        "photo": bool(notice.get("image")),
        "expires_at": expires,
    }
    try:
        if not await _permitted(bridge, owner, lease):
            return
        if lease["photo"]:
            try:
                path = _spool(folder, base64.b64decode(notice["image"], validate=True))
                content = {
                    "@type": "inputMessagePhoto",
                    "photo": {"@type": "inputFileLocal", "path": str(path)},
                    "caption": {"@type": "formattedText", "text": text},
                }
            except (OSError, ValueError):
                lease["photo"] = False
            if not await _permitted(bridge, owner, lease):
                return
        async with asyncio.timeout(min(8, expires - time.time())):
            sent = await bridge.client.request(
                "sendMessage",
                chat_id=owner,
                options={"@type": "messageSendOptions", "paid_message_star_count": 0},
                input_message_content=content,
                timeout=min(8, expires - time.time()),
            )
        if path and isinstance(sent, dict):
            await _pending_photo(bridge, owner, sent, lease)
    finally:
        if path:
            path.unlink(missing_ok=True)
