import asyncio
import base64
import os
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from ambient import telegram


def client(root):
    return SimpleNamespace(
        root=root,
        owner=101,
        check=lambda: None,
        client=SimpleNamespace(
            connection_ready=True, authorized=True, request=AsyncMock()
        ),
    )


def notice():
    return {
        "epoch": 123456,
        "text": "Событие теста",
        "expires_at": time.time() + 9,
        "image": base64.b64encode(b"\xff\xd8\xffsynthetic").decode(),
    }


def fake_spool(folder, data):
    path = folder / "agata-fixture.jpg"
    path.write_bytes(data)
    return path


@pytest.mark.parametrize(
    "change",
    ["expired", "offline", "missing_expiry", "stop_during_check", "owner_changed"],
)
def test_stale_or_revoked_photo_never_spooled(tmp_path, monkeypatch, change):
    bridge, n = client(tmp_path), notice()
    if change == "expired":
        n["expires_at"] = time.time() - 1
    if change == "missing_expiry":
        del n["expires_at"]
    if change == "offline":
        bridge.client.connection_ready = False

    async def valid(*args):
        if change == "stop_during_check":
            telegram.urgent_stop(tmp_path, "Отключи наблюдение")
        if change == "owner_changed":
            bridge.owner += 1
        return {"valid": True}

    monkeypatch.setattr(telegram, "call", valid)
    monkeypatch.setattr(
        telegram, "_spool", lambda *_: pytest.fail("written after revocation")
    )
    asyncio.run(telegram.deliver(bridge, n, tmp_path))
    bridge.client.request.assert_not_called()


def test_photo_revalidated_revoked_after_spooling(tmp_path, monkeypatch):
    bridge = client(tmp_path)
    grant = AsyncMock(side_effect=[{"valid": True}, {"valid": False}])
    monkeypatch.setattr(telegram, "call", grant)
    monkeypatch.setattr(telegram, "_spool", fake_spool)
    asyncio.run(telegram.deliver(bridge, notice(), tmp_path))
    assert grant.await_count == 2
    bridge.client.request.assert_not_called()
    assert not list(tmp_path.glob("*.jpg"))


@pytest.mark.parametrize("setting", ["photos", "notify"])
def test_urgent_owner_revocation_precedes_queued_llm_work(
    tmp_path, monkeypatch, setting
):
    monkeypatch.setenv("TELEGRAM_OWNER_USER_ID", "101")
    telegram.urgent_stop(tmp_path, "/ambient " + setting + " off")
    bridge = client(tmp_path)
    monkeypatch.setattr(telegram, "call", AsyncMock(return_value={"valid": True}))
    monkeypatch.setattr(telegram, "_spool", lambda *_: pytest.fail("revoked"))
    asyncio.run(telegram.deliver(bridge, notice(), tmp_path))
    assert not bridge.client.request.called
    assert telegram._can_send(bridge, 101, time.time() + 5, False) is (
        setting == "photos"
    )
    bridge.owner = 102
    assert telegram._can_send(bridge, 102, time.time() + 5, True)


@pytest.mark.parametrize("mode", ["complete", "timeout", "cancel", "revoke_pending"])
def test_photo_is_removed_at_completion_or_cancellation(tmp_path, monkeypatch, mode):
    bridge = client(tmp_path)
    n = notice()
    grant = AsyncMock(side_effect=[{"valid": True}, {"valid": True}, {"valid": False}])
    monkeypatch.setattr(telegram, "call", grant)
    monkeypatch.setattr(telegram, "_spool", fake_spool)
    calls = []

    async def req(method, **kwargs):
        calls.append(method)
        if method == "deleteMessages":
            assert kwargs["message_ids"] == [735] and kwargs["chat_id"] == 101
            return {"@type": "ok"}
        assert method == "sendMessage" and kwargs["chat_id"] == bridge.owner
        path = Path(kwargs["input_message_content"]["photo"]["path"])
        assert path.read_bytes().endswith(b"synthetic")
        if mode == "timeout":
            raise TimeoutError
        if mode == "cancel":
            raise asyncio.CancelledError
        if mode == "complete":
            return {"@type": "message", "chat_id": 101, "id": 90001}
        return {
            "@type": "message",
            "chat_id": 101,
            "id": 735,
            "is_outgoing": True,
            "sending_state": {"@type": "messageSendingStatePending"},
        }

    bridge.client.request = req
    if mode in ("cancel", "timeout"):
        with pytest.raises(
            asyncio.CancelledError if mode == "cancel" else TimeoutError
        ):
            asyncio.run(telegram.deliver(bridge, n, tmp_path))
    else:
        asyncio.run(telegram.deliver(bridge, n, tmp_path))
    assert calls == (
        ["sendMessage", "deleteMessages"]
        if mode == "revoke_pending"
        else ["sendMessage"]
    )
    assert not list(tmp_path.glob("*.jpg"))


def test_sweeper_removes_orphans_on_restart_and_only_ambient_sources(tmp_path):
    folder = tmp_path / "private"
    folder.mkdir(mode=0o700)
    old = fake_spool(folder, b"expired")
    fresh = folder / "agata-recent.jpg"
    unrelated = folder / "owner-photo.jpg"
    fresh.touch()
    unrelated.touch()
    now = time.time()
    os.utime(old, (now - 65, now - 65))
    telegram._sweep(folder, now=now)
    assert not old.exists() and fresh.exists()
    telegram._sweep(folder, now=now, all_files=True)
    assert not fresh.exists() and unrelated.exists()


def test_encrypted_storage_unavailable_delivers_only_text(tmp_path, monkeypatch):
    bridge = client(tmp_path)

    def no_storage(*args):
        raise OSError("EFS unavailable")

    monkeypatch.setattr(telegram, "_spool", no_storage)
    grant = AsyncMock(return_value={"valid": True})
    monkeypatch.setattr(telegram, "call", grant)
    asyncio.run(telegram.deliver(bridge, notice(), tmp_path))
    assert (
        bridge.client.request.await_args.kwargs["input_message_content"]["@type"]
        == "inputMessageText"
    )
    assert grant.await_args.args[3]["photo"] is False
    assert not list(tmp_path.glob("*.jpg"))
