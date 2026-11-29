import asyncio
import json
import subprocess
import time
from unittest.mock import AsyncMock, Mock

import pytest

from telegram_agata import (
    debian_neighbors,
    desktop_actions,
    network_clients,
    server_monitor,
)


def owner_message(text, **fields):
    return {"text": text, "owner_typed": True, "sent_at": int(time.time()), **fields}


def test_network_routes_fresh_private_owner_requests(monkeypatch):
    read = Mock(return_value=("success", "Соседи Windows"))
    checkpoint = Mock()
    observe = Mock()
    monkeypatch.setattr(desktop_actions, "network_clients_reply", read)
    question = "Посмотри какие устройства подключены к сети"
    for text in (
        question,
        "/network",
        "Агаточка, покажи список устройств в моей домашней сети!",
    ):
        assert desktop_actions.desktop_tool_for(text) == "network_clients"
        result = asyncio.run(
            desktop_actions.desktop_action_reply(
                [owner_message(text)],
                checkpoint=checkpoint,
                observe=observe,
            )
        )
        assert result == {"text": "Соседи Windows"}

    for fields in (
        {"owner_typed": False},
        {"indirect": True},
        {"attachments": [{}]},
        {"sent_at": 0},
    ):
        blocked = asyncio.run(
            desktop_actions.desktop_action_reply([owner_message(question, **fields)])
        )
        assert blocked["text"] != "Соседи Windows"
    for text in (
        f"Вот цитата: «{question}»",
        f"{question} соседа",
        "/network 192.0.2.1",
        f"{question} каждую минуту",
    ):
        assert (
            asyncio.run(desktop_actions.desktop_action_reply([owner_message(text)]))
            is None
        )
    assert read.call_count == checkpoint.call_count == observe.call_count == 3
    checkpoint.assert_called_with(True)
    observe.assert_called_with("network_clients", "success")


@pytest.mark.asyncio
async def test_full_network_routes_only_direct_recent_requests(monkeypatch):
    read = AsyncMock(return_value=("success", "Таблицы Windows и Debian"))
    monkeypatch.setattr(desktop_actions, "full_network_reply", read)
    observe = Mock()
    question = "Сделай полный анализ сети через сервер по SSH"
    for text in ("/network full", question, "Проверь устройства в сети через Debian"):
        assert desktop_actions.desktop_tool_for(text) == "network_full"
        result = await desktop_actions.desktop_action_reply([owner_message(text)], observe=observe)
        assert result == {"text": "Таблицы Windows и Debian"}
    for fields in ({"owner_typed": False}, {"indirect": True}, {"sent_at": 0}):
        result = await desktop_actions.desktop_action_reply([owner_message(question, **fields)])
        assert result["text"] != "Таблицы Windows и Debian"
    for text in (f"«{question}»", "/network full другой-сервер", f"{question} каждую минуту"):
        assert await desktop_actions.desktop_action_reply([owner_message(text)]) is None
    assert read.await_count == 3
    observe.assert_called_with("network_full", "success")


@pytest.mark.asyncio
@pytest.mark.parametrize("offline", [False, True])
async def test_full_network_reuses_fixed_ssh_and_keeps_windows_when_offline(monkeypatch, offline):
    monkeypatch.setenv("AGATA_DEBIAN_SSH_TARGET", "enrolled-debian")
    monkeypatch.setattr(server_monitor.shutil, "which", lambda tool: f"test-{tool}")
    monkeypatch.setattr(network_clients, "network_clients_reply", lambda: ("success", "Данные ноутбука"))
    values = {
        "links": [{
            "ifname": "eth0", "ifindex": 2, "link_type": "ether", "flags": ["UP"],
            "addr_info": [{"local": "192.0.2.2", "prefixlen": 24}],
        }],
        "routes": [{"dev": "eth0", "gateway": "192.0.2.1"}],
        "neighbors": [{
            "dev": "eth0", "dst": "192.0.2.1", "lladdr": "02:aa:bb:cc:dd:01", "state": ["REACHABLE"],
        }],
    }
    ssh = Mock(return_value=Mock(stdout=json.dumps(values)))
    if offline:
        ssh.side_effect = subprocess.TimeoutExpired("secret native detail", 8)
    monkeypatch.setattr(server_monitor.subprocess, "run", ssh)

    status, reply = await network_clients.full_network_reply()

    assert "Данные ноутбука" in reply and "Debian по SSH" in reply
    if offline:
        assert status == "partial" and "недоступна по SSH" in reply
        assert "secret native detail" not in reply
    else:
        assert status == "success" and "192.0.2.1 · 02:aa:bb:cc:dd:01 · шлюз" in reply
        assert "Записи Debian относятся к сети сервера" in reply
    ssh.assert_called_once()
    args, options = ssh.call_args
    assert args[0][-4:] == ["enrolled-debian", "python3", "-I", "-"]
    assert {"BatchMode=yes", "StrictHostKeyChecking=yes", "ClearAllForwardings=yes", "ForwardAgent=no"} <= set(args[0])
    assert options["input"] == debian_neighbors.PROBE and options["timeout"] == 8


def test_network_output_groups_valid_on_link_neighbors_and_labels_cached_entries():
    def neighbor(ip, mac, state="Reachable", index=3):
        return {
            "IPAddress": ip,
            "LinkLayerAddress": mac,
            "State": state,
            "InterfaceIndex": index,
        }

    snapshot = {
        "interfaces": [{"ifIndex": 3, "Name": "Wi-Fi"}],
        "gateways": [{"InterfaceIndex": 3, "NextHop": "192.0.2.1"}],
        "addresses": [
            {"InterfaceIndex": 3, "IPAddress": "192.0.2.3", "PrefixLength": 24},
            {"InterfaceIndex": 3, "IPAddress": "fe80::3", "PrefixLength": 64},
        ],
        "neighbors": [
            neighbor("192.0.2.1", "02-AA-BB-CC-DD-01"),
            neighbor("fe80::1%3", "02:AA:BB:CC:DD:01", "Stale"),
            neighbor("192.0.2.20", "02-AA-BB-CC-DD-20", "Stale"),
            neighbor("192.0.2.0", "02-AA-BB-CC-DD-03", "Permanent"),
            neighbor("192.0.2.3", "02-AA-BB-CC-DD-03", "Permanent"),
            neighbor("192.0.2.255", "ff-ff-ff-ff-ff-ff", "Permanent"),
            neighbor("192.0.2.42", "02-AA-BB-CC-DD-42", "Unreachable"),
            neighbor("192.0.2.75", None, "Incomplete"),
            neighbor("192.0.2.76", "00-00-00-00-00-00", "Permanent"),
            neighbor("192.0.2.90", "02-AA-BB-CC-DD-90", index=8),
            neighbor("198.51.100.1", "02-AA-BB-CC-DD-04"),
            neighbor("ff02::1", "33-33-00-00-00-01", "Permanent"),
        ],
    }
    outcome, text = network_clients._summarize(snapshot)
    assert outcome == "success"
    assert [line for line in text.splitlines() if line.startswith("•")] == [
        "• Wi-Fi · 192.0.2.1, fe80::1 · 02:aa:bb:cc:dd:01 · шлюз · достижимо по данным Windows",
        "• Wi-Fi · 192.0.2.20 · 02:aa:bb:cc:dd:20 · запись в кэше",
    ]
    assert "Список клиентов можно сверить в панели роутера" in text
    snapshot["neighbors"] = []
    assert network_clients._summarize(snapshot)[0] == "empty"
    snapshot["interfaces"] = []
    assert "маршрутом по умолчанию" in network_clients._summarize(snapshot)[1]


@pytest.mark.parametrize(
    "error", [subprocess.TimeoutExpired("powershell", 8), OSError("private detail")]
)
def test_network_errors_stay_local_and_generic(monkeypatch, error):
    monkeypatch.setattr(network_clients.sys, "platform", "win32")
    monkeypatch.setattr(network_clients, "network_clients_available", lambda: True)
    monkeypatch.setattr(network_clients, "_snapshot", Mock(side_effect=error))
    assert network_clients.network_clients_reply() == (
        "unavailable",
        "Не удалось прочитать таблицу сетевых соседей Windows.",
    )


def test_network_collection_is_windows_only(monkeypatch):
    monkeypatch.setattr(network_clients.sys, "platform", "linux")
    snapshot = Mock()
    monkeypatch.setattr(network_clients, "_snapshot", snapshot)
    assert network_clients.network_clients_available() is False
    assert network_clients.network_clients_reply()[0] == "unavailable"
    snapshot.assert_not_called()
