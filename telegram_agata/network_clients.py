"""Read local neighbor tables on Windows and the enrolled Debian server."""

import asyncio
import ipaddress
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from . import debian_neighbors, server_monitor

_NETWORK = r"(?:(?:локальной |домашней )?сети|wi[ -]?fi|вай[ -]?фаю?)"
_REQUEST = re.compile(
    rf"(?:(?:(?:посмотри|проверь|чекни|покажи),? (?:мне )?)?"
    rf"какие устройства (?:сейчас )?подключены (?:сейчас )?к (?:моей |нашей )?{_NETWORK}(?: сейчас)?"
    rf"|(?:покажи|выведи|посмотри|проверь) (?:мне )?(?:список (?:подключенных )?устройств|(?:подключенные )?устройства)"
    rf" (?:в|к) (?:моей |нашей )?{_NETWORK}"
    r"|(?:what devices are|(?:show|list|check) (?:the )?devices) (?:connected to|on)"
    r" (?:my |our |the )?(?:local network|network|wi-?fi)"
    r"|желіге қандай құрылғылар қосылған)"
)
_FULL_REQUEST = re.compile(
    rf"(?:сделай|проведи) (?:полный анализ|полную проверку) (?:моей |нашей )?{_NETWORK}"
)
_SSH_SUFFIX = re.compile(
    r",? (?:через (?:мой )?(?:debian(?:[- ]сервер)?|сервер(?: debian)?)(?: по ssh)?|по ssh)$"
)
_POWERSHELL = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$physical = @(Get-NetAdapter -Physical | Where-Object Status -eq 'Up')
$interfaces = @()
$gateways = @()
$addresses = @()
$neighbors = @()
if ($physical.Count) {
    $routes = @(Get-NetRoute -PolicyStore ActiveStore | Where-Object {
        $_.DestinationPrefix -in @('0.0.0.0/0', '::/0') -and $_.InterfaceIndex -in $physical.ifIndex
    } | Select-Object InterfaceIndex, NextHop)
    $interfaces = @($physical | Where-Object ifIndex -in $routes.InterfaceIndex | Select-Object ifIndex, Name)
    if ($interfaces.Count) {
        $indexes = $interfaces.ifIndex
        $gateways = $routes
        $addresses = @(Get-NetIPAddress | Where-Object {
            $_.InterfaceIndex -in $indexes -and $_.AddressState -in @('Preferred', 'Deprecated')
        } | Select-Object InterfaceIndex, IPAddress, PrefixLength)
        $neighbors = @(Get-NetNeighbor | Where-Object { $_.InterfaceIndex -in $indexes } |
            Select-Object InterfaceIndex, IPAddress, LinkLayerAddress, @{Name='State';Expression={[string]$_.State}})
    }
}
ConvertTo-Json -InputObject @{
    interfaces = $interfaces; gateways = $gateways; addresses = $addresses; neighbors = $neighbors
} -Depth 4 -Compress
"""
_MAC = re.compile(r"(?:[0-9a-f]{2}:){5}[0-9a-f]{2}")
_STATES = {"Reachable", "Stale", "Delay", "Probe", "Permanent"}
_SCOPE = "В таблице Windows видны только известные ноутбуку соседи. Список клиентов можно сверить в панели роутера."
_DEBIAN_SCOPE = "Записи Debian относятся к сети сервера. Совпадение с домашней сетью зависит от того, где подключён сервер."
_UNAVAILABLE = "Не удалось прочитать таблицу сетевых соседей Windows."


def network_requested(plain):
    return (
        plain == "/network" or _REQUEST.fullmatch(plain.replace("ё", "е")) is not None
    )


def full_network_requested(plain):
    if plain == "/network full":
        return True
    plain = plain.replace("ё", "е")
    base = _SSH_SUFFIX.sub("", plain)
    return _FULL_REQUEST.fullmatch(base) is not None or (
        base != plain and _REQUEST.fullmatch(base) is not None
    )


def _powershell_path():
    return (
        Path(os.environ.get("SystemRoot", r"C:\Windows"))
        / "System32/WindowsPowerShell/v1.0/powershell.exe"
    )


def network_clients_available():
    return sys.platform == "win32" and _powershell_path().is_file()


def _snapshot():
    result = subprocess.run(
        [
            str(_powershell_path()),
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            _POWERSHELL,
        ],
        capture_output=True,
        encoding="utf-8",
        timeout=8,
        check=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return json.loads(result.stdout)


def _address(row):
    return ipaddress.ip_address(row["IPAddress"].split("%", 1)[0])


def _local_client(address, networks):
    if address.is_multicast or address.is_unspecified or address.is_loopback:
        return False
    return any(
        address in network
        and (
            address.version == 6
            or network.prefixlen >= 31
            or address not in (network.network_address, network.broadcast_address)
        )
        for network in networks
    )


def _summarize(snapshot, source="Windows"):
    adapters = {
        row["ifIndex"]: " ".join(row["Name"].split())[:48]
        for row in snapshot["interfaces"]
    }
    if not adapters:
        return (
            "empty",
            f"{source} не видит активного локального подключения с маршрутом по умолчанию.",
        )
    gateways = {
        (row["InterfaceIndex"], ipaddress.ip_address(row["NextHop"].split("%", 1)[0]))
        for row in snapshot["gateways"]
    }
    local_addresses = set()
    networks = {i: [] for i in adapters}
    for row in snapshot["addresses"]:
        address = _address(row)
        local_addresses.add(address)
        network = ipaddress.ip_network((address, row["PrefixLength"]), strict=False)
        networks[row["InterfaceIndex"]].append(network)

    devices = {}
    for row in snapshot["neighbors"]:
        state = row["State"]
        mac = (row["LinkLayerAddress"] or "").lower().replace("-", ":")
        if (
            state not in _STATES
            or not _MAC.fullmatch(mac)
            or mac == "00:00:00:00:00:00"
            or int(mac[:2], 16) & 1
        ):
            continue
        index = row["InterfaceIndex"]
        address = _address(row)
        if address in local_addresses or not _local_client(
            address, networks.get(index, ())
        ):
            continue
        devices.setdefault((index, mac), {})[address] = state

    scope = _SCOPE if source == "Windows" else _DEBIAN_SCOPE
    if not devices:
        return (
            "empty",
            f"{source} пока не видит соседних устройств в таблице локальной сети.\n" + scope,
        )

    lines = [f"Устройства в таблице соседей {source}:"]
    for (index, mac), addresses in sorted(devices.items())[:24]:
        ordered = sorted(
            addresses,
            key=lambda ip: (addresses[ip] != "Reachable", ip.version, int(ip)),
        )
        ip_list = ", ".join(str(ip) for ip in ordered[:3])
        if len(ordered) > 3:
            ip_list += f" и ещё {len(ordered) - 3}"
        status = (
            f"достижимо по данным {source}"
            if addresses[ordered[0]] == "Reachable"
            else "запись в кэше"
        )
        gateway = (
            " · шлюз"
            if any((index, address) in gateways for address in addresses)
            else ""
        )
        lines.append(f"• {adapters[index]} · {ip_list} · {mac}{gateway} · {status}")
    if len(devices) > 24:
        lines.append(f"Ещё записей по MAC-адресам — {len(devices) - 24}.")
    lines += ["", scope]
    return "success", "\n".join(lines)


def network_clients_reply():
    if sys.platform != "win32":
        return (
            "unavailable",
            "Таблица сетевых соседей доступна в запущенной на Windows Агате.",
        )
    if not network_clients_available():
        return "unavailable", _UNAVAILABLE
    try:
        return _summarize(_snapshot())
    except (
        KeyError,
        TypeError,
        ValueError,
        AttributeError,
        OSError,
        subprocess.SubprocessError,
    ):
        return "unavailable", _UNAVAILABLE


async def _debian_network_reply():
    endpoint = server_monitor.ssh_endpoint()
    if endpoint is None:
        return "unavailable", "Для Debian ещё не настроено SSH-подключение."
    try:
        data = await server_monitor.read_probe(endpoint, debian_neighbors.PROBE)
        return _summarize(debian_neighbors.normalize(data), source="Debian")
    except (subprocess.SubprocessError, OSError, ValueError):
        return (
            "unavailable",
            "Таблица соседей Debian недоступна по SSH. Для этого подключения нужен доступ к серверу, например через Tailscale.",
        )


async def full_network_reply():
    (local_status, local), (server_status, server) = await asyncio.gather(
        asyncio.to_thread(network_clients_reply), _debian_network_reply()
    )
    if local_status == server_status:
        status = local_status
    elif "unavailable" in (local_status, server_status):
        status = "partial"
    else:
        status = "success"
    return status, f"Windows\n{local}\n\nDebian по SSH\n{server}"
