"""Sample explicitly configured owner signals. Camera and BLE evidence contain no identity."""

import asyncio
import ctypes
import hashlib
import ipaddress
import os
import re
import socket
from ctypes import wintypes


def mac(value):
    if not isinstance(value, str) or not re.fullmatch(
        r"(?:[0-9a-fA-F]{2}[:-]){5}[0-9a-fA-F]{2}", value
    ):
        raise ValueError("Нужен MAC-адрес авторизованного телефона.")
    return value.replace("-", ":").upper()


def wifi_config(config):
    if not config:
        return None
    ip = ipaddress.IPv4Address(config["ip"])
    if not any(ip in net for net in _LAN):
        raise ValueError("Телефон должен иметь адрес домашней сети.")
    if "home_network" in config and not re.fullmatch(
        r"[0-9a-f]{64}", str(config["home_network"])
    ):
        raise ValueError("Нужна действительная привязка домашней сети.")
    address = mac(config["mac"])
    if address == "00:00:00:00:00:00" or int(address[:2], 16) & 1:
        raise ValueError("Нужен индивидуальный MAC-адрес Wi-Fi телефона.")
    return str(ip), address


_LAN = tuple(
    ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
)


def _is_gateway(ip, index):
    """Reject the router even when its SSID settings were copied in place of the phone's."""

    class Route(ctypes.Structure):
        _fields_ = [
            ("destination", wintypes.DWORD),
            ("mask", wintypes.DWORD),
            ("policy", wintypes.DWORD),
            ("gateway", wintypes.DWORD),
            ("interface", wintypes.DWORD),
            ("details", wintypes.DWORD * 9),
        ]

    get_routes = ctypes.windll.iphlpapi.GetIpForwardTable
    size = wintypes.DWORD()
    if (
        get_routes(None, ctypes.byref(size), False) != 122
        or not 4 <= size.value <= 2**22
    ):
        return None
    table = ctypes.create_string_buffer(size.value)
    if get_routes(table, ctypes.byref(size), False):
        return None
    count = wintypes.DWORD.from_buffer(table).value
    if 4 + ctypes.sizeof(Route) * count > len(table):
        return None
    rows = (Route * count).from_buffer(table, 4)
    addr = int.from_bytes(socket.inet_aton(ip), "little")
    return any(
        row.interface == index and row.gateway == addr and row.mask == 0 for row in rows
    )


def _wlan_fingerprint(ip):
    """Fingerprint the connected Wi-Fi profile on the exact interface routing this address."""

    class Guid(ctypes.Structure):
        _fields_ = [("octets", ctypes.c_ubyte * 16)]

    class Connection(ctypes.Structure):
        _fields_ = [
            ("state", wintypes.DWORD),
            ("mode", wintypes.DWORD),
            ("profile", wintypes.WCHAR * 256),
            ("ssid_length", wintypes.DWORD),
            ("ssid", ctypes.c_ubyte * 32),
        ]

    helper = ctypes.windll.iphlpapi
    index, luid, guid = wintypes.DWORD(), ctypes.c_uint64(), Guid()
    if (
        helper.GetBestInterface(
            int.from_bytes(socket.inet_aton(ip), "little"), ctypes.byref(index)
        )
        or _is_gateway(ip, index.value) is not False
        or helper.ConvertInterfaceIndexToLuid(index, ctypes.byref(luid))
        or helper.ConvertInterfaceLuidToGuid(ctypes.byref(luid), ctypes.byref(guid))
    ):
        return None
    wlan = ctypes.windll.wlanapi
    handle, version = wintypes.HANDLE(), wintypes.DWORD()
    if wlan.WlanOpenHandle(2, None, ctypes.byref(version), ctypes.byref(handle)):
        return None
    data, size = ctypes.c_void_p(), wintypes.DWORD()
    try:
        # wlan_intf_opcode_current_connection, valid only on a WLAN interface.
        if wlan.WlanQueryInterface(
            handle,
            ctypes.byref(guid),
            7,
            None,
            ctypes.byref(size),
            ctypes.byref(data),
            None,
        ):
            return None
        if not data or size.value < ctypes.sizeof(Connection):
            return None
        connection = ctypes.cast(data, ctypes.POINTER(Connection)).contents
        if connection.state != 1 or not 1 <= connection.ssid_length <= 32:
            return None
        identity = (
            bytes(guid.octets)
            + bytes(connection.ssid[: connection.ssid_length])
            + connection.profile.encode("utf-8")
        )
        return hashlib.sha256(identity).hexdigest()
    finally:
        if data:
            wlan.WlanFreeMemory(data)
        wlan.WlanCloseHandle(handle, None)


def wifi_binding(ip):
    """Get a direct same-subnet route and its Wi-Fi network, without transmitting a datagram."""
    if os.name != "nt":
        return None
    import psutil

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as route:
            route.connect((ip, 9))
            source = route.getsockname()[0]
        dest = ipaddress.IPv4Address(ip)
        on_link = any(
            dest in ipaddress.IPv4Network((source, entry.netmask), strict=False)
            for entries in psutil.net_if_addrs().values()
            for entry in entries
            if entry.family == socket.AF_INET
            and entry.address == source
            and entry.netmask
        )
        network = _wlan_fingerprint(ip) if on_link and str(dest) != source else None
        return (network, source) if network else None
    except (OSError, ValueError):
        return None


def _arp(ip, source):
    address = int.from_bytes(socket.inet_aton(ip), "little")
    buffer = (ctypes.c_ubyte * 8)()
    size = wintypes.ULONG(8)
    local_addr = int.from_bytes(socket.inet_aton(source), "little") if source else 0
    result = ctypes.windll.iphlpapi.SendARP(
        address, local_addr, ctypes.byref(buffer), ctypes.byref(size)
    )
    if result == 0 and size.value == 6:
        return bytes(buffer[:6]).hex(":").upper()
    return False if result in (31, 67) else None


def wifi(config):
    if os.name != "nt":
        return None
    ip, expected = wifi_config(config)
    source = None
    if "home_network" in config:
        binding = wifi_binding(ip)
        if not binding or binding[0] != config["home_network"]:
            return None
        source = binding[1]
    actual = _arp(ip, source)
    return actual == expected if isinstance(actual, str) else actual


def desktop():
    if os.name != "nt":
        return None, None
    from vision.windows_desktop import interactive_desktop_available

    available = interactive_desktop_available()
    if not available:
        return False, False

    class LastInput(ctypes.Structure):
        _fields_ = [("size", wintypes.UINT), ("tick", wintypes.DWORD)]

    info = LastInput()
    info.size = ctypes.sizeof(info)
    if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(info)):
        return True, None
    idle_ms = (ctypes.windll.kernel32.GetTickCount() - info.tick) & 0xFFFFFFFF
    return True, idle_ms < 45000


class Sensors:
    def __init__(self, settings):
        self.settings = settings
        self.misses = {}
        self.classic_seen_connected = False

    def confirmed(self, name, value):
        self.misses[name] = self.misses.get(name, 0) + 1 if value is False else 0
        return None if value is False and self.misses[name] < 3 else value

    async def sample(self):
        settings = self.settings
        values = {}
        available = None
        if settings.get("windows_session", True):
            available, values["session"] = await asyncio.to_thread(desktop)
        if settings.get("wifi"):
            value = await asyncio.to_thread(wifi, settings["wifi"])
            values["wifi"] = self.confirmed("wifi", value)
        if (
            settings.get("bluetooth")
            and settings.get("bluetooth_transport") == "paired_classic"
        ):
            from .phone import classic_presence

            value = await classic_presence(settings["bluetooth"])
            if value is True:
                self.classic_seen_connected = True
            # Many nearby phones keep Classic disconnected until Phone Link uses a service.
            # No successful link in this observation session means there is no baseline.
            observation = value if self.classic_seen_connected else None
            values["bluetooth"] = self.confirmed("bluetooth", observation)
        elif settings.get("bluetooth"):
            try:
                from bleak import BleakScanner

                device = await BleakScanner.find_device_by_address(
                    mac(settings["bluetooth"]), timeout=4
                )
                values["bluetooth"] = self.confirmed("bluetooth", device is not None)
            except Exception:  # noqa: BLE001 - radio backend failure means unknown presence
                values["bluetooth"] = None
        return available, values
