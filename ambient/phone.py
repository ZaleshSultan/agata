"""Enroll the owner's Galaxy from authenticated Windows pairing and the phone's Wi-Fi settings."""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import os
import re
import subprocess
import sys
from ctypes import wintypes
from pathlib import Path


class _DeviceInfo(ctypes.Structure):
    _fields_ = [
        ("size", wintypes.DWORD),
        ("address", ctypes.c_uint64),
        ("device_class", wintypes.ULONG),
        ("connected", wintypes.BOOL),
        ("remembered", wintypes.BOOL),
        ("authenticated", wintypes.BOOL),
        ("last_seen", wintypes.WORD * 8),
        ("last_used", wintypes.WORD * 8),
        ("name", wintypes.WCHAR * 248),
    ]


def classic_state(address):
    """Read the OS link state for one authenticated Bluetooth Classic peer. No device inquiry."""
    if os.name != "nt":
        return None
    from .sensors import mac

    info = _DeviceInfo(
        size=ctypes.sizeof(_DeviceInfo), address=int(mac(address).replace(":", ""), 16)
    )
    query = ctypes.WinDLL("bthprops.cpl").BluetoothGetDeviceInfo
    query.argtypes = [wintypes.HANDLE, ctypes.POINTER(_DeviceInfo)]
    query.restype = wintypes.DWORD
    if query(None, ctypes.byref(info)) or not (info.remembered and info.authenticated):
        return None
    return bool(info.connected)


async def _uncached_classic_probe(address):
    """Issue a targeted SDP query to this already-paired phone. Do not open data services."""
    from winrt.windows.devices.bluetooth import (
        BluetoothCacheMode,
        BluetoothDevice,
        BluetoothError,
    )

    async with asyncio.timeout(7):
        device = await BluetoothDevice.from_bluetooth_address_async(
            int(address.replace(":", ""), 16)
        )
        if not device:
            return None
        try:
            result = await device.get_rfcomm_services_with_cache_mode_async(
                BluetoothCacheMode.UNCACHED
            )
            if result.error == BluetoothError.SUCCESS and len(result.services) > 0:
                return True
            return (
                False if result.error == BluetoothError.DEVICE_NOT_CONNECTED else None
            )
        finally:
            device.close()


async def _classic_native(address):
    try:
        connected = await asyncio.to_thread(classic_state, address)
        if connected is not False:
            return connected
        return await _uncached_classic_probe(address)
    except (OSError, ImportError, RuntimeError, TimeoutError):
        return None


async def classic_presence(address):
    """Keep a stuck native Windows Bluetooth driver from holding other sensor results."""
    if os.name != "nt":
        return None
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "ambient.phone",
        "_sample-classic",
        cwd=Path(__file__).resolve().parents[1],
        creationflags=subprocess.CREATE_NO_WINDOW,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        async with asyncio.timeout(8):
            output, _ = await process.communicate(address.encode("ascii"))
        return (
            {b"present": True, b"absent": False}.get(output.strip())
            if process.returncode == 0
            else None
        )
    except (TimeoutError, OSError):
        return None
    finally:
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            await process.wait()


def paired_s23():
    """Only read pairing metadata for names matching S23+ or its SM-S916 model family."""
    import winreg

    found = []
    with winreg.OpenKey(
        winreg.HKEY_LOCAL_MACHINE,
        r"SYSTEM\CurrentControlSet\Services\BTHPORT\Parameters\Devices",
    ) as peers:
        for index in range(winreg.QueryInfoKey(peers)[0]):
            key = winreg.EnumKey(peers, index)
            try:
                with winreg.OpenKey(peers, key) as peer:
                    value = winreg.QueryValueEx(peer, "Name")[0]
            except OSError:
                continue
            name = (
                bytes(value).decode("utf-8", "replace")
                if isinstance(value, bytes)
                else str(value)
            )
            if not re.search(
                r"(?:\bS23\s*(?:\+|Plus\b)|\bSM-S916)", name, re.IGNORECASE
            ):
                continue
            if not re.fullmatch("[0-9a-fA-F]{12}", key):
                continue
            address = ":".join(key[i : i + 2] for i in range(0, 12, 2)).upper()
            if classic_state(address) is not None:
                found.append(address)
    return found


def merge_sensors(store, changes):
    """Atomically patch only radio enrollment fields in the current encrypted owner profile."""
    key, aad = store.token("profile"), "state:profile"
    with store.db(write=True) as db:
        row = db.execute("SELECT body FROM local_state WHERE key=?", (key,)).fetchone()
        profile = store.read(row[0], aad) if row else {}
        profile.setdefault("sensors", {}).update(changes)
        db.execute(
            "INSERT OR REPLACE INTO local_state VALUES (?,?)",
            (key, store.seal(profile, aad)),
        )


def enroll_bluetooth(store):
    candidates = paired_s23()
    if len(candidates) != 1:
        raise ValueError(
            "Для привязки нужна ровно одна подтверждённая пара Galaxy S23+ в настройках Bluetooth Windows."
        )
    address = candidates[0]
    current = store.get("profile", {}).get("sensors", {}).get("bluetooth")
    if current and current.upper() != address:
        raise ValueError("В профиле уже привязан другой телефон.")
    merge_sensors(
        store, {"bluetooth": address, "bluetooth_transport": "paired_classic"}
    )
    return classic_state(address)


def enroll_wifi(store, ip, address):
    from .sensors import wifi, wifi_binding, wifi_config

    ip, address = wifi_config({"ip": ip.strip(), "mac": address.strip()})
    binding = wifi_binding(ip)
    if not binding:
        raise ValueError(
            "Ноутбук должен быть в той же сети Wi-Fi. Проверь адрес телефона и доступ Windows к сведениям Wi-Fi."
        )
    config = {"ip": ip, "mac": address, "home_network": binding[0]}
    if wifi(config) is not True:
        raise ValueError(
            "Телефон не подтвердил эту пару IP и MAC в текущей сети. Проверь поля и сеть на телефоне."
        )
    merge_sensors(store, {"wifi": config})


def _notify_service():
    from telegram_agata.state import home

    from .ipc import call, owner_id

    try:
        reply = asyncio.run(
            asyncio.wait_for(call(home(), owner_id(), "reload_phone"), 4)
        )
        return reply.get("reloaded") is True
    except (OSError, ValueError, EOFError, TimeoutError):
        return False


def wifi_window(store):
    import tkinter as tk
    from tkinter import ttk

    root = tk.Tk()
    root.title("AGATA — привязка Galaxy S23+")
    box = ttk.Frame(root, padding=20)
    box.pack(fill="both", expand=True)
    ttk.Label(box, text="Домашняя сеть телефона", font=("Segoe UI", 14)).grid(
        row=0, column=0, sticky="w"
    )
    ttk.Label(
        box,
        text="На S23+ открой Настройки → Подключения → Wi-Fi → ⚙ рядом с домашней сетью.\n"
        "Используй текущие IPv4 и MAC-адрес именно этой сети. Оба значения останутся на ноутбуке.",
        wraplength=520,
    ).grid(row=1, column=0, pady=(6, 12), sticky="w")
    fields = []
    for idx, title in enumerate(("IPv4 телефона", "MAC-адрес в этой сети")):
        ttk.Label(box, text=title).grid(row=2 + 2 * idx, column=0, sticky="w")
        field = ttk.Entry(box, width=40, show="•")
        field.grid(row=3 + 2 * idx, column=0, pady=(2, 9), sticky="w")
        fields.append(field)
    feedback = tk.StringVar()
    ttk.Label(box, textvariable=feedback, wraplength=520).grid(
        row=6, column=0, sticky="w"
    )

    def submit():
        try:
            enroll_wifi(store, *(f.get() for f in fields))
        except (ValueError, OSError) as exc:
            feedback.set(
                str(exc)
                if str(exc).startswith(("Телефон", "Ноутбук", "Нужен"))
                else "Проверь IPv4 и MAC из параметров сети на S23+."
            )
            return
        for field in fields:
            field.delete(0, "end")
            field.configure(state="disabled")
        live = _notify_service()
        feedback.set(
            "Телефон проверен и привязан к домашней Wi-Fi."
            + (
                " Служба применила настройку."
                if live
                else " Применится при следующем запуске службы."
            )
        )
        save.configure(state="disabled")

    save = ttk.Button(box, text="Проверить и сохранить", command=submit)
    save.grid(row=7, column=0, pady=(12, 0), sticky="w")
    fields[0].focus_set()
    root.mainloop()


def main():
    from telegram_agata.settings import load_settings
    from telegram_agata.state import home

    from .ipc import directory, owner_id
    from .store import Store

    parser = argparse.ArgumentParser(
        description="Локальная привязка Samsung Galaxy S23+"
    )
    parser.add_argument(
        "command", choices=("enroll-bluetooth", "enroll-wifi", "status")
    )
    args = parser.parse_args()
    load_settings()
    store = Store(directory(home(), owner_id()))
    if args.command == "enroll-bluetooth":
        linked = enroll_bluetooth(store)
        print(
            "Galaxy S23+ подтверждён как сопряжённое устройство. Текущее соединение "
            + ("есть." if linked else "не подтверждено.")
        )
        _notify_service()
    elif args.command == "enroll-wifi":
        wifi_window(store)
    else:
        from .sensors import wifi

        sensors = store.get("profile", {}).get("sensors", {})
        if sensors.get("bluetooth_transport") == "paired_classic":
            print(
                "Bluetooth Classic",
                {
                    True: "свежий радиосигнал подтверждён",
                    False: "сопряжён, соединение не установлено",
                    None: "недоступен",
                }[asyncio.run(classic_presence(sensors["bluetooth"]))],
            )
        else:
            print("Привязка Classic отсутствует.")
        print(
            "Wi-Fi",
            {True: "подтверждён", False: "нет сигнала", None: "не определён"}[
                wifi(sensors["wifi"])
            ]
            if sensors.get("wifi")
            else "не привязан",
        )


if __name__ == "__main__":
    if sys.argv[1:] == ["_sample-classic"]:
        from .sensors import mac

        address = mac(sys.stdin.buffer.read(32).decode("ascii"))
        reading = asyncio.run(_classic_native(address))
        print({True: "present", False: "absent", None: "unknown"}[reading])
    else:
        main()
