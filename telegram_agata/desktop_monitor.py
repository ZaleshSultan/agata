"""Bounded local Windows observations for a direct owner request."""

import csv
import ctypes
import os
import subprocess
import time
from ctypes import wintypes
from pathlib import Path

import psutil

from vision.windows_desktop import interactive_desktop_available

from .monitoring_report import LoadReport


def visible_windows():
    if not interactive_desktop_available():
        raise OSError("Разблокируй сеанс Windows.")
    user = ctypes.WinDLL("user32", use_last_error=True)
    callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user.EnumWindows.argtypes = (callback_type, wintypes.LPARAM)
    user.IsWindowVisible.argtypes = (wintypes.HWND,)
    user.GetWindowTextW.argtypes = (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
    user.GetWindowThreadProcessId.argtypes = (
        wintypes.HWND,
        ctypes.POINTER(wintypes.DWORD),
    )
    windows = []

    @callback_type
    def visit(handle, _):
        title = ctypes.create_unicode_buffer(256)
        if user.IsWindowVisible(handle) and user.GetWindowTextW(
            handle, title, len(title)
        ):
            pid = wintypes.DWORD()
            user.GetWindowThreadProcessId(handle, ctypes.byref(pid))
            try:
                app = psutil.Process(pid.value).name()
            except psutil.Error:
                return True
            if title.value != "Program Manager" and len(windows) < 100:
                windows.append((handle, app, " ".join(title.value.split())))
        return True

    if not user.EnumWindows(visit, 0):
        raise OSError("Windows не вернула список окон.")
    return windows


def window_reply(action, target=""):
    try:
        windows = visible_windows()
    except OSError as exc:
        return "unavailable", str(exc)
    if action == "apps":
        names = sorted({app for _, app, _ in windows}, key=str.casefold)
        return "success", "Приложения с открытыми окнами — " + (
            ", ".join(names) or "нет"
        ) + "."
    if action == "windows":
        return "success", "\n".join(
            f"{app} — {title}" for _, app, title in windows[:30]
        ) or "Видимых окон нет."
    matches = [
        handle
        for handle, app, title in windows
        if target.casefold()
        in (app.casefold(), Path(app).stem.casefold(), title.casefold())
    ]
    if len(matches) != 1:
        return "error", "Укажи точное название одного окна из /windows."
    user = ctypes.WinDLL("user32")
    user.GetForegroundWindow.restype = wintypes.HWND
    user.SetForegroundWindow.argtypes = (wintypes.HWND,)
    user.ShowWindowAsync.argtypes = (wintypes.HWND, ctypes.c_int)
    user.IsIconic.argtypes = (wintypes.HWND,)
    handle = matches[0]
    if user.IsIconic(handle):
        user.ShowWindowAsync(handle, 9)
    user.SetForegroundWindow(handle)
    if user.GetForegroundWindow() == handle:
        return "success", "Переключила окно."
    return "unavailable", "Windows не разрешила перевести окно на передний план."


def _gpu():
    binary = (
        Path(os.environ.get("SystemRoot", r"C:\Windows"))
        / "System32"
        / "nvidia-smi.exe"
    )
    if not binary.is_file():
        return []
    try:
        check = subprocess.run(
            [
                str(binary),
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=3,
            check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return [
        tuple(field.strip() for field in row)
        for row in csv.reader(check.stdout.splitlines())
        if len(row) == 5
    ]


def system_metrics(*, brief=False):
    return system_report(brief=brief).text


def system_report(*, brief=False):
    processes = list(psutil.process_iter(["name"], ad_value=None))
    for proc in processes:
        try:
            proc.cpu_percent()
        except psutil.Error:
            continue
    start = time.monotonic()
    net_before = psutil.net_io_counters() if not brief else None
    cpu = round(psutil.cpu_percent(interval=0.35))
    net_after = psutil.net_io_counters() if not brief else None
    elapsed = max(0.01, time.monotonic() - start)
    memory = psutil.virtual_memory()
    gib = 1024**3
    lines = [
        f"CPU {cpu}%. RAM {(memory.total - memory.available) / gib:.1f} из {memory.total / gib:.1f} ГиБ ({memory.percent:.0f}%)."
    ]
    loads = []
    cores = psutil.cpu_count() or 1
    for proc in processes:
        try:
            if proc.pid and proc.info["name"]:
                loads.append((proc.cpu_percent() / cores, proc.info["name"]))
        except psutil.Error:
            continue
    if loads:
        limit = 3 if brief else 5
        lines.append(
            "Активные процессы по доле CPU — "
            + ", ".join(
                f"{name} {load:.0f}%" for load, name in sorted(loads, reverse=True)[:limit]
            )
            + "."
        )
    gpus = _gpu()
    gpu_lines = [
        f"{name} — {load}%, VRAM {used}/{total} МиБ, {temp} °C"
        for name, load, used, total, temp in gpus
    ]
    temperatures = tuple(int(temp) for _, _, _, _, temp in gpus if temp.isdecimal())
    lines.append("GPU — " + ("; ".join(gpu_lines) or "показания драйвера недоступны") + ".")
    if brief:
        return LoadReport("success", "\n".join(lines), cpu, temperatures)
    for partition in psutil.disk_partitions():
        if "fixed" in partition.opts.split(","):
            try:
                disk = psutil.disk_usage(partition.mountpoint)
            except OSError:
                continue
            lines.append(
                f"{partition.device} свободно {disk.free / gib:.1f} из {disk.total / gib:.1f} ГиБ."
            )
    if net_after and net_before:
        down = (net_after.bytes_recv - net_before.bytes_recv) / elapsed / 1024
        up = (net_after.bytes_sent - net_before.bytes_sent) / elapsed / 1024
        lines.append(
            f"Сеть за {elapsed:.1f} с — приём {down:.0f}, передача {up:.0f} КиБ/с."
        )
    try:
        established = sum(
            c.status == psutil.CONN_ESTABLISHED
            for c in psutil.net_connections(kind="tcp")
        )
        lines.append(f"Установленных TCP-соединений — {established}.")
    except (OSError, psutil.Error):
        pass
    battery = psutil.sensors_battery()
    if battery:
        source = "от сети" if battery.power_plugged else "от батареи"
        lines.append(f"Батарея {battery.percent:.0f}%, питание {source}.")
    return LoadReport("success", "\n".join(lines), cpu, temperatures)
