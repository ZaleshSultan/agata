"""A fixed read-only probe on the Debian host enrolled by the local operator."""

import asyncio
import json
import os
import re
import shutil
import subprocess

from .monitoring_report import LoadReport


def target():
    value = os.environ.get("AGATA_DEBIAN_SSH_TARGET", "").strip()
    return value if re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.-]{0,252}", value) else None


def requested(text):
    return bool(
        re.fullmatch(
            r"(?:/server|(?:проверь (?:состояние |доступность )?|работает ли |"
            r"как (?:там )?)(?:мой )?(?:debian(?:[- ]сервер)?|сервер)|"
            r"(?:чем загружен|какая нагрузка на) (?:мой )?сервер|"
            r"is (?:my )?(?:debian )?server (?:up|online)|сервер жұмыс істей ме)[.?! ]*",
            text.strip(),
            re.IGNORECASE,
        )
    )


PROBE = """
import json, os, shutil, time
def ticks():
    with open('/proc/stat') as f:
        cpu = list(map(int, f.readline().split()[1:9]))
    with open('/proc/net/dev') as f:
        links = [line.split(':',1)[1].split() for line in f if ':' in line and line.split(':')[0].strip() != 'lo']
    return sum(cpu), cpu[3]+cpu[4], sum(int(r[0]) for r in links), sum(int(r[8]) for r in links)
with open('/proc/meminfo') as f:
    mem = {r[0][:-1]:int(r[1]) for line in f if len(r:=line.split())>=2}
t0=time.monotonic()
a=ticks()
time.sleep(.4)
b=ticks()
elapsed=time.monotonic()-t0
print(json.dumps(dict(cpu=round(100*(1-(b[1]-a[1])/max(1,b[0]-a[0]))),
    ram=round((mem['MemTotal']-mem['MemAvailable'])/1048576,1),total=round(mem['MemTotal']/1048576,1),
    disk=round(shutil.disk_usage('/').free/1073741824,1),rx=round((b[2]-a[2])/1024/elapsed),
    tx=round((b[3]-a[3])/1024/elapsed),cores=os.cpu_count())))
"""


async def inspect():
    report = await inspect_report()
    return report.status, report.text


def ssh_endpoint():
    host, ssh = target(), shutil.which("ssh")
    return (ssh, host) if host and ssh else None


async def read_probe(endpoint, probe):
    # Callers select a fixed probe. The chat supplies neither the command nor its target.
    ssh, host = endpoint
    args = [
        ssh,
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "ConnectTimeout=5",
        "-o",
        "ClearAllForwardings=yes",
        "-o",
        "ForwardAgent=no",
        host,
        "python3",
        "-I",
        "-",
    ]
    call = await asyncio.to_thread(
        subprocess.run,
        args,
        input=probe,
        capture_output=True,
        encoding="utf-8",
        timeout=8,
        check=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return json.loads(call.stdout)


async def inspect_report():
    endpoint = ssh_endpoint()
    if endpoint is None:
        return LoadReport("unavailable", "Для Debian ещё не настроено локальное подключение SSH.")
    try:
        values = await read_probe(endpoint, PROBE)
        if not isinstance(values, dict) or any(
            type(values.get(k)) not in (int, float)
            for k in ("cpu", "ram", "total", "disk", "rx", "tx", "cores")
        ):
            raise ValueError
        text = (
            "Debian отвечает. CPU {cpu}% ({cores} логических ядер), RAM {ram} из {total} ГиБ. "
            "На корневом диске свободно {disk} ГиБ. Сеть за интервал замера: "
            "приём {rx} КиБ/с, передача {tx} КиБ/с."
        ).format(**values)
        return LoadReport("success", text, round(values["cpu"]))
    except (subprocess.SubprocessError, OSError, ValueError):
        return LoadReport(
            "unavailable",
            "Не смогла получить показатели Debian по настроенному SSH-подключению.",
        )
