"""Read fresh laptop and Debian metrics from a typed owner request."""

import asyncio
import json
import re
import time

from . import server_monitor
from .desktop_actions import desktop_tool_for, read_system_metrics

_LAPTOP = r"(?:моем )?(?:ноуте|ноутбуке|компе|компьютере|пк)"
_SERVER = r"(?:моем )?(?:debian(?:[- ]сервере)?|сервере(?: debian)?)"
_LOAD_REQUEST = re.compile(
    r"(?:агата[, ]+)?(?:посмотри|покажи|проверь) (?:текущую )?нагрузку на "
    rf"(?:(?P<laptop>{_LAPTOP})(?: и (?:на )?(?P<server_after>{_SERVER}))?"
    rf"|(?P<server>{_SERVER})(?: и (?:на )?(?P<laptop_after>{_LAPTOP}))?)"
    r"(?:,? (?:и )?(?P<brief>в ?кратце|кратко|коротко)"
    r"(?: (?:скажи|расскажи)(?: (?:что (?:нагрузку|(?:их )?(?:нагружает|грузит))|"
    r"чем (?:они )?загружены))?)?)?"
    r"(?P<safety>,? (?:и )?(?:скажи )?(?:ничего не взорвется|есть ли перегрев))?"
)
_LAPTOP_FOLLOWUP = re.compile(
    r"(?:(?:а|тогда) )?(?:что (?:сейчас )?)?по (?:моему )?"
    r"(?:ноут(?:бук)?[уе]|компьютер[уе]|пк)"
)
_SAFETY_FOLLOWUP = re.compile(
    r"(?:а )?(?:(?:точно )?ничего (?:точно )?не взорвется|"
    r"есть ли перегрев|все нормально)"
)
_LAPTOP_TURN = "/system"
_SERVER_TURN = "/server"
_BOTH_TURN = "/system и /server"
_ASSESSMENT_KEY = "last_load_assessment"
_ASSESSMENT_TTL = 300


def _fresh(item):
    when = item.get("sent_at")
    return type(when) is int and -60 <= time.time() - when < 600


def _assess(laptop, server):
    readings, missing, cpu_loads = [], [], []
    for report, device in ((laptop, "ноутбука"), (server, "сервера")):
        if report is None:
            continue
        if report.cpu_percent is None:
            missing.append(f"Показатели {device} получить не удалось.")
            continue
        cpu_loads.append(report.cpu_percent)
        readings.append(f"CPU {device} {report.cpu_percent}%")
    if laptop and laptop.gpu_temperatures:
        prefix = "до " if len(laptop.gpu_temperatures) > 1 else ""
        readings.append(f"GPU ноутбука {prefix}{max(laptop.gpu_temperatures)} °C")

    conclusion = ""
    if cpu_loads and not missing and max(cpu_loads) < 25:
        processors = "процессоры" if len(cpu_loads) == 2 else "процессор"
        conclusion = f"Нагрузка на {processors} невысокая."
    if laptop and server:
        thermal = "Данных о температуре процессора ноутбука и сервера нет."
    elif laptop:
        thermal = "Данных о температуре процессора ноутбука нет."
    else:
        thermal = "Данных о температуре сервера нет."
    details = "По последнему замеру " + ", ".join(readings) + "." if readings else ""
    initial = " ".join(filter(None, (conclusion, thermal)))
    followup = " ".join(filter(None, (conclusion, details, *missing, thermal)))
    return initial, followup


def _assessment_followup(app, item, checkpoint):
    previous = app.state.setting("last_owner_reply_id")
    stored = app.state.setting(_ASSESSMENT_KEY)
    if not previous or not stored:
        return None
    sample = json.loads(stored)
    if previous != sample["reply_id"]:
        return None
    if not _fresh(item):
        return {"text": "Запрос нагрузки устарел. Пришли его ещё раз."}
    if checkpoint:
        checkpoint(True)
    sample["reply_id"] = str(item["id"])
    app.state.configure(_ASSESSMENT_KEY, json.dumps(sample, ensure_ascii=False))
    app.state.turn(item["id"], sample["topic"], "Уточнила результат замера.")
    if not 0 <= time.time() - sample["measured_at"] <= _ASSESSMENT_TTL:
        return {
            "text": "Замеру уже больше пяти минут. Для оценки текущей нагрузки нужен свежий замер."
        }
    return {"text": sample["answer"]}


async def monitoring_reply(app, item, text, *, checkpoint=None):
    plain = " ".join(text.casefold().replace("ё", "е").split()).rstrip(" .!?")
    if _SAFETY_FOLLOWUP.fullmatch(plain):
        return _assessment_followup(app, item, checkpoint)
    match = _LOAD_REQUEST.fullmatch(plain)
    if match:
        laptop = bool(match["laptop"] or match["laptop_after"])
        server = bool(match["server"] or match["server_after"])
        brief = bool(match["brief"])
    elif _LAPTOP_FOLLOWUP.fullmatch(plain):
        previous = app.state.setting("last_owner_reply_id")
        if not previous or app.state.referenced_turn(previous, outgoing=False) not in {
            _LAPTOP_TURN,
            _BOTH_TURN,
        }:
            return None
        laptop, server, brief = True, False, True
    elif desktop_tool_for(text) == "system_metrics":
        laptop, server, brief = True, False, False
    elif server_monitor.requested(text):
        laptop, server, brief = False, True, False
    else:
        return None

    if not _fresh(item):
        return {"text": "Запрос нагрузки устарел. Пришли его ещё раз."}
    if checkpoint:
        checkpoint(True)

    local_report = server_report = None
    if laptop and server:
        local_report, server_report = await asyncio.gather(
            read_system_metrics(brief=brief), server_monitor.inspect_report()
        )
        answer = f"Ноутбук. {local_report.text}\n\nСервер. {server_report.text}"
        topic = _BOTH_TURN
    elif laptop:
        local_report = await read_system_metrics(brief=brief)
        answer, topic = local_report.text, _LAPTOP_TURN
    else:
        server_report = await server_monitor.inspect_report()
        answer, topic = server_report.text, _SERVER_TURN

    if local_report is not None:
        app.state.observe_tool("system_metrics", local_report.status)
    if server_report is not None:
        app.state.observe_tool("debian_status", server_report.status)
    conclusion, assessment = _assess(local_report, server_report)
    app.state.configure(
        _ASSESSMENT_KEY,
        json.dumps(
            {
                "reply_id": str(item["id"]),
                "measured_at": time.time(),
                "topic": topic,
                "answer": assessment,
            },
            ensure_ascii=False,
        ),
    )
    app.state.turn(item["id"], topic, "Ответила на запрос нагрузки.")
    if match and match["safety"]:
        answer += "\n\n" + conclusion
    return {"text": answer}
