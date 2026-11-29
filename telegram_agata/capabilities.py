"""Runtime capabilities and content-free tool health for the owner's conversation."""

import os
import re

from vision.windows_desktop import interactive_desktop_available


def capability_question(text):
    return bool(
        re.fullmatch(
            r"(?:агат(?:а|очка)[, ]+)?(?:что (?:ты )?(?:сейчас )?(?:умеешь|можешь делать)|"
            r"какие (?:у тебя |тебе )?(?:есть |доступны )?(?:возможности|инструменты)|"
            r"what can you do|what tools (?:do you have|are available)|не істей аласың|не істей білесің)[?!. ]*",
            text.strip(),
            re.I,
        )
    )


def osint_status_question(text):
    plain = " ".join(text.casefold().split()).rstrip(" .!?")
    plain = re.sub(r"^(?:агата|агаточка)[, ]+", "", plain)
    plain = re.sub(r"\bосинт\b", "osint", plain).replace("‑", "-").replace("–", "-")
    module = r"(?:osint(?:[ -](?:модуль|сервер))?|(?:модуль|сервер)[ -]osint)"
    status = r"(?:работает|доступен|подключ[её]н)"
    return bool(
        re.fullmatch(
            rf"(?:{module} (?:сейчас )?{status}|{status}(?: ли)? (?:сейчас )?{module}|"
            r"(?:ты )?подключена? к (?:модулю )?osint(?:[- ]модулю)?|"
            r"статус (?:модуля |сервера )?osint|is osint (?:connected|available)|osint қосулы ма)",
            plain,
        )
    ) or plain == "/osint_server status"


def osint_lookup_followup(text, state):
    if not re.search(r"\bчерез (?:него|этот (?:модуль|сервер))\b", text, re.I):
        return False
    if not re.search(r"\b(?:найти|найди|поищи|поискать|собрать|собери)\b", text, re.I):
        return False
    recent = state.recent_owner_questions()
    return bool(recent and osint_status_question(recent[0]["question"]))


def catalog(app):
    from . import desktop_actions
    from .network_clients import network_clients_available
    from .obscura import _binary
    from .server_monitor import ssh_endpoint, target
    from .registry import DEFS

    media = app.media.status()
    enabled = {
        "lifeos_read": app.lifeos.configured,
        "analyze_image": media["image"]["configured"] and app.model_configured(),
        "transcribe_audio": media["stt"]["configured"],
        "synthesize_speech": media["tts"]["configured"],
        "write_diary": app.save_facts,
        "correct_memory": app.save_facts,
    }
    explicit = {"write_diary", "correct_memory", "forget_memory", "synthesize_speech"}
    health = app.state.tool_health()
    entries = []

    def add(name, description, parameters, configured, permission):
        observation = health.get(name, {})
        entries.append(
            dict(
                name=name,
                description=description,
                parameters=parameters,
                configured=bool(configured),
                permission=permission,
                last_result=observation.get("outcome"),
                last_check=observation.get("checked_at"),
                last_success=observation.get("last_success"),
                errors=["unavailable", "error", "partial"],
            )
        )

    for name, spec in DEFS.items():
        add(
            name,
            spec["description"],
            spec["parameters"],
            enabled.get(name, True),
            "explicit_owner" if name in explicit else "owner_request",
        )
    desktop = interactive_desktop_available()
    for name, spec in desktop_actions.DESKTOP_TOOLS.items():
        if name == "network_clients":
            configured = network_clients_available()
        elif name == "network_full":
            configured = ssh_endpoint()
        else:
            configured = desktop
        add(name, spec["description"], spec["parameters"], configured, "direct_owner")
    add(
        "osint_server_status",
        "Проверить связь с OSINT на Debian",
        {"type": "object", "properties": {}},
        os.getenv("AGATA_OSINT_ENABLED", "").lower() in {"1", "on", "yes", "true"},
        "owner_request",
    )
    import config

    add(
        "compare_public_profiles",
        "Сравнить публичные профили с GitHub и построить граф со ссылками на источники",
        {"type": "object", "properties": {
            "reference": {"type": "string"},
            "urls": {"type": "array", "items": {"type": "string"}},
            "handles": {"type": "array", "items": {"type": "string"}},
        }, "required": ["reference"]},
        config.OSINT_ENABLED,
        "direct_owner",
    )
    binary = _binary()
    add(
        "debian_status",
        "Проверить Debian, его процессор, память, сеть и диск",
        {"type": "object", "properties": {}},
        target(),
        "direct_owner",
    )
    add(
        "browse_page",
        "Прочитать публичную страницу по ссылке",
        {
            "type": "object",
            "properties": {"url": {"type": "string", "format": "uri"}},
            "required": ["url"],
        },
        binary and binary.is_file(),
        "direct_owner",
    )
    delivery = app.state.root / "telegram" / "delivery.sqlite3"
    add(
        "remind_owner",
        "Разовое напоминание в Telegram. Поддерживаются «через пять минут», «завтра в 13:30» и «завтра в обед» (12:00)",
        {
            "type": "object",
            "properties": {
                "minutes": {"type": "integer", "minimum": 1},
                "when": {"type": "string", "description": "Сегодня, завтра или послезавтра с указанием времени"},
                "text": {"type": "string", "maxLength": 500},
            },
            "required": ["minutes", "text"],
        },
        delivery.is_file(),
        "direct_owner",
    )
    add(
        "configure_notifications",
        "Настроить сводки, категории и тихие часы через /notify",
        {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
        delivery.is_file(),
        "direct_owner",
    )
    add(
        "monitor_news",
        "Следить за новыми публикациями по публичной теме через /news",
        {
            "type": "object",
            "properties": {"topic": {"type": "string", "maxLength": 120}},
            "required": ["topic"],
        },
        delivery.is_file(),
        "direct_owner",
    )
    task_writes = (app.lifeos.configured and os.getenv("AGATA_LIFEOS_TASK_WRITE", "").lower()
                   in {"1", "on", "true", "yes"})
    add(
        "lifeos_create_task",
        "Добавить задачу в LifeOS по отдельному разрешению",
        {
            "type": "object",
            "properties": {"title": {"type": "string", "maxLength": 500}},
            "required": ["title"],
        },
        task_writes,
        "direct_owner_with_task_create_grant",
    )
    for operation, description in (
        ("task_complete", "Закрыть существующую задачу LifeOS по названию"),
        ("task_reschedule", "Перенести существующую задачу LifeOS на указанную дату"),
    ):
        add("lifeos_" + operation, description,
            {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
            task_writes, "direct_owner_with_" + operation + "_grant")
    return entries


def describe_catalog(entries):
    rows = ["Вот мои инструменты. В скобках указана последняя проверка."]
    for item in entries:
        last = item["last_result"]
        if not item["configured"]:
            status = "сейчас недоступно"
        elif last:
            label = {
                "success": "успешно",
                "empty": "пустой результат",
                "ok": "успешно",
                "partial": "частично",
                "error": "ошибка",
                "stale": "данные устарели",
                "unavailable": "источник недоступен",
            }.get(last, last)
            status = f"{label}, {item['last_check'][:10]}"
        else:
            status = "вызов ещё не проверен"
        rows.append(f"• {item['description'].split('. ')[0].rstrip('.')} ({status})")
    return "\n".join(rows)
