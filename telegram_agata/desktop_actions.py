"""Direct, owner-typed requests for the desktop session. Never exposed as model tools."""

import asyncio
import json
import os
import re
import time
from urllib.parse import urlsplit

import httpx
import psutil
from action_router import route_content_play
from tools import system_control, volume

from . import desktop_site
from .desktop_files import file_reply
from .desktop_monitor import system_report, window_reply
from .desktop_player import now_playing
from .monitoring_report import LoadReport
from .network_clients import full_network_reply, full_network_requested, network_clients_reply, network_requested
from .osint_server import osint_server_reply
from .phone_intent import phone_request

HELP_COMMANDS = (
    "/volume [0–100|+10|-10] — громкость ПК\n"
    "/media pause|play|toggle|stop|next|previous — плеер ПК\n"
    "/app [имя] — список или запуск приложения на ПК\n"
    "/open https://example.org — открыть публичную страницу на ПК\n"
    "/apps · /windows · /focus имя — приложения, окна и переключение\n"
    "/system — текущая нагрузка ПК · /media status — текущая запись\n"
    "/network — соседи Windows · /network full — добавить таблицу Debian по SSH\n"
    "/files list|read|write|mkdir — файлы папки обмена\n"
    "/osint_server repository owner/repo · /osint_server organization имя — проверка GitHub на Debian\n"
    "/osint username ник · /osint aliens ник · /osint post ссылка · /osint news тема · /osint quakes · /osint sources\n"
    "/osint phone +номер — сведения из справочника телефонной нумерации\n"
    "/osint phoneweb +номер — поиск опубликованных рабочих контактов и точные запросы Google\n"
    "/osint publications +номер — поиск номера в открытых объявлениях OLX.kz и публикациях VK и Instagram\n"
    "/osint whatsapp +номер — найти опубликованную ссылку WhatsApp на этот номер\n"
    "/osint telegram ссылка-на-пост · /osint site домен · /osint archive ссылка · /osint worldbank KAZ SP.POP.TOTL\n"
    "/osint compare GitHub-логин @ник или ссылки/UUID — сравнение профилей и граф HTML\n"
    "/osint_server status · /osint_server report UUID — состояние и отчёт"
)
_APPS = {
    "блокнот": "notepad",
    "проводник": "explorer",
    "хром": "chrome",
    "гугл хром": "chrome",
    "телеграм": "telegram",
    "дискорд": "discord",
    "visual studio code": "vscode",
    "vs code": "vscode",
    "файрфокс": "firefox",
}
_MEDIA = {
    "поставь музыку на паузу": "pause",
    "поставь на паузу": "pause",
    "продолжи воспроизведение": "play",
    "продолжи музыку": "play",
    "стоп": "stop",
    "останови": "stop",
    "останови музыку": "stop",
    "останови видео": "stop",
    "выключи видео": "stop",
    "выключи музыку": "stop",
    "выключи ютуб": "stop",
    "выключи youtube": "stop",
    "включи музыку": "play",
    "поставь следующее видео": "next",
    "поставь следующий трек": "next",
    "следующий трек": "next",
    "предыдущий трек": "previous",
}
_SITES = {
    "youtube": "https://www.youtube.com/",
    "soundcloud": "https://soundcloud.com/",
    "spotify": "https://open.spotify.com/",
}
_SITE_ALIASES = {
    "ютуб": "youtube",
    "ютюб": "youtube",
    "саундклауд": "soundcloud",
    "спотифай": "spotify",
}


def _tool(description, **properties):
    return {
        "description": description,
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "properties": properties,
            "required": list(properties),
        },
        "permission": "direct_owner",
    }


_TEXT = {"type": "string", "minLength": 1, "maxLength": 220}
DESKTOP_TOOLS = {
    "desktop_apps": _tool("Список приложений с видимыми окнами"),
    "desktop_windows": _tool("Названия открытых окон"),
    "desktop_focus": _tool("Переключение на одно указанное окно", target=_TEXT),
    "desktop_open_site": _tool(
        "Открытие публичной HTTPS-страницы в браузере ПК",
        site={
            "anyOf": [
                {"enum": list(_SITES)},
                {
                    "type": "string",
                    "format": "uri",
                    "pattern": "^https://",
                    "maxLength": 1600,
                },
            ]
        },
    ),
    "desktop_open_app": _tool(
        "Запуск приложения из каталога",
        name={"enum": sorted(system_control.ALLOWED_APPS)},
    ),
    "desktop_files": _tool(
        "Чтение и создание в папке обмена",
        operation={"enum": ["list", "read", "mkdir", "write"]},
        name={"type": "string", "maxLength": 80},
        body={"type": "string", "maxLength": 2000},
    ),
    "system_metrics": _tool(
        "CPU, RAM, диски, сеть, батарея, процессы и датчики NVIDIA"
    ),
    "network_clients": _tool("Сетевые устройства по таблице соседей Windows (/network)"),
    "network_full": _tool("Таблицы соседей Windows и Debian по SSH (/network full)"),
    "desktop_volume": _tool(
        "Чтение и изменение громкости",
        value={"type": "string", "pattern": r"^([+-]?[0-9]{1,3})?$"},
    ),
    "desktop_media": _tool(
        "Состояние и управление активным плеером",
        action={
            "enum": ["play", "pause", "toggle", "stop", "next", "previous", "status"]
        },
    ),
    "desktop_play": _tool(
        "Поиск и проверка воспроизведения",
        query=_TEXT,
        platform={"enum": ["youtube", "soundcloud"]},
    ),
    "camera_frame": _tool("Одно фото с видимым локальным предпросмотром"),
    "screen_frame": _tool("Один снимок экрана в активном сеансе"),
}
_TOOL_NAMES = {
    "apps": "desktop_apps",
    "windows": "desktop_windows",
    "focus": "desktop_focus",
    "site": "desktop_open_site",
    "url": "desktop_open_site",
    "app": "desktop_open_app",
    "files": "desktop_files",
    "system": "system_metrics",
    "network": "network_clients",
    "network_full": "network_full",
    "volume": "desktop_volume",
    "media": "desktop_media",
    "player_off": "desktop_media",
    "play": "desktop_play",
}


def desktop_tool_for(text):
    from .desktop import owner_visual_intent

    visual = owner_visual_intent(text)
    if visual:
        return "camera_frame" if visual[0] == "camera" else "screen_frame"
    parsed = _parse(text)
    return _TOOL_NAMES.get(parsed[0]) if parsed else None


_MEDIA_LABEL = {
    "pause": "пауза",
    "play": "воспроизведение",
    "toggle": "воспроизведение/пауза",
    "stop": "стоп",
    "next": "следующий трек",
    "previous": "предыдущий трек",
}
_VOLUME_HELP = "Напиши /volume, /volume 35, /volume +10 или /volume -10."
_MEDIA_HELP = "Команды плеера: /media " + "|".join(_MEDIA_LABEL) + "."
_APP_HELP = (
    "Приложения для /app: " + ", ".join(sorted(system_control.ALLOWED_APPS)) + "."
)


def server_args(text):
    words = text.split()
    if not words:
        return None
    if words[0].casefold() == "/osint_server":
        return " ".join([words[1].casefold(), *words[2:]]) if len(words) > 1 else ""
    if os.getenv("AGATA_OSINT_ENABLED", "").casefold() not in (
        "1",
        "true",
        "yes",
        "on",
    ):
        return None
    if (
        len(words) == 4
        and words[0].casefold() == "/osint"
        and words[1].casefold() in {"repository", "organization"}
        and words[3].casefold() == "quick"
    ):
        return words[1].casefold() + " " + words[2]
    return None


def _parse(text):
    from .osint_compare import is_request

    if is_request(text):
        return "osint_compare", text
    url = desktop_site.open_request(text)
    if url is not None:
        return "url", url
    if (
        text[:7].casefold() == "/files "
        and len(text) <= 2110
        and "\n" not in text
        and "\r" not in text
    ):
        cmd, _, args = text[7:].strip().partition(" ")
        name, _, body = args.partition("|")
        return "files", (cmd.lower(), name.strip(), body.strip())
    parts = text.strip().split(maxsplit=2)
    if len(parts) >= 2 and parts[0].casefold() == "/osint":
        command = parts[1].casefold()
        if command in {"telegram", "site", "archive", "worldbank", "phone", "phoneweb", "whatsapp", "publications"}:
            limit = {"site": 280, "archive": 1050}.get(command, 220)
            target = parts[2] if len(parts) == 3 and len(text) <= limit and "\n" not in text and "\r" not in text else ""
            return "osint_local", (command, target)
    phone = phone_request(text)
    if phone is not None:
        return "osint_local", phone
    if len(text) > 220 or "\n" in text or "\r" in text:
        return None
    plain = " ".join(text.casefold().split()).rstrip(" .!?")
    plain = re.sub(r"^(?:(?:агата|агаточка)[, ]+)?(?:пожалуйста[, ]+)?", "", plain)
    plain = re.sub(r"[, ]+пожалуйста$", "", plain)
    word, _, args = plain.partition(" ")
    remote = server_args(text)
    if remote is not None:
        return "osint", remote
    if len(parts) >= 2 and parts[0].casefold() == "/osint" and parts[1].casefold() in {
        "username", "sherlock", "aliens", "post", "news", "quakes", "sources"
    }:
        return "osint_local", (parts[1].casefold(), parts[2] if len(parts) == 3 else "")
    if word == "/app":
        return "app", _APPS.get(args, args)
    if word == "/media":
        return "media", args
    if plain in {"/files", "покажи файлы в папке обмена"}:
        return "files", ("list", "", "")
    if plain in {
        "/apps",
        "какие приложения у меня сейчас включены",
        "какие приложения у меня сейчас открыты",
        "какие приложения открыты",
        "покажи запущенные приложения",
        "what apps are open",
        "қандай қолданбалар ашық",
    }:
        return "apps", ""
    if plain in {
        "/windows",
        "какие окна у меня открыты",
        "покажи открытые окна",
        "list open windows",
    }:
        return "windows", ""
    if word == "/focus" or plain.startswith("переключись на "):
        return "focus", args if word == "/focus" else plain.removeprefix(
            "переключись на "
        )
    if plain in {
        "/system",
        "чем загружен мой компьютер",
        "почему компьютер тормозит",
        "чем загружена видеокарта",
        "покажи нагрузку на компьютер",
        "what is using my cpu",
        "компьютердің жүктемесі қандай",
    }:
        return "system", ""
    if full_network_requested(plain):
        return "network_full", ""
    if network_requested(plain):
        return "network", ""
    if plain in {
        "что сейчас играет",
        "что играет",
        "what is playing",
        "what's playing",
        "қазір не ойнап жатыр",
    }:
        return "media", "status"
    if word == "/volume":
        return "volume", args.removesuffix("%")
    match = re.fullmatch(
        r"(?:открой|запусти|open) (.+?)(?: на (?:моём |моем )?(?:пк|компьютере)| on my (?:computer|pc))?",
        plain,
    )
    if match:
        site = _SITE_ALIASES.get(match[1], match[1])
        if site in _SITES:
            return "site", site
        name = _APPS.get(match[1], match[1])
        if name in system_control.ALLOWED_APPS:
            return "app", name
    if plain == "выключи":
        return "player_off", ""
    if plain in _MEDIA:
        return "media", _MEDIA[plain]
    if plain in {"сделай потише", "turn it down", "дыбысын азайт"}:
        return "volume", "-10"
    if plain.startswith(("поставь ", "включи ", "сыграй ")) and not re.search(
        r"\b(?:напоминание|таймер|громкость|подписку|будильник|оценку|свет|камеру|вебку)\b",
        plain,
    ):
        play = route_content_play(plain)
        if play and re.fullmatch(r"[\w\s'’.,!?&()—–-]{1,150}", play.arguments["query"]):
            return "play", play.arguments
    if re.fullmatch(
        r"(?:какая|покажи) (?:сейчас )?громкость(?: на (?:пк|компьютере))?", plain
    ):
        return "volume", ""
    match = re.fullmatch(
        r"(?:(?:поставь|сделай|установи|выставь) )?громкость (?:на )?(\d{1,3})(?:\s*%| процентов)?",
        plain,
    )
    if match:
        return "volume", match[1]
    match = re.fullmatch(
        r"(увеличь громкость|прибавь громкость|сделай громче|уменьши громкость|убавь громкость|сделай тише)(?: на (\d{1,3})(?:\s*%| процентов)?)?",
        plain,
    )
    if match:
        sign = (
            "+"
            if match[1] in {"увеличь громкость", "прибавь громкость", "сделай громче"}
            else "-"
        )
        return "volume", sign + (match[2] or "10")
    return None


def _volume(action, **kwargs):
    # COM apartments belong to the specific executor thread that uses the endpoint.
    try:
        import comtypes

        comtypes.CoInitialize()
    except (ImportError, OSError):
        return {}
    try:
        return json.loads(volume.control_volume(action=action, **kwargs))
    finally:
        comtypes.CoUninitialize()


async def open_owner_site(target, *, catalog=False):
    if catalog:
        url, label = _SITES[target], target
    else:
        try:
            url = await desktop_site.public_page(target)
        except (ValueError, OSError, httpx.HTTPError, TimeoutError):
            return "unavailable", "Не удалось подтвердить публичную HTTPS-страницу. " + desktop_site.USAGE
        label = urlsplit(url).hostname
    outcome = json.loads(await asyncio.to_thread(system_control.open_browser, url))
    if outcome.get("success"):
        return "success", f"Передала браузеру адрес {label}."
    return "unavailable", "Браузер не принял ссылку."


async def read_system_metrics(*, brief=False):
    try:
        return await asyncio.to_thread(system_report, brief=brief)
    except (OSError, RuntimeError, psutil.Error):
        return LoadReport("unavailable", "Системные счётчики сейчас недоступны.")


async def desktop_action_reply(messages, *, root=None, observe=None, checkpoint=None, profile_context=None):
    if not messages:
        return None
    actions = [_parse(m.get("text") or "") for m in messages]
    if not any(actions):
        return None
    item = messages[0]
    if (
        len(messages) != 1
        or item.get("owner_typed") is not True
        or item.get("indirect")
        or item.get("attachments")
        or item.get("album_id")
    ):
        return {"text": "Напиши команду отдельно своим сообщением."}
    kind, arg = actions[0]
    if kind in {"osint", "osint_local", "osint_compare"}:
        if ((kind == "osint" and arg.partition(" ")[0] in {"repository", "organization", "username", "aliens", "post", "news", "quakes"})
                or (kind == "osint_local" and arg[0] != "sources") or kind == "osint_compare"):
            when = item.get("sent_at")
            if type(when) is not int or not -60 <= time.time() - when < 600:
                return {
                    "text": "Запрос на проверку устарел. Повтори его, если отчёт ещё нужен."
                }
            if checkpoint:
                checkpoint(True)
        if kind == "osint_compare":
            from .osint_compare import reply as compare_profiles

            return await compare_profiles(arg, root, profile_context)
        callbacks = {"on_profiles": profile_context.remember} if profile_context else {}
        if kind == "osint_local":
            from .osint_sources import source_reply

            reply = await source_reply(*arg, **callbacks)
        else:
            reply = await osint_server_reply(arg, **callbacks)
        if root and len(reply.encode("utf-16-le")) > 7800:
            from .entry import output_file

            return {"text": reply.splitlines()[0] + "\nПолный отчёт со ссылками во вложении.",
                    "document_path": output_file(root, "exports", ".txt", reply.encode("utf-8"))}
        return {"text": reply}
    if kind == "app" and arg not in system_control.ALLOWED_APPS:
        return {"text": _APP_HELP}
    if kind == "media" and arg != "status" and arg not in _MEDIA_LABEL:
        return {"text": _MEDIA_HELP}
    if (
        kind == "volume"
        and arg
        and (not re.fullmatch(r"[+-]?[0-9]{1,3}", arg) or abs(int(arg)) > 100)
    ):
        return {"text": _VOLUME_HELP}
    if (kind != "volume" or arg) and (
        type(item.get("sent_at")) is not int
        or not -60 <= time.time() - item["sent_at"] < 600
    ):
        return {
            "text": "Команда для ПК устарела. Пришли её ещё раз, если она всё ещё нужна."
        }
    status = "partial"
    if checkpoint and (
        kind in {"apps", "windows", "system", "network", "network_full"}
        or (kind == "media" and arg == "status")
        or (kind == "volume" and not arg)
        or (kind == "files" and arg[0] in {"list", "read"})
    ):
        checkpoint(True)
    if kind in {"apps", "windows", "focus"}:
        status, text = await asyncio.to_thread(window_reply, kind, arg)
    elif kind == "system":
        report = await read_system_metrics()
        status, text = report.status, report.text
    elif kind == "network":
        status, text = await asyncio.to_thread(network_clients_reply)
    elif kind == "network_full":
        status, text = await full_network_reply()
    elif kind == "files":
        from .state import home

        status, text = await asyncio.to_thread(file_reply, root or home(), *arg)
    elif kind in {"site", "url"}:
        status, text = await open_owner_site(arg, catalog=kind == "site")
    elif kind == "play":
        from tools.content_play import play_content

        outcome = json.loads(await asyncio.to_thread(play_content, **arg))
        playing = outcome.get("playback_status") or {}
        if outcome.get("verification") in {
            "verified",
            "playback_verified_audio_unknown",
        } and playing.get("playing"):
            text = f"Плеер воспроизводит «{outcome.get('title') or arg['query']}»."
            if playing.get("muted"):
                text += " В плеере выключен звук."
            status = "success"
        else:
            text = (
                "Воспроизведение не подтверждено."
                if outcome.get("stage") != "search"
                else "Поиск не вернул подходящей записи."
            )
            status = "partial" if playing.get("navigation") else "unavailable"
    elif kind == "app":
        outcome = json.loads(
            await asyncio.to_thread(system_control.open_catalog_app, arg)
        )
        text = (
            f"Запустила {arg}."
            if outcome.get("success")
            else f"Не удалось запустить {arg} на ПК."
        )
        status = "success" if outcome.get("success") else "unavailable"
    elif kind == "player_off":
        from media.session import get_media_session

        session = get_media_session()
        if session.page is None or session.page.is_closed():
            status, text = "empty", "Что выключить? Вкладка плеера Агаты сейчас закрыта."
        elif await asyncio.to_thread(session.dispatch_command_sync, "stop"):
            status, text = "success", "Остановила воспроизведение."
        else:
            status, text = "unavailable", "Не удалось подтвердить остановку плеера."
    elif kind == "media" and arg == "status":
        status, text = await now_playing()
    elif kind == "media":
        action = "play_pause" if arg == "toggle" else arg
        outcome = json.loads(
            await asyncio.to_thread(system_control.control_media, action)
        )
        text = (
            f"Передала плееру команду «{_MEDIA_LABEL[arg]}»."
            if outcome.get("success")
            else f"Плеер не подтвердил команду «{_MEDIA_LABEL[arg]}»."
        )
        if outcome.get("verified"):
            text = f"Плеер подтвердил команду «{_MEDIA_LABEL[arg]}»."
        status = (
            "success"
            if outcome.get("verified")
            else ("partial" if outcome.get("success") else "unavailable")
        )
    else:
        if not arg:
            outcome = await asyncio.to_thread(_volume, "volume_get")
        elif arg.startswith(("+", "-")):
            action = "volume_up" if arg.startswith("+") else "volume_down"
            outcome = await asyncio.to_thread(_volume, action, step=abs(int(arg)))
        else:
            outcome = await asyncio.to_thread(_volume, "volume_set", level=int(arg))
        text = (
            f"Громкость ПК — {outcome['volume']}%."
            if outcome.get("success")
            else "Устройство вывода звука на ПК недоступно для управления громкостью."
        )
        status = "success" if outcome.get("success") else "unavailable"
    if observe:
        observe(_TOOL_NAMES[kind], status)
    return {"text": text}
