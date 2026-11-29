"""Validate and describe the media action stored in an owner's automation."""

import ipaddress
import re
from urllib.parse import urlsplit

MEDIA_TYPES = {"play_youtube", "play_web_video"}


def playback_failure(reason):
    return {
        "kinogo_access_required": "Kinogo запрашивает проверку посетителя.",
        "kinogo_ambiguous": "Нашла несколько одноимённых фильмов. Добавь год или пришли ссылку на нужную карточку.",
        "kinogo_title_not_found": "В каталоге Kinogo не нашла точного совпадения.",
        "kinogo_unavailable": "Поиск Kinogo сейчас недоступен.",
        "site_access_required": "Сайт ограничил доступ или запрашивает проверку посетителя.",
        "media_region_restricted": "Плеер сообщает, что видео недоступно в этом регионе.",
        "episode_unconfirmed": "На странице не удалось подтвердить запрошенные сезон и серию.",
        "media_page_unavailable": "Страница с видео недоступна.",
        "media_page_changed": "Во время проверки изменилась страница плеера.",
        "desktop_unavailable": "Для запуска нужен разблокированный рабочий стол.",
        "privacy_or_shutdown": "Режим приватности или остановка службы препятствуют запуску.",
        "youtube_match_missing": "На YouTube не нашла видео, соответствующее запросу.",
    }.get(reason, "Плеер не подтвердил воспроизведение.")


def public_http_url(value):
    """Check URL syntax only. The playback transport also validates resolved peers."""
    if not isinstance(value, str) or not 1 <= len(value) <= 2048:
        return False
    if any(c.isspace() or ord(c) < 32 or c in '\\<>"' for c in value):
        return False
    try:
        parts = urlsplit(value)
        host = (parts.hostname or "").rstrip(".").encode("idna").decode().lower()
        if (
            parts.scheme not in {"http", "https"}
            or not host
            or "%" in parts.netloc
            or parts.username is not None
            or parts.password is not None
            or parts.port not in (None, 443 if parts.scheme == "https" else 80)
        ):
            return False
    except (ValueError, UnicodeError):
        return False
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return bool(
            "." in host
            and not host.endswith(
                (".localhost", ".local", ".internal", ".onion", ".lan", ".home")
            )
            and re.fullmatch(r"[a-z0-9-]+(?:\.[a-z0-9-]+)*\.[a-z][a-z0-9-]+", host)
        )
    from telegram_agata.public_sources import public_ip

    return public_ip(str(address))


def valid_media(action):
    if not isinstance(action, dict):
        return False
    kind = action.get("type")
    query = action.get("query")
    has_title = (
        isinstance(query, str) and 0 < len(query.strip()) <= 200 and query.isprintable()
    )
    if kind == "play_youtube":
        return set(action) == {"type", "query"} and has_title
    if kind != "play_web_video":
        return False
    provider = action.get("provider")
    if provider not in ("url", "kinogo", "youtube"):
        return False
    fields = {"type", "provider"}
    if "season" in action or "episode" in action:
        if not all(
            type(action.get(k)) is int and 1 <= action[k] <= 9999
            for k in ("season", "episode")
        ):
            return False
        fields.update(("season", "episode"))
    if provider == "url":
        fields.add("url")
        if "query" in action:
            fields.add("query")
            if not has_title:
                return False
        return fields == action.keys() and public_http_url(action.get("url"))
    return fields | {"query"} == action.keys() and has_title


def media_label(action):
    if not valid_media(action):
        raise ValueError("invalid_media")
    if action["type"] == "play_youtube":
        return "YouTube · " + action["query"]
    source = action["provider"]
    if source == "url":
        label = urlsplit(action["url"]).hostname
        if action.get("query"):
            label += " · " + action["query"]
    else:
        label = (
            ("Kinogo" if source == "kinogo" else "YouTube") + " · " + action["query"]
        )
    if "season" in action:
        label += f" · сезон {action['season']}, серия {action['episode']}"
    return label
