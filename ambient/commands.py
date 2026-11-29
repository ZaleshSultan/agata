"""Closed grammar for fresh, directly authored owner messages."""

import re
from urllib.parse import urlsplit

from .media_request import media_label, public_http_url

HELP = (
    "Напиши «Агата, я ухожу», «Присматривай за комнатой», «Сообщай о значимых изменениях», "
    "«Что происходило, пока меня не было?» или «Отключи наблюдение». "
    "Для подтверждения присутствия напиши «Агата, я дома».\n"
    "Например, «Когда я приду домой и зайду в комнату, поставь Монеточка — Монополия на YouTube». "
    "«Когда я приду в комнату, включи сериал 7 сезон 2 серия» можно дополнить ссылкой на плеер "
    "или словами «на Киного». Чтобы включить сейчас, начни с «Включи». "
    "Для повторения начни с «Каждый раз, когда…».\n"
    "«Ожидающие автоматизации», «Измени автоматизацию ID на новый трек», «Отмени автоматизацию ID».\n"
    "/ambient status · pending · show ID · sensors · memory · privacy · unlock · photos on|off · notify on|off\n"
    "/ambient pause|resume|cancel ID · edit ID название или ссылка · expires ID количество_часов\n"
    "/ambient return_watch on|off — ожидание входа до 30 минут по твоей команде о возвращении."
)

SIMPLE = {
    "я ухожу": "away",
    "присматривай за комнатой": "watch",
    "сообщай о значимых изменениях": "notify on",
    "что происходило, пока меня не было": "summary",
    "что происходило пока меня не было": "summary",
    "отключи наблюдение": "off",
    "включи режим приватности": "privacy",
    "отключи режим приватности": "unlock",
    "я дома": "home",
    "я вернулся домой": "home",
    "я вернулась домой": "home",
    "мои автоматизации": "rules",
    "ожидающие автоматизации": "pending",
    "покажи ожидающие автоматизации": "pending",
    "готовлюсь выйти из комнаты": "prepare_room",
    "я в комнате": "room_here",
    "это я, я в комнате": "room_here",
    "я вышел из комнаты": "room_away",
    "я вышла из комнаты": "room_away",
    "включи наблюдение только датчиками": "sensors",
}
_HOME = r"(?:приду|вернусь)\s+домой"
_ROOM = r"(?:приду|зайду|войду|вернусь)\s+в\s+комнату"
_MEDIA_VERB = r"(?:поставь|включи|запусти|воспроизведи)"
_WHEN = r"(?:(?P<repeat>каждый\s+раз)[,\s]+)?когда\s+я\s+"
_RETURN_PREFIX = (
    _WHEN + rf"(?:(?P<home>{_HOME})(?:\s+и\s+(?P<both>{_ROOM}))?|{_ROOM})\b"
)
RETURN = re.compile(
    _RETURN_PREFIX + rf"\s*[,—–-]?\s*{_MEDIA_VERB}\s+(?P<body>.+)",
    re.IGNORECASE | re.DOTALL,
)
_PROVIDER = r"(?:youtube|ют[ую]б[еа]?|kinogo|киного)"
_PROVIDER_START = re.compile(
    rf"^(?:на\s+(?:сайте\s+)?)?(?P<site>{_PROVIDER})(?:\s*[:,]\s*|\s+|$)", re.IGNORECASE
)
_PROVIDER_END = re.compile(
    rf"(?:^|\s+)(?:на\s+(?:сайте\s+)?)?(?P<site>{_PROVIDER})$", re.IGNORECASE
)
_URL = re.compile(r"""https?://[^\s<>\[\]«»"']+""", re.IGNORECASE)
_MARKDOWN_LINK = re.compile(r"\[([^\]\n]*)\]\((https?://[^\s)]+)\)", re.IGNORECASE)
_SEASON = r"сезон(?:а|е)?"
_EPISODE = r"сери[яюие]"
_EPISODE_PAIR = re.compile(r"(?<!\w)s(\d+)\s*e(\d+)(?!\w)", re.IGNORECASE | re.ASCII)


def _numbered(word):
    return re.compile(
        rf"(?<!\w)(?:([0-9]+)(?:-?(?:й|я|ю|ая|ой|ую))?\s+{word}|{word}\s*№?\s*([0-9]+))(?!\w)",
        re.IGNORECASE,
    )


def _extract_episode(text):
    numbers = {}
    if pair := _EPISODE_PAIR.search(text):
        numbers = {"season": pair[1], "episode": pair[2]}
        text = text[: pair.start()] + " " + text[pair.end() :]
        if _EPISODE_PAIR.search(text):
            return None
    for key, pattern in (("season", _NUMBERED_SEASON), ("episode", _NUMBERED_EPISODE)):
        matches = list(pattern.finditer(text))
        if not matches:
            continue
        if len(matches) > 1 or key in numbers:
            return None
        m = matches[0]
        numbers[key] = m[1] or m[2]
        text = text[: m.start()] + " " + text[m.end() :]
    if numbers and (
        len(numbers) != 2 or any(len(n) > 4 or int(n) == 0 for n in numbers.values())
    ):
        return None
    return text, {key: int(n) for key, n in numbers.items()}


_NUMBERED_SEASON = _numbered(_SEASON)
_NUMBERED_EPISODE = _numbered(_EPISODE)


def _site(name):
    return "kinogo" if name.casefold() in {"киного", "kinogo"} else "youtube"


def _take_link(text):
    for label, url in _MARKDOWN_LINK.findall(text):
        if _URL.fullmatch(label) and label != url:
            return None
    text = _MARKDOWN_LINK.sub(r"\2", text)
    matches = list(_URL.finditer(text))
    if not matches:
        return text, None
    if len(matches) != 1:
        return None
    match = matches[0]
    url = match[0]
    while url.endswith(")") and url.count(")") > url.count("("):
        url = url[:-1]
    if not public_http_url(url):
        return None
    # Discard surrounding link syntax and its preposition, preserving the supplied URL.
    prefix = text[: match.start()].rstrip(" (<[«")
    prefix = re.sub(
        r"(?:^|\s+)(?:по\s+ссылке|из\s+ссылки|ссылк[ау]|на\s+сайте|на)\s*:?\s*$",
        "",
        prefix,
        flags=re.IGNORECASE,
    )
    suffix = text[match.end() :].lstrip(" )>]»")
    return f"{prefix} {suffix}".strip(), url


def parse_media_request(text):
    """Parse a media target, preserving identifiers and the case of signed URLs."""
    if not isinstance(text, str) or not 0 < len(text) <= 3500:
        return None
    text = " ".join(text.split())
    link = _take_link(text)
    if link is None:
        return None
    text, url = link
    if re.search(
        r"(?:[a-z][\w+.-]*://|(?:file|javascript|data):|https?:)", text, re.IGNORECASE
    ):
        return None

    text = text.strip(" ,.:;!?")
    site = None
    for pattern in (_PROVIDER_START, _PROVIDER_END):
        if match := pattern.search(text):
            if site and site != _site(match["site"]):
                return None
            site = _site(match["site"])
            text = (text[: match.start()] + text[match.end() :]).strip(" ,.:;")
    parsed = _extract_episode(text)
    if parsed is None:
        return None
    title, numbers = parsed
    title = " ".join(title.strip(' ,.:;!?«»"').split())
    if url:
        parts = urlsplit(url)
        host = parts.hostname or ""
        url_site = None
        if host in {"user.kinogo.mu", "kinogo.mu"}:
            url_site = "kinogo"
        elif host in {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"}:
            url_site = "youtube"
        if site and site != url_site:
            return None
        if (
            url_site
            and title
            and parts.path in ("", "/")
            and not parts.query
            and not parts.fragment
        ):
            site, url = url_site, None
    if url and title.casefold() in {"это", "его", "видео", "сериал", "фильм"}:
        title = ""
    if len(title) > 180 or title and not title.isprintable() or not title and not url:
        return None
    if not url and site != "kinogo" and not numbers:
        return {"type": "play_youtube", "query": title}
    action = {"type": "play_web_video", "provider": "url" if url else site or "youtube"}
    if url:
        action["url"] = url
    if title:
        action["query"] = title
    return {**action, **numbers}


TRIGGER_PHRASES = {
    "я приду домой": "owner.arrived_home",
    "я вернусь домой": "owner.arrived_home",
    "я зайду в комнату": "owner.entered_room",
    "я войду в комнату": "owner.entered_room",
    "я приду домой и зайду в комнату": "owner.entered_room",
    "я уйду из дома": "owner.left_home",
    "я выйду из комнаты": "owner.left_room",
    "откроется дверь": "vision.door_opened",
    "закроется дверь": "vision.door_closed",
    "камера отключится": "camera.disconnected",
    "камера подключится": "camera.connected",
    "появится человек": "presence.person_detected",
    "изменится обстановка": "vision.scene_changed",
    "появится движение": "vision.motion_detected",
    "приблизится дедлайн": "lifeos.deadline_approaching",
    "рабочий стол станет доступен": "desktop.available",
}
TASKS = {
    "поздоровайся": "greet",
    "озвучь напоминания": "speak_reminders",
    "расскажи о дедлайнах": "lifeos_brief",
    "прочитай сводку": "away_summary",
    "отключи наблюдение": "stop_observation",
}


def parse(text):
    text = re.sub(r"^агата\s*[,!]?\s+", "", text.strip(), flags=re.IGNORECASE)
    if "://" not in text:
        text = text.strip(" .?!")
    key = text.casefold().replace("ё", "е")
    if key in SIMPLE:
        return SIMPLE[key], {}
    change = re.fullmatch(
        r"(отмени|покажи|измени)\s+автоматизацию\s+([0-9a-f]{16})(?:\s+на\s+(.{1,3500}))?",
        text,
        re.IGNORECASE,
    )
    if change:
        verb = {"отмени": "cancel", "покажи": "show", "измени": "edit"}[
            change[1].casefold()
        ]
        if (verb == "edit") != bool(change[3]):
            return "help", {}
        return verb, {"id": change[2].lower(), "value": change[3] or ""}
    match = RETURN.fullmatch(text)
    if match:
        action = parse_media_request(match["body"])
        if action is None:
            return "help", {}
        if match["home"] and not match["both"]:
            return "create_typed", {
                "description": "По возвращении домой · " + media_label(action),
                "trigger": "owner.arrived_home",
                "action": action,
                "repeat": bool(match["repeat"]),
            }
        return "create", {
            **(
                {"query": action["query"]}
                if action["type"] == "play_youtube"
                else {"action": action}
            ),
            "repeat": bool(match["repeat"]),
            "scope": "home" if match["home"] else "room",
        }
    immediate = re.fullmatch(rf"{_MEDIA_VERB}\s+(.+)", text, re.IGNORECASE | re.DOTALL)
    if immediate and re.search(
        rf"(?:\b{_PROVIDER}\b|\b(?:https?|file|javascript|data):)",
        immediate[1],
        re.IGNORECASE,
    ):
        action = parse_media_request(immediate[1])
        return ("play_now", {"action": action}) if action else ("help", {})
    conditional = re.fullmatch(
        r"(?:(каждый раз),?\s+)?когда\s+([^,]+),\s*(.+)", text, re.IGNORECASE
    )
    if conditional:
        trigger = TRIGGER_PHRASES.get(conditional[2].casefold())
        if trigger:
            step = conditional[3].casefold()
            if step in TASKS:
                action = {"type": TASKS[step]}
            elif app := re.fullmatch(
                r"открой (?:приложение )?([a-z0-9_-]{1,30})", step
            ):
                action = {"type": "open_app", "app": app[1]}
            elif music := re.fullmatch(
                r"(?:включи|поставь) (.{1,180}) на (?:youtube|ютубе?)",
                conditional[3],
                re.IGNORECASE,
            ):
                action = {"type": "play_youtube", "query": music[1]}
            else:
                return "help", {}
            return "create_typed", {
                "description": text,
                "trigger": trigger,
                "action": action,
                "repeat": bool(conditional[1]),
            }
    if key == "/ambient" or key.startswith("/ambient "):
        _, _, body = text.partition(" ")
        verb, _, args = body.strip().partition(" ")
        verb = verb.lower()
        if verb in {"rules", "active", "pending"} and (
            not args or (args.isascii() and args.isdecimal() and len(args) <= 4)
        ):
            return verb, {"page": max(1, int(args or "1"))}
        if verb in {"edit", "expires", "cancel", "resume", "pause", "show"}:
            ident, _, arg = args.partition(" ")
            return verb, {"id": ident, "value": arg.strip()}
        command = " ".join(body.lower().split())
        if command in {
            "status",
            "rules",
            "memory",
            "away",
            "watch",
            "sensors",
            "prepare_room",
            "room_here",
            "return_watch on",
            "return_watch off",
            "room_away",
            "summary",
            "off",
            "privacy",
            "unlock",
            "home",
            "photos on",
            "photos off",
            "notify on",
            "notify off",
        }:
            return command, {}
        return "help", {}
    # A partially understood deferred command must never become an immediate desktop action.
    if re.match(_RETURN_PREFIX, key, re.IGNORECASE):
        return "help", {}
    return None
