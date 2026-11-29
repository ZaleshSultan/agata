"""Recognize a single page explicitly requested by the owner on either surface."""

import re

_LINK = re.compile(
    r"(?:(?:https?://)[^\s<>]+|(?:[\w-]+\.)+[a-zA-Zа-яА-Я]{2,63}(?::\d+)?(?:/[^\s<>]*)?)",
    re.I,
)
_REQUEST = re.compile(
    r"(?:(?:агата|агаточка)[, ]+)?(?:пожалуйста[, ]+)?(?:открой|прочитай|покажи|посмотри|зайди на|перейди на)"
    r"(?:\s+(?:мне|в браузере|в obscura|сайт|ссылку|страницу))*\s+",
    re.I,
)
USAGE = "Напиши /browse https://example.org или «прочитай страницу example.org»."


def browse_url(text):
    """None for unrelated messages, empty string for a command missing a valid URL."""
    text = text.strip()
    if re.fullmatch(
        r"(?:(?:агата|агаточка)[, ]+)?(?:открой|запусти) (?:браузер(?: obscura)?|obscura)[.!?]?",
        text,
        re.IGNORECASE,
    ):
        return ""
    command, _, args = text.partition(" ")
    explicit = command.casefold() == "/browse"
    match = _REQUEST.match(text)
    target = (
        (args if explicit else text[match.end() :] if match else text)
        .strip()
        .strip("<>")
    )
    target = target.rstrip(".,!")
    if _LINK.fullmatch(target):
        return target if "://" in target else "https://" + target
    return "" if explicit else None
