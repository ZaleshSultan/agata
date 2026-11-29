"""Describe how a turn arrived using only metadata supplied by the local transports."""
from contextvars import ContextVar

active_input_kind = ContextVar("agata_input_kind", default=None)

_TELEGRAM_LABELS = {
    "text": "текстовое сообщение",
    "voice": "голосовое сообщение",
    "audio": "аудиофайл",
    "image": "изображение",
    "attachment": "вложение",
    "mixed": "сообщения разных типов",
    "unknown": "способ ввода неизвестен",
}
_DESKTOP_LABELS = {"text": "текст с клавиатуры", "voice": "голос с микрофона"}


def input_kind(messages, desktop=False):
    if desktop:
        kind = messages[-1].get("input_kind", "text") if messages else "unknown"
        return kind if kind in ("voice", "text") else "unknown"

    kinds = set()
    for message in messages:
        attachments = message.get("attachments") or ()
        if attachments:
            for attachment in attachments:
                kind = attachment.get("kind")
                kinds.add(kind if kind in ("voice", "audio", "image") else "attachment")
        elif message.get("owner_voice") is True:
            kinds.add("voice")
        elif message.get("owner_typed") is True or message.get("text"):
            kinds.add("text")
        else:
            kinds.add("unknown")
    if not kinds:
        return "unknown"
    kind = kinds.pop() if len(kinds) == 1 else "mixed"
    if any(message.get("indirect") for message in messages):
        return "indirect_" + kind
    return kind


def input_label(surface, kind):
    if not isinstance(kind, str):
        kind = "unknown"
    if surface == "desktop":
        return "ПК · " + _DESKTOP_LABELS.get(kind, "способ ввода неизвестен")
    if surface == "telegram":
        indirect = kind.startswith("indirect_")
        if indirect:
            kind = kind.removeprefix("indirect_")
        label = _TELEGRAM_LABELS.get(kind, "способ ввода неизвестен")
        return "Telegram · " + label + (" (непрямая передача)" if indirect else "")
    return "Канал и способ ввода неизвестны"
