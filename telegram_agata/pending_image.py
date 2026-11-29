"""Match an owner's forthcoming Telegram image with a question in the shared chat."""

import json
import re
import time


_KEY = "pending_image_request"
_LIFETIME = 3600
_SCREENSHOT = re.compile(r"\b(?:скрин(?:шот)?(?:а|у|е|ы|ов|ом|чик)?|сним(?:ок|ки|ка)\s+экрана|screenshot)\b", re.I)
_PHOTO = re.compile(r"\b(?:фото(?:графи\w*)?|фотк\w*|photo)\b", re.I)
_IMAGE = re.compile(r"\b(?:картинк\w*|изображени\w*|снимок|снимки|image)\b", re.I)
_SEND = re.compile(r"\b(?:пришлю|отправлю|скину|сброшу|вышлю|перешлю|загружу|прикреплю|залью|закину)\b", re.I)
_UPLOAD_REQUEST = re.compile(
    r"(?:^|(?<=[.!?\n]))\s*(?:пожалуйста[, ]+)?(?:(?:можешь|можете)\s+)?"
    r"(?:пришли(?:те)?|прислать|отправь(?:те)?|отправить|скинь(?:те)?|скинуть|прикрепи(?:те)?|прикрепить)"
    r"\b[^.!?\n]{0,100}\b(?:фото(?:графи\w*)?|фотк\w*|скрин\w*|снимок|изображени\w*|картинк\w*)\b",
    re.I,
)
_UPLOAD_ACK = re.compile(
    r"(?:да[, ]+|хорошо[, ]+|ок[, ]+)?(?:(?:я|сейчас|позже|потом)\s+)*"
    r"(?:пришлю|отправлю|скину|сброшу|вышлю|загружу|прикреплю)\s+"
    r"(?:фото(?:графи\w*)?|фотк\w*|скрин\w*|изображени\w*|снимок(?: экрана)?)"
    r"(?: (?:в|через) (?:тг|телеграм\w*|telegram))?[.! ]*",
    re.I,
)
_NEGATED = re.compile(r"\bне\s+(?:(?:сейчас|сегодня|сразу|потом|позже)\s+)?$", re.I)
_HYPOTHETICAL = re.compile(r"\bесли\s+(?:я\s+)?(?:(?:сейчас|потом|позже)\s+)?$", re.I)
_LABELS = {"screenshot": "скриншот", "photo": "фото", "image": "фото или скриншот"}


def expected_image_kind(text):
    if _SCREENSHOT.search(text):
        return "screenshot"
    if _PHOTO.search(text):
        return "photo"
    return "image"


def expects_future_image(text):
    for sentence in re.split(r"[.!?;\n]", text):
        if not (_SCREENSHOT.search(sentence) or _PHOTO.search(sentence) or _IMAGE.search(sentence)):
            continue
        for match in _SEND.finditer(sentence):
            prefix = sentence[:match.start()]
            if not _NEGATED.search(prefix) and not _HYPOTHETICAL.search(prefix):
                return True
    return False


def requested_upload_kind(answer):
    match = _UPLOAD_REQUEST.search(answer)
    return expected_image_kind(match[0]) if match else None


def upload_acknowledgement(text):
    return bool(_UPLOAD_ACK.fullmatch(text.strip()))


def image_prompt(kind, focus=""):
    label = _LABELS.get(kind, _LABELS["image"])
    prompt = f"Пришли {label} в наш личный чат в Telegram."
    focus = focus.strip()[:1000].rstrip(".")
    if focus and not _UPLOAD_REQUEST.match(focus):
        prompt += " Покажи " + focus + "."
    return prompt


def _encoded(pending):
    return json.dumps(pending, ensure_ascii=False, sort_keys=True)


def _save_pending(db, pending):
    now = int(time.time())
    pending = {**pending, "created_at": now, "expires_at": now + _LIFETIME}
    db.execute("INSERT OR REPLACE INTO telegram_settings(key,value) VALUES(?,?)", (_KEY, _encoded(pending)))
    return pending


def create_pending(db, ident, question, kind, focus="", *, return_voice=False):
    pending = {
        "id": ident, "question": question[:8000], "kind": kind if kind in _LABELS else "image",
        "focus": focus.strip()[:1000],
    }
    if return_voice and ident < 0:
        pending["return_voice"] = True
    return _save_pending(db, pending)


def acknowledge_pending(db, pending, ident):
    # Keep the original request and its return channel when the owner switches devices.
    if ident > 0:
        pending = {**pending, "telegram_ack": ident}
    return _save_pending(db, pending)


def read_pending(state):
    try:
        pending = json.loads(state.setting(_KEY) or "null")
    except (TypeError, ValueError):
        return None
    if not isinstance(pending, dict):
        return None
    created, expires, ident = (pending.get(k) for k in ("created_at", "expires_at", "id"))
    now = int(time.time())
    if (any(type(value) is not int for value in (created, expires, ident))
            or not created <= now < expires
            or not isinstance(pending.get("question"), str)
            or not isinstance(pending.get("focus"), str)
            or type(pending.get("telegram_ack", 0)) is not int
            or pending.get("kind") not in ("screenshot", "photo", "image")):
        return None
    return pending


def matching_pending(state, messages):
    pending = read_pending(state) if messages else None
    if pending is None:
        return None
    created, expires, ident = (pending[k] for k in ("created_at", "expires_at", "id"))
    ack = pending.get("telegram_ack", 0)
    now = int(time.time())
    for item in messages:
        sent_at = item.get("sent_at")
        message_id = item.get("id")
        reply = item.get("reply_origin") or item.get("reply_to")
        attachments = item.get("attachments")
        if (item.get("indirect") or item.get("problem") or type(message_id) is not int or message_id <= 0
                or message_id <= max(ident, ack) or type(sent_at) is not int
                or not created <= sent_at <= min(now + 60, expires)
                or (reply is not None and reply not in (ident, ack)) or (item.get("text") or "").lstrip().startswith("/")
                or not attachments or any(a.get("kind") != "image" for a in attachments)):
            return None
    return pending


def clear_pending(db, pending, *, answer=None):
    cleared = db.execute("DELETE FROM telegram_settings WHERE key=? AND value=?", (_KEY, _encoded(pending)))
    if cleared.rowcount and pending.get("return_voice") is True and pending["id"] < 0 and answer and answer.strip():
        now = int(time.time())
        db.execute("DELETE FROM desktop_voice_replies WHERE expires_at<=?", (now,))
        db.execute("INSERT OR IGNORE INTO desktop_voice_replies(request_id,text,expires_at) VALUES(?,?,?)",
                   (pending["id"], answer.strip()[:8000], now + _LIFETIME))
