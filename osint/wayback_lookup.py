"""Look up one exact public HTTPS page in Wayback Availability or its CDX index."""

import json
import re
from datetime import UTC, datetime
from urllib.parse import urlencode, urlsplit

from .starred_sources import _get, _json_object, _SourceError

_API = "https://archive.org/wayback/available"
_CDX = "https://web.archive.org/cdx/search/cdx"
_PROVIDER = "Wayback Machine"
_INPUT_ERROR = (
    "Укажи публичный HTTPS-адрес одной страницы с обычным путём. "
    "Убери параметры после ?, фрагмент после # и номер порта. "
    "Используй ссылку без паролей, токенов и приглашений."
)
_LABEL = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
_DOMAIN = re.compile(rf"(?:{_LABEL}\.)+(?:[a-z]{{2,63}}|xn--{_LABEL})")
_PRIVATE_SUFFIXES = {
    "arpa",
    "corp",
    "example",
    "home",
    "internal",
    "intranet",
    "invalid",
    "lan",
    "local",
    "localdomain",
    "localhost",
    "onion",
    "test",
}
_SEGMENT = re.compile(r"[@~A-Za-z0-9_-][A-Za-z0-9@._~-]{0,79}")
_CREDENTIAL = re.compile(
    r"(?:^|[._-])(?:password|passwd|reset|token|secret|credentials?|session|"
    r"invite|invitation|oauth|magiclink|api[-_]?key|private[-_]?key)(?:$|[._-])"
    r"|^(?:gh[pousr]_|github_pat_|sk[-_]|xox[baprs]-|AIza|eyJ[A-Za-z0-9_-]+\.)",
    re.IGNORECASE,
)


def _page_url(value):
    # Never send query parameters or encoded delimiters to the archive.
    if (
        not isinstance(value, str)
        or len(value) > 512
        or not value.isascii()
        or not value.startswith("https://")
        or re.search(r"[\s\x00-\x1f\x7f\\?#%*]", value)
    ):
        raise ValueError(_INPUT_ERROR)
    try:
        parts = urlsplit(value)
    except ValueError as exc:
        raise ValueError(_INPUT_ERROR) from exc
    host = parts.netloc.lower()
    if (
        len(host) > 253
        or not _DOMAIN.fullmatch(host)
        or host.rsplit(".", 1)[-1] in _PRIVATE_SUFFIXES
    ):
        raise ValueError(_INPUT_ERROR)
    path = parts.path or "/"
    segments = path[1:].removesuffix("/").split("/") if path != "/" else []
    if len(segments) > 12 or any(
        not _SEGMENT.fullmatch(segment)
        or _CREDENTIAL.search(segment)
        or re.search(r"[A-Za-z0-9_]{32,}", segment)
        for segment in segments
    ):
        raise ValueError(_INPUT_ERROR)
    return "https://" + host + path


async def archive_reply(target: str) -> str:
    """Return a verified replay link and the HTTP status reported for that capture."""
    original = _page_url(target)
    source = _API + "?" + urlencode({"url": original})
    try:
        reply = await _get(source, _PROVIDER)
    except _SourceError:
        return await _cdx_reply(original)
    data = _json_object(reply, _PROVIDER)
    if "url" in data and data["url"] != original:
        raise _SourceError("Wayback Machine вернул сведения о другом адресе.")
    snapshots = data.get("archived_snapshots")
    if not isinstance(snapshots, dict):
        raise _SourceError("Wayback Machine не вернул сведения о доступности снимка.")
    closest = snapshots.get("closest")
    if not snapshots or isinstance(closest, dict) and closest.get("available") is False:
        return f"Wayback Machine не указал доступную архивную копию для {original}"
    if not isinstance(closest, dict) or closest.get("available") is not True:
        raise _SourceError("Wayback Machine не подтвердил доступность снимка.")
    stamp, status, replay = (
        closest.get("timestamp"),
        str(closest.get("status")),
        closest.get("url"),
    )
    return _capture(original, stamp, status, replay, source)


async def _cdx_reply(original):
    source = (
        _CDX
        + "?"
        + urlencode(
            {
                "url": original,
                "matchType": "exact",
                "limit": -1,
                "output": "json",
                "fl": "timestamp,original,statuscode",
                "filter": "original:^" + re.escape(original) + "$",
            }
        )
    )
    body = await _get(source, "Индекс Wayback CDX")
    try:
        results = json.loads(body) if body else []
    except (ValueError, RecursionError) as exc:
        raise _SourceError(
            "Индекс Wayback CDX вернул неподдерживаемый формат."
        ) from exc
    fields = ["timestamp", "original", "statuscode"]
    if results in ([], [fields]):
        return f"Wayback CDX не указал архивную копию для {original}\n{source}"
    if (
        not isinstance(results, list)
        or len(results) != 2
        or results[0] != fields
        or not isinstance(results[1], list)
        or len(results[1]) != 3
    ):
        raise _SourceError("Индекс Wayback CDX вернул неподдерживаемый формат.")
    stamp, captured_url, code = results[1]
    if captured_url != original:
        raise _SourceError("Индекс Wayback CDX вернул запись для другого адреса.")
    replay = f"https://web.archive.org/web/{stamp}/{original}"
    return _capture(original, stamp, str(code), replay, source)


def _capture(original, stamp, status, replay, source):
    if (
        not isinstance(stamp, str)
        or not re.fullmatch(r"[0-9]{14}", stamp)
        or not re.fullmatch(r"[2-5][0-9]{2}", status)
    ):
        raise _SourceError(
            "Wayback Machine вернул некорректную дату или HTTP-статус снимка."
        )
    try:
        captured = datetime.strptime(stamp, "%Y%m%d%H%M%S").replace(tzinfo=UTC)
    except ValueError as exc:
        raise _SourceError("Wayback Machine вернул некорректную дату снимка.") from exc
    # The documented API can return an HTTP replay URL. Only upgrade its outer
    # scheme. The original page, path, scheme and capture timestamp must all match.
    replay_path = f"web.archive.org/web/{stamp}/{original}"
    if replay not in ("https://" + replay_path, "http://" + replay_path):
        raise _SourceError(
            "Wayback Machine не подтвердил снимок точного адреса страницы."
        )
    return (
        f"Wayback Machine · {captured:%d.%m.%Y %H:%M:%S} UTC\n"
        f"Исходная страница — {original}\n"
        f"HTTP-статус при сохранении — {status}\n"
        f"Архивная копия — https://{replay_path}\n"
        f"Источник — {source}"
    )
