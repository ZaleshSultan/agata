"""Read only the owner-bound LifeOS study plan; never accept URLs from a tool call."""

from __future__ import annotations

import json
import math
import os
import re
from datetime import date, datetime, timezone
from typing import Any, Callable, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


STUDY_PLAN_PATH = "/api/integrations/agata/study-plan"
MAX_RESPONSE_BYTES = 512 * 1024
MAX_PLAN_AGE_SECONDS = 15 * 60
REQUEST_TIMEOUT_SECONDS = 10

_ERROR_MESSAGES = {
    "not_configured": "Подключение к учебному плану LifeOS не настроено.",
    "invalid_configuration": "Проверь HTTPS-адрес LifeOS и отдельный токен учебного плана.",
    "unauthorized": "LifeOS отклонил токен: он отсутствует, истёк или отозван.",
    "forbidden": "У токена нет доступа к учебному плану этого профиля.",
    "unavailable": "LifeOS сейчас не отвечает. Свежий учебный план не получен.",
    "redirect_rejected": "LifeOS вернул перенаправление. Токен на другой адрес не отправлен.",
    "response_too_large": "Ответ LifeOS превысил допустимый размер.",
    "invalid_response": "LifeOS вернул учебный план неизвестного или некорректного формата.",
    "stale_plan": "LifeOS вернул устаревший учебный план. Нужен свежий ответ сервера.",
}


class StudyPlanError(Exception):
    """Safe public error: deliberately excludes URLs, tokens and response bodies."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(_ERROR_MESSAGES[code])


def _invalid() -> None:
    raise StudyPlanError("invalid_response")


def _object(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        _invalid()
    return value


def _text(value: Any, limit: int = 500, *, empty: bool = False) -> str:
    if not isinstance(value, str) or len(value) > limit or (not empty and not value.strip()):
        _invalid()
    if any(ord(character) < 32 and character not in "\n\r\t" for character in value):
        _invalid()
    return value


def _optional_text(value: Any, limit: int = 500) -> str | None:
    return None if value is None else _text(value, limit)


def _number(value: Any, maximum: int) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _invalid()
    if not 0 <= value <= maximum or not math.isfinite(value):
        _invalid()
    return value


def _boolean(value: Any) -> bool:
    if not isinstance(value, bool):
        _invalid()
    return value


def _array(value: Any, maximum: int) -> list[Any]:
    if not isinstance(value, list) or len(value) > maximum:
        _invalid()
    return value


def _date(value: Any) -> str:
    value = _text(value, 10)
    try:
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            _invalid()
        date.fromisoformat(value)
    except ValueError:
        _invalid()
    return value


def _instant(value: Any) -> datetime:
    value = _text(value, 40)
    try:
        if "T" not in value:
            _invalid()
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            _invalid()
        return parsed
    except ValueError:
        _invalid()
    raise AssertionError("unreachable")


def _nullable_instant(value: Any) -> str | None:
    if value is not None:
        _instant(value)
    return value


def _clock(value: Any) -> str:
    value = _text(value, 5)
    if not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", value):
        _invalid()
    return value


def _interval(value: dict[str, Any], *, maximum_hours: int) -> dict[str, str]:
    start = _instant(value.get("startsAt"))
    end = _instant(value.get("endsAt"))
    if not 0 < (end - start).total_seconds() <= maximum_hours * 3600:
        _invalid()
    return {"startsAt": value["startsAt"], "endsAt": value["endsAt"]}


def validate_study_plan(payload: Any, *, now: datetime | None = None) -> dict[str, Any]:
    """Validate the v1 projection and return only the documented public fields.

    Fresh generation does not prove fresh university sources: their warnings and
    the server's partial status remain in the returned plan without modification.
    """
    data = _object(_object(payload).get("data"))
    if type(data.get("version")) is not int or data["version"] != 1:
        _invalid()
    generated = _instant(data.get("generatedAt"))
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None or current.utcoffset() is None:
        raise ValueError("The clock must return an aware datetime")
    age = (current - generated).total_seconds()
    if age > MAX_PLAN_AGE_SECONDS or age < -120:
        raise StudyPlanError("stale_plan")
    timezone_name = _text(data.get("timezone"), 100)
    try:
        plan_timezone = ZoneInfo(timezone_name)
    except (ZoneInfoNotFoundError, ValueError):
        _invalid()
    plan_date = _date(data.get("date"))
    if generated.astimezone(plan_timezone).date().isoformat() != plan_date:
        _invalid()
    if not isinstance(data.get("status"), str) or data["status"] not in {"ready", "partial"}:
        _invalid()
    warnings = [_text(item, 1500) for item in _array(data.get("warnings"), 1000)]
    days = []
    day_dates: set[str] = set()
    for item in _array(data.get("days"), 28):
        item = _object(item)
        day_date = _date(item.get("date"))
        if day_date in day_dates:
            _invalid()
        day_dates.add(day_date)
        commitments = []
        for commitment in _array(item.get("commitments"), 2000):
            commitment = _object(commitment)
            commitments.append({
                "id": _text(commitment.get("id"), 200),
                "title": _text(commitment.get("title")),
                "kind": _text(commitment.get("kind"), 64),
                # The server retains full multi-day events on every affected day,
                # including a whole-horizon "availability unverified" reservation.
                **_interval(commitment, maximum_hours=31 * 24 + 2),
            })
        blocks = []
        for block in _array(item.get("blocks"), 500):
            block = _object(block)
            blocks.append({
                "workItemId": _text(block.get("workItemId"), 200),
                "kind": _text(block.get("kind"), 64),
                "courseTitle": _optional_text(block.get("courseTitle"), 300),
                "title": _text(block.get("title")),
                **_interval(block, maximum_hours=24),
                "estimated": _boolean(block.get("estimated")),
                "reason": _text(block.get("reason"), 1500),
            })
        days.append({
            "date": day_date,
            "commitments": commitments,
            "blocks": blocks,
            # A local civil day can contain 25 actual hours at the DST fall-back.
            "availableMinutes": _number(item.get("availableMinutes"), 1500),
            "plannedMinutes": _number(item.get("plannedMinutes"), 1500),
        })
    work_items = []
    for item in _array(data.get("workItems"), 500):
        item = _object(item)
        work_items.append({
            "id": _text(item.get("id"), 200),
            "title": _text(item.get("title")),
            "kind": _text(item.get("kind"), 64),
            "courseTitle": _optional_text(item.get("courseTitle"), 300),
            "dueAt": _nullable_instant(item.get("dueAt")),
            "classStartsAt": _nullable_instant(item.get("classStartsAt")),
            "estimatedMinutes": (
                None if item.get("estimatedMinutes") is None
                else _number(item["estimatedMinutes"], 525600)
            ),
            "completedMinutes": _number(item.get("completedMinutes"), 525600),
            "status": _text(item.get("status"), 64),
            "source": _optional_text(item.get("source"), 200),
            "sourceRef": _optional_text(item.get("sourceRef"), 1200),
        })
    notifications = _object(data.get("notifications"))
    return {
        "version": 1,
        "generatedAt": data["generatedAt"],
        "timezone": timezone_name,
        "date": plan_date,
        "status": data["status"],
        "warnings": warnings,
        "briefing": _text(data.get("briefing"), 20000, empty=True),
        "days": days,
        "workItems": work_items,
        "notifications": {
            "enabled": _boolean(notifications.get("enabled")),
            "morningTime": _clock(notifications.get("morningTime")),
            "quietStart": _clock(notifications.get("quietStart")),
            "quietEnd": _clock(notifications.get("quietEnd")),
        },
    }


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class StudyPlanClient:
    """A dedicated token can read this one route, never choose a different owner."""

    def __init__(
        self,
        base_url: str,
        token: str,
        *,
        opener: Any = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        try:
            parsed = urlsplit(base_url)
            if (
                parsed.scheme != "https"
                or not parsed.hostname
                or parsed.username is not None
                or parsed.password is not None
                or parsed.path not in {"", "/"}
                or parsed.query
                or parsed.fragment
                or parsed.port == 0
                or any(character.isspace() or ord(character) < 32 for character in base_url)
                or not re.fullmatch(r"[A-Za-z0-9._~+/\-]{32,512}={0,2}", token)
            ):
                raise ValueError()
        except (ValueError, TypeError):
            raise StudyPlanError("invalid_configuration") from None
        self._url = base_url.rstrip("/") + STUDY_PLAN_PATH
        self._token = token
        self._opener = opener or build_opener(_NoRedirect())
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None, **kwargs: Any) -> StudyPlanClient:
        values = os.environ if env is None else env
        base_url = values.get("LIFEOS_BASE_URL", "")
        token = values.get("LIFEOS_STUDY_TOKEN", "")
        if not base_url or not token:
            raise StudyPlanError("not_configured")
        return cls(base_url, token, **kwargs)

    def get_study_plan(self) -> dict[str, Any]:
        request = Request(self._url, method="GET", headers={
            "Authorization": "Bearer " + self._token,
            "Accept": "application/json",
            "Accept-Encoding": "identity",
            "User-Agent": "Agata-LifeOS-Study/1",
        })
        try:
            with self._opener.open(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
                if response.geturl() != self._url or 300 <= response.status < 400:
                    raise StudyPlanError("redirect_rejected")
                if response.status != 200:
                    raise StudyPlanError("unavailable")
                if response.headers.get_content_type() != "application/json":
                    raise StudyPlanError("invalid_response")
                if response.headers.get("Content-Encoding", "identity").lower() != "identity":
                    raise StudyPlanError("invalid_response")
                length = response.headers.get("Content-Length")
                if length is not None:
                    try:
                        declared_length = int(length)
                    except ValueError:
                        raise StudyPlanError("invalid_response") from None
                    if declared_length < 0:
                        raise StudyPlanError("invalid_response")
                    if declared_length > MAX_RESPONSE_BYTES:
                        raise StudyPlanError("response_too_large")
                body = response.read(MAX_RESPONSE_BYTES + 1)
                if len(body) > MAX_RESPONSE_BYTES:
                    raise StudyPlanError("response_too_large")
        except HTTPError as exc:
            code = exc.code
            exc.close()
            if 300 <= code < 400:
                raise StudyPlanError("redirect_rejected") from None
            raise StudyPlanError({401: "unauthorized", 403: "forbidden"}.get(code, "unavailable")) from None
        except (URLError, OSError, TimeoutError):
            raise StudyPlanError("unavailable") from None
        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, RecursionError):
            raise StudyPlanError("invalid_response") from None
        return validate_study_plan(payload, now=self._clock())
