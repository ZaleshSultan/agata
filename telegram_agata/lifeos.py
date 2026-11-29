"""Owner-scoped client for the versioned LifeOS read API."""

import datetime as dt
import json
import os
from pathlib import Path
import re
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import build_opener, HTTPRedirectHandler, ProxyHandler, Request


OPERATIONS = ("day", "schedule", "calendar", "deadlines", "grades", "sources", "workouts", "course_reports",
              "tasks", "projects", "goals", "habits", "progress", "finance", "workout_plan", "academic_results")
DATED = ("day", "schedule", "deadlines")
_TOKEN = re.compile(r"agata1_[A-Za-z0-9_-]{43}")
_MAX_BYTES = 256 * 1024


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _origin(value: str) -> str:
    parsed = urlsplit(value)
    if (not parsed.hostname or parsed.username is not None or parsed.password is not None
        or parsed.query or parsed.fragment or parsed.path not in ("", "/")
        or parsed.scheme not in ("http", "https")
        or (parsed.scheme == "http" and parsed.hostname not in ("127.0.0.1", "::1"))):
        raise ValueError("LifeOS requires an HTTPS origin or a loopback HTTP origin")
    # Triggers validation of the operator-provided port.
    _ = parsed.port
    return value.rstrip("/")


class LifeOSClient:
    def __init__(self, base_url="", token_file=None):
        try:
            self.base_url = _origin(base_url) if base_url else None
        except ValueError:
            self.base_url = None
        self.token_file = Path(token_file).expanduser() if token_file else None
        self.verified = False
        self._http = build_opener(ProxyHandler({}), _NoRedirect())

    @classmethod
    def from_env(cls):
        return cls(os.getenv("AGATA_LIFEOS_BASE_URL", ""), os.getenv("AGATA_LIFEOS_TOKEN_FILE"))

    def _token(self):
        if not self.token_file or not self.token_file.is_absolute():
            return None
        try:
            with self.token_file.open("r", encoding="ascii") as stream:
                content = stream.read(129)
        except (OSError, ValueError):
            return None
        token = content.strip()
        return token if len(content) <= 128 and _TOKEN.fullmatch(token) else None

    @property
    def configured(self):
        return bool(self.base_url and self._token())

    def read(self, operation: str, date: str | None = None) -> dict:
        if operation not in OPERATIONS or (date is not None and operation not in DATED):
            return self._failure("error", "invalid_operation_or_parameters")
        return self._request(operation, date=date)

    def create_task(self, title: str, request_id: str):
        if (not isinstance(title, str) or not 1 <= len(title.strip()) <= 500
                or not isinstance(request_id, str) or not re.fullmatch(r"agata:[A-Za-z0-9_-]{2,86}", request_id)):
            return self._failure("error", "invalid_task")
        return self._request("task_create", payload={"title": title.strip(), "requestId": request_id})

    def update_task(self, operation, ref, revision, date=None):
        if (operation not in {"task_complete", "task_reschedule"}
                or not isinstance(ref, str) or not re.fullmatch(r"[a-f0-9]{64}", ref)
                or not isinstance(revision, str) or not 10 <= len(revision) <= 48):
            return self._failure("error", "invalid_task")
        payload = {"ref": ref, "expectedUpdatedAt": revision}
        if operation == "task_reschedule":
            try:
                if dt.date.fromisoformat(date).isoformat() != date:
                    raise ValueError
            except (ValueError, TypeError):
                return self._failure("error", "invalid_date")
            payload["date"] = date
        elif date is not None:
            return self._failure("error", "invalid_task")
        return self._request(operation, payload=payload)

    @staticmethod
    def _failure(status, detail):
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        return dict(status=status, source="LifeOS", retrieved_at=now, updated_at=None, data=None, detail=detail)

    def _request(self, operation, *, date=None, payload=None):
        failure = self._failure
        if date is not None:
            try:
                if not isinstance(date, str) or dt.date.fromisoformat(date).isoformat() != date:
                    raise ValueError
            except ValueError:
                return failure("error", "invalid_date")
        token = self._token()
        if not self.base_url or not token:
            return failure("unavailable", "not_configured")
        path = "/api/agata/v1/" + operation
        if date is not None:
            path += "?" + urlencode({"date": date})
        request = Request(self.base_url + path, data=json.dumps(payload).encode() if payload is not None else None, headers={
            "Authorization": "Bearer " + token,
            "Accept": "application/json",
            **({"Content-Type": "application/json"} if payload is not None else {}),
            "User-Agent": "Agata-LifeOS/1.0",
        })
        try:
            with self._http.open(request, timeout=12) as response:
                if response.status != 200 or response.headers.get_content_type() != "application/json":
                    return failure("error", "invalid_response")
                raw = response.read(_MAX_BYTES + 1)
                if len(raw) > _MAX_BYTES:
                    return failure("error", "response_too_large")
                envelope = json.loads(raw)
                result = envelope.get("data") if isinstance(envelope, dict) else None
                if (not isinstance(result, dict) or result.get("version") != 1 or result.get("operation") != operation
                    or result.get("status") not in ("success", "empty", "partial", "stale", "unavailable")
                    or not isinstance(result.get("source"), str) or not isinstance(result.get("data"), dict)
                    or not isinstance(result.get("retrieved_at"), str)):
                    return failure("error", "invalid_response")
                self.verified = True
                return result
        except HTTPError as error:
            with error:
                if error.code in (401, 403):
                    self.verified = False
                    return failure("unavailable", "invalid_or_revoked_grant" if error.code == 401 else "scope_or_profile_denied")
                if error.code == 404:
                    return failure("unavailable", "route_unavailable")
                if error.code == 409:
                    return failure("error", "task_changed")
                if 300 <= error.code < 400:
                    return failure("error", "redirect_rejected")
                return failure("error", f"lifeos_http_{error.code}")
        except (ValueError, RecursionError):
            return failure("error", "invalid_response")
        except (URLError, OSError, TimeoutError):
            return failure("error", "connection_failed")
