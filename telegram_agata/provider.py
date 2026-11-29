"""Responses/SSE over direct Sign in with ChatGPT. No SDK credential discovery."""

from __future__ import annotations

import asyncio
import json
import os
import re
import time

import httpx

from .auth import Accounts, API, REQUIRED, ServiceError


def configured_effort(model):
    effort = os.getenv("AGATA_CHATGPT_REASONING_EFFORT", "").strip().lower()
    if not effort:
        return None
    if os.getenv("AGATA_CHATGPT_MODEL") != model["slug"]:
        raise ServiceError("reasoning_model_required")
    levels = model.get("supported_reasoning_levels")
    if levels is None:
        # Older catalogs omit this field. The server still checks the model's capability.
        allowed = {"none", "minimal", "low", "medium", "high", "xhigh", "max"}
    else:
        if not isinstance(levels, list):
            raise ServiceError("invalid_model_catalog")
        allowed = {
            level["effort"]
            for level in levels
            if isinstance(level, dict) and isinstance(level.get("effort"), str)
        }
    if effort not in allowed:
        raise ServiceError("reasoning_effort_unsupported")
    return effort


def failure(code, status=None):
    if code == "subscription_sharing_user_not_eligible":
        return ServiceError("account_ineligible")
    if status == 429 or code in {
        "rate_limit_exceeded",
        "subscription_sharing_usage_limit_exceeded",
    }:
        return ServiceError("usage_limit")
    if status == 503 or code in {
        "subscription_sharing_usage_unavailable",
        "subscription_sharing_user_unavailable",
        "insufficient_quota",
    }:
        return ServiceError("usage_unavailable")
    if code in {
        "chatpass_v2_scope_not_authorized",
        "chatpass_v2_invalid_authorization_context",
    }:
        return ServiceError("permission_denied")
    if code == "subscription_sharing_unsupported_capability":
        return ServiceError("unsupported_capability")
    if status == 401:
        return ServiceError("login_required")
    if status == 403:
        return ServiceError("permission_denied")
    if code in {
        "invalid_image",
        "unsupported_image",
        "invalid_image_format",
        "image_parse_error",
    }:
        return ServiceError("vision_unavailable")
    return ServiceError("provider_rejected_request")


def _identifier(value):
    return (
        value
        if isinstance(value, str)
        and re.fullmatch(r"[\w.\[\]-]{1,128}", value, re.ASCII)
        else None
    )


def admission_failure(res, body):
    try:
        envelope = json.loads(body)
    except (ValueError, UnicodeError):
        envelope = None
    error = envelope.get("error") if isinstance(envelope, dict) else None
    code = _identifier(error.get("code")) if isinstance(error, dict) else None
    failure_info = failure(code, res.status_code)
    failure_info.http_status = res.status_code
    failure_info.request_id = _identifier(res.headers.get("x-request-id"))
    failure_info.server_code = code
    failure_info.parameter = (
        _identifier(error.get("param")) if isinstance(error, dict) else None
    )
    failure_info.body_shape = (
        "error"
        if isinstance(error, dict)
        else "detail"
        if isinstance(envelope, dict) and "detail" in envelope
        else "other"
    )
    return failure_info


async def completed_output(lines):
    fields = []
    async for line in lines:
        if line.startswith("data:"):
            fields.append(line[5:].lstrip(" "))
            continue
        if line or not fields:
            continue
        value = "\n".join(fields)
        fields.clear()
        if value == "[DONE]":
            break
        try:
            event = json.loads(value)
        except ValueError as exc:
            raise ServiceError("invalid_stream") from exc
        if not isinstance(event, dict):
            raise ServiceError("invalid_stream")
        kind = event.get("type")
        response = event.get("response") or {}
        if not isinstance(response, dict):
            raise ServiceError("invalid_stream")
        if kind == "response.completed":
            if (
                response.get("status") != "completed"
                or not isinstance(response.get("output"), list)
                or not all(isinstance(item, dict) for item in response["output"])
            ):
                raise ServiceError("invalid_completion")
            return response["output"]
        if kind == "response.incomplete":
            raise ServiceError("incomplete_response")
        if kind in {"response.failed", "error"}:
            error = response.get("error") or event.get("error") or event
            code = _identifier(error.get("code")) if isinstance(error, dict) else None
            info = failure(code)
            info.server_code = code
            info.parameter = (
                _identifier(error.get("param")) if isinstance(error, dict) else None
            )
            info.body_shape = kind
            raise info
    raise ServiceError("interrupted_stream")


class Subscription:
    name = "chatgpt_subscription"

    def __init__(self, accounts=None):
        self.accounts = accounts or Accounts()
        self.catalog = []
        self.checked = 0
        self.registration = None
        self._verified = set()
        self._limited = set()

    def _active(self):
        record = self.accounts.active()
        return (
            record.get("client_id"),
            record.get("session_id"),
            bool(record.get("refresh_token")),
        )

    @property
    def verified(self):
        if self.registration != self._active():
            return set()
        return self._verified

    def resume(self):
        self._limited.discard(self._active())

    async def models(self, refresh=False):
        registration = self._active()
        rec = self.accounts.active()
        if rec.get("plan_disabled"):
            raise ServiceError("consent_required")
        if not registration[0] or not registration[2]:
            raise ServiceError("login_required")
        if not REQUIRED.issubset(rec.get("scopes", [])):
            raise ServiceError("consent_required")
        if self.registration != registration:
            self._verified.clear()
        if (
            self.catalog
            and self.registration == registration
            and not refresh
            and time.monotonic() - self.checked < 300
        ):
            return self.catalog
        try:
            async with httpx.AsyncClient(trust_env=False, timeout=25) as client:
                token = None
                for attempt in range(2):
                    token = await asyncio.to_thread(
                        self.accounts.token, token, registration[0]
                    )
                    res = await client.get(
                        API + "/models", headers={"Authorization": "Bearer " + token}
                    )
                    if res.status_code != 401 or attempt:
                        break
                if res.is_error:
                    raise admission_failure(res, res.content)
                envelope = res.json()
                if not isinstance(envelope, dict) or not isinstance(
                    envelope.get("models"), list
                ):
                    raise ServiceError("invalid_model_catalog")
                if registration != self._active():
                    raise ServiceError("account_changed")
                self.catalog = [
                    m
                    for m in envelope["models"]
                    if isinstance(m, dict)
                    and m.get("visibility") == "list"
                    and isinstance(m.get("slug"), str)
                    and m["slug"]
                ]
                self.checked = time.monotonic()
                self.registration = registration
                return self.catalog
        except httpx.HTTPError as exc:
            raise ServiceError("network_error") from exc
        except ValueError as exc:
            raise ServiceError("invalid_model_catalog") from exc

    async def selected(self, image=False):
        models = await self.models()
        slug = os.getenv("AGATA_CHATGPT_MODEL")
        matches = [model for model in models if not slug or model["slug"] == slug]
        if not matches:
            raise ServiceError("model_unavailable")
        if image:
            for model in matches:
                if "image" in (model.get("input_modalities") or []):
                    return model
            matches = [model for model in matches if "input_modalities" not in model]
            if not matches:
                raise ServiceError("vision_unavailable")
        return matches[0]

    async def infer(self, instructions, items, tools=(), image=False):
        registration = self._active()
        if registration in self._limited:
            raise ServiceError("usage_limit")
        model = await self.selected(image=image)
        if registration != self.registration:
            raise ServiceError("account_changed")
        payload = dict(
            model=model["slug"],
            instructions=instructions,
            input=items,
            store=False,
            stream=True,
            include=["reasoning.encrypted_content"],
        )
        effort = configured_effort(model)
        if effort:
            payload["reasoning"] = {"effort": effort}
        if tools:
            payload["tools"] = [
                {
                    "type": "namespace",
                    "name": "agata",
                    "description": "Инструменты Агаты",
                    "tools": list(tools),
                }
            ]
        try:
            async with (
                asyncio.timeout(150),
                httpx.AsyncClient(
                    timeout=httpx.Timeout(60, connect=15), trust_env=False
                ) as client,
            ):
                token = None
                for attempt in range(2):
                    token = await asyncio.to_thread(
                        self.accounts.token, token, registration[0]
                    )
                    async with client.stream(
                        "POST",
                        API + "/responses",
                        json=payload,
                        headers={"Authorization": "Bearer " + token},
                    ) as res:
                        if res.status_code == 401 and not attempt:
                            continue
                        if res.is_error:
                            raise admission_failure(res, await res.aread())
                        try:
                            output = await completed_output(res.aiter_lines())
                        except ServiceError as exc:
                            exc.http_status = res.status_code
                            exc.request_id = _identifier(
                                res.headers.get("x-request-id")
                            )
                            raise
                        if registration != self._active():
                            raise ServiceError("account_changed")
                        self._verified.add("inference")
                        if image:
                            self._verified.add("vision")
                        return output
        except ServiceError as exc:
            if effort and exc.parameter in {"reasoning", "reasoning.effort"}:
                raise ServiceError("reasoning_effort_unsupported") from exc
            if str(exc) == "usage_limit":
                self._limited.add(registration)
            raise
        except (httpx.HTTPError, TimeoutError) as exc:
            raise ServiceError("interrupted_stream") from exc
