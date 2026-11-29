"""Resolve a direct owner's link to an anonymously reachable public HTTPS page."""

import asyncio
import re
from urllib.parse import parse_qsl, unquote, urljoin, urlsplit

import httpx

from .public_sources import public_endpoint

_REQUEST = re.compile(
    r"(?:(?:агата|агаточка)[, ]+)?(?:пожалуйста[, ]+)?(?:открой|открыть)"
    r"(?: (?:сайт|страницу|ссылку))?\s+(\S+)\s+на (?:мо[её]м )?(?:компьютере|пк)[.!?]?",
    re.IGNORECASE,
)
USAGE = "Напиши /open https://example.org или «Открой https://example.org на моём компьютере»."


def open_request(text):
    if any(c in text for c in "\r\n"):
        return None
    command, _, url = text.strip().partition(" ")
    if command.casefold() == "/open":
        return url.strip() if len(url) <= 1600 else ""
    match = _REQUEST.fullmatch(text.strip())
    if match and ("://" in match[1] or "." in match[1]):
        return match[1] if len(match[1]) <= 1600 else ""
    return None


def _check_link(url):
    parts = urlsplit(url)
    host = (parts.hostname or "").rstrip(".")
    if (
        len(url) > 1600
        or not ("." in host or ":" in host)
        or not url.lower().startswith("https://")
    ):
        raise ValueError
    keys = (
        k
        for value in (parts.query, unquote(parts.fragment))
        for k, _ in parse_qsl(value, keep_blank_values=True)
    )
    if any(
        re.search(
            r"token|secret|password|signature|credential|api[-_]?key|session|cookie|^(?:code|auth|sig)$",
            k,
            re.IGNORECASE,
        )
        for k in keys
    ):
        raise ValueError


async def public_page(url):
    """Check each redirect without cookies, reading response headers only."""
    async with (
        asyncio.timeout(9),
        httpx.AsyncClient(trust_env=False, timeout=4, follow_redirects=False) as client,
    ):
        for _ in range(4):
            _check_link(url)
            host, pinned = await public_endpoint(url)
            client.cookies.clear()
            async with client.stream(
                "GET",
                pinned,
                headers={"Host": host, "Accept-Encoding": "identity"},
                extensions={"sni_hostname": host},
            ) as response:
                if response.is_redirect and response.headers.get("location"):
                    url = urljoin(url, response.headers["location"])
                    continue
                if (
                    response.status_code != 200
                    or "www-authenticate" in response.headers
                ):
                    raise ValueError
                media = (
                    response.headers.get("content-type", "")
                    .split(";")[0]
                    .strip()
                    .lower()
                )
                if media not in {
                    "text/html",
                    "application/xhtml+xml",
                    "text/plain",
                    "application/pdf",
                }:
                    raise ValueError
                if (
                    response.headers.get("content-disposition", "")
                    .lower()
                    .strip()
                    .startswith("attachment")
                ):
                    raise ValueError
                return url
        raise ValueError
