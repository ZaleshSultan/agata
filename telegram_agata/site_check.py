"""A single-domain report backed by public DNS and one verified HTTPS response."""

import asyncio
import json
import re
import ssl
from datetime import UTC, datetime

import httpx

from osint.context import InvestigationContext
from osint.limits import InvestigationLimits

from .public_sources import fetch, public_endpoint, targets

_HEADERS = (
    "Strict-Transport-Security",
    "Content-Security-Policy",
    "X-Content-Type-Options",
    "X-Frame-Options",
    "Referrer-Policy",
    "Permissions-Policy",
)


def _domain_and_dns(value):
    raw = value.strip().removeprefix("https://").removesuffix("/")
    (dns_url,) = targets(raw, "dns", "quick")
    domain = dns_url.rsplit("=", 1)[-1]
    return domain, dns_url


async def _dns(client, domain, url):
    ctx = InvestigationContext(
        domain, "dns", "quick", InvestigationLimits(max_requests=1)
    )
    _, _, body = await fetch(client, url, ctx, max_redirects=0)
    data = json.loads(body)
    if not isinstance(data, dict) or type(data.get("Status")) is not int:
        raise ValueError("Неизвестный формат DNS")
    if data["Status"] == 3:
        return "DNS · домен не найден (NXDOMAIN)"
    if data["Status"] != 0:
        return f"DNS · резолвер вернул код {data['Status']}"
    names = []
    answers = data.get("Answer")
    for answer in answers[:20] if isinstance(answers, list) else []:
        if not isinstance(answer, dict) or answer.get("type") != 2:
            continue
        owner = str(answer.get("name", "")).rstrip(".").casefold()
        value = str(answer.get("data", "")).rstrip(".")
        if owner == domain and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]{0,252}", value):
            names.append(value)
    return "DNS · NS: " + (
        ", ".join(dict.fromkeys(names)) if names else "записи не получены"
    )


def _tls_info(stream):
    ssl_object = stream.get_extra_info("ssl_object") if stream is not None else None
    if ssl_object is None:
        return "TLS · метаданные соединения недоступны"
    cert = ssl_object.getpeercert()
    parts = [ssl_object.version() or "версия недоступна"]
    if isinstance(cert, dict) and isinstance(cert.get("notAfter"), str):
        try:
            end = datetime.fromtimestamp(
                ssl.cert_time_to_seconds(cert["notAfter"]), UTC
            )
            parts.append(f"сертификат действителен до {end:%d.%m.%Y %H:%M} UTC")
        except (OverflowError, OSError, ValueError):
            pass
    return "TLS · " + " · ".join(parts)


async def _site(client, url):
    host, pinned = await public_endpoint(url)
    async with client.stream(
        "HEAD",
        pinned,
        headers={"Host": host, "User-Agent": "Agata-Public-Reader/1.0"},
        extensions={"sni_hostname": host},
    ) as response:
        seen = [name for name in _HEADERS if response.headers.get(name)]
        return [
            f"HTTPS · HTTP {response.status_code}",
            _tls_info(response.extensions.get("network_stream")),
            "Заголовки из проверяемого набора · "
            + (", ".join(seen) if seen else "нет в ответе"),
        ]


async def site_reply(target: str) -> str:
    if not target.strip():
        return "Укажи домен. Пример команды — /osint site example.org"
    try:
        domain, dns_url = _domain_and_dns(target)
    except (ValueError, UnicodeError):
        return "Укажи публичный домен без порта, пути или параметров."
    url = "https://" + domain + "/"
    async with (
        httpx.AsyncClient(
            timeout=6, trust_env=False, follow_redirects=False
        ) as dns_client,
        httpx.AsyncClient(
            timeout=6, trust_env=False, follow_redirects=False
        ) as web_client,
    ):

        async def part(operation, unavailable):
            try:
                async with asyncio.timeout(10):
                    return await operation
            except (OSError, ValueError, TimeoutError, httpx.HTTPError, RecursionError):
                return unavailable

        dns, web = await asyncio.gather(
            part(
                _dns(dns_client, domain, dns_url),
                "DNS · источник не ответил или вернул неполные данные",
            ),
            part(
                _site(web_client, url),
                ["HTTPS · не удалось получить ответ с проверкой TLS"],
            ),
        )
    checked = datetime.now(UTC).strftime("%d.%m.%Y %H:%M UTC")
    return "\n".join([f"{domain} · {checked}", "", dns, dns_url, "", *web, url])
