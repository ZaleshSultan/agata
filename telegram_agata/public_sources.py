"""Passive inspection of the owner's named public source. No recursive discovery."""

from __future__ import annotations

import asyncio
import ipaddress
import json
import re
import socket
from urllib.parse import parse_qsl, urljoin, urlsplit, urlunsplit

import httpx

from osint.context import InvestigationContext
from osint.collectors.github import GitHubCollector
from osint.executor import Executor
from osint.limits import BudgetExceeded, InvestigationLimits
from osint.models import (
    AssertionStatus,
    CollectorOutcome,
    Entity,
    EntityType,
    Evidence,
    Observation,
)
from osint.parsers import parse_public_page
from osint.storage import InvestigationStorage

KINDS = ("domain", "repository", "organization", "url", "profile", "dns", "rdap", "whois", "document")
_NAT64 = (ipaddress.ip_network("64:ff9b::/96"), ipaddress.ip_network("64:ff9b:1::/48"))
_WHOIS = {"kz": "whois.nic.kz", "com": "whois.verisign-grs.com", "net": "whois.verisign-grs.com"}


def source_request(text):
    match = re.fullmatch(
        r"(?:(?:агата|агаточка)[, ]+)?(?:проверь|исследуй|покажи|проверь-ка|check|verify|тексер)\s+"
        r"(dns|rdap|whois|репозиторий|repository|документ|document)"
        r"(?:\s+(?:для|у|домена|of|for))*\s+([^\s<>]+?)[.!?]*", text.strip(), re.I,
    )
    if not match:
        return None
    kind, target = match.groups()
    kind = {"репозиторий": "repository", "документ": "document"}.get(kind.casefold(), kind.casefold())
    return {"target_type": kind, "target": target, "depth": "quick"}


def public_ip(value):
    ip = ipaddress.ip_address(value)
    embedded = getattr(ip, "ipv4_mapped", None)
    return (
        ip.is_global
        and not ip.is_multicast
        and not ip.is_reserved
        and (not embedded or public_ip(str(embedded)))
        and not getattr(ip, "sixtofour", None)
        and not getattr(ip, "teredo", None)
        and not getattr(ip, "is_site_local", False)
        and not (ip.version == 6 and any(ip in network for network in _NAT64))
    )


def private_url(parts):
    return parts.username is not None or parts.password is not None or any(
        re.search(r"(?:token|secret|password|signature|credential|api[-_]?key|session|cookie)", key, re.I)
        for key, _ in parse_qsl(parts.query, keep_blank_values=True)
    )


async def public_endpoint(url):
    parts = urlsplit(url)
    if (parts.scheme != "https" or private_url(parts) or parts.port not in (None, 443)
            or not parts.hostname or "%" in parts.netloc or any(c.isspace() or ord(c) < 32 or c in "\\<>" for c in url)):
        raise ValueError("Требуется открытая HTTPS-ссылка на стандартном порту")
    host = parts.hostname.encode("idna").decode()
    if host.rstrip(".").casefold().endswith((".local", ".internal", ".localhost", ".onion", ".lan", ".home")):
        raise ValueError("Служебный адрес")
    info = await asyncio.get_running_loop().getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    ips = [item[4][0] for item in info]
    if not ips or not all(public_ip(ip) for ip in ips):
        raise ValueError("Адрес вне публичной сети")
    # Connect to the validated IP; Host and TLS verify the original name.
    ip = next((ip for ip in ips if ":" not in ip), ips[0])
    netloc = f"[{ip}]" if ":" in ip else ip
    return host, urlunsplit(("https", netloc, parts.path or "/", parts.query, ""))


async def fetch(client, url, context, max_redirects=2):
    for _ in range(max_redirects + 1):
        context.budget.consume_request(pages=1)
        host, uri = await public_endpoint(url)
        async with client.stream(
            "GET",
            uri,
            headers={
                "Host": host,
                "Accept-Encoding": "identity",
                "User-Agent": "Agata-Public-Reader/1.0",
            },
            extensions={"sni_hostname": host},
        ) as resp:
            if resp.is_redirect and resp.headers.get("location"):
                url = urljoin(url, resp.headers["location"])
                continue
            if resp.status_code != 200:
                raise ValueError(f"HTTP {resp.status_code}")
            kind = resp.headers.get("content-type", "").lower()
            if not any(v in kind for v in ("json", "text/html", "text/plain", "xhtml")):
                raise ValueError("Неподдерживаемый тип публичной страницы")
            if resp.headers.get("content-encoding", "identity") not in ("", "identity"):
                raise ValueError("Источник не предоставил несжатую страницу")
            body = bytearray()
            async for chunk in resp.aiter_raw():
                if len(body) + len(chunk) > 1_200_000:
                    raise ValueError("Превышен размер страницы")
                body.extend(chunk)
            return url, kind, bytes(body)
    raise ValueError("Превышен лимит переадресаций")


def targets(target, kind, depth):
    if kind not in KINDS or depth not in ("quick", "standard") or len(target) > 1000:
        raise ValueError("Недопустимая цель или глубина")
    if ("://" in target or kind in {"url", "domain", "document"}) and private_url(
        urlsplit(target if "://" in target else "https://" + target)
    ):
        raise ValueError("Требуется публичная ссылка без данных входа")
    if kind == "document":
        if not target.startswith("https://"):
            raise ValueError("Требуется публичная HTTPS-ссылка на документ")
        return [target]
    if kind in {"dns", "rdap", "whois"} or (kind == "domain" and depth == "standard"):
        name = target.rstrip(".").encode("idna").decode().lower()
        valid = r"(?=.{1,253}$)(?:[a-z0-9](?:[-a-z0-9]{0,61}[a-z0-9])?\.)+[a-z]{2,63}"
        if not re.fullmatch(valid, name) or name.endswith(
            (".local", ".localhost", ".internal", ".corp", ".home", ".lan", ".test", ".invalid", ".example", ".onion")
        ):
            raise ValueError("Требуется публичное доменное имя")
        dns = "https://dns.google/resolve?type=NS&edns_client_subnet=0.0.0.0/0&name=" + name
        rdap = "https://rdap.org/domain/" + name
        if kind == "whois":
            host = _WHOIS.get(name.rsplit(".", 1)[1])
            return ([f"whois://{host}/{name}"] if host else []) + [rdap]
        return [dns] if kind == "dns" else [rdap] if kind == "rdap" else ["https://" + name, dns, rdap]
    if kind in ("url", "domain") or kind == "profile" and "://" in target:
        if kind == "domain" and not re.fullmatch(r"[\w.-]+", target):
            raise ValueError("Требуется доменное имя")
        return [target if "://" in target else "https://" + target]
    name = target.removeprefix("https://github.com/").strip("/").lstrip("@")
    pattern = r"[A-Za-z0-9][A-Za-z0-9-]{0,38}"
    if kind == "repository":
        pattern += r"/[\w.-]{1,100}"
    if not re.fullmatch(pattern, name) or any(
        p in (".", "..") for p in name.split("/")
    ):
        raise ValueError("Требуется имя GitHub или owner/repository")
    endpoint = {"repository": "repos", "organization": "orgs", "profile": "users"}[kind]
    base = f"https://api.github.com/{endpoint}/{name}"
    return (
        [base, base + "/languages"]
        if depth == "standard" and kind == "repository"
        else [base]
    )


async def _whois(url, ctx):
    """One lookup at a fixed registry. Ignore contacts and server referrals."""
    u = urlsplit(url)
    name = u.path[1:]
    if u.hostname != _WHOIS.get(name.rsplit(".", 1)[-1]):
        raise ValueError("Неизвестный реестр")
    ctx.budget.consume_request(pages=1)
    async with asyncio.timeout(5):
        info = await asyncio.get_running_loop().getaddrinfo(u.hostname, 43, type=socket.SOCK_STREAM)
        ips = [entry[4][0] for entry in info]
        if not ips or not all(public_ip(ip) for ip in ips):
            raise ValueError("Реестр вне публичной сети")
        reader, writer = await asyncio.open_connection(next((ip for ip in ips if ":" not in ip), ips[0]), 43)
        try:
            writer.write(name.encode("ascii") + b"\r\n")
            await writer.drain()
            raw = bytearray()
            while chunk := await reader.read(4096):
                if len(raw) + len(chunk) > 65536:
                    raise ValueError("Слишком большой ответ WHOIS")
                raw.extend(chunk)
        finally:
            writer.close()
            await writer.wait_closed()
    fields = {}
    for line in raw.decode("utf-8", "replace").splitlines():
        key, _, value = line.strip().partition(":")
        if key.casefold() in {"domain name", "creation date", "updated date", "registry expiry date",
                              "domain created", "last modified", "domain status", "name server", "primary server"}:
            fields.setdefault(key.casefold(), []).append(value.strip()[:200])
    if not fields:
        raise ValueError("WHOIS не вернул публичных полей регистрации")
    return json.dumps(fields, ensure_ascii=False)[:800]


async def investigate(root, target, target_type, depth, visual_clue=None):
    from bs4 import BeautifulSoup
    from .obscura import _ReadError, _download, _snapshot

    urls = targets(target, target_type, depth)
    limits = InvestigationLimits(
        max_runtime_seconds=25,
        max_requests=4,
        max_pages=4,
        max_parallel_tasks=1,
        max_ai_calls=int(visual_clue is not None),
    )
    ctx = InvestigationContext(target, target_type, depth, limits)
    subject = Entity(EntityType.WEBSITE, urls[0], label=target)
    ctx.add_entity(subject)
    observations = []
    async with httpx.AsyncClient(
        timeout=8, trust_env=False, limits=httpx.Limits(max_keepalive_connections=0)
    ) as client:
        try:
            async with asyncio.timeout(limits.max_runtime_seconds):
                for url in urls:
                    try:
                        if url.startswith("whois://"):
                            final, kind, claim = url, "whois", await _whois(url, ctx)
                        elif target_type == "document":
                            final, kind, raw = await _download(url, ctx)
                            title, snapshot = await asyncio.to_thread(_snapshot, raw, kind)
                            text = " ".join(BeautifulSoup(snapshot, "html.parser").body.stripped_strings)
                            if not text:
                                raise ValueError("В документе нет доступного текста")
                            claim = (title + "\n" if title else "") + text[:900]
                        else:
                            final, kind, raw = await fetch(client, url, ctx)
                        if target_type != "document" and "json" in kind:
                            obj = json.loads(raw)
                            if not isinstance(obj, dict):
                                raise ValueError("Неизвестный формат объекта")
                            origin = urlsplit(final)
                            if (
                                origin.hostname == "api.github.com"
                                and re.fullmatch(
                                    r"/users/[A-Za-z0-9-]{1,39}", origin.path
                                )
                                and isinstance(obj.get("html_url"), str)
                                and obj["html_url"]
                            ):
                                Executor().apply(
                                    ctx, GitHubCollector.profile_outcome(obj, target)
                                )
                            fields = {
                                key: obj[key]
                                for key in (
                                    "full_name",
                                    "login",
                                    "description",
                                    "public_repos",
                                    "updated_at",
                                    "language",
                                )
                                if obj.get(key) is not None
                            }
                            if url.startswith("https://dns.google/resolve?") and origin.hostname == "dns.google":
                                fields = {"dns_status": obj.get("Status"), "nameservers": [
                                    str(answer["data"])[:254] for answer in (obj.get("Answer") or [])[:20]
                                    if answer.get("type") == 2 and "data" in answer
                                ]}
                            if url.startswith("https://rdap.org/domain/") and obj.get("objectClassName") == "domain":
                                fields = {"domain": obj.get("ldhName"), "status": (obj.get("status") or [])[:10],
                                          "events": [{k: event.get(k) for k in ("eventAction", "eventDate")}
                                                     for event in (obj.get("events") or [])[:6]]}
                            if origin.hostname == "api.github.com" and target_type in ("repository", "organization"):
                                for key in ("stargazers_count", "forks_count", "archived", "default_branch", "created_at", "pushed_at"):
                                    if obj.get(key) is not None:
                                        fields[key] = obj[key]
                                if isinstance(obj.get("topics"), list):
                                    fields["topics"] = obj["topics"][:8]
                                if isinstance(obj.get("license"), dict) and obj["license"].get("spdx_id"):
                                    fields["license"] = obj["license"]["spdx_id"]
                            if origin.hostname == "api.github.com" and url.endswith("/languages"):
                                fields = {"languages": list(obj)[:20]}
                            claim = (
                                json.dumps(fields, ensure_ascii=False)[:650]
                                if fields
                                else "Доступен публичный JSON-документ."
                            )
                        elif target_type != "document" and kind != "whois":
                            title = parse_public_page(
                                raw.decode("utf-8", "replace"), final
                            ).get("title", "")
                            claim = "Доступна страница. Заголовок: " + str(title)[:300]
                        proof = Evidence(claim, final, source="public_page")
                        observation = Observation(
                            subject.id, claim, evidence_ids=[proof.id], source=final
                        )
                        Executor().apply(
                            ctx,
                            CollectorOutcome(
                                "public_page",
                                True,
                                evidence=[proof],
                                observations=[observation],
                            ),
                        )
                        observations.append(
                            dict(
                                claim=claim,
                                source=final,
                                retrieved_at=proof.collected_at,
                            )
                        )
                    except (OSError, ValueError, httpx.HTTPError, _ReadError) as exc:
                        label = (
                            str(exc)
                            if type(exc) in {ValueError, _ReadError} and len(str(exc)) < 90
                            else type(exc).__name__
                        )
                        ctx.errors.append(f"{url}: {label}")
        except BudgetExceeded as exc:
            ctx.errors.append(f"{url}: {exc}")
        except TimeoutError:
            ctx.errors.append("Истекло время сбора.")
    if visual_clue is not None:
        attachment_id, inspect = visual_clue
        try:
            ctx.budget.consume_ai(image=True)
            async with asyncio.timeout(
                max(0, limits.max_runtime_seconds - ctx.budget.elapsed_seconds)
            ):
                features = await inspect()
            if features:
                origin = f"telegram-attachment:{attachment_id}"
                proof = Evidence(
                    "Визуальные признаки, требуется сверка.",
                    source=origin,
                    excerpt=features[:1800],
                    status=AssertionStatus.UNVERIFIED,
                )
                ctx.add_evidence(proof)
                ctx.add_observation(
                    Observation(
                        subject.id,
                        features[:1800],
                        AssertionStatus.UNVERIFIED,
                        0.3,
                        evidence_ids=[proof.id],
                        source=origin,
                    )
                )
                observations.append(
                    dict(
                        claim=features[:500],
                        source=origin,
                        retrieved_at=proof.collected_at,
                        verification="unverified",
                    )
                )
            else:
                ctx.errors.append("Модель не вернула описание вложения.")
        except (TimeoutError, RuntimeError) as exc:
            ctx.errors.append("Визуальный анализ недоступен: " + type(exc).__name__)
    ctx.add_observation(
        Observation(
            subject.id,
            "Совпадение имён не устанавливает связь между профилями.",
            status=AssertionStatus.UNVERIFIED,
            source="scope",
        )
    )
    folder = InvestigationStorage(root / "exports" / "investigations").save(ctx)
    status = ("partial" if ctx.errors else "success") if observations else "unavailable"
    return {
        "status": status,
        "data": observations,
        "detail": ctx.errors,
        "source": target,
        "report": folder / "report.md",
    }
