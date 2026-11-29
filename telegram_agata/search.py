"""Bounded search across public indexes, registries and readable original pages."""

import asyncio
import ipaddress
import json
import re
import unicodedata
from urllib.parse import parse_qs, urljoin, urlsplit
from xml.etree import ElementTree

import httpx
from bs4 import BeautifulSoup
from tools import web_search

from .public_sources import private_url, public_ip
from .state import now


async def search(query):
    endpoint = "https://html.duckduckgo.com/html/"
    answer = {
        "status": "unavailable",
        "source": "DuckDuckGo",
        "retrieved_at": now(),
        "updated_at": None,
        "data": [],
        "detail": "Поиск не вернул доступную страницу результатов.",
    }
    try:
        async with (
            asyncio.timeout(12),
            httpx.AsyncClient(trust_env=False, timeout=12) as client,
            client.stream(
                "GET",
                endpoint,
                params={"q": query},
                headers={
                    "User-Agent": "AgataPersonalAssistant/1.0",
                    "Accept-Encoding": "identity",
                },
            ) as response,
        ):
            if response.status_code != 200 or response.headers.get(
                "content-encoding", "identity"
            ).lower() not in ("", "identity"):
                return answer
            chunks = bytearray()
            async for chunk in response.aiter_raw():
                if len(chunks) + len(chunk) > 1_000_000:
                    return answer
                chunks.extend(chunk)
    except (httpx.HTTPError, TimeoutError):
        return answer
    doc = BeautifulSoup(bytes(chunks), "html.parser")
    total = 0
    for row in doc.select(".result"):
        link = row.select_one("a.result__a")
        if not link or not link.get("href"):
            continue
        try:
            href = urljoin(endpoint, link["href"])
            url = parse_qs(urlsplit(href).query).get("uddg", [href])[0]
            destination = urlsplit(url)
            if (
                destination.scheme not in ("https", "http")
                or not destination.hostname
                or destination.username is not None
                or destination.password is not None
                or web_search._is_blocked(url)
            ):
                continue
        except (TypeError, ValueError):
            continue
        snippet = row.select_one(".result__snippet")
        item = {
            "title": link.get_text(" ", strip=True)[:240],
            "url": url[:1200],
            "snippet": snippet.get_text(" ", strip=True)[: web_search.MAX_SNIPPET_CHARS]
            if snippet
            else "",
        }
        total += sum(map(len, item.values()))
        if total > web_search.MAX_CONTEXT_CHARS and answer["data"]:
            break
        answer["data"].append(item)
        if len(answer["data"]) >= web_search.MAX_RESULTS:
            break
    if answer["data"]:
        answer.update(
            status="success",
            detail="Поисковые выдержки. Содержимое исходных страниц не проверено.",
        )
    elif doc.select_one(".no-results, .result--no-result"):
        answer.update(status="empty", detail="Поиск не нашёл результатов.")
    return answer


def _public_link(value):
    if (
        not isinstance(value, str)
        or len(value) > 1200
        or re.search(r"[\s\\<>\x00-\x1f]", value)
    ):
        return False
    try:
        u = urlsplit(value)
        host = (u.hostname or "").rstrip(".").lower()
        if not host or host.endswith(
            (
                ".local",
                ".internal",
                ".localhost",
                ".onion",
                ".lan",
                ".home",
                ".test",
                ".invalid",
            )
        ):
            return False
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            if "." not in host or not re.search(r"[a-z]{2,63}$", host):
                return False
        else:
            if not public_ip(str(ip)):
                return False
        return (
            u.scheme == "https"
            and u.hostname
            and not private_url(u)
            and u.port in (443, None)
            and not web_search._is_blocked(value)
        )
    except ValueError:
        return False


async def _body(client, endpoint, params):
    async with client.stream("GET", endpoint, params=params) as res:
        if (
            res.status_code != 200
            or res.headers.get("content-encoding", "identity") != "identity"
        ):
            raise ValueError("source unavailable")
        body = bytearray()
        async for chunk in res.aiter_raw():
            if len(body) + len(chunk) > 1_000_000:
                raise ValueError("size limit")
            body.extend(chunk)
    return bytes(body)


def _words(value):
    return set(
        re.findall(r"[^\W_]{3,}", unicodedata.normalize("NFKC", value).casefold())
    )


async def _alternative(client, query, provider):
    try:
        if provider == "ROR":
            raw = await _body(
                client,
                "https://api.ror.org/v2/organizations",
                {"query": query, "page": 1},
            )
            for org in json.loads(raw)["items"][:3]:
                names = [n["value"] for n in org.get("names", [])]
                matched = next((n for n in names if _words(n) == _words(query)), None)
                if not matched or not _public_link(org.get("id")):
                    continue
                description = matched
                if type(org.get("established")) == int:
                    description += (
                        f" · Год основания по данным ROR: {org['established']}."
                    )
                rows = [
                    {
                        "title": matched,
                        "url": org["id"],
                        "snippet": description,
                        "evidence": "registry",
                        "via": "ROR",
                    }
                ]
                for link in org.get("links", []):
                    if link.get("type") == "website" and _public_link(
                        link.get("value")
                    ):
                        rows.append(
                            {
                                "title": matched,
                                "url": link["value"],
                                "snippet": "Сайт организации по данным ROR.",
                                "evidence": "registry_link",
                                "via": "ROR",
                            }
                        )
                        break
                return rows
        elif provider == "DuckDuckGo Instant Answer":
            raw = await _body(
                client,
                "https://api.duckduckgo.com/",
                {"q": query, "format": "json", "no_html": 1},
            )
            data = json.loads(raw)
            if data.get("AbstractText") and _public_link(data.get("AbstractURL")):
                return [
                    {
                        "title": str(data.get("Heading") or query)[:240],
                        "url": data["AbstractURL"],
                        "snippet": str(data["AbstractText"])[:500],
                        "evidence": "snippet",
                        "via": provider,
                    }
                ]
        else:
            raw = await _body(
                client, "https://www.bing.com/search", {"q": query, "format": "rss"}
            )
            if b"<!DOCTYPE" in raw.upper():
                return []
            rows = []
            for item in ElementTree.fromstring(raw).findall("./channel/item")[:8]:
                title, url, snippet = (
                    item.findtext(k, "") for k in ("title", "link", "description")
                )
                # The feed occasionally returns unrelated results even when HTTP succeeds.
                if _public_link(url) and _words(query) & _words(title + " " + snippet):
                    rows.append(
                        {
                            "title": title[:240],
                            "url": url,
                            "snippet": snippet[:500],
                            "evidence": "snippet",
                            "via": provider,
                        }
                    )
            return rows[:3]
    except (
        httpx.HTTPError,
        TimeoutError,
        OSError,
        KeyError,
        TypeError,
        ValueError,
        AttributeError,
        ElementTree.ParseError,
    ):
        pass
    return []


async def _read_result(item):
    from osint.limits import BudgetExceeded

    from .obscura import _download, _ReadError, _snapshot

    try:
        async with asyncio.timeout(8):
            final, kind, raw = await _download(item["url"])
            title, doc = await asyncio.to_thread(_snapshot, raw, kind)
            body = BeautifulSoup(doc, "html.parser").body
            blocks = [
                " ".join(p.stripped_strings) for p in body.select("p, pre, blockquote")
            ]
            excerpt = " ".join(b for b in blocks if len(b) > 45) or " ".join(
                body.stripped_strings
            )
            if len(excerpt.strip()) > 55 and not re.search(
                r"captcha|just a moment|verify (?:that )?you are", title, re.IGNORECASE
            ):
                item.update(
                    url=final,
                    title=title or item["title"],
                    excerpt=excerpt[:850],
                    evidence="page",
                )
    except (
        httpx.HTTPError,
        ValueError,
        OSError,
        BudgetExceeded,
        TimeoutError,
        _ReadError,
    ):
        pass


async def research(queries):
    """One bounded request; results can never start another search or tool call."""
    queries = [queries] if isinstance(queries, str) else queries[:3]
    rows = []
    try:
        async with (
            asyncio.timeout(32),
            httpx.AsyncClient(
                trust_env=False,
                timeout=5,
                headers={
                    "Accept-Encoding": "identity",
                    "User-Agent": "AgataPersonalAssistant/1.0",
                },
            ) as client,
        ):
            # The query planner puts the owner's wording first and translations last.
            primary = await asyncio.gather(*(search(q) for q in queries[:2]))
            domains = set()
            for answer in primary:
                for row in answer["data"]:
                    if _public_link(row["url"]):
                        rows.append(dict(row, via="DuckDuckGo", evidence="snippet"))
                        domains.add(urlsplit(row["url"]).hostname)
            jobs = []
            org = next(
                (
                    q
                    for q in queries
                    if re.search(r"university|университет", q, re.IGNORECASE)
                ),
                None,
            )
            if org:
                jobs.append(_alternative(client, org, "ROR"))
            if len(domains) < 2:
                for q in dict.fromkeys((queries[0], queries[-1])):
                    jobs.append(_alternative(client, q, "DuckDuckGo Instant Answer"))
                    jobs.append(_alternative(client, q, "Bing RSS"))
            if jobs:
                fallback = await asyncio.gather(*jobs)
                if org:
                    rows = fallback.pop(0) + rows
                rows.extend(item for group in fallback for item in group)
            unique = {}
            for item in rows:
                unique.setdefault(item["url"], item)
            rows = list(unique.values())[:5]
            distinct, reads = set(), []
            for item in rows:
                domain = urlsplit(item["url"]).hostname
                if (
                    domain not in distinct
                    and item["evidence"] != "registry"
                    and len(reads) < 2
                ):
                    distinct.add(domain)
                    reads.append(_read_result(item))
            await asyncio.gather(*reads)
    except TimeoutError:
        pass
    return {
        "status": "success" if rows else "unavailable",
        "source": ", ".join(dict.fromkeys(r["via"] for r in rows)),
        "retrieved_at": now(),
        "data": rows,
        "detail": (
            "Для каждой ссылки указано происхождение: выдержка поиска, реестр или текст прочитанной страницы."
            if rows
            else "Публичные источники не вернули подходящего результата."
        ),
    }
