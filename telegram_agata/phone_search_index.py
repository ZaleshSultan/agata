"""Bounded result URLs for a phone query. A hit is a candidate for page verification."""

import asyncio
import json
import os
from itertools import zip_longest

import httpx
from bs4 import BeautifulSoup

from .search import _public_link

_SERPAPI = "Google (SerpAPI)"
_SERPER = "Google (Serper)"
_YAHOO = "Yahoo! JAPAN"
_SEZNAM = "Seznam"
_LIMIT = 8
_MAX_BYTES = 512_000


def google_contact_query(queries: list[str]) -> str:
    return (
        f"({' OR '.join(queries)}) (inurl:contact OR inurl:kontakt OR inurl:kontakty)"
    )


def _google_links(provider, body):
    data = json.loads(body)
    if not isinstance(data, dict):
        return None
    if provider == _SERPAPI:
        meta = data.get("search_metadata")
        if not isinstance(meta, dict) or meta.get("status") != "Success":
            return None
        info = data.get("search_information")
        if (
            isinstance(info, dict)
            and info.get("organic_results_state") == "Fully empty"
        ):
            return []
        rows = data.get("organic_results")
    else:
        rows = data.get("organic")
    if "error" in data or not isinstance(rows, list):
        return None
    return [row.get("link") for row in rows[:10] if isinstance(row, dict)]


def _html_links(provider, body):
    page = BeautifulSoup(bytes(body), "html.parser", from_encoding="utf-8")
    if provider == _YAHOO:
        if page.select_one("#res #web #noRes") is not None:
            return []
        rows = page.select("#res #web > ol > li > a[href]", limit=10)
    else:
        rows = page.select('#contentWrapper h3 > a[data-e-a="heading"][href]', limit=10)
        if not rows and any(
            heading.get_text(" ", strip=True) == "Bohužel jsem nic nenašel"
            for heading in page.select("#contentWrapper h3")
        ):
            return []
    return [row.get("href") for row in rows] if rows else None


async def _index_page(transport, provider, query, api_key):
    # Send each request without a cookie jar, redirects or a client URL access log.
    headers = {
        "User-Agent": "AgataPersonalAssistant/1.0",
        "Accept-Encoding": "identity",
    }
    if provider == _SERPAPI:
        request = httpx.Request(
            "GET",
            "https://serpapi.com/search.json",
            headers=headers,
            params={"engine": "google", "q": query, "api_key": api_key},
        )
    elif provider == _SERPER:
        request = httpx.Request(
            "POST",
            "https://google.serper.dev/search",
            headers={**headers, "X-API-KEY": api_key},
            json={"q": query, "num": 10},
        )
    elif provider == _YAHOO:
        request = httpx.Request(
            "GET",
            "https://search.yahoo.co.jp/search",
            params={"p": query},
            headers=headers,
        )
    else:
        request = httpx.Request(
            "GET", "https://search.seznam.cz/", params={"q": query}, headers=headers
        )
    try:
        async with asyncio.timeout(6):
            response = await transport.handle_async_request(request)
            try:
                if (
                    response.status_code != 200
                    or response.headers.get("Content-Encoding", "identity").lower()
                    != "identity"
                ):
                    return None
                body = bytearray()
                async for chunk in response.aiter_raw():
                    if len(body) + len(chunk) > _MAX_BYTES:
                        return None
                    body.extend(chunk)
            finally:
                await response.aclose()
        links = (
            _google_links(provider, body) if api_key else _html_links(provider, body)
        )
        if links is None:
            return None
        return [url for url in links if _public_link(url)]
    except (httpx.HTTPError, TimeoutError, ValueError, RecursionError):
        return None


async def search_phone_pages(
    queries: list[str], *, after_index: str = "", publication_url=None
) -> tuple[str, list[str], bool]:
    """Return the responding index, candidate HTTPS URLs, and whether it returned a usable result page."""
    queries = list(
        dict.fromkeys(
            q.strip()
            for q in queries
            if isinstance(q, str) and 0 < len(q) <= 360 and q.strip()
        )
    )[:3]
    public_indexes = [(_YAHOO, ""), (_SEZNAM, "")]
    providers = [
        (_SERPAPI, os.getenv("AGATA_SERPAPI_KEY") or os.getenv("SERPAPI_KEY", "")),
        (_SERPER, os.getenv("AGATA_SERPER_API_KEY", "")),
        *public_indexes,
    ]
    if after_index:
        # The first index supplied candidates, but reading them did not confirm the contact.
        providers = sorted(public_indexes, key=lambda item: item[0] == after_index)
    attempted = []
    empty = []
    async with httpx.AsyncHTTPTransport(trust_env=False) as transport:
        for name, key in providers:
            key = key.strip()
            if name in {_SERPAPI, _SERPER}:
                # A second paid Google adapter repeats the same completed searches.
                if empty or not key or not key.isascii() or not key.isprintable():
                    continue
                batch = queries
                if publication_url is None and queries:
                    batch = [google_contact_query(queries), *queries[:2]]
            else:
                batch = queries if name == _YAHOO else queries[:2]
            attempted.append(name)
            pages = await asyncio.gather(
                *(_index_page(transport, name, query, key) for query in batch)
            )
            valid = [rows for rows in pages if rows is not None]
            if publication_url is not None:
                valid = [
                    [url for url in rows if publication_url(url)] for rows in valid
                ]
            if any(valid):
                # Preserve rank across alternative spellings before limiting the number of pages to read.
                ranked = (url for group in zip_longest(*valid) for url in group if url)
                return name, list(dict.fromkeys(ranked))[:_LIMIT], True
            if valid:
                empty.append(name)
    return ", ".join(empty or attempted), [], bool(empty)
