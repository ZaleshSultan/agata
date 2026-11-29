"""Read self-published identity links from a Mastodon profile's own fields."""

import json
import re
from urllib.parse import urlsplit

import mf2py
from bs4 import BeautifulSoup

from osint.profile_sources import get_public


def declared_profile_links(html: str, url: str) -> list[str]:
    """Parse an already fetched owner-authored fragment without resolving any links."""
    if not html or len(html) > 32_768:
        return []
    parsed = mf2py.parse(doc=html, url=url, html_parser="html.parser")
    links = []
    for link in parsed.get("rels", {}).get("me", []):
        try:
            parts = urlsplit(link)
            if (
                parts.scheme == "https"
                and parts.hostname
                and not parts.username
                and not parts.password
                and parts.port in {None, 443}
                and not parts.fragment
                and len(link) <= 500
            ):
                links.append(link)
        except ValueError:
            continue
    return list(dict.fromkeys(links))


def mastodon_profile(url: str, handle: str) -> dict:
    row = {
        "url": url,
        "platform": "Mastodon",
        "handle": handle,
        "name": "",
        "bio": "",
        "links": [],
        "link_sources": {},
        "status": "unavailable",
    }
    if not re.fullmatch(r"[a-zA-Z0-9_]{1,30}", handle):
        return row
    api = "https://mastodon.social/api/v1/accounts/lookup?acct=" + handle
    code, body = get_public(api, max_bytes=192_000, accept="application/json")
    if code == 404:
        row["status"] = "not_found"
        return row
    if code != 200:
        return row
    try:
        account = json.loads(body)
    except (ValueError, RecursionError):
        return row
    if (
        not isinstance(account, dict)
        or account.get("suspended")
        or str(account.get("acct", "")).casefold() != handle.casefold()
        or str(account.get("url", "")).rstrip("/").casefold()
        != url.rstrip("/").casefold()
    ):
        return row
    note = str(account.get("note") or "")[:12_000]
    fields = account.get("fields")
    fragments = [note]
    if isinstance(fields, list):
        fragments.extend(
            str(field.get("value") or "")[:2000]
            for field in fields[:8]
            if isinstance(field, dict)
        )
    links = declared_profile_links(" ".join(fragments), url)
    row.update(
        status="ok",
        name=str(account.get("display_name") or "")[:160],
        bio=BeautifulSoup(note, "html.parser").get_text(" ", strip=True)[:1500],
        links=links,
        link_sources=dict.fromkeys(links, "rel_me"),
    )
    return row
