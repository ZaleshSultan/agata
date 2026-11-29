"""Recognize exact public profile routes from the installed Sherlock catalogue."""

import re
from functools import lru_cache
from urllib.parse import urlsplit, urlunsplit

from osint.sherlock_lookup import SITES, profile_url

_NICK = r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}"
_DNS_LABEL = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
_CASE_INSENSITIVE_HANDLES = {
    "github.com",
    "twitch.tv",
    "pinterest.com",
    "x.com",
    "instagram.com",
    "threads.com",
    "tiktok.com",
    "youtube.com",
    "huggingface.co",
    "mastodon.social",
}


def _literal(template, capture):
    return re.escape(template).replace(r"\{\}", f"({capture})")


def _templates():
    static_hosts = {}
    tenant_hosts = []
    for site, template in SITES.items():
        parts = urlsplit(template)
        host = parts.hostname or ""
        path = _literal(parts.path.rstrip("/"), _NICK)
        query = _literal(parts.query, _NICK)
        route = re.compile(path + (r"\?" + query if query else ""))
        if "{}" in host:
            tenant_hosts.append((re.compile(_literal(host, _DNS_LABEL)), site, route))
        else:
            static_hosts.setdefault(host, []).append((site, route))
    return static_hosts, tenant_hosts


_STATIC, _TENANTS = _templates()


@lru_cache(maxsize=4096)
def _match(url: str):
    if len(url) > 512 or not url.isascii() or re.search(r"[\x00-\x20\x7f\\#]", url):
        return None
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    host = parts.hostname or ""
    if parts.scheme != "https" or parts.netloc.casefold() != host:
        return None
    route = parts.path.removesuffix("/") + ("?" + parts.query if parts.query else "")
    for site, pattern in _STATIC.get(host, ()):
        match = pattern.fullmatch(route)
        if match:
            return site, _canonical(site, match[1]), match[1]
    for pattern, site, route_pattern in _TENANTS:
        if route_pattern.fullmatch(route) and (match := pattern.fullmatch(host)):
            return site, _canonical(site, match[1]), match[1]
    return None


def _canonical(site, handle):
    parts = urlsplit(profile_url(site, handle))
    return urlunsplit(("https", parts.hostname, parts.path, parts.query, ""))


def match_sherlock_profile(url: str) -> tuple[str, str, str] | None:
    """Match a catalogue template without ever following a user-supplied URL."""
    return _match(url) if isinstance(url, str) else None


def profile_key(canonical_url: str) -> str:
    """Preserve path and query case unless a supported platform folds the handle."""
    host = urlsplit(canonical_url).hostname or ""
    if host.removeprefix("www.") in _CASE_INSENSITIVE_HANDLES:
        return canonical_url.casefold()
    return canonical_url
