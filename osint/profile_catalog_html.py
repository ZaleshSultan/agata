"""Conservative public HTML metadata for exact Sherlock catalogue profile routes."""

import json
import re
from contextlib import closing
from time import monotonic
from urllib.parse import urljoin, urlsplit

import httpx
from bs4 import BeautifulSoup

from osint.profile_sources import _public_href
from osint.sherlock_lookup import _WALL, _pinned_url

_MAX_BYTES = 512 * 1024


def _pinned_html(client, url, *, deadline=None):
    redirected = deadline is not None
    if deadline is None:
        deadline = monotonic() + 7
    host, destination = _pinned_url(url)
    timeout = min(4.0, deadline - monotonic())
    if timeout <= 0:
        raise ValueError("Profile lookup timed out")
    # Building the request here avoids cookies, auth and default client headers.
    request = httpx.Request(
        "GET",
        destination,
        headers={
            "Host": host,
            "User-Agent": "AgataOSINT/1.0 (public profile reader)",
            "Accept": "text/html, application/xhtml+xml",
            "Accept-Encoding": "identity",
        },
        extensions={
            "sni_hostname": host,
            "timeout": dict.fromkeys(("connect", "read", "write", "pool"), timeout),
        },
    )
    with closing(
        client.send(request, stream=True, follow_redirects=False, auth=None)
    ) as response:
        if response.status_code != 200:
            location = response.headers.get("location")
            if (
                response.is_redirect
                and not redirected
                and location
                and _same_page(location, url, www_alias=True)
            ):
                target = urljoin(url, location)
                if target != url:
                    response.close()
                    return _pinned_html(client, target, deadline=deadline)
            return response.status_code, b"", url
        headers = response.headers
        if (
            headers.get("content-encoding", "identity").lower() != "identity"
            or headers.get("content-type", "").partition(";")[0].strip().lower()
            not in {"text/html", "application/xhtml+xml"}
            or headers.get("cf-mitigated", "").lower() == "challenge"
        ):
            raise ValueError("Not readable public HTML")
        body = bytearray()
        for chunk in response.iter_raw():
            if len(chunk) + len(body) > _MAX_BYTES or monotonic() >= deadline:
                raise ValueError("Profile response exceeded its limit")
            body.extend(chunk)
        if not body or _WALL.search(body[:65536].decode("ascii", errors="ignore")):
            raise ValueError("Access wall or empty page")
        return 200, bytes(body), url


def _same_page(value, url, *, www_alias=False):
    if not isinstance(value, str) or not value or len(value) > 1200:
        return False
    if re.search(r"[\s\\#\x00-\x1f\x7f]", value):
        return False
    try:
        link, target = urlsplit(urljoin(url, value)), urlsplit(url)
        names = {target.netloc.casefold()}
        if www_alias:
            base = target.netloc.casefold().removeprefix("www.")
            names.update((base, "www." + base))
        return (
            link.scheme == "https"
            and link.netloc.casefold() in names
            and link.path.removesuffix("/") == target.path.removesuffix("/")
            and link.query == target.query
        )
    except ValueError:
        return False


def _text(value):
    return " ".join(value.split())[:1500] if isinstance(value, str) else ""


def _handle(value, handle):
    return _text(value).removeprefix("@").casefold() == handle.casefold()


def _links(values, url, origin):
    result = []
    for value in values:
        if not isinstance(value, str) or len(value) > 1500:
            continue
        try:
            absolute = urljoin(url, value)
            external = urlsplit(absolute).hostname != urlsplit(url).hostname
        except ValueError:
            continue
        if external and _public_href(absolute):
            result.append((absolute, origin))
    return result


def _bio_links(text, url):
    values = re.findall(r"""https?://[^\s<>"'\]\)]+""", text)
    return _links([value.rstrip(".,!;") for value in values[:32]], url, "bio")


def _entities(page, url, handle):
    """Only an identified Person/Organization or a matching ProfilePage's mainEntity."""
    for tag in page.select('script[type="application/ld+json"]', limit=24):
        if tag.find_parent(["article", "aside", "nav", "footer", "blockquote"]):
            continue
        try:
            data = json.loads(tag.string or "")
        except (ValueError, RecursionError):
            continue
        roots = data.get("@graph", [data]) if isinstance(data, dict) else data
        if not isinstance(roots, list):
            continue
        roots = [item for item in roots[:64] if isinstance(item, dict)]
        by_id = {
            item["@id"]: item for item in roots if isinstance(item.get("@id"), str)
        }
        for item in roots:
            main = item.get("@type") == "ProfilePage"
            obj = item.get("mainEntity") if main else item
            if not isinstance(obj, dict):
                continue
            if main and set(obj) == {"@id"} and isinstance(obj["@id"], str):
                obj = by_id.get(obj["@id"], {})
            if obj.get("@type") not in ("Person", "Organization"):
                continue
            owner_url = obj.get("url")
            root_url = item.get("url") if main else None
            if root_url and not _same_page(root_url, url):
                continue
            if owner_url and not _same_page(owner_url, url):
                continue
            if not any(_same_page(value, url) for value in (root_url, owner_url)):
                continue
            aliases = obj.get("alternateName")
            aliases = (
                aliases if isinstance(aliases, list) else [aliases] if aliases else []
            )
            matching_handle = any(_handle(alias, handle) for alias in aliases[:16])
            if aliases and not matching_handle:
                continue
            public_id = str(obj.get("identifier", ""))
            account_id = (
                public_id.isascii()
                and public_id.isdecimal()
                and not _handle(public_id, handle)
            )
            declared_page = obj.get("mainEntityOfPage")
            if isinstance(declared_page, dict):
                declared_page = declared_page.get("@id") or declared_page.get("url")
            if declared_page and not _same_page(declared_page, url):
                continue
            if not (
                matching_handle
                or _handle(obj.get("name"), handle)
                or _handle(public_id, handle)
                or (main and account_id)
                or (_same_page(declared_page, url) and _same_page(owner_url, url))
            ):
                continue
            same_as = obj.get("sameAs", [])
            same_as = same_as[:32] if isinstance(same_as, list) else [same_as]
            name, bio = _text(obj.get("name")), _text(obj.get("description"))
            links = _links(same_as, url, "profile") + _bio_links(bio, url)
            if (name and not _handle(name, handle)) or account_id or links:
                return name, bio, links
    return None


def _hcard(page, url, handle):
    # A primary identity card, never a commenter, recommendation or site footer.
    selector = "body > .h-card, main > .h-card, main.h-card, header.h-card, .h-card[itemprop=mainEntity]"
    for card in page.select(selector, limit=12):
        if card.find_parent(["article", "aside", "nav", "footer", "blockquote"]):
            continue
        # Keep a card's own properties; replies and nested cards have other owners.
        for nested in card.select(
            ".h-card, article, aside, nav, footer, blockquote, section, [itemscope]"
        ):
            if nested.parent is not None:
                nested.decompose()
        nick = card.select_one(".p-nickname")
        if not nick or not _handle(nick.get_text(" ", strip=True), handle):
            continue
        urls = [
            a.get("href")
            for a in card.select("a.u-url[href], link.u-url[href]", limit=32)
        ]
        if not any(_same_page(value, url) for value in urls):
            continue
        rels = [a.get("href") for a in card.select("[rel~=me][href]", limit=32)]
        links = _links(rels, url, "rel_me") + _links(urls, url, "profile")
        name_tag, bio_tag = card.select_one(".p-name"), card.select_one(".p-note")
        name = name_tag.get_text(" ", strip=True) if name_tag else ""
        bio = bio_tag.get_text(" ", strip=True) if bio_tag else ""
        if bio_tag:
            links.extend(
                _links(
                    [a.get("href") for a in bio_tag.select("a[href]", limit=32)],
                    url,
                    "bio",
                )
            )
            links.extend(_bio_links(bio, url))
        if (name and not _handle(name, handle)) or links:
            return name, bio, links
    return None


def _codeberg_org(page, url, handle):
    # Forgejo's organization card separates owner fields from donations, feeds and repos.
    org = page.select_one("#org-info")
    title = org.select_one(".org-title h1") if org else None
    if not title or not _handle(title.get_text(strip=True), handle):
        return None
    desc = org.select_one(":scope > .render-content")
    bio = desc.get_text(" ", strip=True) if desc else ""
    refs = [
        a.get("href") for a in org.select(":scope > .meta a[rel~=me][href]", limit=32)
    ]
    links = _links(refs, url, "rel_me") + _bio_links(bio, url)
    if bio or links:
        return title.get_text(strip=True), bio, links
    return None


def _profile_fields(body, url, handle):
    page = BeautifulSoup(body, "html.parser")
    head = page.head
    meta = (
        {
            tag.get("property"): _text(tag.get("content"))
            for tag in head.select("meta[property][content]", limit=100)
        }
        if head
        else {}
    )
    canon = (
        [tag.get("href") for tag in head.select("link[rel~=canonical]", limit=4)]
        if head
        else []
    )
    if meta.get("og:url"):
        canon.append(meta["og:url"])
    if any(not _same_page(value, url) for value in canon):
        return None
    head_links = _links(
        [tag.get("href") for tag in head.select("link[rel~=me][href]", limit=32)]
        if head
        else [],
        url,
        "rel_me",
    )
    fields = _entities(page, url, handle) or _hcard(page, url, handle)
    if (
        not fields
        and canon
        and urlsplit(url).hostname == "codeberg.org"
        and meta.get("og:type", "").casefold() == "profile"
    ):
        fields = _codeberg_org(page, url, handle)
    if fields:
        name, bio, links = fields
        return {"name": name, "bio": bio, "links": head_links + links}
    if not canon or meta.get("og:type", "").casefold() != "profile":
        return None
    username = meta.get("profile:username")
    if username and not _handle(username, handle):
        return None
    title = re.fullmatch(
        rf"([^()]+?)\s+\(@{re.escape(handle)}\)(?:\s+[|—–-]\s+.+)?",
        meta.get("og:title", ""),
        flags=re.IGNORECASE | re.ASCII,
    )
    if not username and not title:
        return None
    name = " ".join(
        filter(None, (meta.get("profile:first_name"), meta.get("profile:last_name")))
    )
    name = name or (title[1].strip() if title else "")
    # URLs, labels and usernames can all be reflected on catch-all pages. Look
    # for a distinct public name or declared identity link before accepting OG.
    if not head_links and (not name or _handle(name, handle)):
        return None
    return {"name": name, "bio": meta.get("og:description", ""), "links": head_links}


def read_catalog_profile(client, url, handle):
    code, body, final_url = _pinned_html(client, url)
    fields = _profile_fields(body, final_url, handle) if code == 200 else None
    return code, fields, final_url
