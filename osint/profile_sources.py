"""Read the public identity fields of exactly one named profile.

URLs found in a bio, profile README or channel link card are evidence only.
Network destinations come from fixed adapters or the installed Sherlock catalogue.
"""

from __future__ import annotations

import html
import json
import re
import time
import xml.etree.ElementTree as ET
from urllib.parse import parse_qs, urlencode, urljoin, urlsplit

import httpx
from bs4 import BeautifulSoup

_USER = r"[a-z0-9_][a-z0-9_.-]{0,63}"
_RULES = (
    (
        "GitHub",
        "github.com/{}",
        r"(?:www\.)?github\.com/([a-z0-9](?:[a-z0-9]|-(?=[a-z0-9])){0,38})",
    ),
    (
        "Docker Hub",
        "hub.docker.com/u/{}",
        r"hub\.docker\.com/u/([a-z0-9][a-z0-9_-]{1,38})",
    ),
    (
        "Hugging Face",
        "huggingface.co/{}",
        r"(?:www\.)?huggingface\.co/([a-z0-9][a-z0-9_-]{0,63})",
    ),
    ("itch.io", "itch.io/profile/{}", r"itch\.io/profile/([a-z0-9][a-z0-9-]{0,62})"),
    (
        "Steam",
        "steamcommunity.com/id/{}",
        r"(?:www\.)?steamcommunity\.com/id/([a-z0-9_-]{1,32})",
    ),
    (
        "YouTube",
        "www.youtube.com/@{}",
        rf"(?:www\.)?youtube\.com/@({_USER})(?:/about)?",
    ),
    (
        "Twitch",
        "www.twitch.tv/{}",
        r"(?:www\.)?twitch\.tv/([a-z0-9_]{1,25})(?:/about)?",
    ),
    (
        "Instagram",
        "www.instagram.com/{}/",
        r"(?:www\.)?instagram\.com/([a-z0-9_][a-z0-9_.]{0,29})",
    ),
    (
        "Threads",
        "www.threads.com/@{}",
        r"(?:www\.)?threads\.(?:net|com)/@([a-z0-9_][a-z0-9_.]{0,29})",
    ),
    (
        "TikTok",
        "www.tiktok.com/@{}",
        r"(?:www\.)?tiktok\.com/@([a-z0-9_][a-z0-9_.]{0,23})",
    ),
    (
        "Pinterest",
        "www.pinterest.com/{}/",
        r"(?:www\.)?pinterest\.com/([a-z0-9_]{1,30})",
    ),
    (
        "SoundCloud",
        "soundcloud.com/{}",
        r"(?:www\.)?soundcloud\.com/([a-z0-9][a-z0-9_-]{0,63})",
    ),
    ("X", "x.com/{}", r"(?:www\.)?(?:x|twitter)\.com/([a-z0-9_]{1,15})"),
    (
        "Geocaching",
        "www.geocaching.com/p/default.aspx?u={}",
        rf"(?:www\.)?geocaching\.com/p/default\.aspx\?u=({_USER})",
    ),
    ("Mastodon", "mastodon.social/@{}", r"mastodon\.social/@([a-z0-9_]{1,30})"),
)
_RULES = tuple(
    (platform, template, re.compile(pattern, re.ASCII | re.IGNORECASE))
    for platform, template, pattern in _RULES
)
_NATIVE_HOSTS = {
    template.partition("/")[0].removeprefix("www.") for _, template, _ in _RULES
} | {"threads.net", "twitter.com"}
_BYTE_LIMIT = 3_000_000
_RESERVED = {
    "GitHub": {
        "about",
        "account",
        "apps",
        "collections",
        "contact",
        "enterprise",
        "events",
        "explore",
        "features",
        "issues",
        "login",
        "logout",
        "marketplace",
        "notifications",
        "organizations",
        "pricing",
        "pulls",
        "search",
        "security",
        "settings",
        "signup",
        "topics",
        "trending",
    },
    "Hugging Face": {
        "api",
        "chat",
        "collections",
        "datasets",
        "docs",
        "login",
        "logout",
        "models",
        "organizations",
        "papers",
        "settings",
        "signup",
        "spaces",
    },
    "Twitch": {
        "directory",
        "downloads",
        "jobs",
        "login",
        "logout",
        "search",
        "settings",
        "signup",
    },
    "Instagram": {
        "accounts",
        "about",
        "direct",
        "explore",
        "p",
        "reel",
        "reels",
        "stories",
    },
    "Pinterest": {"business", "ideas", "login", "logout", "pin", "search", "settings"},
    "SoundCloud": {
        "charts",
        "discover",
        "login",
        "logout",
        "search",
        "settings",
        "stream",
        "upload",
    },
    "X": {
        "compose",
        "explore",
        "home",
        "i",
        "intent",
        "login",
        "logout",
        "messages",
        "notifications",
        "search",
        "settings",
    },
}


def _profile_target(url):
    if not isinstance(url, str) or not url.startswith("https://") or len(url) > 512:
        raise ValueError("Нужна HTTPS-ссылка на конкретный публичный профиль.")
    address = url[8:] if "?" in url else url[8:].removesuffix("/")
    creator = re.fullmatch(
        r"([a-z0-9][a-z0-9-]{0,62})\.itch\.io", address, re.ASCII | re.IGNORECASE
    )
    if creator and creator[1].casefold() not in {"www", "api", "static", "cdn"}:
        address = "itch.io/profile/" + creator[1]
    for platform, template, pattern in _RULES:
        match = pattern.fullmatch(address)
        if match and match[1].casefold() not in _RESERVED.get(platform, ()):
            return platform, "https://" + template.format(match[1]), match[1], False
    # A broader catalogue template must not turn a reserved native route into a user.
    host = address.partition("/")[0].casefold().removeprefix("www.")
    if host not in _NATIVE_HOSTS and not host.endswith(".itch.io"):
        from osint.profile_catalog import match_sherlock_profile

        matched = match_sherlock_profile(url)
        if matched:
            return (*matched, True)
    raise ValueError("Этот адрес не соответствует поддерживаемому формату профиля.")


def normalize_profile_url(url: str) -> str:
    return _profile_target(url)[1]


def profile_urls_for_handle(handle: str) -> list[str]:
    handle = handle.removeprefix("@") if isinstance(handle, str) else ""
    if not re.fullmatch(_USER, handle, re.ASCII | re.IGNORECASE):
        raise ValueError(
            "Нужен один ник из букв, цифр, точек, дефисов и подчёркиваний."
        )
    return [
        "https://" + template.format(handle)
        for platform, template, pattern in _RULES
        if handle.casefold() not in _RESERVED.get(platform, ())
        and pattern.fullmatch(template.format(handle).removesuffix("/"))
    ]


def _plain(value, limit=1000):
    return (
        " ".join(html.unescape(value).split())[:limit] if isinstance(value, str) else ""
    )


def _same(left, right):
    return isinstance(left, str) and left.casefold() == right.casefold()


def _public_href(value):
    if (
        not isinstance(value, str)
        or len(value) > 1500
        or re.search(r"[\s\\<>\x00-\x1f\x7f]", value)
    ):
        return ""
    try:
        u = urlsplit(value)
        host = u.hostname or ""
        if (
            u.scheme in {"https", "http"}
            and u.username is None
            and u.password is None
            and u.port in (None, 80, 443)
            and re.fullmatch(
                r"(?:[a-z0-9-]+\.)+[a-z]{2,63}", host, re.ASCII | re.IGNORECASE
            )
            and not host.endswith(
                (".local", ".internal", ".localhost", ".onion", ".lan")
            )
            and not any(
                re.search(
                    r"token|password|secret|credential|session|signature|api[_-]?key",
                    key,
                    re.IGNORECASE,
                )
                for key in parse_qs(u.query, max_num_fields=30)
            )
        ):
            return value
    except ValueError:
        pass
    return ""


def _link(record, url, origin, evidence_url=None):
    link = _public_href(url)
    if link and len(record["links"]) < 32 and link not in record["link_sources"]:
        record["links"].append(link)
        record["link_sources"][link] = origin
        record["link_evidence_urls"][link] = evidence_url or record["url"]


def _finish(record, name, bio="", links=()):
    record.update(status="ok", name=_plain(name, 120), bio=_plain(bio))
    for url in links:
        _link(record, url, "profile")
    for url in re.findall(r"https?://[^\s<>\"\]\)]+", record["bio"]):
        _link(record, url.rstrip(".,!;"), "bio")


class _ReadFailure(Exception):
    def __init__(self, code=0):
        self.code = code


class _Reader:
    def __init__(self, client, *, limit=_BYTE_LIMIT, case_redirect=True):
        self.client = client
        self.limit = limit
        self.case_redirect = case_redirect
        self.until = time.monotonic() + 14

    def bytes(self, url):
        # One case-only canonicalization is needed by Hugging Face usernames.
        for attempt in range(2):
            remaining = self.until - time.monotonic()
            if remaining <= 0:
                raise _ReadFailure()
            self.client.cookies.clear()
            with self.client.stream("GET", url, timeout=min(remaining, 5)) as res:
                if self.case_redirect and attempt == 0 and res.is_redirect:
                    destination = urljoin(url, res.headers.get("location", ""))
                    if destination != url and destination.casefold() == url.casefold():
                        url = destination
                        continue
                if res.status_code != 200:
                    raise _ReadFailure(res.status_code)
                if (
                    res.headers.get("content-encoding", "identity").lower()
                    != "identity"
                ):
                    raise _ReadFailure()
                data = bytearray()
                for chunk in res.iter_raw():
                    if (
                        time.monotonic() > self.until
                        or len(data) + len(chunk) > self.limit
                    ):
                        raise _ReadFailure()
                    data.extend(chunk)
                return bytes(data)
        raise _ReadFailure()

    def get(self, url):
        return self.bytes(url).decode("utf-8", "replace")

    def object(self, url):
        data = json.loads(self.get(url))
        return data if isinstance(data, dict) else {}


def _client(accept="*/*"):
    return httpx.Client(
        follow_redirects=False,
        trust_env=False,
        timeout=5,
        headers={
            "User-Agent": "Agata-Public-Reader/1.0",
            "Accept-Encoding": "identity",
            "Accept": accept,
        },
    )


def get_public(
    url: str, *, max_bytes: int = 256_000, accept: str = "application/json"
) -> tuple[int, bytes]:
    """Read a public GitHub or Mastodon resource for the profile adapters, without redirects.

    An HTTP denial returns its status and an empty body. A transport, time or
    size failure returns (0, b""). An unsupported input raises ValueError.
    """
    if (
        not _public_href(url)
        or not url.startswith("https://")
        or urlsplit(url).netloc
        not in {"api.github.com", "raw.githubusercontent.com", "mastodon.social"}
        or type(max_bytes) is not int
        or not 0 < max_bytes <= _BYTE_LIMIT
        or not isinstance(accept, str)
        or not re.fullmatch(r"[A-Za-z0-9*+./=,; -]{1,200}", accept)
    ):
        raise ValueError("Недопустимый адрес или параметры публичного источника.")
    try:
        with _client(accept) as client:
            return 200, _Reader(client, limit=max_bytes, case_redirect=False).bytes(url)
    except _ReadFailure as exc:
        return exc.code, b""
    except httpx.HTTPError:
        return 0, b""


def _github(read, rec):
    user = rec["handle"]
    api = "https://api.github.com/users/" + user
    # The public HTML contains the user, profile README and declared social URLs
    # together and remains useful when GitHub's anonymous REST quota is exhausted.
    page = BeautifulSoup(read.get(rec["url"]), "html.parser")
    login = page.select_one("meta[name=octolytics-dimension-user_login]")
    article = None
    if not login or not _same(login.get("content"), user):
        info = read.object(api)
        if (
            not _same(info.get("login"), user)
            or info.get("type") != "User"
            or not _same(info.get("html_url"), rec["url"])
        ):
            return
        _finish(rec, info.get("name"), info.get("bio"), [info.get("blog")])
        rec["limitations"].append(
            "Профиль прочитан через GitHub API; профильный README недоступен."
        )
    else:
        fullname = page.select_one(".vcard-fullname")
        bio = page.select_one(".user-profile-bio")
        links = [
            a.get("href")
            for a in page.select(
                '.vcard-details [itemprop="url"] a[href], .vcard-details [itemprop="social"] a[href], .vcard-details a[rel~=me]'
            )
        ]
        _finish(
            rec,
            fullname.get_text(strip=True) if fullname else "",
            bio.get_text(" ", strip=True) if bio else "",
            links,
        )
        article = page.select_one("article.markdown-body")
    if article:
        for quoted in article.select("pre, blockquote"):
            quoted.decompose()
        rec["readme"] = _plain(article.get_text(" ", strip=True), 2400)
        aliases = re.findall(
            r"(?i)\b(?:I go by|my (?:username|handle|alias) is|мой (?:ник|псевдоним))\s*(?:[:—–-]\s*)?@?([A-Za-z0-9_][A-Za-z0-9_.-]{1,62})",
            rec["readme"],
        )
        rec["aliases"] = list(dict.fromkeys(alias.rstrip(".") for alias in aliases))[:8]
        rec["declared_names"] = re.findall(
            r"\b(?:I'm|I am|My name is|Меня зовут)\s+([A-ZА-ЯЁ][\w'-]+(?: [A-ZА-ЯЁ][\w'-]+){1,2})",
            rec["readme"],
        )[:4]
    try:
        socials = json.loads(read.get(api + "/social_accounts"))
        if isinstance(socials, list):
            for item in socials[:16]:
                if isinstance(item, dict):
                    _link(rec, item.get("url"), "profile", api + "/social_accounts")
    except (_ReadFailure, httpx.HTTPError, ValueError):
        rec["limitations"].append("Список социальных ссылок GitHub API недоступен.")
    if article:
        for anchor in article.find_all("a", href=True):
            href = anchor["href"]
            if anchor.get("aria-hidden") == "true" or href.startswith("#"):
                continue
            url = urljoin(rec["url"], href)
            if anchor.find("img") and not anchor.get_text(strip=True):
                try:
                    normalize_profile_url(url)
                except ValueError:
                    continue
            _link(rec, url, "readme")
            path = urlsplit(url)
            m = re.fullmatch(r"/([^/]+)/([A-Za-z0-9_.-]{1,100})/?", path.path)
            if (
                path.hostname == "github.com"
                and m
                and _same(m[1], user)
                and not _same(m[2], user)
                and m[2] not in rec["projects"]
                and len(rec["projects"]) < 16
            ):
                rec["projects"].append(m[2])


def _youtube(read, rec):
    body = read.get(rec["url"] + "/about")
    mark = re.search(r"(?:var\s+)?ytInitialData\s*=\s*", body)
    if not mark:
        return
    doc = json.JSONDecoder().raw_decode(body[mark.end() :])[0]
    channel = (
        (doc.get("metadata") or {}).get("channelMetadataRenderer")
        if isinstance(doc, dict)
        else None
    )
    if not isinstance(channel, dict) or not re.fullmatch(
        r"UC[\w-]{22}", str(channel.get("externalId", ""))
    ):
        return
    vanity = channel.get("vanityChannelUrl")
    if not isinstance(vanity, str) or not _same(
        vanity.removeprefix("http://").removeprefix("https://").removesuffix("/"),
        "www.youtube.com/@" + rec["handle"],
    ):
        return
    _finish(rec, channel.get("title"), channel.get("description"))
    queue = [doc]
    while queue:
        item = queue.pop()
        if isinstance(item, dict):
            about = item.get("aboutChannelViewModel")
            if isinstance(about, dict):
                for card in (about.get("links") or [])[:32]:
                    model = (
                        card.get("channelExternalLinkViewModel", {})
                        if isinstance(card, dict)
                        else {}
                    )
                    for run in (model.get("link", {}).get("commandRuns") or [])[:3]:
                        command = run.get("onTap", {}).get("innertubeCommand", {})
                        url = command.get("urlEndpoint", {}).get("url", "")
                        parts = urlsplit(url)
                        if (
                            parts.hostname in {"www.youtube.com", "youtube.com"}
                            and parts.path == "/redirect"
                        ):
                            url = parse_qs(parts.query, max_num_fields=20).get(
                                "q", [""]
                            )[0]
                        _link(rec, url, "profile", rec["url"] + "/about")
                break
            queue.extend(item.values())
        elif isinstance(item, list):
            queue.extend(item)


def _steam(read, rec):
    body = read.get(rec["url"] + "/?xml=1")
    if re.search(r"<!DOCTYPE|<!ENTITY", body, re.IGNORECASE):
        return
    tree = ET.fromstring(body)
    if (
        tree.tag != "profile"
        or not _same(tree.findtext("customURL"), rec["handle"])
        or not re.fullmatch(r"\d{16,20}", tree.findtext("steamID64") or "")
    ):
        return
    summary = BeautifulSoup(tree.findtext("summary") or "", "html.parser")
    hrefs = [a.get("href") for a in summary.select("a[href]")]
    hrefs.extend(a.text for a in tree.findall("weblinks/weblink/link"))
    alias = tree.findtext("realname") or ""
    _finish(
        rec, alias or tree.findtext("steamID"), summary.get_text(" ", strip=True), hrefs
    )
    if re.fullmatch(_USER, alias, re.ASCII | re.IGNORECASE) and not _same(
        alias, rec["handle"]
    ):
        rec["aliases"].append(alias)


def _html_profile(read, rec):
    platform, username = rec["platform"], rec["handle"]
    body = read.get(rec["url"])
    page = BeautifulSoup(body, "html.parser")

    def meta(key):
        element = page.find("meta", property=key)
        return _plain(element.get("content")) if element else ""

    title, kind = meta("og:title"), meta("og:type")
    if platform == "itch.io":
        header = page.select_one(
            ".user_profile .user_header h2, .user_page h2, .profile_column h2, .user_page_wrap h2, .user_links_widget"
        )
        if not header or not _same(title, username):
            return
        paragraph = page.select_one(
            ".profile_content .user_formatted, .user_profile .user_formatted"
        )
        _finish(
            rec,
            title,
            paragraph.get_text(" ", strip=True) if paragraph else "",
            [a.get("href") for a in page.select(".user_links a[href]")],
        )
    elif platform == "Geocaching":
        head = page.select_one("h1")
        if (
            head
            and _same(head.get_text(strip=True), username)
            and page.title
            and "User Profile" in page.title.get_text()
        ):
            _finish(rec, head.get_text(strip=True))
    elif platform == "SoundCloud":
        mark = re.search(r"window\.__sc_hydration\s*=\s*", body)
        if mark:
            hydration = json.JSONDecoder().raw_decode(body[mark.end() :])[0]
            for entry in hydration if isinstance(hydration, list) else []:
                data = (
                    entry.get("data")
                    if isinstance(entry, dict) and entry.get("hydratable") == "user"
                    else None
                )
                if isinstance(data, dict) and _same(data.get("permalink"), username):
                    _finish(
                        rec,
                        data.get("full_name") or data.get("username"),
                        data.get("description"),
                    )
                    return
    elif platform in {"Instagram", "Threads", "X"}:
        m = re.match(r"(.*?)\s*\(@([a-z0-9_.]+)\)", title, re.ASCII | re.IGNORECASE)
        if not m or not _same(m[2], username):
            return
        if platform in {"Instagram", "Threads"}:
            if kind != "profile" or not _same(
                meta("og:url").rstrip("/"), rec["url"].rstrip("/")
            ):
                return
            desc = meta("og:description")
            # The owner bio on Instagram is quoted after the platform metrics.
            quoted = re.search(
                r'(?:on Instagram|в Instagram)\s*:\s*["“](.*?)["”]\s*\.?$',
                desc,
                re.IGNORECASE,
            )
            _finish(rec, m[1], quoted[1] if quoted else "")
        elif title.endswith(" on X") and kind == "profile":
            _finish(rec, m[1], meta("og:description"))
    elif platform == "Twitch" and kind == "profile":
        m = re.fullmatch(r"(.+?)\s*[-–]\s*Twitch", title, re.IGNORECASE)
        if m and _same(m[1], username):
            desc = meta("og:description")
            _finish(rec, m[1], "" if desc.lower().startswith("twitch is") else desc)


def _lookup(read, rec):
    platform, handle, url = rec["platform"], rec["handle"], rec["url"]
    if platform == "GitHub":
        _github(read, rec)
    elif platform == "YouTube":
        _youtube(read, rec)
    elif platform == "Steam":
        _steam(read, rec)
    elif platform == "Docker Hub":
        data = read.object(f"https://hub.docker.com/v2/users/{handle}/")
        if _same(data.get("username"), handle):
            _finish(rec, data.get("full_name"), links=[data.get("profile_url")])
    elif platform == "Hugging Face":
        data = read.object(f"https://huggingface.co/api/users/{handle}/overview")
        if data.get("type") == "user" and _same(data.get("user"), handle):
            _finish(
                rec, data.get("fullname"), data.get("bio"), [data.get("websiteUrl")]
            )
    elif platform in {"Pinterest", "TikTok"}:
        api = (
            "https://www.pinterest.com/oembed.json"
            if platform == "Pinterest"
            else "https://www.tiktok.com/oembed"
        )
        data = read.object(api + "?" + urlencode({"url": url}))
        author_url = data.get("author_url")
        if isinstance(author_url, str) and _same(
            normalize_profile_url(author_url), url
        ):
            _finish(rec, data.get("author_name"))
    else:
        _html_profile(read, rec)


def public_profile(url: str) -> dict:
    """Read a known profile. Unsupported input raises ValueError before any I/O."""
    platform, canonical, handle, from_catalog = _profile_target(url)
    if platform == "Mastodon":
        if __package__:
            from .profile_microformats import mastodon_profile
        else:
            from profile_microformats import mastodon_profile
        return mastodon_profile(canonical, handle)
    record = {
        "url": canonical,
        "platform": platform,
        "handle": handle,
        "name": "",
        "bio": "",
        "links": [],
        "link_sources": {},
        "link_evidence_urls": {},
        "projects": [],
        "aliases": [],
        "declared_names": [],
        "readme": "",
        "limitations": [],
        "status": "unavailable",
    }
    try:
        with _client() as client:
            if from_catalog:
                from osint.profile_catalog_html import read_catalog_profile

                record["citation_url"] = canonical
                code, fields, citation = read_catalog_profile(client, canonical, handle)
                record["citation_url"] = citation
                if code != 200:
                    raise _ReadFailure(code)
                if fields is None:
                    record["limitations"].append(
                        "На странице нет однозначных открытых метаданных этого профиля."
                    )
                else:
                    record.update(
                        status="ok",
                        name=_plain(fields["name"], 120),
                        bio=_plain(fields["bio"]),
                    )
                    for link, origin in fields["links"]:
                        _link(record, link, origin, citation)
            else:
                _lookup(_Reader(client), record)
    except _ReadFailure as exc:
        if exc.code in {404, 410}:
            record["status"] = "not_found"
        else:
            record["limitations"].append(
                f"HTTP {exc.code}."
                if exc.code
                else "Не удалось прочитать источник в установленных пределах."
            )
    except (
        httpx.HTTPError,
        OSError,
        ValueError,
        AttributeError,
        TypeError,
        RecursionError,
        ET.ParseError,
    ):
        record["limitations"].append(
            "Источник недоступен или вернул неожиданный ответ."
        )
    return record
