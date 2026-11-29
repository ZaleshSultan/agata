"""Sherlock's installed public-profile catalogue, with bounded collection of one handle."""

import asyncio
import ipaddress
import json
import math
import os
import re
import socket
import ssl
import subprocess
import sys
from collections import Counter
from contextlib import closing
from html.parser import HTMLParser
from importlib.resources import files
from pathlib import Path
from time import monotonic
from types import MappingProxyType
from urllib.parse import urljoin, urlsplit, urlunsplit

# Snapshot of sherlock-project/sherlock's false_positive_exclusions.txt in the
# exclusions branch. Loading it locally keeps a remote manifest out of the trust path.
EXCLUSIONS_REVISION = "c10abd83ab33ff3c6f3aec97cf202e5849327906"
_EXCLUDED_BY_UPSTREAM = frozenset(
    """
Airliners|Apple Developer|Apple Discussions|Archive.org|Blogger|Chatujme.cz|Codolio|DeviantArt|
Discord.bio|GaiaOnline|GeeksforGeeks|HackerNews|Hashnode|Hubski|Instapaper|Linktree|LiveJournal|
ObservableHQ|Odysee|PCGamer|Rajce.net|Rarible|Realmeye|Reddit|ReverbNation|RocketTube|Scribd|
Shelf|SlideShare|Splice|Spotify|Trakt|TryHackMe|Velomania|Vero|YandexMusic|authorSTREAM|
dailykos|fixya|hunting|igromania|interpals|mercadolivre|opennet|phpRU|social.tchncs.de
""".strip()
    .replace("\n", "")
    .split("|")
)
_NON_PROFILE = {
    "HudsonRock",
    "Slack",
    "NationStates Region",
    "Steam Community (Group)",
    "BreachSta.rs Forum",
    "Patched",
}
_ACCOUNT_ENDPOINTS = {
    "BoardGameGeek",
    "Chess",
    "Discord",
    "Diskusjon.no",
    "Holopin",
    "Instructables",
    "Kvinneguiden",
    "minds",
    "omg.lol",
    "PyPi",
    "Wikipedia",
}
_NON_PUBLIC_TRANSPORT = {"Imgur", "LibraryThing", "Venmo", "Instagram", "Twitter"}
_FIRST = (
    "DEV Community",
    "Keybase",
    "Hugging Face",
    "Lichess",
    "Codeberg",
    "Codewars",
    "Docker Hub",
    "mastodon.social",
)
_BATCH = 16
_MAX_BYTES = 512 * 1024
_STATES = {"possible", "not_found", "unavailable", "invalid", "not_checked"}


def _secure_template(template):
    return re.sub(r"^http://", "https://", template)


def _load_catalog():
    try:
        raw = json.loads(
            files("sherlock_project")
            .joinpath("resources", "data.json")
            .read_text("utf-8")
        )
    except (ImportError, OSError, ValueError):
        return {}, {}
    raw.pop("$schema", None)
    rules, excluded = {}, {}
    for name in dict.fromkeys((*_FIRST, *raw)):
        if name not in raw:
            continue
        rule = raw[name]
        if name in _EXCLUDED_BY_UPSTREAM:
            excluded[name] = "upstream_false_positive"
        elif name in _NON_PROFILE:
            excluded[name] = "outside_public_profile_scope"
        elif not isinstance(rule.get("url"), str) or rule["url"].count("{}") != 1:
            excluded[name] = "no_profile_url"
        elif name == "Wikipedia":
            excluded[name] = "account_or_admin_probe"
        elif (
            name in _ACCOUNT_ENDPOINTS
            or name in _NON_PUBLIC_TRANSPORT
            or rule.get("request_method", "GET") not in ("GET", "HEAD")
        ):
            # Preserve the public profile page. Do not inherit availability probes,
            # alternate hosts, cookies, credentials or signup operations.
            rules[name] = {
                "url": _secure_template(rule["url"]),
                "errorType": "status_code",
                "_profile_only": True,
            }
            if rule.get("regexCheck"):
                rules[name]["regexCheck"] = rule["regexCheck"]
        else:
            rules[name] = {**rule, "url": _secure_template(rule["url"])}
            if "urlProbe" in rule:
                rules[name]["urlProbe"] = _secure_template(rule["urlProbe"])
    return rules, excluded


_RULES, _EXCLUDED = _load_catalog()
SITES = MappingProxyType({name: rule["url"] for name, rule in _RULES.items()})


def catalog_coverage():
    return {
        "catalog": len(SITES) + len(_EXCLUDED),
        "eligible": len(SITES),
        "excluded": dict(Counter(_EXCLUDED.values())),
        "exclusions_revision": EXCLUSIONS_REVISION,
    }


def normalize_username(username):
    value = username.removeprefix("@") if isinstance(username, str) else ""
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,63}", value):
        raise ValueError("Укажи один публичный ник длиной до 64 символов.")
    return value


def profile_url(site, username):
    template = SITES.get(site) if isinstance(site, str) else None
    if not template:
        return None
    try:
        name = normalize_username(username)
    except ValueError:
        return None
    if "{}" in urlsplit(template).netloc and not re.fullmatch(
        r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?", name
    ):
        return None
    return template.format(name)


def _pinned_url(url):
    parts = urlsplit(url)
    host = parts.hostname or ""
    if (
        parts.scheme != "https"
        or parts.port not in (None, 443)
        or parts.username is not None
        or parts.password is not None
    ):
        raise ValueError("Not a public HTTPS origin")
    host = host.encode("idna").decode("ascii")
    if (
        not re.fullmatch(r"[a-z0-9.-]+", host)
        or "." not in host
        or host.endswith((".local", ".internal", ".onion"))
    ):
        raise ValueError("Invalid public hostname")
    records = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    ips = [ipaddress.ip_address(item[4][0]) for item in records]
    if not ips or any(
        not ip.is_global
        or ip.is_multicast
        or ip.is_reserved
        or getattr(ip, "teredo", None)
        or getattr(ip, "sixtofour", None)
        or getattr(ip, "ipv4_mapped", None)
        or (ip.version == 6 and ip in ipaddress.ip_network("64:ff9b::/96"))
        or (ip.version == 6 and ip in ipaddress.ip_network("64:ff9b:1::/48"))
        for ip in ips
    ):
        raise ValueError("Non-public address")
    ip = next((address for address in ips if address.version == 4), ips[0])
    addr = str(ip) if ip.version == 4 else f"[{ip}]"
    return host, urlunsplit(("https", addr, parts.path or "/", parts.query, ""))


def _same_profile_redirect(url, target):
    a, b = urlsplit(url), urlsplit(target)
    return (
        a.scheme == b.scheme == "https"
        and (a.hostname or "").removeprefix("www.")
        == (b.hostname or "").removeprefix("www.")
        and a.path.casefold().rstrip("/") == b.path.casefold().rstrip("/")
        and a.query == b.query
    )


_WALL = re.compile(
    r"<title[^>]*>[^<]{0,100}(?:just a moment|access denied|captcha|attention required|sign in|log in|age verification|verify your age|page not found|404 not found)|cf-chl-|challenge-platform/|<input[^>]+type=[\"']password[\"']",
    re.IGNORECASE,
)


class _ProfileMetadata(HTMLParser):
    def __init__(self):
        super().__init__()
        self.meta = {}
        self.structured = []
        self.in_ld = False

    def handle_starttag(self, tag, attrs):
        attr = dict(attrs)
        if tag == "meta":
            self.meta[attr.get("property") or attr.get("name")] = (
                attr.get("content") or ""
            )
        if tag == "script":
            self.in_ld = (attr.get("type") or "").lower() == "application/ld+json"

    def handle_endtag(self, tag):
        if tag == "script":
            self.in_ld = False

    def handle_data(self, text):
        if self.in_ld:
            try:
                self.structured.append(json.loads(text))
            except (ValueError, RecursionError):
                pass

    def matches(self, username, url):
        name = username.casefold()
        if self.meta.get("profile:username", "").lstrip("@").casefold() == name:
            return True
        if (
            _same_profile_redirect(url, self.meta.get("og:url", ""))
            and self.meta.get("og:type", "").casefold() == "profile"
        ):
            title = self.meta.get("og:title", "").casefold()
            if title == name or re.search(
                r"(?<![\w.-])@" + re.escape(name) + r"(?![\w.-])", title
            ):
                return True
        for item in self.structured:
            roots = item.get("@graph", [item]) if isinstance(item, dict) else item
            if not isinstance(roots, list):
                continue
            for obj in roots:
                if not isinstance(obj, dict):
                    continue
                if obj.get("@type") == "ProfilePage":
                    obj = obj.get("mainEntity")
                if not isinstance(obj, dict) or obj.get("@type") not in (
                    "Person",
                    "Organization",
                ):
                    continue
                alias = (
                    obj.get("alternateName") or obj.get("identifier") or obj.get("name")
                )
                if (
                    isinstance(alias, str)
                    and alias.lstrip("@").casefold() == name
                    and _same_profile_redirect(url, str(obj.get("url", "")))
                ):
                    return True
        return False


def _read_public(client, method, url, rule, timeout):
    """Read only the catalogue request. Pin TLS to validated public DNS answers."""
    import httpx
    import requests

    deadline = monotonic() + min(7, timeout * 2)
    for _ in range(3):
        host, pinned = _pinned_url(url)
        remaining = min(timeout, deadline - monotonic())
        if remaining <= 0:
            raise ValueError("Site deadline exceeded")
        request = httpx.Request(
            method,
            pinned,
            headers={
                "Host": host,
                "Accept-Encoding": "identity",
                "User-Agent": "AgataOSINT/1.0 (public profile check)",
                "Accept": "*/*",
            },
            extensions={
                "sni_hostname": host,
                "timeout": {k: remaining for k in ("connect", "read", "write", "pool")},
            },
        )
        with closing(client.send(request, stream=True)) as response:
            code = response.status_code
            if response.is_redirect:
                target = urljoin(url, response.headers.get("location", ""))
                if (
                    rule["errorType"] != "response_url"
                    and response.headers.get("location")
                    and _same_profile_redirect(url, target)
                ):
                    url = target
                    continue
                # A login, landing or challenge redirect is inconclusive.
                raise ValueError("Redirect without profile evidence")
            body = bytearray()
            if method != "HEAD" and 200 <= code < 300:
                if response.headers.get("content-encoding", "identity").lower() not in (
                    "",
                    "identity",
                ):
                    raise ValueError("Compressed response")
                if (
                    response.headers.get("content-type", "")
                    .lower()
                    .startswith(
                        ("image/", "video/", "audio/", "application/octet-stream")
                    )
                ):
                    raise ValueError("Not a profile document")
                for chunk in response.iter_raw():
                    if monotonic() >= deadline:
                        raise ValueError("Site deadline exceeded")
                    if len(body) + len(chunk) > _MAX_BYTES:
                        if rule["errorType"] == "message":
                            raise ValueError("Truncated message-based check")
                        break
                    body.extend(chunk)
            text = body.decode(response.encoding or "utf-8", "replace")
            if 200 <= code < 300 and (
                not body
                or response.headers.get("cf-mitigated", "").lower() == "challenge"
                or _WALL.search(text[:65536])
            ):
                raise ValueError("Access wall or generic error page")
            # Explicitly tagged adult sites often return HTTP 200 for an age wall.
            # A candidate requires a canonical or social metadata URL for this handle.
            if (rule.get("isNSFW") or rule.get("_profile_only")) and 200 <= code < 300:
                metadata = _ProfileMetadata()
                metadata.feed(text)
                if not metadata.matches(
                    rule["_username"], rule["url"].format(rule["_username"])
                ):
                    raise ValueError("Unverified public profile page")
            result = requests.Response()
            result.status_code = code
            result.url = url
            result.encoding = response.encoding or "utf-8"
            result._content = bytes(body)
            return result
    raise ValueError("Too many redirects")


def _worker_batch(username, sites, timeout, emit, client):
    """Supply bounded read-only transport to the actual pinned Sherlock detector."""
    import httpx
    import requests
    from sherlock_project import sherlock as upstream
    from sherlock_project.notify import QueryNotify
    from sherlock_project.result import QueryStatus

    original_init = upstream.SherlockFuturesSession.__init__
    rules, by_url = {}, {}
    for site in sites:
        rule = {**_RULES[site], "_username": username}
        probe = rule.get("urlProbe", rule["url"]).format(username)
        if site == "DEV Community":
            probe = probe.lower()
            rule["urlProbe"] = probe
        rules[site] = rule
        by_url[probe] = rule
    emit({"started": sites})

    def request(method, url, **kwargs):
        try:
            rule = by_url[url]
            if method.upper() not in ("GET", "HEAD"):
                raise ValueError("Unsupported request")
            # Inspect the bounded page body to distinguish a soft error or gate
            # from a profile. Upstream status and message rules evaluate it.
            return _read_public(client, "GET", url, rule, timeout)
        except (
            OSError,
            httpx.HTTPError,
            ValueError,
            LookupError,
            AssertionError,
        ) as exc:
            raise requests.exceptions.ConnectionError(
                "Unavailable public profile source"
            ) from exc

    sessions = []

    def session_with_transport(self, *args, session, **kwargs):
        session.request = request
        original_init(self, *args, session=session, **kwargs)
        sessions.append(self)

    # This worker is its own isolated process. There is no application-wide
    # patch and the upstream collector continues to own all detection rules.
    upstream.SherlockFuturesSession.__init__ = session_with_transport
    try:
        results = upstream.sherlock(username, rules, QueryNotify(), timeout=timeout)
    finally:
        upstream.SherlockFuturesSession.__init__ = original_init
        for session in sessions:
            session.close()
    for site, result in results.items():
        verdict, code = result["status"].status, result["http_status"]
        if verdict is QueryStatus.ILLEGAL:
            state = "invalid"
        elif code in (404, 410):
            state = "not_found"
        elif code == 200 and verdict is QueryStatus.CLAIMED:
            state = "possible"
        elif code == 200 and verdict is QueryStatus.AVAILABLE:
            state = "not_found"
        else:
            state = "unavailable"
        emit({"site": site, "status": state})


def _worker_scan(username, names, timeout, emit, client):
    for start in range(0, len(names), _BATCH):
        _worker_batch(username, names[start : start + _BATCH], timeout, emit, client)


async def lookup_username(username, *, max_sites=None, timeout=480.0):
    """Return an outcome for every selected catalogue site, including deadline gaps."""
    username = normalize_username(username)
    if not SITES:
        raise RuntimeError("Для Sherlock требуется пакет sherlock-project==0.16.2.")
    if max_sites is not None and (
        type(max_sites) is not int or not 1 <= max_sites <= len(SITES)
    ):
        raise ValueError("Недопустимое число площадок Sherlock.")
    if (
        not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ValueError("Недопустимый таймаут Sherlock.")
    selected = list(SITES)[:max_sites]
    rows, pending = {}, []
    for name in selected:
        url = profile_url(name, username)
        regex = _RULES[name].get("regexCheck")
        invalid = url is None or bool(regex and not re.search(regex, username))
        rows[name] = {
            "site": name,
            "url": url,
            "status": "invalid" if invalid else "not_checked",
        }
        if not invalid:
            pending.append(name)
    if not pending:
        return list(rows.values())
    env = {
        key: os.environ[key]
        for key in ("SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP", "TMPDIR")
        if key in os.environ
    }
    env.update(NETRC=os.devnull, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        "-B",
        str(Path(__file__).resolve()),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        env=env,
        **({"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}),
    )
    try:
        async with asyncio.timeout(min(480, timeout)):
            proc.stdin.write(
                json.dumps([username, pending, min(4, timeout)]).encode("ascii")
            )
            await proc.stdin.drain()
            proc.stdin.close()
            async for line in proc.stdout:
                event = json.loads(line)
                if "started" in event:
                    for name in event["started"]:
                        rows[name]["status"] = "unavailable"
                else:
                    name, state = event["site"], event["status"]
                    if name not in rows or state not in _STATES:
                        raise RuntimeError("Некорректный ответ Sherlock.")
                    rows[name]["status"] = state
            await proc.wait()
            if proc.returncode:
                raise RuntimeError("Sherlock не смог завершить проверку.")
    except TimeoutError:
        pass
    finally:
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            await proc.wait()
    return list(rows.values())


if __name__ == "__main__":
    import httpx

    handle, names, timeout = json.load(sys.stdin)
    with httpx.Client(
        verify=ssl.create_default_context(),
        trust_env=False,
        follow_redirects=False,
        limits=httpx.Limits(max_connections=_BATCH, max_keepalive_connections=0),
    ) as client:
        _worker_scan(
            handle,
            names,
            timeout,
            lambda event: print(json.dumps(event), flush=True),
            client,
        )
