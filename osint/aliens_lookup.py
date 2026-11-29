"""Use Aliens Eye's bundled public API rules for three complementary profile sources."""

import asyncio
import json
import re
from functools import lru_cache
from importlib.resources import files

import httpx

if __package__:
    from .sherlock_lookup import normalize_username
else:  # The standalone Debian service places both adapters in its import root.
    from sherlock_lookup import normalize_username

_SITES = {"gitlab": "GitLab", "chess": "Chess.com", "bluesky": "Bluesky"}
SITES = {
    "GitLab": "https://gitlab.com/{}",
    "Chess.com": "https://www.chess.com/member/{}",
    "Bluesky": "https://bsky.app/profile/{}.bsky.social",
}


def profile_url(site, username):
    template = SITES.get(site)
    if template is None:
        return None
    try:
        return template.format(normalize_username(username))
    except ValueError:
        return None


@lru_cache(maxsize=1)
def _site_rules():
    try:
        resource = files("aliens_eye").joinpath("data", "extended_sites.json")
        catalog = json.loads(resource.read_text("utf-8"))["sites"]
        if any(catalog[site]["url"] != SITES[label] for site, label in _SITES.items()):
            raise ValueError("Unexpected Aliens Eye site catalog")
        return {
            site: (catalog[site]["url"], catalog[site]["probe_url"]) for site in _SITES
        }
    except (ImportError, OSError, KeyError, ValueError) as exc:
        raise RuntimeError(
            "Для Aliens Eye требуется пакет aliens-eye==2.12.0."
        ) from exc


def _status(site, username, code, data):
    try:
        from aliens_eye.core.site_rules import json_profile
    except ImportError as exc:
        raise RuntimeError(
            "Для Aliens Eye требуется пакет aliens-eye==2.12.0."
        ) from exc

    if code in (404, 410):
        return "not_found"
    if (
        site == "bluesky"
        and code == 400
        and isinstance(data, dict)
        and data.get("message") == "Profile not found"
    ):
        return "not_found"
    if code != 200:
        return "unavailable"
    if site == "gitlab" and data == []:
        return "not_found"
    field = "handle" if site == "bluesky" else "username"
    handle = username + ".bsky.social" if site == "bluesky" else username
    records = data if site == "gitlab" and isinstance(data, list) else [data]
    # Pass only account handles to Aliens Eye's identity check. Other metadata
    # from public API responses is irrelevant to a username lookup.
    handles = [
        {field: row[field]}
        for row in records
        if isinstance(row, dict)
        and isinstance(row.get(field), str)
        and row[field].casefold() == handle.casefold()
    ]
    return (
        "possible" if json_profile(json.dumps(handles), handle, "") else "unavailable"
    )


async def _check(client, site, username, template, probe):
    url = template.format(username)
    row = {"site": _SITES[site], "url": url, "status": "unavailable"}
    if site == "bluesky" and not re.fullmatch(
        r"[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?", username
    ):
        row["status"] = "invalid"
        return row
    probe_name = username.lower() if site in ("chess", "bluesky") else username
    try:
        async with (
            asyncio.timeout(10),
            client.stream("GET", probe.format(probe_name)) as response,
        ):
            if "json" not in response.headers.get("content-type", "").lower():
                return row
            if (
                response.headers.get("content-encoding", "identity").lower()
                != "identity"
            ):
                return row
            data = bytearray()
            async for part in response.aiter_raw():
                if len(data) + len(part) > 256_000:
                    return row
                data.extend(part)
            row["status"] = _status(
                site, username, response.status_code, json.loads(data)
            )
    except (httpx.HTTPError, TimeoutError, ValueError, RecursionError):
        pass
    return row


async def lookup_alias(username):
    username = normalize_username(username)
    rules = _site_rules()
    headers = {
        "User-Agent": "AgataOSINT/1.0",
        "Accept": "application/json",
        "Accept-Encoding": "identity",
    }
    async with httpx.AsyncClient(
        timeout=6, trust_env=False, follow_redirects=False, headers=headers
    ) as client:
        return await asyncio.gather(
            *(_check(client, site, username, *rules[site]) for site in _SITES)
        )
