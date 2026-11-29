"""Cite exact references to requested profiles in an owner's public project READMEs."""

import asyncio
import json
import re
from urllib.parse import quote, urlsplit

from osint.profile_catalog import profile_key
from osint.profile_sources import get_public, normalize_profile_url

_MAX_REPOS = 12
_URL = re.compile(r"""https?://[^\s\x00-\x1f<>"'`\[\]{}()]+""", re.IGNORECASE)
_STEAM_SETTING = re.compile(
    r"""\bSTEAM_VANITY\s*=\s*["']?([\w-]+)(?=["'`\s]|$)""", re.ASCII
)


def readme_mentions(text, source, candidates):
    found = {}
    for number, line in enumerate(text.splitlines(), 1):
        matches = [(url.rstrip(".,;!"), "readme_mention") for url in _URL.findall(line)]
        for handle in _STEAM_SETTING.findall(line):
            matches.append(
                (f"https://steamcommunity.com/id/{handle}/", "config_example")
            )
        for raw, kind in matches:
            try:
                url = candidates.get(profile_key(normalize_profile_url(raw)))
            except ValueError:
                continue
            if url:
                found.setdefault(
                    (url, kind),
                    {"url": url, "kind": kind, "source_url": f"{source}#L{number}"},
                )
    return list(found.values())


async def public_readme_mentions(
    reference: dict, urls: list[str]
) -> tuple[list[dict], str]:
    owner = urlsplit(reference["url"]).path.strip("/")
    endpoint = (
        f"https://api.github.com/users/{owner}/repos?type=owner&sort=pushed&per_page=40"
    )
    code, body = await asyncio.to_thread(get_public, endpoint, max_bytes=512_000)
    try:
        repos = json.loads(body) if code == 200 else None
    except (ValueError, RecursionError):
        repos = None
    if not isinstance(repos, list):
        return [], "GitHub не выдал список публичных проектов для проверки README."
    candidates = {profile_key(url): url for url in urls}
    selected = []
    for repo in repos:
        if (
            not isinstance(repo, dict)
            or repo.get("fork")
            or repo.get("private") is not False
        ):
            continue
        if (
            str((repo.get("owner") or {}).get("login", "")).casefold()
            != owner.casefold()
        ):
            continue
        name, branch = repo.get("name"), repo.get("default_branch")
        if (
            not isinstance(name, str)
            or not re.fullmatch(r"[\w.-]{1,100}", name, re.ASCII)
            or name in {".", ".."}
            or not isinstance(branch, str)
            or not branch
            or name.casefold() == owner.casefold()
        ):
            continue
        selected.append((name, quote(branch, safe="")))
        if len(selected) == _MAX_REPOS:
            break
    # Read only root README.md files in the reference owner's own projects.
    gate = asyncio.Semaphore(3)

    async def read(name, branch):
        path = f"{owner}/{name}/{branch}/README.md"
        async with gate:
            status, data = await asyncio.to_thread(
                get_public,
                "https://raw.githubusercontent.com/" + path,
                max_bytes=160_000,
                accept="text/plain",
            )
        if status != 200:
            return [], False
        source = f"https://github.com/{owner}/{name}/blob/{branch}/README.md"
        return readme_mentions(
            data.decode("utf-8", "replace"), source, candidates
        ), True

    results = await asyncio.gather(*(read(name, branch) for name, branch in selected))
    mentions = [item for rows, _ in results for item in rows]
    return (
        mentions,
        f"Прочитано README.md публичных проектов GitHub: {sum(ok for _, ok in results)} из {len(selected)} выбранных.",
    )
