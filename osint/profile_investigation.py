"""Compare a reference GitHub account to public candidates and return a portable graph."""

import asyncio
import re
from datetime import UTC, datetime
from urllib.parse import urlsplit

import config
from osint import sherlock_lookup
from osint.profile_catalog import match_sherlock_profile, profile_key
from osint.profile_comparison import (
    compare_profiles,
    format_profile_comparison,
    render_profile_graph,
)
from osint.profile_readmes import public_readme_mentions
from osint.profile_sources import (
    normalize_profile_url,
    profile_urls_for_handle,
    public_profile,
)

MAX_HANDLES = 4
MAX_URLS = 1700
_DISCOVERY_SECONDS = 245
_PROFILE_SECONDS = 60
_PARALLEL_PROFILES = 16


def _reference(raw):
    raw = raw.strip() if isinstance(raw, str) else ""
    if re.fullmatch(r"@?[A-Za-z0-9][A-Za-z0-9-]{0,38}", raw):
        raw = "https://github.com/" + raw.lstrip("@")
    try:
        canonical = normalize_profile_url(raw)
        if urlsplit(canonical).hostname == "github.com":
            return canonical
    except ValueError:
        pass
    raise ValueError("Укажи исходный профиль GitHub как логин или ссылку на аккаунт.")


def _unsupported(raw):
    # Unsupported URLs are never requested. Do not copy credentials or query strings into reports.
    try:
        bits = urlsplit(raw)
        if (
            bits.scheme == "https"
            and bits.hostname
            and not bits.username
            and not bits.password
        ):
            return (bits.hostname + bits.path)[:200]
    except ValueError:
        pass
    return "некорректный адрес"


async def investigate_profiles(
    reference: str, urls: list[str], *, handles: list[str] | None = None
) -> dict:
    if not config.OSINT_ENABLED:
        raise ValueError("Модуль OSINT выключен в настройках Агаты.")
    anchor = _reference(reference)
    if (
        not isinstance(urls, list)
        or len(urls) > MAX_URLS
        or not all(isinstance(u, str) for u in urls)
    ):
        raise ValueError(f"За одно сравнение можно указать до {MAX_URLS} ссылок.")
    handles = [] if handles is None else handles
    if not isinstance(handles, list) or len(handles) > MAX_HANDLES:
        raise ValueError(f"За одно сравнение можно указать до {MAX_HANDLES} ников.")
    handles = list(
        dict.fromkeys(sherlock_lookup.normalize_username(handle) for handle in handles)
    )
    if not (urls or handles):
        raise ValueError("Добавь хотя бы один ник или ссылку на профиль для сравнения.")
    checked_at = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    targets, skipped = {}, []

    def include(url):
        try:
            canonical = normalize_profile_url(url)
        except ValueError:
            skipped.append(_unsupported(url))
            return
        key = profile_key(canonical)
        if key != profile_key(anchor):
            targets.setdefault(key, canonical)

    for url in urls:
        include(url)
    if not (targets or skipped or handles):
        raise ValueError(
            "Исходный GitHub совпадает со всеми указанными профилями. Добавь другой адрес."
        )

    # The platform-specific readers also cover paginated or JS-heavy profiles
    # that the standard Sherlock check can miss.
    for handle in handles:
        try:
            adapter_urls = profile_urls_for_handle(handle)
        except ValueError:
            adapter_urls = []
        for url in adapter_urls:
            include(url)
    ref, scan_coverage = await asyncio.gather(_read_profile(anchor), _discover(handles))
    for scan in scan_coverage:
        for row in scan["rows"]:
            if row["status"] == "possible" and row["url"]:
                include(row["url"])
    coverage, records = await asyncio.gather(
        _read_reference_projects(ref, list(targets.values())),
        _read_candidates(list(targets.values())),
    )
    comparison = compare_profiles(ref, records)
    notes = [f"Проверка начата {checked_at}."]
    for scan in scan_coverage:
        if scan.get("error"):
            notes.append(f"Sherlock для @{scan['handle']}: {scan['error']}")
    if coverage:
        notes.append(coverage)
    if skipped:
        notes.append(
            "Адреса вне поддерживаемых маршрутов профиля: "
            + ", ".join(dict.fromkeys(skipped))
            + "."
        )
    comparison.update(
        checked_at=checked_at,
        skipped=skipped,
        coverage=coverage,
        scan_coverage=scan_coverage,
        run_notes=notes,
    )
    return {
        "summary": format_profile_comparison(comparison),
        "graph_html": render_profile_graph(comparison),
        "comparison": comparison,
    }


async def _discover(handles):
    async def scan(handle):
        try:
            rows = await sherlock_lookup.lookup_username(
                handle, timeout=_DISCOVERY_SECONDS
            )
            return {"handle": handle, "rows": rows}
        except (OSError, RuntimeError):
            rows = [
                {
                    "site": site,
                    "status": "not_checked",
                    "url": sherlock_lookup.profile_url(site, handle),
                }
                for site in sherlock_lookup.SITES
            ]
            return {
                "handle": handle,
                "rows": rows,
                "error": "поиск по каталогу не завершился.",
            }

    return await asyncio.gather(*(scan(handle) for handle in handles))


def _unavailable(url, reason):
    match = match_sherlock_profile(url)
    return {
        "url": url,
        "platform": match[0] if match else urlsplit(url).hostname,
        "handle": match[2] if match else "",
        "status": "unavailable",
        "limitations": [reason],
    }


async def _read_profile(url):
    try:
        return await asyncio.to_thread(public_profile, url)
    except (OSError, AttributeError, KeyError, TypeError, ValueError, RecursionError):
        return _unavailable(
            url, "Площадка вернула данные в неожиданном формате или недоступна."
        )


async def _read_candidates(urls):
    # Leave unprocessed pages in the report as unavailable if the chat deadline
    # expires rather than dropping them or queuing the whole catalogue in threads.
    ordered = list(enumerate(urls))
    pending = iter(ordered)
    records = {}

    async def worker():
        for index, url in pending:
            records[index] = await _read_profile(url)

    try:
        async with asyncio.timeout(_PROFILE_SECONDS):
            await asyncio.gather(
                *(worker() for _ in range(min(len(ordered), _PARALLEL_PROFILES)))
            )
    except TimeoutError:
        pass
    return [
        records[index]
        if index in records
        else _unavailable(url, "Истёк срок чтения публичных профилей.")
        for index, url in ordered
    ]


async def _read_reference_projects(reference, urls):
    if not urls or reference["status"] != "ok":
        return ""
    try:
        async with asyncio.timeout(_PROFILE_SECONDS):
            reference["profile_mentions"], coverage = await public_readme_mentions(
                reference, urls
            )
        return coverage
    except (OSError, TimeoutError, ValueError):
        return "Чтение README.md публичных проектов GitHub не завершилось."
