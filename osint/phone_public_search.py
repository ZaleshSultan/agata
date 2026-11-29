"""Find pages publishing an explicitly requested phone number and verify the originals."""

import asyncio
import re
from functools import partial
from html import escape
from urllib.parse import urldefrag, urlencode, urlsplit

import httpx
import phonenumbers

from osint.limits import BudgetExceeded
from osint.phone_lookup import format_phone_details, phone_details
from osint.phone_organization_lookup import wikidata_organizations
from osint.phone_public_contact import inspect_phone_page_details
from telegram_agata.obscura import _download, _ReadError
from telegram_agata.phone_search_index import google_contact_query, search_phone_pages
from telegram_agata.search import _public_link

_POST_SITES = {
    "olx": (
        "OLX.kz",
        "olx.kz",
        r"/(?:d/)?(?:[a-z]{2}/)?[^/]+/[^/]*-ID[a-zA-Z0-9]+\.html/?",
    ),
    "vk": ("VK", "vk.com", r"/wall-?[0-9]+_[0-9]+/?"),
    "instagram": ("Instagram", "instagram.com", r"/(?:p|reel)/[A-Za-z0-9_-]+/?"),
}


def _post_url(site, url, *, allow_robots=False):
    if not _public_link(url):
        return False
    _, domain, pattern = _POST_SITES[site]
    parts = urlsplit(url)
    if parts.hostname not in {domain, f"www.{domain}", f"m.{domain}"}:
        return False
    if allow_robots and parts.path == "/robots.txt" and not parts.query:
        return True
    return re.fullmatch(pattern, parts.path) is not None


def _queries(details):
    number = phonenumbers.parse(details["e164"])
    national = phonenumbers.national_significant_number(number)
    formats = [details["national"], details["international"], details["e164"]]
    if (
        phonenumbers.region_code_for_number(number) == "KZ"
        and phonenumbers.number_type(number) == phonenumbers.PhoneNumberType.MOBILE
        and len(national) == 10
    ):
        area, local, pair1, pair2 = (
            national[:3],
            national[3:6],
            national[6:8],
            national[8:],
        )
        formats = [
            f"+7 {area} {local} {pair1} {pair2}",
            f"8 ({area}) {local}-{pair1}-{pair2}",
            details["e164"],
        ]
    return [f'"{form}"' for form in dict.fromkeys(formats)]


def _whatsapp_queries(details, formatted):
    digits = details["e164"][1:]
    return [
        f'"wa.me/{digits}" -site:wa.me -site:whatsapp.com',
        f"{formatted} WhatsApp",
        f'"{digits}" WhatsApp',
    ]


def _google_links(queries, whatsapp_query=None):
    alternatives = " OR ".join(queries)
    searches = [
        ("Точные варианты записи", alternatives),
        ("Страницы контактов", google_contact_query(queries)),
    ]
    if whatsapp_query:
        searches.append(("Опубликованные ссылки WhatsApp", whatsapp_query))
    return "\n".join(
        label + "\nhttps://www.google.com/search?" + urlencode({"q": query})
        for label, query in searches
    )


def _publication_url(url):
    if not _public_link(url):
        return False
    host = urlsplit(url).hostname.rstrip(".").lower()
    return not any(
        host == domain or host.endswith("." + domain)
        for domain in ("wa.me", "wa.link", "whatsapp.com", "whatsapp.net")
    )


async def _read_contact_page(url, e164, slots, *, site=None):
    allow_url = (
        partial(_post_url, site, allow_robots=True) if site else _publication_url
    )
    async with slots:
        try:
            async with asyncio.timeout(10):
                final, content_type, raw = await _download(url, allow_url=allow_url)
                media_type = content_type.partition(";")[0].strip().lower()
                if not allow_url(final) or (site and not _post_url(site, final)):
                    return None
                if media_type not in {
                    "text/html",
                    "application/xhtml+xml",
                    "text/plain",
                }:
                    return None
                html = httpx.Response(
                    200, headers={"content-type": content_type}, content=raw
                ).text
                if media_type == "text/plain":
                    html = escape(html)
                details = await asyncio.to_thread(
                    inspect_phone_page_details, html, e164
                )
                return final, details
        except (
            _ReadError,
            BudgetExceeded,
            OSError,
            httpx.HTTPError,
            ValueError,
            TimeoutError,
            RecursionError,
        ):
            return None


async def _find_public_pages(e164, batches, whatsapp):
    attempted = set()
    candidates = {}
    checked = {}
    read_count = 0
    providers = []
    available = False
    incomplete = False
    slots = asyncio.Semaphore(3)
    previous = ""
    for queries, total_limit in zip(batches, (6, 10)):
        provider, urls, ok = await search_phone_pages(queries, after_index=previous)
        previous = provider
        for name in provider.split(", "):
            if name not in providers:
                providers.append(name)
        available |= ok
        incomplete |= not ok
        candidates.update(
            dict.fromkeys(urldefrag(url).url for url in urls if _publication_url(url))
        )
        selected = [
            url for url in candidates if url not in attempted and url not in checked
        ][: total_limit - len(attempted)]
        attempted.update(selected)
        results = await asyncio.gather(
            *(_read_contact_page(url, e164, slots) for url in selected)
        )
        checked.update(row for row in results if row is not None)
        read_count += sum(row is not None for row in results)
        if not ok or (whatsapp and any(kind for _, _, kind in checked.values())):
            break
    engines = ", ".join(providers)
    if not available:
        summary = f"Поиск ({engines}) сейчас недоступен."
    elif not attempted:
        summary = (
            f"Поиск ({engines}) не вернул подходящих ссылок на страницы источников."
        )
    else:
        summary = (
            f"Поиск ({engines}). Прочитано страниц: {read_count} из {len(attempted)}."
        )
        if not checked:
            summary += " Прочитать первоисточники не удалось."
    remaining = len(candidates.keys() - attempted - checked.keys())
    if remaining:
        summary += f" Осталось непроверенных ссылок: {remaining}."
    if available and incomplete:
        summary += " Для части запросов поиск был недоступен."
    return checked, summary


async def _site_publications(site, queries, e164, slots):
    name, domain, _ = _POST_SITES[site]
    prefix = f"site:{domain} "
    exact = f'"{e164}"'
    alternatives = [q for q in queries if q != exact]
    searches = [prefix + exact]
    if alternatives:
        searches.append(prefix + "(" + " OR ".join(alternatives) + ")")
    is_post = partial(_post_url, site)
    engine, urls, available = await search_phone_pages(
        searches, publication_url=is_post
    )
    posts = list(dict.fromkeys(urldefrag(url).url for url in urls if is_post(url)))
    candidates = posts[:3]
    results = await asyncio.gather(
        *(_read_contact_page(url, e164, slots, site=site) for url in candidates)
    )
    verified = list(dict.fromkeys(row[0] for row in results if row and row[1][0]))
    read = sum(row is not None for row in results)
    if not available:
        status = "поиск недоступен."
    elif not posts:
        status = "поиск не вернул ссылок на публикации."
    else:
        status = f"прочитано {read} из {len(candidates)} выбранных страниц."
        if verified:
            status += "\nТочный номер найден на странице\n" + "\n".join(verified)
        elif read:
            status += " На прочитанных страницах точный номер не найден."
        if len(posts) > len(candidates):
            status += f" Ещё ссылок в выдаче: {len(posts) - len(candidates)}."
    google = "https://www.google.com/search?" + urlencode(
        {"q": prefix + "(" + " OR ".join(queries) + ")"}
    )
    return f"{name} ({engine}) — {status}", f"{name}\n{google}"


async def public_phone_report(
    target: str, *, whatsapp=False, publications=False
) -> str:
    try:
        details = phone_details(target)
    except ValueError as exc:
        return str(exc)
    local = format_phone_details(details)
    e164 = details["e164"]
    if not phonenumbers.is_valid_number(phonenumbers.parse(e164)):
        return (
            local
            + "\nДля поиска публикаций нужен полный номер, соответствующий плану нумерации."
        )

    queries = _queries(details)
    if publications:
        sites = [s for s in _POST_SITES if publications is True or s in publications]
        slots = asyncio.Semaphore(3)
        reports = await asyncio.gather(
            *(_site_publications(s, queries, e164, slots) for s in sites)
        )
        return "\n\n".join(
            [
                f"Поиск номера {details['international']} в объявлениях и постах",
                *(status for status, _ in reports),
                "Поиск видит публичные упоминания. По объявлению или посту нельзя подтвердить привязку номера к аккаунту.",
                "Ссылки для ручного поиска в Google\n"
                + "\n".join(link for _, link in reports),
            ]
        )
    wa_queries = _whatsapp_queries(details, queries[0])
    # Some indexes accept only two spellings per batch. Always send E.164 on its own.
    exact_queries = list(dict.fromkeys([f'"{e164}"', *queries]))
    national_digits = "".join(c for c in details["national"] if c.isdecimal())
    if whatsapp:
        batches = [wa_queries, exact_queries]
    else:
        follow_up = [f'"{national_digits}"', *exact_queries[2:], *wa_queries[:2]]
        batches = [exact_queries, list(dict.fromkeys(follow_up))[:3]]
    (checked, summary), organizations = await asyncio.gather(
        _find_public_pages(e164, batches, whatsapp), wikidata_organizations(e164)
    )
    parts = [f"Поиск контактов по номеру {details['international']}"]
    wa_pages = {
        url: (labels, kind) for url, (_, labels, kind) in checked.items() if kind
    }
    if wa_pages:
        for kind, heading in (
            ("link", "Где опубликована ссылка WhatsApp на этот номер"),
            ("label", "Где номер подписан как контакт WhatsApp"),
        ):
            entries = [
                "\n".join([*labels[:5], url])
                for url, (labels, found) in wa_pages.items()
                if found == kind
            ]
            if entries:
                parts.append(heading + "\n" + "\n\n".join(entries))
    elif whatsapp:
        parts.append(
            "Публичный контакт WhatsApp для этого номера подтвердить не удалось."
        )
    matches = [
        (url, labels)
        for url, (match, labels, published) in checked.items()
        if match and not published
    ]
    if matches:
        named = [(url, labels) for url, labels in matches if labels]
        if named:
            parts.append("Как подписан номер на сайтах")
            for url, labels in named:
                parts.append("\n".join([*labels[:5], url]))
        unsigned = [url for url, labels in matches if not labels]
        if unsigned:
            parts.append("Упоминания с точным номером\n" + "\n".join(unsigned))
    elif checked and not wa_pages:
        parts.append("На прочитанных страницах точный номер не найден.")
    if organizations:
        parts.append(
            "Карточки организаций с этим номером в Wikidata\n"
            + "\n".join(f"{name}\n{url}" for name, url in organizations)
        )
    elif organizations is None:
        summary += " Справочник Wikidata недоступен."
    else:
        summary += " В Wikidata совпадений по организациям нет."
    if not whatsapp:
        if organizations or any(labels for _, labels, _ in checked.values()):
            parts.append(
                "Так подписан контакт в источнике. Регистрацию SIM подтверждает оператор."
            )
        else:
            parts.append(
                "В этой проверке не удалось подтвердить ФИО или название организации для номера."
            )
    parts.extend(
        [
            summary,
            local,
            "Ссылки для ручного поиска в Google\n"
            + _google_links(queries, wa_queries[0] if whatsapp else None),
        ]
    )
    return "\n\n".join(parts)
