"""Look up one public post, news topic or daily earthquake feed.

The upstream APIs are FxTwitter (the single-post backend documented by
x-tweet-fetcher), GDELT DOC, BBC News RSS and the USGS GeoJSON Summary Feed.
Only the fixed service endpoints below receive requests.
"""

from __future__ import annotations

import asyncio
import html
import json
import re
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from urllib.parse import urlsplit

import httpx

if __package__:
    from .source_targets import QUAKES_URL, news_target, normalize_topic
else:
    from source_targets import QUAKES_URL, news_target, normalize_topic

_POST = re.compile(
    r"https://(?:www\.)?(?:x\.com|twitter\.com)(?::443)?/"
    r"([a-z0-9_]{1,15})/status/([1-9][0-9]{0,19})/?",
    re.ASCII | re.IGNORECASE,
)
_BBC = "https://feeds.bbci.co.uk/news/world/rss.xml"
_MAX_BYTES = 384_000
_MAX_ROWS = 5


def normalize_post(target: str) -> str:
    url, separator, query = target.partition("?")
    match = _POST.fullmatch(url)
    tracking = re.fullmatch(
        r"(?:s=[0-9]{1,4}(?:&t=[A-Za-z0-9_-]{1,100})?|t=[A-Za-z0-9_-]{1,100}(?:&s=[0-9]{1,4})?)",
        query,
    )
    if not match or (separator and not tracking):
        raise ValueError("Нужна ссылка вида https://x.com/имя/status/номер.")
    return f"https://x.com/{match[1].lower()}/status/{match[2]}"


class _SourceError(ValueError):
    """The provider did not return usable data."""


async def _get(url, provider, *, allow_missing=False):
    try:
        async with (
            asyncio.timeout(9),
            httpx.AsyncClient(
                timeout=6,
                trust_env=False,
                follow_redirects=False,
                headers={
                    "Accept-Encoding": "identity",
                    "User-Agent": "Agata-OSINT/1.0",
                },
            ) as client,
            client.stream("GET", url) as response,
        ):
            if response.status_code == 404 and allow_missing:
                return None
            if response.status_code != 200:
                raise _SourceError(f"{provider} вернул HTTP {response.status_code}.")
            if (
                response.headers.get("content-encoding", "identity").lower()
                != "identity"
            ):
                raise _SourceError(f"{provider} вернул неподдерживаемое сжатие.")
            body = bytearray()
            async for chunk in response.aiter_raw(16384):
                if len(body) + len(chunk) > _MAX_BYTES:
                    raise _SourceError(f"Ответ {provider} превысил лимит размера.")
                body.extend(chunk)
            return bytes(body)
    except (httpx.HTTPError, TimeoutError) as exc:
        raise _SourceError(f"Не удалось получить ответ от {provider}.") from exc


def _json_object(body, provider):
    try:
        payload = json.loads(body)
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise _SourceError(f"{provider} вернул неподдерживаемый формат.") from exc
    if not isinstance(payload, dict):
        raise _SourceError(f"{provider} вернул неподдерживаемый формат.")
    return payload


def _text(value, limit):
    return (
        " ".join(html.unescape(value).split())[:limit] if isinstance(value, str) else ""
    )


async def read_post(permalink: str) -> list[dict]:
    canonical = normalize_post(permalink)
    _, author, _, ident = urlsplit(canonical).path.split("/")
    api = f"https://api.fxtwitter.com/{author}/status/{ident}"
    body = await _get(api, "FxTwitter", allow_missing=True)
    if body is None:
        return []
    payload = _json_object(body, "FxTwitter")
    if payload.get("code") == 404:
        return []
    tweet = payload.get("tweet")
    if payload.get("code") != 200 or not isinstance(tweet, dict):
        raise _SourceError("FxTwitter не подтвердил доступность публикации.")
    owner = tweet.get("author")
    supplied = tweet.get("url")
    source = _POST.fullmatch(supplied) if isinstance(supplied, str) else None
    if (
        not isinstance(owner, dict)
        or not isinstance(owner.get("screen_name"), str)
        or owner["screen_name"].lower() != author
        or str(tweet.get("id")) != ident
        or not source
        or normalize_post(supplied) != canonical
    ):
        raise _SourceError("Сведения FxTwitter не совпадают с запрошенной публикацией.")
    text = tweet.get("text")
    if not isinstance(text, str):
        raise _SourceError("FxTwitter не вернул текстовое поле публикации.")
    data = {
        "url": canonical,
        "text": text[:8000],
        "author": author,
        "id": ident,
        "retrieved_via": api,
    }
    published = tweet.get("created_at")
    if isinstance(published, str):
        data["published_at"] = published[:100]
    excerpt = _text(text, 420) or "Публикация без текста."
    return [{"claim": f"@{author} — {excerpt}", "source": canonical, "data": data}]


def public_article_link(value) -> bool:
    if (
        not isinstance(value, str)
        or len(value) > 2048
        or re.search(r"[\s\\<>\x00-\x1f\x7f]", value)
    ):
        return False
    try:
        parts = urlsplit(value)
        host = parts.hostname or ""
        return (
            parts.scheme in {"http", "https"}
            and parts.username is None
            and parts.password is None
            and parts.port in (None, 80, 443)
            and re.fullmatch(
                r"(?=.{3,253}$)(?:[a-z0-9-]+\.)+[a-z]{2,63}", host, re.IGNORECASE
            )
            is not None
            and not host.endswith(
                (".localhost", ".internal", ".local", ".lan", ".onion", ".test")
            )
        )
    except ValueError:
        return False


def _news_row(title, source, seen, provider):
    return {
        "claim": f"{title} ({provider})",
        "source": source,
        "data": {"title": title, "seen_at": seen, "provider": provider},
    }


async def _bbc_news(topic):
    body = await _get(_BBC, "BBC News")
    if b"<!DOCTYPE" in body.upper() or b"<!ENTITY" in body.upper():
        raise _SourceError("BBC News вернул неподдерживаемый RSS.")
    try:
        channel = ET.fromstring(body).find("channel")
    except ET.ParseError as exc:
        raise _SourceError("BBC News вернул неподдерживаемый RSS.") from exc
    if channel is None:
        raise _SourceError("BBC News не вернул канал новостей.")
    words = topic.casefold().split()
    results = []
    for item in channel.findall("item"):
        title = _text(item.findtext("title"), 320)
        source = item.findtext("link") or ""
        article = f"{title} {_text(item.findtext('description'), 900)}".casefold()
        if (
            not title
            or not public_article_link(source)
            or urlsplit(source).hostname not in {"www.bbc.com", "www.bbc.co.uk"}
            or not all(word in article for word in words)
        ):
            continue
        results.append(
            _news_row(
                title, source, _text(item.findtext("pubDate"), 50), "BBC World RSS"
            )
        )
        if len(results) == _MAX_ROWS:
            break
    return results


async def search_news(query: str) -> list[dict]:
    topic = normalize_topic(query)
    try:
        body = await _get(news_target(topic), "GDELT")
        articles = _json_object(body, "GDELT").get("articles")
        if not isinstance(articles, list):
            raise _SourceError("GDELT не вернул список статей.")
        results = []
        seen = set()
        for article in articles[:_MAX_ROWS]:
            if not isinstance(article, dict):
                continue
            source = article.get("url")
            title = _text(article.get("title"), 320)
            if title and public_article_link(source) and source not in seen:
                results.append(
                    _news_row(
                        title, source, _text(article.get("seendate"), 50), "GDELT"
                    )
                )
                seen.add(source)
        if articles and not results:
            raise _SourceError("GDELT не вернул проверяемых ссылок на статьи.")
        return results
    except _SourceError as exc:
        try:
            alternatives = await _bbc_news(topic)
        except _SourceError as backup:
            raise _SourceError(f"{exc} {backup}") from backup
        if not alternatives:
            raise _SourceError(
                f"{exc} В текущей ленте BBC World совпадений нет."
            ) from exc
        for record in alternatives:
            record["claim"] += " — GDELT недоступен."
            record["data"]["fallback_for"] = "GDELT"
        return alternatives


async def recent_quakes() -> list[dict]:
    body = await _get(QUAKES_URL, "USGS")
    payload = _json_object(body, "USGS")
    features = payload.get("features")
    if payload.get("type") != "FeatureCollection" or not isinstance(features, list):
        raise _SourceError("USGS не вернул ожидаемую ленту событий.")
    results = []
    for feature in features:
        if not isinstance(feature, dict):
            continue
        values = feature.get("properties")
        if not isinstance(values, dict):
            continue
        source = values.get("url")
        place = _text(values.get("place"), 200)
        mag, when = values.get("mag"), values.get("time")
        if (
            not isinstance(source, str)
            or not re.fullmatch(
                r"https://earthquake\.usgs\.gov/earthquakes/eventpage/[a-zA-Z0-9_-]+(?:/overview)?",
                source,
            )
            or not place
            or type(mag) not in {float, int}
            or not 4.5 <= mag <= 12
            or type(when) is not int
            or not 0 < when < 32503680000000
        ):
            continue
        iso = datetime.fromtimestamp(when / 1000, UTC).strftime("%Y-%m-%d %H:%M UTC")
        results.append(
            {
                "claim": f"M{mag:g} — {place}, {iso}",
                "source": source,
                "data": {
                    "magnitude": mag,
                    "place": place,
                    "time_ms": when,
                    "retrieved_via": QUAKES_URL,
                },
            }
        )
    if features and not results:
        raise _SourceError("USGS не вернул проверяемых событий.")
    results.sort(key=lambda row: row["data"]["time_ms"], reverse=True)
    return results[:_MAX_ROWS]


async def lookup_source(kind: str, target: str = "") -> list[dict]:
    if kind == "x_post":
        return await read_post(target)
    if kind == "news":
        return await search_news(target)
    if kind == "quakes" and not target:
        return await recent_quakes()
    raise ValueError("Неизвестный источник или лишний аргумент.")


# The catalog links to upstream documentation. It never installs or runs entries.
_CATALOG = (
    (
        "Sherlock",
        "Проекты",
        "Поиск открытых профилей по точному нику.",
        "https://github.com/sherlock-project/sherlock",
    ),
    (
        "Aliens Eye",
        "Проекты",
        "Проверка ника на GitLab, Chess.com и Bluesky.",
        "https://github.com/arxhr007/Aliens_eye",
    ),
    (
        "PhoneNumber-OSINT",
        "Проекты",
        "Команда /osint phone проверяет телефонный номер по локальному справочнику phonenumbers. "
        "Показывает страну, тип номера и доступные сведения об операторе и регионе. "
        "Для поиска опубликованных контактов и запросов Google в Агате есть отдельная команда /osint phoneweb.",
        "https://github.com/spider863644/PhoneNumber-OSINT",
    ),
    (
        "SearchPhone",
        "Проекты",
        "Поиск точных вариантов телефонного номера в Google через SerpAPI. "
        "В Агате /osint phoneweb проверяет найденные страницы.",
        "https://github.com/HackUnderway/SearchPhone/blob/main/search_phone.py",
    ),
    (
        "webspectre",
        "Проекты",
        "Чтение ссылок на публичных страницах. Агата сверяет опубликованный контакт WhatsApp "
        "по точному номеру через /osint whatsapp.",
        "https://github.com/HackUnderway/webspectre/blob/main/webspectre_scanner/scanner.py",
    ),
    (
        "Gokboru Intel",
        "Проекты",
        "Поиск по телефону организаций в Wikidata. В карточке проверяется свойство P1329.",
        "https://github.com/AzizKpln/Gokboru_Intel/blob/master/src/moriarty/providers/wikidata_business.py",
    ),
    (
        "x-tweet-fetcher",
        "Проекты",
        "Чтение отдельной публичной публикации X через FxTwitter.",
        "https://github.com/ythx-101/x-tweet-fetcher",
    ),
    (
        "OpenOSINT",
        "Проекты",
        "Методы работы с DNS, RDAP и географией новостных упоминаний GDELT.",
        "https://github.com/OpenOSINT/OpenOSINT",
    ),
    (
        "Crucix",
        "Проекты",
        "Источники новостей, экономических показателей и наблюдений за средой.",
        "https://github.com/calesthio/Crucix",
    ),
    (
        "World Monitor",
        "Проекты",
        "Справочник новостных и природных источников глобальной карты.",
        "https://github.com/koala73/worldmonitor",
    ),
    (
        "Third Eye",
        "Проекты",
        "Описание источников природных событий, включая землетрясения USGS.",
        "https://github.com/eli-labz/Third-Eye",
    ),
    (
        "OSINT-BIBLE",
        "Справочники",
        "Раздел о проверке открытого контента и происхождения материала.",
        "https://github.com/frangelbarrera/OSINT-BIBLE#20-content-verification",
    ),
    (
        "Awesome AI OSINT",
        "Справочники",
        "Статьи и видео по оценке ИИ в исследованиях открытых источников.",
        "https://github.com/ubikron/Awesome-AI-OSINT#articles-and-videos",
    ),
    (
        "Awesome OSINT List",
        "Справочники",
        "Справочный раздел проверки общедоступных видеоматериалов.",
        "https://github.com/Astrosp/Awesome-OSINT-List#video-osint--verification",
    ),
    (
        "GDELT DOC",
        "Источники",
        "Документация поиска публикаций СМИ по теме.",
        "https://blog.gdeltproject.org/gdelt-doc-2-0-api-debuts/",
    ),
    (
        "BBC World",
        "Источники",
        "Свежие мировые новости редакции BBC, RSS.",
        "https://feeds.bbci.co.uk/news/world/rss.xml",
    ),
    (
        "USGS",
        "Источники",
        "Официальные сводки землетрясений в GeoJSON.",
        "https://earthquake.usgs.gov/earthquakes/feed/v1.0/geojson.php",
    ),
    (
        "Публичная проверка сайта",
        "Источники",
        "Команда /osint site домен. DNS NS, TLS и заголовки одного ответа HTTPS. Функции опубликованы в Web-Check.",
        "https://github.com/lissy93/web-check/blob/master/api/headers.js",
    ),
    (
        "Wayback Machine",
        "Источники",
        "Команда /osint archive HTTPS-ссылка. Сохранённая копия конкретной страницы через Availability API или CDX.",
        "https://archive.org/help/wayback_api.php",
    ),
    (
        "Telegram Post Widget",
        "Источники",
        "Команда /osint telegram HTTPS-ссылка. Текст одной указанной публикации из открытого канала.",
        "https://core.telegram.org/widgets/post",
    ),
    (
        "World Bank Open Data",
        "Источники",
        "Команда /osint worldbank KAZ SP.POP.TOTL. Публичные статистические показатели по коду страны и индикатору.",
        "https://datahelpdesk.worldbank.org/knowledgebase/articles/889392-about-the-indicators-api-documentation",
    ),
)


def source_catalog(query: str = "") -> list[dict]:
    words = query.casefold().split()
    return [
        {"name": name, "category": category, "description": desc, "url": url}
        for name, category, desc, url in _CATALOG
        if all(word in f"{name} {category} {desc} {url}".casefold() for word in words)
    ]


def catalog_text(query: str = "") -> str:
    entries = source_catalog(query)
    if not entries:
        return "В каталоге OSINT нет совпадений."
    lines = []
    category = ""
    for item in entries:
        if item["category"] != category:
            category = item["category"]
            lines.append(category)
        lines.append(f"{item['name']} — {item['description']}\n{item['url']}")
    return "\n\n".join(lines)
