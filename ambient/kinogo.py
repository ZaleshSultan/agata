"""Resolve a title through Kinogo's published search form in the guarded player tab."""

import asyncio
import re
import time
import unicodedata
from urllib.parse import urlsplit, urlunsplit

from playwright.async_api import Error as PlaywrightError

HOME = "https://user.kinogo.mu/"
_FORM_WAIT = 5.0


class KinogoSearchError(ValueError):
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def _catalog_url(url):
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    return parts.scheme == "https" and parts.netloc.lower() == "user.kinogo.mu"


def _card_url(url):
    if not _catalog_url(url):
        return None
    parts = urlsplit(url)
    if parts.query or not re.search(
        r"(?:/[^/]+\.html?$|/(?:films?|movies?|serials?|series|multfilmy)/[^/]+/?$)",
        parts.path,
        re.IGNORECASE,
    ):
        return None
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def _words(value):
    text = unicodedata.normalize("NFKC", value).casefold().replace("ё", "е")
    return " ".join(re.findall(r"[^\W_]+", text))


def _matches(wanted, label, year):
    # Kinogo cards often append a release year, or render it alongside a linked title.
    name = re.sub(
        r"\s*\((?:фильм,?\s*|сериал,?\s*)?(?:19|20)\d{2}\)\s*$",
        "",
        label,
        flags=re.IGNORECASE,
    )
    return wanted in {_words(label), _words(name), _words(f"{name} {year}")}


def _select(title, cards):
    wanted = _words(title)
    matches = set()
    for card in cards:
        url = _card_url(card["url"])
        if url and any(
            _matches(wanted, label, card["year"]) for label in card["labels"]
        ):
            matches.add(url)
    if len(matches) > 1:
        raise KinogoSearchError("kinogo_ambiguous")
    return next(iter(matches), None)


_SNAPSHOT = r"""() => {
    const root = document.querySelector('#dle-content, main, [role="main"]') || document.body;
    if (!root) return {loading:true};
    const gated = /just a moment|attention required|checking your browser|проверка браузера|^один момент(?:…|\.{3})?$/i.test(document.title.trim())
        || !!document.querySelector('#challenge-running, #challenge-form, #cf-challenge-running')
        || /подтвердите, что вы человек|verify you are human|enable javascript and cookies to continue/i.test(root.innerText.slice(0, 700));
    const cards = [];
    for (const a of root.querySelectorAll('a[href]')) {
        if (a.closest('nav, aside, footer, header, [role="navigation"]')) continue;
        const label = a.querySelector('h2,h3,[itemprop="name"],.short-title,.poster__title,.card__title,.item-title,.film-title,.th-title');
        const labels = [label?.textContent, a.title, a.querySelector('img')?.alt, a.innerText]
            .map(s => s?.trim()).filter(s => s && s.length <= 240);
        if (!labels.length) continue;
        const wrapper = a.closest('article, .shortstory, .short, .poster, .card, .movie-item, .th-item');
        const year = wrapper?.querySelector('[itemprop="datePublished"],time,.year,.poster__year,.card__year');
        const yearText = (year?.getAttribute('datetime') || year?.content || year?.textContent || '').match(/(?:19|20)\d{2}/)?.[0] || '';
        cards.push({url:a.href, labels, year:yearText});
        if (cards.length >= 650) break;
    }
    return {gated, url:location.href, cards, text:root.innerText.slice(0, 650),
        empty:/ничего не найдено|поиск не дал результатов|результатов не найдено|не найдено ни одной/i.test(root.innerText)};
}"""

_SUBMIT = r"""({title, origin}) => {
    for (const form of document.forms) {
        const endpoint = new URL(form.action || location.href, location.href);
        if (endpoint.origin !== origin || endpoint.username || endpoint.password
            || !/^\/(?:index\.php|search(?:\.php|\/)?)?$/i.test(endpoint.pathname)) continue;
        const field = form.querySelector('input[type="search"],input[name="story"],input[name="q"],input[name="query"],input[name="search"],input[name="s"]');
        if (!field || !['text','search'].includes(field.type) || field.disabled || !field.name) continue;
        if (form.querySelector('input[type="password"],input[type="file"],textarea')) continue;
        const action = form.elements.namedItem('do')?.value || endpoint.searchParams.get('do');
        const subaction = form.elements.namedItem('subaction')?.value || endpoint.searchParams.get('subaction');
        if ((action && action !== 'search') || (subaction && subaction !== 'search')) continue;
        field.value = title;
        field.dispatchEvent(new Event('input', {bubbles:true}));
        form.target = '_self';
        form.requestSubmit();
        return true;
    }
    return false;
}"""


async def search_kinogo_page(page, title, *, interactive=False):
    """Return one exact same-origin title URL. The caller owns browser/network guards."""
    if not isinstance(title, str) or not _words(title) or len(title) > 240:
        raise KinogoSearchError("kinogo_title_not_found")
    try:
        guarded_response = False
        if not _catalog_url(page.url) or urlsplit(page.url).path != "/":
            response = await page.goto(
                HOME, wait_until="domcontentloaded", timeout=12000
            )
            guarded_response = bool(
                response and response.status in (401, 403, 429, 451)
            )
            if response and not response.ok and not guarded_response:
                raise KinogoSearchError("kinogo_unavailable")
        # The ordinary site can still be hydrating or changing documents. Wait
        # for its own search form; no clicks or submissions on a challenge page.
        start_deadline = time.monotonic() + _FORM_WAIT
        visitor_deadline = time.monotonic() + (30 if interactive else _FORM_WAIT)
        challenge = guarded_response
        while True:
            if not _catalog_url(page.url):
                raise KinogoSearchError("kinogo_unavailable")
            try:
                before = await page.evaluate(_SNAPSHOT)
                challenge = bool(before.get("gated")) or guarded_response
                if (
                    not before.get("gated")
                    and not before.get("loading")
                    and await page.evaluate(
                        _SUBMIT, {"title": title, "origin": HOME.rstrip("/")}
                    )
                ):
                    break
            except PlaywrightError:
                if page.is_closed():
                    raise
            if time.monotonic() >= (visitor_deadline if challenge else start_deadline):
                raise KinogoSearchError(
                    "kinogo_access_required" if challenge else "kinogo_unavailable"
                )
            await asyncio.sleep(0.25)
        deadline = time.monotonic() + 8
        last = None
        gate_since = None
        while time.monotonic() < deadline:
            await asyncio.sleep(0.25)
            if not _catalog_url(page.url):
                raise KinogoSearchError("kinogo_unavailable")
            try:
                snapshot = await page.evaluate(_SNAPSHOT)
            except PlaywrightError:
                if page.is_closed():
                    raise
                continue  # A native form can replace its document during a snapshot.
            if snapshot.get("gated"):
                if gate_since is None:
                    gate_since = time.monotonic()
                if time.monotonic() - gate_since >= _FORM_WAIT:
                    raise KinogoSearchError("kinogo_access_required")
                continue
            gate_since = None
            if snapshot.get("loading") or snapshot == before:
                continue
            if snapshot == last:
                selected = _select(title, snapshot["cards"])
                if selected:
                    return selected
                if snapshot["empty"]:
                    raise KinogoSearchError("kinogo_title_not_found")
            last = snapshot
        if gate_since is not None:
            raise KinogoSearchError("kinogo_access_required")
        raise KinogoSearchError(
            "kinogo_title_not_found" if last else "kinogo_unavailable"
        )
    except PlaywrightError as exc:
        raise KinogoSearchError("kinogo_unavailable") from exc
