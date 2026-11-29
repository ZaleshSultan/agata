"""Catalog selection and a normal public search form, served entirely by fixtures."""

import asyncio
from pathlib import Path
from urllib.parse import parse_qs

import pytest
from playwright.async_api import async_playwright

from ambient.kinogo import HOME, KinogoSearchError, _select, search_kinogo_page


def card(path, label, year=""):
    return {"url": HOME + path, "labels": [label], "year": year}


def test_catalog_title_year_and_ambiguity():
    cards = [
        card("1-duna.html", "Дюна", "1984"),
        card("2-duna.html", "Дюна (2021)", "2021"),
        card("3-duna-2.html", "Дюна 2"),
        {"url": "https://unrelated.test/2.html", "labels": ["Дюна"], "year": ""},
    ]
    assert _select("Дюна 2021", cards) == HOME + "2-duna.html"
    assert _select("Дюна 2", cards) == HOME + "3-duna-2.html"
    with pytest.raises(KinogoSearchError, match="kinogo_ambiguous"):
        _select("Дюна", cards)
    assert _select("Дю", cards) is None
    assert _select("Дюна", [cards[0], cards[0], cards[-1]]) == HOME + "1-duna.html"


def test_guarded_browser_search_form_and_gate():
    async def run():
        async with async_playwright() as playwright:
            if not Path(playwright.chromium.executable_path).is_file():
                pytest.skip("Playwright Chromium is unavailable")
            browser = await playwright.chromium.launch(
                headless=True, channel="chromium"
            )
            try:
                page = await browser.new_page()
                requests = []

                async def route(r):
                    url = r.request.url
                    assert url.startswith(HOME)
                    requests.append(r.request)
                    if url == HOME:
                        html = """<main><form action="/index.php" method="post">
                        <input type="hidden" name="do" value="search">
                        <input name="story"><button>Найти</button></form></main>
                        <script>document.title='Just a moment...';
                        setTimeout(() => {document.title='Поиск';},350);</script>"""
                    else:
                        assert url == HOME + "index.php"
                        assert parse_qs(r.request.post_data) == {
                            "story": ["Дюна"],
                            "do": ["search"],
                        }
                        html = """<main><header><a href="/other.html">Дюна</a></header>
                            <article><a href="https://fake.test/a.html">Дюна</a>
                            <a href="/123-duna.html"><h2>Дюна (2021)</h2></a></article></main>"""
                    await r.fulfill(body=html, content_type="text/html; charset=utf-8")

                await page.route("**/*", route)
                assert await search_kinogo_page(page, "Дюна") == HOME + "123-duna.html"
                assert len(requests) == 2
                await page.unroute_all()
                await page.route(
                    "**/*",
                    lambda r: r.fulfill(
                        status=403, body="<title>Just a moment...</title>"
                    ),
                )
                with pytest.raises(KinogoSearchError, match="kinogo_access_required"):
                    await search_kinogo_page(page, "Дюна")
            finally:
                await browser.close()

    asyncio.run(run())
