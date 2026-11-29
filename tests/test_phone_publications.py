import asyncio
from unittest.mock import AsyncMock

import pytest

from osint import phone_public_search as lookup

NUMBER = "+1 202-555-0142"
AD = "https://www.olx.kz/d/obyavlenie/fixture-ID123.html"
VK_POST = "https://vk.com/wall-123_456"
IG_POST = "https://www.instagram.com/p/Test123/"


@pytest.fixture(autouse=True)
def no_registry(monkeypatch):
    registry = AsyncMock(side_effect=AssertionError("Unexpected organization lookup"))
    monkeypatch.setattr(lookup, "wikidata_organizations", registry)


def mock_indexes(monkeypatch, results):
    queried = []

    async def search(queries, **kwargs):
        domains = [
            domain
            for domain in ("olx.kz", "vk.com", "instagram.com")
            if any(f"site:{domain}" in q for q in queries)
        ]
        assert len(domains) == 1, queries
        domain = domains[0]
        queried.append(domain)
        urls, available = results[domain]
        return "Тестовый индекс", urls, available

    monkeypatch.setattr(lookup, "search_phone_pages", search)
    return queried


def test_selected_classifieds_only_reports_ad_with_exact_number(monkeypatch):
    second_ad = "https://www.olx.kz/d/obyavlenie/sample-ID456.html"
    unrelated = [
        "https://www.olx.kz/",
        "https://www.olx.kz/account/login/",
        "https://olx.kz.example.org/d/obyavlenie/fixture-ID123.html",
        VK_POST,
    ]
    checked = mock_indexes(monkeypatch, {"olx.kz": ([*unrelated, AD, second_ad], True)})
    pages = {
        AD: f"<article>Контакт для заказа: {NUMBER}</article>",
        second_ad: f"<article>+1 202-555-0143<span hidden>{NUMBER}</span></article>",
    }

    async def download(url, *, allow_url):
        assert allow_url(url)
        return url, "text/html; charset=utf-8", pages[url].encode()

    read = AsyncMock(side_effect=download)
    monkeypatch.setattr(lookup, "_download", read)
    reply = asyncio.run(lookup.public_phone_report(NUMBER, publications=("olx",)))
    assert set(checked) == {"olx.kz"}
    assert {call.args[0] for call in read.await_args_list} == {AD, second_ad}
    assert AD in reply and second_ad not in reply
    assert all(url not in reply for url in unrelated[1:])


def test_social_posts_ignore_profiles_and_a_redirect_to_another_platform(monkeypatch):
    profile = "https://www.instagram.com/example/"
    checked = mock_indexes(
        monkeypatch,
        {"vk.com": ([VK_POST], True), "instagram.com": ([profile, IG_POST], True)},
    )

    async def download(url, *, allow_url):
        assert allow_url(url)
        if url == VK_POST:
            assert not allow_url(AD)
            return AD, "text/html", f"<p>{NUMBER}</p>".encode()
        assert url == IG_POST
        return IG_POST, "text/html", f"<article>{NUMBER}</article>".encode()

    monkeypatch.setattr(lookup, "_download", download)
    reply = asyncio.run(
        lookup.public_phone_report(NUMBER, publications=("vk", "instagram"))
    )
    assert set(checked) == {"vk.com", "instagram.com"}
    assert IG_POST in reply
    assert all(url not in reply for url in (AD, VK_POST, profile))


def test_empty_and_unavailable_search_return_different_statuses(monkeypatch):
    domains = ("olx.kz", "vk.com", "instagram.com")
    no_download = AsyncMock(side_effect=AssertionError("Unexpected page download"))
    monkeypatch.setattr(lookup, "_download", no_download)

    def run(available):
        checked = mock_indexes(
            monkeypatch, {domain: ([], available) for domain in domains}
        )
        reply = asyncio.run(lookup.public_phone_report(NUMBER, publications=True))
        assert set(checked) == set(domains)
        return reply.casefold()

    empty = run(True)
    unavailable = run(False)
    assert "недоступ" in unavailable and "недоступ" not in empty
    no_download.assert_not_awaited()
