import asyncio
import json
from unittest.mock import AsyncMock

import httpx
import pytest

from osint import phone_public_search
from telegram_agata import phone_search_index as index


@pytest.fixture(autouse=True)
def clear_keys(monkeypatch):
    for key in ("SERPAPI_KEY", "AGATA_SERPAPI_KEY", "AGATA_SERPER_API_KEY"):
        monkeypatch.delenv(key, raising=False)


def response(body, status=200):
    return httpx.Response(status, stream=httpx.ByteStream(body.encode("utf-8")))


def use_transport(monkeypatch, handler):
    monkeypatch.setattr(
        httpx, "AsyncHTTPTransport", lambda **kwargs: httpx.MockTransport(handler)
    )


def yahoo_page(*urls):
    links = "".join(f'<li><a href="{url}">result</a></li>' for url in urls)
    return '<div id="res"><div id="web"><ol>' + links + "</ol></div></div>"


def test_serper_preserves_rank_across_formats_and_limits_requests(monkeypatch):
    calls = []
    monkeypatch.setenv("AGATA_SERPER_API_KEY", "test-key")

    def handler(req):
        query = json.loads(req.content)["q"]
        calls.append(query)
        assert req.url.host == "google.serper.dev" and req.method == "POST"
        assert req.headers["X-API-KEY"] == "test-key" and "cookie" not in req.headers
        assert query not in str(req.url)
        kind = "contacts" if "inurl:contact" in query else query
        links = [f"https://{kind}.example.org/{i}" for i in range(7)]
        return response(json.dumps({"organic": [{"link": url} for url in links]}))

    use_transport(monkeypatch, handler)
    provider, urls, ok = asyncio.run(
        index.search_phone_pages(["one", "two", "one", "three", "four"])
    )
    assert provider == "Google (Serper)" and ok
    assert set(calls) == {
        "one",
        "two",
        index.google_contact_query(["one", "two", "three"]),
    }
    assert len(urls) == 8 and urls[:3] == [
        f"https://{q}.example.org/0" for q in ("contacts", "one", "two")
    ]


def test_publication_search_skips_offsite_results_and_keeps_site_query(monkeypatch):
    from osint.phone_public_search import _post_url

    post = "https://vk.com/wall-123_456"
    query = 'site:vk.com "+12025550142"'
    monkeypatch.setenv("AGATA_SERPER_API_KEY", "test-key")

    def handler(req):
        if req.url.host == "google.serper.dev":
            assert json.loads(req.content)["q"] == query
            return response(json.dumps({"organic": [{"link": "https://example.org/"}]}))
        assert req.url.host == "search.yahoo.co.jp" and req.url.params["p"] == query
        return response(yahoo_page("https://vk.com/login", post))

    use_transport(monkeypatch, handler)
    result = asyncio.run(
        index.search_phone_pages(
            [query], publication_url=lambda url: _post_url("vk", url)
        )
    )
    assert result == ("Yahoo! JAPAN", [post], True)


@pytest.mark.parametrize("key_setting", ["SERPAPI_KEY", "AGATA_SERPAPI_KEY"])
def test_searchphone_serpapi_uses_google_organic_results(monkeypatch, key_setting):
    monkeypatch.setenv(key_setting, "serpapi-test-key")
    monkeypatch.setenv("AGATA_SERPER_API_KEY", "other-credential")
    calls = []

    def handler(req):
        assert req.url.host == "serpapi.com" and req.url.path == "/search.json"
        assert (
            req.url.params["engine"] == "google"
            and req.url.params["api_key"] == "serpapi-test-key"
        )
        assert "X-API-KEY" not in req.headers
        calls.append(req.url.params["q"])
        return response(
            json.dumps(
                {
                    "search_metadata": {"status": "Success"},
                    "organic_results": [{"link": "https://example.org/contact"}],
                    "ads": [{"link": "https://ad.example.org"}],
                }
            )
        )

    use_transport(monkeypatch, handler)
    assert asyncio.run(index.search_phone_pages(['"test"'])) == (
        "Google (SerpAPI)",
        ["https://example.org/contact"],
        True,
    )
    assert set(calls) == {'"test"', index.google_contact_query(['"test"'])}


def test_serpapi_reports_explicit_empty_result(monkeypatch):
    monkeypatch.setenv("AGATA_SERPAPI_KEY", "serpapi-test-key")
    monkeypatch.setenv("AGATA_SERPER_API_KEY", "unused")

    def handler(req):
        if req.url.host in {"search.yahoo.co.jp", "search.seznam.cz"}:
            return response("temporarily unavailable", 503)
        assert req.url.host == "serpapi.com"
        return response(
            json.dumps(
                {
                    "search_metadata": {"status": "Success"},
                    "search_information": {"organic_results_state": "Fully empty"},
                    "error": "Google hasn't returned any results for this query.",
                }
            )
        )

    use_transport(monkeypatch, handler)
    assert asyncio.run(index.search_phone_pages(['"test"'])) == (
        "Google (SerpAPI)",
        [],
        True,
    )


def test_fallback_uses_original_web_links_and_never_forwards_google_key(monkeypatch):
    monkeypatch.setenv("SERPAPI_KEY", "searchphone-test-key")
    monkeypatch.setenv("AGATA_SERPER_API_KEY", "test-key")
    calls = []

    def handler(req):
        calls.append(req.url.host)
        if req.url.host == "serpapi.com":
            assert (
                req.url.params["api_key"] == "searchphone-test-key"
                and "X-API-KEY" not in req.headers
            )
            return response(
                json.dumps({"search_metadata": {"status": "Error"}, "error": "quota"})
            )
        assert (
            "api_key" not in req.url.params
            and b"searchphone-test-key" not in req.content
        )
        if req.url.host == "google.serper.dev":
            assert req.headers["X-API-KEY"] == "test-key"
            return response("quota", 429)
        assert "X-API-KEY" not in req.headers and req.url.params["p"] == '"test number"'
        return response(
            yahoo_page("https://shop.example.org/contact", "http://127.0.0.1/")
        )

    use_transport(monkeypatch, handler)
    assert asyncio.run(index.search_phone_pages(['"test number"'])) == (
        "Yahoo! JAPAN",
        ["https://shop.example.org/contact"],
        True,
    )
    assert calls == ["serpapi.com"] * 2 + ["google.serper.dev"] * 2 + [
        "search.yahoo.co.jp"
    ]


@pytest.mark.parametrize(
    ("body", "completed"),
    [
        (
            '<div id="res"><div id="web"><ol><div id="noRes"></div></ol></div></div>',
            True,
        ),
        ("<title>Verification required</title>", False),
        (yahoo_page("https://example.org") + "x" * index._MAX_BYTES, False),
    ],
)
def test_no_results_challenge_and_oversize_are_distinct(monkeypatch, body, completed):
    monkeypatch.delenv("AGATA_SERPER_API_KEY", raising=False)
    use_transport(monkeypatch, lambda request: response(body))
    assert asyncio.run(index.search_phone_pages(["example"])) == (
        "Yahoo! JAPAN" if completed else "Yahoo! JAPAN, Seznam",
        [],
        completed,
    )


@pytest.mark.parametrize(
    "yahoo",
    [
        '<div id="res"><div id="web"><div id="noRes"></div></div></div>',
        "<html><title>Verification required</title></html>",
    ],
)
def test_seznam_reads_search_headings_after_yahoo_empty_or_unavailable(
    monkeypatch, yahoo
):
    calls = []

    def handler(req):
        calls.append((req.url.host, req.url.params))
        if req.url.host == "search.yahoo.co.jp":
            return response(yahoo)
        assert req.url.host == "search.seznam.cz" and "X-API-KEY" not in req.headers
        return response(
            '<main id="contentWrapper"><h3><a data-e-a="heading" href="https://example.org/contact">'
            'Admissions</a></h3><h3><a href="https://unrelated.example.org/">Other</a></h3></main>'
        )

    use_transport(monkeypatch, handler)
    assert asyncio.run(index.search_phone_pages(["one", "two", "three"])) == (
        "Seznam",
        ["https://example.org/contact"],
        True,
    )
    assert [params["q"] for host, params in calls if host == "search.seznam.cz"] == [
        "one",
        "two",
    ]


def test_empty_responses_from_both_indexes(monkeypatch):
    def handler(req):
        if req.url.host == "search.yahoo.co.jp":
            return response(
                '<div id="res"><div id="web"><div id="noRes"></div></div></div>'
            )
        return response(
            '<main id="contentWrapper"><h3>Bohužel jsem nic nenašel</h3></main>'
        )

    use_transport(monkeypatch, handler)
    assert asyncio.run(index.search_phone_pages(["not-present"])) == (
        "Yahoo! JAPAN, Seznam",
        [],
        True,
    )


def test_unverified_yahoo_candidates_trigger_an_independent_index(monkeypatch):
    def handler(req):
        assert req.url.host == "search.seznam.cz"
        return response(
            '<main id="contentWrapper"><h3><a data-e-a="heading" '
            'href="https://example.org/contact">Contact</a></h3></main>'
        )

    use_transport(monkeypatch, handler)
    assert asyncio.run(
        index.search_phone_pages(["example"], after_index="Yahoo! JAPAN")
    ) == ("Seznam", ["https://example.org/contact"], True)


def test_public_report_finds_kz_contact_indexed_only_by_compact_number(monkeypatch):
    number = "+77710009998"
    source = "https://office.example.org/contact"

    def handler(request):
        if request.url.host == "search.yahoo.co.jp":
            return response("", status=503)
        assert request.url.host == "search.seznam.cz"
        if request.url.params["q"] == f'"{number}"':
            return response(
                f'<main id="contentWrapper"><h3><a data-e-a="heading" href="{source}">'
                "Contacts</a></h3></main>"
            )
        return response(
            '<main id="contentWrapper"><h3>Bohužel jsem nic nenašel</h3></main>'
        )

    use_transport(monkeypatch, handler)
    read = AsyncMock(return_value=(source, (True, ["Пример Центр"], "")))
    monkeypatch.setattr(phone_public_search, "_read_contact_page", read)
    monkeypatch.setattr(
        phone_public_search, "wikidata_organizations", AsyncMock(return_value=[])
    )

    report = asyncio.run(phone_public_search.public_phone_report("+77 710 009998"))
    assert "Пример Центр\n" + source in report
    read.assert_awaited_once()
    assert read.await_args.args[:2] == (source, number)
