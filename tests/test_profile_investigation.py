import asyncio
import json

import pytest

from osint import profile_investigation as investigation
from osint import profile_microformats as mastodon
from osint import profile_readmes
from osint.profile_catalog import match_sherlock_profile


def test_owner_fields_keep_declared_links_only(monkeypatch):
    url = "https://mastodon.social/@tester"
    owner = {
        "acct": "tester",
        "url": url,
        "display_name": "Test Account",
        "note": '<p>Text <a href="https://example.org/news">news</a></p>',
        "fields": [
            {
                "value": '<a rel="me nofollow" href="https://github.com/tester">GitHub</a>'
            }
        ],
    }
    monkeypatch.setattr(
        mastodon, "get_public", lambda *a, **kw: (200, json.dumps(owner).encode())
    )
    result = mastodon.mastodon_profile(url, "tester")
    assert result["status"] == "ok"
    assert result["links"] == ["https://github.com/tester"]
    assert result["link_sources"][result["links"][0]] == "rel_me"
    owner["acct"] = "tester@another.example"
    assert mastodon.mastodon_profile(url, "tester")["status"] == "unavailable"
    monkeypatch.setattr(mastodon, "get_public", lambda *a, **kw: (404, b""))
    assert mastodon.mastodon_profile(url, "tester")["status"] == "not_found"


def test_readme_examples_and_mentions_require_exact_target_and_source_line():
    url = "https://steamcommunity.com/id/tester"
    source = "https://github.com/example/repo/blob/main/README.md"
    body = (
        "Setting: STEAM_VANITY=tester6\n`STEAM_VANITY=tester`\n"
        "[account](https://steamcommunity.com/id/tester/)\n"
    )
    matches = profile_readmes.readme_mentions(body, source, {url: url})
    assert matches == [
        {"url": url, "kind": "config_example", "source_url": source + "#L2"},
        {"url": url, "kind": "readme_mention", "source_url": source + "#L3"},
    ]


def test_investigation_deduplicates_direct_and_discovered_urls(monkeypatch):
    calls = []
    anchor, candidate = (
        "https://github.com/Owner",
        "https://steamcommunity.com/id/tester",
    )

    def fetch(url):
        calls.append(url)
        return {
            "url": url,
            "platform": "GitHub" if url == anchor else "Steam",
            "handle": "tester",
            "name": "",
            "bio": "",
            "links": [],
            "status": "ok",
        }

    async def no_readmes(ref, urls):
        return [], "Проверен один README."

    monkeypatch.setattr(investigation.config, "OSINT_ENABLED", True)
    monkeypatch.setattr(investigation, "public_profile", fetch)
    monkeypatch.setattr(investigation, "public_readme_mentions", no_readmes)
    monkeypatch.setattr(investigation, "profile_urls_for_handle", lambda _: [candidate])

    async def lookup(handle, *, timeout):
        assert handle == "tester" and timeout == investigation._DISCOVERY_SECONDS
        return [{"site": "Steam", "url": candidate, "status": "possible"}]

    monkeypatch.setattr(investigation.sherlock_lookup, "lookup_username", lookup)
    result = asyncio.run(
        investigation.investigate_profiles(
            "Owner",
            [candidate, anchor, "https://example.org/a?token=private"],
            handles=["tester"],
        )
    )
    assert sorted(calls) == sorted([anchor, candidate])
    assert len(result["comparison"]["candidates"]) == 1
    assert (
        "example.org/a" in result["summary"] and "private" not in result["graph_html"]
    )
    assert "Проверен один README." in result["graph_html"]


@pytest.mark.parametrize(
    "ref, urls, handles",
    [
        ("https://example.com/a", [], ["a"]),
        ("owner", [], []),
        ("owner", [], ["a"] * 5),
        ("owner", ["https://github.com/owner"], []),
        ("owner", ["x"] * (investigation.MAX_URLS + 1), []),
    ],
)
def test_invalid_request_performs_no_network(monkeypatch, ref, urls, handles):
    monkeypatch.setattr(
        investigation, "public_profile", lambda _: pytest.fail("unexpected HTTP")
    )
    with pytest.raises(ValueError):
        asyncio.run(investigation.investigate_profiles(ref, urls, handles=handles))


def test_catalogue_routes_match_every_existing_rule():
    sherlock = investigation.sherlock_lookup
    assert len(sherlock.SITES) > 400
    for name in sherlock.SITES:
        url = sherlock.profile_url(name, "auditcase42")
        assert match_sherlock_profile(url) is not None, (name, url)
        assert investigation.normalize_profile_url(url).startswith("https://"), (name, url)
    assert match_sherlock_profile("https://dev.to/AuditCase42") == (
        "DEV Community",
        "https://dev.to/AuditCase42",
        "AuditCase42",
    )
    assert match_sherlock_profile("https://auditcase42.carrd.co")[2] == "auditcase42"
    assert (
        match_sherlock_profile(
            "https://data.typeracer.com/pit/profile?user=AuditCase42"
        )[2]
        == "AuditCase42"
    )
    for url in (
        "https://evil.test/dev.to/auditcase42",
        "https://dev.to.evil.test/auditcase42",
        "https://dev.to:443/auditcase42",
        "https://dev.to@evil.test/auditcase42",
        "https://dev.to/%2f..%2fadmin",
        "https://dev.to/auditcase42/blog",
        "https://dev.to/auditcase42?next=anything",
        "https://auditcase42.carrd.co.evil.test/",
        "https://dev.to/auditcase42#top",
    ):
        assert match_sherlock_profile(url) is None, url


def test_complete_discovery_adds_candidates_and_tracks_pending(monkeypatch):
    candidate = "https://dev.to/auditcase42"
    pending = "https://keybase.io/auditcase42"
    scan_rows = [
        {"site": "DEV Community", "url": candidate, "status": "possible"},
        {"site": "Keybase", "url": pending, "status": "not_checked"},
    ]

    async def lookup(handle, *, timeout):
        return scan_rows

    async def readmes(ref, urls):
        return [], ""

    def fetch(url):
        assert url != pending
        return {
            "url": url,
            "platform": "DEV Community" if url == candidate else "GitHub",
            "handle": "auditcase42" if url == candidate else "Owner",
            "status": "ok",
            "links": ["https://github.com/Owner"] if url == candidate else [],
        }

    monkeypatch.setattr(investigation.sherlock_lookup, "lookup_username", lookup)
    monkeypatch.setattr(investigation, "public_profile", fetch)
    monkeypatch.setattr(investigation, "public_readme_mentions", readmes)
    monkeypatch.setattr(investigation, "profile_urls_for_handle", lambda _: [])
    result = asyncio.run(
        investigation.investigate_profiles("Owner", [], handles=["auditcase42"])
    )
    comparison = result["comparison"]
    assert comparison["scan_coverage"] == [{"handle": "auditcase42", "rows": scan_rows}]
    assert comparison["candidates"][0]["tier"] == "direct_link"
    assert comparison["edges"][0]["url"] == candidate
    assert candidate in result["graph_html"]


def test_read_deadline_keeps_each_candidate(monkeypatch):
    async def blocked(url):
        await asyncio.sleep(3)

    monkeypatch.setattr(investigation, "_read_profile", blocked)
    monkeypatch.setattr(investigation, "_PROFILE_SECONDS", 0.01)
    urls = ["https://dev.to/sample", "https://codeberg.org/sample"]
    rows = asyncio.run(investigation._read_candidates(urls))
    assert [row["url"] for row in rows] == urls
    assert all(row["status"] == "unavailable" for row in rows)
