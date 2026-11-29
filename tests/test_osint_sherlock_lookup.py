import asyncio
import json
from urllib.parse import urlsplit

import httpx
import pytest

from osint import aliens_lookup, sherlock_lookup
from osint.collectors.sherlock import SherlockCollector
from osint.context import InvestigationContext
from osint.limits import InvestigationLimits
from osint.models import AssertionStatus, Entity, EntityType


@pytest.mark.parametrize(
    "bad",
    [
        "../x",
        "a/../../b",
        "user?query",
        "--help",
        "@a@b",
        "a b",
        "https://x.org",
        "a" * 65,
    ],
)
def test_search_rejects_nonliteral_username(bad):
    with pytest.raises(ValueError):
        asyncio.run(sherlock_lookup.lookup_username(bad))
    with pytest.raises(ValueError):
        asyncio.run(aliens_lookup.lookup_alias(bad))


def test_sherlock_public_catalog_and_native_verdicts(monkeypatch):
    assert len(sherlock_lookup.SITES) > 400
    coverage = sherlock_lookup.catalog_coverage()
    assert coverage["eligible"] == len(sherlock_lookup.SITES)
    assert (
        coverage["catalog"] == sum(coverage["excluded"].values()) + coverage["eligible"]
    )
    assert {"Discord", "HudsonRock", "Reddit", "Slack"}.isdisjoint(
        sherlock_lookup.SITES
    )
    assert sherlock_lookup.profile_url("Carbonmade", "a.b") is None
    assert (
        sherlock_lookup.profile_url("Carbonmade", "alias")
        == "https://alias.carbonmade.com"
    )
    assert (
        sherlock_lookup.profile_url("DEV Community", "@MiXeD") == "https://dev.to/MiXeD"
    )

    codes = {
        "dev.to": 200,
        "keybase.io": 404,
        "huggingface.co": 403,
        "lichess.org": 429,
        "codeberg.org": 302,
        "www.codewars.com": 503,
        "hub.docker.com": 410,
        "mastodon.social": 200,
        "gitlab.com": 200,
        "www.lesswrong.com": 200,
        "apclips.com": 200,
    }
    calls = []

    def handle(request):
        host = request.headers["host"]
        assert (
            request.url.host == "203.0.113.8"
            and request.extensions["sni_hostname"] == host
        )
        assert (
            request.method == "GET"
            and "Authorization" not in request.headers
            and "Cookie" not in request.headers
        )
        if host == "dev.to":
            assert request.url.path == "/mixed"
        content = {
            "gitlab.com": b"[]",
            "www.lesswrong.com": b"<title>Just a moment</title>",
            "apclips.com": b"Please confirm your age",
        }.get(host, b"Public profile")
        calls.append(host)
        return httpx.Response(
            codes[host],
            headers={"location": "https://unrelated.example/sign-in"},
            stream=httpx.ByteStream(content),
        )

    def pin(url):
        parts = urlsplit(url)
        return parts.hostname, parts._replace(netloc="203.0.113.8").geturl()

    monkeypatch.setattr(sherlock_lookup, "_pinned_url", pin)
    names = list(sherlock_lookup.SITES)[:8] + ["GitLab", "LessWrong", "APClips"]
    events = []
    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        sherlock_lookup._worker_scan("MiXeD", names, 1, events.append, client)
    assert len(calls) == len(names)
    assert events[0] == {"started": names}
    assert [r["status"] for r in events[1:]] == [
        "possible",
        "not_found",
        "unavailable",
        "unavailable",
        "unavailable",
        "unavailable",
        "not_found",
        "possible",
        "not_found",
        "unavailable",
        "unavailable",
    ]


def test_invalid_handle_is_classified_before_networking():
    assert asyncio.run(sherlock_lookup.lookup_username("1_agata", max_sites=1)) == [
        {"site": "DEV Community", "url": "https://dev.to/1_agata", "status": "invalid"},
    ]


def test_public_page_fallback_never_uses_account_endpoint(monkeypatch):
    names = ["Instagram", "Chess", "PyPi", "Twitter"]
    checked = []

    def handle(request):
        host = request.headers["host"]
        checked.append(host)
        assert request.method == "GET"
        assert "valid" not in request.url.path and "admin" not in request.url.path
        page = {
            "instagram.com": '<meta property="profile:username" content="MiXeD">',
            "www.chess.com": '<link rel="canonical" href="https://www.chess.com/member/MiXeD">',
            "pypi.org": '<script type="application/ld+json">{"@type":"Person","name":"MiXeD","url":"https://pypi.org/user/MiXeD"}</script>',
            "x.com": "<title>Sign in</title>",
        }[host].encode()
        return httpx.Response(200, stream=httpx.ByteStream(page))

    def pin(url):
        parts = urlsplit(url)
        return parts.hostname, parts._replace(netloc="203.0.113.8").geturl()

    monkeypatch.setattr(sherlock_lookup, "_pinned_url", pin)
    events = []
    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        sherlock_lookup._worker_scan("MiXeD", names, 1, events.append, client)
    assert len(checked) == len(names)
    assert [r["status"] for r in events[1:]] == [
        "possible",
        "unavailable",
        "possible",
        "unavailable",
    ]


def test_deadline_preserves_completed_inflight_and_pending(monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    async def events():
        yield b'{"started":["DEV Community","Keybase"]}\n'
        yield b'{"site":"DEV Community","status":"possible"}\n'
        await asyncio.sleep(2)

    proc = MagicMock(returncode=None, stdout=events())
    proc.stdin.drain = AsyncMock()
    proc.wait = AsyncMock()
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))
    rows = asyncio.run(
        sherlock_lookup.lookup_username("fixture", max_sites=3, timeout=0.02)
    )
    assert [row["status"] for row in rows] == ["possible", "unavailable", "not_checked"]
    proc.kill.assert_called_once()


def test_prevent_nonpublic_addresses(monkeypatch):
    monkeypatch.setattr(
        sherlock_lookup.socket,
        "getaddrinfo",
        lambda *a, **kw: [(2, 1, 6, "", ("127.0.0.1", 443))],
    )
    with pytest.raises(ValueError, match="Non-public"):
        sherlock_lookup._pinned_url("https://example.com/u")
    assert not sherlock_lookup._same_profile_redirect(
        "https://example.com/u", "https://example.com/login"
    )
    assert not sherlock_lookup._same_profile_redirect(
        "https://example.com/u", "https://other.test/u"
    )
    assert sherlock_lookup._same_profile_redirect(
        "https://www.example.com/U", "https://example.com/u/"
    )


def test_sherlock_collector_respects_request_budget_and_marks_findings(monkeypatch):
    import osint.collectors.sherlock as collector

    async def lookup(username, *, max_sites, timeout):
        assert username == "MiXeD" and max_sites == 2 and 0 < timeout <= 45
        return [
            {
                "site": "DEV Community",
                "url": "https://dev.to/MiXeD",
                "status": "possible",
            },
            {
                "site": "Keybase",
                "url": "https://keybase.io/MiXeD",
                "status": "unavailable",
            },
        ]

    monkeypatch.setattr(collector, "lookup_username", lookup)
    ctx = InvestigationContext(
        "@MiXeD", "username", "standard", InvestigationLimits(max_requests=2)
    )
    root = ctx.add_entity(Entity(EntityType.USERNAME, "mixed", "@MiXeD"))
    result = asyncio.run(SherlockCollector().collect(ctx, root.id))
    assert result.success and len(result.entities) == 1
    assert (
        result.evidence[0].status
        == result.observations[0].status
        == AssertionStatus.POSSIBLE
    )
    assert ctx.budget.requests == 2
    assert "Keybase" in result.errors[0]


def test_aliens_eye_uses_three_distinct_public_profile_rules(monkeypatch):
    rules = aliens_lookup._site_rules()
    assert set(rules) == {"gitlab", "chess", "bluesky"}
    assert rules["chess"][1] == "https://api.chess.com/pub/player/{}"
    assert (
        aliens_lookup.profile_url("Chess.com", "@MiXeD")
        == "https://www.chess.com/member/MiXeD"
    )
    assert aliens_lookup.profile_url("unknown", "MiXeD") is None
    calls = []

    def handle(request):
        assert request.method == "GET" and not request.headers.get("Authorization")
        calls.append(str(request.url))
        code, payload = {
            "gitlab.com": (200, [{"username": "MiXeD"}]),
            "api.chess.com": (200, {"username": "another"}),
            "public.api.bsky.app": (400, {"message": "Profile not found"}),
        }[request.url.host]
        return httpx.Response(
            code,
            headers={"content-type": "application/json"},
            stream=httpx.ByteStream(json.dumps(payload).encode()),
        )

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: client(transport=httpx.MockTransport(handle), **kwargs),
    )
    rows = asyncio.run(aliens_lookup.lookup_alias("@MiXeD"))
    assert len(calls) == 3
    assert "https://api.chess.com/pub/player/mixed" in calls
    assert [r["status"] for r in rows] == ["possible", "unavailable", "not_found"]
    assert rows[0]["url"] == "https://gitlab.com/MiXeD"
    assert (
        aliens_lookup._status("bluesky", "MiXeD", 200, {"handle": "mixed.bsky.social"})
        == "possible"
    )
    assert aliens_lookup._status("gitlab", "MiXeD", 429, []) == "unavailable"
