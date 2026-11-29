"""Run using the standalone platform's environment and its source on PYTHONPATH."""

import asyncio
import os
import time
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("OSINT_ADMIN_PASSWORD", "local-test-password-only")

import github_api
from github_api import GitHubAPI, PublicPost, PublicProfiles, PublicSettings, permitted, public_collectors
from source_targets import QUAKES_URL, news_target
from app.collectors import CollectorContext
from app.collectors.network import FetchError
from app.config import Settings
from app.main import create_app


def test_scoped_platform(tmp_path):
    token = "local-test-" + "a" * 32
    cfg = Settings(_env_file=None, data_dir=tmp_path, admin_password="local-test-password-only",
                   api_token=token, worker_enabled=False)
    platform = create_app(cfg, registry_override=public_collectors(), testing=True)
    body = dict(authorized=True, depth="quick", collectors=["github"], target_type="github_repo", target="example/test")
    auth = {"Authorization": f"Bearer {token}"}
    with TestClient(GitHubAPI(platform)) as client:
        assert client.get("/health/ready").json() == {"status":"ready"}
        available = {row["name"]: row["target_types"] for row in client.get("/api/v1/collectors", headers=auth).json()}
        assert available == {
            "github": ["github_repo", "organization"], "sherlock": ["username"], "aliens": ["username"],
            "x_post": ["url"], "news": ["url"], "quakes": ["url"],
        }
        assert client.post("/api/v1/investigations", json=body).status_code == 401
        for modified in [{"depth":"standard"}, {"target_type":"username"}, {"target":"owner/.."},
                         {"collectors":[]}, {"collectors":["web_search"]}, {"authorized":False}]:
            assert client.post("/api/v1/investigations", json={**body, **modified}, headers=auth).status_code == 422
        assert client.get("/api/v1/investigations", headers=auth).status_code == 404
        for path in ["/api/v1/admin/tokens", "/api/v1/uploads", "/api/v1/auth/login"]:
            assert client.post(path, headers=auth).status_code == 404
        response = client.post("/api/v1/investigations", json=body, headers=auth)
        assert response.status_code == 202
        ident = response.json()["investigation_id"]
        assert client.get("/api/v1/investigations/"+ident, headers=auth).json()["target"] == "example/test"
        assert client.get("/api/v1/investigations/"+ident+"/results", headers=auth).json()["evidence"] == []
        assert client.delete("/api/v1/investigations/"+ident, headers=auth).status_code == 404
        assert permitted({**body, "target_type":"organization", "target":"github"})


@pytest.mark.parametrize(("provider", "kind", "value", "accepted"), [
    ("sherlock", "username", "PyUser_1", True), ("sherlock", "username", "bad/name", False),
    ("sherlock", "github_repo", "org/repo", False), ("github", "username", "example", False),
    ("x_post", "url", "https://x.com/example/status/123", True),
    ("x_post", "url", "https://example.org/status/123", False),
    ("x_post", "url", "https://x.com/example/status/123?token=x", False),
    ("aliens", "username", "Mixed_Case", True), ("aliens", "username", "../bad", False),
    ("news", "url", news_target("Astana IT"), True), ("news", "url", QUAKES_URL, False),
    ("news", "url", news_target("Astana") + "&extra=1", False),
    ("quakes", "url", QUAKES_URL, True), ("quakes", "url", QUAKES_URL + "?query=x", False),
    ("unknown", "url", "https://x.com/example/status/123", False),
])
def test_single_collector_scope(provider, kind, value, accepted):
    body = dict(authorized=True, depth="quick", target_type=kind, target=value, collectors=[provider])
    assert permitted(body) is accepted
    assert not permitted({**body, "depth": "deep"})
    assert not permitted({**body, "collectors": [provider, "github"]})
    assert not permitted({**body, "source_preferences": ["other"]})


@pytest.fixture
def catalog(monkeypatch):
    sites = {f"Public site {n}": f"https://profiles{n}.example.org/{{}}" for n in range(28)}
    sites["Username in host"] = "https://{}.example.org/"
    monkeypatch.setattr(github_api.sherlock_lookup, "SITES", sites)
    monkeypatch.setattr(github_api.sherlock_lookup, "catalog_coverage", lambda: {
        "catalog": len(sites), "eligible": len(sites), "excluded": {}, "exclusions_revision": "fixture",
    }, raising=False)
    monkeypatch.setattr(github_api, "profile_url", lambda name, target: (
        sites[name].format(target) if name in sites and (name != "Username in host" or "_" not in target) else None
    ))
    return sites


def test_sherlock_evidence_separates_matches_and_partial_coverage(monkeypatch, catalog):
    target = "ExampleUser"
    ctx = CollectorContext(target, "username", "quick", PublicSettings(_env_file=None, max_findings=12))
    other = ("not_found", "unavailable", "invalid", "not_checked")
    statuses = ["possible"] * (len(catalog) - len(other)) + list(other)
    rows = [
        dict(site=site, status=status, url=github_api.profile_url(site, target))
        for site, status in zip(catalog, statuses, strict=True)
    ]
    lookup = AsyncMock(return_value=rows)
    monkeypatch.setattr(github_api, "lookup_username", lookup)
    summary, *matches = asyncio.run(PublicProfiles("sherlock").collect(ctx))
    lookup.assert_awaited_once_with(target, timeout=480)
    assert summary.data["counts"] == dict(possible=25, not_found=1, unavailable=1, invalid=1, not_checked=1)
    assert summary.data["coverage"] == rows and summary.data["catalog"]["eligible"] == len(catalog)
    assert len(matches) == 11 and all(m.verification == "unverified_association" for m in matches)
    assert matches[0].source_url == rows[0]["url"] and matches[0].inferred
    short = CollectorContext(target, "username", "quick", PublicSettings(_env_file=None, collector_timeout=40))
    asyncio.run(PublicProfiles("sherlock").collect(short))
    lookup.assert_awaited_with(target, timeout=35)
    lookup.return_value = rows[:-1]
    with pytest.raises(FetchError):
        asyncio.run(PublicProfiles("sherlock").collect(ctx))
    lookup.return_value = rows
    rows[0]["url"] = "https://unexpected.example/"
    with pytest.raises(FetchError):
        asyncio.run(PublicProfiles("sherlock").collect(ctx))


def test_public_post_binds_to_requested_url(monkeypatch):
    target = "https://x.com/example/status/123"
    ctx = CollectorContext(target, "url", "quick", Settings(_env_file=None))
    lookup = AsyncMock(return_value=[dict(source=target, claim="Public post", data={"url": target, "text": "Test"})])
    monkeypatch.setattr(github_api, "lookup_source", lookup)
    item, = asyncio.run(PublicPost().collect(ctx))
    assert item.source_url == target and item.data == {"kind": "post", "target": target, "url": target, "text": "Test"}
    lookup.return_value = []
    assert asyncio.run(PublicPost().collect(ctx)) == []
    lookup.side_effect = ValueError("Unavailable")
    with pytest.raises(FetchError):
        asyncio.run(PublicPost().collect(ctx))


def test_queued_lookups_persist_evidence(tmp_path, monkeypatch, catalog):
    user = "Case_Sensitive"
    site = next(iter(catalog))
    profile = github_api.profile_url(site, user)
    post = "https://x.com/example/status/123"
    monkeypatch.setattr(PublicProfiles, "available", lambda self, settings: True)
    lookup = AsyncMock(return_value=[
        {"site": s, "url": github_api.profile_url(s, user), "status": (
            "invalid" if s == "Username in host" else "not_checked" if i == 1 else "possible"
        )} for i, s in enumerate(catalog)
    ])
    monkeypatch.setattr(github_api, "lookup_username", lookup)
    gitlab = github_api.aliens_lookup.profile_url("GitLab", user)
    monkeypatch.setattr(github_api.aliens_lookup, "lookup_alias", AsyncMock(return_value=[
        {"site": "GitLab", "url": gitlab, "status": "possible"},
    ]))
    article = "https://www.bbc.com/news/sample"
    quake = "https://earthquake.usgs.gov/earthquakes/eventpage/example"
    responses = {
        ("x_post", post): [{"source": post, "claim": "Public post", "data": {"url": post, "text": "Example"}}],
        ("news", "Astana"): [{"source": article, "claim": "News article", "data": {"title": "Astana"}}],
        ("quakes", ""): [{"source": quake, "claim": "Public event", "data": {"magnitude": 5.0}}],
    }
    monkeypatch.setattr(github_api, "lookup_source", AsyncMock(side_effect=lambda kind, target: responses[kind, target]))
    token = "test-token-" + "x" * 32
    auth = {"Authorization": f"Bearer {token}"}
    cfg = PublicSettings(_env_file=None, data_dir=tmp_path, admin_password="local-test-password-only",
                         api_token=token, max_findings=12)
    platform = create_app(cfg, registry_override=public_collectors(), testing=True)
    with TestClient(GitHubAPI(platform)) as client:
        cases = (
            ("sherlock", "username", user, profile), ("aliens", "username", user, gitlab),
            ("x_post", "url", post, post), ("news", "url", news_target("Astana"), article),
            ("quakes", "url", QUAKES_URL, quake), ("sherlock", "username", user, profile),
        )
        for name, kind, target, source in cases:
            job = client.post("/api/v1/investigations", headers=auth, json=dict(
                authorized=True, depth="quick", collectors=[name], target_type=kind, target=target,
            ))
            assert job.status_code == 202, job.text
            path = "/api/v1/investigations/" + job.json()["investigation_id"]
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline:
                status = client.get(path, headers=auth).json()["status"]
                if status not in {"queued", "running"}:
                    break
                time.sleep(0.1)
            assert status == ("partial" if name == "sherlock" else "completed")
            result = client.get(path + "/results", headers=auth).json()
            assert result["investigation"]["target"] == target
            observed = next(row for row in result["evidence"] if row["provider"] == name and row["source_url"] == source)
            assert observed["investigation_id"] == result["investigation"]["id"]
            if name in {"news", "quakes"}:
                assert observed["data"]["kind"] == name and observed["data"]["target"] == target
                assert observed["data"]["claim"]
            if name == "sherlock":
                data = next(r["data"] for r in result["evidence"] if r["data"]["kind"] == "summary")
                assert len(result["evidence"]) == 12 and data["counts"]["possible"] == len(catalog) - 2
                assert data["coverage"] == lookup.return_value
                assert result["investigation"]["status"] == "partial"
                assert "Unchecked sites: 1." in result["investigation"]["warnings"][-1]
        assert lookup.await_count == 2
    with TestClient(GitHubAPI(create_app(cfg, registry_override=public_collectors(), testing=True))) as restarted:
        saved = restarted.get(path + "/results", headers=auth).json()
        saved_summary = next(r["data"] for r in saved["evidence"] if r["data"]["kind"] == "summary")
        assert saved["investigation"]["status"] == "partial" and saved_summary["coverage"] == lookup.return_value
