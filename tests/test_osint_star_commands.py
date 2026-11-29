import asyncio
import time
from unittest.mock import AsyncMock

import pytest

from osint.source_targets import QUAKES_URL, news_target
from telegram_agata import osint_server
from telegram_agata.desktop_actions import desktop_action_reply, server_args


def test_new_commands_respect_owner_and_nick_case(monkeypatch):
    from telegram_agata import osint_sources

    read = AsyncMock(return_value="Результат")
    monkeypatch.setattr(osint_sources, "source_reply", read)
    item = {
        "text": "/osint username Mixed.Case",
        "owner_typed": True,
        "sent_at": int(time.time()),
    }
    assert asyncio.run(desktop_action_reply([item])) == {"text": "Результат"}
    read.assert_awaited_once_with("username", "Mixed.Case")
    for updates in ({"owner_typed": False}, {"indirect": True}, {"sent_at": 0}):
        assert asyncio.run(desktop_action_reply([{**item, **updates}])) != {
            "text": "Результат"
        }
    assert read.await_count == 1
    assert server_args("/osint_server username Mixed.Case") == "username Mixed.Case"


@pytest.mark.parametrize(
    ("cmd", "raw", "kind", "target", "provider"),
    [
        ("username", "Mixed.Case", "username", "Mixed.Case", "sherlock"),
        (
            "post",
            "https://x.com/NASA/status/123456",
            "url",
            "https://x.com/nasa/status/123456",
            "x_post",
        ),
        ("aliens", "@MixedCase", "username", "MixedCase", "aliens"),
        ("news", "Казахстан наука", "url", news_target("Казахстан наука"), "news"),
        ("quakes", "", "url", QUAKES_URL, "quakes"),
    ],
)
def test_new_server_scope_must_match_collector_and_target(
    cmd, raw, kind, target, provider
):
    assert osint_server._target(cmd, raw) == (kind, target)
    row = {
        "id": "test",
        "target_type": kind,
        "target": target,
        "depth": "quick",
        "collectors": [provider],
    }
    assert osint_server._scope(row, "test") == (kind, target, provider)
    assert osint_server._scope({**row, "collectors": ["github"]}, "test") is None


def test_sherlock_report_excludes_unrelated_profile_links():
    from osint.sherlock_lookup import profile_url

    nick = "MixedCase"
    source = profile_url("Keybase", nick)
    assert source
    summary = {
        "investigation_id": "test",
        "provider": "sherlock",
        "source_url": "https://github.com/sherlock-project/sherlock",
        "data": {
            "kind": "summary",
            "username": nick,
            "counts": {"possible": 1, "not_found": 0, "invalid": 0, "unavailable": 2},
        },
    }
    item = {
        **summary,
        "source_url": source,
        "data": {"kind": "profile", "site": "Keybase", "username": nick},
    }
    lines = osint_server._source_evidence(
        [
            summary,
            item,
            {**item, "source_url": "https://unrelated.invalid"},
            {**item, "data": {**item["data"], "username": "other"}},
        ],
        "test",
        "sherlock",
        nick,
    )
    result = "\n".join(lines)
    assert result.count(source) == 1 and "unavailable" not in result
    assert "недоступно — 2" in result and "unrelated" not in result


def test_sherlock_report_reads_all_matches_from_coverage(monkeypatch):
    from osint import sherlock_lookup

    sites = {f"site{i}": f"https://site{i}.example/{{}}" for i in range(40)}
    monkeypatch.setattr(sherlock_lookup, "SITES", sites)
    monkeypatch.setattr(
        sherlock_lookup,
        "profile_url",
        lambda site, name: sites.get(site, "").format(name),
    )
    name = "Fixture"
    rows = [
        {"site": site, "status": "possible", "url": template.format(name)}
        for site, template in sites.items()
    ]
    rows[-1]["status"] = "not_checked"
    rows[-2]["url"] = "https://unrelated.example/Fixture"
    summary = {
        "investigation_id": "test",
        "provider": "sherlock",
        "source_url": "https://github.com/sherlock-project/sherlock",
        "data": {
            "kind": "summary",
            "username": name,
            "coverage": rows,
            "counts": {
                "possible": 39,
                "not_found": 0,
                "unavailable": 0,
                "invalid": 0,
                "not_checked": 1,
            },
        },
    }
    duplicate = {
        **summary,
        "source_url": rows[0]["url"],
        "data": {"kind": "profile", "username": name, "site": rows[0]["site"]},
    }
    result = "\n".join(
        osint_server._source_evidence([duplicate, summary], "test", "sherlock", name)
    )
    assert result.count("https://") == 38 and rows[37]["url"] in result
    assert "не проверено — 1" in result and "unrelated" not in result


def test_long_sherlock_reply_attaches_all_links(tmp_path, monkeypatch):
    from pathlib import Path

    from telegram_agata import osint_sources

    content = "Sherlock · Fixture\n" + "\n".join(
        f"https://site{i}.example/Fixture" for i in range(200)
    )
    monkeypatch.setattr(osint_sources, "source_reply", AsyncMock(return_value=content))
    request = {
        "text": "/osint username Fixture",
        "owner_typed": True,
        "sent_at": int(time.time()),
    }
    reply = asyncio.run(desktop_action_reply([request], root=tmp_path))
    path = Path(reply["document_path"])
    assert (
        path.parent == tmp_path / "exports"
        and path.read_text(encoding="utf-8") == content
    )


def test_news_evidence_is_tied_to_the_exact_query():
    target = news_target("earth science")
    item = {
        "provider": "news",
        "investigation_id": "test",
        "source_url": "https://www.bbc.com/article",
        "data": {
            "kind": "news",
            "target": target,
            "claim": "A public headline (BBC World RSS)",
        },
    }
    lines = osint_server._source_evidence(
        [
            item,
            {**item, "data": {**item["data"], "target": news_target("space")}},
            {**item, "source_url": "file:///other"},
            {**item, "provider": "x_post"},
        ],
        "test",
        "news",
        target,
    )
    assert lines == ["A public headline (BBC World RSS)\nhttps://www.bbc.com/article"]
    row = {
        "id": "test",
        "target_type": "url",
        "collectors": ["news"],
        "depth": "quick",
        "target": target.replace("api.gdeltproject.org", "unrelated.org"),
    }
    assert osint_server._scope(row, "test") is None
