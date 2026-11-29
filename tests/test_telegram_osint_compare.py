import asyncio
import sys
import time
from pathlib import Path
from types import ModuleType
from unittest.mock import ANY, AsyncMock, Mock

import httpx
import pytest

from telegram_agata import osint_compare, osint_server
from telegram_agata.desktop_actions import desktop_action_reply
from telegram_agata.entry import App

UUID = "01234567-89ab-4cde-8012-3456789abcde"
NATURAL = "Сравни профили по никам zalewko, zaleshko и zaleshka с моим GitHub ZaleshSultan и построй граф"


def message(text, **overrides):
    return {
        "id": 1,
        "text": text,
        "owner_typed": True,
        "sent_at": int(time.time()),
        **overrides,
    }


@pytest.fixture
def backend(monkeypatch):
    module = ModuleType("osint.profile_investigation")
    module.MAX_URLS = 1700
    module.MAX_HANDLES = 4
    module.investigate_profiles = AsyncMock(
        return_value={
            "summary": "Сравнение публичных профилей",
            "graph_html": "<html lang='ru'>Полный граф</html>",
            "comparison": {},
        }
    )
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module.investigate_profiles


def test_natural_and_command_deliver_html_from_app(tmp_path, backend):
    app = App(tmp_path, provider=AsyncMock())
    checkpoint = Mock()
    for text in (NATURAL, "/osint compare ZaleshSultan @zalewko @zaleshko @zaleshka"):
        response = asyncio.run(
            app.handle(
                {"chat_id": 10, "messages": [message(text)], "checkpoint": checkpoint}
            )
        )
        assert response["text"] == "Сравнение публичных профилей"
        path = Path(response["document_path"])
        assert path.parent == tmp_path / "exports" and path.suffix == ".html"
        assert path.read_text("utf-8") == backend.return_value["graph_html"]
    backend.assert_awaited_with(
        "ZaleshSultan", [], handles=["zalewko", "zaleshko", "zaleshka"]
    )
    assert checkpoint.call_count == 2
    app.provider.infer.assert_not_awaited()


@pytest.mark.parametrize(
    "updates",
    [
        {"indirect": True},
        {"owner_typed": False},
        {"sent_at": 1},
        {"album_id": 7},
        {"attachments": [{"kind": "image"}]},
    ],
)
def test_owner_gate_precedes_side_effects(tmp_path, backend, updates):
    response = asyncio.run(
        desktop_action_reply([message(NATURAL, **updates)], root=tmp_path)
    )
    assert "document_path" not in response and "text" in response
    backend.assert_not_awaited()


def test_long_comparison_with_explicit_urls_handles_and_report(
    tmp_path, backend, monkeypatch
):
    links = [f"https://social.example.org/profiles/candidate-{i}" for i in range(7)]
    recovered = "https://keybase.io/sample"
    reader = AsyncMock(return_value=[recovered, links[0]])
    monkeypatch.setattr(osint_server, "saved_profile_urls", reader)
    backend.return_value["summary"] = ("Строка отчёта\n" * 300) + "Последняя строка"
    text = "/osint compare Reference @Case " + " ".join([*links, UUID])
    response = asyncio.run(desktop_action_reply([message(text)], root=tmp_path))
    reader.assert_awaited_once_with([UUID], on_profiles=ANY)
    backend.assert_awaited_once_with("Reference", [*links, recovered], handles=["Case"])
    assert (
        "HTML" in response["text"] and len(response["text"].encode("utf-16-le")) <= 8192
    )
    assert (
        Path(response["document_path"]).read_text("utf-8")
        == backend.return_value["graph_html"]
    )


def test_previous_local_lookup_can_be_reused_only_in_origin_chat(
    tmp_path, backend, monkeypatch
):
    from osint import aliens_lookup

    url = aliens_lookup.profile_url("GitLab", "Mixed")
    monkeypatch.setattr(
        aliens_lookup,
        "lookup_alias",
        AsyncMock(
            return_value=[
                {"site": "GitLab", "url": url, "status": "possible"},
            ]
        ),
    )
    app = App(tmp_path, provider=AsyncMock())
    run = lambda chat, text: asyncio.run(
        app.handle({"chat_id": chat, "messages": [message(text)]})
    )
    run(22, "/osint aliens Mixed")
    follow = "Сравни эти профили с моим GitHub Reference и построй граф"
    assert "нет сохранённых результатов" in run(33, follow)["text"]
    backend.assert_not_awaited()
    response = run(22, follow)
    assert "Mixed" in response["text"] and Path(response["document_path"]).is_file()
    backend.assert_awaited_once_with("Reference", [url], handles=[])


def test_rejects_too_many_recovered_links_without_comparing_partial_set(
    tmp_path, backend, monkeypatch
):
    monkeypatch.setattr(
        osint_server,
        "saved_profile_urls",
        AsyncMock(return_value=[f"https://example.com/u{i}" for i in range(1701)]),
    )
    response = asyncio.run(
        desktop_action_reply(
            [message(f"/osint compare Reference {UUID}")], root=tmp_path
        )
    )
    assert "1701" in response["text"] and "1700" in response["text"]
    backend.assert_not_awaited()


def test_invalid_inputs_are_explained(tmp_path, backend):
    response = asyncio.run(
        desktop_action_reply(
            [message("/osint compare Reference @N bad/target")], root=tmp_path
        )
    )
    assert response["text"] == osint_compare.HELP
    backend.assert_not_awaited()


def test_saved_catalog_from_another_revision_keeps_locally_verifiable_matches(
    monkeypatch,
):
    from osint import sherlock_lookup

    monkeypatch.setattr(sherlock_lookup, "SITES", {"Known": "https://known.example/{}"})
    rows = [
        {"site": "Known", "url": "https://known.example/fixture", "status": "possible"},
        {
            "site": "Different rule",
            "url": "https://other.example/fixture",
            "status": "possible",
        },
    ]
    evidence = [
        {
            "provider": "sherlock",
            "investigation_id": UUID,
            "source_url": "https://github.com/sherlock-project/sherlock",
            "data": {
                "kind": "summary",
                "username": "fixture",
                "coverage": rows,
                "counts": {
                    "possible": 2,
                    "not_checked": 0,
                    "not_found": 0,
                    "unavailable": 0,
                    "invalid": 0,
                },
            },
        }
    ]
    summary, links = osint_server._profile_data(evidence, UUID, "sherlock", "fixture")
    assert list(links) == [rows[0]["url"]] and "1 из 2" in summary


def test_oversized_server_json_cannot_be_read_as_a_partial_report():
    response = httpx.Response(200, content=b'{"valid":true}' + b" " * 1_000_000)
    with pytest.raises(ValueError, match="1000000"):
        asyncio.run(osint_server._json_body(response))


def test_four_full_sherlock_reports_and_recent_chat_preserve_all_candidates(
    tmp_path, backend, monkeypatch
):
    from osint import sherlock_lookup

    sites = {f"Fixture {i}": f"https://s{i}.example/people/{{}}" for i in range(425)}
    monkeypatch.setattr(sherlock_lookup, "SITES", sites)
    selected = {}
    expected = []
    for i in range(4):
        ident = UUID[:-1] + str(i)
        target = str(i) * 64
        row = {
            "id": ident,
            "target": target,
            "target_type": "username",
            "collectors": ["sherlock"],
            "depth": "quick",
            "status": "completed" if i != 3 else "partial",
        }
        coverage = [
            {"site": site, "url": pattern.format(target), "status": "possible"}
            for site, pattern in sites.items()
        ]
        if row["status"] == "partial":
            coverage[-1]["status"] = "not_checked"
        expected.extend(c["url"] for c in coverage if c["status"] == "possible")
        proof = {
            "provider": "sherlock",
            "investigation_id": ident,
            "source_url": "https://github.com/sherlock-project/sherlock",
            "data": {
                "kind": "summary",
                "username": target,
                "coverage": coverage,
                "counts": {
                    "possible": len(coverage) - int(i == 3),
                    "not_checked": int(i == 3),
                    "invalid": 0,
                    "unavailable": 0,
                    "not_found": 0,
                },
            },
        }
        selected[ident] = (row, {"investigation": row, "evidence": [proof]})

    touched = []

    def respond(request):
        assert (
            request.method == "GET"
            and request.headers["authorization"] == "Bearer fixture"
        )
        ident = request.url.path.split("/")[4]
        is_result = request.url.path.endswith("/results")
        touched.append((ident, is_result))
        return httpx.Response(200, json=selected[ident][int(is_result)])

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        osint_server.httpx,
        "AsyncClient",
        lambda **kw: real_client(transport=httpx.MockTransport(respond), **kw),
    )
    monkeypatch.setattr(
        osint_server, "_config", lambda: ("https://unit.example", "fixture")
    )
    app = App(tmp_path, provider=AsyncMock())
    run = lambda text: asyncio.run(
        app.handle({"chat_id": 17, "messages": [message(text)]})
    )

    # Opening a saved report has the same large, validated candidate set as comparing a UUID directly.
    downloaded = run("/osint_server report " + next(iter(selected)))
    assert (
        Path(downloaded["document_path"]).read_text("utf-8").count("https://s") == 425
    )
    ready = osint_compare.RecentProfiles(app.state, 17).read()[0]
    assert ready["urls"] == expected[:425] and ready["ready"]

    graph = "<!doctype html><html>" + "\n".join(expected) + "</html>"
    backend.return_value.update(
        summary="Результаты сравнения\n" + "\n".join(expected), graph_html=graph
    )
    response = run("/osint compare Reference " + " ".join(selected))
    backend.assert_awaited_once_with("Reference", expected, handles=[])
    assert len(expected) == 1699
    assert Path(response["document_path"]).read_text("utf-8") == graph
    assert len(response["text"].encode("utf-16-le")) < 8000
    assert (
        "Частичный отчёт" in response["text"] and "не проверено — 1" in response["text"]
    )
    assert len(touched) == 10

    # The same user's next request can still use every cached candidate if Debian is unavailable.
    monkeypatch.setattr(osint_server, "_config", lambda: None)
    backend.reset_mock()
    recent = run("Сравни эти профили с моим GitHub Reference")
    backend.assert_awaited_once_with("Reference", expected, handles=[])
    assert "не проверено — 1" in recent["text"] and len(touched) == 10
    assert Path(recent["document_path"]).read_text("utf-8") == graph
    assert not osint_compare.RecentProfiles(app.state, 18).read()


def test_source_timeout_stores_partial_local_lookup(tmp_path, backend, monkeypatch):
    from osint import sherlock_lookup

    found = {
        "site": "Shown",
        "url": "https://profiles.example/name",
        "status": "possible",
    }
    later = {
        "site": "Slow",
        "url": "https://slow.example/name",
        "status": "not_checked",
    }
    lookup = AsyncMock(return_value=[found, later])
    monkeypatch.setattr(sherlock_lookup, "lookup_username", lookup)
    app = App(tmp_path, provider=AsyncMock())
    response = asyncio.run(
        app.handle({"chat_id": 9, "messages": [message("/osint username name")]})
    )
    assert "не проверено — 1" in response["text"]
    lookup.assert_awaited_once_with("name", timeout=315)
    recent = osint_compare.RecentProfiles(app.state, 9).read()
    assert len(recent) == 1 and recent[0]["urls"] == [found["url"]]
    response = asyncio.run(
        app.handle(
            {
                "chat_id": 9,
                "messages": [message("Сравни эти профили с моим GitHub Reference")],
            }
        )
    )
    backend.assert_awaited_once_with("Reference", [found["url"]], handles=[])
    assert "не проверено — 1" in response["text"]


def test_saved_debian_report_uses_validated_candidates_and_viewer_only(monkeypatch):
    from osint import aliens_lookup

    target = "Example"
    url = aliens_lookup.profile_url("GitLab", target)
    row = {
        "id": UUID,
        "target": target,
        "target_type": "username",
        "depth": "quick",
        "collectors": ["aliens"],
        "status": "completed",
    }
    proof = {
        "provider": "aliens",
        "investigation_id": UUID,
        "source_url": url,
        "data": {"username": target, "kind": "profile", "site": "GitLab"},
    }
    monkeypatch.setattr(
        osint_server, "_config", lambda: ("https://example.invalid", "viewer-fixture")
    )
    monkeypatch.setattr(osint_server, "_tls_verify", lambda: True)
    monkeypatch.setattr(
        osint_server,
        "_submit_token",
        Mock(side_effect=AssertionError("writing is not allowed")),
    )
    read = AsyncMock(
        side_effect=[
            row,
            {
                "investigation": row,
                "evidence": [
                    proof,
                    {**proof, "investigation_id": "another"},
                    {**proof, "source_url": "https://not-gitlab.example/"},
                ],
            },
        ]
    )
    monkeypatch.setattr(osint_server, "_get", read)
    assert asyncio.run(osint_server.saved_profile_urls([UUID])) == [url]
    assert [c.args[1:] for c in read.await_args_list] == [
        (f"/api/v1/investigations/{UUID}", "viewer-fixture"),
        (f"/api/v1/investigations/{UUID}/results", "viewer-fixture"),
    ]
    for change in (
        {"status": "running"},
        {"target_type": "url", "collectors": ["x_post"]},
    ):
        read.side_effect = [{**row, **change}]
        with pytest.raises(ValueError):
            asyncio.run(osint_server.saved_profile_urls([UUID]))


def test_real_comparison_renders_graph_in_owner_app(tmp_path, monkeypatch):
    from osint import profile_investigation as core

    monkeypatch.setattr(core.config, "OSINT_ENABLED", True)
    ref = "https://github.com/reference"
    candidate = "https://soundcloud.com/sample"

    def fixture_profile(url):
        anchor = url.casefold() == ref
        return {
            "url": url,
            "platform": "GitHub" if anchor else "SoundCloud",
            "status": "ok",
            "handle": "reference" if anchor else "sample",
            "display_name": "Public Example",
            "links": [candidate] if anchor else [],
            "limitations": [],
        }

    monkeypatch.setattr(core, "public_profile", fixture_profile)
    monkeypatch.setattr(
        core,
        "public_readme_mentions",
        AsyncMock(return_value=([], "README проверены.")),
    )
    app = App(tmp_path, provider=AsyncMock())
    request = message(f"/osint compare Reference {candidate}")
    response = asyncio.run(app.handle({"messages": [request], "chat_id": 12}))
    markup = Path(response["document_path"]).read_text("utf-8")
    assert (
        "SoundCloud" in response["text"]
        and candidate in markup
        and "README проверены." in markup
    )
    assert "<!doctype html>" in markup.lower()
    app.provider.infer.assert_not_awaited()
