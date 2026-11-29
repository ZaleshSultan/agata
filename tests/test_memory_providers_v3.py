from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import pytest

from memory.manager import MemoryManager
from memory.models import Memory, MemorySource, MemoryType
from memory.providers import (
    HybridMemoryProvider,
    MemoryProvider,
    NativeMemoryProvider,
    TencentMemoryProvider,
)
from memory.repository import MemoryRepository
from memory.tencent import TencentUnavailable


def provider(tmp_path):
    return NativeMemoryProvider(
        MemoryManager(MemoryRepository(tmp_path / "memory.db"), embedder=lambda _: None)
    )


def remote(native):
    return TencentMemoryProvider(
        "http://127.0.0.1:18420",
        "http://127.0.0.1:18421",
        gateway_key="synthetic-core",
        knowledge_key="synthetic-knowledge",
        user_key="synthetic-user",
        agent_id="agent",
        team_id="team",
        service_id="fixture",
        projects={"Agata": ["wiki-12345678", "cg-12345678"]},
        native=native,
    )


def test_project_filter_precedes_limit_and_supports_old_rows(tmp_path):
    native = provider(tmp_path)
    repo = native.manager.repository
    old = repo.create(
        Memory(None, "Agata uses pytest for testing.", MemoryType.PROJECT)
    )
    tagged = repo.create(
        Memory(
            None,
            "Run pytest with local fixtures.",
            MemoryType.PROJECT,
            metadata={"project": "Agata"},
        )
    )
    for i in range(110):
        repo.create(
            Memory(
                None,
                f"Agata pytest template {i}",
                MemoryType.PROJECT,
                metadata={"project": "Other"},
            )
        )
    repo.create(
        Memory(
            None,
            "Agata pytest expired",
            MemoryType.PROJECT,
            expires_at=(datetime.now(UTC) - timedelta(seconds=1)).isoformat(),
        )
    )
    repo.create(
        Memory(
            None,
            "Agata fictional pytest",
            MemoryType.PROJECT,
            metadata={"group": "fiction"},
        )
    )
    assert {m.id for m in native.get_project_context("Agata", "pytest")} == {
        old.id,
        tagged.id,
    }
    assert {m.id for m in native.get_project_context("Agata")} == {old.id, tagged.id}
    assert not native.get_project_context("Agata", "nohits")
    assert isinstance(native, MemoryProvider)


def test_remote_channels_use_current_binding_and_user_acl(tmp_path, monkeypatch):
    native = provider(tmp_path)
    tencent = remote(native)
    hybrid = HybridMemoryProvider(native, tencent)
    asset, cg = tencent.client.projects["agata"]
    agent = {"agent_id": "agent", "team_id": "team", "status": "active"}
    items = [
        {"asset_id": asset, "asset_type": "llm_wiki", "status": "approved"},
        {"asset_id": cg, "asset_type": "code_graph", "status": "approved"},
    ]
    granted, calls = {asset, cg}, []

    def post(origin, path, body, deadline, **kwargs):
        calls.append((origin, path, body))
        if kwargs.get("challenge"):
            return {}
        if path.endswith("agent/get"):
            return agent
        if path.endswith("list-with-detail"):
            assert body["agent_id"] == "agent" and body["apply_visibility_filter"]
            return {"agent": agent, "items": items, "total": len(items)}
        if path.endswith("asset/get"):
            return dict(
                next(i for i in items if i["asset_id"] == body["asset_id"]),
                team_id="team",
            )
        if path.endswith("acl/check"):
            assert body["user_key"] == "synthetic-user" and body["agent_id"] == "agent"
            return {"allowed": body["asset_id"] in granted}
        assert path == "/v3/tools/call" and "user_key" not in body
        if body["knowledge_id"] == cg:
            return {"isError": False, "text": "Project function dispatch at worker.py."}
        if body["tool_name"] == "read_page":
            return {
                "items": [
                    {
                        "ref": "wiki/start.md",
                        "content": "---\ntitle: Wiki\n---\nShared project fact.",
                    }
                ]
            }
        return {"results": [{"snippet": "Shared proj", "path": "wiki/start.md"}]}

    monkeypatch.setattr(tencent.client, "_post", post)
    assert isinstance(hybrid, MemoryProvider) and isinstance(tencent, MemoryProvider)
    assert not hybrid.get_project_context("Other", "summary")
    assert not hybrid.get_project_context("Agata", "password abc")
    hybrid.remember(
        "My private preference.",
        MemoryType.PREFERENCE,
        source=MemorySource.USER_EXPLICIT,
    )
    assert hybrid.get_preferences()[0].content == "My private preference."
    hybrid.recall("private")
    assert not calls
    assert [m.content for m in hybrid.get_project_context("Agata", "project")] == [
        "Shared project fact.",
        "Project function dispatch at worker.py.",
    ]
    ident = native.remember(
        "Shared project fact.", MemoryType.PROJECT, metadata={"project": "Agata"}
    ).id
    hybrid.forget(ident)
    assert [m.content for m in hybrid.get_project_context("Agata", "project")] == [
        "Project function dispatch at worker.py."
    ]
    granted.clear()
    calls.clear()
    assert not hybrid.get_project_context("Agata", "project")
    assert all(p != "/v3/tools/call" for _, p, _ in calls)
    granted.add(asset)
    agent["team_id"] = "different-team"
    assert not hybrid.get_project_context("Agata", "project")


def test_outage_unprotected_and_public_services(tmp_path, monkeypatch):
    from memory.tencent import _origin

    for url in (
        "https://example.org",
        "http://127.0.0.1.attacker.test",
        "http://user@127.0.0.1",
        "http://127.0.0.1/v3",
        "http://0.0.0.0",
        "ftp://127.0.0.1",
    ):
        with pytest.raises(ValueError):
            _origin(url)
    native = provider(tmp_path)
    tencent = remote(native)
    hybrid = HybridMemoryProvider(native, tencent)
    row = native.remember("Agata recovery configuration.", MemoryType.PROJECT)
    monkeypatch.setattr(tencent.client, "_post", Mock(side_effect=TencentUnavailable()))
    assert [m.id for m in hybrid.get_project_context("Agata", "recovery")] == [row.id]
    assert [m.id for m in tencent.get_project_context("Agata", "recovery")] == [row.id]
    assert hybrid.healthcheck() == {
        "provider": "hybrid",
        "ok": True,
        "native": native.healthcheck(),
        "tencent": {"provider": "tencent", "ok": False},
    }
    unguarded = Mock()
    unguarded.return_value.getresponse.return_value.status = 200
    monkeypatch.setattr("memory.tencent.http.client.HTTPConnection", unguarded)
    fresh = remote(native)
    assert not fresh.healthcheck()["ok"]
    assert unguarded.call_count == 1
    sent = unguarded.return_value.request.call_args
    assert (
        "Authorization" not in sent.kwargs["headers"] and sent.kwargs["body"] == b"{}"
    )


def test_stdio_project_scope_cannot_be_chosen_by_request():
    from scripts.project_knowledge_mcp import ProjectSession

    client = Mock(projects={"lifeos": ["wiki-12345678"]})
    client.search.return_value = [
        Memory(
            None,
            "Design note.",
            metadata={
                "asset_id": "wiki-12345678",
                "ref": "wiki/note.md",
                "ignored": "unpublished",
            },
        )
    ]
    s = ProjectSession(client)

    def rpc(method, **params):
        return s.answer({"jsonrpc": "2.0", "id": 4, "method": method, "params": params})

    assert "error" in rpc("tools/list")
    assert (
        rpc("initialize", protocolVersion="2025-11-25")["result"]["serverInfo"]["name"]
        == "agata-project-knowledge"
    )
    assert s.answer({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    tools = rpc("tools/list")["result"]["tools"]
    assert len(tools) == 1 and tools[0]["inputSchema"]["properties"]["project"][
        "enum"
    ] == ["lifeos"]
    name = tools[0]["name"]
    for args in (
        {"project": "agata", "query": "summary"},
        {"project": "lifeos", "query": "summary", "agent_id": "other"},
        {"project": "lifeos", "query": "summary", "path": "/etc/passwd"},
    ):
        assert "error" in rpc("tools/call", name=name, arguments=args)
    assert "error" in rpc("tools/call", name="forget", arguments={})
    assert "error" in rpc("resources/read", uri="file:///memory.db")
    client.search.assert_not_called()
    ok = rpc(
        "tools/call", name=name, arguments={"project": "lifeos", "query": "design"}
    )
    assert "Design note." in str(ok) and "unpublished" not in str(ok)
    client.search.assert_called_once_with("lifeos", "design", 5)
