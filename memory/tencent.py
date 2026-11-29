"""Read-only adapter to pinned TencentDB MemoryCore and MemoryKnowledge API v3."""

from __future__ import annotations

import http.client
import ipaddress
import json
import re
from datetime import UTC, datetime
from time import monotonic
from urllib.parse import urlsplit

from memory.models import Memory, MemorySource, MemoryType

UPSTREAM_COMMIT = "3eb5b04fcf6a19d9690467cbce0dbd515b239040"
_ASSET = re.compile(r"(?:wiki|cg)-[0-9a-z]{8}")
_SENSITIVE = re.compile(
    r"(?i)(?:\b(?:bearer|password|пароль|құпиясөз|secret|token|api[_ -]?key)\b|"
    r"\b(?:sk-|gh[pousr]_)[\w-]{8,}|[\w.+-]+@[\w.-]+\.[a-z]{2,}|-----BEGIN .*PRIVATE KEY)"
)


class TencentUnavailable(Exception):
    """Service, identity or response could not be verified."""


def _origin(url):
    parts = urlsplit(url)
    if (
        parts.scheme not in {"http", "https"}
        or parts.path not in {"", "/"}
        or parts.query
        or parts.fragment
        or parts.username is not None
        or parts.password is not None
        or not parts.hostname
        or not ipaddress.ip_address(parts.hostname).is_loopback
    ):
        raise ValueError("Tencent endpoints must be literal loopback origins")
    return parts.scheme, parts.hostname, parts.port


class TencentKnowledgeClient:
    def __init__(
        self,
        core_url,
        knowledge_url,
        *,
        gateway_key,
        knowledge_key,
        user_key,
        service_id,
        team_id,
        agent_id,
        projects,
        timeout=1.0,
    ):
        self.core, self.knowledge = _origin(core_url), _origin(knowledge_url)
        if self.core == self.knowledge:
            raise ValueError("Use distinct Core and Knowledge origins")
        for value in (gateway_key, knowledge_key, user_key):
            if not isinstance(value, str) or not re.fullmatch(r"[!-~]{1,1024}", value):
                raise ValueError("Invalid Tencent credential")
        for value in (service_id, team_id, agent_id):
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,200}", value):
                raise ValueError("Invalid Tencent scope")
        if not isinstance(projects, dict) or not 0 < timeout <= 10:
            raise ValueError("Invalid Tencent project configuration")
        self.projects = {}
        for project, assets in projects.items():
            if (
                not isinstance(project, str)
                or not project.strip()
                or not isinstance(assets, list)
                or not 1 <= len(assets) <= 8
                or any(
                    not isinstance(asset, str) or not _ASSET.fullmatch(asset)
                    for asset in assets
                )
            ):
                raise ValueError("Invalid Tencent project assets")
            name = project.strip().casefold()
            if name in self.projects:
                raise ValueError("Duplicate project")
            self.projects[name] = tuple(dict.fromkeys(assets))
        self.service_id, self.team_id, self.agent_id = service_id, team_id, agent_id
        self.gateway_key, self.knowledge_key, self.user_key = (
            gateway_key,
            knowledge_key,
            user_key,
        )
        self.timeout = timeout

    def _post(self, origin, path, body, deadline, *, challenge=False):
        headers = {
            "Content-Type": "application/json",
            "x-tdai-service-id": self.service_id,
        }
        if not challenge:
            if origin == self.core:
                headers.update(
                    {
                        "Authorization": "Bearer " + self.gateway_key,
                        "x-tdai-user-key": self.user_key,
                    }
                )
            else:
                headers["Authorization"] = "Bearer " + self.knowledge_key
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TencentUnavailable("Project search timed out")
        scheme, host, port = origin
        transport = (
            http.client.HTTPSConnection
            if scheme == "https"
            else http.client.HTTPConnection
        )
        conn = transport(host, port, timeout=remaining)
        try:
            conn.request(
                "POST", path, body=json.dumps(body).encode("utf-8"), headers=headers
            )
            response = conn.getresponse()
            if challenge:
                if response.status != 401:
                    raise TencentUnavailable(
                        "Service did not require Bearer authentication"
                    )
                return {}
            # A protected Knowledge listener accepts the key here, then its
            # required-asset validation rejects our identity-free probe.
            if (
                origin == self.knowledge
                and path == "/v3/tools/list"
                and not body
                and response.status == 400
            ):
                return {}
            if response.status != 200:
                raise TencentUnavailable("Service request rejected")
            raw = response.read(262145)
            if len(raw) > 262144:
                raise TencentUnavailable("Service response exceeded limit")
            envelope = json.loads(raw)
            if (
                not isinstance(envelope, dict)
                or envelope.get("code") != 0
                or not isinstance(envelope.get("data"), dict)
            ):
                raise TencentUnavailable("Malformed Tencent API response")
            return envelope["data"]
        except (
            OSError,
            http.client.HTTPException,
            UnicodeError,
            ValueError,
            RecursionError,
        ) as exc:
            raise TencentUnavailable("Tencent API unavailable") from exc
        finally:
            conn.close()

    def _auth_required(self, deadline):
        self._post(self.core, "/v3/meta/auth/verify", {}, deadline, challenge=True)
        self._post(self.knowledge, "/v3/tools/list", {}, deadline, challenge=True)

    def _bindings(self, assets, deadline):
        # list-with-detail checks binding visibility for the agent, whereas
        # agent/get checks whether this authenticated user may read that agent.
        principal = self._post(
            self.core, "/v3/meta/agent/get", {"agent_id": self.agent_id}, deadline
        )
        if (
            principal.get("agent_id") != self.agent_id
            or principal.get("team_id") != self.team_id
            or principal.get("status") != "active"
        ):
            return set()
        found = set()
        for offset in range(0, 10000, 100):
            page = self._post(
                self.core,
                "/v3/meta/agent-fixed-asset/list-with-detail",
                {
                    "agent_id": self.agent_id,
                    "asset_types": ["llm_wiki", "code_graph"],
                    "apply_visibility_filter": True,
                    "touch_usage": False,
                    "offset": offset,
                    "limit": 100,
                },
                deadline,
            )
            agent = page.get("agent")
            if (
                not isinstance(agent, dict)
                or agent.get("agent_id") != self.agent_id
                or agent.get("team_id") != self.team_id
                or agent.get("status") != "active"
            ):
                return set()
            items, total = page.get("items"), page.get("total")
            if not isinstance(items, list) or type(total) is not int:
                raise TencentUnavailable("Malformed binding list")
            for item in items:
                if not isinstance(item, dict) or item.get("status") != "approved":
                    continue
                asset = item.get("asset_id")
                if (
                    isinstance(asset, str)
                    and asset in assets
                    and item.get("asset_type") == self._kind(asset)
                ):
                    found.add(asset)
            if found == set(assets) or offset + 100 >= total:
                break
        return found

    @staticmethod
    def _kind(asset):
        return "llm_wiki" if asset.startswith("wiki-") else "code_graph"

    def _permitted(self, asset, deadline):
        item = self._post(
            self.core, "/v3/meta/asset/get", {"asset_id": asset}, deadline
        )
        if (
            item.get("asset_id") != asset
            or item.get("asset_type") != self._kind(asset)
            or item.get("team_id") != self.team_id
            or item.get("status") != "approved"
        ):
            return False
        if item.get("expires_at"):
            try:
                expiry = datetime.fromisoformat(item["expires_at"])
                if expiry.tzinfo is None or expiry <= datetime.now(UTC):
                    return False
            except (ValueError, TypeError, AttributeError):
                return False
        acl = self._post(
            self.core,
            "/v3/meta/acl/check",
            {
                "asset_id": asset,
                "agent_id": self.agent_id,
                "user_key": self.user_key,
                "action": "read",
            },
            deadline,
        )
        return acl.get("allowed") is True

    def _wiki_hits(self, asset, search_data, limit, deadline):
        entries = search_data.get("results")
        if not isinstance(entries, list):
            return []
        hits = []
        for entry in entries[:limit]:
            if not isinstance(entry, dict) or not isinstance(entry.get("snippet"), str):
                continue
            ref = str(entry.get("path") or "").replace("\\", "/")
            if (
                ref.startswith("wiki/")
                and ".." not in ref.split("/")
                and len(ref) <= 256
            ):
                hits.append((entry["snippet"], ref))
        if not hits:
            return []
        # Search snippets can truncate a fact mid-sentence. Follow only paths
        # returned by the same authorized asset. Windows builds may return
        # 'invalid_path' for their own hits; retain the ranked snippets then.
        pages = self._post(
            self.knowledge,
            "/v3/tools/call",
            {
                "knowledge_id": asset,
                "tool_name": "read_page",
                "params": {"refs": [ref for _, ref in hits[:5]]},
            },
            deadline,
        )
        bodies = {}
        items = pages.get("items")
        if isinstance(items, list):
            for item in items:
                if not isinstance(item, dict) or not isinstance(
                    item.get("content"), str
                ):
                    continue
                body = re.sub(
                    r"^---\r?\n.*?\r?\n---\r?\n",
                    "",
                    item["content"],
                    count=1,
                    flags=re.DOTALL,
                )
                bodies[str(item.get("ref"))] = body.strip()
        return [(bodies.get(ref) or snippet, ref) for snippet, ref in hits]

    def search(self, project, query, top_k):
        name, query = project.strip().casefold(), query.strip()
        assets = self.projects.get(name)
        limit = max(0, min(100, top_k))
        if (
            not assets
            or not query
            or not limit
            or len(query) > 256
            or _SENSITIVE.search(query)
        ):
            return []
        deadline = monotonic() + self.timeout
        self._auth_required(deadline)
        bindings = self._bindings(assets, deadline)
        results = []
        for asset in assets:
            if asset not in bindings or not self._permitted(asset, deadline):
                continue
            data = self._post(
                self.knowledge,
                "/v3/tools/call",
                {
                    "knowledge_id": asset,
                    "tool_name": "search",
                    "params": {"query": query, "limit": limit},
                },
                deadline,
            )
            hits = []
            if asset.startswith("wiki-"):
                hits = self._wiki_hits(asset, data, limit, deadline)
            elif data.get("isError") is False and isinstance(data.get("text"), str):
                hits.append((data["text"], ""))
            batch = []
            for content, reference in hits[:limit]:
                if content.strip() and not _SENSITIVE.search(content):
                    batch.append(
                        Memory(
                            None,
                            content.strip()[:1500],
                            MemoryType.PROJECT,
                            source=MemorySource.IMPORT,
                            metadata={
                                "project": name,
                                "asset_id": asset,
                                "ref": str(reference)[:256],
                                "provider": "tencent",
                                "untrusted": True,
                            },
                        )
                    )
            results.append(batch)
        # Interleave independent Wiki and CodeGraph rankings.
        unique, combined = set(), []
        for rank in range(max(map(len, results), default=0)):
            for batch in results:
                if rank < len(batch) and batch[rank].content not in unique:
                    unique.add(batch[rank].content)
                    combined.append(batch[rank])
        return combined[:limit]

    def healthy(self):
        deadline = monotonic() + self.timeout
        try:
            self._auth_required(deadline)
            caller = self._post(
                self.core, "/v3/meta/auth/verify", {"user_key": self.user_key}, deadline
            )
            self._post(self.knowledge, "/v3/tools/list", {}, deadline)
            return caller.get("valid") is True
        except TencentUnavailable:
            return False
