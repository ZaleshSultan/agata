"""Expose quick, single-source public lookups through the existing queued API."""

import json
import re
from importlib.util import find_spec
from typing import ClassVar

import aliens_lookup
import sherlock_lookup
from app.collectors.base import Collector, Finding
from app.collectors.network import FetchError
from app.collectors.public import GitHubCollector
from app.config import Settings
from app.db import Cache, Evidence, Investigation, Job
from app.main import create_app
from pydantic import Field
from sherlock_lookup import lookup_username, normalize_username, profile_url
from source_targets import QUAKES_URL, news_topic
from sqlalchemy import event, select
from starlette.responses import JSONResponse
from starred_sources import lookup_source, normalize_post

_HANDLE = r"[A-Za-z0-9][A-Za-z0-9-]{0,38}"
_ID = r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}"
_READS = {"/health/ready", "/health/live", "/api/v1/auth/me", "/api/v1/collectors"}
_START = "/api/v1/investigations"
_SHERLOCK_URL = "https://github.com/sherlock-project/sherlock"
_ALIENS_URL = "https://github.com/arxhr007/Aliens_eye"
_SHERLOCK_DEADLINE = 480
_SHERLOCK_WORKER_TIMEOUT = 510


class PublicSettings(Settings):
    # Other providers retain their short timeouts. A full Sherlock sweep gets time
    # to return partial coverage, reap its subprocess and commit evidence.
    collector_timeout: int = Field(default=_SHERLOCK_WORKER_TIMEOUT, ge=1, le=_SHERLOCK_WORKER_TIMEOUT)


def valid_target(provider, kind, value):
    if not isinstance(value, str):
        return False
    try:
        if provider in ("sherlock", "aliens"):
            return kind == "username" and normalize_username(value) == value
        if provider == "x_post":
            return kind == "url" and normalize_post(value) == value
        if provider == "news":
            return kind == "url" and bool(news_topic(value))
        if provider == "quakes":
            return kind == "url" and value == QUAKES_URL
    except ValueError:
        return False
    if provider != "github":
        return False
    if kind == "organization":
        return re.fullmatch(_HANDLE, value) is not None
    return (kind == "github_repo" and re.fullmatch(_HANDLE + r"/[A-Za-z0-9_.-]{1,100}", value) is not None
            and value.split("/")[1] not in (".", ".."))


class PublicProjects(GitHubCollector):
    target_types: ClassVar[list[str]] = ["github_repo", "organization"]
    timeout = 30
    description = "Public GitHub repositories, languages and organization project metadata."

    async def collect(self, ctx):
        if ctx.depth != "quick" or not valid_target("github", ctx.target_type, ctx.target):
            raise ValueError("Unsupported project metadata scope")
        return await super().collect(ctx)


class PublicProfiles(Collector):
    target_types: ClassVar[list[str]] = ["username"]

    def __init__(self, name):
        self.name = name
        if name == "sherlock":
            self.version = "2.0.0"
            self.timeout = _SHERLOCK_WORKER_TIMEOUT
        self.description = ("Check the pinned Sherlock public profile catalog; each site has a recorded outcome." if name == "sherlock" else
                            "Check GitLab, Chess.com and Bluesky public profile APIs with Aliens Eye.")

    def available(self, settings):
        package = "sherlock_project" if self.name == "sherlock" else "aliens_eye"
        return find_spec(package) is not None and (self.name != "sherlock" or bool(sherlock_lookup.SITES))

    async def collect(self, ctx):
        if ctx.depth != "quick" or not valid_target(self.name, ctx.target_type, ctx.target):
            raise ValueError("Invalid username")
        counts = {"possible": 0, "not_found": 0, "unavailable": 0, "invalid": 0}
        if self.name == "sherlock":
            limit, source, get_url = len(sherlock_lookup.SITES), _SHERLOCK_URL, profile_url
            deadline = min(_SHERLOCK_DEADLINE, max(0.5, ctx.settings.collector_timeout - 5))
            rows = await lookup_username(ctx.target, timeout=deadline)
            counts["not_checked"] = 0
        else:
            limit, source, get_url = 3, _ALIENS_URL, aliens_lookup.profile_url
            rows = await aliens_lookup.lookup_alias(ctx.target)
        matches = []
        coverage = []
        if not rows or len(rows) > limit:
            raise FetchError("The profile lookup did not return usable site statuses")
        seen = set()
        for row in rows:
            status, site = row["status"], row["site"]
            expected = get_url(site, ctx.target)
            if site in seen or status not in counts or row["url"] != expected or (
                expected is None and (self.name != "sherlock" or site not in sherlock_lookup.SITES
                                      or status not in ("invalid", "not_checked"))
            ):
                raise FetchError("The profile lookup returned an unexpected site or status")
            seen.add(site)
            counts[status] += 1
            if self.name == "sherlock":
                coverage.append({"site": site, "url": expected, "status": status})
            if status == "possible" and len(matches) < ctx.settings.max_findings - 1:
                matches.append(Finding(
                    title=f"Possible username match on {site}",
                    summary="The public profile responded to this username check. Ownership requires independent evidence.",
                    source_url=expected, entity_type="profile", entity_value=expected,
                    relationship="possible_username_match", confidence=0.35, inferred=True,
                    verification="unverified_association", data={"kind": "profile", "username": ctx.target, "site": site},
                ))
        data = {"kind": "summary", "username": ctx.target, "counts": counts}
        if self.name == "sherlock":
            if seen != set(sherlock_lookup.SITES):
                raise FetchError("Sherlock omitted a catalog site from its coverage")
            data.update(coverage=coverage, catalog=sherlock_lookup.catalog_coverage())
        summary = Finding(
            title=f"{self.name} lookup coverage", summary="Per-site results for the requested username.",
            source_url=source, entity_type="username", entity_value=ctx.target, confidence=1,
            type="collection_summary", data=data,
        )
        return [summary, *matches]


class PublicPost(Collector):
    name = "x_post"
    target_types: ClassVar[list[str]] = ["url"]
    description = "Read the public X post at one exact permalink via FxTwitter."

    async def collect(self, ctx):
        if ctx.depth != "quick" or not valid_target(self.name, ctx.target_type, ctx.target):
            raise ValueError("Invalid public X permalink")
        try:
            rows = await lookup_source(self.name, ctx.target)
        except ValueError as exc:
            raise FetchError(str(exc)) from exc
        if not rows:
            return []
        row = rows[0]
        data = row["data"]
        if len(rows) != 1 or row["source"] != ctx.target or data.get("url") != ctx.target:
            raise FetchError("The public post provider returned a different permalink")
        return [Finding(
            title="Public X post", summary=row["claim"], source_url=ctx.target, entity_type="url",
            entity_value=ctx.target, confidence=0.9, data={**data, "kind": "post", "target": ctx.target},
        )]


class PublicFeed(Collector):
    target_types: ClassVar[list[str]] = ["url"]

    def __init__(self, name):
        self.name = name
        self.description = ("Read the latest public news reports matching a topic via GDELT or BBC World."
                            if name == "news" else "Read earthquakes of magnitude 4.5+ from the USGS daily feed.")

    async def collect(self, ctx):
        if ctx.depth != "quick" or not valid_target(self.name, ctx.target_type, ctx.target):
            raise ValueError("Invalid feed target")
        topic = news_topic(ctx.target) if self.name == "news" else ""
        try:
            rows = await lookup_source(self.name, topic)
        except ValueError as exc:
            raise FetchError(str(exc)) from exc
        entity_type = "article" if self.name == "news" else "event"
        return [Finding(
            title=row["claim"][:500], summary=row["claim"], source_url=row["source"], entity_type=entity_type,
            entity_value=row["source"], relationship="reported_in_feed", confidence=0.9,
            data={**row["data"], "kind": self.name, "target": ctx.target, "claim": row["claim"]},
        ) for row in rows]


def public_collectors():
    sources = (PublicProjects(), PublicProfiles("sherlock"), PublicProfiles("aliens"), PublicPost(),
               PublicFeed("news"), PublicFeed("quakes"))
    return {item.name: item for item in sources}


def permitted(data):
    if not isinstance(data, dict):
        return False
    sources = data.get("collectors")
    return (isinstance(sources, list) and len(sources) == 1 and data.keys() <= {
        "authorized", "target", "target_type", "depth", "collectors", "source_preferences", "report_format"
    } and data.get("authorized") is True and data.get("depth") == "quick"
        and data.get("source_preferences", []) in ([], sources) and data.get("report_format", "markdown") == "markdown"
        and valid_target(sources[0], data.get("target_type"), data.get("target")))


def _finalize_sherlock_coverage(session, _flush_context, _instances):
    """Keep the native job and its report consistent when the catalog deadline expires."""
    for item in (*session.new, *session.dirty):
        if isinstance(item, Cache) and item.payload:
            first = item.payload[0]
            if first.get("source_url") == _SHERLOCK_URL and first.get("data", {}).get("counts", {}).get("not_checked"):
                item.expires_at = 0
        elif isinstance(item, Investigation) and item.collectors == ["sherlock"] and item.status == "completed":
            data = session.scalar(select(Evidence.data).where(
                Evidence.investigation_id == item.id, Evidence.provider == "sherlock",
                Evidence.type == "collection_summary", Evidence.source_url == _SHERLOCK_URL,
            ).limit(1))
            not_checked = (data or {}).get("counts", {}).get("not_checked", 0)
            if not_checked:
                item.status = "partial"
                item.warnings = [*item.warnings, f"Sherlock deadline reached. Unchecked sites: {not_checked}."]
                job = session.scalar(select(Job).where(Job.investigation_id == item.id))
                if job is not None:
                    job.status = "partial"


class GitHubAPI:
    def __init__(self, platform):
        self.platform = platform
        # Scope the terminal-state hook to sessions opened by this instance of the
        # platform, including its background worker and its persistent cache.
        event.listen(platform.state.db.session, "before_flush", _finalize_sherlock_coverage)

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            return await self.platform(scope, receive, send)
        path = scope.get("path", "")
        method = scope.get("method", "")
        if scope.get("type") != "http" or scope.get("query_string"):
            return await JSONResponse({"error":"unknown endpoint"}, 404)(scope, receive, send)
        if method == "GET" and (path in _READS or re.fullmatch(_START + "/" + _ID + r"(?:/results)?", path)):
            return await self.platform(scope, receive, send)
        if path != _START or method != "POST":
            return await JSONResponse({"error":"unknown endpoint"}, 404)(scope, receive, send)
        # Keep the project's native parser, bearer role checks, queue and audit. Limit the original body first.
        body = bytearray()
        while True:
            event = await receive()
            if event["type"] != "http.request":
                return
            if len(body) + len(event["body"]) > 4096:
                return await JSONResponse({"error":"payload too large"}, 413)(scope, receive, send)
            body.extend(event["body"])
            if not event.get("more_body"):
                break
        try:
            accepted = permitted(json.loads(body))
        except (ValueError, RecursionError):
            accepted = False
        if not accepted:
            return await JSONResponse({"error":"unsupported collector or target"}, 422)(scope, receive, send)
        request_bytes = bytes(body)
        replayed = False

        async def replay():
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type":"http.request", "body":request_bytes, "more_body":False}
            return await receive()

        return await self.platform(scope, replay, send)


app = GitHubAPI(create_app(PublicSettings(), registry_override=public_collectors()))
