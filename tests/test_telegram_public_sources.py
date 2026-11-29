"""Offline boundary tests. All HTTP exchanges and DNS responses are fixtures."""
import asyncio
import json
import socket
import time
from contextlib import contextmanager
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest

from osint.context import InvestigationContext
from osint.executor import Executor
from osint.limits import BudgetExceeded, InvestigationLimits
from osint.models import AssertionStatus, CollectorOutcome, Entity, EntityType, Evidence, Observation
from osint.storage import InvestigationStorage
from telegram_agata import public_sources, search


class Body(httpx.AsyncByteStream):
    def __init__(self, *chunks):
        self.chunks = chunks

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk


def reply(status=200, body=b"", kind="text/html", **headers):
    return httpx.Response(status, headers={"Content-Type": kind, **headers}, stream=Body(body))


def investigation(max_requests=4, max_pages=4):
    return InvestigationContext("fixture", "domain", "quick", InvestigationLimits(
        max_requests=max_requests, max_pages=max_pages, max_runtime_seconds=25, max_ai_calls=0,
    ))


@contextmanager
def offline(handler, addresses):
    """Record each resolver and HTTP call without opening a network socket."""
    original = httpx.AsyncClient
    requests = []

    def serve(request):
        requests.append(request)
        return handler(request)

    async def lookup(host, port, **kwargs):
        return [(socket.AF_INET6 if ":" in ip else socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port))
                for ip in addresses[host]]

    def factory(**kwargs):
        return original(transport=httpx.MockTransport(serve), **kwargs)

    with patch.object(httpx, "AsyncClient", side_effect=factory), patch.object(
        asyncio.get_running_loop(), "getaddrinfo", new_callable=AsyncMock, side_effect=lookup
    ) as resolver:
        yield requests, resolver


def test_validate_every_address_before_any_http():
    async def run():
        for address in ("127.0.0.1", "::1", "10.0.0.1", "169.254.12.34", "100.64.0.1", "ff02::1", "fec0::1"):
            assert not public_sources.public_ip(address)
        with offline(lambda request: pytest.fail("unexpected HTTP"), {"fixture.test": ["1.1.1.1", "::1"]}) as (requests, _):
            async with httpx.AsyncClient() as client:
                with pytest.raises(ValueError):
                    await public_sources.fetch(client, "https://fixture.test", investigation())
            assert requests == []
    asyncio.run(run())


def test_desktop_site_validates_dns_redirect_and_anonymous_access():
    from telegram_agata.desktop_site import public_page
    async def run():
        for target in ("file:///C:/readme.txt", "http://example.org", "https://localhost/",
                       "https://user:pass@example.org/", "https://example.org/?api_key=value",
                       "https://example.org/#access_token=value", "https://example.org:444/"):
            with offline(lambda request: pytest.fail("unexpected HTTP"), {}) as (_, dns):
                with pytest.raises(ValueError):
                    await public_page(target)
                dns.assert_not_awaited()
        dns = {"example.org":["1.1.1.1"], "other.example.org":["8.8.8.8"], "restricted.example.org":["127.0.0.1"]}
        with offline(lambda req: reply(302, location="https://restricted.example.org/"), dns) as (requests, _):
            with pytest.raises(ValueError):
                await public_page("https://example.org/")
            assert len(requests) == 1 and requests[0].url.host == "1.1.1.1"
        with offline(lambda req: reply(401), dns):
            with pytest.raises(ValueError):
                await public_page("https://example.org/Private")
        with offline(lambda req: reply(302, **{"location":"https://other.example.org/Upper", "set-cookie":"sid=unused"})
                     if req.url.host == "1.1.1.1" else reply(), dns) as (requests, _):
            assert await public_page("https://example.org/") == "https://other.example.org/Upper"
            assert requests[1].extensions["sni_hostname"] == "other.example.org"
            assert not any("Authorization" in r.headers or "Cookie" in r.headers for r in requests)
    asyncio.run(run())


def test_pin_verified_addresses_and_revalidate_redirects():
    async def run():
        addresses = {"first.test":["1.1.1.1"], "second.test":["8.8.8.8"], "restricted.test":["::1"]}
        def respond(request):
            nxt = {"first.test":"https://second.test/next", "second.test":"https://restricted.test/"}
            return reply(302, location=nxt[request.headers["host"]])
        ctx = investigation()
        with offline(respond, addresses) as (requests, dns):
            async with httpx.AsyncClient() as client:
                with pytest.raises(ValueError):
                    await public_sources.fetch(client, "https://first.test/", ctx)
            assert [call.args[0] for call in dns.await_args_list] == list(addresses)
            assert [r.url.host for r in requests] == ["1.1.1.1", "8.8.8.8"]
            assert [r.extensions["sni_hostname"] for r in requests] == ["first.test", "second.test"]
            assert ctx.budget.pages == 3 and ctx.budget.requests == 3
    asyncio.run(run())


def test_redirect_page_request_and_body_limits():
    async def run():
        with offline(lambda req: reply(302, location="/next"), {"fixture.test":["1.1.1.1"]}) as (requests, _):
            async with httpx.AsyncClient() as client:
                url = "https://fixture.test/"
                with pytest.raises(ValueError, match="переадресаций"):
                    await public_sources.fetch(client, url, investigation(), max_redirects=1)
                assert len(requests) == 2
                for ctx in (investigation(max_requests=1), investigation(max_pages=1)):
                    with pytest.raises(BudgetExceeded):
                        await public_sources.fetch(client, url, ctx)
                    assert ctx.budget.requests == ctx.budget.pages == 1
        with offline(lambda req: reply(body=b"x" * 1_200_001), {"fixture.test":["1.1.1.1"]}):
            async with httpx.AsyncClient() as client:
                with pytest.raises(ValueError, match="размер"):
                    await public_sources.fetch(client, "https://fixture.test/", investigation())
    asyncio.run(run())


def test_repository_evidence_keeps_public_project_metrics(tmp_path):
    async def run():
        obj = {"full_name":"example/repo", "archived": False, "stargazers_count": 3,
               "license": {"spdx_id": "MIT"}, "topics": ["fixture"], "forks_count": 0, "email":"UNUSED"}
        with offline(lambda req: reply(body=json.dumps(obj).encode(), kind="application/json"),
                     {"api.github.com":["1.1.1.1"]}):
            out = await public_sources.investigate(tmp_path, "example/repo", "repository", "quick")
        assert out["status"] == "success"
        claim = json.loads(out["data"][0]["claim"])
        assert {key:claim[key] for key in ("archived","license","topics","stargazers_count","forks_count")} == {
            "archived": False, "license":"MIT", "topics":["fixture"], "stargazers_count":3, "forks_count":0}
        assert "email" not in claim
    asyncio.run(run())


def test_budget_preserves_partial_report_and_source(tmp_path):
    async def run():
        with offline(lambda req: reply(body=b'{"full_name":"invented/repository"}', kind="application/json"),
                     {"api.github.com":["1.1.1.1"]}) as (requests, _), patch.object(
                         public_sources, "InvestigationLimits", return_value=InvestigationLimits(max_requests=1)
                     ):
            out = await public_sources.investigate(tmp_path, "invented/repository", "repository", "standard")
            assert len(requests) == 1 and out["status"] == "partial"
            record = out["data"][0]
            report = out["report"].read_text(encoding="utf-8")
            assert record["source"] in report and record["retrieved_at"] in report
            assert "/languages" in report and "budget exhausted" in report
            assert "Insufficient evidence" in report
    asyncio.run(run())


def test_cancelling_job_stops_reader_and_closes_http(tmp_path):
    async def run():
        started, closed = asyncio.Event(), asyncio.Event()

        class Pending(httpx.AsyncByteStream):
            async def __aiter__(self):
                started.set()
                await asyncio.Event().wait()
                yield b""

            async def aclose(self):
                closed.set()

        def respond(request):
            return httpx.Response(200, headers={"Content-Type":"application/json"}, stream=Pending())
        with offline(respond, {"api.github.com":["1.1.1.1"]}) as (requests, _):
            job = asyncio.create_task(public_sources.investigate(tmp_path, "invented/repo", "repository", "standard"))
            await asyncio.wait_for(started.wait(), 1)
            job.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(job, 1)
            assert len(requests) == 1 and closed.is_set()
    asyncio.run(run())


def test_redirected_json_keeps_its_actual_origin(tmp_path):
    async def run():
        def respond(request):
            if request.headers["host"] == "api.github.com":
                return reply(302, location="https://other.test/copied")
            return reply(body=b'{"login":"fixture","html_url":"https://other.test/fixture"}',kind="application/json")
        with offline(respond, {"api.github.com":["1.1.1.1"], "other.test":["8.8.8.8"]}):
            out = await public_sources.investigate(tmp_path, "fixture", "profile", "quick")
        assert out["status"] == "success" and out["data"][0]["source"] == "https://other.test/copied"
        assert "returned by GitHub" not in out["report"].read_text(encoding="utf-8")
    asyncio.run(run())


def test_persist_duplicate_observations_evidence_errors_and_uncertainty(tmp_path):
    ctx = investigation()
    original = ctx.add_entity(Entity(EntityType.USERNAME,"Fixture"))
    executor = Executor()
    proofs = []
    for n in range(2):
        duplicate = Entity(EntityType.USERNAME,"fixture")
        proof = Evidence(f"Fixture observation {n}", source_url=f"https://observed.test/{n}")
        duplicate.evidence_ids.append(proof.id)
        proofs.append(proof)
        observation = Observation(duplicate.id, proof.claim, evidence_ids=[proof.id])
        executor.apply(ctx, CollectorOutcome("fixture", True, [duplicate], [proof], [observation]))
    ctx.add_observation(Observation(original.id, "Association unknown", AssertionStatus.UNVERIFIED, source="scope policy"))
    ctx.errors.append("fixture source unavailable")
    folder = InvestigationStorage(tmp_path).save(ctx)
    observations = json.loads((folder/"observations.json").read_text(encoding="utf-8"))
    assert len(ctx.entities) == 1 and len(observations) == 3
    assert {item["subject_id"] for item in observations} == {original.id}
    assert set(original.evidence_ids) == {proof.id for proof in proofs}
    assert {key for item in observations for key in item["evidence_ids"]} == set(original.evidence_ids)
    report = (folder/"report.md").read_text(encoding="utf-8")
    for proof in proofs:
        assert f"{proof.source_url} ({proof.collected_at})" in report
    assert "Association unknown" in report.split("## Insufficient evidence")[1]
    assert "scope policy" in report
    assert "fixture source unavailable" in report.split("## Unavailable sources and errors")[1]


def test_search_returns_only_bounded_unverified_snippets_and_never_visits_links():
    async def run():
        def row(href, title):
            return f'<div class="result"><a class="result__a" href="{href}">{title}</a><p class="result__snippet">fixture extract</p></div>'
        html = row("https://[","Broken") + "".join(row(f"https://fixture.test/{n}",f"Result {n}") for n in range(12))
        with offline(lambda req: reply(body=html.encode()), {}) as (requests, _):
            out = await search.search("test")
            assert out["status"] == "success" and len(out["data"]) == search.web_search.MAX_RESULTS
            assert out["data"][0]["title"] == "Result 0" and "не проверено" in out["detail"]
            assert len(requests) == 1 and requests[0].url.host == "html.duckduckgo.com"
        for response in (reply(body=b"x"*1_000_001), reply(body=b"fixture", **{"content-encoding":"gzip"})):
            with offline(lambda req: response, {}):
                assert (await search.search("test"))["status"] == "unavailable"
    asyncio.run(run())


def test_search_wall_clock_timeout_closes_pending_read():
    async def run():
        closed = asyncio.Event()

        class SlowBody(httpx.AsyncByteStream):
            async def __aiter__(self):
                await asyncio.Event().wait()
                yield b""

            async def aclose(self):
                closed.set()

        real_timeout = asyncio.timeout
        response = httpx.Response(200, stream=SlowBody())
        with offline(lambda req: response, {}), patch.object(
            search.asyncio, "timeout", side_effect=lambda seconds: real_timeout(0.02)
        ):
            result = await asyncio.wait_for(search.search("test"), 1)
        assert result["status"] == "unavailable" and closed.is_set()
    asyncio.run(run())


def test_owner_image_clue_is_unverified_evidence(tmp_path):
    async def run():
        async def describe_pixels():
            return "На табличке видна надпись TEST."

        with offline(lambda request: reply(body=b"<title>Fixture</title>"),{"fixture.test":["1.1.1.1"]}):
            result=await public_sources.investigate(tmp_path,"fixture.test","domain","quick",("fixture-image",describe_pixels))
        assert result["data"][-1]["verification"]=="unverified"
        report=result["report"].read_text(encoding="utf-8")
        assert "telegram-attachment:fixture-image" in report.split("## Insufficient evidence")[-1]
    asyncio.run(run())


def test_site_report_reads_one_public_head_and_pinned_dns(tmp_path):
    from telegram_agata.desktop_actions import desktop_action_reply

    tls = Mock()
    tls.version.return_value = "TLSv1.3"
    tls.getpeercert.return_value = {"notAfter": "Dec 13 23:59:59 2027 GMT"}
    stream = Mock()
    stream.get_extra_info.return_value = tls
    body = json.dumps({"Status": 0, "Answer": [
        {"name": "example.org.", "type": 2, "data": "a.iana-servers.net."},
        {"name": "other.example.org.", "type": 2, "data": "wrong.example.org."},
    ]}).encode()

    def handler(request):
        if request.headers["Host"] == "dns.google":
            return reply(body=body, kind="application/json")
        response = reply(302, location="https://somewhere-else.example.org",
                         **{"strict-transport-security": "max-age=1", "set-cookie": "secret=session"})
        response.extensions["network_stream"] = stream
        return response

    async def run():
        item = {"text": "/osint site example.org", "owner_typed": True, "sent_at": int(time.time())}
        with offline(handler, {"dns.google": ["8.8.8.8"], "example.org": ["1.1.1.1"]}) as (reqs, _):
            result = await desktop_action_reply([item], root=tmp_path)
            for override in ({"owner_typed": False}, {"indirect": True}, {"sent_at": 0}):
                assert await desktop_action_reply([{**item, **override}], root=tmp_path) != result
        assert sorted(r.method for r in reqs) == ["GET", "HEAD"]
        head = next(r for r in reqs if r.method == "HEAD")
        assert head.url.host == "1.1.1.1" and head.extensions["sni_hostname"] == "example.org"
        assert head.url.path == "/" and "Authorization" not in head.headers
        text = result["text"]
        assert "TLSv1.3" in text and "13.12.2027" in text and "HTTP 302" in text
        assert "Strict-Transport-Security" in text and "a.iana-servers.net" in text
        assert "secret" not in text and "somewhere-else" not in text and "wrong.example.org" not in text

    asyncio.run(run())


def test_site_report_keeps_dns_when_site_resolves_to_private_address():
    from telegram_agata.site_check import site_reply

    async def run():
        def dns_only(_):
            return reply(body=b'{"Status":3}', kind="application/json")

        with offline(dns_only, {"dns.google": ["8.8.8.8"], "example.org": ["1.1.1.1", "::1"]}) as (reqs, _):
            text = await site_reply("example.org")
            assert len(reqs) == 1 and reqs[0].headers["Host"] == "dns.google"
            assert "NXDOMAIN" in text and "не удалось получить ответ" in text
        with offline(lambda _: pytest.fail("unexpected HTTP"), {}):
            for bad in ("127.0.0.1", "localhost", "https://example.org/foo", "example.org:443", "example.org?q=one"):
                assert "публичный домен" in await site_reply(bad)

    asyncio.run(run())
