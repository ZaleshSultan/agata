"""Passive reader tests with stubbed DNS/HTTP and an optional local release smoke test."""

import asyncio
import socket
from pathlib import Path
from unittest.mock import AsyncMock
from urllib.parse import urlsplit
from urllib.request import url2pathname

import httpx
import pytest
from bs4 import BeautifulSoup

from telegram_agata import obscura


class Body(httpx.AsyncByteStream):
    def __init__(self, body):
        self.body = body

    async def __aiter__(self):
        yield self.body


def response(status, body=b"", kind="text/html", **headers):
    return httpx.Response(
        status, headers={"Content-Type": kind, **headers}, stream=Body(body)
    )


def fake_network(monkeypatch, handle):
    original = httpx.AsyncClient

    def client(**kwargs):
        assert kwargs["trust_env"] is False
        return original(transport=httpx.MockTransport(handle), **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", client)
    dns = AsyncMock(
        return_value=[(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("8.8.8.8", 443))]
    )
    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", dns)
    return dns


@pytest.mark.parametrize("redirect_robots", [True, False])
def test_phone_publication_reader_stops_messenger_redirect(monkeypatch, redirect_robots):
    from osint.phone_public_search import _publication_url

    async def run():
        seen = []

        def handle(request):
            seen.append(request.headers["host"])
            assert request.headers["host"] == "company.example.org"
            if request.url.path == "/robots.txt" and not redirect_robots:
                return response(200, b"User-agent: *\nAllow: /", "text/plain")
            return response(302, location="https://api.whatsapp.com/send?phone=12025550142")

        fake_network(monkeypatch, handle)
        with pytest.raises(obscura._ReadError):
            await obscura._download("https://company.example.org/contact", allow_url=_publication_url)
        assert len(seen) == (1 if redirect_robots else 2)

    asyncio.run(run())


@pytest.mark.parametrize("redirect", [False, True])
def test_classified_ad_reader_obeys_robots_and_rejects_offsite_redirect(
    monkeypatch, redirect
):
    from osint.phone_public_search import _read_contact_page

    url = "https://www.olx.kz/d/obyavlenie/fixture-ID123.html"
    number = "+12025550142"

    async def run():
        seen = []

        def handle(request):
            assert request.headers["host"] == "www.olx.kz"
            path = request.url.path
            seen.append(path)
            if path == "/robots.txt":
                return response(200, b"User-agent: *\nAllow: /d/", "text/plain")
            assert path == urlsplit(url).path
            if redirect:
                return response(302, location="https://elsewhere.example.org/post")
            return response(200, b"<article>Call (202) 555-0142</article>")

        fake_network(monkeypatch, handle)
        row = await _read_contact_page(url, number, asyncio.Semaphore(1), site="olx")
        assert seen == ["/robots.txt", urlsplit(url).path]
        if redirect:
            assert row is None
        else:
            assert row == (url, (True, [], None))

    asyncio.run(run())


def test_snapshot_preserves_visible_structure_and_removes_active_content():
    markup = """<title>Публичная страница</title><body onload="ignored">
    <base href="https://example.org"><style>stylesheet</style><script>sourceScript</script>
    <iframe src="https://example.org/">frameText</iframe><form>formText</form>
    <p hidden>hiddenText</p><nav>navigationText</nav><h1>Основное</h1>
    <p><a href="https://example.org/link">Пример</a> &amp; текст</p>
    <img src="https://example.org/image.png"></body>"""
    title, snapshot = obscura._snapshot(markup.encode(), "text/html; charset=utf-8")
    assert title == "Публичная страница"
    doc = BeautifulSoup(snapshot, "html.parser")
    assert doc.h1.get_text() == "Основное"
    assert doc.p.get_text() == "Пример & текст"
    assert doc.meta.find_next("meta")["http-equiv"] == "Content-Security-Policy"
    assert "script-src 'none'" in snapshot
    for fragment in (
        "sourceScript",
        "frameText",
        "formText",
        "stylesheet",
        "hiddenText",
        "navigationText",
        "example.org",
        "onload",
    ):
        assert fragment not in snapshot
    assert all(not t.attrs for t in doc.body.find_all(True))
    _, plain = obscura._snapshot(b"<img src='plain example'>", "text/plain")
    assert BeautifulSoup(plain, "html.parser").img is None
    with pytest.raises(obscura._ReadError):
        obscura._snapshot(b"{}", "application/json")


def test_rules_are_checked_for_each_redirect_and_cookies_are_not_replayed(monkeypatch):
    async def run():
        seen = []

        def serve(req):
            seen.append((req.headers["host"], req.url.path))
            assert req.url.host == "8.8.8.8"
            assert "cookie" not in req.headers
            if req.url.path == "/robots.txt":
                return response(
                    200,
                    b"User-agent: *\nDisallow: /section/*\nAllow: /section/public$\n",
                    "text/plain",
                )
            if req.url.path == "/start":
                return response(
                    302,
                    location="https://second.test/section/public",
                    **{"set-cookie": "fixture=yes; Path=/"},
                )
            if req.url.path == "/section/public":
                return response(302, location="/section/private")
            pytest.fail("unexpected HTTP")

        fake_network(monkeypatch, serve)
        with pytest.raises(obscura._ReadError, match="robots.txt"):
            await obscura._download("https://first.test/start")
        assert seen == [
            ("first.test", "/robots.txt"),
            ("first.test", "/start"),
            ("second.test", "/robots.txt"),
            ("second.test", "/section/public"),
        ]

    asyncio.run(run())


def test_no_content_read_when_rules_unavailable_or_target_is_private(monkeypatch):
    async def run():
        calls = []

        def serve(req):
            calls.append(req.url.path)
            return response(503)

        dns = fake_network(monkeypatch, serve)
        with pytest.raises(obscura._ReadError):
            await obscura._download("https://fixture.test/page")
        dns.return_value = [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))
        ]
        with pytest.raises(ValueError):
            await obscura._download("https://fixture.test/page")
        assert calls == ["/robots.txt"]

    asyncio.run(run())


def test_response_limits_status_and_ephemeral_storage(monkeypatch, tmp_path):
    binary = tmp_path / "v0.2.7" / "obscura.exe"
    binary.parent.mkdir()
    binary.touch()
    monkeypatch.setattr(obscura, "_binary", lambda: binary)
    temporary = []

    async def mock_run(_binary, directory, *args):
        temporary.append(directory)
        if args == ("--version",):
            return "obscura 0.2.7"
        assert "--allow-private-network" not in args and "--eval" not in args
        assert args[args.index("--dump") + 1] == "text"
        url = urlsplit(args[args.index("fetch") + 1])
        assert url.scheme == "file"
        assert (
            Path(url2pathname(url.path))
            .read_text(encoding="utf-8")
            .endswith("</body></html>")
        )
        return "Sample " * 1000

    monkeypatch.setattr(obscura, "_run", mock_run)

    async def run():
        def serve(req):
            if req.url.path == "/robots.txt":
                return response(404)
            return response(200, b"<title>Sample</title><p>text</p>")

        fake_network(monkeypatch, serve)
        text = await obscura.read_page("https://fixture.test/intro#fragment")
        assert text.startswith("Sample\nИсточник: https://fixture.test/intro\n")
        assert len(text) <= 3500 and text.endswith("…")
        assert temporary and not any(path.exists() for path in temporary)

    asyncio.run(run())


@pytest.mark.skipif(
    not (obscura._binary() and obscura._binary().is_file()),
    reason="Obscura 0.2.7 unavailable",
)
def test_actual_release_reads_local_inert_fixture():
    _, snapshot = obscura._snapshot(
        "<h1>Синтетический кадр</h1><p>Проверка текста.</p>".encode(),
        "text/html;charset=utf-8",
    )
    assert "Проверка текста." in asyncio.run(
        obscura._render(obscura._binary(), snapshot)
    )
