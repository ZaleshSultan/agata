import asyncio
import json
from urllib.parse import parse_qs, urlsplit

import pytest

from osint import wayback_lookup as archive

PAGE = "https://www.iana.org/domains/reserved"
STAMP = "20240102030405"


@pytest.fixture
def service(monkeypatch):
    requests, responses = [], []

    async def get(url, provider):
        requests.append(url)
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return (
            response if isinstance(response, bytes) else json.dumps(response).encode()
        )

    monkeypatch.setattr(archive, "_get", get)
    return requests, responses


def snapshot(**fields):
    return {
        "available": True,
        "status": "200",
        "timestamp": STAMP,
        "url": f"http://web.archive.org/web/{STAMP}/{PAGE}",
        **fields,
    }


def test_one_availability_request_and_exact_replay_url(service):
    requests, responses = service
    responses.append({"url": PAGE, "archived_snapshots": {"closest": snapshot()}})
    result = asyncio.run(
        archive.archive_reply(PAGE.replace("www.iana.org", "WWW.IANA.ORG"))
    )
    assert len(requests) == 1
    request = urlsplit(requests[0])
    assert (request.scheme, request.netloc, request.path) == (
        "https",
        "archive.org",
        "/wayback/available",
    )
    assert parse_qs(request.query) == {"url": [PAGE]}
    assert f"https://web.archive.org/web/{STAMP}/{PAGE}" in result
    assert result.endswith(requests[0])
    assert "02.01.2024 03:04:05 UTC" in result and "200" in result


def test_report_original_http_status_and_canonical_root(service):
    requests, responses = service
    root = "https://www.iana.org/"
    responses.append(
        {
            "archived_snapshots": {
                "closest": snapshot(
                    status="404", url=f"https://web.archive.org/web/{STAMP}/{root}"
                )
            }
        }
    )
    result = asyncio.run(archive.archive_reply(root.rstrip("/")))
    assert parse_qs(urlsplit(requests[0]).query) == {"url": [root]}
    assert "HTTP-статус при сохранении — 404" in result


@pytest.mark.parametrize(
    "url",
    [
        "",
        "http://www.iana.org/",
        "https://localhost/",
        "https://router.home.arpa/",
        "https://localhost.localdomain/",
        "https://example.invalid/",
        "https://internal/",
        "https://127.0.0.1/",
        "https://[::1]/",
        "https://0x7f.0x00.0x00.0x01/",
        "https://user:pw@example.com/page",
        "https://example.com@127.0.0.1/",
        "https://example.com:443/page",
        PAGE + "?",
        PAGE + "?secret=value",
        PAGE + "#",
        PAGE + "#private",
        PAGE + "/*",
        "https://*.iana.org/",
        PAGE + "/a/../b",
        PAGE + "/a//b",
        PAGE + "/%2E%2E",
        PAGE + "/%3F",
        PAGE + "/.env",
        PAGE + "/secret/value",
        PAGE + "/ghp_12345",
        PAGE + "/" + "a" * 45,
        PAGE + "/x\\other",
        PAGE + "\n",
        PAGE + " " + PAGE,
    ],
)
def test_rejects_nonpublic_or_sensitive_address_before_request(service, url):
    with pytest.raises(ValueError, match="публичный HTTPS-адрес"):
        asyncio.run(archive.archive_reply(url))
    assert not service[0]


@pytest.mark.parametrize(
    "fields",
    [
        {"url": PAGE},
        {"url": f"https://web.archive.org.evil.com/web/{STAMP}/{PAGE}"},
        {"url": f"https://web.archive.org/web/{STAMP}/{PAGE}/"},
        {"url": f"https://web.archive.org/web/{STAMP}/{PAGE}?token=secret"},
        {
            "url": f"https://web.archive.org/web/{STAMP}/"
            + PAGE.replace("https:", "http:")
        },
        {
            "url": f"https://web.archive.org/web/{STAMP}/"
            + PAGE.replace("/domains", "/Domains")
        },
        {"url": f"https://web.archive.org/web/20240202030405/{PAGE}"},
        {"timestamp": "20240230030405"},
        {"timestamp": 20240102030405},
        {"status": "200\nOK"},
        {"available": "yes"},
    ],
)
def test_rejects_fuzzy_captures_or_malformed_metadata(service, fields):
    requests, responses = service
    responses.append({"archived_snapshots": {"closest": snapshot(**fields)}})
    with pytest.raises(ValueError) as exc:
        asyncio.run(archive.archive_reply(PAGE))
    assert (
        len(requests) == 1
        and "secret" not in str(exc.value)
        and "https://" not in str(exc.value)
    )


def test_unavailable_capture_is_distinct_from_malformed_response_or_provider_outage(
    service,
):
    requests, responses = service
    responses.extend(
        [
            {"archived_snapshots": {}},
            {"archived_snapshots": {"closest": {"available": False}}},
            {"archived_snapshots": None},
            {"archived_snapshots": {"other": 1}},
            {"url": PAGE + "-other", "archived_snapshots": {"closest": snapshot()}},
            b"invalid json",
            ValueError("Wayback Machine вернул HTTP 429."),
        ]
    )
    for _ in range(2):
        assert "не указал доступную архивную копию" in asyncio.run(
            archive.archive_reply(PAGE)
        )
    for _ in range(5):
        with pytest.raises(ValueError):
            asyncio.run(archive.archive_reply(PAGE))
    assert len(requests) == 7


@pytest.mark.parametrize("original", [PAGE, PAGE + "/different"])
def test_cdx_fallback_keeps_exact_page(service, original):
    requests, responses = service
    responses.extend(
        [
            archive._SourceError("Источник не ответил."),
            [["timestamp", "original", "statuscode"], [STAMP, original, "200"]],
        ]
    )
    if original != PAGE:
        with pytest.raises(ValueError, match="другого адреса"):
            asyncio.run(archive.archive_reply(PAGE))
    else:
        result = asyncio.run(archive.archive_reply(PAGE))
        assert f"https://web.archive.org/web/{STAMP}/{PAGE}" in result
        assert result.endswith(requests[1])
    cdx = urlsplit(requests[1])
    assert cdx.netloc == "web.archive.org" and cdx.path == "/cdx/search/cdx"
    params = parse_qs(cdx.query)
    assert (
        params["url"] == [PAGE]
        and params["matchType"] == ["exact"]
        and params["limit"] == ["-1"]
    )
