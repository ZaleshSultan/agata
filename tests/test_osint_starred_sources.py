import asyncio
import json

import httpx
import pytest
from osint import starred_sources as sources


class Body(httpx.AsyncByteStream):
    def __init__(self, data):
        self.data = data

    async def __aiter__(self):
        yield self.data


@pytest.fixture
def service(monkeypatch):
    requests, replies = [], []
    create = httpx.AsyncClient

    def respond(request):
        requests.append(request)
        status, body = replies.pop(0)
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        return httpx.Response(status, stream=Body(data))

    def client(**kwargs):
        assert kwargs["follow_redirects"] is False
        return create(transport=httpx.MockTransport(respond), **kwargs)

    monkeypatch.setattr(sources.httpx, "AsyncClient", client)
    return requests, replies


def tweet():
    return {
        "code": 200,
        "tweet": {
            "id": "20",
            "text": "Public post",
            "author": {"screen_name": "Test"},
            "url": "https://x.com/Test/status/20",
        },
    }


def test_single_public_post_requires_matching_owner_and_id(service):
    requests, replies = service
    replies.append((200, tweet()))
    [row] = asyncio.run(
        sources.lookup_source(
            "x_post", "https://twitter.com/TEST/status/20?t=Ab-_9&s=20"
        )
    )
    assert row["data"]["text"] == "Public post"
    assert row["source"] == "https://x.com/test/status/20"
    assert str(requests[0].url) == "https://api.fxtwitter.com/test/status/20"
    for change in (
        {"author": {"screen_name": "other"}},
        {"id": "25"},
        {"url": "https://example.org/test/status/20"},
    ):
        wrong = tweet()
        wrong["tweet"].update(change)
        replies.append((200, wrong))
        with pytest.raises(ValueError, match="не совпадают"):
            asyncio.run(sources.read_post(row["source"]))


@pytest.mark.parametrize(
    "invalid",
    [
        "https://x.com@localhost/a/status/1",
        "https://x.com.evil.org/a/status/1",
        "https://example.org/status/1",
        "http://twitter.com/a/status/1",
        "https://x.com:444/a/status/1",
        "https://x.com/a/status/1?token=secret",
        "https://x.com/a/status/1#fragment",
        "https://x.com/i/web/status/20",
    ],
)
def test_invalid_post_never_sends_network_request(service, invalid):
    with pytest.raises(ValueError):
        asyncio.run(sources.read_post(invalid))
    assert not service[0]


def test_post_distinguishes_missing_from_unreadable(service):
    _, replies = service
    replies.extend(
        [(404, {}), (200, {"code": 200}), (200, b"x" * (sources._MAX_BYTES + 1))]
    )
    url = "https://x.com/example/status/20"
    assert asyncio.run(sources.read_post(url)) == []
    with pytest.raises(ValueError, match="не подтвердил"):
        asyncio.run(sources.read_post(url))
    with pytest.raises(ValueError, match="размера"):
        asyncio.run(sources.read_post(url))


def test_gdelt_returns_direct_article_and_filters_invalid_sources(service):
    requests, replies = service
    article = {
        "title": "Renewable &amp; green energy",
        "url": "https://news.example.org/story",
    }
    replies.extend(
        [
            (
                200,
                {
                    "articles": [
                        article,
                        article,
                        {**article, "url": "https://127.0.0.1/"},
                    ]
                },
            ),
            (200, {"articles": []}),
        ]
    )
    [row] = asyncio.run(sources.search_news("green energy"))
    assert row["data"]["provider"] == "GDELT"
    assert row["data"]["title"] == "Renewable & green energy"
    assert requests[0].url.params["query"] == '"green energy"'
    assert asyncio.run(sources.search_news("astronomy")) == []
    assert len(requests) == 2


def test_bbc_fallback_is_named_and_empty_fallback_does_not_hide_gdelt_outage(service):
    requests, replies = service
    rss = (
        b"<rss><channel><item><title>Science news</title><link>"
        b"https://www.bbc.co.uk/news/science</link><description>Space launch</description>"
        b"</item></channel></rss>"
    )
    replies.extend([(429, {}), (200, rss), (429, {}), (200, rss)])
    [row] = asyncio.run(sources.search_news("space"))
    assert row["data"]["provider"] == "BBC World RSS"
    assert row["data"]["fallback_for"] == "GDELT"
    assert "GDELT" in row["claim"]
    with pytest.raises(ValueError, match="GDELT.*429.*BBC World"):
        asyncio.run(sources.search_news("astronomy"))
    assert [r.url.host for r in requests] == [
        "api.gdeltproject.org",
        "feeds.bbci.co.uk",
    ] * 2


def test_usgs_limits_newest_events_to_official_public_sources(service):
    _, replies = service

    def feature(i, host="earthquake.usgs.gov"):
        return {
            "properties": {
                "mag": 4.7,
                "place": "Ocean",
                "time": i,
                "url": f"https://{host}/earthquakes/eventpage/us{i}",
            }
        }

    features = [feature(i) for i in range(1, 9)] + [feature(90, "other.example.org")]
    replies.append((200, {"type": "FeatureCollection", "features": features}))
    assert [
        r["data"]["time_ms"] for r in asyncio.run(sources.lookup_source("quakes"))
    ] == [8, 7, 6, 5, 4]


def test_catalog_is_local_and_searchable():
    assert [row["name"] for row in sources.source_catalog("BIBLE")] == ["OSINT-BIBLE"]
    assert "USGS" in sources.catalog_text("землетряс")
    assert "нет совпадений" in sources.catalog_text("nonexistent-tool")
