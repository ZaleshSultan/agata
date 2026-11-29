import asyncio

import httpx
import pytest

from osint import phone_organization_lookup as lookup

NUMBER = "+12025550142"


def binding(phone="+1-202-555-0142", *, org="Q1000", kind="Q43229"):
    def uri(qid):
        return {"type": "uri", "value": f"http://www.wikidata.org/entity/{qid}"}

    return {
        "item": uri(org),
        "class": uri(kind),
        "phone": {"type": "literal", "value": phone},
        "itemLabel": {"type": "literal", "value": "Тестовый музей"},
    }


def respond(monkeypatch, **response):
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(**response)

    client = httpx.AsyncClient
    transport = httpx.MockTransport(handle)
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kwargs: client(transport=transport, **kwargs)
    )
    return calls


def test_exact_published_organization_has_a_canonical_card(monkeypatch):
    rows = [
        binding(),
        binding(phone=NUMBER),
        binding(phone="+1-202-555-0143", org="Q1001"),
        binding(phone="2025550142", org="Q1002"),
        binding(kind="Q5", org="Q1003"),
        {
            **binding(),
            "item": {"type": "uri", "value": "https://another.example/entity/Q1004"},
        },
    ]
    calls = respond(monkeypatch, status_code=200, json={"results": {"bindings": rows}})
    assert asyncio.run(lookup.wikidata_organizations(NUMBER)) == [
        ("Тестовый музей", "https://www.wikidata.org/wiki/Q1000")
    ]
    (request,) = calls
    assert request.method == "GET" and request.url.host == "query.wikidata.org"
    assert request.url.path == "/sparql" and "Agata" in request.headers["User-Agent"]
    query = request.url.params["query"]
    assert "VALUES ?phone {" in query and '"+1-202-555-0142"' in query
    assert "wdt:P1329 ?phone" in query and "wdt:P279* wd:Q43229" in query
    assert "FILTER NOT EXISTS" in query and "wd:Q5" in query


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ({"status_code": 200, "json": {"results": {"bindings": []}}}, []),
        ({"status_code": 200, "json": {"results": {"bindings": [None]}}}, None),
        ({"status_code": 200, "json": {}}, None),
        (
            {"status_code": 200, "json": {"results": {"bindings": [binding()] * 7}}},
            None,
        ),
        ({"status_code": 200, "text": "<html>unavailable</html>"}, None),
        (
            {
                "status_code": 200,
                "headers": {"Content-Type": "application/json"},
                "content": b" " * 66000 + b'{"results":{"bindings":[]}}',
            },
            None,
        ),
        ({"status_code": 429}, None),
    ],
)
def test_no_match_is_distinct_from_unavailable(monkeypatch, response, expected):
    calls = respond(monkeypatch, **response)
    assert asyncio.run(lookup.wikidata_organizations(NUMBER)) == expected
    assert len(calls) == 1


@pytest.mark.parametrize(
    "target",
    [
        "найди +12025550142",
        '+12025550142" }',
        "+1 (202) 555-0142",
        "0012025550142",
        "+999123",
        "+123",
    ],
)
def test_only_valid_e164_input_can_reach_wikidata(monkeypatch, target):
    calls = respond(monkeypatch, status_code=500)
    with pytest.raises(ValueError):
        asyncio.run(lookup.wikidata_organizations(target))
    assert not calls
