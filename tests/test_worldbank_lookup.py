import asyncio
import json

import pytest

from osint import worldbank_lookup

URL = "https://api.worldbank.org/v2/country/KAZ/indicator/SP.POP.TOTL?format=json&per_page=5&mrnev=5"


@pytest.fixture
def api(monkeypatch):
    calls, responses = [], []

    async def get(url, provider):
        calls.append(url)
        data = responses.pop(0)
        if isinstance(data, Exception):
            raise data
        return data if isinstance(data, bytes) else json.dumps(data).encode()

    monkeypatch.setattr(worldbank_lookup, "_get", get)
    return calls, responses


def row(period, value):
    return {
        "countryiso3code": "KAZ",
        "country": {"id": "KZ", "value": "Kazakhstan"},
        "indicator": {"id": "SP.POP.TOTL", "value": "Population, total"},
        "date": period,
        "value": value,
    }


def lookup(target="KAZ SP.POP.TOTL"):
    return asyncio.run(worldbank_lookup.worldbank_reply(target))


def test_recent_nonempty_observations_show_labels_periods_and_source(api):
    calls, replies = api
    replies.append(
        [
            {"total": 7},
            [
                row("2022", 0),
                row("2025", 20843754),
                row("2020", 11),
                row("2021", 12),
                row("2023", -1.25),
                row("2026", None),
                row("2024", 1700),
            ],
        ]
    )
    result = lookup("kaz SP.POP.TOTL").splitlines()
    assert result == [
        "Всемирный банк · Kazakhstan (KAZ)",
        "Population, total · SP.POP.TOTL",
        "2025 — 20 843 754",
        "2024 — 1 700",
        "2023 — -1,25",
        "2022 — 0",
        "2021 — 12",
        URL,
    ]
    assert calls == [URL]


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "KAZ",
        "KAZ SP.POP.TOTL USA",
        "KZ SP.POP.TOTL",
        "ALL SP.POP.TOTL",
        "ZZZ SP.POP.TOTL",
        "WLD SP.POP.TOTL",
        "KAZ;USA SP.POP.TOTL",
        "KAZ SP.POP.TOTL?date=2020",
        "KAZ SP.POP.TOTL/../other",
        "KAZ SP.POP.TOTL;FOO",
        "KAZ https://example.org",
        "KAZ ALL",
        "KAZ SP.POP.TOTL",
    ],
)
def test_only_one_real_iso3_and_one_indicator(api, bad):
    with pytest.raises(ValueError, match="ISO3"):
        lookup(bad)
    assert api[0] == []


@pytest.mark.parametrize(
    "payload",
    [
        b"not JSON",
        {"page": 1},
        [{"page": 1}, None],
        [{"page": 1}, [dict(row("2025", 1), countryiso3code="USA")]],
        [{"page": 1}, [dict(row("2025", 1), indicator={"id": "NY.GDP.MKTP.CD"})]],
        [{"page": 1}, [row("2025", True)]],
        [{"page": 1}, [row("other", 10)]],
        [{"page": 1}, [row("2024", 2), row("2024", 5)]],
    ],
)
def test_bad_schema_conflicts_and_other_series_are_not_reported(api, payload):
    api[1].append(payload)
    with pytest.raises(ValueError):
        lookup()


@pytest.mark.parametrize(
    "payload",
    [[{"total": "0"}, None], [{"total": 0}, []], [{"total": 1}, [row("2025", None)]]],
)
def test_missing_observations_are_distinguished_from_provider_errors(api, payload):
    api[1].extend(
        [
            payload,
            [{"message": [{"id": "120", "key": "Invalid value"}]}],
            [{"message": [{"id": "500", "key": "Server error"}]}],
            ValueError("HTTP 503"),
        ]
    )
    assert "не вернул наблюдений" in lookup()
    assert "не распознал сочетание" in lookup()
    with pytest.raises(ValueError, match="ошибке"):
        lookup()
    with pytest.raises(ValueError, match="503"):
        lookup()


def test_does_not_round_detailed_values(api):
    fixture = json.dumps([{}, [row("2024Q1", 0)]]).replace(
        '"value": 0', '"value": 0.123456789012345678912'
    )
    api[1].append(fixture.encode())
    assert "2024Q1 — 0,123456789012345678912" in lookup()
