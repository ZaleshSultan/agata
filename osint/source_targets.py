"""Canonical source URLs stored as investigation targets for public feed lookups."""

import re
from urllib.parse import parse_qs, urlencode, urlsplit

GDELT_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
QUAKES_URL = "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/4.5_day.geojson"


def normalize_topic(value):
    topic = " ".join(value.split())
    if not 2 <= len(topic) <= 100 or not re.fullmatch(
        r"[^\W_]+(?:[ -][^\W_]+)*", topic
    ):
        raise ValueError("Укажи тему новостей из слов длиной от 2 до 100 символов.")
    return topic


def news_target(topic):
    topic = normalize_topic(topic)
    query = f'"{topic}"' if " " in topic else topic
    return (
        GDELT_URL
        + "?"
        + urlencode(
            {
                "query": query,
                "mode": "ArtList",
                "format": "json",
                "timespan": "3d",
                "sort": "DateDesc",
                "maxrecords": 5,
            }
        )
    )


def news_topic(url):
    values = parse_qs(urlsplit(url).query, max_num_fields=6).get("query", [])
    if len(values) == 1:
        topic = values[0].strip('"')
        if news_target(topic) == url:
            return topic
    raise ValueError("Некорректная ссылка на новостной запрос GDELT.")
