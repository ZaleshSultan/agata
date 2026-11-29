"""Match an international phone number against public Wikidata organization records."""

import asyncio
import json
import re

import httpx
import phonenumbers as pn

_ENDPOINT = "https://query.wikidata.org/sparql"
_HEADERS = {
    "User-Agent": "AgataPhoneOSINT/1.0 (+https://github.com/ZaleshSultan/agata)",
    "Accept": "application/sparql-results+json",
    "Accept-Encoding": "identity",
}
_LIMIT = 6
_MAX_BYTES = 64 * 1024
_ITEM = re.compile(r"https?://www\.wikidata\.org/entity/(Q[1-9][0-9]*)")


def _number_forms(e164: str) -> tuple[str, ...]:
    if not isinstance(e164, str) or not re.fullmatch(r"\+[1-9][0-9]{1,14}", e164):
        raise ValueError("Нужен номер в формате E.164.")
    try:
        number = pn.parse(e164)
    except pn.NumberParseException as exc:
        raise ValueError("Неизвестный международный номер.") from exc
    if (
        not pn.is_valid_number(number)
        or pn.format_number(number, pn.PhoneNumberFormat.E164) != e164
    ):
        raise ValueError("Номер не соответствует международному плану нумерации.")
    # P1329 uses RFC 3966 without the tel: prefix. All accepted variants retain the country code.
    return tuple(
        dict.fromkeys(
            (
                pn.format_number(number, pn.PhoneNumberFormat.RFC3966).removeprefix(
                    "tel:"
                ),
                pn.format_number(number, pn.PhoneNumberFormat.INTERNATIONAL),
                e164,
            )
        )
    )


async def wikidata_organizations(e164: str) -> list[tuple[str, str]] | None:
    """A valid empty response returns [], an unavailable or broken response returns None."""
    forms = _number_forms(e164)
    values = " ".join(json.dumps(form) for form in forms)
    query = f"""
SELECT DISTINCT ?item ?itemLabel ?phone ?class WHERE {{
    hint:Query hint:optimizer "None".
    VALUES ?phone {{ {values} }}
    ?item wdt:P1329 ?phone ; wdt:P31 ?class .
    ?class wdt:P279* wd:Q43229 . hint:Prior hint:gearing "forward".
    FILTER NOT EXISTS {{ ?item wdt:P31 wd:Q5 }}
    SERVICE wikibase:label {{ bd:serviceParam wikibase:language "ru,kk,en". }}
}} LIMIT {_LIMIT}
"""
    try:
        async with (
            asyncio.timeout(10),
            httpx.AsyncClient(timeout=9, trust_env=False, headers=_HEADERS) as client,
            client.stream(
                "GET", _ENDPOINT, params={"query": query, "format": "json"}
            ) as response,
        ):
            mime = (
                response.headers.get("content-type", "")
                .partition(";")[0]
                .strip()
                .lower()
            )
            if (
                response.status_code != 200
                or mime not in {"application/sparql-results+json", "application/json"}
                or response.headers.get("content-encoding", "identity").lower()
                != "identity"
            ):
                return None
            body = bytearray()
            async for chunk in response.aiter_bytes(chunk_size=8192):
                if len(body) + len(chunk) > _MAX_BYTES:
                    return None
                body.extend(chunk)
        rows = json.loads(body)["results"]["bindings"]
        if not isinstance(rows, list) or len(rows) > _LIMIT:
            return None
        organizations = {}
        for row in rows:
            item, label, phone, kind = (
                row["item"],
                row["itemLabel"],
                row["phone"],
                row["class"],
            )
            if (
                item["type"] != "uri"
                or kind["type"] != "uri"
                or label["type"] != "literal"
                or phone["type"] != "literal"
            ):
                return None
            qid = _ITEM.fullmatch(item["value"])
            class_id = _ITEM.fullmatch(kind["value"])
            name = " ".join(label["value"].split())
            if (
                phone["value"] in forms
                and qid
                and class_id
                and class_id[1] != "Q5"
                and 0 < len(name) <= 160
                and name.isprintable()
                and name != qid[1]
            ):
                organizations[qid[1]] = name
        return [
            (name, "https://www.wikidata.org/wiki/" + qid)
            for qid, name in organizations.items()
        ]
    except (
        httpx.HTTPError,
        OSError,
        TimeoutError,
        KeyError,
        TypeError,
        ValueError,
        AttributeError,
        RecursionError,
    ):
        return None
