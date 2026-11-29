"""Return up to five published observations for one country and World Bank indicator."""

import json
import re
from decimal import Decimal, InvalidOperation

from osint.starred_sources import _get, _SourceError

# ISO 3166-1 alpha-3 assignments from Debian iso-codes' data/iso_3166-1.json.
# The API also accepts "all" and regional groups, which are not single countries.
_ISO_ALPHA3 = """
    ABW AFG AGO AIA ALA ALB AND ARE ARG ARM ASM ATA ATF ATG AUS AUT AZE BDI BEL
    BEN BES BFA BGD BGR BHR BHS BIH BLM BLR BLZ BMU BOL BRA BRB BRN BTN BVT BWA
    CAF CAN CCK CHE CHL CHN CIV CMR COD COG COK COL COM CPV CRI CUB CUW CXR CYM
    CYP CZE DEU DJI DMA DNK DOM DZA ECU EGY ERI ESH ESP EST ETH FIN FJI FLK FRA
    FRO FSM GAB GBR GEO GGY GHA GIB GIN GLP GMB GNB GNQ GRC GRD GRL GTM GUF GUM
    GUY HKG HMD HND HRV HTI HUN IDN IMN IND IOT IRL IRN IRQ ISL ISR ITA JAM JEY
    JOR JPN KAZ KEN KGZ KHM KIR KNA KOR KWT LAO LBN LBR LBY LCA LIE LKA LSO LTU
    LUX LVA MAC MAF MAR MCO MDA MDG MDV MEX MHL MKD MLI MLT MMR MNE MNG MNP MOZ
    MRT MSR MTQ MUS MWI MYS MYT NAM NCL NER NFK NGA NIC NIU NLD NOR NPL NRU NZL
    OMN PAK PAN PCN PER PHL PLW PNG POL PRI PRK PRT PRY PSE PYF QAT REU ROU RUS
    RWA SAU SDN SEN SGP SGS SHN SJM SLB SLE SLV SMR SOM SPM SRB SSD STP SUR SVK
    SVN SWE SWZ SXM SYC SYR TCA TCD TGO THA TJK TKL TKM TLS TON TTO TUN TUR TUV
    TWN TZA UGA UKR UMI URY USA UZB VAT VCT VEN VGB VIR VNM VUT WLF WSM YEM ZAF
    ZMB ZWE
    """
_COUNTRIES = frozenset(_ISO_ALPHA3.split())
_USAGE = "Укажи ISO3 страны и код индикатора, например KAZ SP.POP.TOTL."
_BAD_RESPONSE = "Всемирный банк вернул неожиданный формат данных."


async def worldbank_reply(target: str) -> str:
    parts = target.split() if isinstance(target, str) and len(target) <= 128 else []
    if len(parts) != 2 or not all(part.isascii() for part in parts):
        raise ValueError(_USAGE)
    country, indicator = parts[0].upper(), parts[1]
    if (
        country not in _COUNTRIES
        or len(indicator) > 80
        or not re.fullmatch(r"[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*", indicator)
        or indicator.casefold() == "all"
    ):
        raise ValueError(_USAGE)
    url = (
        f"https://api.worldbank.org/v2/country/{country}/indicator/{indicator}"
        "?format=json&per_page=5&mrnev=5"
    )
    body = await _get(url, "Всемирный банк")
    try:
        data = json.loads(body, parse_float=Decimal)
    except (ValueError, RecursionError, InvalidOperation) as exc:
        raise _SourceError(_BAD_RESPONSE) from exc
    if not isinstance(data, list) or not data or not isinstance(data[0], dict):
        raise _SourceError(_BAD_RESPONSE)
    if "message" in data[0]:
        messages = data[0]["message"]
        if isinstance(messages, list) and any(
            isinstance(msg, dict) and str(msg.get("id")) == "120" for msg in messages
        ):
            return (
                f"Всемирный банк не распознал сочетание {country} и {indicator}.\n{url}"
            )
        raise _SourceError("Всемирный банк сообщил об ошибке при чтении показателя.")
    if len(data) != 2:
        raise _SourceError(_BAD_RESPONSE)
    rows = data[1]
    if rows is None and str(data[0].get("total")) == "0":
        rows = []
    if not isinstance(rows, list):
        raise _SourceError(_BAD_RESPONSE)
    observations = {}
    country_name, series = country, indicator
    for row in rows:
        item = row.get("indicator") if isinstance(row, dict) else None
        if (
            not isinstance(item, dict)
            or str(item.get("id")).casefold() != indicator.casefold()
            or row.get("countryiso3code") != country
        ):
            raise _SourceError(
                "Ответ Всемирного банка не совпадает с запрошенной страной и показателем."
            )
        value = row.get("value")
        if value is None and "value" in row:
            continue
        period = row.get("date")
        if (
            not isinstance(period, str)
            or not re.fullmatch(r"[0-9]{4}(?:Q[1-4]|M(?:0[1-9]|1[0-2]))?", period)
            or (
                type(value) is not int
                and not (isinstance(value, Decimal) and value.is_finite())
            )
            or len(str(value)) > 120
        ):
            raise _SourceError(_BAD_RESPONSE)
        if period in observations and observations[period] != value:
            raise _SourceError(_BAD_RESPONSE)
        observations[period] = value
        label = row.get("country")
        if isinstance(label, dict) and isinstance(label.get("value"), str):
            country_name = " ".join(label["value"].split())[:100] or country
        if isinstance(item.get("value"), str):
            series = " ".join(item["value"].split())[:220] or indicator
    if not observations:
        return (
            f"Всемирный банк не вернул наблюдений для {country} и {indicator}.\n{url}"
        )
    lines = [f"Всемирный банк · {country_name} ({country})", f"{series} · {indicator}"]
    for period in sorted(observations, reverse=True)[:5]:
        value = format(observations[period], ",").replace(",", " ").replace(".", ",")
        lines.append(f"{period} — {value}")
    lines.append(url)
    return "\n".join(lines)
