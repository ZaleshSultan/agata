"""Look up one number in the local libphonenumber numbering-plan metadata."""

import re
from datetime import UTC, datetime
from importlib.resources import files
from zoneinfo import ZoneInfo

import phonenumbers as pn
from phonenumbers import (
    PhoneNumberFormat,
    PhoneNumberType,
    ValidationResult,
    carrier,
    geocoder,
    timezone,
)

from osint.normalizer import normalize_phone

SOURCE_URL = "https://github.com/google/libphonenumber"
_USAGE = "Укажи один номер с кодом страны, например +1 202 555 0142."

_NUMBER_TYPES = {
    PhoneNumberType.FIXED_LINE: "стационарный",
    PhoneNumberType.MOBILE: "мобильный",
    PhoneNumberType.FIXED_LINE_OR_MOBILE: "стационарный или мобильный",
    PhoneNumberType.TOLL_FREE: "бесплатный вызов",
    PhoneNumberType.PREMIUM_RATE: "платный сервис с повышенным тарифом",
    PhoneNumberType.SHARED_COST: "стоимость вызова делится между сторонами",
    PhoneNumberType.VOIP: "интернет-телефония",
    PhoneNumberType.PERSONAL_NUMBER: "персональный номер переадресации",
    PhoneNumberType.PAGER: "пейджер",
    PhoneNumberType.UAN: "единый номер доступа",
    PhoneNumberType.VOICEMAIL: "голосовая почта",
}


def _timezones_for_range(number, country_code: str | None) -> str:
    zones = [
        z
        for z in timezone.time_zones_for_number(number)
        if z != timezone.UNKNOWN_TIMEZONE
    ]
    if len(zones) < 2:
        return ", ".join(zones)

    # A mobile prefix may inherit every time zone of a shared calling code (+7, +1).
    # Consult the country's own IANA zones before presenting that as a location.
    ambiguous = "по этому префиксу определить нельзя"
    if not country_code:
        return ambiguous
    try:
        zone_data = files("tzdata.zoneinfo")
        rows = zone_data.joinpath("zone.tab").read_text(encoding="utf-8").splitlines()
        country_zones = {
            row.split("\t")[2] for row in rows if row.startswith(country_code + "\t")
        }
        if len(zones) <= 4 and country_zones.issuperset(zones):
            return ", ".join(zones)
        offsets = set()
        now = datetime.now(UTC)
        for name in country_zones:
            with zone_data.joinpath(*name.split("/")).open("rb") as data:
                offsets.add(now.astimezone(ZoneInfo.from_file(data)).utcoffset())
    except (OSError, ModuleNotFoundError, ValueError):
        return ambiguous
    if len(offsets) != 1:
        return ambiguous
    minutes = int(offsets.pop().total_seconds() // 60)
    hours, remainder = divmod(abs(minutes), 60)
    sign = "+" if minutes >= 0 else "-"
    return f"UTC{sign}{hours:02d}:{remainder:02d} (сейчас по стране, IANA tzdata)"


def phone_details(target: str) -> dict[str, str]:
    """Return numbering-plan fields. Only explicitly national 8 formats assume +7."""
    if not isinstance(target, str) or len(target) > 80:
        raise ValueError(_USAGE)
    digits = normalize_phone(target)
    if not re.fullmatch(r"\+[1-9][0-9]{1,14}", digits):
        raise ValueError(_USAGE)
    try:
        number = pn.parse(digits)
    except pn.NumberParseException as exc:
        raise ValueError("Проверь код страны и длину номера.") from exc

    result = {
        "e164": pn.format_number(number, PhoneNumberFormat.E164),
        "international": pn.format_number(number, PhoneNumberFormat.INTERNATIONAL),
        "national": pn.format_number(number, PhoneNumberFormat.NATIONAL),
    }
    if not pn.is_valid_number(number):
        reason = pn.is_possible_number_with_reason(number)
        result["validation"] = {
            ValidationResult.TOO_SHORT: "слишком короткий для этого плана",
            ValidationResult.TOO_LONG: "слишком длинный для этого плана",
            ValidationResult.IS_POSSIBLE_LOCAL_ONLY: "подходит по длине только для местного набора",
            ValidationResult.IS_POSSIBLE: "длина допустима, диапазон отсутствует в справочнике",
        }.get(reason, "длина не соответствует плану")
        return result

    result["validation"] = "соответствует плану нумерации"
    country = geocoder.country_name_for_number(number, "ru")
    description = geocoder.description_for_number(number, "ru")
    original_carrier = carrier.name_for_number(number, "ru")
    country_code = pn.region_code_for_number(number)
    if country_code == "001":
        result["country"] = "международный сервис без привязки к стране"
    elif country:
        result["country"] = country
    if description and description != country:
        result["region"] = description
    if original_carrier:
        result["carrier"] = original_carrier
    zones = _timezones_for_range(number, country_code if country else None)
    if zones:
        result["timezones"] = zones
    number_type = pn.number_type(number)
    if number_type in _NUMBER_TYPES:
        result["number_type"] = _NUMBER_TYPES[number_type]
    return result


def format_phone_details(details: dict[str, str]) -> str:
    lines = [
        f"Номер {details['international']}",
        f"Проверка по справочнику — {details['validation']}.",
        f"E.164 — {details['e164']}",
        f"Национальный формат — {details['national']}",
    ]
    for key, label in (
        ("country", "Страна или территория"),
        ("region", "Регион по префиксу"),
        ("number_type", "Тип номера"),
        ("carrier", "Исходный оператор диапазона"),
        ("timezones", "Часовой пояс"),
    ):
        if key in details:
            lines.append(f"{label} — {details[key]}")
    lines.append(
        f"Источник — локальный справочник libphonenumber (phonenumbers {pn.__version__})."
    )
    return "\n".join(lines)


def phone_report(target: str) -> str:
    try:
        return format_phone_details(phone_details(target))
    except ValueError as exc:
        return str(exc)
