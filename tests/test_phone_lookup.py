import socket

import phonenumbers as pn
import pytest

from osint.phone_lookup import phone_details, phone_report


def test_kazakhstan_mobile_uses_local_numbering_plan(monkeypatch):
    def no_network(*args, **kwargs):
        pytest.fail("The numbering-plan lookup attempted a network connection")

    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    monkeypatch.setattr(socket.socket, "connect", no_network)
    example = pn.example_number_for_type("KZ", pn.PhoneNumberType.MOBILE)
    target = pn.format_number(example, pn.PhoneNumberFormat.E164)
    details = phone_details(target)
    assert details["country"] == "Казахстан"
    assert details["number_type"] == "мобильный"
    assert details["validation"] == "соответствует плану нумерации"
    assert details["carrier"]
    assert details["timezones"].startswith("UTC+05:00 (сейчас по стране")
    assert phone_details("00" + target[1:]) == details
    assert phone_details("8" + target[2:]) == details
    report = phone_report(target)
    assert "Исходный оператор диапазона" in report and details["carrier"] in report
    assert "libphonenumber" in report


def test_geographic_prefix_and_number_formats():
    details = phone_details("+44 (20) 7946-0018")
    assert details["e164"] == "+442079460018"
    assert details["international"] == "+44 20 7946 0018"
    assert details["national"] == "020 7946 0018"
    assert details["region"] and details["timezones"] == "Europe/London"
    assert "carrier" not in details


def test_invalid_length_and_unknown_range_have_distinct_results():
    short = phone_details("+1200123")
    unknown = phone_details("+12001230101")
    assert "короткий" in short["validation"]
    assert "длина допустима" in unknown["validation"]
    assert "carrier" not in short and "country" not in unknown


def test_non_geographic_service_has_no_invented_location():
    report = phone_report("+800 1234 5678")
    assert "международный сервис" in report and "бесплатный вызов" in report
    assert "Etc/Unknown" not in report and "Регион по префиксу" not in report


def test_ambiguous_shared_calling_code_does_not_attribute_foreign_time_zones():
    details = phone_details("+1 800 555 0199")
    assert details["timezones"] == "по этому префиксу определить нельзя"


@pytest.mark.parametrize(
    "target",
    [
        "",
        "2025550142",
        "+99901234567",
        "+1-800-FLOWERS",
        "+1 202 555 0142 доб. 5",
        "+1 202 555 0142 +1 202 555 0175",
        "проверь +1 202 555 0142",
        "+1" + "2" * 100,
    ],
)
def test_malformed_or_ambiguous_input_returns_instructions(target):
    with pytest.raises(ValueError) as exc:
        phone_details(target)
    assert phone_report(target) == str(exc.value)
