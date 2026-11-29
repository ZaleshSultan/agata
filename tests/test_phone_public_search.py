import asyncio
import json
import re
import time
from unittest.mock import AsyncMock
from urllib.parse import parse_qs, urlsplit

import pytest

from osint import phone_public_search as lookup

TARGET = "+1 202-555-0142"
ORG_URL = "https://office.example.org/contact"
UNRELATED_URL = "https://other.example.org/directory"


@pytest.fixture(autouse=True)
def registry(monkeypatch):
    mock = AsyncMock(return_value=[])
    monkeypatch.setattr(lookup, "wikidata_organizations", mock)
    return mock


def test_contact_search_keeps_first_index_links_when_second_index_fails(monkeypatch):
    urls = [f"https://office.example.org/contact/{i}" for i in range(8)]
    search = AsyncMock(side_effect=[("Первый", urls, True), ("Второй", [], False)])
    monkeypatch.setattr(lookup, "search_phone_pages", search)

    async def read_page(url, e164, slots):
        if url == urls[0]:
            return url, (True, [], "link")
        if url == urls[6]:
            return url, (True, ["Пример Центр"], "")
        return url, (False, [], "")

    read = AsyncMock(side_effect=read_page)
    monkeypatch.setattr(lookup, "_read_contact_page", read)
    reply = asyncio.run(lookup.public_phone_report(TARGET))

    assert [call.args[0] for call in read.await_args_list] == urls
    assert "Пример Центр\n" + urls[6] in reply
    assert "8 из 8" in reply and "Для части запросов поиск был недоступен" in reply


def test_contact_search_reports_links_beyond_its_page_limit(monkeypatch):
    urls = [f"https://office.example.org/contact/{i}" for i in range(14)]
    monkeypatch.setattr(
        lookup,
        "search_phone_pages",
        AsyncMock(side_effect=[("Первый", urls[:8], True), ("Второй", urls[6:], True)]),
    )
    read = AsyncMock(side_effect=lambda url, *args: (url, (False, [], "")))
    monkeypatch.setattr(lookup, "_read_contact_page", read)
    reply = asyncio.run(lookup.public_phone_report(TARGET))
    assert [call.args[0] for call in read.await_args_list] == urls[:10]
    assert "10 из 10" in reply and "непроверенных ссылок: 4" in reply


def test_wikidata_result_survives_unavailable_search(monkeypatch, registry):
    registry.return_value = [("Пример", "https://www.wikidata.org/wiki/Q123")]
    monkeypatch.setattr(
        lookup, "search_phone_pages", AsyncMock(return_value=("Индекс", [], False))
    )
    reply = asyncio.run(lookup.public_phone_report(TARGET))
    assert "Пример\nhttps://www.wikidata.org/wiki/Q123" in reply
    assert "Индекс) сейчас недоступен" in reply
    registry.assert_awaited_once_with("+12025550142")


def test_owner_gets_published_name_and_source_from_staff_directory(
    monkeypatch, tmp_path
):
    from telegram_agata.entry import App

    staff = """<table>
      <tr><th>ФИО</th><th>Должность</th><th>Рабочий телефон</th></tr>
      <tr><td>Иванова Анна Петровна</td><td>Редактор</td><td>+1 202-555-0142</td></tr>
      <tr><td>Другой сотрудник</td><td>Менеджер</td><td>+1 202-555-0143</td></tr>
    </table>"""
    monkeypatch.setattr(
        lookup,
        "search_phone_pages",
        AsyncMock(return_value=("Индекс", [ORG_URL], True)),
    )
    monkeypatch.setattr(
        lookup,
        "_download",
        AsyncMock(return_value=(ORG_URL, "text/html", staff.encode())),
    )
    app = App(tmp_path, provider=AsyncMock())
    message = {
        "id": 1,
        "text": "Узнай ФИО владельца номера " + TARGET,
        "owner_typed": True,
        "sent_at": int(time.time()),
    }
    result = asyncio.run(app.handle({"messages": [message], "chat_id": 71}))["text"]
    assert "Иванова Анна Петровна — Редактор\n" + ORG_URL in result
    assert "Другой сотрудник" not in result
    app.provider.infer.assert_not_awaited()


def test_report_reads_originals_and_keeps_search_links_separate(monkeypatch):
    urls = ["https://127.0.0.1/private", ORG_URL, ORG_URL + "#top", UNRELATED_URL]
    search = AsyncMock(return_value=("Тестовый индекс", urls, True))
    monkeypatch.setattr(lookup, "search_phone_pages", search)
    business = {
        "@context": "https://schema.org",
        "@type": "Organization",
        "name": "Пример Центр",
        "telephone": "(202) 555-0142",
        "address": {"addressCountry": "US"},
    }
    pages = {
        ORG_URL: '<script type="application/ld+json">'
        + json.dumps(business)
        + "</script>",
        UNRELATED_URL: "<p>Другая компания. +1 202-555-0143</p>",
    }

    async def download(url, *, allow_url):
        assert allow_url(url)
        return url, "text/html; charset=utf-8", pages[url].encode()

    read = AsyncMock(side_effect=download)
    monkeypatch.setattr(lookup, "_download", read)
    reply = asyncio.run(lookup.public_phone_report(TARGET))
    assert read.await_count == 2
    assert "Пример Центр" in reply and ORG_URL in reply
    assert UNRELATED_URL not in reply and "Другая компания" not in reply
    assert "Тестовый индекс" in reply
    queries = search.await_args_list[0].args[0]
    assert '"+12025550142"' in queries
    links = re.findall(r"https://www.google.com/search\?[^\s]+", reply)
    assert len(links) == 2
    first, second = [parse_qs(urlsplit(url).query)["q"][0] for url in links]
    assert set(first.split(" OR ")) == set(queries) and "inurl:contact" in second


def test_unlabelled_match_and_unavailable_page(monkeypatch):
    search = AsyncMock(return_value=("Индекс", [ORG_URL, UNRELATED_URL], True))
    monkeypatch.setattr(lookup, "search_phone_pages", search)
    read = AsyncMock(
        side_effect=[
            (ORG_URL, "text/html", f"<p>{TARGET}</p>".encode()),
            TimeoutError(),
        ]
    )
    monkeypatch.setattr(lookup, "_download", read)
    reply = asyncio.run(lookup.public_phone_report(TARGET))
    assert ORG_URL in reply and "точным номером" in reply
    assert "1 из 2" in reply and UNRELATED_URL not in reply


def test_kz_mobile_queries_use_local_grouping_and_keep_landlines_intact():
    mobile = lookup._queries(lookup.phone_details("+77 710 009998"))
    assert mobile == ['"+7 771 000 99 98"', '"8 (771) 000-99-98"', '"+77710009998"']
    landline = lookup.phone_details("+7 7172 64 57 10")
    assert lookup._queries(landline)[0] == '"' + landline["national"] + '"'


def test_whatsapp_search_reads_publication_and_skips_direct_messenger_links(
    monkeypatch,
):
    chat = "https://wa.me/12025550142"
    search = AsyncMock(
        side_effect=[
            ("Индекс", [chat, ORG_URL], True),
            ("Индекс", [ORG_URL + "#info", UNRELATED_URL], True),
        ]
    )
    read = AsyncMock(
        side_effect=[
            (ORG_URL, "text/html", f"<p>Рабочий номер {TARGET}</p>".encode()),
            (UNRELATED_URL, "text/html", f'<a href="{chat}">WhatsApp</a>'.encode()),
        ]
    )
    monkeypatch.setattr(lookup, "search_phone_pages", search)
    monkeypatch.setattr(lookup, "_download", read)
    reply = asyncio.run(lookup.public_phone_report(TARGET, whatsapp=True))
    assert read.await_count == 2
    assert [call.args[0] for call in read.await_args_list] == [ORG_URL, UNRELATED_URL]
    assert "Где опубликована ссылка WhatsApp на этот номер\n" + UNRELATED_URL in reply
    assert "Упоминания с точным номером\n" + ORG_URL in reply
    assert chat not in reply and "2 из 2" in reply
    assert search.await_args_list[0].args[0] != search.await_args_list[1].args[0]
    assert search.await_args_list[1].kwargs["after_index"] == "Индекс"


def test_written_whatsapp_contact_is_reported_as_a_label(monkeypatch):
    monkeypatch.setattr(
        lookup,
        "search_phone_pages",
        AsyncMock(return_value=("Индекс", [ORG_URL], True)),
    )
    read = AsyncMock(
        return_value=(ORG_URL, "text/html", f"<p>WhatsApp: {TARGET}</p>".encode())
    )
    monkeypatch.setattr(lookup, "_download", read)
    reply = asyncio.run(lookup.public_phone_report(TARGET, whatsapp=True))
    assert "Где номер подписан как контакт WhatsApp\n" + ORG_URL in reply
    assert "Где опубликована ссылка WhatsApp" not in reply
    read.assert_awaited_once()


@pytest.mark.parametrize(
    ("available", "expected"), [(False, "недоступен"), (True, "не вернул")]
)
def test_empty_index_and_failure_are_distinct(monkeypatch, available, expected):
    monkeypatch.setattr(
        lookup, "search_phone_pages", AsyncMock(return_value=("Индекс", [], available))
    )
    read = AsyncMock()
    monkeypatch.setattr(lookup, "_download", read)
    reply = asyncio.run(lookup.public_phone_report(TARGET))
    assert expected in reply and "www.google.com/search" in reply
    read.assert_not_awaited()


@pytest.mark.parametrize(
    "target", ["", "имя без номера", "+1200123", "+12025550142 OR site:example.org"]
)
def test_bad_target_never_becomes_a_query(monkeypatch, target, registry):
    search = AsyncMock()
    monkeypatch.setattr(lookup, "search_phone_pages", search)
    assert "google.com" not in asyncio.run(lookup.public_phone_report(target))
    search.assert_not_awaited()
    registry.assert_not_awaited()


def test_signed_whatsapp_contact_and_unsigned_mention_in_one_report(monkeypatch):
    checked = {
        ORG_URL: (True, ["Анна Иванова — редактор"], "link"),
        UNRELATED_URL: (True, [], None),
    }
    monkeypatch.setattr(
        lookup,
        "_find_public_pages",
        AsyncMock(return_value=(checked, "Прочитано страниц: 2 из 2.")),
    )
    reply = asyncio.run(lookup.public_phone_report(TARGET))
    assert "Анна Иванова — редактор\n" + ORG_URL in reply
    assert "Упоминания с точным номером\n" + UNRELATED_URL in reply
    assert (
        "Подтверждённой подписи" not in reply
        and "не удалось подтвердить ФИО" not in reply
    )
