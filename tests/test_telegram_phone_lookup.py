import asyncio
import time
from unittest.mock import AsyncMock, Mock, call

import pytest

from telegram_agata.desktop_actions import desktop_action_reply
from telegram_agata.entry import App
from telegram_agata.phone_intent import phone_request, phone_target

NUMBER = "+1 20255 50142"
NATURAL = f"{NUMBER} попробуй узнать все что возможно про это номер."


@pytest.mark.parametrize(
    ("request_text", "expected"),
    [
        (NATURAL, NUMBER),
        (f"Проверь, пожалуйста, номер {NUMBER}", NUMBER),
        (f"{NUMBER}\nпопробуй узнать всё, что возможно про этот номер", NUMBER),
        ("Агаточка, проверь этот номер: +1 (202) 555-0142!", "+1 (202) 555-0142"),
        ("Что известно об этом номере +1 202 555 0142?", "+1 202 555 0142"),
        ("Найди всю информацию по номеру +1-202-555-0142", "+1-202-555-0142"),
        ("Что за номер 2025550142?", "2025550142"),
        ("Кто звонил с номера +12025550142?", "+12025550142"),
        ("Чей номер +1 202‑555‑0142?", "+1 202‑555‑0142"),
        ("Проверь 00 1 202 555 0142", "00 1 202 555 0142"),
        (f"Осинт по номеру {NUMBER}", NUMBER),
        (f"Проверь номер {NUMBER} через OSINT", NUMBER),
        (f"Что можно узнать по номеру телефона {NUMBER}?", NUMBER),
        (f"{NUMBER} нөмірін тексер", NUMBER),
        ("Please look up this phone number +1 202 555 0142", "+1 202 555 0142"),
    ],
)
def test_extract_single_requested_phone(request_text, expected):
    assert phone_target(request_text) == expected


@pytest.mark.parametrize(
    "wording",
    [
        "Узнай ФИО владельца по номеру",
        "А Ф.И.О. владельца номера",
        "Кто владелец номера",
        "На кого зарегистрирован номер",
        "Кому принадлежит этот номер",
        "Как зовут владельца номера",
        "Найди публичные упоминания номера",
        "Найди рабочий контакт по номеру",
        "Проверь номер и узнай ФИО владельца",
        "Google-доркинг по номеру",
        "Осинт по номеру",
        "Пробей номер",
        "Найди информацию по номеру",
        "Что можно узнать по номеру",
        "Поищи номер в Google",
        "Погугли этот номер",
    ],
)
def test_public_phone_requests_route_to_web(wording):
    assert phone_request(f"{wording} {NUMBER}") == ("phoneweb", NUMBER)


@pytest.mark.parametrize(
    "text",
    [
        f"Проверь WhatsApp по номеру {NUMBER}",
        f"Проверь номер {NUMBER} в ватсапе",
        f"Есть WhatsApp у номера {NUMBER}?",
        f"Найди ссылку на WhatsApp для номера {NUMBER}",
        f"Агаточка, есть ли вацап у этого номера {NUMBER}?",
        f"У номера {NUMBER} есть WhatsApp?",
        f"Найди WhatsApp Business по номеру {NUMBER}",
    ],
)
def test_whatsapp_requests_search_for_a_published_link(text):
    assert phone_request(text) == ("whatsapp", NUMBER)


@pytest.mark.parametrize(
    ("text", "scope"),
    [
        (f"Найди объявления на OLX.kz по номеру {NUMBER}", ("olx",)),
        (f"Поищи номер {NUMBER} в объявлениях", ("olx",)),
        (f"Погугли, где был указан номер {NUMBER} в объявлениях ОЛХ", ("olx",)),
        (f"Проверь номер {NUMBER} в ВК и Instagram", ("vk", "instagram")),
        (f"Есть ли номер {NUMBER} в Инстаграме?", ("instagram",)),
        (f"Зарегистрирован ли номер {NUMBER} в ВКонтакте?", ("vk",)),
        (f"В каких соцсетях зарегистрирован номер {NUMBER}?", ("vk", "instagram")),
        (f"В каких объявлениях упоминался номер {NUMBER}?", ("olx",)),
        (f"На каких сайтах был зарегистрирован номер {NUMBER}?", True),
        (f"Где был опубликован номер {NUMBER}?", True),
    ],
)
def test_publication_requests_preserve_the_requested_sites(text, scope):
    assert phone_request(text) == ("publications", NUMBER, scope)


@pytest.mark.parametrize(
    "text",
    [
        NUMBER,
        f"Мой телефон {NUMBER}",
        f"Не проверяй номер {NUMBER}",
        f"Не делай осинт по номеру {NUMBER}",
        f"Проверь заказ {NUMBER}",
        f"Проверь номер бронирования {NUMBER}",
        f"Запиши номер {NUMBER} в контакты",
        f"Скажи, как по-английски «проверь номер {NUMBER}»",
        "Проверь номер 192.168.100.10",
        "Проверь номер 2026-11-28",
        "Проверь сумму +12025550142 тенге",
        "Проверь +42",
        "Проверь номер +12025550142 или +12025550143",
        f"/osint news проверь номер {NUMBER}",
        f"/files write заметка | проверь номер {NUMBER}",
        f"Проверь номер {NUMBER}\nа завтра поставь будильник",
        f"Не ищи ФИО владельца номера {NUMBER}",
        f"Он попросил меня погуглить номер {NUMBER}",
        f"Не гугли этот номер {NUMBER}",
        f"Что такое гугл-доркинг по номеру {NUMBER}?",
        f"Не проверяй WhatsApp по номеру {NUMBER}",
        f"Узнай статус в WhatsApp по номеру {NUMBER}",
        f"Напиши в WhatsApp на номер {NUMBER}",
        f"/osint news WhatsApp по номеру {NUMBER}",
        f"Не проверяй номер {NUMBER} в объявлениях OLX",
        f"В объявлении на OLX указан мой номер {NUMBER}",
        f"Номер {NUMBER} указан в объявлении на OLX",
        f"Зарегистрирован номер {NUMBER} в Instagram",
        f"Отправь на номер {NUMBER} объявление из Instagram",
        f"Восстанови аккаунт ВК по номеру {NUMBER}",
    ],
)
def test_non_lookup_messages_stay_on_their_original_route(text):
    assert phone_target(text) is None


def message(text, ident=1, **fields):
    return {
        "id": ident,
        "text": text,
        "owner_typed": True,
        "sent_at": int(time.time()),
        **fields,
    }


def test_natural_message_and_command_reach_lookup_before_model(tmp_path, monkeypatch):
    from osint import phone_lookup, phone_public_search

    lookup = Mock(return_value="Сведения из справочника")
    web = AsyncMock(return_value="Опубликованные контакты")
    monkeypatch.setattr(phone_lookup, "phone_report", lookup)
    monkeypatch.setattr(phone_public_search, "public_phone_report", web)
    app = App(tmp_path, provider=AsyncMock())
    requests = (
        (NATURAL, web),
        (f"/osint phoneweb {NUMBER}", web),
        (f"{NUMBER}\nпопробуй узнать всё, что возможно про этот номер", web),
        (f"Поищи номер {NUMBER} в Google", web),
        (f"Узнай ФИО владельца номера {NUMBER}", web),
        (f"/osint whatsapp {NUMBER}", web),
        (f"Проверь WhatsApp по номеру {NUMBER}", web),
        (f"/osint publications {NUMBER}", web),
        (f"Поищи номер {NUMBER} в объявлениях OLX", web),
        (f"/osint phone {NUMBER}", lookup),
        (f"Проверь номер {NUMBER}", lookup),
        (f"Узнай оператора по номеру {NUMBER}", lookup),
    )
    for ident, (text, backend) in enumerate(requests, start=1):
        outcome = asyncio.run(
            app.handle({"chat_id": 2, "messages": [message(text, ident)]})
        )
        assert outcome == {"text": backend.return_value}
    assert web.await_args_list == (
        [call(NUMBER)] * 5
        + [call(NUMBER, whatsapp=True)] * 2
        + [call(NUMBER, publications=True), call(NUMBER, publications=("olx",))]
    )
    assert lookup.call_args_list == [call(NUMBER)] * 3
    app.provider.infer.assert_not_awaited()


@pytest.mark.parametrize(
    "fields",
    [
        {"indirect": True},
        {"owner_typed": False},
        {"sent_at": 0},
        {"attachments": [{"kind": "image"}]},
    ],
)
def test_direct_owner_and_freshness_checks_apply_to_phone_lookup(fields, monkeypatch):
    from osint import phone_lookup, phone_public_search

    lookup = Mock()
    web = AsyncMock()
    monkeypatch.setattr(phone_lookup, "phone_report", lookup)
    monkeypatch.setattr(phone_public_search, "public_phone_report", web)
    for request in (
        NATURAL,
        f"/osint phoneweb {NUMBER}",
        f"/osint whatsapp {NUMBER}",
        f"Проверь WhatsApp по номеру {NUMBER}",
        f"/osint publications {NUMBER}",
        f"Поищи номер {NUMBER} в Instagram",
        f"Проверь номер {NUMBER}",
    ):
        result = asyncio.run(desktop_action_reply([message(request, **fields)]))
        assert result["text"]
    lookup.assert_not_called()
    web.assert_not_awaited()
