import asyncio
import time
from unittest.mock import AsyncMock, Mock, patch

from telegram_agata.entry import App
from telegram_agata.project_checkpoint import project_reply


def telegram(app, ident, text, **extra):
    msg = {
        "id": ident,
        "text": text,
        "sent_at": int(time.time()),
        "owner_typed": True,
        **extra,
    }
    return asyncio.run(app.owner_request(event={"messages": [msg]}))["text"]


def desktop(app, text):
    return asyncio.run(app.owner_request(text=text))["text"]


def test_cross_surface_restart_update_and_explicit_open(tmp_path):
    app = App(tmp_path, Mock())
    first = "Введение готово, завтра начну с графиков.\nФайл: отчёт.xlsx"
    assert first in telegram(app, 1, "На сегодня всё по проекту Отчёт. " + first)
    restarted = App(tmp_path, Mock())
    assert first in desktop(restarted, "Агата, на чём мы остановились?")
    assert "отчёт.xlsx" in desktop(restarted, "Откуда ты это помнишь?")
    shared = tmp_path / "shared-files"
    shared.mkdir()
    (shared / "отчёт.xlsx").touch()
    with patch("telegram_agata.desktop_files.os.startfile", create=True) as opener:
        assert first in desktop(restarted, "Продолжим отчет")
        opener.assert_not_called()
        assert "Windows" in desktop(restarted, "Открой файл")
        opener.assert_called_once_with(str(shared / "отчёт.xlsx"), "open")
    assert "Выводы" in desktop(restarted, "На сегодня всё. Выводы готовы")
    assert first not in telegram(restarted, 2, "Продолжим отчёт")
    assert len(restarted.state.records()) == 1


def test_project_choice_survives_restart_and_clear_preserves_saved_notes(tmp_path):
    app = App(tmp_path, Mock())
    assert "К какому проекту" in telegram(
        app, 1, "На сегодня всё. Остались схема и подписи."
    )
    app = App(tmp_path, Mock())
    assert "подписи" in desktop(app, "Проект Учебный отчёт")
    assert "Рецензия" in desktop(
        app, "На сегодня всё по проекту Рецензия. Сверить ссылки"
    )
    desktop(app, "/new")
    clarification = telegram(app, 2, "Где мы остановились?")
    assert "Учебный отчёт" in clarification and "Рецензия" in clarification
    assert "подписи" in telegram(app, 3, "Проект Учебный отчёт")
    assert "ссылки" in desktop(app, "Продолжим Рецензия")
    assert "ссылки" not in desktop(app, "На чём мы остановились в проекте Другой?")


def test_corrections_forgetting_and_no_save_apply_to_project(tmp_path):
    app = App(tmp_path, Mock())
    desktop(app, "/project Agata")
    assert "Где остановились" in desktop(app, "Закончили на сегодня")
    desktop(app, "Итог: Узнать ответ")
    record = app.state.records()[0]
    desktop(app, f"/correct {record['id']} Проверить расчёты")
    assert "Проверить расчёты" in desktop(app, "Продолжим Agata")
    ident = app.state.records()[0]["id"]
    app.state.change(ident)
    assert "Пока нет" in desktop(app, "На чём мы остановились?")
    readonly = App(tmp_path, Mock(), save_facts=False)
    assert "отключено" in desktop(
        readonly, "На сегодня всё по проекту Agata. Не сохранять"
    )
    assert not readonly.state.records()


def test_voice_note_and_limited_document_open(tmp_path):
    app = App(tmp_path, Mock())
    files = tmp_path / "telegram" / "files"
    files.mkdir(parents=True)
    voice = files / "test.ogg"
    voice.write_bytes(b"fixture")
    text = "На сегодня всё по проекту Лекция. Проверить даты.\nФайл: ../outside.txt"
    result = {"status": "success", "text": text, "raw_text": text, "language": "ru"}
    app.media.transcribe = AsyncMock(return_value=result)
    note = {
        "id": 21,
        "owner_voice": True,
        "attachments": [{"id": "v", "kind": "voice", "path": str(voice)}],
    }
    response = asyncio.run(app.owner_request(event={"messages": [note]}))
    assert "Запомнила" in response["text"]
    with patch("telegram_agata.desktop_files.os.startfile", create=True) as opener:
        assert "папки обмена" in desktop(app, "Открой файл")
        opener.assert_not_called()


def test_resource_kind_and_project_switch_never_open_the_previous_document(tmp_path):
    app = App(tmp_path, Mock())
    desktop(
        app,
        "На сегодня всё по проекту Альфа. Черновик\nФайл: а.pdf\nСсылка: https://example.org/",
    )
    item = {"id": 42, "sent_at": int(time.time())}
    assert (
        asyncio.run(
            project_reply(app, "На сегодня всё готово?", item, surface="desktop")
        )
        is None
    )
    with (
        patch(
            "telegram_agata.project_checkpoint.open_owner_site", new_callable=AsyncMock
        ) as site,
        patch("telegram_agata.project_checkpoint.open_shared_document") as document,
    ):
        site.return_value = ("success", "Ссылка открыта")
        document.return_value = ("success", "Документ открыт")
        assert desktop(app, "Открой файл") == "Документ открыт"
        document.assert_called_once_with(tmp_path, "а.pdf")
        site.assert_not_awaited()
        assert desktop(app, "Открой ссылку") == "Ссылка открыта"
        site.assert_awaited_once_with("https://example.org/")
        assert "Пока нет" in desktop(app, "Продолжим проект Бета")
        assert "Бета" in desktop(app, "Открой файл")
        desktop(app, "/new")
        assert "Сначала выбери проект" in desktop(app, "Открой файл")
        document.assert_called_once()


def test_editing_note_starting_with_file_label_preserves_project(tmp_path):
    app = App(tmp_path, Mock())
    desktop(app, "На сегодня всё по проекту Курсовая. План готов.")
    ident = app.state.records()[0]["id"]
    desktop(app, f"/correct {ident} Файл: черновик.docx")
    answer = desktop(app, "Продолжим Курсовая")
    assert "«Курсовая»" in answer and "Файл: черновик.docx" in answer


def test_spoken_resource_command_uses_telegram_voice_mode(tmp_path):
    app = App(tmp_path, Mock())
    desktop(app, "На сегодня всё по проекту Доклад. Ссылка: https://example.org/report")
    app.state.configure("mode", "voice")
    folder = tmp_path / "telegram" / "files"
    folder.mkdir(parents=True)
    clip = folder / "request.ogg"
    clip.write_bytes(b"input")
    app.media.transcribe = AsyncMock(
        return_value={
            "status": "success",
            "text": "Открой ссылку",
            "raw_text": "Открой ссылку",
            "language": "ru",
        }
    )
    app.media.synthesize = AsyncMock(
        return_value={"status": "success", "data": b"output", "duration": 1}
    )
    item = {
        "id": 9,
        "owner_voice": True,
        "sent_at": int(time.time()),
        "attachments": [{"id": "v9", "kind": "voice", "path": str(clip)}],
    }
    with patch(
        "telegram_agata.project_checkpoint.open_owner_site", new_callable=AsyncMock
    ) as opened:
        opened.return_value = ("success", "Передала ссылку браузеру.")
        answer = asyncio.run(app.owner_request(event={"messages": [item]}))
        opened.assert_awaited_once_with("https://example.org/report")
        assert "voice_path" in answer and "text" not in answer
