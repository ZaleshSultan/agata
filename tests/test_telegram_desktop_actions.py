import asyncio
import json
import time
from unittest.mock import Mock, patch

import httpx
import pytest

from telegram_agata import desktop_actions as desk
from telegram_agata import osint_server as server
from tools import system_control, volume


def message(text, **extras):
    return {
        "id": 1,
        "text": text,
        "owner_typed": True,
        "sent_at": int(time.time()),
        **extras,
    }


def reply(text, **extras):
    out = asyncio.run(desk.desktop_action_reply([message(text, **extras)]))
    return out["text"] if out else None


def test_direct_volume_commands_use_bounded_typed_arguments():
    with patch.object(
        desk, "_volume", return_value={"success": True, "volume": 37}
    ) as run:
        assert "37%" in reply("Агата, поставь громкость на 37 процентов")
        run.assert_called_once_with("volume_set", level=37)
        assert "37%" in reply("/volume -9")
        run.assert_called_with("volume_down", step=9)
        assert "37%" in reply("Какая сейчас громкость на компьютере?")
        run.assert_called_with("volume_get")
        assert "37%" in reply("Сделай громче")
        run.assert_called_with("volume_up", step=10)
        for text in ["/volume 130", "/volume ++4", "/volume 5; ping", "/volume 5 4"]:
            assert "/volume 35" in reply(text)
        assert run.call_count == 4


def test_read_volume_does_not_write_endpoint():
    with patch.object(volume, "_get_endpoint_volume") as endpoint:
        endpoint.return_value.GetMasterVolumeLevelScalar.return_value = 0.37
        assert json.loads(volume.control_volume(action="volume_get"))["volume"] == 37
        endpoint.return_value.SetMasterVolumeLevelScalar.assert_not_called()


def test_browser_open_requires_recent_direct_owner_and_preserves_path():
    from telegram_agata.browse_request import browse_url
    url = "https://example.org/CaseSensitive?Chapter=Two#Summary"
    commands = ["/open " + url, f"Открой {url} на моём компьютере"]
    with patch.object(desk.desktop_site, "public_page", return_value=url) as verify, patch.object(
        system_control, "open_browser", return_value='{"success":true}'
    ) as launch:
        for cmd in commands:
            assert browse_url(cmd) is None
            assert "example.org" in reply(cmd)
            verify.assert_awaited_with(url)
            launch.assert_called_with(url)
        for fields in ({"owner_typed": False}, {"indirect": True}, {"sent_at": 0}, {"attachments":[{}]}):
            assert reply(commands[0], **fields)
        assert verify.await_count == launch.call_count == 2
        assert desk.desktop_tool_for("/browse " + url) is None


def test_local_exchange_permissions_and_updates(tmp_path):
    from telegram_agata.desktop_files import file_reply
    private = tmp_path / "private.txt"
    private.write_text("private", encoding="utf-8")
    assert file_reply(tmp_path, "write", "example.txt", "Сохранить регистр")[0] == "success"
    assert file_reply(tmp_path, "write", "example.txt", "replace")[0] == "error"
    assert file_reply(tmp_path, "read", "example.txt") == ("success", "Сохранить регистр")
    assert file_reply(tmp_path, "mkdir", "example")[0] == "success"
    assert "example/" in file_reply(tmp_path, "list")[1]
    for name in ("..\\private.txt", "C:\\private.txt", "sample.txt:ads", "con.txt", "item.exe"):
        assert file_reply(tmp_path, "read", name)[0] == "error"
    assert private.read_text(encoding="utf-8") == "private"


def test_only_direct_requests_can_launch_music_and_read_windows():
    with patch("tools.content_play.play_content") as play, patch.object(desk,"window_reply") as windows:
        reply("Поставь Монеточку — Монополия", owner_typed=False)
        reply("Какие окна у меня открыты?", indirect=True)
        reply("Поставь Монеточку — Монополия", sent_at=0)
        play.assert_not_called()
        windows.assert_not_called()
        play.return_value = json.dumps({"success": True, "stage":"started", "verification":"not_available"})
        assert "не подтверждено" in reply("Поставь Монеточку — Монополия")
        play.assert_called_once()


def test_desktop_changes_require_individual_recent_owner_text():
    with patch.object(desk, "_volume") as run:
        for extra in (
            {"owner_typed": False},
            {"indirect": True},
            {"album_id": "5"},
            {"attachments": ["a"]},
            {"sent_at": int(time.time()) - 1200},
            {"sent_at": None},
            {"sent_at": True},
        ):
            assert isinstance(reply("/volume 5", **extra), str)
        assert asyncio.run(
            desk.desktop_action_reply([message("/volume 5"), message("да")])
        )
        assert reply("Вот пример: прибавь громкость") is None
        assert reply("цитата\n/volume 5") is None
        run.assert_not_called()


def test_open_and_media_only_use_fixed_catalog_and_commands():
    with patch.object(
        system_control, "open_catalog_app", return_value='{"success":true}'
    ) as launch:
        assert "notepad" in reply("Открой блокнот на компьютере")
        assert "chrome" in reply("/app chrome")
        assert "Приложения" in reply("/app c:/temp/a.exe")
        assert "Приложения" in reply("/app chrome --proxy-server=x")
        assert reply("Запусти cmd") is None
        assert launch.call_count == 2
    with patch.object(
        system_control, "control_media", return_value='{"success":true}'
    ) as control:
        assert "пауза" in reply("Поставь музыку на паузу!")
        control.assert_called_once_with("pause")
        assert "следующий" in reply("/media next")
        control.assert_called_with("next")
        assert "Команды плеера" in reply("/media next; exit")
        assert control.call_count == 2
    with patch.object(system_control, "_resolve_allowed_app") as resolve:
        assert (
            json.loads(system_control.open_catalog_app("cmd.exe"))["success"] is False
        )
        resolve.assert_not_called()


def test_turn_off_targets_only_the_managed_player():
    with patch("media.session.get_media_session") as get_session, patch.object(
        system_control, "control_media"
    ) as global_transport:
        session = get_session.return_value
        session.page = None
        assert "Что выключить?" in reply("Выключи")
        session.page = Mock()
        session.page.is_closed.return_value = False
        session.dispatch_command_sync.return_value = True
        assert "Остановила" in reply("Агата, выключи!")
        session.dispatch_command_sync.assert_called_once_with("stop")
        session.dispatch_command_sync.return_value = False
        assert "Не удалось" in reply("Выключи")
        for attr in ({"indirect": True}, {"attachments": [{}]}, {"sent_at": 0}):
            assert "Остановила" not in reply("Выключи", **attr)
        assert session.dispatch_command_sync.call_count == 2
        assert reply("Выключи ноутбук") is None
        global_transport.assert_not_called()


ID = "a26cbc93-2805-477a-ab65-d304be32ae07"
PATH = "/api/v1/investigations/" + ID
SCOPE = {
    "id": ID,
    "target_type": "organization",
    "target": "example",
    "depth": "quick",
    "status": "completed",
    "collectors": ["github"],
}


@pytest.fixture
def platform(monkeypatch):
    records = []
    responses = {}
    for key, val in {
        "ENABLED": "true",
        "API_URL": "https://example.test",
        "API_TOKEN": "fixture",
    }.items():
        monkeypatch.setenv("AGATA_OSINT_" + key, val)
    original = httpx.AsyncClient

    def respond(req):
        records.append(req)
        assert req.method == "GET"
        status, obj = responses[req.url.path]
        return httpx.Response(status, json=obj)

    def client(**kwargs):
        assert kwargs["trust_env"] is False and kwargs["follow_redirects"] is False
        return original(transport=httpx.MockTransport(respond), **kwargs)

    monkeypatch.setattr(server.httpx, "AsyncClient", client)
    return responses, records


def test_osint_service_readiness_verifies_git_source(platform):
    responses, records = platform
    responses.update(
        {
            "/health/ready": (200, {"status": "ready"}),
            "/api/v1/collectors": (
                200,
                [
                    {
                        "name": "github",
                        "available": True,
                        "enabled": True,
                        "target_types": ["github_repo", "organization"],
                    }
                ],
            ),
        }
    )
    assert "организаций доступен" in reply("/osint_server status")
    assert "Authorization" not in records[0].headers
    assert records[1].headers["Authorization"] == "Bearer fixture"
    assert "отдельно" in reply("/osint_server status", indirect=True)
    assert len(records) == 2
    responses["/api/v1/collectors"] = (403, {"error": "do-not-display"})
    assert reply("/osint_server status") == "Сервер Agata OSINT отклонил доступ."


def test_osint_token_file_stays_out_of_replies(platform, monkeypatch, tmp_path):
    responses, records = platform
    token = tmp_path / "token.txt"
    token.write_text("test-file-token\n", encoding="ascii")
    monkeypatch.setenv("AGATA_OSINT_API_TOKEN_FILE", str(token))
    responses.update(
        {"/health/ready": (200, {"status": "ready"}), "/api/v1/collectors": (200, [])}
    )
    assert "недоступен" in reply("/osint_server status")
    assert records[-1].headers["Authorization"] == "Bearer test-file-token"
    assert "Authorization" not in records[0].headers


def test_remote_findings_limited_to_named_public_github_repo_and_org(platform):
    responses, records = platform
    ev = {
        "investigation_id": ID,
        "provider": "github",
        "source_url": "https://github.com/example/project",
        "collected_at": 1764028800,
        "data": {
            "full_name": "example/project",
            "language": "Python",
            "stargazers_count": 17,
            "token": "private-fixture",
        },
        "excerpt": "untrusted-fixture",
    }
    responses[PATH] = (200, SCOPE)
    responses[PATH + "/results"] = (
        200,
        {
            "investigation": SCOPE,
            "evidence": [
                ev,
                {**ev, "source_url": "https://example.net/malice"},
                {**ev, "provider": "other"},
                {**ev, "source_url": "https://github.com/another/project"},
                {**ev, "data": {"private": True}},
                {**ev, "source_url": "https://github.com/example/project/issues"},
            ],
        },
    )
    message_text = reply("/osint_server report " + ID)
    assert "17" in message_text and "Python" in message_text and "UTC" in message_text
    assert message_text.count("https://") == 1 and "fixture" not in message_text
    assert [req.url.path for req in records] == [PATH, PATH + "/results"]


def test_personal_or_unbounded_remote_jobs_never_open_results(platform, monkeypatch):
    responses, records = platform
    for disallowed in [
        {"target_type": "username"},
        {"depth": "deep"},
        {"collectors": ["github", "web_search"]},
    ]:
        responses[PATH] = (200, {**SCOPE, **disallowed})
        assert "одним источником GitHub" in reply("/osint_server report " + ID)
    assert [req.url.path for req in records] == [PATH] * 3
    assert "UUID" in reply("/osint_server report ../../bad")
    monkeypatch.setenv("AGATA_OSINT_API_URL", "http://example.test")
    assert "Проверь HTTPS" in reply("/osint_server status")
    monkeypatch.setenv("AGATA_OSINT_ENABLED", "0")
    assert "выключено" in reply("/osint_server status")
    assert len(records) == 3
