import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

from browser import adblock, manager
from tools import system_control


def test_fallback_profile_also_loads_installed_blocker(tmp_path, monkeypatch):
    monkeypatch.setattr(adblock, "install_directory", lambda: tmp_path / "extension")
    folder = adblock.install_directory()
    folder.mkdir()
    (folder / "manifest.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(manager.config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(manager.config, "BROWSER_ENABLED", True)
    context = MagicMock()
    launch = AsyncMock(side_effect=[OSError("profile in use"), context])
    driver = MagicMock()
    driver.chromium.launch_persistent_context = launch
    factory = MagicMock()
    factory.return_value.start = AsyncMock(return_value=driver)
    monkeypatch.setattr("playwright.async_api.async_playwright", factory)

    asyncio.run(manager.BrowserManager().start())

    assert launch.await_count == 2
    first, fallback = launch.await_args_list
    assert first.kwargs["user_data_dir"] == str(tmp_path / "browser_profile")
    assert fallback.kwargs["user_data_dir"] == ""
    for attempt in (first, fallback):
        assert f"--load-extension={folder}" in attempt.kwargs["args"]
        assert attempt.kwargs["channel"] == "chromium"


def test_regular_site_opens_in_agata_profile_with_blocker(tmp_path, monkeypatch):
    monkeypatch.setattr(adblock, "extension_path", lambda: tmp_path)
    monkeypatch.setattr(manager.config, "BROWSER_ENABLED", True)
    monkeypatch.setattr(manager.config, "BROWSER_HEADLESS", False)
    browser = MagicMock()
    browser.open_owner_page = AsyncMock()
    monkeypatch.setattr(manager, "get_browser_manager", lambda: browser)
    monkeypatch.setattr(manager, "run_browser_coro", asyncio.run)
    assert json.loads(system_control.open_browser("https://example.com"))["success"]
    browser.open_owner_page.assert_awaited_once_with("https://example.com")
