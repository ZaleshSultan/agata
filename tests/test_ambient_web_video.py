import asyncio
import socket
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from ambient.video_network import public_addresses
from ambient.web_video import choose_episode, episode_label, play_url, regional_denial

CATALOG = "https://shows.example/serial/miraculous"
EPISODE = CATALOG + "/7-sezon/2-seriya"


def test_watch_page_uses_requested_show_and_exact_numbers():
    links = [
        {"href": "https://other.example/serial/miraculous/7-sezon/2-seriya"},
        {"href": "https://shows.example/serial/different/7-sezon/2-seriya"},
        {"href": CATALOG + "/7-sezon/22-seriya"},
        {"href": CATALOG + "/6-sezon/2-seriya"},
    ]
    assert choose_episode(CATALOG, links, 7, 2) is None
    links.extend([{"href": EPISODE, "label": "2 Кризалис"}] * 2)
    assert choose_episode(CATALOG, links, 7, 2) == EPISODE
    assert episode_label("Леди Баг — 7 сезон, 2 серия «Кризалис»", (7, 2))
    assert not episode_label("Леди Баг — 7 сезон, 22 серия", (7, 2))


def test_regional_reason_requires_an_explicit_notice():
    assert regional_denial("Этот ролик недоступен для просмотра в вашей стране.")
    assert regional_denial("Video is not available in your region")
    assert not regional_denial("Плеер временно недоступен.")


@pytest.mark.asyncio
async def test_public_transport_connects_only_to_an_already_verified_peer(monkeypatch):
    loop = asyncio.get_running_loop()
    ips = ["1.1.1.1", "127.0.0.1"]

    async def resolve(host, port, **kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port)) for ip in ips]

    monkeypatch.setattr(loop, "getaddrinfo", resolve)
    with pytest.raises(ValueError):
        await public_addresses("mixed.example", 443)
    ips.pop()
    assert await public_addresses("public.example", 443) == ["1.1.1.1"]
    with pytest.raises(ValueError):
        await public_addresses("public.example", 3389)


@pytest.mark.asyncio
async def test_invalid_action_never_opens_the_browser():
    assert (await play_url("file:///C:/private.mp4"))["detail"] == "invalid_media_url"
    assert (await play_url(CATALOG, season=7, episode=False))[
        "detail"
    ] == "invalid_episode"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("response_type", "selection", "expect_audio"),
    [
        ("audio/mpeg", {}, True),
        ("text/html", {}, False),
        ("audio/mpeg", {"season": 7, "episode": 2}, False),
    ],
)
async def test_audio_only_proof_is_scoped_to_a_direct_audio_response(
    monkeypatch, response_type, selection, expect_audio
):
    from ambient import web_video

    url = "https://media.example/watch"
    page = SimpleNamespace(url=url)
    monkeypatch.setattr(web_video._Player, "open", AsyncMock(return_value=page))
    monkeypatch.setattr(web_video, "navigate", AsyncMock(return_value=response_type))
    monkeypatch.setattr(web_video, "select_episode", AsyncMock(return_value=None))
    monkeypatch.setattr(web_video, "verify_episode_page", AsyncMock(return_value=True))
    verify = AsyncMock(return_value=1.0)
    monkeypatch.setattr(web_video, "_verified_video", verify)
    assert (await play_url(url, **selection, close_after_verify=True))["ok"]
    verify.assert_awaited_once_with(page, direct_audio=expect_audio)
