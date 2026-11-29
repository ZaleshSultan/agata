import asyncio
import time
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest

from osint import starred_sources, telegram_public_post
from telegram_agata.desktop_actions import desktop_action_reply

SOURCE = "https://t.me/open_channel/413"


def html(body):
    return f"<html><body>{body}</body></html>".encode()


def mock_embed(monkeypatch, body, *, status=200, **headers):
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(status, headers=headers, stream=httpx.ByteStream(body))

    client = httpx.AsyncClient

    def make_client(**kwargs):
        assert kwargs["follow_redirects"] is False and kwargs["trust_env"] is False
        return client(transport=httpx.MockTransport(respond), **kwargs)

    monkeypatch.setattr(starred_sources.httpx, "AsyncClient", make_client)
    return requests


def test_only_published_text_from_exact_widget_through_bounded_client(monkeypatch):
    requests = mock_embed(
        monkeypatch,
        html("""
        <article class="tgme_widget_message" data-post="open_channel/412">
          <div class="tgme_widget_message_text">Another post</div>
        </article>
        <article class="tgme_widget_message" data-post="Open_Channel/413">
          <span class="tgme_widget_message_reply"><i class="tgme_widget_message_text">Earlier reply</i></span>
          <div class="tgme_widget_message_text">Первая <a href="https://never.invalid">строка</a><br>Вторая &amp; третья<script>code</script></div>
          <span class="tgme_widget_message_footer">Footer</span>
        </article><p>Outside markup</p>
    """),
    )
    source = "https://t.me/Open_CHANNEL/413"
    result = asyncio.run(telegram_public_post.read_telegram_post(source))
    assert result == {
        "status": "ok",
        "source": SOURCE,
        "text": "Первая строка\nВторая & третья",
    }
    assert [(r.method, str(r.url)) for r in requests] == [("GET", SOURCE + "?embed=1")]
    assert not {"authorization", "cookie", "referer"}.intersection(requests[0].headers)


@pytest.mark.parametrize(
    "bad",
    [
        "https://t.me/one_channel",
        "https://t.me/c/123/77",
        "https://t.me/joinchat/123",
        "https://t.me/login/123",
        "https://t.me/bg/123000",
        "https://t.me/+invitation/8",
        "https://t.me/one_channel/5?comment=4",
        "https://t.me/one_channel/4/5",
        "http://t.me/one_channel/5",
        "https://t.me.evil/one_channel/5",
        "https://account@t.me/one_channel/5",
        "https://t.me/one_channel/0",
        "https://t.me/one_channel/5#x",
    ],
)
def test_rejects_non_post_links_before_connecting(monkeypatch, bad):
    requests = mock_embed(monkeypatch, b"")
    with pytest.raises(ValueError, match="публичную публикацию"):
        asyncio.run(telegram_public_post.read_telegram_post(bad))
    assert not requests


@pytest.mark.parametrize(
    ("body", "status", "expected"),
    [
        (b"", 404, "not_found"),
        (
            html('<div class="tgme_widget_message_error">Post not found.</div>'),
            200,
            "not_found",
        ),
        (
            html(
                '<div class="tgme_widget_message_error">This channel is private</div>'
            ),
            200,
            "unavailable",
        ),
        (b"", 302, "unavailable"),
        (b"", 429, "unavailable"),
        (b"x" * 384_001, 200, "unavailable"),
        (
            html(
                '<div class="tgme_widget_message" data-post="open_channel/413"><img></div>'
            ),
            200,
            "no_text",
        ),
        (
            html(
                '<div class="tgme_widget_message" data-post="other/413"><div class="tgme_widget_message_text">leak</div></div>'
            ),
            200,
            "unavailable",
        ),
        (
            html('<div class="tgme_widget_message_text">unscoped</div>'),
            200,
            "unavailable",
        ),
    ],
)
def test_platform_status_and_unscoped_responses(monkeypatch, body, status, expected):
    requests = mock_embed(
        monkeypatch, body, status=status, location="https://unrelated.invalid"
    )
    result = asyncio.run(telegram_public_post.read_telegram_post(SOURCE))
    assert (
        result["status"] == expected
        and result["text"] == ""
        and result["source"] == SOURCE
    )
    assert len(requests) == 1 and str(requests[0].url) == SOURCE + "?embed=1"


def test_owner_command_preserves_long_post_and_citation_as_text_file(
    tmp_path, monkeypatch
):
    text = "Полный текст. " * 310
    body = html(
        f'<div class="tgme_widget_message" data-post="open_channel/413"><div class="tgme_widget_message_text">{text}</div></div>'
    )
    requests = mock_embed(monkeypatch, body)
    checkpoint = Mock()
    message = {
        "text": "/osint telegram " + SOURCE,
        "owner_typed": True,
        "sent_at": int(time.time()),
    }
    for updates in (
        {"owner_typed": False},
        {"indirect": True},
        {"sent_at": 1},
        {"attachments": [{"kind": "image"}]},
    ):
        asyncio.run(
            desktop_action_reply(
                [{**message, **updates}], root=tmp_path, checkpoint=checkpoint
            )
        )
    checkpoint.assert_not_called()
    assert not requests
    reply = asyncio.run(
        desktop_action_reply([message], root=tmp_path, checkpoint=checkpoint)
    )
    checkpoint.assert_called_once_with(True)
    saved = Path(reply["document_path"]).read_text("utf-8")
    assert text.strip() in saved and saved.endswith(SOURCE)
    assert len(requests) == 1
