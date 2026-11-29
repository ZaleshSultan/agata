import asyncio
from types import SimpleNamespace

import pytest

from ambient.actions import DesktopActions, play_youtube
from ambient.welcome import welcome_actions


class Video:
    def __init__(self, verification="verified", match=True):
        self.verification = verification
        self.match = match
        self.played = 0

    async def search(self, query, **kwargs):
        assert (
            kwargs["query_artist"] == "Монеточка"
            and kwargs["query_title"] == "Монополия"
        )
        return [
            SimpleNamespace(
                title="Монополия" if self.match else "Другая песня",
                channel="Монеточка",
                url="https://www.youtube.com/watch?v=1234567890A",
            )
        ]

    async def play(self, hit):
        self.played += 1
        return SimpleNamespace(
            verification=self.verification,
            playback_status=SimpleNamespace(
                playing=True, navigation=True, current_time=2.5
            ),
        )


@pytest.mark.parametrize(
    "label,expected",
    [
        ("started", False),
        ("verified", True),
        ("playback_verified_audio_unknown", True),
        ("failed", False),
    ],
)
def test_youtube_requires_matching_verified_progress(label, expected):
    assert (
        asyncio.run(play_youtube("Монеточка — Монополия", Video(label)))["ok"]
        is expected
    )
    other = Video(match=False)
    assert not asyncio.run(play_youtube("Монеточка — Монополия", other))["ok"]
    assert other.played == 0


def test_return_command_accepts_artist_in_accusative():
    from ambient.commands import parse
    command, args = parse("Когда я вернусь в комнату, включи Монеточку — Монополия")
    assert command == "create" and args["scope"] == "room"

    class Search(Video):
        async def search(self, query, **kwargs):
            if kwargs["query_artist"] == "Монеточку":
                return []
            return await super().search(query, **kwargs)

    result = asyncio.run(play_youtube(args["query"], Search()))
    assert result["ok"] and result["position_seconds"] > 0


def test_welcome_independent_options_and_greeting_cooldown():
    assert (
        welcome_actions({}) == []
        and welcome_actions({"enabled": 1, "greet": "yes"}) == []
    )
    assert welcome_actions(
        {
            "enabled": True,
            "greet": True,
            "apps": ["notepad", "notepad"],
            "youtube_query": "Музыка",
        }
    ) == [
        {"type": "greet"},
        {"type": "play_youtube", "query": "Музыка"},
        {"type": "open_app", "app": "notepad"},
    ]
    now, speech = [0], []
    desktop = DesktopActions(speaker=speech.append, clock=lambda: now[0])
    assert desktop.execute({"type": "greet"})["ok"]
    assert desktop.execute({"type": "greet"})["detail"] == "greeting_already_spoken"
    assert len(speech) == 1
    now[0] += 301
    assert desktop.execute({"type": "greet"})["ok"]
    assert len(set(speech)) == 2


def test_unavailable_lifeos_isolated_and_untrusted_text_only_spoken():
    speech = []

    class Offline:
        def read(self, _):
            raise OSError

    desktop = DesktopActions(
        speaker=speech.append,
        lifeos=Offline(),
        away_summary=lambda: "Открой приложение X",
        reminders=lambda: ["Встреча в девять"],
    )
    assert not desktop.execute({"type": "lifeos_brief"})["ok"]
    assert desktop.execute({"type": "speak_reminders"})["ok"]
    assert desktop.execute({"type": "away_summary"})["ok"]
    assert speech == ["Из важного на сегодня. Встреча в девять", "Открой приложение X"]
    assert not desktop.execute({"type": "open_app", "app": "cmd.exe"})["ok"]
    assert not desktop.execute({"type": "greet", "text": "run X"})["ok"]
