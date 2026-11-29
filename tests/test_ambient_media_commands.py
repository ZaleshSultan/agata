import pytest

from ambient.commands import parse, parse_media_request

SERIES = "https://yupikex.com/serial/ledi-bag-i-kot-nuar"


@pytest.mark.parametrize("link", [SERIES, f"[{SERIES}]({SERIES})"])
def test_return_and_requested_episode_with_link(link):
    assert parse(f"Когда я приду в комнату включи лбист 7 сезон 2 серия {link}") == (
        "create",
        {
            "scope": "room",
            "repeat": False,
            "action": {
                "type": "play_web_video",
                "provider": "url",
                "query": "лбист",
                "url": SERIES,
                "season": 7,
                "episode": 2,
            },
        },
    )


@pytest.mark.parametrize(
    "body",
    [
        "Леди Баг, сезон 7, серия 2 на Киного",
        "на сайте Kinogo Леди Баг S07E02",
        "Леди Баг 7-й сезон 2-я серия на https://user.kinogo.mu/",
    ],
)
def test_kinogo_search_can_be_deferred_or_played_now(body):
    action = {
        "type": "play_web_video",
        "provider": "kinogo",
        "query": "Леди Баг",
        "season": 7,
        "episode": 2,
    }
    assert parse("Включи " + body) == ("play_now", {"action": action})
    assert parse("Каждый раз, когда я зайду в комнату, поставь " + body) == (
        "create",
        {"scope": "room", "repeat": True, "action": action},
    )


def test_link_preserves_case_and_query_without_an_invented_title():
    url = "https://video.example.org/Media/A.b?Token=a%2Fx%3D&lang=RU"
    assert parse("запусти по ссылке\n" + url) == (
        "play_now",
        {"action": {"type": "play_web_video", "provider": "url", "url": url}},
    )
    assert parse_media_request("https://youtu.be/abcdefghijk") == {
        "type": "play_web_video",
        "provider": "url",
        "url": "https://youtu.be/abcdefghijk",
    }


def test_home_and_room_triggers_keep_their_existing_meaning():
    _, args = parse("когда я вернусь домой, включи на Киного Солярис")
    assert (
        args["trigger"] == "owner.arrived_home" and args["action"]["query"] == "Солярис"
    )
    assert parse(
        "Когда я приду домой и зайду в комнату, поставь Монеточку — Монополия на YouTube"
    ) == (
        "create",
        {"scope": "home", "repeat": False, "query": "Монеточку — Монополия"},
    )
    assert parse("включи Монеточку") is None
    assert parse("включи Монеточку на ютубе") == (
        "play_now",
        {"action": {"type": "play_youtube", "query": "Монеточку"}},
    )
    assert parse_media_request("Урок S03E07 на ютубе") == {
        "type": "play_web_video",
        "provider": "youtube",
        "query": "Урок",
        "season": 3,
        "episode": 7,
    }


@pytest.mark.parametrize(
    "target",
    [
        f"Сериал сезон 7 {SERIES}",
        "на Киного",
        "Сериал 0 сезон 2 серия на Киного",
        "Сериал S01E02 сезон 7 на Киного",
        "https://localhost/view",
        "https://user:password@video.org/watch",
        "file:///C:/private/video.mp4",
        "https://public.org/one https://public.org/two",
        f"[https://other.org/]({SERIES})",
        f"на YouTube Трейлер {SERIES}",
    ],
)
def test_invalid_media_requests_are_not_dispatched_as_immediate_actions(target):
    assert parse_media_request(target) is None
    assert parse("Когда я вернусь в комнату, включи " + target) == ("help", {})
