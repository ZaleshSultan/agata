"""Build the owner's welcome routine solely from local typed settings."""

from datetime import datetime
from random import SystemRandom


def greeting(previous="", now=None, *, context=None):
    hour = (now or datetime.now().astimezone()).hour
    if hour < 5:
        salutation = "Доброй ночи"
    elif hour < 12:
        salutation = "Доброе утро"
    elif hour < 18:
        salutation = "Добрый день"
    else:
        salutation = "Добрый вечер"
    context = context or {}
    if context.get("scope") == "room":
        choices = [
            f"{salutation}. С возвращением в комнату.",
            f"{salutation}. Рада, что ты снова здесь.",
        ]
    elif context.get("scope") == "home":
        choices = [
            f"{salutation}. Добро пожаловать домой.",
            f"{salutation}. Дома тебя ждали.",
        ]
    else:
        choices = [
            f"{salutation}. Рада тебя видеть.",
            f"{salutation}. Устраивайся поудобнее.",
        ]
    if context.get("long_absence"):
        choices.append(f"{salutation}. Давно тебя не видела. С возвращением.")
    return SystemRandom().choice([text for text in choices if text != previous])


def welcome_actions(settings):
    """Default stays silent. Each enabled action is independently executable."""
    if not isinstance(settings, dict) or settings.get("enabled") is not True:
        return []
    actions = [
        {"type": key}
        for key in (
            "stop_observation",
            "greet",
            "speak_reminders",
            "lifeos_brief",
            "away_summary",
        )
        if settings.get(key) is True
    ]
    query = settings.get("youtube_query")
    if isinstance(query, str) and 0 < len(query.strip()) <= 200:
        actions.append({"type": "play_youtube", "query": query.strip()})
    apps = settings.get("apps", [])
    if isinstance(apps, list):
        for app in dict.fromkeys(a for a in apps if isinstance(a, str)):
            actions.append({"type": "open_app", "app": app})
    return actions
