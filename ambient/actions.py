"""Typed personal actions for a confirmed return, run in the owner's local session."""

import base64
import json
import os
import re
import subprocess
import threading
import time
from itertools import islice
from pathlib import Path

from .media_request import MEDIA_TYPES, valid_media
from .welcome import greeting


def result(ok, detail, **fields):
    return {"ok": ok, "detail": detail, **fields}


def speak_local(text):
    """Speak plain UTF-8 text via the local Russian SAPI voice, without saving audio."""
    if os.name != "nt":
        raise RuntimeError("Windows speaker unavailable")
    script = r"""
$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
  $v = $s.GetInstalledVoices() | Where-Object {
      $_.Enabled -and $_.VoiceInfo.Culture.TwoLetterISOLanguageName -eq 'ru' -and
      (!$env:AGATA_SYSTEM_VOICE -or $_.VoiceInfo.Name -eq $env:AGATA_SYSTEM_VOICE)
  } | Select-Object -First 1
  if (!$v) { exit 2 }
  $s.SelectVoice($v.VoiceInfo.Name)
  $reader = New-Object System.IO.StreamReader([Console]::OpenStandardInput(), [Text.Encoding]::UTF8)
  $s.SetOutputToDefaultAudioDevice()
  $s.Speak($reader.ReadToEnd())
} finally { $s.Dispose() }
"""
    # User and LifeOS text is stdin, never PowerShell code or SSML.
    shell = Path(
        os.environ["SystemRoot"], "System32/WindowsPowerShell/v1.0/powershell.exe"
    )
    encoded = base64.b64encode(script.encode("utf-16le")).decode("ascii")
    subprocess.run(
        [str(shell), "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
        input=text[:700].encode(),
        timeout=100,
        check=True,
        capture_output=True,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )


async def play_youtube(query, provider=None, *, season=None, episode=None):
    if provider is None:
        from media.youtube import YouTubeProvider

        provider = YouTubeProvider()
    # Split only on a separate dash; names like 'a-ha' are valid.
    parts = re.split(r"\s+[-–—]\s+", query, maxsplit=1) if season is None else [query]
    artist, title = (parts[0], parts[1]) if len(parts) == 2 else ("", query)
    requests = [(artist, title)]
    if artist and re.fullmatch(r"[А-Яа-яЁё]+[ую]", artist):
        from media.parser import _normalize_russian_noun

        normalized = _normalize_russian_noun(artist)
        if normalized != artist:
            requests.append((normalized, title))
    word_sets = [set(re.findall(r"\w+", f"{a} {t}".casefold())) for a, t in requests]
    for a, t in requests:
        search_text = f"{a} {t}".strip()
        if season is not None:
            search_text += f" {season} сезон {episode} серия"
        hits = await provider.search(
            search_text,
            content_type="music" if a else "general",
            query_artist=a,
            query_title=t,
        )
        for hit in hits:
            if season is not None:
                from .web_video import episode_label

                if not episode_label(hit.title, (season, episode)):
                    continue
            haystack = set(re.findall(r"\w+", f"{hit.title} {hit.channel}".casefold()))
            if any(words and words <= haystack for words in word_sets) and re.fullmatch(
                r"https://www\.youtube\.com/watch\?v=[\w-]{11}", hit.url, re.ASCII
            ):
                break
        else:
            continue
        break
    else:
        return result(False, "youtube_match_missing")
    playback = await provider.play(hit)
    state = playback.playback_status
    if (
        playback.verification not in {"verified", "playback_verified_audio_unknown"}
        or not state
        or not state.navigation
        or not state.playing
        or state.current_time <= 0
    ):
        return result(False, "youtube_playback_unconfirmed")
    return result(
        True,
        playback.verification,
        position_seconds=round(state.current_time, 2),
        video_url=hit.url,
    )


async def play_media(action):
    options = {k: action[k] for k in ("season", "episode") if k in action}
    if action["type"] == "play_youtube" or action.get("provider") == "youtube":
        return await play_youtube(action["query"], **options)
    from .web_video import play_url

    if action["provider"] == "kinogo":
        return await play_url(
            "https://user.kinogo.mu/", kinogo_query=action["query"], **options
        )
    return await play_url(action["url"], **options)


class DesktopActions:
    def __init__(
        self,
        *,
        stop_observation=None,
        away_summary=None,
        reminders=None,
        lifeos=None,
        greeting_context=None,
        allowed_apps=None,
        speaker=speak_local,
        clock=time.monotonic,
    ):
        self.stop_observation = stop_observation
        self.away_summary = away_summary
        self.reminders = reminders
        self.lifeos = lifeos
        self.greeting_context = greeting_context
        self.allowed_apps = frozenset(allowed_apps or ())
        self._speak = speaker
        self._clock = clock
        self._greet_lock = threading.Lock()
        self._greet_at = float("-inf")
        self._previous = ""

    def execute(self, action):
        """Every unsuccessful side effect is explicitly reported to the journal."""
        if not isinstance(action, dict) or not isinstance(
            kind := action.get("type"), str
        ):
            return result(False, "invalid_action")
        if kind in MEDIA_TYPES:
            if not valid_media(action):
                return result(False, "invalid_parameters")
        elif set(action) != ({"type", "app"} if kind == "open_app" else {"type"}):
            return result(False, "invalid_parameters")
        try:
            if kind == "greet":
                with self._greet_lock:
                    if self._clock() - self._greet_at < 300:
                        return result(True, "greeting_already_spoken")
                    context = self.greeting_context() if self.greeting_context else {}
                    phrase = greeting(self._previous, context=context)
                    self._speak(phrase)
                    self._previous, self._greet_at = phrase, self._clock()
                return result(True, "greeting_spoken")
            if kind == "stop_observation" and self.stop_observation:
                stopped = self.stop_observation() is not False
                return result(
                    stopped, "observation_stopped" if stopped else "stop_failed"
                )
            if kind == "away_summary" and self.away_summary:
                summary = self.away_summary()
                if not isinstance(summary, str) or not summary.strip():
                    return result(False, "summary_unavailable")
                self._speak(summary[:700])
                return result(True, "absence_summary_spoken")
            if kind == "speak_reminders" and self.reminders:
                upcoming = [str(r)[:140] for r in islice(self.reminders(), 3)]
                if upcoming:
                    self._speak("Из важного на сегодня. " + ". ".join(upcoming))
                return result(True, "reminders_spoken" if upcoming else "no_reminders")
            if kind == "lifeos_brief":
                from telegram_agata.lifeos import LifeOSClient
                from telegram_agata.planning import describe, select_items

                client = self.lifeos or LifeOSClient.from_env()
                value = client.read("deadlines")
                if value.get("status") not in ("success", "partial", "empty"):
                    return result(False, "lifeos_unavailable")
                brief = select_items(value, "deadlines", "Ближайшие дедлайны")
                self._speak(describe(brief).replace("\n", ". ")[:700])
                return result(True, "lifeos_brief_spoken")
            if kind == "open_app":
                app = action["app"]
                if not isinstance(app, str) or app not in self.allowed_apps:
                    return result(False, "app_not_allowed")
                from tools.system_control import open_catalog_app

                launched = json.loads(open_catalog_app(app)).get("success") is True
                return result(
                    launched, "app_launched" if launched else "app_unavailable"
                )
            if kind in MEDIA_TYPES:
                from browser.manager import run_browser_coro

                return run_browser_coro(play_media(action), timeout=85)
        except (
            OSError,
            ValueError,
            TypeError,
            AttributeError,
            KeyError,
            ImportError,
            RuntimeError,
            subprocess.SubprocessError,
        ):
            # OS exceptions may contain sensitive paths, playback URLs or spoken contents.
            return result(False, kind + "_failed")
        return result(False, "action_unavailable")
