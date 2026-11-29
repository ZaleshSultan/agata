"""Exercise spoken interruption without opening audio devices or loading a model."""

import sys
import threading
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from tts.base import playback_cancelled
from tts.manager import TTSManager
from tts.pyttsx3_engine import PyTTSx3Engine
from tts.xtts_engine import XTTSEngine
from voice_interrupt import clarification, listen_during_reply


@pytest.mark.parametrize(("utterance", "reply", "expected"), [
    ("Агата, подожди, я про завтра.", "Сегодня две пары.", "я про завтра"),
    ("Стоп!", "Сегодня две пары.", ""),
    ("Сегодня две пары. Стоп!", "Сегодня две пары.", ""),
    ("Подожди, я про завтра.", "Скажи «подожди, я про завтра».", None),
    ("Стоп.", "Скажи «стоп», чтобы перебить.", None),
    ("На другой улице", "Рассказать дальше?", None),
    ("Он сказал «стоп».", "Сегодня две пары.", None),
])
def test_interrupt_words(utterance, reply, expected):
    assert clarification(utterance, reply) == expected


def test_recorder_follows_voice_turn_only(monkeypatch):
    speech = Mock()
    speech.is_speaking.return_value = False
    backend = Mock()
    monkeypatch.setitem(sys.modules, "sounddevice", backend)
    assert listen_during_reply("ответ", speech, Mock()) is None
    backend.InputStream.assert_not_called()


def test_recorded_clarification_stops_speech_and_closes_mic(monkeypatch):
    class FakeStream:
        active = True

        def __init__(self, callback, **settings):
            self.callback = callback

        def __enter__(self):
            for level in [0.25] * 9 + [0] * 9:
                samples = np.full((800, 1), level, dtype="float32")
                self.callback(samples, 800, None, None)
            return self

        def __exit__(self, *args):
            self.active = False

    stream = Mock(side_effect=FakeStream)
    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(InputStream=stream))
    speech = Mock()
    speech.is_speaking.return_value = True
    decode = Mock(return_value="Подожди, я про завтра.")
    recognizer = SimpleNamespace(interrupt_decoder=lambda: nullcontext(decode))
    assert listen_during_reply("Сегодня пары в девять", speech, recognizer) == "я про завтра"
    speech.interrupt.assert_called_once()
    decode.assert_called_once()
    assert decode.call_args.args[0].shape == (18 * 800,)


def test_failed_synthesis_does_not_open_microphone(monkeypatch):
    speech, backend = Mock(), Mock()
    speech.is_speaking.side_effect = [True, False]
    speech.is_playing.return_value = False
    monkeypatch.setitem(sys.modules, "sounddevice", backend)
    assert listen_during_reply("ответ", speech, Mock()) is None
    backend.InputStream.assert_not_called()


def test_interrupt_cancels_active_and_queued_speech_then_reuses_worker():
    started, finished = threading.Event(), threading.Event()
    spoken = []

    def play(text):
        spoken.append(text)
        if len(spoken) == 1:
            started.set()
            assert playback_cancelled.get().wait(3)
        else:
            finished.set()

    manager = TTSManager(SimpleNamespace(synthesize_and_play=play, shutdown=lambda: None))
    try:
        manager.enqueue("первый ответ")
        assert started.wait(2)
        manager.enqueue("остаток речи")
        manager.interrupt()
        manager.enqueue("уточнение")
        assert finished.wait(2)
        assert spoken == ["первый ответ", "уточнение"]
    finally:
        manager.stop()


def test_native_voice_is_stopped_on_its_own_thread():
    cancel = threading.Event()
    engine = PyTTSx3Engine()
    engine._engine = Mock()
    engine._engine.iterate.side_effect = cancel.set
    token = playback_cancelled.set(cancel)
    try:
        engine.synthesize_and_play("ответ")
    finally:
        playback_cancelled.reset(token)
    engine._engine.stop.assert_called_once()
    engine._engine.endLoop.assert_called_once()
    engine._engine.runAndWait.assert_not_called()


def test_xtts_aborts_only_its_output_stream(monkeypatch):
    cancel = threading.Event()
    output = Mock()
    output.write.side_effect = lambda _: cancel.set()
    backend = Mock()
    backend.OutputStream.return_value = nullcontext(output)
    monkeypatch.setitem(sys.modules, "sounddevice", backend)
    token = playback_cancelled.set(cancel)
    try:
        XTTSEngine._play_samples(np.zeros(16000, dtype="float32"), 16000)
    finally:
        playback_cancelled.reset(token)
    output.abort.assert_called_once()
    output.write.assert_called_once()


def test_desktop_forwards_correction_through_same_agent(monkeypatch):
    recognizer = Mock()
    recognizer.record_and_transcribe.return_value = "Когда пары?"
    monkeypatch.setitem(sys.modules, "stt", recognizer)
    import main

    agent = Mock()
    agent.run.side_effect = ["Сегодня одна пара", "Завтра две пары", "Да"]
    listener = Mock(side_effect=["я про завтра", ""])
    monkeypatch.setattr(main, "stt", recognizer)
    monkeypatch.setattr(main, "tts", Mock())
    monkeypatch.setattr(main, "Agent", lambda: agent)
    monkeypatch.setattr(main, "ensure_reminders_table", lambda: None)
    monkeypatch.setattr(main, "listen_during_reply", listener)
    monkeypatch.setattr("builtins.input", Mock(side_effect=["", "Спасибо", EOFError]))
    main.main()

    assert [call.args[0] for call in agent.run.call_args_list] == ["Когда пары?", "я про завтра", "Спасибо"]
    assert [call.args[0] for call in listener.call_args_list] == ["Сегодня одна пара", "Завтра две пары"]
    recognizer.record_and_transcribe.assert_called_once()
