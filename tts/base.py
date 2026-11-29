"""
Абстрактный интерфейс TTS-движка.

Все движки (pyttsx3, XTTS, будущие) реализуют BaseTTSEngine.
TTSManager вызывает synthesize_and_play() из воркер-потока.
"""

from abc import ABC, abstractmethod
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Event


# The worker binds this to the queued turn. Nested fallback engines inherit it.
playback_cancelled: ContextVar[Event | None] = ContextVar("playback_cancelled", default=None)
playback_active: ContextVar[Event | None] = ContextVar("playback_active", default=None)


@contextmanager
def audible_output():
    """Mark the playback phase after the voice model and audio are ready."""
    active = playback_active.get()
    if active is not None:
        active.set()
    try:
        yield
    finally:
        if active is not None:
            active.clear()


class BaseTTSEngine(ABC):
    """Абстрактный интерфейс TTS-движка.

    Для добавления нового движка достаточно реализовать этот интерфейс.
    """

    @abstractmethod
    def synthesize_and_play(self, text: str) -> None:
        """Синтезировать и воспроизвести текст. Блокирует до окончания."""

    def shutdown(self) -> None:
        """Освободить ресурсы движка (опционально)."""
