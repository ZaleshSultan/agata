"""
Распознавание речи (Speech-to-Text).

Запись с микрофона через sounddevice, energy-based VAD по RMS,
распознавание через faster-whisper.

Побочные эффекты:
- доступ к микрофону;
- загрузка модели Whisper при первом вызове.
"""

import io
import logging
import tempfile
import time
import wave
from collections import deque
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import sounddevice as sd  # type: ignore[import-untyped]

import config
import tts
from stt_normalize import normalize_stt

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Whisper
# ─────────────────────────────────────────────────────────────────────────────

_model = None


def _get_model():
    """Загрузить модель faster-whisper при первом вызове."""
    global _model

    if _model is None:
        from faster_whisper import WhisperModel  # type: ignore[import-untyped]

        logger.info(
            "Загрузка модели whisper: size=%s, device=%s, compute=%s",
            config.WHISPER_MODEL_SIZE,
            config.WHISPER_DEVICE,
            config.WHISPER_COMPUTE_TYPE,
        )

        try:
            _model = WhisperModel(
                config.WHISPER_MODEL_SIZE,
                device=config.WHISPER_DEVICE,
                compute_type=config.WHISPER_COMPUTE_TYPE,
            )

        except Exception as exc:
            logger.warning(
                "Не удалось загрузить Whisper на %s: %s",
                config.WHISPER_DEVICE,
                exc,
            )

            logger.warning(
                "Переход на CPU: device=cpu, compute_type=int8"
            )

            _model = WhisperModel(
                config.WHISPER_MODEL_SIZE,
                device="cpu",
                compute_type="int8",
            )

    return _model


# ─────────────────────────────────────────────────────────────────────────────
# Audio recording / VAD
# ─────────────────────────────────────────────────────────────────────────────


def _record_audio() -> np.ndarray:
    """
    Записать речь с микрофона до обнаружения тишины.

    Используется energy-based VAD по RMS с многоуровневой защитой:
    - Ожидание завершения TTS + кулдаун;
    - Требование минимальной длительности звучащих кадров;
    - Сбор подробных метрик аудио для логов.
    """
    # ── Проверка TTS блокировки и кулдауна ─────────────────────────────────────
    if tts.is_speaking():
        logger.info("[STT] TTS воспроизводится — ожидаю завершения...")
        while tts.is_speaking():
            time.sleep(0.05)

    time_since_tts = time.time() - tts.get_last_tts_finish_time()
    if time_since_tts < config.TTS_COOLDOWN_SECONDS:
        cooldown_wait = config.TTS_COOLDOWN_SECONDS - time_since_tts
        logger.info("[STT] Ожидание кулдауна после TTS (%.2fс)...", cooldown_wait)
        time.sleep(cooldown_wait)

    sample_rate: int = config.SAMPLE_RATE
    block_duration: float = 0.05
    block_size: int = int(sample_rate * block_duration)

    silence_blocks: int = max(1, int(config.SILENCE_DURATION / block_duration))
    max_blocks: int = max(1, int(config.MAX_RECORD_SECONDS / block_duration))
    pre_roll_blocks: int = max(1, int(config.PRE_ROLL_SECONDS / block_duration))
    min_speech_blocks: int = max(1, int(config.MIN_SPEECH_SECONDS / block_duration))

    pre_roll: deque[np.ndarray] = deque(maxlen=pre_roll_blocks)
    frames: list[np.ndarray] = []

    has_speech = False
    speech_blocks = 0
    silent_count = 0
    voiced_blocks = 0
    max_rms = 0.0

    logger.info("[STT] recording started... (говорите)")

    def callback(indata: np.ndarray, frame_count: int, time_info, status) -> None:
        nonlocal has_speech, speech_blocks, silent_count, voiced_blocks, max_rms

        if status:
            logger.warning("[STT] Статус аудио: %s", status)

        block = indata.copy()
        rms = float(np.sqrt(np.mean(np.square(block))))
        max_rms = max(max_rms, rms)

        if rms >= config.SILENCE_THRESHOLD:
            voiced_blocks += 1

        if not has_speech:
            pre_roll.append(block)
            if rms >= config.SILENCE_THRESHOLD:
                speech_blocks += 1
                if speech_blocks >= min_speech_blocks:
                    has_speech = True
                    frames.extend(pre_roll)
                    pre_roll.clear()
                    frames.append(block)
                    silent_count = 0
            else:
                speech_blocks = max(0, speech_blocks - 1)
        else:
            frames.append(block)
            if rms >= config.SILENCE_THRESHOLD:
                silent_count = 0
            else:
                silent_count += 1

    try:
        with sd.InputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            blocksize=block_size,
            callback=callback,
        ):
            for _ in range(max_blocks):
                time.sleep(block_duration)
                if has_speech and silent_count >= silence_blocks:
                    logger.info("[STT] Тишина обнаружена — останавливаю запись")
                    break
    except Exception as exc:
        logger.error("[STT] Ошибка записи с микрофона: %s", exc)
        return np.array([], dtype=np.float32)

    total_duration = (len(frames) * block_size) / sample_rate if frames else 0.0
    voiced_duration = voiced_blocks * block_duration

    logger.info(
        "[STT] recording=%.2fs voiced=%.2fs max_rms=%.5f speech_detected=%s",
        total_duration,
        voiced_duration,
        max_rms,
        has_speech,
    )

    if not has_speech or voiced_duration < config.MIN_VOICED_AUDIO_SECONDS:
        logger.info("[STT] rejected: no_speech")
        return np.array([], dtype=np.float32)

    audio = np.concatenate(frames, axis=0).flatten()
    return audio


# ─────────────────────────────────────────────────────────────────────────────
# WAV conversion
# ─────────────────────────────────────────────────────────────────────────────


def _audio_to_wav_bytes(
    audio: np.ndarray,
    sample_rate: int,
) -> bytes:
    """
    Конвертировать numpy float32 [-1, 1] в WAV bytes.
    """

    # Ограничиваем диапазон перед преобразованием.
    audio = np.clip(
        audio,
        -1.0,
        1.0,
    )

    audio_int16 = (
        audio * 32767
    ).astype(np.int16)

    buffer = io.BytesIO()

    with wave.open(
        buffer,
        "wb",
    ) as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(
            audio_int16.tobytes()
        )

    return buffer.getvalue()


# ─────────────────────────────────────────────────────────────────────────────
# Record + transcribe
# ─────────────────────────────────────────────────────────────────────────────


def record_and_transcribe() -> str:
    """
    Записать речь с микрофона и распознать её.

    Returns:
        Распознанный текст или пустую строку.
    """

    audio = _record_audio()

    # Слишком короткая запись.
    if len(audio) < config.SAMPLE_RATE * 0.3:
        logger.info(
            "Слишком короткая запись — пропускаю"
        )
        return ""

    # Проверка на явно битую/нулевую запись —
    # порог сильно ниже блочного, т.к. это RMS по всему клипу с тишиной.
    audio_rms = float(np.sqrt(np.mean(np.square(audio))))
    if audio_rms < config.SILENCE_THRESHOLD * 0.25:
        logger.info("Аудио явно пустое (RMS=%.5f) — пропускаю", audio_rms)
        return ""

    # ─────────────────────────────────────────────────
    # Создаём временный WAV
    # ─────────────────────────────────────────────────

    wav_bytes = _audio_to_wav_bytes(
        audio,
        config.SAMPLE_RATE,
    )

    tmp_path: str | None = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=".wav",
            delete=False,
        ) as tmp:
            tmp.write(wav_bytes)
            tmp_path = tmp.name

        raw_text = transcribe_file(tmp_path)
        if not raw_text:
            return ""

        # ─────────────────────────────────────────────
        # Нормализация: raw STT → canonical text
        # ─────────────────────────────────────────────
        normalized = normalize_stt(raw_text)
        return normalized

    except Exception as exc:
        logger.error(
            "Ошибка STT: %s",
            exc,
        )
        return ""

    finally:
        if tmp_path is not None:
            Path(tmp_path).unlink(
                missing_ok=True
            )


# ─────────────────────────────────────────────────────────────────────────────
# File transcription
# ─────────────────────────────────────────────────────────────────────────────


def transcribe_file(path: str, language: str | None = None) -> str:
    """Recognize a file in its original language using the shared quality filter."""
    from file_stt import transcribe_speech

    return transcribe_speech(_get_model(), path, language)["text"]


@contextmanager
def interrupt_decoder():
    from voice_interrupt import decode_command

    yield lambda samples: decode_command(_get_model(), samples)
