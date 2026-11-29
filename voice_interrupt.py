"""Listen for explicit interruptions only during a requested desktop voice reply."""

import logging
import re
import threading
import time
from collections import deque

logger = logging.getLogger(__name__)
_COMMAND = re.compile(r"\b(?:(?:агата|агаточка)[\s,!.—-]+)?(?:стоп|подожди|погоди)\b", re.I)
_BLOCK_SECONDS = 0.05
_SAMPLE_RATE = 16000  # faster-whisper expects 16 kHz for in-memory waveforms.


def _words(text):
    return " ".join(re.findall(r"\w+", text.casefold().replace("ё", "е")))


def clarification(transcript, reply):
    """None = unrelated sound/echo; empty = stop; otherwise a regular follow-up turn."""
    match = _COMMAND.search(transcript)
    if match is None:
        return None
    spoken = " " + _words(reply) + " "
    prefix = _words(transcript[:match.start()])
    if prefix and f" {prefix} " not in spoken:
        return None
    # The speaker can feed the assistant's own words back to the microphone.
    # Reject even a partial cue quoted in the answer.
    heard = _words(transcript[match.start():])
    if f" {heard} " in spoken:
        return None
    return transcript[match.end():].strip(" \t\n,;:.!?—–-«»\"")


def decode_command(model, samples):
    """Small Russian-only pass. An explicit command is required after decoding."""
    segments, _ = model.transcribe(
        samples, language="ru", beam_size=1, temperature=0.0, vad_filter=False,
        condition_on_previous_text=False, no_speech_threshold=0.5,
    )
    return " ".join(
        segment.text.strip() for segment in segments
        if segment.no_speech_prob < 0.5 and segment.avg_logprob >= -1.0
    ).strip()


def listen_during_reply(reply, speech, recognizer):
    """Release the microphone on natural completion, a stop, or any audio failure."""
    # Model warm-up and synthesis may take longer than the spoken answer.
    # Keep the microphone closed until the worker enters actual playback.
    while speech.is_speaking():
        if speech.is_playing():
            break
        time.sleep(0.02)
    else:
        return None
    import numpy as np
    import sounddevice as sd
    import config

    frames = deque(maxlen=180)
    lock = threading.Lock()
    finishing = threading.Event()
    count = last_voice = 0

    def capture(data, size, timing, status):
        nonlocal count, last_voice
        if not finishing.is_set() and not speech.is_speaking():
            raise sd.CallbackStop
        if not finishing.is_set() and not speech.is_playing():
            return
        block = data[:, 0].copy()
        voiced = np.sqrt(np.mean(block * block)) >= config.SILENCE_THRESHOLD
        with lock:
            count += 1
            if voiced:
                last_voice = count
            frames.append((count, block))

    def snapshot(after):
        with lock:
            return count, last_voice, [b for n, b in frames if n > after]

    try:
        with sd.InputStream(samplerate=_SAMPLE_RATE, channels=1, dtype="float32",
                            blocksize=int(_SAMPLE_RATE * _BLOCK_SECONDS), callback=capture) as stream:
            decoded = seen_voice = 0
            with recognizer.interrupt_decoder() as decode:
                while True:
                    # Sliding windows catch speech over loudspeaker output too.
                    start = max(0, decoded - 18)
                    end, voiced, blocks = snapshot(start)
                    active = speech.is_speaking() and stream.active
                    silence = end - voiced >= 7
                    if voiced > seen_voice and (silence or end - decoded >= 36 or not active):
                        heard = decode(np.concatenate(blocks))
                        decoded, seen_voice = end, voiced
                        followup = clarification(heard, reply)
                        if followup is not None:
                            finishing.set()
                            speech.interrupt()
                            # A window may end between “подожди” and the correction.
                            # Keep the same utterance until a short silence (max 4 s).
                            if not silence and stream.active:
                                deadline = time.monotonic() + 4
                                while stream.active and time.monotonic() < deadline:
                                    with lock:
                                        if count - last_voice >= 9:
                                            break
                                    time.sleep(_BLOCK_SECONDS)
                                _, latest_voice, tail = snapshot(end)
                                if latest_voice > end and tail:
                                    full = decode(np.concatenate([*blocks, *tail]))
                                    complete = clarification(full, reply)
                                    if complete is not None:
                                        followup = complete
                            return followup
                    if not active:
                        return None
                    time.sleep(_BLOCK_SECONDS)
    except Exception as exc:
        logger.warning("Распознавание прерываний недоступно (%s)", type(exc).__name__)
        return None
