"""One cancellable offline inference process. Only the service constructs its arguments."""

import contextlib
import json
import os
import re
import sys


def phrases(text, limit=140):
    """Prefer punctuation/whitespace, preserving every non-whitespace character."""
    while len(text) > limit:
        prefix = text[:limit]
        boundaries = list(re.finditer(r"[.!?;。！？]\s+|\n+", prefix))
        if not boundaries:
            boundaries = list(re.finditer(r"\s+", prefix))
        end = boundaries[-1].end() if boundaries else limit
        if piece := text[:end].strip():
            yield piece
        text = text[end:]
    if text.strip():
        yield text.strip()


def transcribe(model_path, language, device):
    import numpy as np
    from faster_whisper import WhisperModel
    from file_stt import transcribe_speech

    samples = (
        np.frombuffer(sys.stdin.buffer.read(), dtype="<i2").astype("float32") / 32768
    )
    if device == "auto":
        from runtime_capabilities import resolve_stt_device

        device, compute = resolve_stt_device("auto")
    else:
        compute = "int8" if device == "cpu" else "float16"
    model = WhisperModel(
        model_path,
        device=device,
        compute_type=compute,
        cpu_threads=4,
        num_workers=1,
        local_files_only=True,
    )
    result = transcribe_speech(model, samples, language or None)
    result["device"] = device
    return result


def synthesize(model_dir, reference, language, destination, device):
    import soundfile as sf
    import torch
    from TTS.utils.synthesizer import Synthesizer
    from tts.xtts_engine import _validate_reference_audio

    if not _validate_reference_audio(reference)[0]:
        return {
            "status": "unavailable",
            "detail": "Проверь WAV-файл с референсом голоса.",
        }
    if device == "auto":
        from runtime_capabilities import resolve_tts_device

        device = resolve_tts_device("auto")
    torch.set_num_threads(4)
    synth = Synthesizer(model_dir=model_dir, use_cuda=(device == "cuda"))
    if language not in synth.tts_config.languages:
        return {
            "status": "unavailable",
            "detail": "Выбранная модель XTTS не поддерживает этот язык.",
        }
    text = sys.stdin.buffer.read().decode("utf-8")
    # Reuse conditioning for all pieces without persisting the speaker's embedding.
    model = synth.tts_model
    conditioning, speaker = model.get_conditioning_latents(audio_path=[reference])
    with sf.SoundFile(
        destination,
        "w",
        samplerate=synth.output_sample_rate,
        channels=1,
        format="WAV",
        subtype="PCM_16",
    ) as audio:
        for phrase in phrases(text):
            segment = model.inference(phrase, language, conditioning, speaker)
            audio.write(segment["wav"])
            audio.write([0.0] * (synth.output_sample_rate // 8))
            if audio.tell() > 900 * synth.output_sample_rate:
                return {
                    "status": "error",
                    "detail": "Ответ длиннее 15 минут. Сохранила полный текст ответа.",
                }
    return {"status": "success", "device": device}


def main():
    operation, *args = sys.argv[1:]
    # Some libraries print input and progress to stdout. Only our result uses the protocol.
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
        try:
            result = {"stt": transcribe, "xtts": synthesize}[operation](*args)
        except Exception:
            result = {
                "status": "error",
                "detail": "Локальная модель не смогла обработать запрос.",
            }
    print(json.dumps(result, ensure_ascii=True))


if __name__ == "__main__":
    main()
