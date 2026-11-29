"""Shared faster-whisper file inference. No input/output devices or command vocabulary."""


def transcribe_speech(model, audio, language=None):
    import config

    segments, info = model.transcribe(
        audio,
        task="transcribe",
        language=language,
        beam_size=5,
        temperature=0.0,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500, "speech_pad_ms": 200},
        condition_on_previous_text=False,
        no_speech_threshold=0.6,
        compression_ratio_threshold=2.4,
        log_prob_threshold=-1.0,
    )
    if language is None and (
        info.language not in {"ru", "kk", "en", "fr"}
        or info.language_probability < 0.45
    ):
        return {
            "status": "empty",
            "raw_text": "",
            "text": "",
            "language": info.language,
            "language_probability": info.language_probability,
            "detail": "Не удалось уверенно определить язык. Укажи язык записи или повтори фразу.",
        }
    parts = []
    rejected = 0
    for segment in segments:
        if not segment.text.strip():
            continue
        if (
            segment.no_speech_prob > config.WHISPER_MAX_NO_SPEECH_PROB
            or segment.avg_logprob < config.WHISPER_MIN_AVG_LOGPROB
            or segment.compression_ratio > 2.4
        ):
            rejected += 1
            continue
        parts.append(segment.text)
    raw = "".join(parts)
    return {
        "status": ("partial" if rejected else "success") if parts else "empty",
        "raw_text": raw,
        "text": " ".join(raw.split()),
        "language": info.language,
        "language_probability": info.language_probability,
        "rejected_segments": rejected,
    }
