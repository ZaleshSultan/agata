"""Headless Telegram media. Call only after the transport authenticated the sender."""

import asyncio
import base64
import functools
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import wave

import config


MAX_IMAGE_BYTES = 10 * 1024**2
MAX_AUDIO_BYTES = 20 * 1024**2
MAX_AUDIO_SECONDS = 300
LANGUAGES = {"ru", "en", "fr", "kk"}
_PROJECT = Path(__file__).resolve().parents[1]
_FORMATS = "wav,ogg,mp3,flac,aac,mov,mp4,m4a,3gp,3g2,mj2,matroska,webm"


def prepare_image(data: bytes) -> dict:
    """Decode a single still image; re-encode without file metadata."""
    if not 0 < len(data) <= MAX_IMAGE_BYTES:
        return {"status": "error", "detail": "Изображение пустое или превышает 10 МиБ."}
    try:
        from PIL import Image, ImageOps, UnidentifiedImageError
    except ImportError:
        return {
            "status": "unavailable",
            "detail": "Для обработки изображений нужен Pillow.",
        }
    try:
        with Image.open(io.BytesIO(data), formats=("PNG", "JPEG", "WEBP")) as source:
            if (
                source.width * source.height > 20_000_000
                or getattr(source, "n_frames", 1) != 1
            ):
                return {
                    "status": "error",
                    "detail": "Допускается один кадр до 20 мегапикселей.",
                }
            kind = "JPEG" if source.format == "JPEG" else "PNG"
            orient = ImageOps.exif_transpose(source)
            orient.thumbnail((3072, 3072))
            image = orient.convert(
                "RGBA"
                if "A" in orient.getbands() or "transparency" in orient.info
                else "RGB"
            )
            image.info.clear()
            output = io.BytesIO()
            image.save(output, format=kind, quality=92)
            if output.tell() > MAX_IMAGE_BYTES:
                return {
                    "status": "error",
                    "detail": "Проверенная копия изображения превышает 10 МиБ.",
                }
            mime = Image.MIME[kind]
            encoded = base64.b64encode(output.getvalue()).decode("ascii")
            return {
                "status": "success",
                "width": image.width,
                "height": image.height,
                "data_url": f"data:{mime};base64,{encoded}",
                "mime_type": mime,
            }
    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        SyntaxError,
        Image.DecompressionBombError,
    ):
        return {
            "status": "error",
            "detail": "Файл не читается как статическое изображение JPEG, PNG или WebP.",
        }


def _whisper_path():
    name = os.getenv("AGATA_STT_MODEL", "small")
    model = Path(name).expanduser()
    if not model.is_dir() and "/" not in name and "\\" not in name:
        try:
            from huggingface_hub import try_to_load_from_cache

            checkpoint = try_to_load_from_cache(
                "Systran/faster-whisper-" + name, "model.bin"
            )
        except (ImportError, ValueError):
            checkpoint = None
        if isinstance(checkpoint, str):
            model = Path(checkpoint).parent
        else:
            hf_home = Path(os.getenv("HF_HOME", Path.home() / ".cache" / "huggingface"))
            cache = Path(os.getenv("HF_HUB_CACHE", hf_home / "hub")) / (
                "models--Systran--faster-whisper-" + name
            )
            try:
                revision = (cache / "refs" / "main").read_text("ascii").strip()
                if len(revision) == 40 and all(
                    c in "0123456789abcdef" for c in revision
                ):
                    model = cache / "snapshots" / revision
            except (OSError, ValueError):
                pass
    if all(
        (model / f).is_file() for f in ("model.bin", "config.json", "tokenizer.json")
    ):
        return model.resolve()
    return None


def _reference():
    if custom := os.getenv("AGATA_VOICE_PATH"):
        return Path(custom).expanduser()
    source = Path(config.TTS_VOICE_PATH)
    if source.is_file():
        return source
    home = Path(os.getenv("AGATA_HOME", Path.home() / ".agata-telegram"))
    return home.expanduser() / "media-private" / "agata_reference.wav"


def _xtts_path():
    if folder := os.getenv("AGATA_XTTS_DIR"):
        return Path(folder).expanduser()
    if sys.platform == "win32":
        cache = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local"))
    else:
        cache = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share"))
    return Path(os.getenv("TTS_HOME", cache / "tts")) / config.TTS_XTTS_MODEL.replace(
        "/", "--"
    )


def _has(package):
    return importlib.util.find_spec(package) is not None


def _worker_python():
    if exe := os.getenv("AGATA_MEDIA_PYTHON"):
        return str(Path(exe).expanduser())
    home = Path(os.getenv("AGATA_HOME", Path.home() / ".agata-telegram")).expanduser()
    try:
        return (home / "media-private" / "python.txt").read_text(
            "utf-8-sig"
        ).strip() or sys.executable
    except OSError:
        return sys.executable


@functools.lru_cache(maxsize=4)
def _worker_modules(executable):
    packages = ("faster_whisper", "TTS")
    if executable == sys.executable:
        return {name: _has(name) for name in packages}
    try:
        probe = (
            "from importlib.util import find_spec; import json; "
            "print(json.dumps({n: find_spec(n) is not None for n in ('faster_whisper','TTS')}))"
        )
        result = subprocess.run(
            [executable, "-c", probe],
            timeout=5,
            check=True,
            cwd=_PROJECT,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        return json.loads(result.stdout)
    except (ValueError, OSError, subprocess.SubprocessError):
        return dict.fromkeys(packages, False)


async def _run(args, inputs=b"", env=None):
    proc = await asyncio.create_subprocess_exec(
        *map(str, args),
        cwd=_PROJECT,
        env=env,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        output, _ = await proc.communicate(inputs)
        if proc.returncode:
            raise RuntimeError("media process failed")
        return output
    finally:
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            await proc.communicate()


async def _infer(kind, args, payload):
    requested = os.getenv("AGATA_MEDIA_DEVICE", "auto").lower()
    if requested not in {"auto", "cpu", "cuda"}:
        return {"status": "unavailable", "detail": "Проверь AGATA_MEDIA_DEVICE."}
    devices = [requested] if requested == "cpu" else [requested, "cpu"]
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONUTF8="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
    )
    for device in devices:
        try:
            raw = await _run(
                [
                    _worker_python(),
                    "-m",
                    "telegram_agata.media_worker",
                    kind,
                    *args,
                    device,
                ],
                payload,
                env,
            )
            reply = json.loads(raw)
        except (OSError, RuntimeError, ValueError):
            reply = {
                "status": "error",
                "detail": "Локальный процесс обработки речи завершился с ошибкой.",
            }
        if reply["status"] != "error":
            break
    return reply


_SAPI = r"""
$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $reader = New-Object System.IO.StreamReader([Console]::OpenStandardInput(), [Text.Encoding]::UTF8)
    $speech = $reader.ReadToEnd()
    $voice = $s.GetInstalledVoices() | Where-Object {
        $_.Enabled -and $_.VoiceInfo.Culture.TwoLetterISOLanguageName -eq $env:AGATA_JOB_LANGUAGE -and
        (!$env:AGATA_SYSTEM_VOICE -or $_.VoiceInfo.Name -eq $env:AGATA_SYSTEM_VOICE)
    } | Select-Object -First 1
    if (!$voice) { exit 2 }
    $s.SelectVoice($voice.VoiceInfo.Name)
    $s.SetOutputToWaveFile($env:AGATA_JOB_FILE)
    $s.Speak($speech)
} finally { $s.Dispose() }
"""


class MediaService:
    def __init__(self):
        self._slot = asyncio.Lock()
        self._verified = set()
        self._cache = {}

    def _engine(self):
        default = (
            "xtts"
            if _reference().is_file()
            else ("sapi" if sys.platform == "win32" else "espeak")
        )
        return os.getenv("AGATA_TTS_ENGINE", default)

    def status(self):
        engine = self._engine()
        enc = bool(shutil.which("ffmpeg"))
        modules = _worker_modules(_worker_python())
        tts_ready = {
            "xtts": modules["TTS"]
            and _reference().is_file()
            and all(
                (_xtts_path() / name).is_file()
                for name in ("model.pth", "config.json", "vocab.json")
            ),
            "sapi": sys.platform == "win32" and bool(shutil.which("powershell.exe")),
            "espeak": bool(shutil.which("espeak-ng")),
        }.get(engine, False)
        choices = {
            "stt": (
                enc and modules["faster_whisper"] and bool(_whisper_path()),
                "faster-whisper",
            ),
            "tts": (enc and tts_ready, engine),
            "image": (_has("PIL"), "Pillow"),
        }
        return {
            name: {
                "implemented": True,
                "configured": available,
                "verified": name in self._verified,
                "backend": backend,
            }
            for name, (available, backend) in choices.items()
        }

    def clear_cache(self):
        self._cache.clear()

    def prepare_image(self, data: bytes):
        result = prepare_image(data)
        if result["status"] == "success":
            self._verified.add("image")
        return result

    async def transcribe(self, data: bytes, language: str | None = None) -> dict:
        if not 0 < len(data) <= MAX_AUDIO_BYTES:
            return {
                "status": "error",
                "detail": "Аудиофайл пустой или превышает 20 МиБ.",
            }
        language = language or os.getenv("AGATA_STT_LANGUAGE", "auto")
        if language not in LANGUAGES | {"auto"}:
            return {
                "status": "unavailable",
                "detail": "Выбери язык ru, kk, en, fr или auto.",
            }
        if not self.status()["stt"]["configured"]:
            return {
                "status": "unavailable",
                "detail": "Проверь ffmpeg, faster-whisper и локальные веса модели.",
            }
        async with self._slot:
            try:
                async with asyncio.timeout(180):
                    pcm = await _run(
                        [
                            "ffmpeg",
                            "-nostdin",
                            "-v",
                            "error",
                            "-xerror",
                            "-threads",
                            "2",
                            "-max_alloc",
                            "67108864",
                            "-protocol_whitelist",
                            "pipe",
                            "-format_whitelist",
                            _FORMATS,
                            "-i",
                            "pipe:0",
                            "-t",
                            str(MAX_AUDIO_SECONDS + 1),
                            "-map",
                            "0:a:0",
                            "-vn",
                            "-ac",
                            "1",
                            "-ar",
                            "16000",
                            "-c:a",
                            "pcm_s16le",
                            "-f",
                            "s16le",
                            "pipe:1",
                        ],
                        data,
                    )
                    if len(pcm) > MAX_AUDIO_SECONDS * 32000:
                        return {
                            "status": "error",
                            "detail": "Максимальная длительность записи — 5 минут.",
                        }
                    if len(pcm) < 6400 or not any(pcm):
                        return {
                            "status": "empty",
                            "detail": "Слишком короткая запись или тишина.",
                        }
                    result = await _infer(
                        "stt",
                        [_whisper_path(), "" if language == "auto" else language],
                        pcm,
                    )
                    if result["status"] in {"success", "partial"}:
                        self._verified.add("stt")
                    if result["status"] == "empty":
                        result.setdefault(
                            "detail", "Не удалось уверенно разобрать речь."
                        )
                    return result
            except TimeoutError:
                return {
                    "status": "error",
                    "detail": "Распознавание остановлено по лимиту времени.",
                }
            except (OSError, RuntimeError):
                return {
                    "status": "error",
                    "detail": "Аудиофайл повреждён или формат не поддерживается.",
                }

    async def synthesize(self, text: str, language: str = "ru") -> dict:
        if not text.strip():
            return {"status": "empty", "detail": "Нет текста для озвучивания."}
        if len(text) > 16000 or language not in LANGUAGES:
            return {
                "status": "unavailable",
                "detail": "Для озвучивания нужны текст до 16 000 знаков и язык ru, kk, en или fr.",
            }
        if not self.status()["tts"]["configured"]:
            return {
                "status": "unavailable",
                "detail": "Проверь локальный голос, его модель и ffmpeg.",
            }
        async with self._slot:
            try:
                async with asyncio.timeout(300):
                    return await self._voice(text, language, self._engine())
            except TimeoutError:
                return {
                    "status": "error",
                    "detail": "Озвучивание остановлено по лимиту времени.",
                }
            except (OSError, RuntimeError, ValueError, EOFError, wave.Error):
                return {
                    "status": "error",
                    "detail": "Не удалось получить голосовое сообщение для этого языка.",
                }

    async def _voice(self, text, language, engine):
        voice_id = os.getenv("AGATA_SYSTEM_VOICE", language)
        model_id = engine
        if engine == "xtts":
            voice_id = hashlib.sha256(_reference().read_bytes()).hexdigest()
            model = _xtts_path()
            model_id = (
                str(model),
                *(
                    (model / f).stat().st_mtime_ns
                    for f in ("model.pth", "config.json", "vocab.json")
                ),
            )
        cache_key = (text, voice_id, model_id, language)
        if cache_key in self._cache:
            return self._cache[cache_key].copy()
        with tempfile.TemporaryDirectory(prefix="agata-voice-") as temp:
            wav = Path(temp) / "answer.wav"
            data = text.encode("utf-8")
            device = "cpu"
            if engine == "xtts":
                result = await _infer(
                    "xtts", [_xtts_path(), _reference(), language, wav], data
                )
                if result["status"] != "success":
                    return result
                device = result["device"]
            elif engine == "sapi":
                env = dict(
                    os.environ, AGATA_JOB_LANGUAGE=language, AGATA_JOB_FILE=str(wav)
                )
                await _run(
                    [
                        "powershell.exe",
                        "-NoProfile",
                        "-NonInteractive",
                        "-EncodedCommand",
                        base64.b64encode(_SAPI.encode("utf-16le")).decode("ascii"),
                    ],
                    data,
                    env,
                )
            else:
                await _run(
                    ["espeak-ng", "-b", "1", "-v", voice_id, "-w", wav, "--stdin"], data
                )
            with wave.open(str(wav)) as speech:
                duration = speech.getnframes() / speech.getframerate()
            if not 0 < duration <= 900:
                return {
                    "status": "error",
                    "detail": "Голосовой ответ пуст или длиннее 15 минут.",
                }
            opus = await _run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-i",
                    wav,
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "48000",
                    "-c:a",
                    "libopus",
                    "-b:a",
                    "32k",
                    "-application",
                    "voip",
                    "-f",
                    "ogg",
                    "pipe:1",
                ]
            )
            if not opus.startswith(b"OggS") or b"OpusHead" not in opus[:128]:
                raise ValueError("invalid codec")
        reply = {
            "status": "success",
            "data": opus,
            "duration": math.ceil(duration),
            "backend": engine,
            "device": device,
        }
        self._verified.add("tts")
        if len(text) <= 160:
            if len(self._cache) >= 4:
                self._cache.pop(next(iter(self._cache)))
            self._cache[cache_key] = reply.copy()
        return reply
