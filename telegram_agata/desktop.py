"""One-shot photos requested directly from the owner's PC."""

import asyncio
import os
import re
import time
from pathlib import Path
from uuid import uuid4

from vision import camera
from vision.screen import ScreenCaptureError, capture_desktop_photo

_REQUEST = re.compile(
    r"(?:(?:агата|агаточка)[ ,]+)?(?:пожалуйста[ ,]+)?"
    r"(?:(?:можешь|можно) )?"
    r"(?:(?:сделай|сделать)(?: мне)? (?:скриншот|скрин)"
    r"|(?:покажи|показать|выведи|вывести|пришли|прислать|отправь|отправить|сделай|сделать|скинь)"
    r"(?: мне)? (?:(?:скриншот|скрин|снимок|фото|изображение) (?:моего |текущего )?(?:рабочего стола|экрана)"
    r"|(?:мой |текущий )?(?:рабочий стол|экран)))"
    r"(?: и (?:пришли|прислать|отправь|отправить|покажи|показать|выведи|вывести)(?: его)?(?: мне| сюда)?)?"
    r"(?:[, ]+пожалуйста)?"
)

_CAMERA = r"(?:веб[ -]?)?камер"
_CAMERA_REQUEST = re.compile(
    r"(?:(?:агата|агаточка)[ ,]+)?(?:пожалуйста[ ,]+)?(?:(?:можешь|можно) )?"
    r"(?:(?:сделай|сделать|пришли|прислать|покажи|показать|выведи|вывести|отправь|отправить|скинь)"
    r"(?: мне)? (?:(?:одно|один|одну) )?(?:фото|фотку|фотографию|снимок|кадр|изображение) "
    rf"(?:(?:со всех|с обеих) (?:моих |подключенных )?(?:{_CAMERA}|вебок)"
    rf"|(?:с |из )?(?:моей )?{_CAMERA}ы|(?:через |на )(?:мою )?{_CAMERA}у|{_CAMERA}ой|с вебки|на вебку)"
    rf"|(?:сфоткай|сфотографируй)(?: меня)? (?:на (?:{_CAMERA}у|вебку)|с (?:{_CAMERA}ы|вебки))"
    rf"|покажи,? что (?:сейчас )?видит (?:моя )?{_CAMERA}а)"
    r"(?: и (?:пришли|прислать|покажи|показать|отправь|отправить)(?: его)?(?: мне| сюда)?)?"
    r"(?:[, ]+пожалуйста)?"
)


def desktop_requested(text):
    plain = " ".join(text.casefold().split()).rstrip(" .!?")
    if plain in ("/desktop", "/screenshot"):
        return True
    return len(plain) <= 140 and _REQUEST.fullmatch(plain) is not None


def camera_requested(text):
    plain = " ".join(text.casefold().replace("ё", "е").split()).rstrip(" .!?")
    return plain in ("/camera", "/webcam") or (
        len(plain) <= 160 and _CAMERA_REQUEST.fullmatch(plain) is not None
    )


_LOOK = r"(?:посмотри|посмотреть|глянь|взгляни|взглянуть|проверь|опиши|описать|расскажи|скажи)(?: мне)?"
_ROOM_VIEW = re.compile(
    rf"(?:(?:{_LOOK}|чекни) )?что (?:сейчас )?"
    r"(?:(?:происходит|видно) )?(?:у меня (?:происходит )?в комнате|в моей комнате)(?: сейчас)?"
)
_CAMERA_ROUTE = (
    rf"(?:(?:через|в|на) (?:мою )?(?:вебку|{_CAMERA}у)"
    rf"|(?:с|из) (?:моей )?(?:вебки|{_CAMERA}ы)"
    rf"|по (?:моей )?(?:вебке|{_CAMERA}е))"
)
_WHERE = r"(?:у меня|сейчас|там|тут|в кадре|вокруг меня|дома|в (?:моей )?комнате|на (?:моем )?столе)"
_SCENE = (
    rf"(?:что (?:(?:ты )?видишь|видно|происходит|творится)(?: {_WHERE}){{0,3}}"
    rf"|что (?:{_WHERE} ){{1,3}}(?:видно|происходит|творится)(?: {_WHERE}){{0,2}}"
    rf"|что (?:{_WHERE})(?: {_WHERE}){{0,2}}"
    r"|(?:мою )?комнату|(?:обстановку|картинку)(?: в (?:моей )?комнате)?)"
)
_SCREEN_AT = r"на (?:(?:моем|текущем) )?(?:экране|мониторе|рабочем столе)"
_SCREEN = r"(?:(?:мой|текущий) )?(?:экран|монитор|рабочий стол)"
_SCREEN_QUESTION = (
    rf"(?:что (?:(?:сейчас|у меня|ты видишь|открыто|видно|показано|изображено|происходит) ){{0,3}}"
    rf"{_SCREEN_AT}(?: (?:сейчас|открыто|видно|показано|изображено|происходит)){{0,2}}"
    rf"|как выглядит {_SCREEN})"
)
_DESCRIBE_TAIL = re.compile(
    r"(.+?) (?:и |а потом |а затем )?(?:скажи|сказать|расскажи|рассказать|опиши|описать|объясни|объяснить)(?: мне)?"
    r"(?: (?:что (?:ты )?видишь(?: на нем| на нем сейчас| в кадре)?|что (?:там|на нем|в кадре)"
    r"(?: видно| происходит| открыто| изображено)?|увиденное|изображение|снимок|обстановку|ее|его))?"
)


def owner_visual_intent(text: str) -> tuple[str, bool] | None:
    """Recognize one current owner view. True requests a description of the frame."""
    if (
        not isinstance(text, str)
        or len(text) > 240
        or any(char in text for char in "\r\n")
    ):
        return None
    plain = " ".join(
        text.casefold().replace("ё", "е").replace(",", " ").split()
    ).rstrip(" .!?")
    plain = re.sub(
        r"^(?:(?:агата|агаточка) )?(?:пожалуйста )?(?:(?:можешь|можно) )?", "", plain
    )
    plain = plain.removesuffix(" пожалуйста")
    if plain in {"сделай фото", "сделай фотографию", "сфотографируй меня", "take a photo", "фотоға түсір"}:
        return "camera", False
    if plain in {"look through my webcam", "вебкамерадан қара"}:
        return "camera", True
    if plain in {"посмотри какая ошибка у меня появилась", "what is on my screen", "what's on my screen",
                 "экранымда не бар"}:
        return "desktop", True
    plain = re.sub(r" ((?:еще|ещё) раз|снова)$", "", plain)
    if _ROOM_VIEW.fullmatch(plain):
        return "camera", True
    if plain.startswith("/"):
        if plain in {"/camera", "/webcam"}:
            return "camera", False
        if plain in {"/desktop", "/screenshot"}:
            return "desktop", False
        return None

    tail = _DESCRIBE_TAIL.fullmatch(plain)
    request = tail[1] if tail else plain
    if (
        desktop_requested(request)
        or re.fullmatch(
            r"(?:пришли|прислать|отправь|отправить|скинь)(?: мне)? (?:скриншот|скрин)(?: сюда)?",
            request,
        )
        or re.fullmatch(rf"покажи(?: мне)? {_SCREEN_QUESTION}", request)
    ):
        return "desktop", bool(tail)
    if camera_requested(request) or re.fullmatch(
        rf"(?:(?:пришли|скинь|покажи)(?: мне)? (?:кадр|фото|снимок)(?: (?:моей )?комнаты)?"
        rf"|(?:сфоткай|сфотографируй) (?:мою )?комнату) {_CAMERA_ROUTE}",
        request,
    ):
        return "camera", bool(tail)
    if re.fullmatch(
        rf"(?:(?:{_LOOK} )?{_SCREEN_QUESTION}|{_LOOK} (?:на )?{_SCREEN})", request
    ):
        return "desktop", True
    if (tail and re.fullmatch(_CAMERA_ROUTE, request)) or re.fullmatch(
        rf"(?:{_CAMERA_ROUTE} {_LOOK}(?: {_SCENE})?"
        rf"|{_LOOK} {_CAMERA_ROUTE}(?: (?:и (?:скажи|расскажи|опиши|сказать|рассказать|описать) )?{_SCENE})?"
        rf"|(?:{_LOOK} )?{_SCENE} {_CAMERA_ROUTE}"
        rf"|(?:{_LOOK} )?что (?:сейчас )?(?:видит|показывает) (?:моя )?{_CAMERA}а)",
        request,
    ):
        return "camera", True
    if re.fullmatch(
        rf"(?:покажи(?: мне)? (?:{_CAMERA_ROUTE} {_SCENE}|{_SCENE} {_CAMERA_ROUTE})"
        rf"|{_CAMERA_ROUTE} покажи(?: мне)? {_SCENE})",
        request,
    ):
        return "camera", bool(tail)
    return None


async def desktop_reply(root: Path):
    try:
        photo = await asyncio.to_thread(capture_desktop_photo)
    except ScreenCaptureError as exc:
        return {"text": str(exc)}
    return _stage_photo(root, photo, "screenshots", "photo_path")


async def camera_reply(root: Path, sent_at):
    # Telegram may replay an old DM after a laptop wakes or a worker reconnects.
    if type(sent_at) is not int or not -60 <= time.time() - sent_at < 600:
        return {"text": "Для свежего фото с веб-камеры пришли /camera ещё раз."}
    try:
        photo = await camera.capture_camera_photo()
    except camera.CameraCaptureError as exc:
        return {"text": str(exc)}
    return _stage_photo(root, photo, "camera", "camera_photo_path")


def _stage_photo(root: Path, photo: bytes, subdirectory: str, result_key: str):
    try:
        folder = root.resolve() / "private" / subdirectory
        if folder.resolve() != folder:
            raise OSError("Photo directory was redirected")
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = folder / f"{uuid4().hex}.jpg"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
        fd = os.open(path, flags, 0o600)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(photo)
        except OSError:
            path.unlink(missing_ok=True)
            raise
    except OSError:
        return {"text": "Не смогла сохранить снимок для отправки."}
    return {result_key: str(path)}
