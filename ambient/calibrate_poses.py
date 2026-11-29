"""Calibrate an enrolled camera in the owner's room using two guided, stationary poses."""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import math
import os
import subprocess
import sys
import time
import uuid

from .calibrate_entry import _fingerprint, _source, _stamp
from .camera_devices import physical_devices, resolve_device


def physical_target(source):
    if "rtsp_env" in source:
        return {"camera": source["id"]}
    if "device_uid" in source:
        device = resolve_device(source, physical_devices())
    else:
        matches = [d for d in physical_devices() if d["device"] == source.get("device")]
        if len(matches) != 1:
            raise ValueError("Выбери физическую камеру в обычной калибровке.")
        device = matches[0]
    return {
        "camera": source["id"],
        "device": device["device"],
        "device_uid": device["device_uid"],
        "allow_capture": True,
    }


def detect_pose(jpeg, detector, masks):
    import cv2
    import numpy as np
    from PIL import Image

    from .vision import mask_frame

    if not isinstance(jpeg, str) or len(jpeg) > 2_000_000:
        raise ValueError("Камера вернула неподходящий кадр.")
    raw = base64.b64decode(jpeg, validate=True)
    with Image.open(io.BytesIO(raw), formats=["JPEG"]) as header:
        w, h = header.size
    if not (1 <= w <= 640 and 1 <= h <= 480):
        raise ValueError("Недопустимый размер кадра.")
    frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Кадр недоступен.")
    mask_frame(frame, masks)
    people = [d for d in detector.detect(frame) if d.label == "person"]
    return (
        tuple(people[0].box)
        if len(people) == 1 and people[0].confidence >= 0.68
        else None
    )


def consistent(first, second):
    if first is None or second is None:
        return False
    overlap = max(0, min(first[2], second[2]) - max(first[0], second[0])) * max(
        0, min(first[3], second[3]) - max(first[1], second[1])
    )
    area1 = (first[2] - first[0]) * (first[3] - first[1])
    area2 = (second[2] - second[0]) * (second[3] - second[1])
    c1 = ((first[0] + first[2]) / 2, (first[1] + first[3]) / 2)
    c2 = ((second[0] + second[2]) / 2, (second[1] + second[3]) / 2)
    return (
        overlap > 0
        and overlap / (area1 + area2 - overlap) >= 0.65
        and math.dist(c1, c2) <= 0.045
    )


async def run_guided(
    target, request, detect, cue, guard, *, settle=4.0, sample_gap=0.4
):
    from .entry_gate import gate_from_poses

    request_id = None
    saved = False
    seen = set()

    async def pose(instruction):
        nonlocal request_id
        await cue(instruction)
        await asyncio.sleep(settle)
        previous = None
        for _ in range(5):
            guard()
            request_id = uuid.uuid4().hex
            reply = await request(
                "calibration_frame",
                {**target, "request_id": request_id, "_sent_at": time.time()},
            )
            guard()
            if reply.get("error"):
                raise ValueError(reply["error"])
            image = reply.pop("image", None)
            challenge = reply.get("challenge")
            if (
                not image
                or not isinstance(challenge, str)
                or len(challenge) != 32
                or challenge in seen
            ):
                raise ValueError("Служба не подтвердила получение свежего кадра.")
            seen.add(challenge)
            current = await asyncio.to_thread(detect, image)
            del image
            guard()
            if consistent(previous, current):
                return tuple((a + b) / 2 for a, b in zip(previous, current)), challenge
            previous = current
            await asyncio.sleep(sample_gap)
        raise ValueError(
            "Не удалось подтвердить одну неподвижную фигуру. Проверь освещение и положение камеры."
        )

    try:
        guard()
        door_box, _ = await pose(
            "Калибровка входа. Встань у дверного проёма с внешней стороны, "
            "оставаясь в кадре. Стой неподвижно до следующей подсказки."
        )
        room_box, challenge = await pose(
            "Положение у двери принято. Теперь пройди внутрь комнаты на несколько шагов. "
            "Остановись в кадре и стой до сигнала."
        )
        gate = gate_from_poses(door_box, room_box)
        guard()
        reply = await request(
            "set_entry_gate",
            {
                "camera": target["camera"],
                "challenge": challenge,
                "entry_gate": gate.value(),
            },
        )
        if reply.get("ok") is not True:
            raise ValueError(
                reply.get("error") or "Сохранение границы не подтверждено."
            )
        saved = True
        await cue("Готово. Граница входа сохранена. Калибровка завершена.")
        return gate
    finally:
        if request_id and not saved:
            try:
                await asyncio.wait_for(
                    request(
                        "calibration_frame", {"request_id": request_id, "cancel": True}
                    ),
                    3,
                )
            except (TimeoutError, OSError, ValueError, EOFError):
                pass


async def run(camera):
    import cv2

    from telegram_agata.settings import load_settings
    from telegram_agata.state import home

    from .actions import speak_local
    from .camera import validate_source
    from .camera_worker import desktop_available
    from .ipc import call, directory, owner_id
    from .store import Store
    from .vision import MobileNetSSD

    load_settings()
    root, owner = home(), owner_id()
    folder = directory(root, owner)
    store = Store(folder)
    profile = store.get("profile", {})
    source = _source(profile, camera)
    if not source or source.get("consent") is not True:
        raise ValueError("Выбери разрешённую камеру в профиле владельца.")
    key = source.get("rtsp_env")
    if key and (url := store.get("rtsp:" + key)):
        os.environ[key] = url
    validate_source(source)
    stop = folder.parent / "observation.stop"
    initial_stop, fingerprint = _stamp(stop), _fingerprint(source)

    def guard():
        if (
            (folder.parent / "privacy.stop").exists()
            or _stamp(stop) != initial_stop
            or not desktop_available()
        ):
            raise ValueError(
                "Калибровка остановлена владельцем или заблокирован рабочий стол."
            )
        current = _source(store.get("profile", {}), camera)
        if current is None or _fingerprint(current) != fingerprint:
            raise ValueError("Настройки камеры изменились. Запусти калибровку заново.")

    guard()
    target = physical_target(source)
    cv2.setNumThreads(int(profile.get("vision", {}).get("cpu_threads", 2)))
    detector = MobileNetSSD(profile.get("vision", {}).get("detector_dir"))

    async def request(op, params):
        return await call(root, owner, op, params)

    async def cue(text):
        print(text, flush=True)
        await asyncio.to_thread(speak_local, text)

    async with asyncio.timeout(145):
        await run_guided(
            target,
            request,
            lambda image: detect_pose(image, detector, source.get("masks", [])),
            cue,
            guard,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Локальная голосовая калибровка входа по двум позам."
    )
    parser.add_argument(
        "--camera", default="room", help="ID разрешённой камеры из профиля"
    )
    args = parser.parse_args()
    try:
        asyncio.run(run(args.camera))
    except KeyboardInterrupt:
        raise SystemExit("Калибровка остановлена.") from None
    except ValueError as error:
        raise SystemExit(str(error)) from None
    except (OSError, TimeoutError, EOFError, RuntimeError, subprocess.SubprocessError):
        sys.exit(
            "Не удалось завершить калибровку. Проверь службу, доступ к камере и голос Windows."
        )
