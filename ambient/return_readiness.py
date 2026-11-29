"""Describe the live prerequisites for an owner's pending room-return rule."""

import math
import time

from .return_watch import entrances, selected_entrance


def room_return_hint(runtime):
    """Read current state without arming capture or changing the rule or presence."""
    if runtime.privacy_file.exists():
        return (
            "Включена приватность. Для наблюдения сними её командой /ambient unlock. "
            "Если ты уже снаружи, затем напиши «Я вышел из комнаты»."
        )
    sources = {item["id"]: item for item in entrances(runtime.profile)}
    if not sources:
        return "Для ожидания входа нужна разрешённая камера с откалиброванной границей."
    if runtime.privacy_file.with_name("observation.stop").exists():
        return (
            "Действует команда остановки наблюдения. Когда захочешь снова ждать входа, "
            "напиши снаружи «Я вышел из комнаты»."
        )
    selected = runtime.profile.get("return_watch_camera")
    selected_source = selected_entrance(runtime.profile)
    if not runtime.armed:
        if selected and selected_source is None:
            return "Камера выключена. Выбранный для автоматического ожидания источник изменился. Проверь привязку камеры входа."
        text = (
            "Камера сейчас выключена. Если ты уже снаружи, напиши «Я вышел из комнаты»."
        )
        if (
            not selected
            and len(sources) == 1
            and any(
                runtime.profile.get("sensors", {}).get(r) for r in ("wifi", "bluetooth")
            )
        ):
            text += " Для автоматического ожидания по новым запросам есть /ambient return_watch on."
        return text
    if runtime.camera is None:
        return (
            "Сейчас работают только датчики. Для ожидания с камерой, когда будешь снаружи, "
            "напиши «Я вышел из комнаты»."
        )
    remaining = None
    if runtime.return_watch_deadline is not None:
        remaining = math.ceil((runtime.return_watch_deadline - time.monotonic()) / 60)
        if remaining <= 0:
            return "Срок этого сеанса ожидания закончился. Для нового напиши снаружи «Я вышел из комнаты»."
    presence = runtime.engine.presence
    bound = (presence.room_cycle or {}).get("camera") if presence.room_pending else None
    if not bound and presence.entry_wait:
        bound = presence.entry_wait.camera
    if bound and bound not in sources:
        return "Камера, с которой началось это ожидание, больше не настроена для входа."
    if not bound and selected and selected_source is None:
        return "Выбранная камера входа больше не настроена. Проверь её разрешение и калибровку."
    source = sources.get(bound) if bound else selected_source
    if source is None and len(sources) == 1:
        source = next(iter(sources.values()))
    if source is None:
        return "Для ожидания выбери откалиброванную камеру входа."
    camera = source.get("device_name") or source["id"]
    signal = getattr(runtime.camera, "signals", {}).get(source["id"])
    if signal is False:
        return (
            f"Камера {camera} потеряла сигнал. Проверь подключение и /ambient status."
        )
    if signal is None:
        text = f"Жду первый кадр с камеры {camera}."
    elif presence.awaiting_empty:
        text = f"Камера {camera} работает. Жду, пока проход освободится, затем буду ждать входа."
    elif presence.awaiting_room_confirmation:
        text = f"Камера {camera} увидела проход внутрь. Если это ты, сейчас напиши «Я в комнате»."
    elif presence.room_pending or presence.entry_wait_ready:
        text = (
            f"Камера {camera} работает. Жду прохода внутрь. "
            "Если телефон оставался на связи, после пересечения напиши «Я в комнате»."
        )
    else:
        text = (
            f"Камера {camera} работает. Для этого возвращения выход ещё не отмечен. "
            "Если ты уже снаружи, напиши «Я вышел из комнаты»."
        )
    if remaining is not None:
        text += f" До окончания этого сеанса около {remaining} мин."
    return text
