"""Single local coordinator for an owner. The camera and command path outlive Telegram outages."""

import asyncio
import base64
import hashlib
import os
import secrets
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime
from functools import partial

from memory.models import MemoryType

from .actions import DesktopActions
from .commands import HELP, parse_media_request
from .engine import Engine
from .media_request import MEDIA_TYPES, media_label, playback_failure, valid_media
from .notices import SIGNIFICANT, Notices, summarize
from .presence import Presence
from .private_memory import AmbientMemory
from .remote import RemoteScheduler
from .return_readiness import room_return_hint
from .return_watch import LIMIT_SECONDS, entrances, selected_entrance, set_return_watch
from .sensors import Sensors, mac, wifi_config
from .switches import clear_stop, mark_stop
from .welcome import welcome_actions


def validate_profile(profile):
    if not isinstance(profile, dict):
        raise TypeError("Нужен профиль JSON.")
    for name in ("photos_enabled", "memory_enabled", "deadlines_enabled"):
        if name in profile and type(profile[name]) is not bool:
            raise ValueError(name)
    for field in ("cameras", "allowed_apps"):
        if not isinstance(profile.get(field, []), list):
            raise TypeError(field)
    if not 1 <= int(profile.get("retention_days", 7)) <= 30:
        raise ValueError("retention_days")
    sensors = profile.get("sensors", {})
    if not isinstance(sensors, dict):
        raise TypeError("sensors")
    wifi_config(sensors.get("wifi"))
    if sensors.get("bluetooth"):
        mac(sensors["bluetooth"])
    if sensors.get("bluetooth_transport") not in {None, "ble", "paired_classic"}:
        raise ValueError("bluetooth_transport")
    if any(
        type(sensors.get(k, False)) is not bool for k in ("windows_session", "door")
    ):
        raise ValueError("sensors")
    return profile


class Runtime:
    def __init__(
        self, home, store, owner, *, camera_factory=None, actions_factory=DesktopActions
    ):
        from .camera import CameraManager

        self.home, self.store, self.owner = home, store, str(owner)
        self.profile = validate_profile(store.get("profile", {}))
        for source in self.profile.get("cameras", []):
            key = source.get("rtsp_env")
            if key and (secret := store.get("rtsp:" + key)):
                os.environ[key] = secret
        self.privacy_file = home / "private" / "ambient" / "privacy.stop"
        self.legacy_guard = self.privacy_file.with_name("observation.active")
        self.legacy_guard.unlink(missing_ok=True)
        self.loop = asyncio.get_running_loop()
        self.pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="ambient-events"
        )
        self.epoch = secrets.randbits(128)
        self.toggle_lock = asyncio.Lock()
        self.start_lock = asyncio.Lock()
        self.camera_factory = camera_factory or CameraManager
        self.camera = None
        self.return_watch_deadline = None
        self.return_watch_ids = set()
        self.armed = False
        self.sensors = Sensors(self.profile.get("sensors", {}))
        self.desktop_state = None
        self.phone_readings = {}
        self.welcome_context = {}
        self.notice_session = False
        self.personal_allowed = False
        self.notices = Notices(store.clock)
        self.memory = AmbientMemory(store, int(self.profile.get("retention_days", 7)))
        self.actions = actions_factory(
            stop_observation=self.stop_from_rule,
            away_summary=self.summary,
            reminders=self.reminders,
            allowed_apps=self.profile.get("allowed_apps", []),
            greeting_context=lambda: self.welcome_context.copy(),
        )
        self.remote = RemoteScheduler.from_config(
            self.profile.get("debian"), retention_days=self.memory.days
        )
        self.engine = Engine(
            store, self.owner, execute=self.execute, remote=self.remote
        )
        self.engine.subscribe(self.on_event)
        self.notify_enabled = store.get("notify", True)
        self.photos_enabled = store.get(
            "photos", self.profile.get("photos_enabled", False)
        )
        self.configure_welcome()
        self._closed = False
        self.halt = asyncio.Event()
        self.pending_events = set()

    def configure_welcome(self):
        actions = welcome_actions(self.profile.get("welcome", {}))
        previous = self.store.get("welcome_rule", "")
        rule = next((r for r in self.engine.rules() if r["id"] == previous), None)
        if rule and rule["actions"] == actions:
            return
        if rule and rule["status"] in ("active", "paused"):
            self.engine.change(previous, "cancel")
        if actions:
            rule = self.engine.create(
                "Встреча владельца",
                "owner.entered_room",
                actions,
                conditions={"after_absence": True},
                repeat=True,
                expires_at=self.store.clock() + 365 * 86400,
            )
            self.store.set("welcome_rule", rule["id"])

    async def core(self, function, *args, **kwargs):
        return await self.loop.run_in_executor(
            self.pool, partial(function, *args, **kwargs)
        )

    def summary(self):
        since = self.store.get("away_at", 0)
        until = self.store.get("returned_at") or self.store.clock()
        if not since:
            since = self.store.get("observation_at", 0)
            until = self.store.get("observed_until") or self.store.clock()
        return summarize(self.store.events_between(since, until, 200), since)

    def reminders(self):
        path = self.home / "telegram" / "delivery.sqlite3"
        if not path.is_file():
            return []
        with closing(
            sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=1)
        ) as db:
            now = self.store.clock()
            return [
                r[0]
                for r in db.execute(
                    "SELECT title FROM timed_reminders WHERE due BETWEEN ? AND ? ORDER BY due LIMIT 3",
                    (now, now + 86400),
                )
            ]

    def execute(self, action, *, owner_requested=False):
        if (
            (
                not owner_requested
                and (
                    not self.personal_allowed
                    or self.privacy_file.with_name("observation.stop").exists()
                )
            )
            or self.privacy_file.exists()
            or self._closed
        ):
            return {"ok": False, "detail": "privacy_or_shutdown"}
        if action.get("type") != "stop_observation":
            from vision.windows_desktop import interactive_desktop_available

            # The session can lock between sensor polls or between two welcome actions.
            try:
                available = interactive_desktop_available()
            except OSError:
                available = False
            if not available:
                return {"ok": False, "detail": "desktop_unavailable"}
        return self.actions.execute(action)

    def play_now(self, args):
        action = args.get("action")
        channel, message = args.get("_channel"), args.get("_message_id")
        sent = args.get("_sent_at")
        if (
            not valid_media(action)
            or channel not in ("telegram", "desktop")
            or type(message) is not int
        ):
            raise ValueError("invalid_direct_play")
        if type(sent) is not int or not -5 <= self.store.clock() - sent < 60:
            return {"text": "Команда устарела. Напиши её ещё раз."}
        key = f"direct-media:{channel}:{message}"
        with self.store.db(write=True) as db:
            if not self.store.receipt(key, db):
                return {"text": "Эта команда уже была принята."}
        answer = self.execute(action, owner_requested=True)
        ok = answer.get("ok") is True
        self.store.finish_receipt(key, ok)
        if ok:
            return {"text": "Плеер воспроизводит «" + media_label(action) + "»."}
        return {"text": playback_failure(answer.get("detail"))}

    def stop_from_rule(self):
        asyncio.run_coroutine_threadsafe(
            self.stop(continue_welcome=True), self.loop
        ).result(timeout=15)
        return True

    def on_event(self, event):
        if event.type == "owner.left_home" or (
            event.type == "owner.left_room"
            and event.data.get("absence_scope") == "room"
        ):
            self.store.set("away_at", event.at)
            self.store.set("returned_at", None)
            self.notice_session = True
        elif event.type == "owner.arrived_home":
            self.store.set("returned_at", event.at)
            self.notice_session = False
            self.loop.call_soon_threadsafe(self.notices.clear)
        elif event.type == "owner.entered_room":
            started = self.store.get("away_at")
            self.welcome_context = {
                "scope": event.data.get("absence_scope"),
                "long_absence": started is not None and event.at - started >= 4 * 3600,
            }
            self.store.set("returned_at", event.at)
            self.notice_session = False
            self.loop.call_soon_threadsafe(self.notices.clear)
        if self.profile.get("memory_enabled"):
            self.memory.observe(event)
        if (
            self.armed
            and self.notify_enabled
            and self.notice_session
            and (
                event.type == "presence.entry_wait_ready"
                or event.data.get("confirmation_requested")
                or event.type in SIGNIFICANT
                and (
                    self.return_watch_deadline is None
                    or event.type == "camera.disconnected"
                )
            )
        ):
            self.loop.call_soon_threadsafe(self.queue_notice, event, self.epoch)

    def queue_notice(self, event, epoch):
        if (
            self.armed
            and self.notice_session
            and self.notify_enabled
            and self.epoch == epoch
            and not self.privacy_file.exists()
        ):
            self.notices.add(event)

    async def camera_event(self, kind, source, confidence, description, details):
        if len(self.pending_events) >= 64 and not kind.startswith("camera."):
            return
        epoch = self.epoch
        at = self.store.clock()

        def consume():
            if epoch != self.epoch or self.privacy_file.exists() or self.camera is None:
                return
            if kind == "presence.camera_occupancy":
                count = details.get("count")
                if type(count) is int and 0 <= count <= 2:
                    if count == 2:
                        self.engine.invalidate_camera(source)
                    self.engine.signal(
                        "room", count == 1 if count < 2 else None, at=at, source=source
                    )
                return
            if kind == "camera.disconnected":
                self.engine.invalidate_camera(source)
            self.engine.emit(kind, source, confidence, description, data=details, at=at)
            if (
                kind == "presence.entry_crossed"
                and details.get("person_detected") is True
                and details.get("confident_single_person") is True
                and details.get("direction") in {"in", "out"}
            ):
                self.engine.crossing(details["direction"], at=at, source=source)
            if kind == "presence.person_left" and details.get("room_clear") is True:
                self.engine.signal("room", False, at=at)

        # Camera readers must stay cancellable while an earlier event runs a speaker/browser action.
        future = self.loop.run_in_executor(self.pool, consume)
        self.pending_events.add(future)

        def finished(task):
            self.pending_events.discard(task)
            if not task.cancelled():
                task.exception()

        future.add_done_callback(finished)

    def reset_readings(self):
        self.engine.presence = Presence(self.store, self.owner)
        self.sensors = Sensors(self.profile.get("sensors", {}))
        self.desktop_state = None
        self.phone_readings.clear()

    async def start(
        self, sent_at=None, *, sensors_only=False, room_source=None, booking=False
    ):
        async with self.start_lock:
            return await self._start(
                sent_at,
                sensors_only=sensors_only,
                room_source=room_source,
                booking=booking,
            )

    async def _start(self, sent_at, *, sensors_only, room_source, booking):
        if sensors_only and not any(
            self.profile.get("sensors", {}).get(k)
            for k in ("wifi", "bluetooth", "door")
        ):
            return "Для режима без камеры сначала привяжи свой телефон или разрешённый датчик двери."
        if sensors_only and self.camera:
            await self.stop()
        if not self.armed:
            await self.core(self.reset_readings)
        async with self.toggle_lock:
            if booking and selected_entrance(self.profile) != room_source:
                return "Настройка автоматического ожидания изменилась."
            if self.privacy_file.exists():
                return "Включена приватность. Для нового сеанса сначала введи /ambient unlock."
            stop_marker = self.privacy_file.with_name("observation.stop")
            if (
                stop_marker.exists()
                if booking
                else not clear_stop(stop_marker, sent_at)
            ):
                return "Сохранена более свежая команда остановки. Для нового сеанса повтори включение."
            if self.armed:
                return "Наблюдение уже включено."
            if sensors_only or not self.profile.get("cameras"):
                if not any(self.profile.get("sensors", {}).values()):
                    return "Сначала настрой разрешённый источник в локальном профиле."
                self.epoch += 1
                self.armed = self.personal_allowed = self.notice_session = True
                self.store.set("observation_at", self.store.clock())
                self.store.set("observed_until", None)
                return "Включены настроенные датчики присутствия. Камеры выключены."
            capture_profile = {**self.profile, "photos_enabled": self.photos_enabled}
            if room_source is not None:
                capture_profile.update(cameras=[room_source], photos_enabled=False)
            manager = self.camera_factory(
                capture_profile,
                self.camera_event,
                on_local_stop=self.privacy,
            )
            self.epoch += 1
            self.camera = manager
            self.armed = True
            self.notice_session = True
            self.personal_allowed = True
            try:
                self.legacy_guard.touch(mode=0o600)
                if room_source is not None:
                    self.return_watch_deadline = self.loop.time() + LIMIT_SECONDS
                await manager.start()
                self.store.set("observation_at", self.store.clock())
                self.store.set("observed_until", None)
            except BaseException:
                self.camera = None
                self.return_watch_deadline = None
                self.return_watch_ids.clear()
                self.armed = False
                self.personal_allowed = False
                await manager.stop()
                self.legacy_guard.unlink(missing_ok=True)
                raise
            return (
                "Наблюдение включено. Состояние подключения камер появится в журнале."
            )

    async def stop(self, *, continue_welcome=False, expected_deadline=None):
        if cancel := getattr(self, "_calibration_cancel", None):
            cancel.set()
        async with self.toggle_lock:
            if (
                expected_deadline is not None
                and expected_deadline != self.return_watch_deadline
            ):
                return
            was_armed = self.armed
            self.armed = False
            self.return_watch_deadline = None
            self.return_watch_ids.clear()
            self.epoch += 1
            if not continue_welcome:
                self.personal_allowed = False
            self.notices.clear()
            manager, self.camera = self.camera, None
            if manager is not None:
                await manager.stop()
                self.engine.invalidate_camera(preserve_confirmed=continue_welcome)
            self.legacy_guard.unlink(missing_ok=True)
            if was_armed:
                self.store.set("observed_until", self.store.clock())

    async def privacy(self):
        try:
            mark_stop(self.privacy_file)
        finally:
            await self.stop()

    async def wait_for_booked_return(self, rule, args):
        source = selected_entrance(self.profile)
        if not source or not any(
            self.profile.get("sensors", {}).get(k) for k in ("wifi", "bluetooth")
        ):
            return ""
        sent = args.get("_sent_at")
        if (
            args.get("_channel") not in ("telegram", "desktop")
            or type(args.get("_message_id")) is not int
            or type(sent) is not int
            or not -5 <= self.store.clock() - sent < 60
            or sent < int(self.profile.get("return_watch_enabled_at", 0))
        ):
            return ""
        if (
            self.privacy_file.exists()
            or self.privacy_file.with_name("observation.stop").exists()
        ):
            return ""
        if not self.armed:
            try:
                from vision.windows_desktop import interactive_desktop_available

                if not interactive_desktop_available():
                    return "Сценарий сохранён. Для ожидания с FaceCam разблокируй Windows и повтори запрос."
                await self.start(sent, room_source=source, booking=True)
            except (ValueError, RuntimeError, OSError, TimeoutError):
                return "Сценарий сохранён. Запуск камеры не удался. Проверь её доступность."
        if not self.armed or self.camera is None:
            return ""
        if self.return_watch_deadline is not None:
            self.return_watch_ids.add(rule["id"])
            active = await self.core(self.engine.rules, active_only=True)
            if not any(r["id"] == rule["id"] for r in active):
                self.return_watch_ids.discard(rule["id"])
                if not self.return_watch_ids and self.return_watch_deadline is not None:
                    await self.stop(expected_deadline=self.return_watch_deadline)
                return "Этот сценарий больше не ожидает возвращения."
        # Preserve a physical baseline, departure or candidate already in progress.
        session = self.epoch

        def arm():
            if (
                session == self.epoch
                and self.armed
                and self.camera is not None
                and not self.privacy_file.exists()
                and not self.privacy_file.with_name("observation.stop").exists()
            ):
                self.engine.await_entry(source["id"])

        await self.core(arm)
        return ""

    async def handle(self, op, args):
        if op in {"return_watch on", "return_watch off"}:
            enabled = op.endswith(" on")
            async with self.toggle_lock:
                try:
                    self.profile = set_return_watch(self.store, enabled)
                except ValueError as exc:
                    return {"text": str(exc)}
            if not enabled and self.return_watch_deadline is not None:
                await self.stop(expected_deadline=self.return_watch_deadline)
            if not enabled:
                return {
                    "text": "Автоматическое включение камеры по новым запросам отключено."
                }
            source = selected_entrance(self.profile)
            name = source.get("device_name") or source["id"]
            return {
                "text": f"По новой команде о возвращении буду ждать у входа с камерой {name} до 30 минут."
            }
        if op == "play_now":
            return await self.core(self.play_now, args)
        if op == "reload_phone":
            fresh = self.store.get("profile", {}).get("sensors", {})
            current = self.profile.setdefault("sensors", {})
            for key in ("wifi", "bluetooth", "bluetooth_transport"):
                if key in fresh:
                    current[key] = fresh[key]
                else:
                    current.pop(key, None)
            self.sensors = Sensors(current.copy())
            self.phone_readings.clear()
            return {"reloaded": True, "text": "Настройки телефона обновлены."}
        if op in {"calibration_frame", "set_entry_gate"}:
            from . import calibrate_entry

            return await (
                calibrate_entry.capture(self, args)
                if op == "calibration_frame"
                else calibrate_entry.save(self, args)
            )
        if op == "shutdown":
            await self.stop()
            self.loop.call_later(0.2, self.halt.set)
            return {"text": "Служба завершает работу."}
        if op == "notice":
            notification = (
                self.notices.take()
                if self.armed
                and self.notify_enabled
                and not (self.store.root / "notify.stop").exists()
                and not self.privacy_file.exists()
                else None
            )
            if notification:
                text, event = notification
                image = (
                    self.camera.photo(event.source)
                    if self.photos_enabled
                    and self.camera
                    and not (self.store.root / "photos.stop").exists()
                    and event
                    and event.type.startswith("vision.")
                    else None
                )
                return {
                    "text": text,
                    "image": base64.b64encode(image).decode() if image else None,
                    "epoch": self.epoch,
                    "expires_at": min(
                        event.at + 90 if event else self.store.clock() + 30,
                        self.store.clock() + (10 if image else 30),
                    ),
                }
            return {}
        if op == "notice_valid":
            return {
                "valid": self.armed
                and self.notify_enabled
                and not (self.store.root / "notify.stop").exists()
                and self.epoch == args.get("epoch")
                and not self.privacy_file.exists()
                and not self.privacy_file.with_name("observation.stop").exists()
                and self.notice_session
                and self.store.clock()
                < args.get("expires_at", 0)
                <= self.store.clock() + 31
                and (
                    not args.get("photo")
                    or self.photos_enabled
                    and not (self.store.root / "photos.stop").exists()
                )
            }
        if op == "gate_status":
            return {"cameras": getattr(self.camera, "gate_diagnostics", {})}
        if op == "status":
            state = self.engine.presence.state
            labels = {True: "есть сигнал", False: "нет сигнала", None: "ожидание кадра"}
            cameras = ", ".join(
                f"{key} — {labels[value]}"
                for key, value in getattr(self.camera, "signals", {}).items()
            )
            sensor_cfg = self.profile.get("sensors", {})
            radio = []
            for key, label in (("wifi", "Wi-Fi"), ("bluetooth", "Bluetooth")):
                if sensor_cfg.get(key):
                    sample = self.phone_readings.get(key) if self.armed else None
                    value = (
                        sample[0]
                        if sample and self.store.clock() - sample[1] < 45
                        else None
                    )
                    radio.append(
                        label
                        + " — "
                        + {
                            True: "обнаружен",
                            False: "нет сигнала",
                            None: "нет свежих данных",
                        }[value]
                    )
            return {
                "text": f"Присутствие {state}. Наблюдение {'включено' if self.armed else 'выключено'}. "
                f"Приватность {'включена' if self.privacy_file.exists() else 'выключена'}. "
                f"Уведомления {'вкл.' if self.notify_enabled else 'выкл.'} Фото {'вкл.' if self.photos_enabled else 'выкл.'}"
                + (" Камеры: " + cameras + "." if cameras else "")
                + (" Телефон: " + ", ".join(radio) + "." if radio else "")
                + (
                    " Режим только датчиков."
                    if self.armed and self.camera is None
                    else ""
                )
                + (
                    " Режим отсутствия в комнате активен."
                    if self.armed and self.engine.presence.room_pending
                    else ""
                )
                + (" " + room_return_hint(self) if entrances(self.profile) else "")
            }
        if op in {"watch", "away", "sensors", "room_away", "prepare_room"}:
            if op == "prepare_room" and not any(
                c.get("entry_gate") for c in self.profile.get("cameras", [])
            ):
                return {"text": "Сначала отметь линию входа в окне калибровки."}
            choices = entrances(self.profile)
            selected = selected_entrance(self.profile) or (
                choices[0] if len(choices) == 1 else None
            )
            if op == "room_away" and not selected:
                return {
                    "text": "Для ожидания входа нужна выбранная откалиброванная камера. "
                    + room_return_hint(self)
                }
            if (
                op in {"prepare_room", "room_away"}
                and self.armed
                and self.camera is None
            ):
                await self.stop()
            text = await self.start(
                args.get("_sent_at"),
                sensors_only=op == "sensors",
                room_source=selected if op == "room_away" else None,
            )
            if op == "away" and not self.privacy_file.exists():
                await self.core(self.engine.signal, "manual", False)
            elif (
                op == "room_away"
                and self.armed
                and self.camera is not None
                and not self.privacy_file.exists()
                and not self.privacy_file.with_name("observation.stop").exists()
            ):
                await self.core(
                    self.engine.leave_room,
                    expected_camera=selected["id"],
                    phone_required=any(
                        self.profile.get("sensors", {}).get(k)
                        for k in ("wifi", "bluetooth")
                    ),
                )
                if self.return_watch_deadline is not None:
                    current = await self.core(self.engine.rules, active_only=True)
                    self.return_watch_ids.update(
                        r["id"]
                        for r in current
                        if r["conditions"].get("after_room_absence")
                    )
                text = (
                    ("Отметила твой выход из комнаты. Жду подтверждённого возвращения.")
                    + " "
                    + room_return_hint(self)
                )
            elif (
                op == "prepare_room" and self.camera and not self.privacy_file.exists()
            ):
                await self.core(self.engine.prepare_room)
                text = "Проверяю телефон и присутствие человека перед выходом. Состояние покажет /ambient status."
            await self.core(self.engine.emit, "ambient.mode_changed", "owner", 1, text)
        elif op in {"off", "privacy", "unlock"}:
            if op == "unlock":
                if not clear_stop(self.privacy_file, args.get("_sent_at")):
                    return {
                        "text": "Сохранена более свежая команда приватности. Для снятия повтори /ambient unlock."
                    }
                text = "Режим приватности снят. Для наблюдения напиши «Присматривай за комнатой»."
            elif op == "privacy":
                await self.privacy()
                text = "Приватность включена. Захват остановлен."
            else:
                mark_stop(self.privacy_file.with_name("observation.stop"))
                await self.stop()
                text = "Наблюдение выключено."
            await self.core(self.engine.emit, "ambient.mode_changed", "owner", 1, text)
        elif op in {"home", "room_here"}:
            if not self.armed or self.privacy_file.exists():
                return {
                    "text": "Личный сценарий ожидает включённого наблюдения и второго сигнала."
                }
            if op == "room_here":
                await self.core(self.engine.confirm_return, at=args.get("_sent_at"))
                if self.engine.presence.state != "IN_ROOM":
                    return {
                        "text": "Для подтверждения нужен свежий проход внутрь и сигнал телефона. После входа напиши «Я в комнате»."
                    }
            else:
                await self.core(
                    self.engine.signal, "manual", True, at=args.get("_sent_at")
                )
            text = (
                "Подтверждение принято. Присутствие " + self.engine.presence.state + "."
            )
        elif op == "door":
            if (
                not self.armed
                or not self.profile.get("sensors", {}).get("door")
                or type(args.get("open")) is not bool
            ):
                raise ValueError("door")
            await self.core(self.engine.signal, "door", args["open"])
            text = "Сигнал двери принят."
        elif op in {"photos on", "photos off", "notify on", "notify off"}:
            name, flag = op.split()
            enabled = flag == "on"
            marker = self.store.root / (name + ".stop")
            if enabled:
                if not clear_stop(marker, args.get("_sent_at")):
                    return {
                        "text": "Более свежая команда отключила настройку. Повтори включение при необходимости."
                    }
            else:
                mark_stop(marker)
            if name == "photos":
                self.photos_enabled = enabled
                if self.camera:
                    await self.stop()
                    text = "Захват остановлен. Команда «Присматривай за комнатой» применит настройку."
                else:
                    text = "Настройка действует только для камер с согласием на отправку фото."
            else:
                self.epoch += 1
                self.notify_enabled = enabled
                self.notices.clear()
                text = "Настройка уведомлений сохранена."
            self.store.set(name, enabled)
            if self.profile.get("memory_enabled"):
                await self.core(
                    self.memory.remember,
                    name,
                    f"{name} = {flag}",
                    MemoryType.PREFERENCE,
                )
        elif op == "summary":
            text = await self.core(self.summary)
        elif op in {"rules", "active", "pending"}:
            rules = list(
                reversed(await self.core(self.engine.rules, active_only=op == "active"))
            )
            if op == "pending":
                rules = [r for r in rules if r["status"] in {"paused", "active"}]
            page = max(1, int(args.get("page", 1)))
            offset = (page - 1) * 15
            text = (
                "\n".join(
                    f"{r['id']} · {r['status']} · {r['description']}"
                    for r in rules[offset : offset + 15]
                )
                or "Сценариев пока нет."
            )
            if len(rules) > offset + 15:
                text += f"\nСледующая страница: /ambient {op} {page + 1}"
        elif op == "show":
            rules = await self.core(self.engine.rules)
            rule = next((r for r in rules if r["id"] == args.get("id")), None)
            if not rule:
                return {"text": "Сценарий с таким ID не найден."}
            text = (
                f"{rule['id']} · {rule['status']}\n{rule['description']}\n"
                f"Условие — {rule['trigger']}. До {datetime.fromtimestamp(rule['expires_at']):%d.%m %H:%M}. "
                + ("С повторением." if rule["repeat"] else "Одно выполнение.")
            )
            for item in (rule.get("last_result") or {}).get("actions", []):
                if item.get("type") in MEDIA_TYPES and item.get("ok") is False:
                    text += "\n" + playback_failure(item.get("reason"))
            if rule["status"] == "active" and rule["conditions"].get(
                "after_room_absence"
            ):
                text += "\n" + room_return_hint(self)
        elif op == "create":
            action = args.get(
                "action", {"type": "play_youtube", "query": args.get("query")}
            )
            label = media_label(action)
            room = args.get("scope") == "room"
            actions = ([{"type": "stop_observation"}] if room else []) + [
                {"type": "greet"},
                action,
            ]
            requested_at = self.store.clock()
            rule = await self.core(
                self.engine.create,
                "Приветствие и " + label,
                "owner.entered_room",
                actions,
                conditions={"after_room_absence" if room else "after_absence": True},
                repeat=args.get("repeat") is True,
                expires_at=self.store.clock() + 30 * 86400,
                reuse_active=bool(room and selected_entrance(self.profile)),
            )
            error = await self.wait_for_booked_return(rule, args) if room else ""
            if (
                args.get("_channel") == "telegram"
                and type(args.get("_message_id")) is int
            ):
                await self.core(
                    self.engine.emit,
                    "ambient.rule_requested",
                    "telegram",
                    1,
                    "Владелец создал сценарий в личном чате.",
                    data={
                        "rule_id": rule["id"],
                        "message_id": args["_message_id"],
                        "return_id": self.engine.presence.return_id
                        if self.armed
                        else None,
                    },
                )
            prefix = (
                f"Сценарий {rule['id']} уже ожидает."
                if rule["created_at"] < requested_at
                else f"Создала сценарий {rule['id']} на 30 дней."
            )
            text = f"{prefix} После подтверждённого возвращения поздороваюсь и включу «{label}»."
            if room:
                text += "\n" + (error or room_return_hint(self))
        elif op == "create_typed":
            action = args["action"]
            if action.get("type") == "open_app" and action.get(
                "app"
            ) not in self.profile.get("allowed_apps", []):
                return {"text": "Приложение должно быть разрешено в локальном профиле."}
            if (
                args["trigger"] == "owner.left_home"
                and action.get("type") != "stop_observation"
            ):
                return {
                    "text": "Для личного действия нужно подтверждённое присутствие дома. Выбери другое условие."
                }
            rule = await self.core(
                self.engine.create,
                args["description"],
                args["trigger"],
                [action],
                repeat=args.get("repeat") is True,
            )
            text = f"Сохранила сценарий {rule['id']} на 30 дней. Условие — {rule['trigger']}."
        elif op in {"edit", "expires", "cancel", "resume", "pause"}:
            fields = {}
            operation = op
            if op == "edit":
                rule = next(
                    (
                        r
                        for r in await self.core(self.engine.rules)
                        if r["id"] == args["id"]
                    ),
                    None,
                )
                if rule is None or not any(
                    a["type"] in MEDIA_TYPES for a in rule["actions"]
                ):
                    return {"text": "У этого сценария нет действия воспроизведения."}
                replacement = parse_media_request(args["value"])
                if not valid_media(replacement):
                    return {
                        "text": "Укажи название, источник или ссылку, а для сериала — сезон и серию."
                    }
                label = media_label(replacement)
                fields = {
                    "description": (
                        "Приветствие и "
                        if any(a["type"] == "greet" for a in rule["actions"])
                        else ""
                    )
                    + label,
                    "actions": [
                        replacement if a["type"] in MEDIA_TYPES else a
                        for a in rule["actions"]
                    ],
                }
            if op == "expires":
                hours = int(args["value"])
                if not 1 <= hours <= 8760:
                    raise ValueError("hours")
                fields, operation = (
                    {"expires_at": self.store.clock() + hours * 3600},
                    "edit",
                )
            rule = await self.core(self.engine.change, args["id"], operation, **fields)
            if op in {"pause", "cancel"} and rule["id"] in self.return_watch_ids:
                self.return_watch_ids.discard(rule["id"])
                if not self.return_watch_ids and self.return_watch_deadline is not None:
                    await self.stop(expected_deadline=self.return_watch_deadline)
            text = f"Сценарий {rule['id']} · {rule['status']}. Изменение сохранено."
        elif op == "memory":
            rows = await self.core(self.memory.recent)
            text = (
                "\n".join(f"{r.memory_type.value} · {r.content}" for r in rows[:20])
                or "Личная память наблюдения пуста."
            )
        else:
            text = HELP
        return {"text": text}

    async def guard(self):
        stop = self.privacy_file.with_name("observation.stop")
        next_cleanup = 0
        while True:
            deadline = self.return_watch_deadline
            if deadline is not None and self.loop.time() >= deadline:
                await self.stop(expected_deadline=deadline)
            if self.armed and (self.privacy_file.exists() or stop.exists()):
                await self.stop()
            if os.name == "nt" and self.loop.time() >= next_cleanup:
                from .telegram import _sweep

                _sweep(self.store.root / "uploads", now=self.store.clock())
                next_cleanup = self.loop.time() + 3
            await asyncio.sleep(0.2)

    async def deadlines(self):
        from telegram_agata.lifeos import LifeOSClient

        answer = await asyncio.to_thread(LifeOSClient.from_env().read, "deadlines")
        if answer.get("status") != "success":
            return
        now = self.store.clock()
        for row in (answer.get("data") or {}).get("items", [])[:100]:
            try:
                due = datetime.fromisoformat(row["due_at"])
                if (
                    not due.tzinfo
                    or not now <= due.timestamp() <= now + 86400
                    or row.get("state") in {"done", "graded", "submitted", "completed"}
                ):
                    continue
                title = str(row.get("title") or "Задание")[:100]
                key = hashlib.sha256((title + due.isoformat()).encode()).hexdigest()[
                    :32
                ]
                await self.core(
                    self.engine.emit,
                    "lifeos.deadline_approaching",
                    "lifeos",
                    0.99,
                    "В ближайшие сутки срок задания «" + title + "».",
                    event_id=key,
                )
            except (KeyError, ValueError, TypeError):
                continue

    async def poll(self):
        next_sample = next_prune = next_lifeos = next_tick = 0
        while True:
            if self.armed and self.privacy_file.exists():
                await self.stop()
            now = self.store.clock()
            if now >= next_prune:
                await self.core(self.store.prune, self.memory.days)
                await self.core(self.memory.prune)
                next_prune = now + 3600
            if self.armed and now >= next_sample:
                epoch = self.epoch
                sensor = self.sensors
                available, values = await sensor.sample()
                if (
                    self.armed
                    and sensor is self.sensors
                    and epoch == self.epoch
                    and not self.privacy_file.exists()
                ):
                    if available is not None and available != self.desktop_state:
                        self.desktop_state = available
                        await self.core(
                            self.engine.emit,
                            "desktop.available" if available else "desktop.unavailable",
                            "windows",
                            1,
                            "Рабочий стол доступен."
                            if available
                            else "Рабочий стол заблокирован.",
                        )
                    for kind, value in values.items():
                        if epoch != self.epoch:
                            break
                        if kind in {"wifi", "bluetooth"}:
                            previous = self.phone_readings.get(kind)
                            self.phone_readings[kind] = (value, self.store.clock())
                            if previous is None or value is not previous[0]:
                                await self.core(
                                    self.engine.emit,
                                    "presence.phone_observed",
                                    kind,
                                    1,
                                    "Обновился сигнал авторизованного телефона.",
                                    data={"present": value},
                                )
                        await self.core(self.engine.signal, kind, value)
                next_sample = now + 12
            if (
                now >= next_lifeos
                and self.profile.get("deadlines_enabled")
                and not self.privacy_file.exists()
            ):
                await self.deadlines()
                next_lifeos = now + 900
            if now >= next_tick:
                await self.core(self.engine.tick)
                next_tick = now + (2 if self.armed else 30)
            await asyncio.sleep(1)

    async def close(self):
        self._closed = True
        await self.stop()
        await asyncio.to_thread(self.pool.shutdown, wait=True, cancel_futures=True)
