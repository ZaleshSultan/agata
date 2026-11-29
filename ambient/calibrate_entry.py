"""Local three-click doorway calibration. Only geometry is saved in the owner's profile."""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import io
import json
import queue
import secrets
import subprocess
import sys
import threading
import time
import uuid

from .camera import CameraFrames, IndicatorClosed, validate_source
from .camera_devices import physical_devices, resolve_device
from .entry_gate import EntryGate


def _source(profile, camera):
    return next((s for s in profile.get("cameras", []) if s["id"] == camera), None)


def _fingerprint(source):
    return hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()


def _stamp(path):
    try:
        return path.stat().st_mtime_ns
    except FileNotFoundError:
        return 0


def select_source(profile, configured, args, inventory):
    if "device_uid" not in args:
        return dict(configured)
    device = resolve_device(args, inventory)
    if args.get("allow_capture") is not True or device["device"] != args.get("device"):
        raise ValueError(
            "Подтверди выбранную камеру. Если список изменился, открой калибровку заново."
        )
    if any(
        s["id"] != configured["id"]
        and (
            s.get("device_uid") == device["device_uid"]
            or "device_uid" not in s
            and s.get("device") == device["device"]
        )
        for s in profile.get("cameras", [])
    ):
        raise ValueError("Эта камера уже настроена под другим ID. Выбери её профиль.")
    same = (
        configured.get("device_uid") == device["device_uid"]
        if "device_uid" in configured
        else configured.get("device") == device["device"]
    )
    if not same and configured.get("masks"):
        raise ValueError(
            "Для другой камеры сначала настрой её разрешённую зону и приватные маски."
        )
    source = (
        dict(configured)
        if same
        else {
            "id": configured["id"],
            "zone": configured["zone"],
            "consent": True,
            "masks": [],
            "photo_consent": False,
        }
    )
    source.update(
        device=device["device"],
        device_uid=device["device_uid"],
        device_name=device["name"],
    )
    return source


async def capture(runtime, args, *, feed_factory=CameraFrames):
    request_id = args.get("request_id")
    if not isinstance(request_id, str) or len(request_id) != 32:
        return {"error": "Неверный запрос калибровки."}
    if args.get("cancel") is True:
        if request_id == getattr(runtime, "_calibration_request", None):
            runtime._calibration_cancel.set()
        return {"ok": True}
    if runtime.toggle_lock.locked():
        return {"error": "Камера меняет режим. Попробуй ещё раз."}
    stop = runtime.privacy_file.with_name("observation.stop")
    stopped_at = _stamp(stop)
    sent_at = args.get("_sent_at")
    if (
        not isinstance(sent_at, (int, float))
        or not -1 <= time.time() - sent_at < 30
        or sent_at <= stopped_at / 1e9
    ):
        return {
            "error": "Запрос устарел или поступила команда остановки. Сними новый кадр."
        }
    async with runtime.toggle_lock:
        if (
            runtime.armed
            or runtime.legacy_guard.exists()
            or runtime.privacy_file.exists()
        ):
            return {
                "error": "Калибровка доступна при выключенном наблюдении и снятом режиме приватности."
            }
        configured = _source(runtime.profile, args.get("camera"))
        if configured is None:
            return {"error": "Указанная камера отсутствует в профиле."}
        try:
            inventory = (
                await asyncio.to_thread(physical_devices)
                if "device_uid" in args
                else []
            )
            source = select_source(runtime.profile, configured, args, inventory)
        except (ValueError, OSError, TimeoutError) as exc:
            return {
                "error": str(exc)
                if isinstance(exc, ValueError)
                else "Список камер недоступен."
            }
        validate_source(source)
        if previous := getattr(runtime, "_calibration_cancel", None):
            previous.set()
        runtime._calibration_cancel = cancel = asyncio.Event()
        runtime._calibration_request = request_id
        runtime._entry_calibration = None
        feed = feed_factory(source)

        async def take():
            await feed.open()
            return await feed.read()

        async def guard():
            while (
                not cancel.is_set()
                and not runtime.privacy_file.exists()
                and _stamp(stop) == stopped_at
            ):
                await asyncio.sleep(0.08)

        runtime.legacy_guard.touch(mode=0o600)
        read = asyncio.create_task(take())
        revoked = asyncio.create_task(guard())
        try:
            done, _ = await asyncio.wait(
                (read, revoked), timeout=15, return_when=asyncio.FIRST_COMPLETED
            )
            if (
                revoked in done
                or cancel.is_set()
                or runtime.privacy_file.exists()
                or _stamp(stop) != stopped_at
            ):
                return {"error": "Калибровка остановлена."}
            jpeg = read.result() if read in done else None
            if not jpeg or len(jpeg) > 1_500_000:
                return {
                    "error": "Камера не вернула кадр. Проверь шторку, подключение и видимость индикатора."
                }
            challenge = secrets.token_hex(16)
            runtime._entry_calibration = (
                challenge,
                source["id"],
                _fingerprint(configured),
                time.monotonic() + 300,
                stopped_at,
                source,
            )
            return {
                "image": base64.b64encode(jpeg).decode("ascii"),
                "challenge": challenge,
            }
        except (OSError, asyncio.IncompleteReadError, TimeoutError, IndicatorClosed):
            return {
                "error": "Кадр недоступен. Проверь камеру и видимость индикатора в разблокированном сеансе."
            }
        finally:
            read.cancel()
            revoked.cancel()
            try:
                await asyncio.gather(read, revoked, return_exceptions=True)
                await feed.close()
            finally:
                runtime.legacy_guard.unlink(missing_ok=True)


async def save(runtime, args):
    gate = EntryGate.parse(args.get("entry_gate"))
    if "entry_feedback" in args and type(args["entry_feedback"]) is not bool:
        raise ValueError("Проверь настройку локального просмотра.")
    async with runtime.toggle_lock:
        lease = getattr(runtime, "_entry_calibration", None)
        if not lease:
            return {"error": "Для этой калибровки нужен свежий кадр."}
        challenge, camera, fingerprint, expires, stopped_at, selected = lease
        if (
            runtime.armed
            or runtime.privacy_file.exists()
            or runtime._calibration_cancel.is_set()
            or _stamp(runtime.privacy_file.with_name("observation.stop")) != stopped_at
            or time.monotonic() >= expires
            or camera != args.get("camera")
            or not secrets.compare_digest(challenge, str(args.get("challenge", "")))
        ):
            return {"error": "Сеанс изменился. Сними новый кадр для калибровки."}
        store = runtime.store
        key, aad = store.token("profile"), "state:profile"
        with store.db(write=True) as db:
            row = db.execute(
                "SELECT body FROM local_state WHERE key=?", (key,)
            ).fetchone()
            profile = store.read(row[0], aad) if row else {}
            source = _source(profile, camera)
            if source is None or _fingerprint(source) != fingerprint:
                return {"error": "Настройки камеры изменились. Сними новый кадр."}
            source.clear()
            source.update(selected)
            source["entry_gate"] = gate.value()
            if "entry_feedback" in args:
                source["entry_feedback"] = args["entry_feedback"]
            db.execute(
                "UPDATE local_state SET body=? WHERE key=?",
                (store.seal(profile, aad), key),
            )
        runtime.profile = profile
        runtime._entry_calibration = None
        return {
            "ok": True,
            "text": "Граница входа сохранена. Кадр удалён. Камера выключена.",
        }


def dialog(camera, device=None):
    import tkinter as tk
    from tkinter import ttk

    from PIL import Image, ImageTk

    from telegram_agata.settings import load_settings
    from telegram_agata.state import home

    from .camera_worker import desktop_available
    from .ipc import call, directory, owner_id
    from .store import Store

    load_settings()
    root, owner = home(), owner_id()
    folder = directory(root, owner).parent
    configured = _source(Store(directory(root, owner)).get("profile", {}), camera)
    if configured is None:
        raise ValueError("Указанная камера отсутствует в профиле.")
    options = []
    if sys.platform == "win32":
        options.extend(
            (f"{d['name']}  ·  устройство {d['device']}", d) for d in physical_devices()
        )
    if "rtsp_env" in configured or sys.platform != "win32":
        options.append((f"Настроенная камера · {configured['zone']}", {}))
    window = tk.Tk()
    window.title("Агата · Калибровка входа")
    window.resizable(False, False)
    panel = ttk.Frame(window, padding=14)
    panel.pack()
    selector = ttk.Combobox(
        panel, state="readonly", width=55, values=[label for label, _ in options]
    )
    selector.set("Выбери камеру для входа")
    if device is not None:
        for n, (_, d) in enumerate(options):
            if d.get("device") == device:
                selector.current(n)
                break
    selector.pack(fill="x", pady=(0, 8))
    geometry = ttk.Frame(panel)
    geometry.pack(fill="x", pady=(0, 4))
    anchor = tk.StringVar(value=configured.get("entry_gate", {}).get("anchor", "feet"))
    feedback = tk.BooleanVar(value=configured.get("entry_feedback") is True)
    ttk.Label(geometry, text="Точка для отслеживания").pack(side="left")
    for label, value in [("Ступни", "feet"), ("Центр видимой фигуры", "center")]:
        ttk.Radiobutton(
            geometry,
            text=label,
            variable=anchor,
            value=value,
            command=lambda: change_anchor(),
        ).pack(side="left", padx=5)
    ttk.Checkbutton(
        panel,
        text="Показывать маскированный кадр и точку в индикаторе на этом компьютере",
        variable=feedback,
    ).pack(anchor="w", pady=(0, 6))
    hint = tk.StringVar(
        value="Выбери камеру и нажми «Получить кадр». Порог и пол по обе стороны должны быть видны."
        if options
        else "Доступные физические камеры не найдены."
    )
    ttk.Label(panel, textvariable=hint, wraplength=620, justify="left").pack(
        fill="x", pady=(0, 8)
    )
    canvas = tk.Canvas(
        panel, width=640, height=360, background="#192027", highlightthickness=0
    )
    canvas.pack()
    row = ttk.Frame(panel)
    row.pack(fill="x", pady=(10, 0))
    results = queue.Queue()
    points, frame = [], None
    challenge = request_id = ""
    busy = saved = False
    until = time.monotonic() + 300
    stop = folder / "observation.stop"
    stopped_at = _stamp(stop)

    def submit(op, values, *, deliver=True):
        def run():
            try:
                result = asyncio.run(call(root, owner, op, values))
            except (ValueError, KeyError, OSError, TimeoutError, EOFError):
                result = {"error": "Служба Ambient недоступна."}
            if deliver:
                results.put((op, result))

        threading.Thread(target=run, daemon=deliver).start()

    def finish():
        if request_id and not saved:
            submit(
                "calibration_frame",
                {"request_id": request_id, "cancel": True},
                deliver=False,
            )
        window.destroy()

    def draw():
        canvas.delete("points")
        if frame is None:
            return
        xy = [(x * frame.width(), y * frame.height()) for x, y in points]
        if len(xy) >= 2:
            canvas.create_line(*xy[0], *xy[1], width=3, fill="#ffdf54", tags="points")
        if len(xy) == 3:
            center = tuple((a + b) / 2 for a, b in zip(xy[0], xy[1]))
            canvas.create_line(
                *center, *xy[2], arrow=tk.LAST, width=3, fill="#62f5ae", tags="points"
            )
        for x, y in xy:
            canvas.create_oval(
                x - 4,
                y - 4,
                x + 4,
                y + 4,
                fill="#fff4c1",
                outline="black",
                tags="points",
            )
        center = anchor.get() == "center"
        hint.set(
            (
                "1 из 3. Щёлкни первый край прохода на высоте центра видимой фигуры."
                if center
                else "1 из 3. Щёлкни первый край порога на полу.",
                "2 из 3. Щёлкни второй край на той же высоте. Линия должна пересекать путь точки.",
                "3 из 3. Щёлкни точку со стороны комнаты на выбранной высоте.",
                "Стрелка указывает внутрь комнаты. Проверь направление и сохрани границу.",
            )[len(points)]
        )
        save_button.configure(
            state="normal" if len(points) == 3 and not busy else "disabled"
        )
        reset.configure(state="normal" if points and not busy else "disabled")

    def change_anchor():
        if not busy:
            points.clear()
            draw()

    def click(event):
        if (
            not busy
            and frame
            and len(points) < 3
            and 0 <= event.x < frame.width()
            and 0 <= event.y < frame.height()
        ):
            point = [
                round(event.x / frame.width(), 5),
                round(event.y / frame.height(), 5),
            ]
            if len(points) == 2:
                try:
                    EntryGate.parse(
                        {"line": points, "inside": point, "anchor": anchor.get()}
                    )
                except ValueError as exc:
                    hint.set(
                        str(exc) + " Кнопка «Шаг назад» позволяет исправить линию."
                    )
                    return
            points.append(point)
            draw()

    def undo():
        if points:
            points.pop()
        draw()

    def switch_camera(_event=None):
        nonlocal frame, challenge
        points.clear()
        frame, challenge = None, ""
        canvas.delete("all")
        reset.configure(state="disabled")
        save_button.configure(state="disabled")
        capture_button.configure(
            state="normal" if selector.current() >= 0 else "disabled"
        )
        hint.set("Нажми «Получить кадр» для разрешённой зоны выбранной камеры.")

    def snapshot():
        nonlocal busy, challenge, request_id, frame, stopped_at
        if busy or selector.current() < 0:
            return
        busy, challenge, request_id, frame = True, "", uuid.uuid4().hex, None
        stopped_at = _stamp(stop)
        points.clear()
        canvas.delete("all")
        selector.configure(state="disabled")
        for button in (capture_button, reset, save_button):
            button.configure(state="disabled")
        hint.set("Получаю один кадр через видимый индикатор камеры…")
        submit(
            "calibration_frame",
            {
                "camera": camera,
                "request_id": request_id,
                "_sent_at": time.time(),
                "allow_capture": True,
                **options[selector.current()][1],
            },
        )

    def apply():
        nonlocal busy
        if len(points) != 3 or not challenge or busy:
            return
        busy = True
        selector.configure(state="disabled")
        for button in (capture_button, reset, save_button):
            button.configure(state="disabled")
        submit(
            "set_entry_gate",
            {
                "camera": camera,
                "challenge": challenge,
                "entry_gate": {
                    "line": points[:2],
                    "inside": points[2],
                    "anchor": anchor.get(),
                },
                "entry_feedback": feedback.get(),
            },
        )

    def poll():
        nonlocal busy, saved, frame, challenge
        if (
            time.monotonic() >= until
            or (folder / "privacy.stop").exists()
            or _stamp(stop) != stopped_at
            or not desktop_available()
        ):
            finish()
            return
        if not results.empty():
            op, result = results.get_nowait()
            busy = False
            selector.configure(state="readonly")
            capture_button.configure(state="normal")
            if "error" in result:
                hint.set(result["error"])
            elif op == "set_entry_gate" and result.get("ok"):
                saved = True
                finish()
                return
            elif result.get("image") and result.get("challenge"):
                try:
                    raw = base64.b64decode(result["image"], validate=True)
                    with Image.open(io.BytesIO(raw), formats=["JPEG"]) as image:
                        frame = ImageTk.PhotoImage(image)
                    canvas.configure(width=frame.width(), height=frame.height())
                    canvas.create_image(0, 0, image=frame, anchor="nw")
                    challenge = result["challenge"]
                    draw()
                except (ValueError, OSError):
                    hint.set("Не удалось показать кадр. Попробуй ещё раз.")
            else:
                hint.set(
                    "Служба не подтвердила результат. Проверь её версию и состояние."
                )
        window.after(180, poll)

    capture_button = ttk.Button(
        row,
        text="Получить кадр",
        command=snapshot,
        state="normal" if selector.current() >= 0 else "disabled",
    )
    capture_button.pack(side="left")
    reset = ttk.Button(row, text="Шаг назад", command=undo, state="disabled")
    reset.pack(side="left", padx=6)
    ttk.Button(row, text="Отмена", command=finish).pack(side="right")
    save_button = ttk.Button(row, text="Сохранить", command=apply, state="disabled")
    save_button.pack(side="right", padx=6)
    canvas.bind("<Button-1>", click)
    selector.bind("<<ComboboxSelected>>", switch_camera)
    window.bind("<Escape>", lambda _: finish())
    window.protocol("WM_DELETE_WINDOW", finish)
    window.after(150, poll)
    window.mainloop()
    return saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Калибровка порога по одному локальному кадру."
    )
    parser.add_argument(
        "--camera", default="room", help="ID разрешённой камеры в профиле"
    )
    parser.add_argument(
        "--device", type=int, help="Предварительно выбрать это устройство в списке"
    )
    parser.add_argument(
        "--list-cameras",
        action="store_true",
        help="Показать устройства без захвата изображения",
    )
    arguments = parser.parse_args()
    try:
        if arguments.list_cameras:
            for item in physical_devices():
                print(f"{item['device']} · {item['name']}")
            raise SystemExit(0)
        raise SystemExit(0 if dialog(arguments.camera, arguments.device) else 2)
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        raise SystemExit(str(error)) from None
