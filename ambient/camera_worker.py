"""Visible, disposable camera worker. Only masked JPEGs leave the process over stdout."""

import json
import math
import os
import queue
import subprocess
import sys
import threading
import time

_ANCHOR = {
    "inside": "в комнате",
    "outside": "снаружи",
    "threshold": "на линии",
    "empty": "человек не обнаружен",
    "multiple": "несколько человек",
    "feet_clipped": "стопы за краем кадра",
    "beyond_end": "за концом линии",
}


def _read_feedback(stream):
    header = stream.read(4)
    size = int.from_bytes(header, "big")
    if len(header) != 4 or not 1 <= size <= 1024:
        raise ValueError("Invalid feedback size")
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("Incomplete feedback")
    value = json.loads(data)
    if not isinstance(value, dict):
        raise TypeError("Invalid feedback")
    point, hz, count = (value.get(k) for k in ("point", "hz", "count"))
    if point is not None and (
        not isinstance(point, list)
        or len(point) != 2
        or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in point)
    ):
        raise ValueError("Invalid anchor")
    if (
        type(hz) not in (int, float)
        or not math.isfinite(hz)
        or hz < 0
        or type(count) is not int
        or count < 0
    ):
        raise ValueError("Invalid detector timing")
    return point, _ANCHOR.get(value.get("anchor"), "ожидание оценки"), hz, count


def indicator_visible(window, desktop_available):
    try:
        return (
            window.state() == "normal"
            and window.winfo_viewable()
            and desktop_available()
        )
    except Exception:  # noqa: BLE001 - every indicator failure ends capture
        # Tk and WTS callbacks may fail during suspend, desktop changes or shutdown.
        return False


def desktop_available():
    if sys.platform == "win32":
        from vision.windows_desktop import interactive_desktop_available

        return interactive_desktop_available()
    if sys.platform != "linux" or os.environ.get("WSL_DISTRO_NAME"):
        return False
    try:
        state = subprocess.run(
            [
                "loginctl",
                "show-session",
                os.environ.get("XDG_SESSION_ID") or "self",
                "-p",
                "LockedHint",
                "-p",
                "Active",
            ],
            capture_output=True,
            text=True,
            timeout=1,
            check=True,
        ).stdout.splitlines()
        return "Active=yes" in state and "LockedHint=no" in state
    except (OSError, subprocess.SubprocessError):
        return False


def main():
    import tkinter as tk
    from tkinter import ttk

    import cv2

    from ambient.camera import validate_source
    from ambient.vision import mask_frame, rect

    config = json.loads(sys.stdin.buffer.readline(8193))
    validate_source(config)
    masks = [rect(r) for r in config.get("masks", [])]
    if not desktop_available():
        return 2
    root = tk.Tk()
    root.report_callback_exception = lambda *_: os._exit(2)
    root.title("Агата · наблюдение")
    root.attributes("-topmost", True)
    panel = ttk.Frame(root, padding=12)
    panel.pack()
    ttk.Label(
        panel,
        text="● Камера включена · " + config["zone"],
        foreground="#ac0028",
        font=("Segoe UI", 12, "bold"),
    ).pack()
    feedback_mode = config.get("entry_feedback") is True and bool(
        config.get("entry_gate")
    )
    preview_ppm = None
    feedback = None
    preview_image = None
    preview_at = 0
    if feedback_mode:
        from ambient.entry_gate import EntryGate

        gate = EntryGate.parse(config["entry_gate"])
        preview = tk.Canvas(
            panel, width=320, height=240, background="#1b1b1b", highlightthickness=0
        )
        preview.pack(pady=(5, 0))
        frame_item = preview.create_image(160, 120, anchor="center")
        details = ttk.Label(panel, text="Ожидание первого кадра и оценки детектора.")
        details.pack()

        def draw_preview():
            nonlocal preview_ppm, preview_image, preview_at
            packet = preview_ppm
            if packet is not None:
                # A new capture may have replaced this packet between callbacks.
                if preview_ppm is packet:
                    preview_ppm = None
                preview_image = tk.PhotoImage(data=packet, format="ppm")
                preview.itemconfigure(frame_item, image=preview_image)
                preview_at = time.monotonic()
            elif preview_image is not None and time.monotonic() - preview_at > 5:
                preview.itemconfigure(frame_item, image="")
                preview.delete("overlay")
                preview_image = None
                details.configure(text="Ожидание свежего кадра.")
            if preview_image is not None:
                w, h = preview_image.width(), preview_image.height()

                def pixel(point):
                    return (320 - w) / 2 + point[0] * w, (240 - h) / 2 + point[1] * h

                preview.delete("overlay")
                start, end = pixel(gate.start), pixel(gate.end)
                preview.create_line(
                    *start, *end, fill="#ffdf54", width=3, tags="overlay"
                )
                center = tuple((v + u) / 2 for v, u in zip(start, end))
                preview.create_line(
                    *center,
                    *pixel(gate.inside),
                    arrow=tk.LAST,
                    fill="#62f5ae",
                    width=2,
                    tags="overlay",
                )
                if feedback is not None:
                    when, (point, state, rate, people) = feedback
                    if time.monotonic() - when > max(3, 2 / max(rate, 0.1)):
                        details.configure(text="Ожидание свежей оценки детектора.")
                    else:
                        details.configure(
                            text=f"Людей: {people} · Детектор: {rate:.1f} кадр/с\n{state}"
                        )
                        if point is not None:
                            x, y = pixel(point)
                            preview.create_oval(
                                x - 5,
                                y - 5,
                                x + 5,
                                y + 5,
                                fill="#ff4d63",
                                outline="white",
                                tags="overlay",
                            )
            root.after(180, draw_preview)

        root.after(180, draw_preview)
    ttk.Button(panel, text="Отключить наблюдение", command=lambda: os._exit(2)).pack(
        pady=6
    )
    root.protocol("WM_DELETE_WINDOW", lambda: os._exit(2))
    root.bind("<Escape>", lambda _: os._exit(2))
    root.update()

    requests = queue.Queue(maxsize=1)

    def controller():
        nonlocal feedback
        # EOF from a crashed controller must release the device even if read() is blocked.
        try:
            while True:
                opcode = sys.stdin.buffer.read(1)
                if opcode == b"F":
                    requests.put(True)
                elif opcode == b"D" and feedback_mode:
                    feedback = (time.monotonic(), _read_feedback(sys.stdin.buffer))
                else:
                    break
        finally:
            os._exit(0)

    def video():
        nonlocal preview_ppm
        capture = None
        cv2.setNumThreads(1)
        try:
            while True:
                requests.get()
                if capture is None:
                    if "device" in config:
                        backend = (
                            cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
                        )
                        device = config["device"]
                        if "device_uid" in config:
                            from ambient.camera_devices import (
                                physical_devices,
                                resolve_device,
                            )

                            device = resolve_device(config, physical_devices())[
                                "device"
                            ]
                        capture = cv2.VideoCapture(device, backend)
                        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    else:
                        # Literal address and scheme have already been validated by the manager.
                        capture = cv2.VideoCapture(
                            os.environ[config["rtsp_env"]],
                            cv2.CAP_FFMPEG,
                            [
                                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                                3000,
                                cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                                3000,
                            ],
                        )
                ok, frame = capture.read()
                jpeg = b""
                if ok and frame is not None:
                    mask_frame(frame, masks)
                    h, w = frame.shape[:2]
                    scale = min(1.0, 640 / w, 480 / h)
                    if scale < 1.0:
                        frame = cv2.resize(
                            frame,
                            (max(1, int(w * scale)), max(1, int(h * scale))),
                            interpolation=cv2.INTER_AREA,
                        )
                    ok, encoded = cv2.imencode(
                        ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82]
                    )
                    if ok:
                        jpeg = encoded.tobytes()
                        if feedback_mode:
                            h, w = frame.shape[:2]
                            ratio = min(1, 320 / w, 240 / h)
                            thumb = cv2.resize(
                                frame,
                                (max(1, round(w * ratio)), max(1, round(h * ratio))),
                                interpolation=cv2.INTER_AREA,
                            )
                            packed, ppm = cv2.imencode(".ppm", thumb)
                            if packed:
                                preview_ppm = ppm.tobytes()
                            del thumb, ppm
                    del frame, encoded
                else:
                    capture.release()
                    capture = None
                sys.stdout.buffer.write(len(jpeg).to_bytes(4, "big") + jpeg)
                sys.stdout.buffer.flush()
                del jpeg
        finally:
            if capture is not None:
                capture.release()
            os._exit(3)

    heartbeat = time.monotonic()

    def check_visible():
        nonlocal heartbeat
        if not indicator_visible(root, desktop_available):
            os._exit(2)
        heartbeat = time.monotonic()
        root.after(150, check_visible)

    def watchdog():
        while True:
            time.sleep(0.5)
            if time.monotonic() - heartbeat > 2:
                os._exit(2)

    check_visible()
    threading.Thread(target=watchdog, daemon=True).start()
    threading.Thread(target=controller, daemon=True).start()
    threading.Thread(target=video, daemon=True).start()
    sys.stdout.buffer.write(b"VISIBLE\n")
    sys.stdout.buffer.flush()
    root.mainloop()
    return 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001 - map startup failure to the privacy-stop status
        sys.exit(2)  # Missing display/dependencies can never start unattended capture.
