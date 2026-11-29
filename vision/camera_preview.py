"""Local notice and preview for one owner-requested photo; this process cannot open a camera."""

import io
import math
import os
import queue
import sys
import threading
import time

from vision.camera import DEVICE_TIMEOUT, PHOTO_LIMIT
from vision.windows_desktop import interactive_desktop_available

_NOTICE_SECONDS = 4
_PREVIEW_SECONDS = 4


def _input_frames(inbox):
    def receive(size):
        result = bytearray()
        while len(result) < size:
            chunk = os.read(sys.stdin.fileno(), min(size - len(result), 65536))
            if not chunk:
                raise EOFError
            result.extend(chunk)
        return result

    try:
        if sys.platform == "win32":
            import msvcrt

            msvcrt.setmode(sys.stdin.fileno(), os.O_BINARY)
        length = int.from_bytes(receive(4), "big")
        if not 0 < length <= PHOTO_LIMIT:
            raise ValueError
        inbox.put(bytes(receive(length)))
        # A dead controller must also dismiss a pending preview.
        os.read(sys.stdin.fileno(), 1)
    except (OSError, ValueError, EOFError):
        pass
    inbox.put(None)


def main(camera_count=1):
    import tkinter as tk
    from tkinter import ttk

    from PIL import Image, ImageTk

    if not interactive_desktop_available():
        return 3
    root = tk.Tk()
    root.title("Агата — снимок с камеры")
    width = min(640, root.winfo_screenwidth() - 30)
    height = min(470, root.winfo_screenheight() - 70)
    x = (root.winfo_screenwidth() - width) // 2
    y = (root.winfo_screenheight() - height) // 2
    root.geometry(f"{width}x{height}+{x}+{y}")
    root.attributes("-topmost", True)
    panel = ttk.Frame(root, padding=16)
    panel.pack(fill="both", expand=True)
    ttk.Label(
        panel,
        text=(
            "Владелец запросил снимок камеры в Telegram."
            if camera_count == 1
            else f"Запрошено фото в Telegram с каждой камеры. Камер: {camera_count}."
        ),
        font=("Segoe UI", 13, "bold"),
        wraplength=width - 40,
    ).pack()
    status = ttk.Label(
        panel,
        text="Можно отменить кнопкой ниже или клавишей Esc.",
        font=("Segoe UI", 11),
        wraplength=width - 40,
    )
    status.pack(pady=8)
    image_area = ttk.Label(panel, anchor="center")
    image_area.pack(fill="both", expand=True)
    decision = 3

    def finish(code):
        nonlocal decision
        decision = code
        root.destroy()

    cancel = ttk.Button(panel, text="Отменить снимок", command=lambda: finish(2))
    cancel.pack(ipadx=22, ipady=5)
    root.protocol("WM_DELETE_WINDOW", lambda: finish(2))
    root.bind("<Escape>", lambda _: finish(2))
    inbox = queue.SimpleQueue()
    threading.Thread(target=_input_frames, args=(inbox,), daemon=True).start()
    root.update_idletasks()
    root.deiconify()
    root.lift()
    cancel.focus_force()
    root.update_idletasks()
    phase = "notice"
    expires = time.monotonic() + 20 + DEVICE_TIMEOUT * camera_count
    deadline = None

    def signal(message):
        sys.stdout.buffer.write(message + b"\n")
        sys.stdout.buffer.flush()

    def update():
        nonlocal phase, deadline
        now = time.monotonic()
        try:
            if (
                root.state() != "normal"
                or not root.winfo_viewable()
                or not interactive_desktop_available()
            ):
                finish(2)
                return
            if now >= expires:
                finish(3)
                return
            if deadline is None:
                deadline = now + _NOTICE_SECONDS
            try:
                incoming = inbox.get_nowait()
            except queue.Empty:
                incoming = False
            if incoming is None:
                finish(2)
                return
            if isinstance(incoming, bytes):
                if phase != "waiting":
                    finish(3)
                    return
                with Image.open(io.BytesIO(incoming), formats=("JPEG",)) as photo:
                    photo.thumbnail(
                        (width - 45, height - 160), Image.Resampling.LANCZOS
                    )
                    visible = ImageTk.PhotoImage(photo, master=root)
                image_area.configure(image=visible)
                image_area.image = visible
                root.update_idletasks()
                phase, deadline = "preview", time.monotonic() + _PREVIEW_SECONDS
            remaining = max(0, math.ceil(deadline - time.monotonic()))
            if phase == "notice" and remaining:
                status.configure(
                    text=f"Съёмка через {remaining} с. Затем я покажу снимок здесь."
                )
            elif phase == "notice":
                status.configure(text="Делаю по одному снимку с каждой камеры.")
                root.update_idletasks()
                signal(b"OPEN")
                phase = "waiting"
            elif phase == "preview" and remaining:
                status.configure(
                    text=f"Отправлю этот кадр владельцу через {remaining} с. Можно отменить."
                )
            elif phase == "preview":
                signal(b"ACCEPT")
                finish(0)
                return
            root.after(100, update)
        except (OSError, ValueError, tk.TclError):
            finish(3)

    root.after(100, update)
    root.mainloop()
    return decision


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) == 2 else 1))
