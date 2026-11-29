"""Opt-in supervisor for USB and private RTSP cameras, with a visible local stop."""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit


class IndicatorClosed(Exception):
    pass


def validate_source(source):
    from ambient.vision import rect

    if not isinstance(source, dict):
        raise ValueError("Некорректное описание камеры.")  # noqa: TRY004 - profile errors share one API
    if not isinstance(source.get("id"), str) or not re.fullmatch(
        r"[a-zA-Z0-9_-]{1,40}", source["id"]
    ):
        raise ValueError("Нужен короткий ID камеры.")
    zone = source.get("zone")
    if (
        not isinstance(zone, str)
        or not zone.strip()
        or not zone.isprintable()
        or len(zone) > 80
    ):
        raise ValueError("Укажи разрешённую личную зону наблюдения.")
    if source.get("consent") is not True:
        raise ValueError("Для зоны камеры требуется согласие присутствующих.")
    if ("device" in source) == ("rtsp_env" in source):
        raise ValueError("Выбери один источник: USB-индекс или переменную RTSP.")
    if "device" in source:
        if "device_uid" in source and not re.fullmatch(
            r"[0-9a-f]{64}", str(source["device_uid"])
        ):
            raise ValueError("Некорректная привязка камеры.")
        if type(source["device"]) is not int or not 0 <= source["device"] < 64:
            raise ValueError("Некорректный индекс USB-камеры.")
    else:
        key = source["rtsp_env"]
        if not isinstance(key, str) or not re.fullmatch(
            r"[A-Za-z_][A-Za-z_0-9]{0,100}", key
        ):
            raise ValueError("Укажи переменную среды с адресом RTSP-камеры.")
        try:
            url = urlsplit(os.environ.get(key, ""))
            ip = ipaddress.ip_address(url.hostname or "")
            port = url.port
        except ValueError:
            raise ValueError(
                "Требуется RTSP с числовым адресом частной сети."
            ) from None
        networks = ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7")
        private = (
            ip.is_loopback
            or ip.is_link_local
            or any(ip in ipaddress.ip_network(n) for n in networks)
        )
        if (
            url.scheme not in ("rtsp", "rtsps")
            or not private
            or port == 0
            or url.fragment
        ):
            raise ValueError("Разрешены только локальные RTSP-камеры.")
    masks = source.get("masks", [])
    if not isinstance(masks, list) or len(masks) > 32:
        raise ValueError("Некорректный список масок.")
    for box in masks:
        rect(box)
    if "entry_zone" in source:
        rect(source["entry_zone"])
    if "entry_gate" in source:
        from .entry_gate import EntryGate

        EntryGate.parse(source["entry_gate"])


class CameraFrames:
    """The UI and device share a process, so termination closes both together."""

    def __init__(self, source):
        self.source = source
        self.process = None

    async def open(self):
        opts = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
        env = dict(
            os.environ,
            OPENCV_LOG_LEVEL="SILENT",
            OPENCV_FFMPEG_CAPTURE_OPTIONS="rtsp_transport;tcp",
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
        )
        launch = asyncio.create_task(
            asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "ambient.camera_worker",
                cwd=Path(__file__).resolve().parents[1],
                env=env,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                **opts,
            )
        )
        try:
            self.process = await asyncio.shield(launch)
        except asyncio.CancelledError:
            self.process = await launch
            await self.close()
            raise
        self.process.stdin.write(json.dumps(self.source).encode() + b"\n")
        await self.process.stdin.drain()
        if await asyncio.wait_for(self.process.stdout.readline(), 10) != b"VISIBLE\n":
            raise IndicatorClosed

    async def read(self):
        try:
            self.process.stdin.write(b"F")
            await self.process.stdin.drain()
            size = int.from_bytes(await self.process.stdout.readexactly(4), "big")
            if size > 2_000_000:
                raise OSError("invalid frame length")
            return await self.process.stdout.readexactly(size)
        except (BrokenPipeError, ConnectionError, asyncio.IncompleteReadError):
            if await self.process.wait() == 2:
                raise IndicatorClosed from None
            raise OSError("capture worker stopped") from None

    async def feedback(self, status, point):
        message = json.dumps(
            {
                "point": point,
                "anchor": status["anchor"],
                "count": status["count"],
                "hz": status["hz"],
            },
            separators=(",", ":"),
        ).encode()
        self.process.stdin.write(b"D" + len(message).to_bytes(4, "big") + message)
        await self.process.stdin.drain()

    def abort(self):
        if self.process:
            import psutil

            self.process.stdin.close()
            if self.process.returncode is None:
                # Windows venv launchers may wrap the Python process that owns the device.
                with contextlib.suppress(psutil.NoSuchProcess):
                    for child in psutil.Process(self.process.pid).children(
                        recursive=True
                    ):
                        with contextlib.suppress(psutil.NoSuchProcess):
                            child.kill()
                with contextlib.suppress(ProcessLookupError):
                    self.process.kill()

    async def close(self):
        if self.process:
            self.abort()
            # Drain stdout as well, even if the controller cancelled a partial frame read.
            with contextlib.suppress(BrokenPipeError, ConnectionError):
                await self.process.communicate()
            self.process = None

    async def locally_closed(self):
        return await self.process.wait() == 2


def _number(cfg, key, default, low, high):
    value = float(cfg.get(key, default))
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"Проверь предел {key} ({low}–{high}).")
    return value


class CameraManager:
    def __init__(
        self,
        config,
        emit,
        on_local_stop=None,
        *,
        frames_factory=CameraFrames,
        detector_factory=None,
    ):
        self.config = config
        self.emit = emit
        self.on_local_stop = on_local_stop
        self._frames_factory = frames_factory
        self._detector_factory = detector_factory
        self._gate = asyncio.Lock()
        self._models = asyncio.Lock()
        self._tasks = []
        self._vlm_task = None
        self._detector = None
        self._photos = {}
        self._health = {}
        self._gate_metrics = {}
        self._feeds = {}
        self._shutdown_task = None
        self._vlm_last = -float("inf")
        self.active = False
        self.frames_analyzed = 0
        self.vlm_calls = 0

    async def start(self):
        async with self._gate:
            if self.active:
                return
            try:
                import cv2
                import psutil

                from ambient.vision import MobileNetSSD, VisionPipeline
            except ImportError:
                raise ValueError(
                    "Установи зависимости из requirements-ambient.txt."
                ) from None
            cameras = self.config.get("cameras", [])
            settings = self.config.get("vision", {})
            if not isinstance(cameras, list) or not 1 <= len(cameras) <= 8:
                raise ValueError("Настрой от одной до восьми разрешённых камер.")
            for source in cameras:
                validate_source(source)
            if len({s["id"] for s in cameras}) != len(cameras):
                raise ValueError("У каждой камеры должен быть собственный ID.")
            self.threads = int(_number(settings, "cpu_threads", 2, 1, 8))
            self.cpu_limit = _number(settings, "max_cpu_percent", 85, 1, 100)
            self.ram_limit = _number(settings, "max_rss_mb", 1024, 64, 16384)
            self.vlm_rss_limit = _number(
                settings, "max_ollama_rss_mb", 4096, 256, 32768
            )
            self.min_ram = _number(settings, "min_free_ram_mb", 384, 32, 32768)
            self.vram_limit = _number(settings, "max_vram_mb", 5120, 0, 65536)
            self.interval = _number(settings, "idle_interval", 1.0, 0.15, 60)
            self.burst = _number(settings, "active_interval", 0.35, 0.1, self.interval)
            self.entry_interval = _number(settings, "entry_interval", 0.2, 0.1, 0.5)
            self.vlm_cooldown = _number(settings, "vlm_cooldown", 60, 10, 3600)
            self.vlm_model = settings.get("vlm_model", "qwen3-vl:2b")
            if self.vlm_model not in ("qwen3-vl:2b", "qwen3-vl:4b", None):
                raise ValueError("Некорректная локальная VLM.")
            self._process = psutil.Process()
            if not self._budget_ok():
                raise ValueError("Недостаточно свободных ресурсов для наблюдения.")
            pipelines = [VisionPipeline(s) for s in cameras]
            cv2.setNumThreads(self.threads)
            self._detector = (
                self._detector_factory()
                if self._detector_factory
                else MobileNetSSD(settings.get("detector_dir"))
            )
            self.active = True
            self._health.clear()
            self._gate_metrics.clear()
            self._tasks = [
                asyncio.create_task(self._watch(s, p))
                for s, p in zip(cameras, pipelines)
            ]

    def _budget_ok(self):
        import psutil

        mib = 1024**2
        rss = self._process.memory_info().rss
        for feed in self._feeds.values():
            process = getattr(feed, "process", None)
            if process is not None and process.returncode is None:
                with contextlib.suppress(psutil.NoSuchProcess):
                    worker = psutil.Process(process.pid)
                    rss += worker.memory_info().rss
                    for child in worker.children(recursive=True):
                        rss += child.memory_info().rss
        return (
            rss < self.ram_limit * mib
            and psutil.virtual_memory().available > self.min_ram * mib
            and psutil.cpu_percent() <= self.cpu_limit
        )

    async def _local_shutdown(self):
        await self.stop()
        if self.on_local_stop:
            await self.on_local_stop()

    def _request_local_shutdown(self):
        if self.active and (self._shutdown_task is None or self._shutdown_task.done()):
            self._shutdown_task = asyncio.create_task(self._local_shutdown())

    async def _monitor_indicator(self, feed):
        if await feed.locally_closed():
            self._request_local_shutdown()

    async def stop(self):
        async with self._gate:
            self.active = False
            for feed in self._feeds.values():
                if hasattr(feed, "abort"):
                    feed.abort()  # Release the camera before waiting for an in-flight CPU inference.
            for _, _, timer in self._photos.values():
                timer.cancel()
            self._photos.clear()
            self._gate_metrics.clear()
            tasks = [
                t
                for t in [*self._tasks, self._vlm_task]
                if t and t != asyncio.current_task()
            ]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self._tasks.clear()
            self._vlm_task = self._detector = None

    @property
    def signals(self):
        """Per-camera signal health. None means no first read yet."""
        if not self.active:
            return {}
        return {
            s["id"]: self._health.get(s["id"]) for s in self.config.get("cameras", [])
        }

    @property
    def gate_diagnostics(self):
        """Session counters only. Point coordinates are local to the optional visible indicator."""
        now = time.monotonic()
        results = {}
        for key, metrics in self._gate_metrics.items():
            row = {k: v for k, v in metrics.items() if not k.startswith("_")}
            for output, reference in (
                ("last_seen_s", "_seen_at"),
                ("last_sample_s", "_sample_at"),
            ):
                row[output] = (
                    round(max(0.0, now - metrics[reference]), 1)
                    if metrics[reference] is not None
                    else None
                )
            results[key] = row
        return results

    def photo(self, source):
        cached = self._photos.get(source)
        if (
            self.active
            and self.config.get("photos_enabled") is True
            and cached
            and time.monotonic() < cached[0]
        ):
            return cached[1]
        return None

    def _forget(self, source):
        cached = self._photos.pop(source, None)
        if cached:
            cached[2].cancel()

    def _remember(self, source, jpeg):
        key = source["id"]
        if (
            self.config.get("photos_enabled") is True
            and source.get("photo_consent") is True
        ):
            self._forget(key)
            timer = asyncio.get_running_loop().call_later(10, self._forget, key)
            self._photos[key] = (time.monotonic() + 10, jpeg, timer)

    async def _availability(self, key, available):
        if self._health.get(key) == available:
            return
        self._health[key] = available
        if not available:
            self._forget(key)
            self._gate_metrics.pop(key, None)
        await self.emit(
            "camera.connected" if available else "camera.disconnected",
            key,
            1.0,
            "Камера передаёт изображение." if available else "Нет сигнала камеры.",
            {},
        )

    async def _gpu_memory(self):
        smi = shutil.which("nvidia-smi")
        if not smi:
            return None
        proc = await asyncio.create_subprocess_exec(
            smi,
            "--query-gpu=memory.used,memory.free",
            "--format=csv,noheader,nounits",
            "-i",
            "0",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            raw, _ = await asyncio.wait_for(proc.communicate(), 3)
            if proc.returncode == 0:
                used, free = raw.decode("ascii").strip().split(",")
                return int(used), int(free)
        finally:
            if proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                await proc.wait()

    @staticmethod
    def _ollama_rss():
        import psutil

        names = {"ollama", "ollama app", "llama-server", "ollama_llama_server"}
        total = 0
        for p in psutil.process_iter(["name", "memory_info"]):
            name = (p.info["name"] or "").lower().removesuffix(".exe")
            info = p.info["memory_info"]
            if info and name in names:
                total += info.rss
        return total / 1024**2

    async def _bounded_assessment(self, jpeg):
        from ambient.vision import assess_scene

        task = asyncio.create_task(assess_scene(jpeg, self.vlm_model, self.threads))
        try:
            async with asyncio.timeout(50):
                while not task.done():
                    done, _ = await asyncio.wait({task}, timeout=1.0)
                    if done:
                        break
                    gpu = await self._gpu_memory()
                    if (
                        gpu is None
                        or gpu[0] > self.vram_limit
                        or not self._budget_ok()
                        or await asyncio.to_thread(self._ollama_rss)
                        > self.vlm_rss_limit
                    ):
                        raise ValueError("Ресурсный лимит локальной модели.")
                return await task
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _assess(self, key, jpeg):
        import httpx

        try:
            gpu = await self._gpu_memory()
            required = 2100 if self.vlm_model == "qwen3-vl:2b" else 3650
            if (
                not self._budget_ok()
                or gpu is None
                or required > gpu[1]
                or gpu[0] + required > self.vram_limit
                or await asyncio.to_thread(self._ollama_rss) >= self.vlm_rss_limit
            ):
                raise ValueError("Недоступен бюджет для VLM.")
            import psutil

            # Ollama allocates in its own runner, outside the controller process RSS cap.
            extra_ram = 2560 if self.vlm_model == "qwen3-vl:2b" else 4096
            if psutil.virtual_memory().available < (self.min_ram + extra_ram) * 1024**2:
                raise ValueError("Недостаточно свободной RAM для VLM.")
            async with self._models:
                self.vlm_calls += 1
                category = await self._bounded_assessment(jpeg)
            if self.active:
                await self.emit(
                    "vision.scene_assessed",
                    key,
                    0.65,
                    "Локальная классификация сцены.",
                    {"category": category},
                )
        except (OSError, ValueError, KeyError, TimeoutError, httpx.HTTPError):
            if self.active:
                await self.emit(
                    "vision.analysis_unavailable",
                    key,
                    1.0,
                    "Локальный анализ VLM временно недоступен.",
                    {},
                )

    async def _analyze(self, pipeline, frame):
        # Skip DNN while another model is occupied; retain cheap motion analysis on every sample.
        if self._models.locked():
            pipeline.skipped_busy += 1
            return pipeline.update(frame)
        if not self._budget_ok():
            pipeline.skipped_budget += 1
            return pipeline.update(frame)
        async with self._models:
            work = asyncio.create_task(
                asyncio.to_thread(pipeline.update, frame, self._detector)
            )
            try:
                return await asyncio.shield(work)
            except asyncio.CancelledError:
                await work
                raise

    async def _watch(self, source, pipeline):
        import cv2
        import numpy as np

        from ambient.vision import VisionPipeline

        key = source["id"]
        feedback = bool(
            pipeline.passage
            and (
                source.get("entry_feedback") is True
                or self.config.get("vision", {}).get("entry_feedback") is True
            )
        )
        source = {**source, "entry_feedback": feedback}
        delay = 1.0
        busy_until = 0.0
        assess_until = 0.0
        while self.active:
            feed = self._frames_factory(source)
            self._feeds[key] = feed
            cancelled_locally = False
            monitor = None
            displayed_sample_at = None
            try:
                await feed.open()
                if hasattr(feed, "locally_closed"):
                    monitor = asyncio.create_task(self._monitor_indicator(feed))
                while self.active:
                    jpeg = await asyncio.wait_for(feed.read(), 9)
                    frame = (
                        cv2.imdecode(
                            np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR
                        )
                        if jpeg
                        else None
                    )
                    if frame is None:
                        await self._availability(key, False)
                        pipeline = VisionPipeline(
                            source
                        )  # A reconnected camera may face elsewhere.
                        await asyncio.sleep(delay)
                        delay = min(delay * 2, 30.0)
                        continue
                    await self._availability(key, True)
                    delay = 1.0
                    following = pipeline.passage_active(frame)
                    if following and self._vlm_task and not self._vlm_task.done():
                        # An entry may span only a few frames. Give the detector the model slot.
                        self._vlm_task.cancel()
                        await asyncio.gather(self._vlm_task, return_exceptions=True)
                    events = await self._analyze(pipeline, frame)
                    if pipeline.passage:
                        gate_state = {
                            **pipeline.passage.summary(),
                            "frames": pipeline.frames,
                            "skipped_budget": pipeline.skipped_budget,
                            "skipped_busy": pipeline.skipped_busy,
                        }
                        self._gate_metrics[key] = gate_state
                        sample_at = gate_state["_sample_at"]
                        if (
                            feedback
                            and hasattr(feed, "feedback")
                            and sample_at is not None
                            and sample_at != displayed_sample_at
                        ):
                            await feed.feedback(gate_state, pipeline.passage.point)
                            displayed_sample_at = sample_at
                    now = time.monotonic()
                    self.frames_analyzed += 1
                    significant = any(
                        e.type
                        not in {"vision.lighting_changed", "presence.camera_occupancy"}
                        for e in events
                    )
                    if significant:
                        self._remember(source, jpeg)
                        busy_until = now + 6
                        assess_until = now + 8
                    for event in events:
                        await self.emit(
                            event.type,
                            key,
                            event.confidence,
                            event.description,
                            event.details,
                        )
                    if (
                        now < assess_until
                        and not following
                        and self.vlm_model
                        and now - self._vlm_last >= self.vlm_cooldown
                        and (self._vlm_task is None or self._vlm_task.done())
                    ):
                        self._vlm_last = now
                        assess_until = 0.0
                        self._vlm_task = asyncio.create_task(self._assess(key, jpeg))
                    del frame, jpeg
                    interval = self.burst if now < busy_until else self.interval
                    await asyncio.sleep(
                        min(interval, self.entry_interval)
                        if pipeline.passage
                        else interval
                    )
            except IndicatorClosed:
                cancelled_locally = True
            except (
                OSError,
                TimeoutError,
                ValueError,
                cv2.error,
                asyncio.IncompleteReadError,
            ):
                pass
            finally:
                if monitor is not None:
                    monitor.cancel()
                    await asyncio.gather(monitor, return_exceptions=True)
                await feed.close()
                self._feeds.pop(key, None)
            if self.active:
                await self._availability(key, False)
            if cancelled_locally:
                self._request_local_shutdown()
                return
            pipeline = VisionPipeline(source)
            await asyncio.sleep(delay)
            delay = min(delay * 2, 30.0)
