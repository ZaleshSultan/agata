"""Bounded, visible integration check. Reports counters only; never stores or uploads frames."""

import argparse
import asyncio
import json
import os
import time
from collections import Counter

import psutil

from ambient.camera import CameraManager


async def check(device, zone, seconds):
    counts = Counter()
    timings = {}
    started = time.monotonic()
    ended_locally = asyncio.Event()

    async def emit(kind, *_):
        counts[kind] += 1
        timings.setdefault(kind, round(time.monotonic() - started, 3))

    async def on_stop():
        ended_locally.set()

    manager = CameraManager(
        {
            "cameras": [
                {"id": "probe", "device": device, "consent": True, "zone": zone}
            ],
            "photos_enabled": False,
            "vision": {"vlm_model": None},
        },
        emit,
        on_stop,
    )
    monitor = psutil.Process()
    peak_rss = 0
    cpu = {}
    baseline = monitor.cpu_times()
    cpu[monitor.pid] = -(baseline.user + baseline.system)
    try:
        await manager.start()
        while manager.active and time.monotonic() - started < seconds:
            workers = [monitor, *monitor.children(recursive=True)]
            rss = 0
            for p in workers:
                try:
                    rss += p.memory_info().rss
                    usage = p.cpu_times()
                    if p.pid == monitor.pid:
                        cpu[p.pid] = (
                            usage.user + usage.system - baseline.user - baseline.system
                        )
                    else:
                        cpu[p.pid] = usage.user + usage.system
                except psutil.Error:
                    continue
            peak_rss = max(peak_rss, rss)
            await asyncio.sleep(0.20)
    finally:
        await manager.stop()
    elapsed = time.monotonic() - started
    print(
        json.dumps(
            {
                "elapsed_s": round(elapsed, 3),
                "frames": manager.frames_analyzed,
                "cpu_pct_machine": round(
                    100 * sum(cpu.values()) / elapsed / (os.cpu_count() or 1), 2
                ),
                "combined_peak_rss_mib": round(peak_rss / (1024**2), 1),
                "first_observation_s": timings,
                "event_counts": counts,
                "vlm_calls": manager.vlm_calls,
                "capture_stopped": not manager.active,
                "local_stop": ended_locally.is_set(),
            }
        )
    )
    return 0 if manager.frames_analyzed else 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--zone", required=True)
    parser.add_argument("--seconds", type=int, choices=range(5, 21), default=15)
    parser.add_argument(
        "--consent",
        required=True,
        action="store_true",
        help="Owner authorizes this private zone; everyone in view consents.",
    )
    args = parser.parse_args()
    raise SystemExit(asyncio.run(check(args.device, args.zone, args.seconds)))
