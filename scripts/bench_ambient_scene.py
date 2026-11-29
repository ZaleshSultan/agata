"""Labeled synthetic sequences. No device, model server, video storage or network access."""

import json
import os
import statistics
import time

import cv2
import numpy as np
import psutil

from ambient.vision import Detection, RoomObjects, VisionPipeline, _gray


def room():
    frame = np.full((240, 320, 3), (136, 152, 160), np.uint8)
    cv2.rectangle(frame, (0, 162), (319, 239), (96, 105, 141), -1)
    cv2.rectangle(frame, (215, 38), (283, 160), (106, 115, 139), -1)
    cv2.rectangle(frame, (42, 82), (114, 92), (50, 65, 71), -1)
    for x in range(10, 320, 45):
        cv2.line(frame, (159, 160), (x, 239), (87, 97, 132), 1)
    return frame


def event_frame(base, scenario, rng):
    h, w = base.shape[:2]
    if scenario == "sensor_noise":
        noise = rng.normal(0, 6.0, (h, w, 1))
        return np.clip(base.astype(float) + noise, 0, 255).astype(np.uint8)
    if scenario == "exposure":
        return cv2.convertScaleAbs(base, alpha=1.13, beta=18)
    if scenario == "soft_shadow":
        y, x = np.ogrid[:h, :w]
        shade = 1 - 0.42 * np.exp(-((x - 128) ** 2 / 4200 + (y - 140) ** 2 / 2400))
        return (base * shade[:, :, None]).astype(np.uint8)
    if scenario == "changed":
        scene = base.copy()
        cv2.rectangle(scene, (42, 88), (145, 198), (43, 61, 77), -1)
        return scene
    raise ValueError(scenario)


def benchmark():
    cv2.setNumThreads(2)
    repetitions = 24
    counts = {}
    observed_latencies = []
    durations = []
    proc = psutil.Process()
    rss = 0
    cpu_start = time.process_time()
    elapsed_start = time.perf_counter()
    quiet = {"vision.lighting_changed"}
    for scenario in ("sensor_noise", "exposure", "soft_shadow", "changed"):
        actual = counts[scenario] = {"windows": repetitions, "triggered_windows": 0}
        for seed in range(repetitions):
            rng = np.random.default_rng(seed)
            shift = rng.integers(-15, 15)
            base = np.clip(room().astype(np.int16) + shift, 0, 255).astype(np.uint8)
            # Shift the scene geometry between windows without moving the test camera within one.
            base = np.roll(base, int(rng.integers(-12, 12)), axis=1)
            analyzer = VisionPipeline({})
            first = None
            for i in range(8):
                frame = base if i < 3 else event_frame(base, scenario, rng)
                t = time.perf_counter()
                events = analyzer.update(frame)
                durations.append((time.perf_counter() - t) * 1000)
                if first is None and any(event.type not in quiet for event in events):
                    first = i
            if first is not None:
                actual["triggered_windows"] += 1
                if scenario == "changed":
                    observed_latencies.append(first - 3)
            rss = max(rss, proc.memory_info().rss)
    # Occlusion uses known boxes so it measures temporal decisions independently of DNN recall.
    false_missing = 0
    for seed in range(repetitions):
        offset = (seed % 5) * 0.015
        chair = Detection("chair", (0.3 + offset, 0.2, 0.55 + offset, 0.7), 0.92)
        cover = Detection("person", (0.25 + offset, 0.17, 0.65 + offset, 0.78), 0.93)
        tracker = RoomObjects()
        frame = _gray(room())
        for hits in [
            [],
            [chair],
            [chair],
            [cover],
            [cover],
            [cover],
            [cover],
            [chair],
            [chair],
        ]:
            false_missing += sum(
                e.type == "vision.object_missing" for e in tracker.update(frame, hits)
            )
    elapsed = time.perf_counter() - elapsed_start
    return {
        "seed_range": [0, repetitions - 1],
        "windows": counts,
        "occluded_object_windows": repetitions,
        "false_missing_events": false_missing,
        "scene_samples": len(durations),
        "detector": "OpenCV; labeled boxes for occlusion",
        "median_processing_ms": round(statistics.median(durations), 3),
        "p95_processing_ms": round(float(np.percentile(durations, 95)), 3),
        "median_motion_latency_frames": statistics.median(observed_latencies)
        if observed_latencies
        else None,
        "estimated_latency_s_at_1hz_from_first_changed_sample": statistics.median(
            observed_latencies
        )
        if observed_latencies
        else None,
        "wall_s": round(elapsed, 3),
        "peak_sampled_rss_mib": round(rss / 1024**2, 2),
        "process_cpu_pct_machine": round(
            (time.process_time() - cpu_start) / elapsed / os.cpu_count() * 100, 2
        ),
        "vlm_calls": 0,
        "cloud_calls": 0,
    }


if __name__ == "__main__":
    print(json.dumps(benchmark(), ensure_ascii=False, indent=2))
