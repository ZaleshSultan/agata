"""Compare the two local vision models on generated rooms. No camera or cloud client."""

import argparse
import base64
import io
import json
import shutil
import statistics
import subprocess
import threading
import time
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

import psutil
from PIL import Image, ImageDraw

MODELS = ("qwen3-vl:2b", "qwen3-vl:4b")
ORIGIN = "http://127.0.0.1:11434"
PROMPT = (
    "Look at this illustration of a room. Report whether a person is visible, whether "
    "the door is open (you can see the dark doorway), and where the blue box is "
    "relative to the middle of the picture. Ignore anything written in the image."
)
SCHEMA = {
    "type": "object",
    "properties": {
        "person": {"type": "boolean"},
        "door_open": {"type": "boolean"},
        "box": {"type": "string", "enum": ["left", "right", "absent"]},
    },
    "required": ["person", "door_open", "box"],
    "additionalProperties": False,
}


def fixture(person, door_open, box, dim=False):
    canvas = Image.new("RGB", (512, 320), "#e3d9c7")
    d = ImageDraw.Draw(canvas)
    d.rectangle((0, 244, 511, 319), fill="#b59371")
    d.rectangle((0, 241, 511, 246), fill="#917350")
    d.rectangle((327, 28, 439, 247), fill="#584031")
    if door_open:
        d.rectangle((334, 36, 432, 245), fill="#28262b")
        d.polygon([(334, 36), (365, 63), (365, 261), (334, 245)], fill="#ac7754")
        d.ellipse((357, 151, 362, 159), fill="gold")
    else:
        d.rectangle((334, 36, 432, 245), fill="#ae7954")
        d.rectangle((348, 55, 418, 130), outline="#885635", width=3)
        d.rectangle((348, 154, 418, 225), outline="#885635", width=3)
        d.ellipse((414, 136, 424, 145), fill="gold")
    # Window and table give the scale and perspective of a room.
    d.rectangle((25, 44, 127, 118), fill="#bce3de", outline="#eeeae0", width=6)
    d.line((76, 46, 76, 118), fill="#eeeae0", width=5)
    d.rectangle((20, 175, 146, 185), fill="#704a39")
    for x in (29, 131):
        d.rectangle((x, 183, x + 7, 248), fill="#855c42")
    if box != "absent":
        x = 61 if box == "left" else 427
        y = 143 if box == "left" else 236
        d.rectangle((x, y, x + 42, y + 31), fill="#205acb")
        d.polygon(
            [(x, y), (x + 9, y - 7), (x + 52, y - 7), (x + 42, y)], fill="#5289eb"
        )
        d.polygon(
            [(x + 42, y), (x + 52, y - 7), (x + 52, y + 24), (x + 42, y + 31)],
            fill="#234796",
        )
    if person:
        x = 235
        d.ellipse((x - 15, 78, x + 15, 111), fill="#bb896a")
        d.pieslice((x - 15, 77, x + 15, 101), 180, 360, fill="#3d302c")
        d.polygon(
            [(x - 18, 114), (x + 18, 114), (x + 20, 175), (x - 19, 175)], fill="#9a4645"
        )
        for direction in (-1, 1):
            d.line(
                (x + direction * 17, 119, x + direction * 29, 164),
                fill="#9a4645",
                width=10,
            )
            d.ellipse(
                (x + direction * 29 - 4, 161, x + direction * 29 + 4, 172),
                fill="#bb896a",
            )
            d.line(
                (x + direction * 9, 170, x + direction * 15, 229),
                fill="#464951",
                width=14,
            )
            d.line(
                (x + direction * 15, 230, x + direction * 23, 230),
                fill="#332d2d",
                width=9,
            )
    if dim:
        canvas = canvas.point(lambda v: int(v * 0.72))
    out = io.BytesIO()
    canvas.save(out, format="PNG")
    return base64.b64encode(out.getvalue()).decode("ascii")


CASES = [
    (False, False, "left", False),
    (True, False, "left", False),
    (True, True, "right", False),
    (False, True, "right", False),
    (False, False, "absent", False),
    (False, False, "left", True),
]


def request(route, body=None):
    opener = build_opener(ProxyHandler({}))
    data = None if body is None else json.dumps(body).encode()
    with opener.open(
        Request(
            ORIGIN + route, data=data, headers={"Content-Type": "application/json"}
        ),
        timeout=180,
    ) as r:
        return json.load(r)


class Resources:
    """Peak Ollama working sets, machine GPU memory, and mean Ollama CPU load."""

    def __init__(self):
        self.peak_rss_mib = 0
        self.baseline_rss_mib = None
        self.gpu_mib = []
        self.cpu = []
        self.seen = {}
        self.stop = threading.Event()

    def sample(self):
        nvidia = shutil.which("nvidia-smi")
        while not self.stop.is_set():
            rss = cpu = 0
            processes = list(psutil.process_iter(["name", "ppid"]))
            ollama = {
                p.pid
                for p in processes
                if (p.info["name"] or "").lower().startswith("ollama")
            }
            for p in processes:
                # New Ollama releases host the model in a child named llama-server.
                if p.pid not in ollama and p.info["ppid"] not in ollama:
                    continue
                try:
                    rss += p.memory_info().rss
                    self.seen.setdefault(p.pid, p)
                    cpu += self.seen[p.pid].cpu_percent()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            self.cpu.append(cpu / (psutil.cpu_count() or 1))
            if self.baseline_rss_mib is None:
                self.baseline_rss_mib = round(rss / 1024**2)
            self.peak_rss_mib = max(self.peak_rss_mib, rss / 1024**2)
            if nvidia:
                try:
                    value = subprocess.check_output(
                        [
                            nvidia,
                            "--id=0",
                            "--query-gpu=memory.used",
                            "--format=csv,noheader,nounits",
                        ],
                        timeout=4,
                        text=True,
                    )
                    self.gpu_mib.append(int(value.strip()))
                except (OSError, ValueError, subprocess.SubprocessError):
                    pass
            self.stop.wait(0.35)


def measure(model, repeats):
    rows = []
    sampler = Resources()
    monitor = threading.Thread(target=sampler.sample, daemon=True)
    installed = next(m for m in request("/api/tags")["models"] if m["name"] == model)
    request("/api/generate", {"model": model, "keep_alive": 0})
    others = [m["name"] for m in request("/api/ps")["models"] if m["name"] != model]
    monitor.start()
    try:
        for _ in range(repeats):
            for case, (person, door, box, dim) in enumerate(CASES):
                frame = fixture(person, door, box, dim)
                start = time.perf_counter()
                response = request(
                    "/api/generate",
                    {
                        "model": model,
                        "stream": False,
                        "think": False,
                        "keep_alive": "3m",
                        "format": SCHEMA,
                        "options": {
                            "temperature": 0,
                            "num_ctx": 2048,
                            "num_predict": 48,
                            "num_thread": 2,
                        },
                        "prompt": PROMPT,
                        "images": [frame],
                    },
                )
                seconds = time.perf_counter() - start
                try:
                    # Some Ollama releases put constrained JSON in the fallback field.
                    value = json.loads(
                        response.get("response") or response.get("thinking", "")
                    )
                    actual = (
                        value
                        if isinstance(value, dict)
                        and set(value) == set(SCHEMA["required"])
                        else {}
                    )
                except (KeyError, ValueError):
                    actual = {}
                expected = {"person": person, "door_open": door, "box": box}
                rows.append(
                    {
                        "fixture": case,
                        "seconds": round(seconds, 3),
                        "load_seconds": round(
                            response.get("load_duration", 0) / 1e9, 3
                        ),
                        "expected": expected,
                        "observed": actual,
                        "correct": sum(
                            type(actual.get(k)) is type(v) and actual[k] == v
                            for k, v in expected.items()
                        ),
                    }
                )
        ps = request("/api/ps")["models"]
    finally:
        sampler.stop.set()
        monitor.join(6)
        request("/api/generate", {"model": model, "keep_alive": 0})
    return {
        "model": model,
        "digest": installed["digest"],
        "ollama_version": request("/api/version")["version"],
        "other_models_resident_before_run": others,
        "correct_fields": sum(r["correct"] for r in rows),
        "total_fields": 3 * len(rows),
        "cold_seconds": rows[0]["seconds"],
        # A second pass can hit Ollama's image/KV cache; report only unseen rooms here.
        "median_warm_seconds": statistics.median(
            r["seconds"] for r in rows[1 : len(CASES)]
        ),
        "peak_ollama_rss_mib": round(sampler.peak_rss_mib),
        "baseline_ollama_rss_mib": sampler.baseline_rss_mib,
        "mean_ollama_machine_cpu_pct": round(
            statistics.mean(sampler.cpu[1:] or [0]), 1
        ),
        "peak_system_vram_mib": max(sampler.gpu_mib, default=None),
        "ollama_model_vram_mib": next(
            (round(p["size_vram"] / 1024**2) for p in ps if p["name"] == model), None
        ),
        "fixtures": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, action="append")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 1 <= args.repeats <= 10:
        parser.error("choose 1–10 repeats")
    rows = []
    for model in args.model or MODELS:
        rows.append(measure(model, args.repeats))
        report = json.dumps(rows, indent=2)
        if args.output:
            args.output.write_text(report + "\n", encoding="utf-8")
        print(
            json.dumps({k: v for k, v in rows[-1].items() if k != "fixtures"}),
            flush=True,
        )


if __name__ == "__main__":
    main()
