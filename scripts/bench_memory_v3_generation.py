"""Check factual answers with a real CPU-only Ollama model and six synthetic questions."""

import argparse
import http.client
import json
import re
import subprocess
import sys
import tempfile
import time
import unicodedata
from pathlib import Path

from bench_memory_v3 import BASELINE, FIXTURES, REPO, snapshot_sources, worker_env

MODEL = "qwen3:1.7b"
PROMPT = (
    "Answer the question using only the supplied notes. Copy the shortest exact phrase "
    "from the notes that answers it. Return only that phrase, in its original language. "
    "If the notes do not answer the question, return UNKNOWN."
)


def local_request(port, path, data=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        body = json.dumps(data, ensure_ascii=False).encode() if data else None
        conn.request("POST" if data else "GET", path, body, headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Local Ollama returned {response.status} for {path}")
        return json.loads(response.read(256_000))
    finally:
        conn.close()


def tokens(text):
    return re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())


def run(args):
    variants = ["A", "B", "C-live"]
    args.output.parent.mkdir(exist_ok=True, parents=True)
    model = next((m for m in local_request(args.port, "/api/tags")["models"] if m["name"] == MODEL), None)
    if model is None:
        raise ValueError("The local Ollama service must already have qwen3:1.7b installed")
    report = {
        "model": MODEL, "digest": model["digest"], "baseline_revision": BASELINE, "system_prompt": PROMPT,
        "scoring": "Exact sequence of all Unicode word tokens after NFKC + casefold; punctuation ignored.",
        "options": {"num_gpu": 0, "num_thread": 4, "temperature": 0, "seed": 42, "num_predict": 32,
                    "num_ctx": 2048}, "think": False, "paid_model_calls": 0, "paid_cost_usd": 0, "results": {},
    }
    with tempfile.TemporaryDirectory(prefix="agata-generation-bench-") as folder:
        root = Path(folder)
        candidate, baseline, report["working_tree_source_sha256"] = snapshot_sources(root)
        contexts = {}
        for variant in variants:
            scratch = root / variant
            scratch.mkdir()
            destination = scratch / "contexts.json"
            command = [
                sys.executable, str(REPO / "scripts" / "bench_memory_v3.py"),
                "--worker", variant, "--source", str(baseline if variant == "A" else candidate),
                "--scratch", str(scratch), "--contexts-only", str(destination),
            ]
            if variant == "C-live":
                command += ["--tencent-fixture", str(args.tencent_fixture.resolve())]
            subprocess.run(command, check=True, cwd=scratch, env=worker_env(scratch))
            contexts[variant] = json.loads(destination.read_text(encoding="utf-8"))
            print("Prepared synthetic contexts", variant, flush=True)
        # Interleave variants so temperature/hardware/load drifts cannot line up with one whole arm.
        for i in range(len(contexts["A"])):
            for variant in variants:
                case = contexts[variant][i]
                user = json.dumps({"notes": case["context"], "question": case["question"]}, ensure_ascii=False)
                start = time.perf_counter()
                response = local_request(args.port, "/api/chat", {
                    "model": MODEL, "stream": False, "think": False, "keep_alive": "30s", "options": report["options"],
                    "messages": [{"role": "system", "content": PROMPT}, {"role": "user", "content": user}],
                })
                answer = response["message"]["content"].strip()
                case.update(response=answer, correct=tokens(answer) == tokens(case["answer"]),
                            latency_ms=round((time.perf_counter() - start) * 1000, 2),
                            input_tokens=response.get("prompt_eval_count"), output_tokens=response.get("eval_count"))
                report["results"].setdefault(variant, []).append(case)
            print("Scored question", contexts["A"][i]["case"], flush=True)
    report["score"] = {name: {"correct": sum(row["correct"] for row in rows), "total": len(rows)}
                       for name, rows in report["results"].items()}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["score"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=11439)
    parser.add_argument("--tencent-fixture", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=FIXTURES / "results" / "generation.json")
    run(parser.parse_args())
