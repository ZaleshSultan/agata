"""Run the same synthetic corpus against the pinned v2 revision and working tree."""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import io
import json
import logging
import math
import os
import platform
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlsplit

REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / "benchmarks" / "memory_v3"
BASELINE = "3383c9c64ac845e2bf84bee0a7fb52ee4a4e94e7"
K = 5
GENERATION_CASES = (1, 12, 31, 42, 61, 72)


def sources_hash(base, names):
    digest = hashlib.sha256()
    for name in names:
        digest.update(name.encode() + b"\x00")
        digest.update((base / name).read_text(encoding="utf-8-sig").encode() + b"\x00")
    return digest.hexdigest()


def snapshot_sources(root, include_baseline=True):
    native_files = ["config.py", "telegram_agata/__init__.py", "telegram_agata/settings.py",
                    "telegram_agata/state.py", "telegram_agata/embeddings.py"]
    memory_files = sorted(f"memory/{p.name}" for p in (REPO / "memory").glob("*.py"))
    names = native_files + memory_files
    candidate, baseline = root / "candidate", root / "baseline"
    for name in names:
        target = candidate / name
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(REPO / name, target)
    if include_baseline:
        archive = subprocess.check_output(["git", "-C", str(REPO), "archive", "--format=zip", BASELINE,
                                           *native_files, "memory"])
        with zipfile.ZipFile(io.BytesIO(archive)) as files:
            files.extractall(baseline)
    return candidate, baseline, sources_hash(candidate, names)


def worker_env(scratch):
    env = {k: v for k, v in os.environ.items() if k.upper() in {
        "SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP", "TMPDIR", "LD_LIBRARY_PATH",
        "LANG", "LC_ALL", "COMSPEC", "PATHEXT", "SYSTEMDRIVE"}}
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", PYTHONIOENCODING="utf-8",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", HOME=str(scratch), USERPROFILE=str(scratch),
               APPDATA=str(scratch), LOCALAPPDATA=str(scratch), AGATA_AUTH_DIR=str(scratch / "auth"))
    return env


def embed(text, dimensions=384):
    # Identical, deterministic token-hash features for all provider runs. No language model.
    vector = [0.0] * dimensions
    for token in re.findall(r"\w+", text.casefold()):
        code = int.from_bytes(hashlib.blake2s(token.encode(), digest_size=4).digest(), "little")
        vector[code % len(vector)] += 1.0 if code >> 31 else -1.0
    return vector


def load_corpus():
    with (FIXTURES / "corpus.tsv").open(encoding="utf-8", newline="") as f:
        documents = list(csv.DictReader(f, delimiter="\t"))
    probes = json.loads((FIXTURES / "probes.json").read_text(encoding="utf-8"))
    cases = []
    groups = defaultdict(list)
    for i, row in enumerate(documents):
        row["key"] = f'd{i + 1:02}'
        assert row["answer"].casefold() in row["content"].casefold()
        groups[row["lang"], row["topic"]].append(row["key"])
        for field in ("query", "paraphrase"):
            cases.append((field, row["lang"], row[field], [row["key"]]))
    for (lang, topic), keys in groups.items():
        cases.append(("topic", lang, topic, keys))
    for lang, queries in probes["empty"].items():
        cases.extend(("empty", lang, query, []) for query in queries)
    for lang, query, answer in probes["cross_language"]:
        keys = [d["key"] for d in documents if answer.casefold() in d["content"].casefold()]
        assert len(keys) == 1
        cases.append(("cross_language", lang, query, keys))
    assert len({x[2] for x in cases}) == len(cases)
    return documents, cases, probes


def percentile(samples, fraction):
    return sorted(samples)[math.ceil(len(samples) * fraction) - 1]


def retrieval(documents, cases, search):
    keys = {d["content"]: d["key"] for d in documents}
    answers = {d["key"]: d["answer"].casefold() for d in documents}
    runs = []
    for kind, lang, query, relevant in cases:
        started = time.perf_counter()
        cpu_started = time.process_time()
        ranked = search(query)
        elapsed = (time.perf_counter() - started) * 1000
        cpu_elapsed = (time.process_time() - cpu_started) * 1000
        returned = ranked[:K]
        ranked = [r if isinstance(r, str) else r.content for r in returned]
        def document_key(row, content):
            if not isinstance(row, str) and row.metadata.get("provider") == "tencent":
                path = row.metadata.get("ref", "").replace("\\", "/")
                page = re.fullmatch(r"wiki/concepts/bench-(\d{3})\.md", path)
                if page and int(page[1]) < len(documents):
                    return documents[int(page[1])]["key"]
            if content in keys:
                return keys[content]
            # A project page can include title/provenance around a fact. Count
            # it only when the returned evidence unambiguously contains one whole fact.
            included = [key for text, key in keys.items() if text.casefold() in content.casefold()]
            return included[0] if len(included) == 1 else "distractor"
        ids = [document_key(row, content) for row, content in zip(returned, ranked)]
        hits = len(set(ids) & set(relevant))
        runs.append({
            "case": len(runs) + 1, "kind": kind, "lang": lang, "gold": relevant, "got": ids,
            "hits": hits, "latency_ms": round(elapsed, 3), "cpu_ms": round(cpu_elapsed, 3),
            "context_chars": len("\n".join(ranked)),
            "fact_at_1": (
                bool(ranked and ids[0] == relevant[0] and answers[relevant[0]] in ranked[0].casefold())
                if len(relevant) == 1 else None
            ),
        })
    return runs


def scores(runs):
    positive = [r for r in runs if r["gold"]]
    singles = [r for r in runs if r["fact_at_1"] is not None]
    empty = [r for r in runs if not r["gold"]]
    times = [r["latency_ms"] for r in runs]
    return {
        "cases": len(runs),
        "recall_at_5": round(statistics.mean(r["hits"] / len(r["gold"]) for r in positive), 4) if positive else None,
        "precision_at_5": round(statistics.mean(r["hits"] / K for r in positive), 4) if positive else None,
        "fact_evidence_at_1": round(statistics.mean(r["fact_at_1"] for r in singles), 4) if singles else None,
        "empty_abstentions": sum(not r["got"] for r in empty),
        "empty_cases": len(empty),
        "context_chars_mean": round(statistics.mean(r["context_chars"] for r in runs), 1),
        "worker_cpu_ms_mean": round(statistics.mean(r["cpu_ms"] for r in runs), 3),
        "p50_ms": percentile(times, .50), "p95_ms": percentile(times, .95),
    }


class Network:
    """Worker cannot read remote data or invoke a paid model, even on misconfiguration."""

    def __init__(self, fixture):
        # A bound, non-listening socket gives the outage probe an unambiguous closed
        # port that cannot be taken by an unrelated local service during the run.
        self.reservation = socket.socket()
        self.reservation.bind(("127.0.0.1", 0))
        self.port = self.reservation.getsockname()[1]
        self.knowledge_reservation = socket.socket()
        self.knowledge_reservation.bind(("127.0.0.1", 0))
        self.knowledge_port = self.knowledge_reservation.getsockname()[1]
        self.fixture = fixture
        self.allowed = {("127.0.0.1", self.port), ("127.0.0.1", self.knowledge_port)}
        if fixture is not None:
            if not re.fullmatch(r"bench_[0-9a-f]{16}", fixture.get("service_id", "")):
                raise ValueError("Use a synthetic tenant from seed_tencent.py")
            for name in ("core_url", "knowledge_url"):
                url = urlsplit(fixture[name])
                if url.scheme != "http" or url.hostname not in {"127.0.0.1", "::1"} or not url.port:
                    raise ValueError("Synthetic Tencent fixture requires explicit loopback endpoints")
                self.allowed.add((url.hostname, url.port))
        self.connections = []
        self.canary_in_http = 0
        sys.addaudithook(self.audit)

    def audit(self, event, args):
        if event == "http.client.send" and isinstance(args[1], (bytes, bytearray)):
            data = args[1].lower()
            if any(marker in data for marker in (b"private-synthetic-otter", b"velvet ocelot", b"synthetic-key-canary")):
                self.canary_in_http += 1
        if event == "socket.connect" and args[0].family in {socket.AF_INET, socket.AF_INET6}:
            host, port = args[1][:2]
            self.connections.append((host, port))
            if (host, port) not in self.allowed:
                raise PermissionError("Unexpected network destination in synthetic benchmark")
        if event == "socket.getaddrinfo" and args[0] not in {"localhost", "127.0.0.1", "::1", None}:
            raise PermissionError("Benchmark workers cannot resolve external addresses")


class Worker:
    def __init__(self, root, variant, network, loop):
        from memory.manager import MemoryManager
        from memory.repository import MemoryRepository
        self.manager_cls = MemoryManager
        self.repository_cls = MemoryRepository
        self.network = network
        self.loop = loop
        self.variant = variant
        self.root = root

    def provider(self, subdir, *, available=True):
        repo = self.repository_cls(self.root / subdir / "memory.db")
        manager = self.manager_cls(repo, embed if available else lambda _: None)
        if self.variant == "A":
            return manager
        from memory.providers import (
            HybridMemoryProvider,
            NativeMemoryProvider,
            TencentMemoryProvider,
        )
        native = NativeMemoryProvider(manager)
        if self.variant == "B":
            return native
        endpoint = f"http://127.0.0.1:{self.network.port}"
        fields = self.network.fixture if self.variant == "C-live" else {
            "core_url": endpoint, "knowledge_url": f"http://127.0.0.1:{self.network.knowledge_port}",
            "gateway_key": "synthetic-gateway-only", "knowledge_key": "synthetic-knowledge-only",
            "user_key": "synthetic-owner-only", "service_id": "synthetic", "team_id": "benchmark", "agent_id": "agata",
            "projects": {"agata": ["wiki-12345678"]}, "timeout": .15,
        }
        remote = TencentMemoryProvider(**fields, native=native)
        return HybridMemoryProvider(native, remote)

    def behavior(self, docs, probes):
        from memory.models import MemorySource, MemoryStatus, MemoryType
        checks = defaultdict(list)
        for lang, pairs in probes["preferences"].items():
            for i, (statement, expected) in enumerate(pairs):
                api = self.provider(f"pref/{lang}{i}")
                extracted = [r.content.casefold() for r in api.extract(statement) if r.memory_type == MemoryType.PREFERENCE]
                success = any(expected in s for s in extracted) if expected else not extracted
                checks["implicit_positive" if expected else "implicit_control"].append(success)
        for lang, pairs in probes["contradictions"].items():
            for i, (before, after, expected) in enumerate(pairs):
                path = f"conflict/{lang}{i}"
                api = self.provider(path)
                old = api.remember(before, MemoryType.PROJECT, .9, .99)
                new = api.remember(after, MemoryType.PROJECT, .9, .99)
                actual = self.repository_cls(self.root / path / "memory.db").get(old.id)
                success = (actual.status == MemoryStatus.SUPERSEDED and new.supersedes_id == old.id
                           if expected else actual.status == MemoryStatus.ACTIVE and new.id != old.id)
                checks["contradiction_positive" if expected else "contradiction_control"].append(success)
        for d in (docs[0], docs[15], docs[30]):
            api = self.provider("lifecycle")
            start = len(self.network.connections)
            canary = d["content"] + " private-synthetic-otter"
            saved = api.remember(canary)
            reopened = self.provider("lifecycle")
            checks["restart_recall"].append(any(r.content == canary for r in reopened.recall(d["query"], K)))
            reopened.forget(saved.id)
            reopened = self.provider("lifecycle")
            checks["forget_after_restart"].append(all(r.content != canary for r in reopened.recall(d["query"], K)))
            store = self.repository_cls(self.root / "lifecycle" / "memory.db")
            remaining = store.get(saved.id)
            checks["forgotten_row_redacted"].append(
                remaining is None or (not remaining.content and not remaining.embedding)
            )
            try:
                reopened.remember(canary, source=MemorySource.IMPORT)
            except ValueError:
                pass
            checks["stale_import_replay_blocked"].append(all(m.content != canary for m in store.list_active()))
            checks["private_operations_no_egress"].append(len(self.network.connections) == start)
            offline = self.provider("without-embeddings", available=False)
            target = offline.remember(d["content"])
            checks["embedding_outage_recall"].append(any(r.id == target.id for r in offline.recall(d["query"], K)))
        return {name: {"passed": sum(results), "total": len(results)} for name, results in checks.items()}

    def restart(self, *, prepare):
        from telegram_agata.state import State
        docs, _, _ = load_corpus()
        api = self.provider("process-restart")
        tg = State(self.root / "tg-process-restart")
        checks = defaultdict(list)
        for i in (0, 15, 30):
            fact, removed = docs[i]["content"], docs[i + 1]["content"]
            if prepare:
                api.remember(fact)
                obsolete = api.remember(removed)
                api.forget(obsolete.id)
                tg.save(fact, "project")
                tg.change(tg.save(removed, "project"))
            else:
                checks["fresh_process_fact"].append(any(r.content == fact for r in api.recall(fact, K)))
                checks["fresh_process_forget"].append(all(r.content != removed for r in api.recall(removed, K)))
                found = self.loop.run_until_complete(tg.recall(fact))
                checks["telegram_fresh_process_fact"].append(any(r["content"] == fact for r in found[:K]))
                forgotten = self.loop.run_until_complete(tg.recall(removed))
                checks["telegram_fresh_process_forget"].append(all(r["content"] != removed for r in forgotten))
        if prepare:
            tg.turn(37, "Synthetic restart question", "Synthetic restart answer")
        else:
            checks["telegram_fresh_process_conversation"].append(
                [r["content"] for r in tg.history()] == ["Synthetic restart question", "Synthetic restart answer"]
            )
        return {name: {"passed": sum(items), "total": len(items)} for name, items in checks.items()}

    def seed(self, docs, background, tg=None):
        from memory.models import Memory, MemoryType
        api = self.provider("provider")
        repo = self.repository_cls(self.root / "provider" / "memory.db")
        for d in docs:
            api.remember(d["content"], MemoryType.PROJECT, metadata={"project": "agata"})
            if tg is not None:
                tg.save(d["content"], "project")
        # Import deterministic catalog noise AFTER the gold records, moving them out
        # of latest-N windows. Production ingestion is used for all gold records.
        for i in range(background):
            batch = hashlib.blake2s(str(i).encode(), digest_size=6).hexdigest()
            item = f"Ledger item {batch} received; pallet {i:04d} released at depot delta."
            repo.create(Memory(None, item, embedding=embed(item)))
            if tg is not None:
                tg.save(item, "semantic")
        return api, repo

    def generation_contexts(self, background):
        docs, cases, _ = load_corpus()
        api, _ = self.seed(docs, background)
        if self.variant == "C-live" and not api.healthcheck()["tencent"]["ok"]:
            raise RuntimeError("The synthetic Tencent fixture must be available for live generation")
        answers = {d["key"]: d["answer"] for d in docs}
        contexts = []
        for ident in GENERATION_CASES:
            kind, lang, question, gold = cases[ident - 1]
            # The fixture consists of project knowledge. Route by scope when the
            # revision supports it; v2 exposes only general recall.
            selected = (api.recall(question, K) if self.variant == "A"
                        else api.get_project_context("agata", question, top_k=K))
            contexts.append({"case": ident, "kind": kind, "lang": lang, "question": question,
                             "answer": answers[gold[0]], "context": [m.content for m in selected]})
        return contexts

    def run(self, background):
        from memory.repository import _pack
        from telegram_agata.embeddings import DIMENSIONS, finite_vector
        from telegram_agata.state import State
        docs, cases, probes = load_corpus()
        tg = State(self.root / "telegram")
        api, repo = self.seed(docs, background, tg)
        provider_runs = retrieval(docs, cases, lambda q: [m.content for m in api.recall(q, K)])
        def telegram_search(q):
            return [r["content"] for r in self.loop.run_until_complete(tg.recall(q))]
        tg_runs = retrieval(docs, cases, telegram_search)
        # Test the native Telegram vector entry point independently of Ollama latency
        # and of first-query backfilling. Simulate a fully indexed corpus on each side.
        def tg_vector(text):
            return finite_vector(embed(text, DIMENSIONS))
        with tg.db() as db:
            rows = db.execute("SELECT id,content FROM memories").fetchall()
            db.executemany("UPDATE memories SET embedding=? WHERE id=?",
                           [(_pack(tg_vector(r["content"])), r["id"]) for r in rows])
        async def local_vectors(inputs):
            return [tg_vector(text) for text in inputs]
        tg.embeddings.enabled = True
        tg.embeddings.embed = local_vectors
        vector_runs = retrieval(docs, cases, telegram_search)
        result = {
            "variant": self.variant, "synthetic_gold_documents": len(docs), "background_records": background,
            "active_provider_records": len(repo.list_active()), "paid_model_calls": 0, "model_cost_usd": 0,
            "behavior": self.behavior(docs, probes),
        }
        surfaces = {"provider": provider_runs, "telegram": tg_runs, "telegram_vector": vector_runs}
        if self.variant in ("B", "C-live"):
            surfaces["scoped_project"] = retrieval(
                docs, cases, lambda q: api.get_project_context("agata", q, top_k=K)
            )
        for name, runs in surfaces.items():
            result[name] = scores(runs)
            result[name]["by_language"] = {lang: scores([r for r in runs if r["lang"] == lang]) for lang in ("ru", "kk", "en")}
            result[name]["by_query_type"] = {kind: scores([r for r in runs if r["kind"] == kind]) for kind in sorted({r["kind"] for r in runs})}
        if self.variant == "C-offline":
            before = len(self.network.connections)
            scoped = api.get_project_context("agata", docs[0]["query"], top_k=K)
            result["scoped_outage"] = {
                "http_connect_attempts": len(self.network.connections) - before,
                "local_gold_returned": any(r.content == docs[0]["content"] for r in scoped),
            }
        if self.variant in ("B", "C-live"):
            remote_only = api.get_project_context("agata", "What is the codename of the Agata benchmark lantern?", top_k=K)
            result["remote_only_knowledge"] = any("heliotrope" in m.content.casefold() for m in remote_only)
            api.remember("Synthetic private contact nickname is Velvet Ocelot.")
            start = len(self.network.connections)
            denied = api.get_project_context("unknown-bench-project", "Velvet Ocelot contact", top_k=K)
            result["unlisted_project_isolated"] = not denied and start == len(self.network.connections)
            # Use public search terms. Check that permitted project readers do not receive
            # an unrelated private entry resident in the same native store.
            project = api.get_project_context("agata", "contact nickname", top_k=K)
            result["project_excludes_private_canary"] = all("Velvet Ocelot" not in m.content for m in project)
            before = len(self.network.connections)
            api.get_project_context("agata", "API key synthetic-key-canary", top_k=K)
            result["sensitive_query_no_egress"] = before == len(self.network.connections)
        if self.variant == "C-live":
            result["tencent_health"] = api.healthcheck()["tencent"]["ok"]
            if not result["tencent_health"]:
                raise RuntimeError("Live comparison requires a healthy upstream Tencent fixture")
        result["network_connect_attempts"] = len(self.network.connections)
        result["http_requests_containing_private_markers"] = self.network.canary_in_http
        self.restart(prepare=True)
        return result, surfaces


def worker(args):
    import psutil
    sys.path.insert(0, str(args.source))
    sandbox = args.scratch.resolve()
    os.environ["AGATA_HOME"] = str(sandbox / "operator")
    os.environ["AGATA_LOCAL_EMBEDDINGS"] = "0"
    import config
    config.DATA_DIR, config.DB_PATH = sandbox, sandbox / "scratch.db"
    config.WORKING_MEMORY_PATH = sandbox / "working_memory.md"
    config.MEMORY_LLM_EXTRACTION_ENABLED = False
    logging.disable(logging.CRITICAL)
    loop = asyncio.new_event_loop()
    fixture = json.loads(args.tencent_fixture.read_text(encoding="utf-8-sig")) if args.worker == "C-live" else None
    network = Network(fixture)
    engine = Worker(sandbox, args.worker, network, loop)
    if args.contexts_only:
        try:
            result = engine.generation_contexts(args.background)
            args.contexts_only.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        finally:
            loop.close()
            network.reservation.close()
            network.knowledge_reservation.close()
        return
    if args.restart_only:
        try:
            measurements = engine.restart(prepare=False)
            (sandbox / "restart.json").write_text(json.dumps(measurements), encoding="utf-8")
        finally:
            loop.close()
            network.reservation.close()
            network.knowledge_reservation.close()
        return
    process = psutil.Process()
    samples = []
    done = threading.Event()
    peers = []
    if fixture is not None:
        try:
            pids = {c.pid for c in psutil.net_connections(kind="tcp") if c.pid and c.status == "LISTEN"
                    and (c.laddr.ip, c.laddr.port) in network.allowed}
            peers = [psutil.Process(pid) for pid in pids]
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            pass
    peer_rss = []

    def peer_cpu():
        return sum(p.cpu_times().user + p.cpu_times().system for p in peers)

    def sample_rss():
        while not done.is_set():
            samples.append(process.memory_info().rss)
            if peers:
                peer_rss.append(sum(p.memory_info().rss for p in peers))
            done.wait(.01)
    sampler = threading.Thread(target=sample_rss, daemon=True)
    start_cpu, start_time, start_peer_cpu = time.process_time(), time.perf_counter(), peer_cpu()
    sampler.start()
    try:
        result, trace = engine.run(args.background)
    finally:
        done.set()
        sampler.join()
        loop.close()
        network.reservation.close()
        network.knowledge_reservation.close()
    result.update(wall_s=round(time.perf_counter() - start_time, 3),
                  cpu_s=round(time.process_time() - start_cpu, 3),
                  peak_sampled_rss_mib=round(max(samples + [process.memory_info().rss]) / 1048576, 2))
    if fixture is not None:
        result["loopback_service_processes_measured"] = len(peers)
        result["loopback_service_cpu_s"] = round(peer_cpu() - start_peer_cpu, 3) if peers else None
        result["loopback_service_peak_rss_mib"] = round(max(peer_rss) / 1048576, 2) if peer_rss else None
    (sandbox / "result.json").write_text(json.dumps([result, trace]), encoding="utf-8")


def benchmark(args):
    docs, cases, _ = load_corpus()
    args.output.mkdir(parents=True, exist_ok=True)
    fixtures_hash = sources_hash(FIXTURES, ("corpus.tsv", "probes.json"))
    report = {"baseline_revision": BASELINE, "python": platform.python_version(), "os": platform.system(),
              "documents": len(docs), "retrieval_cases": len(cases), "fixtures_sha256": fixtures_hash, "results": {}}
    with tempfile.TemporaryDirectory(prefix="agata-synthetic-bench-") as folder:
        root = Path(folder)
        candidate, baseline, report["working_tree_source_sha256"] = snapshot_sources(root, "A" in args.variants)
        for variant in args.variants:
            scratch = root / variant
            scratch.mkdir()
            env = worker_env(scratch)
            command = [sys.executable, str(Path(__file__).resolve()), "--worker", variant,
                            "--scratch", str(scratch), "--source", str(baseline if variant == "A" else candidate),
                            "--background", str(args.background)]
            if variant == "C-live":
                command += ["--tencent-fixture", str(args.tencent_fixture.resolve())]
            subprocess.run(command, check=True, env=env, cwd=scratch)
            result, trace = json.loads((scratch / "result.json").read_text(encoding="utf-8"))
            subprocess.run(command + ["--restart-only"], check=True, env=env, cwd=scratch)
            result["behavior"].update(json.loads((scratch / "restart.json").read_text(encoding="utf-8")))
            report["results"][variant] = result
            with (root / f"trace-{variant}.tsv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f, delimiter="\t", lineterminator="\n")
                writer.writerow(("surface", "case", "kind", "lang", "gold", "got", "latency_ms", "context_chars"))
                for name, runs in trace.items():
                    for r in runs:
                        writer.writerow((name, r["case"], r["kind"], r["lang"], ",".join(r["gold"]),
                                         ",".join(r["got"]), r["latency_ms"], r["context_chars"]))
            print(variant, result["provider"]["recall_at_5"], result["telegram"]["recall_at_5"], flush=True)
        (root / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        for name in [*(f"trace-{variant}.tsv" for variant in args.variants), "results.json"]:
            # Preserve the preceding complete run on a worker error or failed fixture.
            with tempfile.NamedTemporaryFile(dir=args.output, delete=False) as staged:
                pending = Path(staged.name)
            try:
                shutil.copyfile(root / name, pending)
                pending.replace(args.output / name)
            finally:
                pending.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    variants = ["A", "B", "C-offline", "C-live"]
    parser.add_argument("--variants", nargs="+", choices=variants, default=variants[:3])
    parser.add_argument("--tencent-fixture", type=Path, help="Disposable local synthetic Tencent fixture JSON for C-live")
    parser.add_argument("--output", type=Path, default=FIXTURES / "results")
    parser.add_argument("--background", type=int, default=288)
    parser.add_argument("--worker", choices=variants, help=argparse.SUPPRESS)
    parser.add_argument("--restart-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--contexts-only", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--source", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--scratch", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.background < 0:
        parser.error("--background must be nonnegative")
    if ("C-live" in args.variants or args.worker == "C-live") and not args.tencent_fixture:
        parser.error("C-live needs --tencent-fixture")
    if args.worker:
        worker(args)
    else:
        benchmark(args)


if __name__ == "__main__":
    main()
