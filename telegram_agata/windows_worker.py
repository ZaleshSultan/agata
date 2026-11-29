"""Windows background lifecycle. Operational logs contain only fixed event names and UTC."""

import argparse
import asyncio
import json
import logging
import os
import sys
import time
import uuid
from contextlib import redirect_stderr, redirect_stdout, suppress
from datetime import UTC, datetime
from pathlib import Path

from filelock import FileLock, Timeout


class RetryLater(Exception):
    def __init__(self, delay=0):
        self.delay = delay


class NeedsSetup(Exception):
    pass


class SessionInUse(Exception):
    pass


def stamp():
    return datetime.now(UTC).isoformat(timespec="seconds")


class WorkerState:
    def __init__(self, home):
        self.directory = Path(home) / "windows-worker"
        self.path = self.directory / "status.json"
        self.guard = self.directory / "worker.lock"
        self.metadata_guard = self.directory / "status.lock"

    def read(self):
        if not self.path.is_file():
            return {}
        with FileLock(self.metadata_guard, timeout=5):
            try:
                value = json.loads(self.path.read_text(encoding="utf8"))
                return value if isinstance(value, dict) else {}
            except (OSError, ValueError):
                return {}

    def locked(self):
        if not self.guard.exists():
            return False
        try:
            with FileLock(self.guard, timeout=0):
                return False
        except Timeout:
            return True

    def status(self):
        active = self.locked()
        state = self.read()
        value = state.get("state", "starting" if active else "stopped")
        if not active and value in {"starting", "running", "recovering", "stopping"}:
            value = "interrupted"
        return {
            "state": value,
            "worker_active": active,
            "updated_utc": state.get("time"),
        }

    def write(self, run_id, event):
        if event not in {
            "starting",
            "running",
            "recovering",
            "stopping",
            "stopped",
            "session_in_use",
            "setup_required",
            "failed",
        }:
            raise ValueError("unknown operational event")
        when = stamp()
        with FileLock(self.metadata_guard, timeout=5):
            tmp = self.directory / "status.tmp"
            tmp.write_text(
                json.dumps({"state": event, "time": when, "run": run_id}),
                encoding="utf8",
            )
            tmp.replace(self.path)
        events = self.directory / "events.log"
        with suppress(OSError):
            if events.exists() and events.stat().st_size > 65536:
                events.replace(events.with_suffix(".old"))
            with events.open("a", encoding="ascii") as log:
                log.write(f"{when} {event}\n")

    def stop_file(self, run_id):
        # Locally generated run identifier scopes a stop request to one instance.
        if len(run_id) != 32 or not all(c in "0123456789abcdef" for c in run_id):
            raise ValueError("Invalid worker state")
        return self.directory / f"stop-{run_id}"

    def stop(self, timeout=35):
        if not self.locked():
            return True
        deadline = time.monotonic() + timeout
        while self.locked() and time.monotonic() < deadline:
            run_id = None
            with FileLock(self.directory / "startup.lock", timeout=5):
                state = self.read()
                if (
                    self.locked()
                    and state.get("run")
                    and state.get("state")
                    in {"starting", "running", "recovering", "stopping"}
                ):
                    run_id = state["run"]
                    self.stop_file(run_id).touch()
            if run_id:
                while (
                    self.locked()
                    and self.read().get("run") == run_id
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.15)
                return not self.locked() or self.read().get("run") != run_id
            time.sleep(0.1)
        return not self.locked()


async def run_telegram(on_ready):
    from .settings import load_settings

    load_settings()
    repo = Path(
        os.getenv("AGATA_KUNI_DIR", Path(__file__).resolve().parents[2] / "kuni")
    ).resolve()
    if not (repo / "agata_transport" / "__main__.py").is_file():
        raise NeedsSetup
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from agata_transport.__main__ import main as telegram
    from agata_transport.native import TelegramError
    from agata_transport.session import SessionBusy
    from .cognitive import sleep_worker

    maintenance = asyncio.create_task(sleep_worker())
    try:
        await telegram("run", on_ready=on_ready)
    except SessionBusy:
        raise SessionInUse from None
    except TelegramError as exc:
        if exc.code == 429:
            raise RetryLater(exc.retry_after) from None
        if exc.code >= 500:
            raise RetryLater from None
        raise NeedsSetup from None
    except (TimeoutError, ConnectionError):
        raise RetryLater from None
    except (ValueError, FileNotFoundError, PermissionError, ImportError):
        raise NeedsSetup from None
    finally:
        maintenance.cancel()
        await asyncio.gather(maintenance, return_exceptions=True)


async def supervise(state, run_transport=run_telegram, *, base_delay=3):
    state.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock = FileLock(state.guard)
    run_id = uuid.uuid4().hex
    try:
        with FileLock(state.directory / "startup.lock", timeout=5):
            lock.acquire(timeout=0)
            try:
                state.write(run_id, "starting")
            except Exception:
                lock.release()
                raise
    except Timeout:
        return 0
    signal = state.stop_file(run_id)

    def ready():
        state.write(run_id, "running")

    async def cycle():
        failures = 0
        while True:
            if failures:
                state.write(run_id, "starting")
            try:
                await run_transport(ready)
            except RetryLater as error:
                delay = max(error.delay, min(300, base_delay * 2 ** min(failures, 8)))
                failures += 1
                state.write(run_id, "recovering")
                await asyncio.sleep(delay)
                continue
            except SessionInUse:
                state.write(run_id, "session_in_use")
                return 0
            except (
                NeedsSetup,
                ValueError,
                ImportError,
                PermissionError,
                FileNotFoundError,
            ):
                state.write(run_id, "setup_required")
                return 0
            state.write(run_id, "stopped")
            return 0

    async def watch_stop():
        while not signal.exists():
            await asyncio.sleep(0.25)

    worker = asyncio.create_task(cycle())
    stop = asyncio.create_task(watch_stop())
    try:
        done, _ = await asyncio.wait(
            (worker, stop), return_when=asyncio.FIRST_COMPLETED
        )
        if stop in done:
            state.write(run_id, "stopping")
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
            state.write(run_id, "stopped")
            return 0
        return worker.result()
    except Exception:  # noqa: BLE001 - this outer boundary records only a fixed crash event
        # Task Scheduler retries a genuine crash; do not expose third-party error strings.
        state.write(run_id, "failed")
        return 1
    finally:
        stop.cancel()
        worker.cancel()
        await asyncio.gather(stop, worker, return_exceptions=True)
        signal.unlink(missing_ok=True)
        lock.release()


def run_hidden(state, run_transport=run_telegram, *, base_delay=3):
    # Only the fixed event vocabulary is persisted. Suppress native and SDK output.
    logging.disable(logging.CRITICAL)
    with (
        open(os.devnull, "w", encoding="utf8") as null,
        redirect_stdout(null),
        redirect_stderr(null),
    ):
        return asyncio.run(supervise(state, run_transport, base_delay=base_delay))


def main():
    parser = argparse.ArgumentParser(description="AGATA Windows background process")
    parser.add_argument("action", choices=("serve", "status", "stop"))
    parser.add_argument("--data-home", type=Path, required=True)
    args = parser.parse_args()
    root = args.data_home.expanduser().resolve()
    state = WorkerState(root)
    if args.action == "status":
        print(json.dumps(state.status(), ensure_ascii=True))
        return 0
    if args.action == "stop":
        return 0 if state.stop() else 2
    os.environ["AGATA_HOME"] = str(root)
    os.umask(0o077)
    return run_hidden(state)


if __name__ == "__main__":
    raise SystemExit(main())
