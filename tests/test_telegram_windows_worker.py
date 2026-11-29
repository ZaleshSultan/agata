"""Process-level lifecycle checks. No Telegram client, network or Task Scheduler registration."""

import os
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import ExitStack
from pathlib import Path

from telegram_agata.windows_worker import WorkerState

KUNI = Path(__file__).resolve().parents[2] / "kuni"
FIXTURE = """
import asyncio, logging, os, sys
from pathlib import Path
from agata_transport.session import session_lock
from telegram_agata.windows_worker import RetryLater, WorkerState, run_hidden
folder=Path(sys.argv[1])
calls=0
async def transport(ready):
    global calls
    calls+=1
    with session_lock(folder/'telegram'):
        print('TEST-PRIVATE-CONTENT')
        print('TEST-PRIVATE-CONTENT',file=sys.stderr)
        logging.warning('TEST-PRIVATE-CONTENT')
        if calls==1:
            raise RetryLater(.02)
        ready()
        try:
            while True:
                await asyncio.sleep(.05)
                if (folder/'fixture-crash').is_file():
                    os._exit(23)
        finally:
            (folder/'fixture-clean-close').touch()
raise SystemExit(run_hidden(WorkerState(folder),transport,base_delay=.02))
"""


@unittest.skipUnless(
    (KUNI / "agata_transport").is_dir(), "set up the companion Kuni checkout"
)
class WorkerLifecycle(unittest.TestCase):
    def await_running(self, state, child):
        deadline = time.monotonic() + 12
        while time.monotonic() < deadline:
            self.assertIsNone(child.poll())
            if state.status()["state"] == "running":
                return
            time.sleep(0.05)
        self.fail("synthetic transport did not reach ready")

    def test_real_process_stop_exclusion_and_crash_recovery(self):
        with ExitStack() as stack:
            temp = stack.enter_context(tempfile.TemporaryDirectory())
            root = Path(temp)
            state = WorkerState(root)
            env = dict(
                os.environ,
                PYTHONPATH=os.pathsep.join(
                    [str(KUNI), str(Path(__file__).resolve().parents[1])]
                ),
            )
            cmd = [sys.executable, "-c", FIXTURE, temp]

            def launch():
                child = subprocess.Popen(
                    cmd,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                stack.callback(child.stdout.close)
                stack.callback(child.stderr.close)
                stack.callback(self.stop_fixture, child, state, root)
                return child

            first = launch()
            self.await_running(state, first)
            duplicate = launch()
            output = duplicate.communicate(timeout=10)
            self.assertEqual((b"", b""), output)
            self.assertEqual(0, duplicate.returncode)
            self.assertTrue(state.status()["worker_active"])
            lock_test = """import sys
from pathlib import Path
from agata_transport.session import session_lock,SessionBusy
try:
    with session_lock(Path(sys.argv[1])/'telegram'):
        raise SystemExit(3)
except SessionBusy:
    pass
"""
            subprocess.run(
                [sys.executable, "-c", lock_test, temp],
                env=env,
                check=True,
                capture_output=True,
                timeout=8,
            )
            self.assertTrue(state.stop(timeout=8))
            self.assertEqual((b"", b""), first.communicate(timeout=8))
            self.assertTrue((root / "fixture-clean-close").exists())
            self.assertEqual("stopped", state.status()["state"])
            events = (state.directory / "events.log").read_text(encoding="ascii")
            self.assertIn("recovering", events)
            self.assertNotIn("TEST-PRIVATE-CONTENT", events + state.path.read_text())
            second = launch()
            self.await_running(state, second)
            (root / "fixture-crash").touch()
            self.assertEqual(23, second.wait(timeout=8))
            self.assertEqual("interrupted", state.status()["state"])
            (root / "fixture-crash").unlink()
            recovered = launch()
            self.await_running(state, recovered)
            self.assertTrue(state.stop(timeout=8))
            self.assertEqual(0, recovered.wait(timeout=8))

    @staticmethod
    def stop_fixture(child, state, root):
        if child.poll() is None:
            if not state.stop(timeout=3):
                (root / "fixture-crash").touch()
            child.wait(timeout=8)
