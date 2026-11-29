import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from telegram_agata import __main__ as cli
from telegram_agata.settings import load_settings, telegram_setup
from telegram_agata.state import State


class OperatorCLI(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        self.runtime = base / "runtime"
        profile = base / "profile"
        profile.mkdir()
        self.fixture_hash = "ac" * 16
        environment = {k:v for k,v in os.environ.items() if not k.startswith(("AGATA_", "TELEGRAM_"))}
        environment.update(AGATA_HOME=str(self.runtime), AGATA_AUTH_DIR=str(profile / "auth"))
        self.enterContext(patch.dict(os.environ, environment, clear=True))
        self.enterContext(patch.object(Path, "home", return_value=profile))
        self.enterContext(patch.object(sys, "path", sys.path.copy()))
        previous = os.umask(0o077)
        self.addCleanup(os.umask, previous)
        self.settings = self.runtime / "private" / "settings.json"
        self.settings.parent.mkdir(parents=True)
        self.settings.write_text('{"AGATA_STT_LANGUAGE":"fr"}', encoding="utf-8")
        # Import definitions only. NativeClient is constructed in the mocked coroutine.
        kuni = Path(__file__).resolve().parents[2] / "kuni"
        if (kuni / "agata_transport").is_dir():
            sys.path.insert(0, str(kuni))
            os.environ["AGATA_KUNI_DIR"] = str(kuni)

    def run_cli(self, *args):
        with patch.object(sys, "argv", ["telegram_agata", *map(str, args)]), \
                contextlib.redirect_stdout(io.StringIO()) as console:
            cli.main()
        return console.getvalue()

    def test_setup_is_private_durable_and_preserves_existing_settings(self):
        try:
            from agata_transport import __main__ as transport
        except ImportError:
            self.skipTest("Kuni Telegram checkout required")
        native = AsyncMock(return_value=9002)
        with patch.object(transport, "main", native), patch("builtins.input", side_effect=["25", "9001"]), \
                patch("telegram_agata.settings.getpass", return_value=self.fixture_hash):
            output = self.run_cli("telegram", "setup")
        native.assert_awaited_once_with("login")
        stored = json.loads(self.settings.read_bytes())
        self.assertEqual((stored["TELEGRAM_OWNER_USER_ID"], stored["TELEGRAM_ASSISTANT_ACCOUNT_ID"]), ("9001", "9002"))
        self.assertEqual(stored["AGATA_STT_LANGUAGE"], "fr")
        hash_file = Path(stored["TELEGRAM_API_HASH_FILE"])
        self.assertFalse(hash_file.is_relative_to(self.runtime))
        self.assertEqual(hash_file.read_text(), self.fixture_hash)
        self.assertNotIn(self.fixture_hash, output + self.settings.read_text())
        if os.name != "nt":
            self.assertEqual(hash_file.stat().st_mode & 0o777, 0o600)
        for key in tuple(os.environ):
            if key.startswith("TELEGRAM_"):
                del os.environ[key]
        load_settings()
        self.assertEqual(os.environ["TELEGRAM_ASSISTANT_ACCOUNT_ID"], "9002")
        with patch("builtins.input", side_effect=AssertionError("unexpected prompt")), \
                patch("telegram_agata.settings.getpass", side_effect=AssertionError("unexpected secret prompt")):
            telegram_setup()
        self.assertEqual(json.loads(self.settings.read_bytes()), stored)

    def test_explicit_external_hash_path_survives_setup(self):
        secret = self.runtime.parent / "external-hash"
        secret.write_text(self.fixture_hash, encoding="ascii")
        os.environ.update(TELEGRAM_API_HASH_FILE=str(secret), TELEGRAM_API_ID="11", TELEGRAM_OWNER_USER_ID="75")
        telegram_setup()
        self.assertEqual(json.loads(self.settings.read_bytes())["TELEGRAM_API_HASH_FILE"], str(secret.resolve()))
        self.assertEqual(secret.read_text(), self.fixture_hash)

    def test_foreground_run_accepts_ctrl_c_after_transport_cleanup(self):
        try:
            from agata_transport import __main__ as transport
        except ImportError:
            self.skipTest("Kuni Telegram checkout required")
        closed = []
        async def interrupt(action):
            try:
                raise KeyboardInterrupt()
            finally:
                closed.append(action)
        with patch.object(transport, "main", interrupt):
            self.assertIn("остановлен", self.run_cli("telegram", "run"))
            with self.assertRaises(KeyboardInterrupt):
                self.run_cli("telegram", "login")
        self.assertEqual(closed, ["run", "login"])

    def test_invalid_input_and_auth_errors_protect_operator_files(self):
        saved = self.settings.read_bytes()
        with patch("builtins.input", return_value="invalid"), self.assertRaisesRegex(ValueError, "идентификатор"):
            telegram_setup()
        self.assertEqual(self.settings.read_bytes(), saved)
        with self.assertRaisesRegex(SystemExit, "python -m telegram_agata login"):
            self.run_cli("models")
        try:
            from agata_transport import __main__ as transport
            from agata_transport.native import TelegramError
        except ImportError:
            self.skipTest("Kuni Telegram checkout required")
        err = TelegramError({"code":429, "message":"FLOOD_WAIT_33 " + self.fixture_hash})
        with patch.object(transport, "main", AsyncMock(side_effect=err)), self.assertRaises(SystemExit) as failure:
            self.run_cli("telegram", "login")
        self.assertIn("33", str(failure.exception))
        self.assertNotIn(self.fixture_hash, str(failure.exception))
        self.assertEqual(self.settings.read_bytes(), saved)

    def test_invalid_settings_type_and_env_override(self):
        os.environ["AGATA_STT_LANGUAGE"] = "en"
        load_settings()
        self.assertEqual(os.environ["AGATA_STT_LANGUAGE"], "en")
        for value in ("[]", '{"AGATA_HOME":"/bad"}', '{"TELEGRAM_API_ID":[]}'):
            self.settings.write_text(value, encoding="utf-8")
            with self.assertRaises(ValueError):
                load_settings()
            self.assertEqual(os.environ["AGATA_HOME"], str(self.runtime))
            self.assertEqual(self.settings.read_text(), value)

    def test_cli_sqlite_backup_and_restore_never_overwrite(self):
        store = State(self.runtime)
        store.save("Local fixture")
        store.turn(7, "Synthetic question", "Synthetic answer")
        snapshot = self.runtime.parent / "backup.db"
        restored = self.runtime.parent / "restored"
        self.run_cli("backup", snapshot)
        previous = snapshot.read_bytes()
        store.save("Later update")
        with self.assertRaisesRegex(SystemExit, "новое имя"):
            self.run_cli("backup", snapshot)
        self.assertEqual(snapshot.read_bytes(), previous)
        self.run_cli("restore", snapshot, restored)
        copy = State(restored)
        self.assertEqual([r["content"] for r in copy.records()], ["Local fixture"])
        self.assertEqual(copy.history()[-1]["content"], "Synthetic answer")
        with self.assertRaisesRegex(SystemExit, "пустая"):
            self.run_cli("restore", snapshot, restored)
        self.assertEqual(copy.records()[0]["content"], "Local fixture")
