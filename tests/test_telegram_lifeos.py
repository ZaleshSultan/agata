import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest

from telegram_agata.lifeos import LifeOSClient


class ClientTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.secret = Path(folder.name) / "token"
        self.secret.write_text("agata1_" + "N" * 43, encoding="ascii")
        self.calls = []
        calls = self.calls

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                calls.append((self.path, self.headers.get("Authorization"), self.headers.get("User-Agent")))
                if self.path.endswith("/grades"):
                    self.send_response(302)
                    self.send_header("Location", "/wrong-destination")
                elif self.path.endswith("/calendar"):
                    self.send_response(401)
                elif self.path.endswith("/sources"):
                    self.send_response(503)
                else:
                    self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"data": {
                    "version": 1, "operation":"schedule", "status":"empty", "data":{"items":[]},
                    "retrieved_at":"2026-10-20T10:00:00Z", "updated_at": None, "source":"test"
                }}).encode())

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        self.client = LifeOSClient(f"http://127.0.0.1:{server.server_port}", self.secret)

    def test_fixed_requests_and_current_credentials(self):
        self.assertEqual(self.client.read("schedule", "2026-11-24")["status"], "empty")
        self.assertTrue(self.client.verified)
        self.assertEqual(self.calls[0], ("/api/agata/v1/schedule?date=2026-11-24", "Bearer agata1_" + "N" * 43, "Agata-LifeOS/1.0"))
        self.assertEqual(self.client.read("calendar")["detail"], "invalid_or_revoked_grant")
        self.assertFalse(self.client.verified)
        self.assertEqual(self.client.read("sources")["detail"], "lifeos_http_503")
        self.secret.unlink()
        self.assertFalse(self.client.configured)
        self.assertEqual(self.client.read("schedule")["detail"], "not_configured")
        self.assertEqual(len(self.calls), 3)

    def test_redirect_and_unsupported_parameters(self):
        for op, date in [("../grades", None), ("workouts", "2026-11-24"), ("course_reports", "2026-11-24"), ("schedule", "2026-02-30")]:
            self.assertEqual(self.client.read(op, date)["status"], "error")
        self.assertEqual(self.calls, [])
        self.assertEqual(self.client.read("grades")["detail"], "redirect_rejected")
        self.assertEqual([call[0] for call in self.calls], ["/api/agata/v1/grades"])
        for origin in ("http://example.org", "https://x:y@example.org", "https://example.org/path"):
            self.assertFalse(LifeOSClient(origin, self.secret).configured)
