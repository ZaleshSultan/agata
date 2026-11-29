"""Contract/auth/freshness and restart/concurrent-delivery checks, without network."""

import asyncio
import copy
import io
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from email.message import Message
from pathlib import Path
from unittest.mock import AsyncMock, Mock
from urllib.error import HTTPError, URLError

from lifeos_client import MAX_RESPONSE_BYTES, StudyPlanClient, StudyPlanError, validate_study_plan
from study_coach import StudyCoachPoller, StudyCoachStateError


NOW = datetime(2026, 11, 28, 4, 0, tzinfo=timezone.utc)  # 09:00 in Astana.
TOKEN = "test-only-scoped-study-token-" + "x" * 40
ORIGIN = "https://lifeos.example.test"
URL = ORIGIN + "/api/integrations/agata/study-plan"


def fixture():
    return {
        "version": 1, "generatedAt": NOW.isoformat(), "timezone": "Asia/Almaty",
        "date": "2026-11-28", "status": "partial", "briefing": "Сегодня подготовься к сетям.",
        "warnings": ["Дедлайн чтения не подтверждён; оценка длительности приблизительная."],
        "days": [{
            "date": "2026-11-28",
            "commitments": [{"id": "class-1", "title": "Сети", "kind": "class",
                             "startsAt": "2026-11-28T11:00:00+05:00", "endsAt": "2026-11-28T12:00:00+05:00"}],
            "blocks": [{"workItemId": "reading-1", "kind": "reading", "courseTitle": "Сети",
                        "title": "Читать главу", "startsAt": "2026-11-28T09:30:00+05:00",
                        "endsAt": "2026-11-28T10:00:00+05:00", "estimated": True,
                        "reason": "Подготовка до пары", "id": "block-1", "minutes": 30}],
            "availableMinutes": 90, "plannedMinutes": 30,
        }],
        "workItems": [{"id": "reading-1", "title": "Читать главу", "kind": "reading",
                       "courseTitle": None, "dueAt": None, "classStartsAt": None,
                       "estimatedMinutes": 30, "completedMinutes": 0, "status": "pending",
                       "source": None, "sourceRef": None}],
        "notifications": {"enabled": True, "morningTime": "08:30", "quietStart": "22:00", "quietEnd": "08:00"},
    }


class FakeResponse(io.BytesIO):
    def __init__(self, body=None, *, status=200, url=URL, content_type="application/json", headers=None):
        if body is None:
            body = json.dumps({"data": fixture()}).encode("utf-8")
        super().__init__(body)
        self.status = status
        self.url = url
        self.headers = Message()
        self.headers["Content-Type"] = content_type
        for key, value in (headers or {}).items():
            self.headers[key] = value

    def geturl(self):
        return self.url


class StudyPlanClientTests(unittest.TestCase):
    def client(self, response=None):
        opener = Mock()
        opener.open.return_value = response or FakeResponse()
        return StudyPlanClient(ORIGIN, TOKEN, opener=opener, clock=lambda: NOW), opener

    def assert_code(self, code, fn):
        with self.assertRaises(StudyPlanError) as caught:
            fn()
        self.assertEqual(code, caught.exception.code)
        self.assertNotIn(TOKEN, str(caught.exception))

    def test_single_scoped_get_preserves_warnings_nulls_and_drops_unknown_fields(self):
        plan = fixture()
        plan["privateUserId"] = "not-for-assistant"
        client, opener = self.client(FakeResponse(json.dumps({"data": plan}).encode()))
        result = client.get_study_plan()
        self.assertEqual(result["warnings"], plan["warnings"])
        self.assertEqual(result["status"], "partial")
        self.assertIsNone(result["workItems"][0]["dueAt"])
        self.assertIsNone(result["workItems"][0]["source"])
        self.assertNotIn("privateUserId", result)
        request = opener.open.call_args.args[0]
        self.assertEqual(URL, request.full_url)
        self.assertEqual("GET", request.method)
        self.assertIsNone(request.data)
        self.assertEqual("Bearer " + TOKEN, request.get_header("Authorization"))
        self.assertEqual(10, opener.open.call_args.kwargs["timeout"])

    def test_configuration_requires_exact_https_origin_and_header_safe_token(self):
        for origin in ("http://lifeos.example.test", "https://owner:password@example.test",
                       ORIGIN + "/web", ORIGIN + "?owner=other", ORIGIN + "#fragment",
                       "https://example.test:99999", "https://example.test\n"):
            with self.subTest(origin=origin):
                self.assert_code("invalid_configuration", lambda: StudyPlanClient(origin, TOKEN))
        self.assert_code("invalid_configuration", lambda: StudyPlanClient(ORIGIN, "x\r\nAuthorization: injected"))
        self.assert_code("not_configured", lambda: StudyPlanClient.from_env({}))

    def test_redirects_and_owner_auth_failures_are_visible_without_retry(self):
        for status, code in ((301, "redirect_rejected"), (302, "redirect_rejected"),
                             (307, "redirect_rejected"), (401, "unauthorized"),
                             (403, "forbidden"), (503, "unavailable")):
            with self.subTest(status=status):
                client, opener = self.client()
                opener.open.side_effect = HTTPError(URL, status, "private error", Message(), io.BytesIO(b"private"))
                self.assert_code(code, client.get_study_plan)
                self.assertEqual(1, opener.open.call_count)

    def test_response_url_is_checked_even_if_transport_was_misconfigured(self):
        client, _ = self.client(FakeResponse(url="https://untrusted.example.test/"))
        self.assert_code("redirect_rejected", client.get_study_plan)

    def test_default_transport_refuses_redirect_before_following(self):
        client = StudyPlanClient(ORIGIN, TOKEN)
        redirect_handler = next(handler for handler in client._opener.handlers if hasattr(handler, "redirect_request"))
        self.assertIsNone(redirect_handler.redirect_request(None, None, 302, "", {}, "https://other.test"))

    def test_response_is_bounded_before_and_during_read(self):
        for response in (
            FakeResponse(headers={"Content-Length": str(MAX_RESPONSE_BYTES + 1)}),
            FakeResponse(b"x" * (MAX_RESPONSE_BYTES + 1)),
        ):
            client, _ = self.client(response)
            self.assert_code("response_too_large", client.get_study_plan)

    def test_network_errors_and_unexpected_documents_are_safe(self):
        for response in (FakeResponse(b"not json"), FakeResponse(content_type="text/html"),
                         FakeResponse(headers={"Content-Encoding": "gzip"}),
                         FakeResponse(headers={"Content-Length": "nope"})):
            client, _ = self.client(response)
            self.assert_code("invalid_response", client.get_study_plan)
        client, opener = self.client()
        opener.open.side_effect = URLError("private url or token")
        self.assert_code("unavailable", client.get_study_plan)

    def test_stale_future_and_wrong_local_date_are_rejected(self):
        for timestamp in (NOW - timedelta(minutes=16), NOW + timedelta(minutes=3)):
            plan = fixture()
            plan["generatedAt"] = timestamp.isoformat()
            self.assert_code("stale_plan", lambda: validate_study_plan({"data": plan}, now=NOW))
        plan = fixture()
        plan["date"] = "2026-11-29"
        self.assert_code("invalid_response", lambda: validate_study_plan({"data": plan}, now=NOW))

    def test_nonfinite_wrong_types_and_reverse_intervals_are_rejected(self):
        mutations = [
            lambda p: p["days"][0].update(plannedMinutes=float("nan")),
            lambda p: p["days"][0].update(plannedMinutes=float("inf")),
            lambda p: p["workItems"][0].update(estimatedMinutes=10 ** 400),
            lambda p: p.update(status=[]),
            lambda p: p.update(version=True),
            lambda p: p["notifications"].update(enabled="true"),
            lambda p: p["notifications"].update(morningTime="28:30"),
            lambda p: p["days"][0]["blocks"][0].update(endsAt="2026-11-28T09:00:00+05:00"),
            lambda p: p.update(timezone="../private"),
            lambda p: p.update(generatedAt="2026-11-28T04:00:00"),
        ]
        for mutate in mutations:
            plan = fixture()
            mutate(plan)
            self.assert_code("invalid_response", lambda: validate_study_plan({"data": plan}, now=NOW))

    def test_accepts_full_28_day_horizon(self):
        plan = fixture()
        original = plan["days"][0]
        plan["days"] = [dict(copy.deepcopy(original), date=(NOW.date() + timedelta(days=i)).isoformat()) for i in range(28)]
        self.assertEqual(28, len(validate_study_plan({"data": plan}, now=NOW)["days"]))

    def test_preserves_three_day_hackathon_and_full_horizon_unverified_commitment(self):
        plan = fixture()
        original = plan["days"][0]
        plan["days"] = [dict(copy.deepcopy(original), date=(NOW.date() + timedelta(days=i)).isoformat()) for i in range(14)]
        hackathon = {"id": "hackathon", "kind": "event", "title": "Трёхдневный хакатон",
                     "startsAt": "2026-11-28T00:00:00+05:00", "endsAt": "2026-12-01T00:00:00+05:00"}
        unverified = {"id": "availability-unverified", "kind": "unverified",
                      "title": "Свободное время не подтверждено",
                      "startsAt": "2026-11-28T00:00:00+05:00", "endsAt": "2026-12-12T00:00:00+05:00"}
        for day in plan["days"]:
            day.update(commitments=[copy.deepcopy(unverified)], blocks=[], availableMinutes=0, plannedMinutes=0)
            if day["date"] < "2026-12-01":
                day["commitments"].append(copy.deepcopy(hackathon))
        result = validate_study_plan({"data": plan}, now=NOW)
        self.assertEqual(unverified, result["days"][-1]["commitments"][0])
        self.assertEqual(hackathon, result["days"][0]["commitments"][1])

    def test_server_null_effort_source_reference_and_large_bounded_lists(self):
        plan = fixture()
        plan["workItems"][0].update(estimatedMinutes=None, status="open", source="moodle", sourceRef="s" * 1200)
        plan["warnings"] = [f"Задание {i}: дата или длительность неизвестна." for i in range(1000)]
        commitment = plan["days"][0]["commitments"][0]
        block = plan["days"][0]["blocks"][0]
        plan["days"][0]["commitments"] = [dict(commitment, id=f"class-{i}") for i in range(150)]
        plan["days"][0]["blocks"] = [dict(block, id=f"block-{i}") for i in range(101)]
        result = validate_study_plan({"data": plan}, now=NOW)
        self.assertIsNone(result["workItems"][0]["estimatedMinutes"])
        self.assertEqual(1200, len(result["workItems"][0]["sourceRef"]))
        self.assertEqual(plan["warnings"], result["warnings"])
        self.assertEqual(150, len(result["days"][0]["commitments"]))
        self.assertEqual(101, len(result["days"][0]["blocks"]))
        plan["warnings"].append("Beyond the documented bound")
        self.assert_code("invalid_response", lambda: validate_study_plan({"data": plan}, now=NOW))

    def test_dst_fall_back_day_accepts_1500_available_minutes(self):
        plan = fixture()
        now = datetime(2026, 11, 1, 4, tzinfo=timezone.utc)
        plan.update(date="2026-11-01", generatedAt=now.isoformat(), timezone="America/New_York")
        plan["days"] = [{"date": "2026-11-01", "commitments": [], "blocks": [],
                         "availableMinutes": 1500, "plannedMinutes": 0}]
        result = validate_study_plan({"data": plan}, now=now)
        self.assertEqual(1500, result["days"][0]["availableMinutes"])

    def test_multiday_commitment_allowance_does_not_relax_study_block_bound(self):
        plan = fixture()
        plan["days"][0]["blocks"][0].update(
            startsAt="2026-11-28T09:00:00+05:00", endsAt="2026-11-29T10:00:00+05:00")
        self.assert_code("invalid_response", lambda: validate_study_plan({"data": plan}, now=NOW))
        plan = fixture()
        plan["days"][0]["commitments"][0].update(
            startsAt="2026-11-28T00:00:00+05:00", endsAt="2027-01-01T00:00:00+05:00")
        self.assert_code("invalid_response", lambda: validate_study_plan({"data": plan}, now=NOW))


class StudyCoachPollerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.state_path = Path(self.temp.name) / "nested" / "coach.sqlite3"
        self.client = Mock()
        self.client.get_study_plan.return_value = fixture()

    def tearDown(self):
        self.temp.cleanup()

    def poller(self, **kwargs):
        return StudyCoachPoller(self.client, owner_key=kwargs.pop("owner_key", "local-owner"),
                                state_path=self.state_path, enabled=kwargs.pop("enabled", True),
                                clock=kwargs.pop("clock", lambda: NOW), **kwargs)

    async def test_no_fetch_no_ledger_no_send_without_opt_in(self):
        deliver = Mock(return_value=True)
        self.assertEqual("disabled", await self.poller(enabled=False).poll(deliver))
        self.client.get_study_plan.assert_not_called()
        deliver.assert_not_called()
        self.assertFalse(self.state_path.exists())

    async def test_server_preferences_due_time_and_quiet_hours_control_delivery(self):
        cases = [({"enabled": False}, "notifications_disabled"),
                 ({"morningTime": "09:30"}, "not_due"),
                 ({"quietStart": "22:00", "quietEnd": "10:00"}, "quiet_hours"),
                 ({"quietStart": "09:00", "quietEnd": "10:00"}, "quiet_hours")]
        for changes, expected in cases:
            plan = fixture()
            plan["notifications"].update(changes)
            self.client.get_study_plan.return_value = plan
            deliver = Mock(return_value=True)
            self.assertEqual(expected, await self.poller().poll(deliver))
            deliver.assert_not_called()
        self.assertFalse(self.state_path.exists())

    async def test_sync_callback_receives_warnings_and_persists_across_restarts(self):
        deliver = Mock(return_value=True)
        self.assertEqual("delivered", await self.poller().poll(deliver))
        self.assertEqual(fixture()["warnings"], deliver.call_args.args[0]["warnings"])
        self.assertEqual("already_delivered", await self.poller().poll(deliver))
        self.assertEqual(1, deliver.call_count)

    async def test_owner_isolation_and_same_owner_token_rotation(self):
        deliver = Mock(return_value=True)
        self.assertEqual("delivered", await self.poller().poll(deliver))
        self.assertEqual("delivered", await self.poller(owner_key="second-owner").poll(deliver))
        # A replacement client/token uses the same stable local owner key.
        self.assertEqual("already_delivered", await self.poller().poll(deliver))
        self.assertEqual(2, deliver.call_count)

    async def test_async_callback_is_awaited_and_concurrent_pollers_send_once(self):
        entered = asyncio.Event()
        release = asyncio.Event()
        async def send(plan):
            entered.set()
            await release.wait()
            return True
        deliver = AsyncMock(side_effect=send)
        first = asyncio.create_task(self.poller().poll(deliver))
        await entered.wait()
        self.assertEqual("delivery_unknown", await self.poller().poll(deliver))
        release.set()
        self.assertEqual("delivered", await first)
        deliver.assert_awaited_once()

    async def test_ambiguous_or_failed_delivery_is_never_blindly_retried(self):
        for outcome in (None, False, RuntimeError("token must not be exposed")):
            with self.subTest(outcome=outcome):
                owner = str(outcome)
                deliver = Mock(side_effect=outcome) if isinstance(outcome, Exception) else Mock(return_value=outcome)
                self.assertEqual("delivery_unknown", await self.poller(owner_key=owner).poll(deliver))
                self.assertEqual("delivery_unknown", await self.poller(owner_key=owner).poll(deliver))
                self.assertEqual(1, deliver.call_count)

    async def test_cancelled_delivery_leaves_reservation(self):
        deliver = AsyncMock(side_effect=asyncio.CancelledError())
        with self.assertRaises(asyncio.CancelledError):
            await self.poller().poll(deliver)
        self.assertEqual("delivery_unknown", await self.poller().poll(deliver))
        deliver.assert_awaited_once()

    async def test_fresh_next_local_day_can_deliver_again(self):
        deliver = Mock(return_value=True)
        self.assertEqual("delivered", await self.poller().poll(deliver))
        tomorrow = NOW + timedelta(days=1)
        plan = fixture()
        plan.update(generatedAt=tomorrow.isoformat(), date="2026-11-29")
        self.client.get_study_plan.return_value = plan
        self.assertEqual("delivered", await self.poller(clock=lambda: tomorrow).poll(deliver))
        self.assertEqual(2, deliver.call_count)

    async def test_broken_ledger_prevents_sending(self):
        self.state_path.parent.mkdir()
        self.state_path.write_text("not a sqlite database")
        deliver = Mock(return_value=True)
        with self.assertRaises(StudyCoachStateError):
            await self.poller().poll(deliver)
        deliver.assert_not_called()

    async def test_stale_plan_or_api_failure_never_sends(self):
        plan = fixture()
        plan["generatedAt"] = (NOW - timedelta(minutes=20)).isoformat()
        self.client.get_study_plan.return_value = plan
        deliver = Mock(return_value=True)
        with self.assertRaises(StudyPlanError):
            await self.poller().poll(deliver)
        self.client.get_study_plan.side_effect = StudyPlanError("unauthorized")
        with self.assertRaises(StudyPlanError):
            await self.poller().poll(deliver)
        deliver.assert_not_called()

    async def test_sync_wrapper_refuses_nested_event_loop(self):
        with self.assertRaisesRegex(RuntimeError, "await poll"):
            self.poller().poll_sync(Mock(return_value=True))


if __name__ == "__main__":
    unittest.main()
