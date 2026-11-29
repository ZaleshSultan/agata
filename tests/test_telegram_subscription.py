"""SIWC contract tests. All identities, tokens, streams and catalog rows are fixtures."""
import asyncio
import base64
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import httpx
import jwt
from cryptography.hazmat.primitives.asymmetric import rsa

from telegram_agata.auth import Accounts, API, ISSUER, SCOPES, ServiceError, protected_write
from telegram_agata.provider import Subscription, admission_failure, completed_output


def grant(**changes):
    return dict({"scope": SCOPES, "access_token": "test-access", "refresh_token": "test-refresh",
                 "token_type": "Bearer", "expires_in": 3600}, **changes)


class AccountTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.accounts = Accounts(temp.name)

    def login(self, scopes=SCOPES, returning=False, wrong_nonce=False, new=False, subject="user-a"):
        pending = {}
        replies = []
        issued = "oaiapp_fixture"
        def browser(url):
            pending.update({k: v[0] for k, v in parse_qs(urlsplit(url).query).items()})
            def callbacks():
                callback = pending["redirect_uri"]
                with httpx.Client(trust_env=False) as client:
                    replies.append(client.get(callback, params={"state":"wrong", "code":"bad"}).status_code)
                    args = {"state":pending["state"], "code":"good"}
                    if not returning:
                        args["client_id"] = issued
                    replies.append(client.get(callback, params=args).status_code)
            worker = threading.Thread(target=callbacks, daemon=True)
            worker.start()
            self.addCleanup(worker.join, 2)
            return True

        def exchange(data):
            self.assertEqual(data["code"], "good")
            self.assertEqual(data["resource"], API)
            self.assertEqual(data["client_id"], issued)
            self.assertEqual(data["redirect_uri"], pending["redirect_uri"])
            challenge = base64.urlsafe_b64encode(hashlib.sha256(data["code_verifier"].encode()).digest())
            self.assertEqual(challenge.decode().rstrip("="), pending["code_challenge"])
            token = jwt.encode({"sub":subject, "iss":ISSUER, "aud":issued, "exp":int(time.time())+120,
                                "nonce":"wrong" if wrong_nonce else pending["nonce"]}, self.key, algorithm="RS256")
            return grant(scope=scopes, id_token=token)
        with patch("telegram_agata.auth.webbrowser.open", side_effect=browser), \
             patch("telegram_agata.auth.exchange", side_effect=exchange), \
             patch.object(jwt.PyJWKClient, "get_signing_key_from_jwt",
                          return_value=SimpleNamespace(key=self.key.public_key())):
            self.accounts.login(new)
        self.assertEqual(replies[0], 400)
        return pending

    def test_validated_pkce_login_and_returning_identity(self):
        first = self.login()
        self.assertEqual(first["client_id"], "dynamic_agent_client")
        self.assertEqual(first["agent_name_hint"], "Agata")
        self.assertEqual(self.accounts.active()["sub"], "user-a")
        second = self.login(returning=True)
        self.assertEqual(second["ext_agent_host_id"], first["ext_agent_host_id"])
        self.assertNotIn("agent_name_hint", second)
        self.assertIn("id_token_hint", second)
        self.assertNotEqual(first["state"], second["state"])
        self.assertEqual(self.accounts.token(), "test-access")
        if os.name == "nt":
            self.assertNotIn("test-refresh", self.accounts.path.read_text())
        else:
            self.assertEqual(self.accounts.path.stat().st_mode & 0o777, 0o600)
        with self.assertRaisesRegex(ServiceError, "identity_mismatch"):
            self.login(returning=True, subject="user-b")
        self.assertEqual(self.accounts.active()["sub"], "user-a")

    def test_nonce_and_consent(self):
        with self.assertRaisesRegex(ServiceError, "identity_mismatch"):
            self.login(wrong_nonce=True)
        self.assertFalse(self.accounts.active())
        with self.assertRaisesRegex(ServiceError, "consent_required"):
            self.login(scopes="openid profile email")
        self.assertEqual(self.accounts.active()["client_id"], "oaiapp_fixture")
        self.assertNotIn("access_token", self.accounts.active())
        with self.assertRaisesRegex(ServiceError, "consent_required"):
            self.accounts.token()
        retry = self.login(returning=True)
        self.assertEqual(retry["prompt"], "consent")
        self.assertIn("chatgpt.tokens.use.direct", retry["scope"])

    def test_rotation_revocation_and_transient_failure(self):
        self.login()
        def refresh(params):
            self.assertEqual(params, {"grant_type":"refresh_token", "client_id":"oaiapp_fixture",
                                      "refresh_token":"test-refresh", "resource":API})
            return grant(access_token="rotated-access", refresh_token="rotated-refresh")
        with patch("telegram_agata.auth.exchange", side_effect=refresh) as exchange:
            self.assertEqual(self.accounts.token("test-access"), "rotated-access")
            self.assertEqual(self.accounts.token("test-access"), "rotated-access")
            self.assertEqual(exchange.call_count, 1)
        with patch("telegram_agata.auth.exchange", side_effect=ServiceError("auth_network_error")):
            with self.assertRaisesRegex(ServiceError, "auth_network_error"):
                self.accounts.token("rotated-access")
            self.assertEqual(self.accounts.active()["refresh_token"], "rotated-refresh")
        with patch("telegram_agata.auth.httpx.post", return_value=httpx.Response(
                400, json={"error":{"code":"refresh_token_invalidated"}})):
            with self.assertRaisesRegex(ServiceError, "login_required"):
                self.accounts.token("rotated-access")
        self.assertEqual(self.accounts.active()["client_id"], "oaiapp_fixture")
        self.assertNotIn("refresh_token", self.accounts.active())

    def test_refresh_reduced_scope_and_account_switch(self):
        self.login()
        with self.assertRaisesRegex(ServiceError, "account_changed"):
            self.accounts.token(registration="other")
        with patch("telegram_agata.auth.exchange", return_value=grant(scope="openid profile")):
            with self.assertRaisesRegex(ServiceError, "consent_required"):
                self.accounts.token("test-access")
        self.assertFalse(self.accounts.active().get("access_token"))

    def test_logout_revokes_refresh_and_clears_local_tokens(self):
        self.login()
        url = ISSUER + "/api/accounts/oauth/revoke"
        meta = httpx.Response(200, json={"revocation_endpoint":url}, request=httpx.Request("GET", ISSUER))
        with patch("telegram_agata.auth.httpx.get", return_value=meta), \
                patch("telegram_agata.auth.httpx.post", return_value=httpx.Response(200)) as post:
            self.accounts.logout()
        self.assertEqual(post.call_args.args, (url,))
        self.assertEqual(post.call_args.kwargs["data"]["token"], "test-refresh")
        self.assertEqual(self.accounts.active()["sub"], "user-a")
        self.assertNotIn("id_token", self.accounts.active())


async def lines(events):
    for frame in events:
        yield ": keep-alive"
        yield "data: " + (frame if isinstance(frame, str) else json.dumps(frame))
        yield ""


class ProviderTest(unittest.IsolatedAsyncioTestCase):
    async def test_explicit_reasoning_effort_on_selected_account_model(self):
        model = {"slug": "gpt-5.6-terra", "visibility": "list", "input_modalities": ["text", "image"],
                 "supported_reasoning_levels": [{"effort": value} for value in ("low", "medium", "high")]}
        record = {"client_id":"fixture", "session_id":"one", "refresh_token":"fixture-refresh", "scopes": SCOPES.split()}
        provider = Subscription(SimpleNamespace(active=lambda:record, token=lambda *_: "fixture-access"))
        sent = []
        def route(request):
            if request.method == "GET":
                return httpx.Response(200, json={"models":[model]})
            sent.append(json.loads(request.content))
            event = {"type":"response.completed", "response":{"status":"completed","output":[]}}
            return httpx.Response(200, text="data: "+json.dumps(event)+"\n\n")
        client_type = httpx.AsyncClient
        with patch("telegram_agata.provider.httpx.AsyncClient",
                   side_effect=lambda **kw: client_type(transport=httpx.MockTransport(route), **kw)), \
                patch.dict(os.environ, {"AGATA_CHATGPT_MODEL":model["slug"],"AGATA_CHATGPT_REASONING_EFFORT":""}):
            inputs = [{"role":"user","content":"fixture"}]
            await provider.infer("fixture", inputs)
            self.assertNotIn("reasoning", sent[-1])
            for level in ("medium", "high"):
                os.environ["AGATA_CHATGPT_REASONING_EFFORT"] = level
                await provider.infer("fixture", inputs, image=True)
                self.assertEqual(sent[-1]["reasoning"], {"effort":level})
                self.assertEqual(sent[-1]["model"], model["slug"])
            os.environ["AGATA_CHATGPT_REASONING_EFFORT"] = "max"
            with self.assertRaisesRegex(ServiceError,"reasoning_effort_unsupported"):
                await provider.infer("fixture", inputs)
            os.environ["AGATA_CHATGPT_MODEL"] = ""
            with self.assertRaisesRegex(ServiceError,"reasoning_model_required"):
                await provider.infer("fixture", inputs)
            self.assertEqual(len(sent), 3)

    def test_admission_metadata_excludes_personal_response_text(self):
        response = httpx.Response(403, headers={"x-request-id":"req_fixture"})
        issue = admission_failure(response, json.dumps({"error":{"code":"subscription_sharing_user_not_eligible",
                    "param":"tools[0]", "message":"private user text"}}))
        self.assertEqual((str(issue), issue.http_status, issue.request_id, issue.server_code, issue.parameter),
                         ("account_ineligible", 403, "req_fixture", "subscription_sharing_user_not_eligible", "tools[0]"))
        self.assertNotIn("private user text", repr(vars(issue)))
        self.assertEqual(admission_failure(response, b'{"detail":"private user text"}').body_shape, "detail")

    async def test_terminated_streams_never_deliver_deltas_or_tools(self):
        delta = {"type":"response.output_text.delta", "delta":"unfinished"}
        for sequence, expected in [([delta], "interrupted_stream"), ([delta, "[DONE]"], "interrupted_stream"),
                ([{"type":"response.incomplete"}], "incomplete_response"),
                ([{"type":"response.completed","response":{"status":"failed"}}], "invalid_completion"),
                ([{"type":"response.failed","response":{"error":{"code":"subscription_sharing_usage_unavailable"}}}],
                 "usage_unavailable"), (["[1,2]"], "invalid_stream"), (["{"], "invalid_stream")]:
            with self.subTest(expected=expected), self.assertRaisesRegex(ServiceError, expected):
                await completed_output(lines(sequence))

    async def test_authenticated_catalog_vision_tools_and_limits(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        accounts = Accounts(temp.name)
        record = dict(client_id="client-A", session_id="one", sub="user", expires=time.time()+3000,
                      access_token="fixture-A", refresh_token="refresh-A", scopes=SCOPES.split())
        protected_write(accounts.path, {"active":"client-A", "host":"fixture-host", "accounts":{"client-A":record}})
        provider = Subscription(accounts)
        requests = []
        outputs = [{"type":"function_call", "name":"calculate", "namespace":"agata",
                    "arguments":'{"expression":"2+2"}', "call_id":"call-A"}]
        def route(req):
            requests.append(req)
            self.assertEqual(req.headers["authorization"], "Bearer fixture-A")
            if str(req.url) == API+"/models":
                return httpx.Response(200, json={"models":[{"visibility":"list","slug":"text","input_modalities":["text"]},
                            {"visibility":"hide","slug":"private"}, {"visibility":"list","slug":"image","input_modalities":["image","text"]}]})
            self.assertEqual(str(req.url), API+"/responses")
            payload = json.loads(req.content)
            self.assertIs(payload["store"], False)
            self.assertIs(payload["stream"], True)
            self.assertEqual(payload["tools"][0]["type"], "namespace")
            self.assertEqual(payload["model"], "image")
            self.assertEqual(payload["input"], items)
            self.assertLessEqual(set(payload), {"store","stream","include","input","model","tools","instructions"})
            if len(requests) >= 3:
                return httpx.Response(200, text='data: {"type":"response.failed","response":{"error":{"code":"subscription_sharing_usage_limit_exceeded"}}}\n\n')
            event = {"type":"response.completed","response":{"status":"completed","output":outputs}}
            return httpx.Response(200, text="data: "+json.dumps(event)+"\n\n")
        client = httpx.AsyncClient
        items = [{"role":"user","content":[{"type":"input_text","text":"test"},
                 {"type":"input_image","image_url":"data:image/png;base64,AAAA"}]}]
        tool = {"type":"function","name":"calculate","parameters":{"type":"object","properties":{}}}
        with patch.dict(os.environ, {"OPENAI_API_KEY":"never-used", "AGATA_CHATGPT_MODEL":"", "AGATA_CHATGPT_REASONING_EFFORT":""}), \
                patch("telegram_agata.provider.httpx.AsyncClient",
                      side_effect=lambda **kw: client(transport=httpx.MockTransport(route), **kw)):
            response = await provider.infer("persona", items, [tool], image=True)
            self.assertEqual(response, outputs)
            self.assertIn("vision", provider.verified)
            with self.assertRaisesRegex(ServiceError,"usage_limit"):
                await provider.infer("persona", items, [tool], image=True)
            count = len(requests)
            with self.assertRaisesRegex(ServiceError,"usage_limit"):
                await provider.infer("persona", items, [tool], image=True)
            self.assertEqual(len(requests), count)
            provider.resume()
            with self.assertRaisesRegex(ServiceError,"usage_limit"):
                await provider.infer("persona", items, [tool], image=True)
            self.assertEqual(len(requests), count+1)
            protected_write(accounts.path, {"active":None,"accounts":{},"host":"fixture-host"})
            self.assertFalse(provider.verified)
            with self.assertRaisesRegex(ServiceError,"login_required"):
                await provider.models()
