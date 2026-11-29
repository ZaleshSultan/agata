"""Local public OAuth client. Credentials never enter agent state or transport logs."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import tempfile
import time
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx
import jwt
from filelock import FileLock

ISSUER = "https://auth.openai.com"
API = "https://api.openai.com/v1"
TOKEN = ISSUER + "/api/accounts/oauth/token"
SCOPES = "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct"
REQUIRED = {"resource.invoke", "chatgpt.tokens.use.direct", "offline_access"}
UNUSABLE = {
    "invalid_grant",
    "invalid_refresh_token",
    "token_expired",
    "refresh_token_expired",
    "refresh_token_invalidated",
    "refresh_token_reused",
}


class ServiceError(Exception):
    """Safe diagnostic code, never the response body or request URL."""

    http_status = None
    request_id = None
    server_code = None
    parameter = None
    body_shape = None


def _dpapi(data, encrypt):
    """Current-user Windows data protection; no machine-wide decryption or UI."""
    import ctypes
    from ctypes import wintypes

    class Blob(ctypes.Structure):
        _fields_ = [("length", wintypes.DWORD), ("ptr", ctypes.c_void_p)]

    memory = ctypes.create_string_buffer(data)
    source, result = Blob(len(data), ctypes.addressof(memory)), Blob()
    function = (
        ctypes.windll.crypt32.CryptProtectData
        if encrypt
        else ctypes.windll.crypt32.CryptUnprotectData
    )
    if not function(
        ctypes.byref(source), None, None, None, None, 1, ctypes.byref(result)
    ):
        raise ServiceError("local_credential_protection_failed")
    try:
        return ctypes.string_at(result.ptr, result.length)
    finally:
        ctypes.windll.kernel32.LocalFree(ctypes.c_void_p(result.ptr))


def protected_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, name = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            if os.name == "nt":
                encrypted = _dpapi(json.dumps(data).encode("utf-8"), True)
                data = {"dpapi": base64.b64encode(encrypted).decode("ascii")}
            json.dump(data, stream, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def token_fields(data, previous=None):
    previous = previous or {}
    if not isinstance(data, dict):
        raise ServiceError("invalid_token_response")
    granted = data.get("scope", " ".join(previous.get("scopes", [])))
    scopes = granted.split() if isinstance(granted, str) else []
    if not REQUIRED.issubset(scopes):
        raise ServiceError("consent_required")
    if str(data.get("token_type", "")).lower() != "bearer" or not data.get(
        "access_token"
    ):
        raise ServiceError("invalid_token_response")
    refresh = data.get("refresh_token")
    expires_in = data.get("expires_in")
    if (
        not isinstance(refresh, str)
        or not refresh
        or not isinstance(expires_in, int)
        or expires_in <= 0
        or not isinstance(data["access_token"], str)
    ):
        raise ServiceError("invalid_token_response")
    return dict(
        access_token=data["access_token"],
        refresh_token=refresh,
        scopes=scopes,
        expires=time.time() + int(data["expires_in"]),
    )


def exchange(data):
    try:
        response = httpx.post(TOKEN, data=data, timeout=25, trust_env=False)
        if response.is_error:
            try:
                code = response.json().get("error")
            except (ValueError, AttributeError):
                code = None
            if isinstance(code, dict):
                code = code.get("code")
            if isinstance(code, str) and code in UNUSABLE:
                raise ServiceError("login_required")
            raise ServiceError(
                "invalid_client"
                if code == "invalid_client"
                else "token_exchange_failed"
            )
        return response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise ServiceError("auth_network_error") from exc


class Accounts:
    def __init__(self, directory=None):
        self.directory = (
            Path(
                directory or os.getenv("AGATA_AUTH_DIR") or Path.home() / ".agata-auth"
            )
            .expanduser()
            .resolve()
        )
        runtime = (
            Path(os.getenv("AGATA_HOME", Path.home() / ".agata-telegram"))
            .expanduser()
            .resolve()
        )
        if self.directory.is_relative_to(runtime) or any(
            (p / ".git").exists()
            for p in (self.directory, *self.directory.parents)
            if p != Path.home().resolve()
        ):
            raise ServiceError("choose_separate_private_auth_directory")
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.path = self.directory / "accounts.json"
        self.lock = FileLock(str(self.directory / "auth.lock"), timeout=35)

    def read(self):
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if "dpapi" in data:
                    if os.name != "nt":
                        raise ServiceError("credentials_bound_to_original_windows_user")
                    return json.loads(
                        _dpapi(base64.b64decode(data["dpapi"], validate=True), False)
                    )
                return data
            except (OSError, ValueError, TypeError) as exc:
                raise ServiceError("local_credential_read_failed") from exc
        return {"host": "urn:uuid:" + str(uuid.uuid4()), "active": None, "accounts": {}}

    def active(self):
        data = self.read()
        return data["accounts"].get(data["active"], {})

    @staticmethod
    def clear_tokens(rec):
        for field in (
            "access_token",
            "refresh_token",
            "id_token",
            "expires",
            "scopes",
            "session_id",
        ):
            rec.pop(field, None)

    def token(self, rejected=None, registration=None):
        with self.lock:
            data = self.read()
            rec = data["accounts"].get(data["active"], {})
            if registration and registration != data["active"]:
                raise ServiceError("account_changed")
            if rec.get("plan_disabled"):
                raise ServiceError("consent_required")
            if not rec.get("refresh_token"):
                raise ServiceError("login_required")
            if not REQUIRED.issubset(rec.get("scopes", [])):
                raise ServiceError("consent_required")
            if rec["expires"] < time.time() + 90 or rejected == rec["access_token"]:
                try:
                    fresh = exchange(
                        dict(
                            grant_type="refresh_token",
                            client_id=rec["client_id"],
                            refresh_token=rec["refresh_token"],
                            resource=API,
                        )
                    )
                    rec.update(token_fields(fresh, rec))
                except ServiceError as exc:
                    if str(exc) in {"login_required", "consent_required"}:
                        self.clear_tokens(rec)
                        rec["plan_disabled"] = str(exc) == "consent_required"
                        protected_write(self.path, data)
                    raise
                protected_write(self.path, data)
            return rec["access_token"]

    def login(self, new=False):
        with self.lock:
            data = self.read()
            protected_write(self.path, data)
        previous = {} if new else data["accounts"].get(data["active"], {})
        return self._authorize(data["host"], previous, retry=True)

    def _authorize(self, host, previous, retry):
        verifier, state, nonce = (secrets.token_urlsafe(48) for _ in range(3))
        challenge = (
            base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
            .decode()
            .rstrip("=")
        )
        result = {}

        class Callback(BaseHTTPRequestHandler):
            def setup(self):
                self.request.settimeout(5)
                super().setup()

            def log_message(self, *args):
                pass

            def do_GET(self):
                parts = urlsplit(self.path)
                q = parse_qs(parts.query)
                valid = (
                    parts.path == "/auth/callback"
                    and all(len(v) == 1 for v in q.values())
                    and q.get("state", [""])[0].isascii()
                    and hmac.compare_digest(q.get("state", [""])[0], state)
                )
                if valid:
                    result.update({k: v[0] for k, v in q.items()})
                self.send_response(200 if valid else 400)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(b"Return to Agata." if valid else b"Invalid callback.")

        with HTTPServer(("127.0.0.1", 0), Callback) as server:
            redirect = f"http://127.0.0.1:{server.server_port}/auth/callback"
            params = dict(
                client_id=previous.get("client_id", "dynamic_agent_client"),
                ext_agent_host_id=host,
                scope=SCOPES,
                resource=API,
                response_type="code",
                redirect_uri=redirect,
                nonce=nonce,
                state=state,
                code_challenge=challenge,
                code_challenge_method="S256",
            )
            if not previous:
                params["agent_name_hint"] = "Agata"
            elif previous.get("plan_disabled"):
                params["prompt"] = "consent"
            if previous.get("id_token"):
                params["id_token_hint"] = previous["id_token"]
            url = ISSUER + "/api/accounts/authorize?" + urlencode(params)
            print("Continue with ChatGPT")
            if not webbrowser.open(url):
                params.pop("id_token_hint", None)
                print(ISSUER + "/api/accounts/authorize?" + urlencode(params))
            server.timeout = 1
            deadline = time.monotonic() + 240
            while not result and time.monotonic() < deadline:
                server.handle_request()
        if not result.get("code") or "error" in result:
            raise ServiceError("authorization_declined_or_expired")
        client = result.get("client_id", previous.get("client_id"))
        if (
            not client
            or client == "dynamic_agent_client"
            or previous
            and client != previous["client_id"]
        ):
            raise ServiceError("registration_mismatch")
        try:
            tokens = exchange(
                dict(
                    grant_type="authorization_code",
                    client_id=client,
                    code=result["code"],
                    code_verifier=verifier,
                    redirect_uri=redirect,
                    resource=API,
                )
            )
        except ServiceError as exc:
            if retry and str(exc) == "login_required":
                return self._authorize(
                    host, dict(previous, client_id=client), retry=False
                )
            raise
        try:
            idtoken = tokens["id_token"]
            key = jwt.PyJWKClient(
                ISSUER + "/.well-known/jwks.json"
            ).get_signing_key_from_jwt(idtoken)
            claims = jwt.decode(
                idtoken,
                key.key,
                algorithms=["RS256"],
                issuer=ISSUER,
                audience=client,
                options={"require": ["exp", "sub", "iss", "aud", "nonce"]},
            )
            if (
                not hmac.compare_digest(claims["nonce"], nonce)
                or previous.get("sub")
                and previous["sub"] != claims["sub"]
            ):
                raise ServiceError("identity_mismatch")
        except (jwt.PyJWTError, KeyError, TypeError) as exc:
            raise ServiceError("invalid_identity") from exc
        try:
            fields = token_fields(tokens)
        except ServiceError as exc:
            if str(exc) != "consent_required":
                raise
            fields = {"plan_disabled": True}
        with self.lock:
            data = self.read()
            if (
                client in data["accounts"]
                and data["accounts"][client]["sub"] != claims["sub"]
            ):
                raise ServiceError("identity_mismatch")
            data["accounts"][client] = dict(
                **fields,
                client_id=client,
                sub=claims["sub"],
                session_id=uuid.uuid4().hex,
                email=claims.get("email", ""),
                id_token=idtoken,
            )
            data["active"] = client
            protected_write(self.path, data)
        if fields.get("plan_disabled"):
            raise ServiceError("consent_required")

    def select(self, client):
        with self.lock:
            data = self.read()
            if client not in data["accounts"]:
                raise ServiceError("unknown_registration")
            data["active"] = client
            protected_write(self.path, data)

    def logout(self):
        with self.lock:
            data = self.read()
            rec = data["accounts"].get(data["active"], {})
            if not rec:
                return
            if not rec.get("refresh_token"):
                self.clear_tokens(rec)
                protected_write(self.path, data)
                return
            confirmed = False
            for attempt in range(2):
                try:
                    metadata = httpx.get(
                        ISSUER + "/.well-known/openid-configuration",
                        trust_env=False,
                        timeout=10,
                    )
                    metadata.raise_for_status()
                    endpoint = metadata.json().get("revocation_endpoint", "")
                    if (
                        not endpoint.startswith(ISSUER + "/")
                        or urlsplit(endpoint).fragment
                    ):
                        break
                    res = httpx.post(
                        endpoint,
                        trust_env=False,
                        timeout=10,
                        data=dict(
                            token=rec["refresh_token"],
                            token_type_hint="refresh_token",
                            client_id=rec["client_id"],
                        ),
                    )
                    confirmed = res.status_code == 200
                    if res.status_code < 500:
                        break
                except (httpx.HTTPError, ValueError, AttributeError, TypeError):
                    pass
                time.sleep(attempt + 1)
            self.clear_tokens(rec)
            protected_write(self.path, data)
            if not confirmed:
                raise ServiceError("remote_revocation_unconfirmed")
