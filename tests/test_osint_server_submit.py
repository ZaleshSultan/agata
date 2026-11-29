import asyncio
import json
import ssl
from pathlib import Path
from uuid import uuid4

import certifi
import httpx
import pytest

from telegram_agata import osint_server as server


@pytest.fixture
def service(tmp_path, monkeypatch):
    for prefix in ("AGATA_OSINT_", "OSINT_"):
        for key in (
            "ENABLED",
            "API_URL",
            "API_TOKEN",
            "API_TOKEN_FILE",
            "SUBMIT_TOKEN_FILE",
            "CA_FILE",
        ):
            monkeypatch.delenv(prefix + key, raising=False)
    read = tmp_path / "reader"
    submit = tmp_path / "submitter"
    for path, value in ((read, "test-reader"), (submit, "test-submitter")):
        path.write_text(value + "\n", encoding="ascii")
        path.chmod(0o600)
    monkeypatch.setenv("AGATA_OSINT_ENABLED", "1")
    monkeypatch.setenv("AGATA_OSINT_API_URL", "https://fixture.invalid:19443")
    monkeypatch.setenv("AGATA_OSINT_API_TOKEN_FILE", str(read))
    monkeypatch.setenv("AGATA_OSINT_SUBMIT_TOKEN_FILE", str(submit))
    requests, clients = [], []
    responses = []
    original = httpx.AsyncClient

    def respond(request):
        requests.append(request)
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    def client(**kwargs):
        assert not kwargs["trust_env"] and not kwargs["follow_redirects"]
        assert kwargs["verify"] is True or isinstance(kwargs["verify"], ssl.SSLContext)
        clients.append(kwargs)
        return original(transport=httpx.MockTransport(respond), **kwargs)

    monkeypatch.setattr(server.httpx, "AsyncClient", client)
    return requests, responses, clients


def reply(command):
    return asyncio.run(server.osint_server_reply(command))


@pytest.mark.parametrize(
    ("command", "kind", "target"),
    [
        (
            "repository Fixture-Org/Sample.Repo.GIT",
            "github_repo",
            "fixture-org/sample.repo",
        ),
        ("organization Fixture-Org", "organization", "fixture-org"),
    ],
)
def test_submit_once_and_read_its_status_with_separate_credentials(
    service, command, kind, target
):
    requests, responses, _ = service
    ident = str(uuid4())
    responses.extend(
        [
            httpx.Response(202, json={"investigation_id": ident, "status": "queued"}),
            httpx.Response(
                200,
                json={
                    "id": ident,
                    "target": target,
                    "target_type": kind,
                    "depth": "quick",
                    "collectors": ["github"],
                    "status": "running",
                },
            ),
        ]
    )
    assert "/osint_server report " + ident in reply(command)
    assert "выполняется" in reply("report " + ident)
    post, get = requests
    assert (post.method, str(post.url)) == (
        "POST",
        "https://fixture.invalid:19443/api/v1/investigations",
    )
    assert post.headers["authorization"] == "Bearer test-submitter"
    assert json.loads(post.content) == {
        "authorized": True,
        "collectors": ["github"],
        "depth": "quick",
        "target_type": kind,
        "target": target,
    }
    assert (get.method, get.url.path) == ("GET", "/api/v1/investigations/" + ident)
    assert get.headers["authorization"] == "Bearer test-reader"


@pytest.mark.parametrize(
    "command",
    [
        "repository ../users",
        "repository user/..",
        "repository user/...git",
        "repository user/name/other",
        "repository https://github.com/owner/repo",
        "repository user/name extra",
        "repository x/рrоj",
        "repository aa--bb/repo",
        "organization -test",
        "organization user/repo",
        "organization user\nextra",
        "domain host.test",
        "username ../user",
        "deep github repo",
        "repository user/name.git.git",
    ],
)
def test_out_of_scope_inputs_never_open_an_http_client(service, command):
    assert "osint_server" in reply(command)
    assert not service[0] and not service[2]


@pytest.mark.parametrize("variant", ["absent", "relative", "read-key", "wrong-origin"])
def test_fail_closed_before_submit_without_distinct_file_or_https(
    service, monkeypatch, variant
):
    if variant == "absent":
        monkeypatch.delenv("AGATA_OSINT_SUBMIT_TOKEN_FILE")
        monkeypatch.setenv("AGATA_OSINT_SUBMIT_TOKEN", "test-submitter")
    elif variant == "relative":
        monkeypatch.setenv("AGATA_OSINT_SUBMIT_TOKEN_FILE", "key.txt")
    elif variant == "read-key":
        monkeypatch.setenv(
            "AGATA_OSINT_SUBMIT_TOKEN_FILE",
            server.os.environ["AGATA_OSINT_API_TOKEN_FILE"],
        )
    else:
        monkeypatch.setenv("AGATA_OSINT_API_URL", "http://fixture.invalid")
    result = reply("organization fixture")
    assert not service[0] and not service[2]
    assert "SUBMIT_TOKEN_FILE" in result or "HTTPS" in result
    assert "test-submitter" not in result and "test-reader" not in result


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(302, headers={"location": "https://elsewhere.invalid"}),
        httpx.Response(503, text="upstream debug test-submitter"),
        httpx.Response(
            200, json={"status": "queued", "investigation_id": str(uuid4())}
        ),
        httpx.Response(202, json={"status": "queued", "id": str(uuid4())}),
        httpx.Response(
            202, json={"status": "complete", "investigation_id": str(uuid4())}
        ),
        httpx.Response(
            202, json={"status": "queued", "investigation_id": "not-a-uuid"}
        ),
        httpx.Response(202, content=b" " * 4097),
        httpx.ReadTimeout("test-submitter"),
    ],
)
def test_uncertain_post_is_never_retried_and_credentials_are_never_echoed(
    service, response
):
    service[1].append(response)
    result = reply("repository owner/project")
    assert "могла попасть" in result and "test-submitter" not in result
    assert [r.method for r in service[0]] == ["POST"]


@pytest.mark.parametrize("status", [401, 403, 422, 429])
def test_rejected_submission_is_actionable_and_never_retried(service, status):
    service[1].append(httpx.Response(status, text="private detail"))
    result = reply("organization owner")
    assert (
        "отклонил" in result and "private detail" not in result and len(service[0]) == 1
    )


def test_custom_ca_checks_certificates_and_hostnames(service, monkeypatch, tmp_path):
    ca = tmp_path / "fixture-ca.pem"
    bundle = Path(certifi.where()).read_text(encoding="ascii")
    start, end = "-----BEGIN CERTIFICATE-----", "-----END CERTIFICATE-----"
    ca.write_text(
        start + bundle.split(start, 1)[1].split(end, 1)[0] + end + "\n",
        encoding="ascii",
    )
    monkeypatch.setenv("AGATA_OSINT_CA_FILE", str(ca))
    ident = str(uuid4())
    service[1].append(
        httpx.Response(202, json={"investigation_id": ident, "status": "queued"})
    )
    assert ident in reply("organization example")
    ctx = service[2][0]["verify"]
    assert ctx.check_hostname and ctx.verify_mode == ssl.CERT_REQUIRED
    assert ctx.cert_store_stats()["x509_ca"] == 1
    ca.write_text("invalid PEM", encoding="ascii")
    assert "AGATA_OSINT_CA_FILE" in reply("organization example")
    assert len(service[2]) == len(service[0]) == 1
