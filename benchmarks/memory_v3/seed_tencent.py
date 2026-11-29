"""Seed a disposable, separately running Tencent Core/Knowledge pair for the benchmark.

Run with KNOWLEDGE_DATA_DIR pointing to its empty synthetic Knowledge volume.
Restart Knowledge after this script so its regular restore path indexes the pages.
The output manifest contains temporary service credentials; keep it outside Git.
"""

import argparse
import csv
import http.client
import json
import os
import secrets
import sqlite3
from pathlib import Path


def seed(output, core_port, knowledge_port, knowledge_dir):
    if output.exists():
        raise ValueError("Select a fresh private manifest path")
    core = f"http://127.0.0.1:{core_port}"
    knowledge = f"http://127.0.0.1:{knowledge_port}"
    service = "bench_" + secrets.token_hex(8)
    gateway_key = os.environ["TDAI_GATEWAY_API_KEY"]
    knowledge_key = os.environ["KNOWLEDGE_SERVICE_KEY"]

    def post(base, path, body, user_key=""):
        headers = {
            "Authorization": "Bearer "
            + (gateway_key if base == core else knowledge_key),
            "x-tdai-service-id": service,
            "Content-Type": "application/json",
        }
        if user_key:
            headers["x-tdai-user-key"] = user_key
        port = core_port if base == core else knowledge_port
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            conn.request("POST", path, json.dumps(body).encode(), headers)
            response = conn.getresponse()
            if not 200 <= response.status < 300:
                raise RuntimeError(
                    f"Tencent fixture setup failed at {path} (HTTP {response.status})"
                )
            packet = json.load(response)
        finally:
            conn.close()
        if packet.get("code") != 0:
            raise RuntimeError("Tencent fixture setup failed at " + path)
        return packet["data"]

    admin_key = secrets.token_hex(32)
    post(
        core,
        "/v3/internal/meta/user/init-admin",
        {"username": "fixture-admin", "user_key": admin_key},
    )
    user = post(core, "/v3/meta/user/create", {"username": "fixture-reader"}, admin_key)
    uid, user_key = user["user_id"], user["default_user_key"]
    team = post(
        core,
        "/v3/meta/team/create",
        {"name": "Synthetic", "owner_user_id": uid},
        user_key,
    )["team_id"]
    agent = post(
        core,
        "/v3/meta/agent/create",
        {"name": "Fixture reader", "team_id": team, "owner_user_id": uid},
        user_key,
    )["agent_id"]
    wiki = post(
        knowledge,
        "/v3/wiki/create",
        {"team_id": team, "user_id": uid, "name": "Synthetic corpus"},
    )["wiki_id"]
    post(
        core,
        "/v3/meta/asset/create",
        {
            "asset_id": wiki,
            "team_id": team,
            "asset_type": "llm_wiki",
            "name": "Synthetic corpus",
            "owner_user_id": uid,
            "source_type": "manual",
            "visibility": "team",
            "status": "approved",
        },
        user_key,
    )
    post(
        core,
        "/v3/meta/agent-fixed-asset/set",
        {
            "agent_id": agent,
            "bindings": [
                {
                    "asset_id": wiki,
                    "asset_type": "llm_wiki",
                    "created_by": uid,
                    "injection_mode": "tool",
                }
            ],
        },
        user_key,
    )

    # Hydrate already-authored pages. This measures retrieval without scoring
    # a generator on how much of the benchmark corpus it happened to rewrite.
    db_path = knowledge_dir / "knowledge.db"
    with sqlite3.connect(db_path.resolve().as_uri() + "?mode=rw", uri=True) as conn:
        row = conn.execute(
            "SELECT status FROM knowledge_wiki WHERE service_id=? AND team_id=? AND wiki_id=?",
            (service, team, wiki),
        ).fetchone()
        if row != ("draft",):
            raise RuntimeError(
                "The volume does not contain the newly created synthetic Wiki"
            )
        folder = knowledge_dir / service / team / wiki / "wiki" / "concepts"
        folder.mkdir(exist_ok=True, parents=True)
        with Path(__file__).with_name("corpus.tsv").open(encoding="utf-8") as f:
            docs = [
                (r["topic"], r["content"]) for r in csv.DictReader(f, delimiter="\t")
            ]
        docs.append(
            (
                "Agata lantern",
                "The Agata benchmark lantern uses the codename Heliotrope.",
            )
        )
        for idx, (_, content) in enumerate(docs):
            (folder / f"bench-{idx:03}.md").write_text(
                content + "\n", encoding="utf-8", newline="\n"
            )
        conn.execute(
            "UPDATE knowledge_wiki SET status='ready',page_count=? WHERE service_id=? AND team_id=? AND wiki_id=?",
            (len(docs), service, team, wiki),
        )
    fixture = {
        "core_url": core,
        "knowledge_url": knowledge,
        "gateway_key": gateway_key,
        "knowledge_key": knowledge_key,
        "user_key": user_key,
        "service_id": service,
        "team_id": team,
        "agent_id": agent,
        "projects": {"agata": [wiki]},
    }
    fd = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(fixture, f)
    print(
        f"Seeded {len(docs)} synthetic pages. Restart the isolated Knowledge process before measuring."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--core-port", type=int, default=18420)
    parser.add_argument("--knowledge-port", type=int, default=18421)
    args = parser.parse_args()
    seed(
        args.output,
        args.core_port,
        args.knowledge_port,
        Path(os.environ["KNOWLEDGE_DATA_DIR"]),
    )
