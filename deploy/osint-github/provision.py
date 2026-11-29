"""Provision a dedicated native credential digest. Run only inside this deployment."""

import re
import sys

from app.config import get_settings
from app.db import Credential, Database, audit
from sqlalchemy import select


def main(role):
    if role not in {"viewer", "analyst"}:
        raise ValueError("Unexpected role")
    value = sys.stdin.readline(68).strip()
    if not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError("Expected a SHA-256 digest")
    name = "agata-windows-github-" + role
    with Database(get_settings()).transaction() as session:
        existing = session.scalar(select(Credential).where(Credential.name == name))
        if existing:
            if existing.role != role or existing.digest != value or existing.kind != "api":
                raise ValueError("Credential already registered with different material")
        else:
            credential = Credential(name=name, digest=value, kind="api", role=role)
            session.add(credential)
            session.flush()
            audit(session, "token_created", "deployment_operator", token_id=credential.id, role=role)


if __name__ == "__main__":
    main(sys.argv[1])
