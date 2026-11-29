"""Opt-in morning-plan delivery adapter for an existing owner-authenticated runtime.

No thread, account, Telegram sender or startup hook is created by importing this
module. The runtime invokes poll() and supplies its established delivery callback.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable
from zoneinfo import ZoneInfo

from lifeos_client import StudyPlanClient, validate_study_plan


DeliveryCallback = Callable[[dict[str, Any]], bool | Awaitable[bool]]


class StudyCoachStateError(Exception):
    def __init__(self) -> None:
        super().__init__("Не удалось сохранить состояние уведомления; отправка не подтверждена.")


def _is_quiet(current: str, start: str, end: str) -> bool:
    if start == end:
        return False
    return start <= current < end if start < end else current >= start or current < end


class StudyCoachPoller:
    """Reserve once per stable owner/date before a sync or async delivery attempt.

    A callback must return exactly True only after its transport acknowledges
    delivery. Exceptions/False/None are ambiguous: the reservation is retained,
    including across restarts. This prevents duplicate retries but can lose a
    notification after a crash. It is not an exactly-once delivery guarantee.
    """

    def __init__(
        self,
        client: StudyPlanClient,
        *,
        owner_key: str,
        state_path: str | Path,
        enabled: bool = False,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if not isinstance(owner_key, str) or not owner_key.strip() or len(owner_key) > 200:
            raise ValueError("A stable local owner key is required")
        if not isinstance(enabled, bool):
            raise ValueError("enabled must be a boolean")
        self.client = client
        # The ledger stores no identity, credentials, task titles or plan content.
        self._owner_key = hashlib.sha256(owner_key.encode("utf-8")).hexdigest()
        self._state_path = Path(state_path)
        self.enabled = enabled
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    def _connect(self) -> sqlite3.Connection:
        connection = None
        try:
            self._state_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            if self._state_path.is_symlink():
                raise OSError("state_symlink")
            try:
                fd = os.open(self._state_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            except FileExistsError:
                pass
            else:
                os.close(fd)
            connection = sqlite3.connect(self._state_path, timeout=3)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS study_coach_deliveries (
                    owner_key TEXT NOT NULL,
                    plan_date TEXT NOT NULL,
                    state TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (owner_key, plan_date)
                )
            """)
            return connection
        except (OSError, sqlite3.Error):
            if connection is not None:
                connection.close()
            raise StudyCoachStateError() from None

    def _reserve(self, plan_date: str, now: datetime) -> str:
        connection = self._connect()
        try:
            with connection:
                cursor = connection.execute(
                    "INSERT OR IGNORE INTO study_coach_deliveries VALUES (?, ?, 'reserved', ?)",
                    (self._owner_key, plan_date, now.isoformat()),
                )
                if cursor.rowcount == 1:
                    return "reserved"
                state = connection.execute(
                    "SELECT state FROM study_coach_deliveries WHERE owner_key = ? AND plan_date = ?",
                    (self._owner_key, plan_date),
                ).fetchone()[0]
                return "already_delivered" if state == "delivered" else "delivery_unknown"
        except sqlite3.Error:
            raise StudyCoachStateError() from None
        finally:
            connection.close()

    def _record(self, plan_date: str, state: str) -> None:
        connection = self._connect()
        try:
            with connection:
                updated = connection.execute(
                    "UPDATE study_coach_deliveries SET state = ?, updated_at = ? "
                    "WHERE owner_key = ? AND plan_date = ?",
                    (state, self._clock().isoformat(), self._owner_key, plan_date),
                )
                if updated.rowcount != 1:
                    raise StudyCoachStateError()
        except sqlite3.Error:
            raise StudyCoachStateError() from None
        finally:
            connection.close()

    async def poll(self, deliver: DeliveryCallback) -> str:
        if not self.enabled:
            return "disabled"
        if not callable(deliver):
            raise ValueError("An owner-bound delivery callback is required")
        # Existing async Telegram runtimes must not block on the synchronous HTTPS read.
        raw_plan = await asyncio.to_thread(self.client.get_study_plan)
        now = self._clock()
        plan = validate_study_plan({"data": raw_plan}, now=now)
        preferences = plan["notifications"]
        if not preferences["enabled"]:
            return "notifications_disabled"
        local = now.astimezone(ZoneInfo(plan["timezone"]))
        if plan["date"] != local.date().isoformat():
            return "not_today"
        current_time = local.strftime("%H:%M")
        if current_time < preferences["morningTime"]:
            return "not_due"
        if _is_quiet(current_time, preferences["quietStart"], preferences["quietEnd"]):
            return "quiet_hours"
        result = self._reserve(plan["date"], now)
        if result != "reserved":
            return result
        try:
            delivered = deliver(plan)
            if inspect.isawaitable(delivered):
                delivered = await delivered
        except asyncio.CancelledError:
            self._record(plan["date"], "unknown")
            raise
        except Exception:
            self._record(plan["date"], "unknown")
            return "delivery_unknown"
        state = "delivered" if delivered is True else "unknown"
        self._record(plan["date"], state)
        return "delivered" if state == "delivered" else "delivery_unknown"

    def poll_sync(self, deliver: DeliveryCallback) -> str:
        """For a synchronous runtime; async callers should await poll() instead."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.poll(deliver))
        raise RuntimeError("Use await poll() inside an event loop")
