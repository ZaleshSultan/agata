"""The owner's saved reminder list. Times are metadata; there is no scheduler here."""

import hashlib
import json
import re
import sqlite3
import uuid
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

from memory.repository import user_timezone
from tools.reminder import _create_reminders_table

from .state import snapshot

_WHEN = (
    r"(?:\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d{1,6})?)?(?:Z|[+-]\d{2}:\d{2})?"
    r"|(?:сегодня|завтра|послезавтра)\s+(?:в\s+)?\d{1,2}:\d{2})"
)
_LIST = re.compile(
    r"(?:покажи|покажите|прочитай|выведи|открой)\s+(?:(?:мне|мои|мой|сохран[её]нные|активные)\s+)*"
    r"(?:список\s+(?:моих\s+)?напоминаний|напоминания)|что\s+у\s+меня\s+в\s+списке\s+напоминаний",
    re.IGNORECASE,
)
_ADD = re.compile(
    r"(?:добавь|добавьте|запиши|внеси)\s+(?:мне\s+)?в\s+(?:мой\s+)?список\s+напоминаний\b[\s:—–-]*(.*)",
    re.IGNORECASE,
)
_HELP = "Укажи название, дату и время. Например, /reminders add 2026-12-15 18:30 Подготовить заметки. Время сохраняется в списке. Уведомления не отправляются."
_PAGE_SIZE = 12


def _when(value):
    zone = user_timezone()
    relative = re.fullmatch(
        r"(сегодня|завтра|послезавтра)\s+(?:в\s+)?(\d{1,2}):(\d{2})",
        value,
        re.IGNORECASE,
    )
    if relative:
        day = datetime.now(zone).date() + timedelta(
            days={"сегодня": 0, "завтра": 1, "послезавтра": 2}[relative[1].casefold()]
        )
        return datetime(
            day.year,
            day.month,
            day.day,
            int(relative[2]),
            int(relative[3]),
            tzinfo=zone,
        )
    stamp = datetime.fromisoformat(value)
    return (
        stamp.replace(tzinfo=zone) if stamp.tzinfo is None else stamp.astimezone(zone)
    )


def _parse(item):
    leading = re.fullmatch(rf"({_WHEN})\s*(?:[|—–]\s*|\s+)(.+)", item, re.IGNORECASE)
    if leading:
        stamp, title = leading.groups()
    else:
        trailing = re.fullmatch(
            rf"(.+?)(?:\s*\|\s*|\s+(?:(?:на|к)\s+)?)({_WHEN})", item, re.IGNORECASE
        )
        if not trailing:
            raise ValueError
        title, stamp = trailing.groups()
    title = title.strip().strip('«»"').strip()
    if not 1 <= len(title) <= 1000 or any(ord(ch) < 32 for ch in title):
        raise ValueError
    return title, _when(stamp)


def _columns(db):
    return {row[1] for row in db.execute("pragma table_info(reminders)")}


def _coalesce(names, columns, default):
    fields = [name for name in names if name in columns]
    return "coalesce(" + ",".join(fields + [default]) + ")" if fields else default


def _rows(db, columns, *, page=None):
    if not columns:
        return []
    due = _coalesce(("due_datetime", "datetime_iso"), columns, "null")
    done = _coalesce(("is_done", "done"), columns, "0")
    created = "created_at" if "created_at" in columns else "null"
    query = f"select id,title,{due},{done},{created} from reminders"
    if page is None:
        return db.execute(query + " order by id").fetchall()
    return db.execute(
        f"{query} where {done}=0 order by {due},id limit ? offset ?",
        (_PAGE_SIZE + 1, (page - 1) * _PAGE_SIZE),
    ).fetchall()


def _insert(db, columns, title, due, done=0, created=None):
    if not columns:
        _create_reminders_table(db)
        columns = _columns(db)
    values = {
        "title": title,
        "due_datetime": due,
        "datetime_iso": due,
        "is_done": done,
        "done": done,
        "created_at": created or datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S"),
    }
    fields = [field for field in values if field in columns]
    placeholders = ",".join("?" for _ in fields)
    return db.execute(
        f"insert into reminders({','.join(fields)}) values({placeholders})",
        [values[field] for field in fields],
    ).lastrowid


def _display_time(value):
    try:
        stamp = _when(value)
        return stamp.isoformat(
            sep=" ",
            timespec="seconds" if stamp.second or stamp.microsecond else "minutes",
        )
    except (TypeError, ValueError, OverflowError):
        return "время не распознано"


def reminder_list_reply(state, text):
    value = text.strip()
    add = None
    page = 1
    if re.match(r"^/reminders(?:\s|$)", value, re.IGNORECASE):
        args = value.split(maxsplit=1)
        command = args[1] if len(args) == 2 else ""
        show = re.fullmatch(r"(?:list(?:\s+([1-9]\d{0,5}))?)?", command, re.IGNORECASE)
        if show:
            page = int(show[1] or 1)
        elif new := re.fullmatch(r"add(?:\s+(.*))?", command, re.IGNORECASE):
            add = new[1] or ""
        else:
            return {"text": "Просмотр: /reminders. " + _HELP}
    elif new := _ADD.fullmatch(value):
        add = new[1].strip()
    elif not _LIST.fullmatch(value.rstrip(".!?").strip()):
        return None
    try:
        if add is not None:
            try:
                title, due = _parse(add)
            except (ValueError, OverflowError):
                return {"text": _HELP}
            with state.db() as db:
                db.execute("begin immediate")
                _insert(db, _columns(db), title, due.isoformat())
            return {
                "text": f"Добавила в список: «{title}» — {_display_time(due.isoformat())}. Уведомления не отправляются."
            }
        with state.db() as db:
            rows = _rows(db, _columns(db), page=page)
        if not rows:
            return {
                "text": "Нет активных напоминаний."
                if page == 1
                else "На этой странице напоминаний нет."
            }
        lines = ["Активные напоминания"] + [
            f"• {_display_time(row[2])} — {row[1]}" for row in rows[:_PAGE_SIZE]
        ]
        if len(rows) > _PAGE_SIZE:
            lines.append(f"Дальше: /reminders list {page + 1}")
        return {"text": "\n".join(lines)}
    except sqlite3.Error:
        return {"text": "Не удалось открыть или обновить список напоминаний."}


def _identity(row):
    """Compare equivalent times across offsets and distinguish active/completed."""
    try:
        title = " ".join(row[1].split()).casefold()
        if (
            not title
            or not re.match(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}", row[2])
            or row[3] not in (0, 1)
        ):
            return None
        stamp = _when(row[2]).astimezone(UTC).isoformat()
        return title, stamp, row[3]
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None


def merge_reminders(source, root, *, source_key="desktop"):
    """Merge an existing source snapshot into an existing shared DB. Never update source or overwrite local edits."""
    source, root = Path(source).resolve(), Path(root).resolve()
    target = root / "agata.db"
    if source == target or not source_key:
        raise ValueError("Раздельные источник и назначение обязательны.")
    counts = {"added": 0, "dedup": 0, "conflicts": 0}
    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as src:
        rows = _rows(src, _columns(src))
    if not rows:
        return counts
    with (
        closing(
            sqlite3.connect(target.as_uri() + "?mode=rw", uri=True, timeout=15)
        ) as db,
        db,
    ):
        db.execute("begin immediate")
        has_imports = db.execute(
            "select 1 from sqlite_master where name='owner_reminder_imports' and type='table'"
        ).fetchone()
        tracked = (
            {
                row_id: (target_id, fingerprint)
                for row_id, target_id, fingerprint in db.execute(
                    "select source_id,target_id,fingerprint from owner_reminder_imports where source_key=?",
                    (source_key,),
                )
            }
            if has_imports
            else {}
        )
        current = {row[0]: _identity(row) for row in _rows(db, _columns(db))}
        backed_up = False
        for row in rows:
            source_id, title, due, done, created = row
            identity = _identity(row)
            if identity is None:
                counts["conflicts"] += 1
                continue
            fingerprint = hashlib.sha256(
                json.dumps(identity, ensure_ascii=False).encode()
            ).hexdigest()
            if source_id in tracked:
                target_id, previous = tracked[source_id]
                match = previous == fingerprint and current.get(target_id) == identity
                counts["dedup" if match else "conflicts"] += 1
                continue
            matches = [
                target_id for target_id, values in current.items() if values == identity
            ]
            disagree = any(
                values and values[:2] == identity[:2] and values[2] != done
                for values in current.values()
            )
            if disagree or len(matches) > 1:
                counts["conflicts"] += 1
                continue
            if not backed_up:
                backup = root / "backups" / ("reminders-" + uuid.uuid4().hex)
                backup.mkdir(mode=0o700, parents=True)
                snapshot(target, backup / "shared-before.db")
                snapshot(source, backup / "source.db")
                db.execute("""create table if not exists owner_reminder_imports (
                    source_key text not null, source_id integer not null, target_id integer not null,
                    fingerprint text not null, primary key(source_key, source_id))""")
                backed_up = True
            if matches:
                target_id = matches[0]
                counts["dedup"] += 1
            else:
                target_id = _insert(db, _columns(db), title, due, done, created)
                current[target_id] = identity
                counts["added"] += 1
            db.execute(
                "insert into owner_reminder_imports values(?,?,?,?)",
                (source_key, source_id, target_id, fingerprint),
            )
    return counts
