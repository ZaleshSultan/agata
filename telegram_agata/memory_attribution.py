"""Keep answer-level references to local memory versions, without copying their text."""

import json
import os
import re
from datetime import UTC, datetime, timedelta
from uuid import uuid4
from zoneinfo import ZoneInfo

from .state import digest, now


class AnswerSources:
    def __init__(self):
        self.rows = {}
        self.marker = "AGATA_MEMORY_" + uuid4().hex[:12]

    def include(self, rows):
        for row in rows:
            if type(row.get("id")) is int and row.get("updated_at") and row.get("content"):
                self.rows[row["id"]] = row

    @property
    def instructions(self):
        return (
            "\nЕсли в ответе использована личная запись из справочных данных или search_diary, "
            "добавь отдельной последней строкой [[" + self.marker + ":ID,ID]]. "
            "Укажи только ID записей, которые служат источником твоих утверждений. "
            "Без таких записей заверши обычным текстом."
        )

    def finish(self, answer):
        pattern = r"(?m)^[ \t]*\[\[(AGATA_MEMORY_[a-f0-9]+):([^\]\n]*)\]\][ \t]*$"
        linked = []
        for marker, values in re.findall(pattern, answer):
            if marker == self.marker:
                linked.extend(int(v) for v in values.split(",") if re.fullmatch(r"-?\d{1,19}", v.strip()))
        answer = re.sub(pattern, "", answer).strip()
        # Smaller local models sometimes quote the whole record and omit the marker.
        # A complete matching phrase is evidence; shared keywords are insufficient.
        normalized = " ".join(answer.casefold().split())
        for ident, row in self.rows.items():
            phrase = " ".join(row["content"].casefold().split()).strip(".!?")
            if len(phrase) >= 16 and len(phrase.split()) >= 3 and re.search(
                r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", normalized
            ):
                linked.append(ident)
        refs = [(ident, self.rows[ident]["updated_at"]) for ident in dict.fromkeys(linked)
                if ident in self.rows]
        return answer, refs


WHY = re.compile(
    r"(?:а\s+)?(?:откуда\s+(?:(?:ты|это|об этом)\s+)*(?:знаешь|помнишь|узнала|взяла|запомнила)"
    r"(?:\s+(?:это|об этом))?|(?:почему|как)\s+ты\s+это\s+(?:помнишь|знаешь)|"
    r"(?:покажи|назови)\s+источник\s+(?:этой записи|этого воспоминания))", re.IGNORECASE
)
OUTDATED = re.compile(r"(?:нет[, ]+)?это (?:уже|больше) не (?:так|актуально)", re.IGNORECASE)
LAST_WEEK = re.compile(r"(?:нет[, ]+)?это (?:было |относилось )?(?:только |лишь )?(?:на прошлой неделе|к прошлой неделе)", re.IGNORECASE)
REPLACE = re.compile(r"(?:исправь(?:\s+(?:запись|это))?\s+на|запиши вместо этого)\s*[:—-]?\s+(.{1,5000})", re.IGNORECASE | re.DOTALL)
UPDATED = re.compile(OUTDATED.pattern + r"\s*[,.:;—-]\s*(?:теперь|сейчас)\s+(.{1,5000})", re.IGNORECASE | re.DOTALL)
SELECT = re.compile(r"(?:запись\s*№?\s*|№\s*)([1-9]\d{0,2})\s*[:,—-]\s*(.+)", re.IGNORECASE | re.DOTALL)


def _description(row):
    meta = json.loads(row["metadata"])
    source = row["source"]
    if source == "USER_EXPLICIT":
        place = {"telegram": " в Telegram", "desktop": " на ноутбуке"}.get(meta.get("origin"), "")
        label = "Подтверждённая тобой запись" + place
    elif source == "CONSOLIDATION":
        label = "Мой вывод из записей"
    elif source == "CONVERSATION" and meta.get("extraction") in {"owner_statement", "llm"}:
        label = "Фраза из разговора, которую я выделила автоматически"
    else:
        label = {"CONVERSATION": "Запись из разговора", "IMPORT": "Импортированная запись",
                 "SYSTEM": "Служебная запись"}.get(source, "Запись памяти")
    raw_date = row["created_at"]
    day = ""
    if raw_date:
        try:
            instant = datetime.fromisoformat(raw_date)
            if instant.tzinfo:
                instant = instant.astimezone(ZoneInfo(os.getenv("AGATA_TIMEZONE", "Asia/Qyzylorda")))
            day = instant.date().isoformat()
        except ValueError:
            pass
    return f"{label}" + (f", сохранена {day}" if day else "") + f". Текст записи — «{row['content']}»."


def _current_refs(state, target):
    with state.db() as db:
        return db.execute(
            """SELECT r.memory AS id,r.version,m.content,m.source,m.metadata,m.created_at,
                      (m.status='ACTIVE' AND m.updated_at=r.version AND
                       (m.expires_at IS NULL OR julianday(m.expires_at)>julianday('now'))) AS current
               FROM answer_memory_refs r LEFT JOIN memories m ON m.id=r.memory
               WHERE r.message=? ORDER BY r.position""", (target,)
        ).fetchall()


def _revise(state, row, action, replacement, surface, message_id, question):
    stamp = now()
    with state.db() as db:
        db.execute("BEGIN IMMEDIATE")
        receipt = db.execute("SELECT answer FROM owner_turns WHERE message_id=? AND question=?",
                             (message_id, question)).fetchone()
        if receipt:
            return receipt["answer"]
        current = db.execute(
            """SELECT * FROM memories WHERE id=? AND updated_at=? AND status='ACTIVE'
               AND (expires_at IS NULL OR julianday(expires_at)>julianday('now'))""",
            (row["id"], row["version"])
        ).fetchone()
        if not current:
            return None
        meta = json.loads(current["metadata"])
        refs = []
        if action == "replace":
            if replacement == current["content"]:
                reply = "Эта формулировка уже записана."
                refs = [(row["id"], row["version"])]
            else:
                db.execute("UPDATE memories SET status='SUPERSEDED',updated_at=? WHERE id=?", (stamp, row["id"]))
                group = meta.get("group", "project" if current["memory_type"] == "PROJECT" else "profile")
                ident = state._insert(db, replacement, group, surface, stamp, row["id"],
                                      kind=current["memory_type"], metadata=meta, expires_at=current["expires_at"])
                version = db.execute("SELECT updated_at FROM memories WHERE id=?", (ident,)).fetchone()[0]
                refs = [(ident, version)]
                reply = f"Исправила запись. Теперь в ней — «{replacement}»."
        else:
            until = stamp
            if action == "week":
                today = datetime.now(ZoneInfo(os.getenv("AGATA_TIMEZONE", "Asia/Qyzylorda")))
                end = today.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=today.weekday())
                until = end.astimezone(UTC).isoformat()
                start = (end - timedelta(days=7)).date().isoformat()
                meta["valid_from"] = start
                reply = (f"Отметила, что запись «{row['content']}» относилась к неделе "
                         f"с {start} по {(end - timedelta(days=1)).date().isoformat()}.")
            else:
                reply = f"Отметила запись «{row['content']}» как неактуальную."
            db.execute("UPDATE memories SET status='EXPIRED',expires_at=?,metadata=?,updated_at=? WHERE id=?",
                       (until, json.dumps(meta, ensure_ascii=False), stamp, row["id"]))
        if replacement != current["content"]:
            db.execute("INSERT OR IGNORE INTO telegram_tombstones VALUES(?)", (digest(current["content"]),))
        state.turn(message_id, question, reply, memory_refs=refs, connection=db)
    return reply


def followup(state, text, item, *, direct, writable, surface):
    original = text
    text = re.sub(r"^(?:агата|агаточка)[,\s]+", "", text.strip(), flags=re.IGNORECASE).rstrip(" .!?")
    selected = SELECT.fullmatch(text)
    number = int(selected[1]) if selected else None
    if selected:
        text = selected[2]
    replacement = REPLACE.fullmatch(text) or UPDATED.fullmatch(text)
    if WHY.fullmatch(text):
        action = "why"
    elif LAST_WEEK.fullmatch(text):
        action = "week"
    elif OUTDATED.fullmatch(text):
        action = "outdated"
    elif replacement:
        action = "replace"
    else:
        return None
    if not direct:
        return "Спроси меня об этой записи своим сообщением."
    if action != "why" and not writable:
        return "Изменение памяти отключено для этого запуска."
    if state.referenced_turn(item["id"], False) == original:
        return state.referenced_turn(item["id"], True)
    target = item.get("reply_origin")
    if target is None and not item.get("reply_to"):
        target = state.setting("last_owner_reply_id")
    rows = _current_refs(state, target)
    if not rows:
        if action == "replace" and not number:
            return None
        return "С этим ответом не связана проверяемая запись памяти. Укажи нужную запись через /memory."
    if number is not None and number > len(rows):
        answer = f"У этого ответа {len(rows)} записей. Укажи номер из списка."
        state.turn(item["id"], original, answer, memory_refs=[(r["id"], r["version"]) for r in rows])
        return answer
    chosen = [rows[number - 1]] if number is not None else rows
    refs = [(row["id"], row["version"]) for row in chosen]
    if action == "why" or len(chosen) > 1:
        lines = [_description(row) if row["current"] else "Запись изменилась или больше не актуальна."
                 for row in chosen]
        answer = "\n".join(f"{i}. {s}" for i, s in enumerate(lines, 1)) if len(lines) > 1 else lines[0]
        if action != "why":
            answer += "\nКакую запись изменить? Например, «Запись 2: это уже не так»."
    elif not chosen[0]["current"]:
        answer = "Эта версия записи уже изменилась или больше не актуальна."
    else:
        answer = _revise(state, chosen[0], action, replacement[1].strip() if replacement else None,
                         surface, item["id"], original)
        if answer is not None:
            return answer
        answer = "Эта версия записи уже изменилась. Найди актуальную через /memory."
        refs = []
    state.turn(item["id"], original, answer, memory_refs=refs)
    return answer
