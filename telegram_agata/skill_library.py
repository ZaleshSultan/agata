"""Local recipes learned from checked tool outcomes. Only fixed vocabulary is stored."""

import json
import re

from .lifeos import OPERATIONS

# Descriptions and permissions are code-owned. Tool arguments, user text, model
# output, paths, identifiers and data returned by tools never enter a recipe.
TOOLS = {
    "lifeos_read": ("Прочитать раздел LifeOS", "lifeos_read"),
    "get_current_datetime": ("Проверить дату и время", "owner_request"),
    "calculate": ("Выполнить вычисление", "owner_request"),
    "search_diary": ("Найти локальные справочные данные", "owner_request"),
    "synthesize_speech": ("Озвучить проверенный ответ", "explicit_owner"),
}
TOPICS = {
    "study": (
        "Подготовить учебную сводку",
        r"оценк|ведомост|дедлайн|расписани|уч[её]б|предмет|grades|schedule|сабақ",
    ),
    "calculation": ("Проверить расчёт", r"посчитай|вычисли|рассчитай|calculate|есепте"),
    "recall": (
        "Восстановить факт из дневника",
        r"вспомни|дневник|памят[ьи]|recall|есің",
    ),
}
VERSION = 1


def topic_for(question):
    for name, (_, pattern) in TOPICS.items():
        if re.search(pattern, question, re.IGNORECASE):
            return name
    return None


def checked_step(name, args, result, *, verified_audio=False):
    if name not in TOOLS or result.get("status") not in {"success", "ok"}:
        return None
    if not result.get("data") and not (name == "synthesize_speech" and verified_audio):
        return None
    if name == "lifeos_read":
        operation = args.get("operation")
        return [name, operation] if operation in OPERATIONS else None
    return [name]


def valid_step(step):
    if (
        not isinstance(step, list)
        or not step
        or not isinstance(step[0], str)
        or step[0] not in TOOLS
    ):
        return False
    if step[0] == "lifeos_read":
        return len(step) == 2 and step[1] in OPERATIONS
    return len(step) == 1


class SkillLibrary:
    def __init__(self, state):
        self.state = state
        with state.db() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS memory_skills(
                id INTEGER PRIMARY KEY, topic TEXT NOT NULL, steps TEXT NOT NULL, version INTEGER NOT NULL,
                status TEXT NOT NULL, successes INTEGER NOT NULL DEFAULT 1, UNIQUE(topic,steps,version))""")

    def observe(self, question, steps):
        topic = topic_for(question)
        if not topic or not 2 <= len(steps) <= 8:
            return
        if not all(valid_step(step) for step in steps):
            return
        # Repeating one successful call is not evidence for a multi-step procedure.
        if len({tuple(step) for step in steps}) < 2:
            return
        status = (
            "candidate"
            if any(TOOLS[s[0]][1] == "explicit_owner" for s in steps)
            else "ready"
        )
        with self.state.db() as db:
            db.execute(
                """INSERT INTO memory_skills(topic,steps,version,status) VALUES(?,?,?,?)
                ON CONFLICT(topic,steps,version) DO UPDATE SET successes=successes+1""",
                (topic, json.dumps(steps), VERSION, status),
            )

    def _describe(self, row):
        steps = json.loads(row["steps"])
        return {
            "id": row["id"],
            "name": TOPICS[row["topic"]][0],
            "condition": row["topic"],
            "tools": sorted({s[0] for s in steps}),
            "steps": steps,
            "verify": "Каждый шаг вернул непустые данные и успешный статус.",
            "known_errors": ["unavailable", "empty", "partial", "stale", "error"],
            "permissions": sorted({TOOLS[s[0]][1] for s in steps}),
            "version": row["version"],
            "source": "local_verified_tool_results",
            "status": row["status"],
            "successes": row["successes"],
        }

    def guide(self, question, allowed):
        with self.state.db() as db:
            rows = db.execute(
                """SELECT * FROM memory_skills WHERE topic=? AND version=?
                AND status IN ('ready','approved') ORDER BY successes DESC,id LIMIT 8""",
                (topic_for(question), VERSION),
            )
            for row in rows:
                description = self._describe(row)
                if set(description["tools"]) <= allowed:
                    return description["steps"]
        return []

    def command(self, args):
        parts = args.split()
        with self.state.db() as db:
            if not parts:
                rows = list(
                    db.execute("SELECT * FROM memory_skills ORDER BY id DESC LIMIT 30")
                )
                return (
                    "\n".join(
                        f"{r['id']} · {TOPICS[r['topic']][0]} · v{r['version']} · {r['status']}"
                        for r in rows
                    )
                    or "Проверенных процедур пока нет."
                )
            if (
                len(parts) == 2
                and parts[0] in {"approve", "reject"}
                and re.fullmatch(r"[0-9]{1,18}", parts[1])
            ):
                changed = db.execute(
                    """UPDATE memory_skills SET status=? WHERE id=? AND version=?
                    AND status IN ('candidate','ready','approved')""",
                    (
                        "approved" if parts[0] == "approve" else "rejected",
                        int(parts[1]),
                        VERSION,
                    ),
                )
                return (
                    "Решение сохранено."
                    if changed.rowcount
                    else "Подходящая версия навыка не найдена."
                )
            if len(parts) == 1 and re.fullmatch(r"[0-9]{1,18}", parts[0]):
                row = db.execute(
                    "SELECT * FROM memory_skills WHERE id=?", (int(parts[0]),)
                ).fetchone()
                return (
                    json.dumps(self._describe(row), ensure_ascii=False, indent=2)
                    if row
                    else "Навык не найден."
                )
        return "/skills · /skills ID · /skills approve ID · /skills reject ID"
