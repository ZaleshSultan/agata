"""Save the owner's stopping point as an ordinary, correctable project memory."""

import asyncio
import json
import re
import time

from .desktop_actions import open_owner_site
from .desktop_files import open_shared_document
from .state import now


def project_name(text):
    text = text.strip().strip('«»"').strip()
    return text if re.fullmatch(r"[\w-][\w -]{0,63}", text) else ""


def parse_project_args(text):
    """Keep /project name topic compatible, and allow quoted multiword names."""
    match = re.fullmatch(r'(?:«([^»]+)»|"([^"]+)"|([^\s]+))(?:\s+(.*))?', text.strip())
    if not match:
        return "", ""
    return project_name(next(v for v in match.groups()[:3] if v)), match[4] or ""


def _key(project):
    return project.casefold().replace("ё", "е")


def _current(db, project=None):
    rows = db.execute(
        """SELECT id, content, metadata, updated_at FROM memories WHERE status='ACTIVE'
           AND memory_type='PROJECT' AND json_extract(metadata, '$.checkpoint_project') IS NOT NULL
           AND (expires_at IS NULL OR julianday(expires_at)>julianday('now'))
           AND (? IS NULL OR json_extract(metadata, '$.checkpoint_project')=?)
           ORDER BY id DESC""",
        (project, project),
    ).fetchall()
    return [
        (r["id"], json.loads(r["metadata"])["project"], r["content"], r["updated_at"])
        for r in rows
    ]


def _save(state, project, note, surface):
    with state.db() as db:
        db.execute("BEGIN IMMEDIATE")
        previous = _current(db, _key(project))
        if previous:
            project = previous[0][1]
        content = f"{project}: {note}"
        metadata = {"project": project, "checkpoint_project": _key(project)}
        ident = state._insert(
            db,
            content,
            "project",
            surface,
            now(),
            previous[0][0] if previous else None,
            metadata=metadata,
        )
        # A verbatim project note may already exist as an ordinary memory.
        db.execute(
            """UPDATE memories SET metadata=json_set(metadata, '$.project', ?,
                   '$.checkpoint_project', ?) WHERE id=?""",
            (project, _key(project), ident),
        )
        if previous and previous[0][0] != ident:
            db.execute(
                "UPDATE memories SET status='SUPERSEDED', embedding=NULL, updated_at=? WHERE id=?",
                (now(), previous[0][0]),
            )
        db.execute(
            "INSERT OR REPLACE INTO telegram_settings VALUES('current_project', ?)",
            (project,),
        )
        db.execute(
            "DELETE FROM telegram_settings WHERE key='pending_project_checkpoint'"
        )
    return f"Запомнила, где остановились в проекте «{project}».\n{note}"


_STOP = re.compile(
    r"(?:на сегодня вс[её]|(?:закончим|закончили) на сегодня|"
    r"сохрани (?:точку остановки|итог)(?: работы)?|запомни,? где (?:мы )?остановились)"
    r"(?:\s+(?:по проекту|в проекте)\s+([^:,.!?;—–\n]+))?"
    r"(?:[ \t]*[.:!,;—–\n]\s*(.*))?",
    re.IGNORECASE | re.DOTALL,
)
_RESUME = re.compile(
    r"(?:(?:на ч[её]м|где) (?:мы |я )?остановил(?:ись|ся|ась)"
    r"(?: (?:в проекте|по проекту|с проектом) (.+))?|"
    r"(?:давай )?продолжим(?: (?:работу над проектом |проект )?(.+))?)",
    re.IGNORECASE,
)
_OPEN = re.compile(
    r"(?:открой|покажи) (?:тот |этот |эту |ту |сохран[её]нн(?:ый|ую) )?(файл|ссылку|документ)"
    r"(?: (?:из заметки|проекта|по проекту))?",
    re.IGNORECASE,
)
_REFERENCE = re.compile(
    r'(?:^|[\s;(])(файл|документ|ссылка)\s*[:—]\s*(?:«([^»\n]+)»|"([^"\n]+)"|([^\n;]+))',
    re.IGNORECASE,
)


def _pending(state, **payload):
    state.configure(
        "pending_project_checkpoint",
        json.dumps({**payload, "expires": time.time() + 600}, ensure_ascii=False),
    )


async def project_reply(app, text, item, *, surface):
    state = app.state
    text = re.sub(r"^(?:агата|агаточка)[,\s]+", "", text.strip(), flags=re.IGNORECASE)
    plain = text.rstrip(".!? ").strip()
    slash = re.fullmatch(r"/checkpoint(?:\s+(.*))?", text, re.IGNORECASE | re.DOTALL)
    stop = _STOP.fullmatch(text)
    resume = _RESUME.fullmatch(plain)
    opening = _OPEN.fullmatch(plain)
    pending_raw = state.setting("pending_project_checkpoint")
    pending = json.loads(pending_raw) if pending_raw else {}
    if pending and pending["expires"] <= time.time():
        state.configure("pending_project_checkpoint", "")
        pending = {}
    if pending and plain.casefold() in {
        "нет",
        "не надо",
        "отмена",
        "отмени",
        "забудь",
        "спасибо",
        "/cancel",
    }:
        state.configure("pending_project_checkpoint", "")
        return {"text": "Хорошо, оставила заметки по проектам как есть."}
    active = state.setting("current_project") or ""
    project, note = active, ""
    saving = bool(stop or slash)
    if saving:
        note = ((stop[2] if stop else slash[1]) or "").strip()
        if stop and stop[1]:
            project = project_name(stop[1])
            if not project:
                return {
                    "text": "Как называется проект? Подойдут буквы, цифры, пробелы и дефисы."
                }
    elif resume:
        explicit = resume[1] or resume[2]
        project = project_name(explicit) if explicit else active
        if explicit and not project:
            return None
        # Let ordinary phrases such as «продолжим разговор о погоде» go to chat.
        if (
            resume[2]
            and "проект" not in plain.casefold()
            and _key(project) != _key(active)
        ):
            with state.db() as db:
                if not _current(db, _key(project)):
                    return None
    elif pending:
        tagged = re.fullmatch(r"(?:проект\s+|/project\s+)(.+)", plain, re.IGNORECASE)
        if pending["want"] == "project":
            value = project_name(tagged[1]) if tagged else project_name(plain)
            if value and (tagged or " " not in plain or plain.startswith(("«", '"'))):
                project, note = value, pending.get("note", "")
                saving = pending["save"]
            else:
                state.configure("pending_project_checkpoint", "")
                return None
        elif pending["want"] == "note" and re.match(
            r"^(?:итог|точка остановки)\s*[:—-]", text, re.IGNORECASE
        ):
            project = pending["project"]
            note = re.sub(
                r"^(?:итог|точка остановки)\s*[:—-]\s*", "", text, flags=re.IGNORECASE
            )
            saving = True
        else:
            state.configure("pending_project_checkpoint", "")
            return None
    elif not opening:
        return None

    if pending_raw and (resume or stop or slash):
        state.configure("pending_project_checkpoint", "")
    if saving:
        if not app.save_facts:
            return {"text": "Сохранение фактов отключено для этого запуска."}
        if len(note) > 3500:
            return {"text": "Сократи заметку до 3500 символов."}
        if not project:
            _pending(state, want="project", note=note, save=True)
            return {"text": "К какому проекту сохранить итог? Напиши «Проект Отчёт»."}
        if not note:
            _pending(state, want="note", project=project)
            return {
                "text": f"Где остановились в проекте «{project}»? Напиши «Итог: что готово и с чего начать дальше»."
            }
        return {"text": _save(state, project, note, surface)}

    if opening and not active:
        return {
            "text": "Сначала выбери проект, например «Продолжим Отчёт», затем попроси открыть документ или ссылку."
        }
    with state.db() as db:
        rows = _current(db, _key(project) if project else None)
    if not project and len(rows) > 1:
        names = ", ".join(f"«{row[1]}»" for row in rows[:10])
        if not opening:
            _pending(state, want="project", save=False)
        return {
            "text": f"Какой проект продолжим? {names}. Напиши «Продолжим название проекта»."
        }
    if not rows:
        if project:
            state.configure("current_project", project)
        label = f" по проекту «{project}»" if project else ""
        return {
            "text": f"Пока нет сохранённой точки остановки{label}. "
            "Напиши «На сегодня всё по проекту Отчёт. Введение готово, дальше — графики»."
        }
    ident, project, content, updated = rows[0]
    note = content.removeprefix(f"{project}: ")
    state.configure("current_project", project)
    if pending_raw:
        state.configure("pending_project_checkpoint", "")
    if not opening:
        answer = f"Вот где мы остановились в проекте «{project}»:\n{note}"
        state.turn(item["id"], text, answer, memory_refs=[(ident, updated)])
        return {"text": answer}
    link = opening[1].casefold() == "ссылку"
    refs = [
        next(v for v in match.groups()[1:] if v).strip().rstrip(".,")
        for match in _REFERENCE.finditer(note)
        if (match[1].casefold() == "ссылка") == link
    ]
    if len(refs) != 1:
        example = "Ссылка: https://example.org/report" if link else "Файл: графики.xlsx"
        return {
            "text": f"Укажи в итоге один подходящий ресурс отдельной строкой, например «{example}»."
        }
    if (
        type(item.get("sent_at")) is not int
        or not -60 <= time.time() - item["sent_at"] < 600
    ):
        return {"text": "Запрос на открытие устарел. Попроси открыть файл ещё раз."}
    if link:
        status, answer = await open_owner_site(refs[0])
        state.observe_tool("desktop_open_site", status)
        return {"text": answer}
    status, answer = await asyncio.to_thread(open_shared_document, state.root, refs[0])
    state.observe_tool("desktop_open_document", status)
    return {"text": answer}
