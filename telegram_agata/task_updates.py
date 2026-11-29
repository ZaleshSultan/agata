"""Resolve an owner's task edits to specific, versioned LifeOS records."""

import asyncio
from datetime import date, timedelta
import json
import os
import re
import time

from .planning import describe


_STATE = "lifeos_task_edits"
_DAYS = ("понедельник", "вторник", "среду", "четверг", "пятницу", "субботу", "воскресенье")
_DONE = r"(?:сдал[аи]?|сделал[аи]?|закончил[аи]?|выполнил[аи]?)"
_ACADEMIC = r"(?:лаб[уа]|лабораторн\w*|задач[ау]|доклад|отч[её]т|домашк[ау]|проект|задани[ея])\b"
_EDIT = re.compile(r"\b(?:перенеси|передвинь|отложи|заверши|закрой|отметь|сдал[аи]?|сделал[аи]?|выполнил[аи]?|закончил[аи]?)\b")
_SKIP = {"по", "на", "для", "из", "в", "к", "с", "о", "и", "за", "мне", "мою"}
_ORDINALS = {"первую": 1, "первый": 1, "первое": 1, "вторую": 2, "второй": 2,
             "второе": 2, "третью": 3, "третий": 3, "третье": 3}


def _clause(text):
    text = re.sub(r"^(?:готово|пожалуйста)[, ]+", "", text)
    move = r"(?:перенеси|передвинь|отложи)"
    match = re.fullmatch(rf"(?:{move} (.+?)|(.+?) {move}) на (.+)", text)
    if match:
        return {"op": "task_reschedule", "query": match[1] or match[2], "when": match[3]}
    match = re.fullmatch(r"(?:закрой|заверши|отметь выполненной) задачу (.+)|отметь задачу (.+?) (?:как )?выполненной", text)
    if not match:
        match = re.fullmatch(rf"(?:я )?{_DONE} ({_ACADEMIC}.*)|({_ACADEMIC}.*?) (?:я )?{_DONE}", text)
    if match:
        return {"op": "task_complete", "query": match[1] or match[2]}
    return None


def _tokens(value):
    words = re.findall(r"[а-яa-z0-9]+", value.casefold().replace("ё", "е"))
    tokens = set()
    for word in words:
        if word in _SKIP:
            continue
        if re.fullmatch(r"лаб[ауы]?|лабораторн[а-я]*", word):
            tokens.add("лаб")
        else:
            stem = re.sub(r"(?:иями|ами|ями|ого|ему|ому|ую|ой|ая|ые|ий|ия|ие|ов|ев|ам|ям|ах|ях|ы|и|у|ю|е|а|я)$", "", word)
            tokens.add(stem if len(stem) >= 3 else word)
    return tokens


def _matches(query, items):
    query = re.sub(r"^(?:мне |мою )?задачу ", "", query).strip(' «»"')
    exact = [row for row in items if row["title"].casefold() == query.casefold()]
    required = _tokens(query)
    return exact or [row for row in items if required and required <= _tokens(row["title"])]


def _day(value, today):
    if value in {"сегодня", "завтра", "послезавтра"}:
        return today + timedelta(days=("сегодня", "завтра", "послезавтра").index(value))
    if value in _DAYS:
        return today + timedelta(days=(_DAYS.index(value) - today.weekday()) % 7 or 7)
    try:
        result = date.fromisoformat(value)
        return result if result.isoformat() == value else None
    except ValueError:
        return None


def _question(edit):
    rows = edit["choices"]
    options = []
    for index, row in enumerate(rows, 1):
        due = row.get("due_at")
        options.append(f'{index}. {row["title"]}' + (f" · {due}" if due else ""))
    return f'Какая задача имеется в виду под «{edit["query"]}»? Ответь номером.\n' + "\n".join(options)


async def task_update_reply(state, client, text, request_id):
    """Return reply text for a trusted, direct owner edit or choice, otherwise None."""
    raw = " ".join(text.casefold().replace("ё", "е").split())
    raw = re.sub(r"^(?:агата[, ]+|пожалуйста[, ]+)+", "", raw).strip(" .!")
    # Questions, hypotheticals, and negations are not declarations of completion.
    if len(raw) > 700 or "?" in raw or (raw != "не надо" and re.search(r"\b(?:если|не|когда|почему|зачем|разве|вдруг)\b", raw)):
        return None
    record = json.loads(state.setting(_STATE) or "{}")
    receipts = record.setdefault("replies", {})
    key = str(request_id)
    if key in receipts:
        return receipts[key]
    pending = record.get("pending")
    if pending and pending["expires"] <= time.time():
        record.pop("pending")
        pending = None

    def save():
        state.configure(_STATE, json.dumps(record, ensure_ascii=False))

    def reply(message, *, done=False):
        if done or any(len(edit["choices"]) > 1 for edit in pending["edits"]):
            receipts[key] = message
            if done:
                receipts[pending["origin"]] = message
            while len(receipts) > 30:
                receipts.pop(next(iter(receipts)))
        if done:
            record.pop("pending", None)
        save()
        return message

    new_edits = []
    if _EDIT.search(raw):
        # Split conjunctions only between edit clauses, never split a task title
        # such as «физика и математика».
        parts = re.split(r"\s*[,;]\s*(?:(?:а|и)\s+)?|\s+а\s+", raw)
        for part in parts:
            if " и " in part:
                left, _, right = part.partition(" и ")
                if _clause(left) and _clause(right):
                    new_edits.extend((_clause(left), _clause(right)))
                    continue
            new_edits.append(_clause(part))
        if any(edit is None for edit in new_edits):
            if any(new_edits):
                return "Разбери просьбу на отдельные сообщения, чтобы я точно выбрала задачи."
            return None

    if pending and raw in {"отмена", "отмени", "не надо"}:
        return reply("Оставшиеся изменения отменены.", done=True)
    retry = pending and (key in {pending["origin"], pending.get("choice_id")}
                         or raw in {pending.get("text"), "повтори изменение", "повтори изменения"})
    number = re.fullmatch(r"(?:(?:вариант|номер|задач[ау])\s+)?(\d{1,2})", raw)
    choice = _ORDINALS.get(raw, int(number[1]) if number else None)
    if not (new_edits or retry or (pending and choice is not None)):
        if pending and any(len(edit["choices"]) > 1 for edit in pending["edits"]):
            record.pop("pending")
            save()
        return None
    if os.getenv("AGATA_LIFEOS_TASK_WRITE", "").casefold() not in {"1", "true", "yes", "on"}:
        return "Запись задач LifeOS выключена. Для неё нужна настройка AGATA_LIFEOS_TASK_WRITE."
    if new_edits and not retry:
        listing = await asyncio.to_thread(client.read, "tasks")
        if listing.get("status") not in {"success", "empty"} or listing["data"].get("truncated"):
            if listing.get("status") == "partial":
                return "LifeOS вернула неполный список задач. По нему нельзя однозначно выбрать задачу."
            return "Не удалось проверить открытые задачи. " + describe(listing)
        data = listing["data"]
        for edit in new_edits:
            if "when" in edit:
                try:
                    day = _day(edit["when"], date.fromisoformat(data["date"]))
                except (KeyError, ValueError, TypeError):
                    day = None
                if not day:
                    return "Укажи дату в формате ГГГГ-ММ-ДД, день недели или «завтра»."
                edit["date"] = day.isoformat()
            hits = _matches(edit["query"], data.get("items", []))
            if not hits:
                return f'Среди открытых задач LifeOS не нашла «{edit["query"]}». Уточни название.'
            if len(hits) > 12:
                return f'Под «{edit["query"]}» подходит слишком много задач. Уточни название.'
            if any(not row.get("ref") or not row.get("updated_at") for row in hits):
                return "Для изменения задач требуется обновлённый API LifeOS."
            edit["choices"] = hits
        pending = {"origin": key, "text": raw, "expires": time.time() + 900, "edits": new_edits, "results": []}
        record["pending"] = pending
    if choice is not None and not retry:
        ambiguous = next((e for e in pending["edits"] if len(e["choices"]) > 1), None)
        if not ambiguous:
            return None
        if not 1 <= choice <= len(ambiguous["choices"]):
            return _question(ambiguous)
        ambiguous["choices"] = [ambiguous["choices"][choice - 1]]
        pending["choice_id"] = key
    for edit in pending["edits"]:
        if len(edit["choices"]) > 1:
            return reply(_question(edit))
    # Pin all records and their versions before any write, including on redelivery.
    refs = [e["choices"][0]["ref"] for e in pending["edits"]]
    if len(refs) != len(set(refs)):
        return reply("Для одной задачи указано несколько изменений. Пришли их отдельными сообщениями.", done=True)
    save()
    while len(pending["results"]) < len(pending["edits"]):
        edit = pending["edits"][len(pending["results"])]
        row = edit["choices"][0]
        result = await asyncio.to_thread(client.update_task, edit["op"], row["ref"], row["updated_at"], edit.get("date"))
        state.observe_tool("lifeos_" + edit["op"], result["status"])
        if result["status"] != "success":
            detail = result.get("detail")
            if detail == "task_changed":
                error = f'Задача «{row["title"]}» изменилась. Повтори просьбу, чтобы выбрать её заново.'
            elif detail == "scope_or_profile_denied":
                error = f'LifeOS отклонила изменение «{row["title"]}». Проверь право {edit["op"]} для своего профиля.'
            else:
                error = f'Изменение «{row["title"]}» не подтверждено. ' + describe(result) + ' Скажи «повтори изменение».'
            return reply("\n".join([*pending["results"], error]), done=detail in {"task_changed", "scope_or_profile_denied"})
        answer = f'Перенесла «{row["title"]}» на {edit["date"]}.' if edit.get("date") else f'Закрыла задачу «{row["title"]}».'
        pending["results"].append(answer)
        save()
    return reply("\n".join(pending["results"]), done=True)
