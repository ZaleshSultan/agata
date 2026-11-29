"""Typed tools scoped to one owner request; model input cannot extend permissions."""

import asyncio
from datetime import datetime
import json
import os
import re
import time
from zoneinfo import ZoneInfo

import jsonschema

from tools import calc
from .academic_routing import lifeos_tool_requested
from .search import research as search
from .search_intent import osint_authorized, public_topic, queries_for, search_authorized
from .public_sources import investigate, KINDS
from .auth import ServiceError
from .state import GROUP_TYPES, now
from .skill_library import checked_step
from memory.models import MemorySource, MemoryType
from .lifeos import OPERATIONS

GROUPS = tuple(GROUP_TYPES)


def string(limit=500):
    return {"type": "string", "minLength": 1, "maxLength": limit}


def enum(values):
    return {"type": "string", "enum": list(values)}


def schema(name, description, properties, required=None):
    return {
        "type": "function",
        "name": name,
        "description": description,
        "strict": False,
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "properties": properties,
            "required": list(properties) if required is None else required,
        },
    }


DEFS = {
    r["name"]: r
    for r in (
        schema("get_capabilities", "Проверить список инструментов и результаты последних вызовов", {}),
        schema(
            "calculate",
            "Вычислить арифметическое выражение.",
            {"expression": string(200)},
        ),
        schema(
            "get_current_datetime", "Получить текущие дату, время и часовой пояс.", {}
        ),
        schema("search_diary", "Искать в личной памяти.", {"query": string()}),
        schema(
            "write_diary",
            "Сохранить явно запрошенную запись.",
            {"entry": string(5000), "group": enum(GROUPS)},
            ["entry"],
        ),
        schema(
            "correct_memory",
            "Исправить указанную владельцем запись.",
            {"id": {"type": "integer"}, "text": string(5000)},
        ),
        schema(
            "forget_memory",
            "Забыть указанную владельцем запись.",
            {"id": {"type": "integer"}},
        ),
        schema(
            "web_search",
            "Исследовать публичную тему владельца по нескольким запросам, открыть источники и вернуть ссылки.",
            {"query": string(1200)},
        ),
        schema(
            "osint_investigate",
            "Проверить указанный публичный источник, собрать датированные свидетельства.",
            {
                "target": string(1000),
                "target_type": enum(KINDS),
                "depth": enum(("quick", "standard")),
                "attachment_id": string(120),
            },
            ["target", "target_type", "depth"],
        ),
        schema(
            "lifeos_read",
            "Прочитать персональный срез LifeOS. Для уточнения используй прежние тему и дату.",
            {
                "operation": enum(OPERATIONS),
                "date": {"type": "string", "format": "date"},
            },
            ["operation"],
        ),
        schema(
            "analyze_image",
            "Рассмотреть одно из разрешённых изображений этого вопроса.",
            {"attachment_id": string(120), "question": string(1200)},
        ),
        schema(
            "request_image",
            "Попросить владельца прислать недостающее изображение в Telegram и продолжить текущий вопрос после загрузки.",
            {"kind": enum(("screenshot", "photo", "image")), "focus": string(180)},
            ["kind"],
        ),
        schema(
            "transcribe_audio",
            "Получить локальную расшифровку проверенного голосового.",
            {"attachment_id": string(120)},
        ),
        schema(
            "synthesize_speech",
            "Озвучить финальный ответ по просьбе владельца.",
            {"text": string(8000)},
        ),
    )
}


def result(status, data=None, source="local", detail=None):
    return dict(
        status=status, data=data, source=source, retrieved_at=now(), detail=detail
    )


def response_text(output):
    return "\n".join(
        part["text"]
        for item in output
        if item.get("type") == "message"
        for part in item.get("content", [])
        if part.get("type") == "output_text" and isinstance(part.get("text"), str)
    ).strip()


class Registry:
    def __init__(
        self,
        app,
        typed,
        images,
        audio,
        voice=False,
        *,
        surface="telegram",
        lifeos_question=None,
        lifeos_followup=False,
        direct_web=False,
        caption_osint=False,
        input_kind=None,
        allow_image_request=False,
    ):
        self.app, self.typed, self.images, self.audio = app, typed, images, audio
        self.surface = surface
        self.input_kind = input_kind
        self.image_request = None
        self.pending_image = None
        self.voice = voice
        self.report = None
        self.reply_text = None
        self.osint_started = False
        self.direct_web = direct_web
        self.caption_osint = caption_osint
        self.web_started = False
        self.spoken = None
        self.checkpoint = None
        self.used = []
        self.checked_steps = []
        self.allowed = {"calculate", "get_current_datetime", "search_diary", "get_capabilities"}
        if app.lifeos.configured and (
            lifeos_tool_requested(
                typed if lifeos_question is None else lifeos_question, bool(images)
            )
            or lifeos_followup
            or typed.startswith("/tools")
        ):
            self.allowed.add("lifeos_read")
        if direct_web and not images and search_authorized(typed):
            self.allowed.add("web_search")
        if (direct_web or caption_osint) and osint_authorized(typed):
            self.allowed.add("osint_investigate")
        if images:
            self.allowed.add("analyze_image")
        elif allow_image_request:
            self.allowed.add("request_image")
        if audio:
            self.allowed.add("transcribe_audio")

    def schemas(self):
        return [DEFS[name] for name in sorted(self.allowed)]

    async def call(self, name, args, explicit=False):
        if name not in DEFS or not explicit and name not in self.allowed:
            self.checked_steps.append(None)
            return result("unavailable", detail="Нет разрешения для этого запроса.")
        start = time.monotonic()
        try:
            jsonschema.validate(
                args,
                DEFS[name]["parameters"],
                format_checker=jsonschema.Draft202012Validator.FORMAT_CHECKER,
            )
            if self.checkpoint and name in {"write_diary", "correct_memory", "forget_memory", "osint_investigate"}:
                self.checkpoint(False)
            outcome = await self.run(name, args)
        except (ValueError, jsonschema.ValidationError, KeyError):
            self.checked_steps.append(None)
            return result("error", detail="Некорректные аргументы.")
        except (OSError, TimeoutError):
            outcome = result("error", detail="Источник не ответил.")
        self.used.append((name, outcome["status"]))
        self.checked_steps.append(checked_step(name, args, outcome, verified_audio=bool((self.spoken or {}).get("data"))))
        self.app.state.observe_tool(name, outcome["status"], round((time.monotonic() - start) * 1000))
        if outcome["status"] in {"success", "empty"}:
            self.app.verified.add(name)
        return outcome

    async def run(self, name, a):
        state = self.app.state
        if name == "get_capabilities":
            from .capabilities import catalog
            return result("success", catalog(self.app))
        if name == "get_current_datetime":
            return result(
                "success",
                datetime.now(
                    ZoneInfo(os.getenv("AGATA_TIMEZONE", "Asia/Qyzylorda"))
                ).isoformat(),
            )
        if name == "calculate":
            if not re.fullmatch(
                r"[0-9+*/() %.eE-]+|(?:sqrt|sin|cos|log|abs)\([0-9+*/(). -]+\)",
                a["expression"],
            ):
                return result("error", detail="Недопустимое выражение.")
            value = calc.calculate(a["expression"])
            return result("error" if value.startswith("Ошибка") else "success", value)
        if name == "search_diary":
            query = a["query"]
            reference = r"\b(?:эт(?:от|ом|ого) проект\w*|this project|осы жоба\w*)\b"
            if re.search(reference, self.typed, re.I) and re.search(reference, query, re.I):
                project = state.setting("current_project", "")
                if project:
                    query = re.sub(reference, lambda _: project, query, flags=re.I)
            rows = await self.app.recall(query)
            return result("success" if rows else "empty", rows)
        if name == "write_diary":
            group = a.get("group", "profile")
            saved = await asyncio.to_thread(self.app.memory.remember, a["entry"], MemoryType(GROUP_TYPES[group]),
                                            source=MemorySource.USER_EXPLICIT,
                                            metadata={"group": group, "origin": self.surface, "as_of": now()})
            return result("success", saved.id)
        if name in {"correct_memory", "forget_memory"}:
            try:
                if name == "forget_memory":
                    await asyncio.to_thread(self.app.memory.forget, a["id"])
                    return result("success", a["id"])
                current = state.repository.get(a["id"])
                if current is None:
                    return result("empty")
                current.content = a["text"]
                current.metadata["origin"] = self.surface
                changed = await asyncio.to_thread(self.app.memory.update, current)
                return result("success", changed.id)
            except KeyError:
                return result("empty")
        if name == "lifeos_read":
            state.configure(
                "lifeos_context",
                json.dumps(dict(operation=a["operation"], date=a.get("date"))),
            )
            if not self.app.lifeos.configured:
                return result(
                    "unavailable", source="LifeOS", detail="Доступ LifeOS не настроен."
                )
            value = await asyncio.to_thread(
                self.app.lifeos.read, a["operation"], a.get("date")
            )
            if value["status"] in {"success", "empty", "stale", "partial", "ok"}:
                effective_date = (value.get("data") or {}).get("date") or a.get("date")
                state.configure(
                    "lifeos_context",
                    json.dumps(dict(operation=a["operation"], date=effective_date)),
                )
            return value
        if name == "web_search":
            if "web_search" not in self.allowed or self.web_started:
                return result("unavailable", detail="Для исследования нужен отдельный текстовый запрос владельца.")
            self.web_started = True
            topic = public_topic(self.typed, state)
            if not topic:
                return result("unavailable", detail="Для открытого поиска нужно название публичной темы или подтверждённого университета.")
            queries = await queries_for(topic, a["query"], self.app.provider)
            out = await search(queries[0] if len(queries) == 1 else queries)
            if out["status"] == "success":
                state.configure("last_public_search", topic)
            return out
        if name == "osint_investigate":
            if "osint_investigate" not in self.allowed or not re.search(
                r"(?<![\w./-])" + re.escape(a["target"]) + r"(?![\w/-])", self.typed, re.I
            ):
                return result("unavailable", detail="Укажи цель проверки в сообщении.")
            if self.osint_started:
                return result(
                    "unavailable", detail="В одном запросе допускается одна проверка."
                )
            self.osint_started = True
            ident = a.get("attachment_id")
            if ident and ident not in self.images:
                return result(
                    "unavailable", detail="Вложение не относится к этому запросу."
                )

            async def clues():
                try:
                    output = await self.app.provider.infer(
                        self.app.instructions,
                        [
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "input_text",
                                        "text": "Перечисли только видимые надписи и предметы для проверки. Не идентифицируй людей. Отметь сомнительные фрагменты.",
                                    },
                                    {
                                        "type": "input_image",
                                        "image_url": self.images[ident]["url"],
                                    },
                                ],
                            }
                        ],
                        image=True,
                    )
                except ServiceError as exc:
                    raise RuntimeError("vision unavailable") from exc
                return response_text(output)

            out = await investigate(
                state.root,
                a["target"],
                a["target_type"],
                a["depth"],
                visual_clue=(ident, clues) if ident else None,
            )
            self.report = out.pop("report")
            return out
        if name == "transcribe_audio":
            return self.audio.get(
                a["attachment_id"], result("unavailable", detail="Нет этого вложения.")
            )
        if name == "request_image":
            self.image_request = a
            return result("success")
        if name == "analyze_image":
            img = self.images.get(a["attachment_id"])
            if not img:
                return result("unavailable", detail="Нет этого вложения.")
            output = await self.app.provider.infer(
                self.app.instructions,
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": a["question"]},
                            {"type": "input_image", "image_url": img["url"]},
                        ],
                    }
                ],
                image=True,
            )
            return result("success", response_text(output), "chatgpt_subscription")
        if name == "synthesize_speech":
            self.spoken = await self.app.media.synthesize(
                a["text"], self.app.reply_language
            )
            return result(
                self.spoken["status"], source="tts", detail=self.spoken.get("detail")
            )
        raise ValueError("unknown tool")
