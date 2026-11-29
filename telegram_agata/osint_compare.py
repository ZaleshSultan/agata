"""Owner-requested comparisons using explicit inputs or recent results from the same chat."""

import json
import re
from dataclasses import dataclass
from uuid import UUID

import httpx

from . import osint_server

HELP = (
    "Укажи профиль GitHub и ники, публичные ссылки или UUID отчётов Sherlock и Aliens Eye. "
    "Пример команды — /osint compare ZaleshSultan @zalewko @zaleshko"
)
_COMMAND = re.compile(r"^/osint(?:_server)?\s+compare\b", re.IGNORECASE)
_NATURAL = re.compile(
    r"^(?:(?:агата|агаточка)[\s,]+)?(?:пожалуйста[,\s]+)?(?:сравни|сопоставь|сверь)\b",
    re.IGNORECASE,
)
_URL = re.compile(r"https?://[^\s<>\[\]()\"«»]+", re.IGNORECASE)
_ID = re.compile(
    r"(?<![\w-])[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}(?![\w-])", re.IGNORECASE
)
_NICK = r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}"
_LOGIN = r"[A-Za-z0-9][A-Za-z0-9-]{0,38}"
_REFERENCE = re.compile(
    r"\b(?:с\s+(?:моим\s+)?(?:профилем\s+)?(?:GitHub|гитхаб(?:ом|е)?)"
    r"|(?:эталон|мой\s+GitHub))\s*[:—-]?\s+(?:профилем\s+)?"
    rf"(?P<ref>https?://[^\s,<>]+|@?{_LOGIN})(?![\w-])",
    re.IGNORECASE,
)


@dataclass
class ComparisonRequest:
    reference: str
    urls: list[str]
    handles: list[str]
    reports: list[str]


def is_request(text):
    stripped = text.lstrip()
    return bool(
        _COMMAND.match(stripped)
        or (
            _NATURAL.match(stripped)
            and re.search(r"github|гитхаб", text, re.IGNORECASE)
            and re.search(
                r"профил|аккаунт|ник[аиуовм]*\b|граф|отч[её]т|https?://",
                text,
                re.IGNORECASE,
            )
        )
    )


def _unique(items):
    return list(dict.fromkeys(items))


def _args(reference, tokens):
    urls, handles, reports = [], [], []
    for token in tokens:
        if token.lower().startswith(("https://", "http://")):
            urls.append(token)
        elif _ID.fullmatch(token):
            reports.append(str(UUID(token)))
        elif token.startswith("@") and re.fullmatch(_NICK, token[1:]):
            handles.append(token[1:])
        else:
            raise ValueError(HELP)
    if not reference:
        raise ValueError(HELP)
    return ComparisonRequest(
        reference.removeprefix("@"), _unique(urls), _unique(handles), _unique(reports)
    )


def parse(text):
    if len(text) > 8192:
        raise ValueError("Список слишком длинный. Раздели его на несколько сравнений.")
    text = text.strip()
    command = _COMMAND.match(text)
    if command:
        words = text[command.end() :].split()
        return _args(words[0] if words else "", words[1:])
    reference = _REFERENCE.search(text)
    if reference:
        ref = reference["ref"].rstrip(",;.!?)")
        remaining = text[: reference.start()] + " " + text[reference.end() :]
    else:
        candidates = list(
            re.finditer(
                rf"https://github\.com/{_LOGIN}/?(?=[\s,.;!?)]|$)", text, re.IGNORECASE
            )
        )
        if len(candidates) != 1:
            raise ValueError(HELP)
        git = candidates[0]
        ref = git[0].rstrip(",;.!?)")
        remaining = text[: git.start()] + " " + text[git.end() :]
    tokens = [m[0].rstrip(",;.!?") for m in _URL.finditer(remaining)]
    remaining = _URL.sub(" ", remaining)
    tokens.extend(m[0] for m in _ID.finditer(remaining))
    tokens.extend(m[0] for m in re.finditer(rf"(?<![\w@])@{_NICK}", remaining))
    nicknames = re.search(
        r"\b(?:по\s+ника[му]|ники|ник)\s*[:—]?\s+(.+?)(?=\s+и\s+(?:построй|покажи|составь)|[;\n]|$)",
        remaining,
        re.IGNORECASE,
    )
    if nicknames:
        for word in re.split(r"[,\s]+", nicknames[1].strip(" ,.")):
            if word and word.casefold() != "и":
                tokens.append("@" + word.removeprefix("@"))
    return _args(ref, tokens)


class RecentProfiles:
    def __init__(self, state, chat_id):
        self.state = state
        self.key = f"osint_profile_inputs:telegram:{chat_id}"

    def read(self):
        try:
            value = json.loads(self.state.setting(self.key) or "[]")
        except (TypeError, ValueError):
            return []
        if not isinstance(value, list):
            return []
        return [
            r
            for r in value
            if isinstance(r, dict)
            and isinstance(r.get("name"), str)
            and isinstance(r.get("urls"), list)
            and all(isinstance(url, str) for url in r["urls"])
            and (
                r.get("report") is None
                or isinstance(r["report"], str)
                and _ID.fullmatch(r["report"])
            )
        ][-4:]

    def remember(self, name, *, provider, urls=None, report_id=None, summary=""):
        rows = self.read()
        if report_id:
            if urls is None and any(
                r.get("report") == report_id and r.get("ready") for r in rows
            ):
                return
            rows = [r for r in rows if r.get("report") != report_id]
        else:
            rows = [
                r
                for r in rows
                if r.get("report") or (r["name"], r.get("provider")) != (name, provider)
            ]
        rows.append(
            {
                "name": name,
                "provider": provider,
                "urls": _unique(urls or []),
                "report": report_id,
                "ready": urls is not None,
                "summary": summary,
            }
        )
        self.state.configure(self.key, json.dumps(rows[-4:], ensure_ascii=False))


async def reply(text, root, recent=None):
    from osint.profile_investigation import MAX_HANDLES, MAX_URLS, investigate_profiles

    from .entry import output_file

    try:
        request = parse(text)
        context = []
        if not (request.urls or request.handles or request.reports):
            records = recent.read() if recent else []
            if not records:
                return {
                    "text": "В этом чате нет сохранённых результатов по никам. " + HELP
                }
            names = []
            for record in records:
                names.append(record["name"])
                request.urls.extend(record["urls"])
                if record.get("report") and not record.get("ready"):
                    request.reports.append(record["report"])
                elif record.get("summary"):
                    context.append(f"{record['name']} · {record['summary']}")
            context.insert(
                0, "Последние проверки в этом чате — " + ", ".join(_unique(names)) + "."
            )
        request.urls = _unique(request.urls)
        request.reports = _unique(request.reports)
        if len(request.handles) > MAX_HANDLES:
            raise ValueError(f"За одно сравнение можно указать до {MAX_HANDLES} ников.")
        if len(request.urls) > MAX_URLS:
            raise ValueError(
                f"Выбери до {MAX_URLS} публичных ссылок или раздели отчёты на несколько сравнений."
            )
        if request.reports:

            def remember_report(name, **fields):
                if fields["summary"]:
                    context.append(f"{name} · {fields['summary']}")
                if recent:
                    recent.remember(name, **fields)

            request.urls.extend(
                await osint_server.saved_profile_urls(
                    request.reports, on_profiles=remember_report
                )
            )
        urls = _unique(request.urls)
        if len(urls) > MAX_URLS:
            raise ValueError(
                f"Найдено {len(urls)} профилей. Раздели отчёты на несколько сравнений "
                f"или выбери до {MAX_URLS} ссылок."
            )
        if not (urls or request.handles):
            return {
                "text": "\n".join(
                    [
                        *context,
                        "В выбранных результатах нет ссылок на возможные совпадения.",
                        HELP,
                    ]
                )
            }
        result = await investigate_profiles(
            request.reference, urls, handles=request.handles
        )
        report = result["summary"]
        graph = result["graph_html"]
        if not (
            isinstance(report, str)
            and report.strip()
            and isinstance(graph, str)
            and graph.strip()
        ):
            raise ValueError("Не удалось сформировать отчёт и граф.")
        shown = "\n".join([*context, report])
        if len(shown.encode("utf-16-le")) > 7700:
            shown = (
                shown.encode("utf-16-le")[:6900]
                .decode("utf-16-le", errors="ignore")
                .rsplit("\n", 1)[0]
            )
            shown += "\n\nПолный отчёт и граф со ссылками — в приложенном HTML-файле."
        return {
            "text": shown,
            "document_path": output_file(
                root, "exports", ".html", graph.encode("utf-8")
            ),
        }
    except ValueError as exc:
        return {"text": str(exc) or HELP}
    except (RuntimeError, TimeoutError, OSError, httpx.HTTPError):
        return {
            "text": "Не удалось завершить сравнение или сохранить граф. Попробуй повторить команду."
        }
