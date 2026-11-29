"""Submit and read one explicitly selected public-source check on Debian."""

import asyncio
import json
import os
import re
import ssl
import stat
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit
from uuid import UUID

import httpx
from osint.source_targets import QUAKES_URL, news_target, news_topic

_OWNER = r"[a-zA-Z0-9][a-zA-Z0-9-]{0,38}"
_REPO = _OWNER + r"/(?!\.{1,2}$)[a-zA-Z0-9_.-]{1,100}"
_READY = "/health/ready"
_LIMIT = 1_000_000
_QUEUED_PATH = "/api/v1/investigations"
READY_WITH_GITHUB = "Сервер Agata OSINT готов. Источник GitHub для репозиториев и организаций доступен."
READY_WITHOUT_GITHUB = "Сервер Agata OSINT готов. Источник GitHub недоступен."
LOOKUP_HELP = (
    "Команды сервера: /osint_server repository owner/repo, /osint_server organization org, "
    "/osint_server username ник, /osint_server aliens ник, /osint_server post ссылка, "
    "/osint_server news тема и /osint_server quakes. /osint sources показывает "
    "источники Агаты. Для поиска совпадений нужен ник, поиск по ФИО не поддерживается."
)
_UNCERTAIN = (
    "Не удалось подтвердить создание проверки. Она могла попасть в очередь. "
    "Перед повтором проверь список заданий в панели Agata OSINT."
)


def _file_token(path):
    with path.open("r", encoding="ascii") as stream:
        token = stream.read(515)
    if len(token) >= 515:
        raise ValueError
    return token.rstrip("\r\n")


def _config():
    def setting(key):
        return os.environ.get("AGATA_OSINT_" + key) or os.environ.get(
            "OSINT_" + key, ""
        )

    if setting("ENABLED").strip().casefold() not in {"true", "1", "on", "yes"}:
        return None
    raw = setting("API_URL").rstrip("/")
    url = urlsplit(raw)
    if (
        url.scheme != "https"
        or not url.hostname
        or url.username is not None
        or url.password is not None
        or url.path
        or url.query
        or url.fragment
        or not re.fullmatch(r"[A-Za-z0-9.:-]+", url.netloc)
        or url.port == 0
    ):
        raise ValueError
    token = setting("API_TOKEN")
    token_file = setting("API_TOKEN_FILE")
    if token_file:
        path = Path(token_file).expanduser()
        if not path.is_absolute():
            raise ValueError
        token = _file_token(path)
    if not re.fullmatch(r"[!-~]{1,512}", token):
        raise ValueError
    return raw, token


def _submit_token(read_token):
    path = Path(os.environ.get("AGATA_OSINT_SUBMIT_TOKEN_FILE", ""))
    if not path.is_absolute() or path.anchor.startswith("\\\\"):
        raise ValueError
    mode = path.stat().st_mode
    if not stat.S_ISREG(mode) or (os.name == "posix" and mode & 0o077):
        raise ValueError
    token = _file_token(path)
    if not re.fullmatch(r"[!-~]{1,512}", token) or token == read_token:
        raise ValueError
    return token


def _tls_verify():
    configured = os.environ.get("AGATA_OSINT_CA_FILE")
    if not configured:
        return True
    path = Path(configured)
    if not path.is_absolute() or not path.is_file():
        raise ValueError
    return ssl.create_default_context(cafile=str(path))


async def _json_body(res, limit=_LIMIT):
    if res.headers.get("content-encoding", "identity").lower() != "identity":
        raise ValueError("Сервер вернул ответ с неподдерживаемым сжатием.")
    body = bytearray()
    async for chunk in res.aiter_bytes():
        if len(body) + len(chunk) > limit:
            raise ValueError(f"Ответ сервера OSINT больше {limit} байт. Не удалось прочитать его целиком.")
        body.extend(chunk)
    try:
        return json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ValueError("Сервер OSINT вернул некорректный JSON.") from None


async def _get(client, path, token=None):
    headers = {"Accept-Encoding": "identity"}
    if token:
        headers["Authorization"] = "Bearer " + token
    async with client.stream("GET", path, headers=headers) as res:
        res.raise_for_status()
        return await _json_body(res)


def _target(command, value):
    if command in {"username", "aliens"}:
        from osint.sherlock_lookup import normalize_username

        return "username", normalize_username(value)
    if command == "post":
        from osint.starred_sources import normalize_post

        return "url", normalize_post(value)
    if command == "news":
        return "url", news_target(value)
    if command == "quakes":
        if value:
            raise ValueError
        return "url", QUAKES_URL
    if not value.isascii():
        raise ValueError
    value = value.lower()
    if command == "repository":
        value = value.removesuffix(".git")
        if not re.fullmatch(_REPO, value) or value.endswith(".git"):
            raise ValueError
        kind = "github_repo"
    else:
        if not re.fullmatch(_OWNER, value):
            raise ValueError
        kind = "organization"
    owner = value.partition("/")[0]
    if owner.endswith("-") or "--" in owner:
        raise ValueError
    return kind, value


_PROVIDER = {"repository": "github", "organization": "github", "username": "sherlock",
             "aliens": "aliens", "post": "x_post", "news": "news", "quakes": "quakes"}
_LABEL = {"github": "GitHub", "sherlock": "Sherlock", "aliens": "Aliens Eye", "x_post": "X",
          "news": "Новости", "quakes": "USGS"}


async def _submit(client, selected, token, on_profiles=None):
    kind, target, provider = selected
    payload = {
        "target_type": kind,
        "target": target,
        "collectors": [provider],
        "depth": "quick",
        "authorized": True,
    }
    try:
        async with client.stream(
            "POST",
            _QUEUED_PATH,
            json=payload,
            headers={"Authorization": "Bearer " + token, "Accept-Encoding": "identity"},
        ) as res:
            if res.status_code in {401, 403}:
                return "Сервер Agata OSINT отклонил доступ к созданию проверок."
            if res.status_code == 422:
                return "Сервер Agata OSINT отклонил цель или выбранный источник " + _LABEL[provider] + "."
            if res.status_code == 429:
                return "Сервер Agata OSINT отклонил запрос из-за лимита или заполненной очереди."
            if res.status_code != 202:
                return _UNCERTAIN
            obj = await _json_body(res, 4096)
            if not isinstance(obj, dict) or obj.get("status") != "queued":
                return _UNCERTAIN
            raw_id = obj.get("investigation_id")
            if not isinstance(raw_id, str) or str(UUID(raw_id)) != raw_id.lower():
                return _UNCERTAIN
    except (httpx.HTTPError, TimeoutError, ValueError):
        return _UNCERTAIN
    if on_profiles and provider in {"sherlock", "aliens"}:
        on_profiles(target, provider=provider, report_id=raw_id.lower())
    label = news_topic(target) if provider == "news" else "землетрясения за сутки" if provider == "quakes" else target
    return f"Проверка {_LABEL[provider]} для {label} в очереди. Статус и результат: /osint_server report {raw_id.lower()}"


def _scope(row, ident):
    if (
        not isinstance(row, dict)
        or row.get("id") != ident
        or row.get("depth") != "quick"
        or not isinstance(row.get("target"), str)
    ):
        return None
    kind = row.get("target_type")
    sources, target = row.get("collectors"), row["target"]
    if not isinstance(sources, list) or len(sources) != 1 or not isinstance(sources[0], str):
        return None
    provider = sources[0]
    if provider == "github":
        pattern = _REPO if kind == "github_repo" else _OWNER if kind == "organization" else None
        if pattern and re.fullmatch(pattern, target):
            return kind, target.lower(), provider
        return None
    command = {"news": "news", "quakes": "quakes", "x_post": "post",
               "sherlock": "username", "aliens": "aliens"}.get(provider)
    if not command:
        return None
    try:
        arg = news_topic(target) if command == "news" else "" if command == "quakes" else target
        if _target(command, arg) == (kind, target):
            return kind, target, provider
    except ValueError:
        return None


def _evidence_lines(result, ident, scope, *, on_profiles=None):
    if (
        not isinstance(result, dict)
        or _scope(result.get("investigation"), ident) != scope
    ):
        raise ValueError
    lines = []
    kind, target, provider = scope
    evidence = result.get("evidence")
    if not isinstance(evidence, list):
        raise TypeError
    if provider != "github":
        return _source_evidence(evidence, ident, provider, target, on_profiles=on_profiles,
                                partial=result["investigation"].get("status") == "partial")
    for item in evidence:
        if (
            not isinstance(item, dict)
            or item.get("provider") != "github"
            or item.get("investigation_id") != ident
        ):
            continue
        source = item.get("source_url", "")
        match = re.fullmatch(
            r"https://github\.com/(" + _OWNER + r")(?:/([a-zA-Z0-9_.-]{1,100}))?",
            source,
        )
        if not match or match[2] in {".", ".."}:
            continue
        name = source.removeprefix("https://github.com/")
        if (kind == "github_repo" and name.lower() != target) or (
            kind == "organization" and match[1].lower() != target
        ):
            continue
        data = item.get("data")
        if not isinstance(data, dict) or data.get("private") is True:
            continue
        if (
            str(data.get("full_name" if match[2] else "login", "")).lower()
            != name.lower()
        ):
            continue
        facts = []
        for key, label in (
            ("stargazers_count", "звёзд"),
            ("forks_count", "форков"),
            ("public_repos", "публичных репозиториев"),
        ):
            if type(data.get(key)) is int and data[key] >= 0:
                facts.append(f"{label} {data[key]}")
        language = data.get("language")
        if isinstance(language, str) and re.fullmatch(r"[\w.+# -]{1,32}", language):
            facts.append(language)
        observed = item.get("collected_at")
        if type(observed) in {float, int} and 0 < observed < 32_503_680_000:
            facts.append(
                "проверено "
                + datetime.fromtimestamp(observed, UTC).strftime("%d.%m.%Y UTC")
            )
        lines.append(source + (" — " + ", ".join(facts) if facts else ""))
        if len(lines) == 12:
            break
    return lines


def _profile_data(evidence, ident, provider, target):
    from osint import sherlock_lookup

    from .osint_sources import username_summary

    if provider == "aliens":
        from osint.aliens_lookup import profile_url

        project, limit = "https://github.com/arxhr007/Aliens_eye", 3
    else:
        project, limit = "https://github.com/sherlock-project/sherlock", len(sherlock_lookup.SITES)
        profile_url = sherlock_lookup.profile_url

    links = {}
    summary = ""
    matched_sites = set()
    reported_matches = None
    keys = {"possible", "not_found", "unavailable", "invalid"}

    def include(site, source):
        if isinstance(site, str) and isinstance(source, str) and source and profile_url(site, target) == source:
            links.setdefault(source, site)
            matched_sites.add(site)

    for item in evidence:
        if not isinstance(item, dict) or item.get("provider") != provider or item.get("investigation_id") != ident:
            continue
        data, source = item.get("data"), item.get("source_url")
        if not isinstance(data, dict) or data.get("username") != target:
            continue
        if data.get("kind") == "profile":  # Also handles saved reports from the eight-site integration.
            include(data.get("site"), source)
            continue
        if data.get("kind") != "summary" or source != project:
            continue
        # A saved scan can come from a different catalog revision. Verify each
        # candidate against this installation without discarding other valid sites.
        coverage = data.get("coverage")
        count_limit = limit
        if provider == "sherlock" and isinstance(coverage, list):
            count_limit = max(limit, len(coverage))
            for row in coverage:
                if isinstance(row, dict) and row.get("status") == "possible":
                    include(row.get("site"), row.get("url"))
        counts = data.get("counts")
        if not isinstance(counts, dict) or set(counts) not in (keys, keys | {"not_checked"}):
            continue
        if not all(type(n) is int and 0 <= n <= count_limit for n in counts.values()) or sum(counts.values()) > count_limit:
            continue
        reported_matches = counts["possible"]
        summary = f"Площадок в проверке: {sum(counts.values())}. " + username_summary(counts)
    if reported_matches is not None and len(matched_sites) < reported_matches:
        summary += f". Адреса сверены по текущему каталогу для {len(matched_sites)} из {reported_matches} площадок."
    return summary, links


def _profile_evidence(evidence, ident, provider, target, *, on_profiles=None, partial=False):
    summary, links = _profile_data(evidence, ident, provider, target)
    if on_profiles:
        on_profiles(target, provider=provider, report_id=ident, urls=list(links),
                    summary=("Частичный отчёт. " if partial else "") + summary)
    lines = [summary] if summary else []
    if links:
        lines.append("Возможные совпадения ника. Один ник могут использовать разные люди.")
        lines.extend(f"{site} — {url}" for url, site in links.items())
    return lines


def _source_evidence(evidence, ident, provider, target, *, on_profiles=None, partial=False):
    from osint import starred_sources

    if provider in {"sherlock", "aliens"}:
        return _profile_evidence(evidence, ident, provider, target, on_profiles=on_profiles, partial=partial)
    lines = []
    for item in evidence:
        if (not isinstance(item, dict) or item.get("provider") != provider
                or item.get("investigation_id") != ident or not isinstance(item.get("data"), dict)):
            continue
        data, source = item["data"], item.get("source_url")
        if provider in {"news", "quakes"}:
            if data.get("kind") != provider or data.get("target") != target or not isinstance(source, str):
                continue
            if provider == "quakes" and not re.fullmatch(r"https://earthquake\.usgs\.gov/earthquakes/eventpage/[a-zA-Z0-9_-]+(?:/overview)?", source):
                continue
            if provider == "news" and not starred_sources.public_article_link(source):
                continue
            claim = data.get("claim")
            if isinstance(claim, str) and claim.strip() and len(lines) < 5:
                line = f"{claim[:380]}\n{source}"
                if sum(map(len, lines)) + len(line) <= 3650:
                    lines.append(line)
            continue
        if provider == "x_post":
            if source == target and data.get("kind") == "post" and data.get("target") == target:
                body = data.get("text")
                if isinstance(body, str):
                    return [target, body[:1800]]
            continue
    return lines


async def _saved_profile(client, ident, token):
    if str(UUID(ident)) != ident:
        raise ValueError("Нужен UUID сохранённого отчёта.")
    path = _QUEUED_PATH + "/" + ident
    row = await _get(client, path, token)
    scope = _scope(row, ident)
    if not scope or scope[2] not in {"sherlock", "aliens"}:
        raise ValueError(f"В отчёте {ident} нужны результаты Sherlock или Aliens Eye по нику.")
    status = row.get("status")
    if status in {"queued", "running"}:
        raise ValueError(f"Проверка ещё выполняется. Посмотри её позже: /osint_server report {ident}")
    if status not in {"completed", "partial"}:
        raise ValueError(f"Отчёт {ident} не содержит завершённой проверки.")
    result = await _get(client, path + "/results", token)
    if (not isinstance(result, dict) or _scope(result.get("investigation"), ident) != scope
            or result["investigation"].get("status") != status or not isinstance(result.get("evidence"), list)):
        raise ValueError(f"Сервер не подтвердил содержимое отчёта {ident}.")
    summary, links = _profile_data(result["evidence"], ident, scope[2], scope[1])
    if status == "partial":
        summary = "Частичный отчёт. " + summary
    return {"name": scope[1], "provider": scope[2], "report_id": ident, "urls": list(links), "summary": summary}


async def saved_profile_urls(report_ids, *, on_profiles=None):
    """Read only terminal, explicitly selected username reports through the viewer credential."""
    try:
        cfg = _config()
        if not cfg:
            raise ValueError("Для чтения сохранённого отчёта включи подключение Agata OSINT.")
        origin, token = cfg
        async with asyncio.timeout(25), httpx.AsyncClient(
            base_url=origin, timeout=6, trust_env=False, follow_redirects=False, verify=_tls_verify(),
        ) as client:
            records = []
            for start in range(0, len(report_ids), 4):
                group = await asyncio.gather(
                    *(_saved_profile(client, ident, token) for ident in report_ids[start:start + 4]),
                    return_exceptions=True,
                )
                for record in group:
                    if isinstance(record, BaseException):
                        raise record
                    records.append(record)
            if on_profiles:
                for record in records:
                    on_profiles(**record)
            return list(dict.fromkeys(url for record in records for url in record["urls"]))
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            raise ValueError("Сервер не нашёл запрошенный отчёт.") from None
        if exc.response.status_code in {401, 403}:
            raise ValueError("Сервер отклонил доступ к отчёту.") from None
        raise ValueError("Сервер не вернул запрошенный отчёт.") from None
    except (OSError, TimeoutError, httpx.HTTPError):
        raise ValueError("Не удалось прочитать сохранённый отчёт Agata OSINT.") from None


async def osint_server_reply(args, *, on_profiles=None):
    parts = args.split()
    selected = None
    ident = None
    if parts and parts[0] in _PROVIDER:
        try:
            if any(ord(c) < 32 for c in args):
                raise ValueError
            command = parts[0]
            value = " ".join(parts[1:])
            selected = (*_target(command, value), _PROVIDER[command])
        except ValueError:
            return LOOKUP_HELP
    elif len(parts) == 2 and parts[0] == "report":
        try:
            ident = str(UUID(parts[1]))
            if ident != parts[1].lower():
                raise ValueError
        except ValueError:
            return "Укажи UUID сохранённого отчёта Agata OSINT."
    elif parts != ["status"]:
        return "/osint_server status · /osint_server report UUID. " + LOOKUP_HELP
    try:
        cfg = _config()
        if not cfg:
            return "Подключение к серверу Agata OSINT выключено. Публичные источники доступны через /osint."
        origin, token = cfg
        try:
            verify = _tls_verify()
        except (OSError, ValueError):
            return "Проверь абсолютный путь и сертификат PEM в AGATA_OSINT_CA_FILE."
        if selected:
            try:
                submit_token = _submit_token(token)
            except (OSError, ValueError):
                return "Для создания проверки нужен отдельный ключ в закрытом файле AGATA_OSINT_SUBMIT_TOKEN_FILE."
        async with (
            asyncio.timeout(12),
            httpx.AsyncClient(
                base_url=origin,
                timeout=5,
                trust_env=False,
                follow_redirects=False,
                verify=verify,
            ) as client,
        ):
            if selected:
                return await _submit(client, selected, submit_token, on_profiles)
            if ident is None:
                if (await _get(client, _READY)).get("status") != "ready":
                    return "Сервер Agata OSINT пока не готов."
                collectors = await _get(client, "/api/v1/collectors", token)
                if not isinstance(collectors, list):
                    raise ValueError
                available = any(
                    isinstance(c, dict)
                    and c.get("name") == "github"
                    and c.get("enabled") is True
                    and c.get("available") is True
                    and isinstance(c.get("target_types"), list)
                    and {"github_repo", "organization"}.issubset(c["target_types"])
                    for c in collectors
                )
                message = READY_WITH_GITHUB if available else READY_WITHOUT_GITHUB
                for provider, kind in (("sherlock", "username"), ("aliens", "username"), ("x_post", "url"),
                                       ("news", "url"), ("quakes", "url")):
                    if any(isinstance(c, dict) and c.get("name") == provider and c.get("enabled") is True
                           and c.get("available") is True and kind in (c.get("target_types") or []) for c in collectors):
                        message += " Доступен " + _LABEL[provider] + "."
                return message
            path = "/api/v1/investigations/" + ident
            row = await _get(client, path, token)
            scope = _scope(row, ident)
            if not scope:
                return "Здесь доступны быстрые проверки одним источником GitHub, Sherlock, Aliens Eye, X, новостей или USGS."
            state = {
                "queued": "в очереди",
                "running": "выполняется",
                "failed": "завершилась ошибкой",
                "cancelled": "отменена",
                "completed": "завершена",
                "partial": "завершена частично",
            }.get(row.get("status"))
            if not state:
                raise ValueError
            if row["status"] not in {"completed", "partial"}:
                return "Проверка Agata OSINT " + state + "."
            lines = _evidence_lines(
                await _get(client, path + "/results", token), ident, scope, on_profiles=on_profiles
            )
            return (
                "Проверка Agata OSINT "
                + state
                + ".\n"
                + ("\n".join(lines) or f"Подтверждённых данных {_LABEL[scope[2]]} по этой цели нет.")
            )
    except TimeoutError:
        if selected:
            return _UNCERTAIN
        return "Сервер Agata OSINT не ответил вовремя."
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code in {401, 403}:
            return "Сервер Agata OSINT отклонил доступ."
        if ident and exc.response.status_code == 404:
            return "Сервер Agata OSINT не нашёл эту проверку."
        return "Сервер Agata OSINT не подтвердил готовность или результат."
    except (
        httpx.HTTPError,
        ValueError,
        TypeError,
        AttributeError,
        OSError,
    ):
        return "Не удалось проверить Agata OSINT. Проверь HTTPS-адрес, доступ и готовность сервера."
