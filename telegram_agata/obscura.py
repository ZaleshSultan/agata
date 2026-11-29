"""Read one owner-specified public page with Obscura's DOM text extractor."""

import asyncio
import os
import re
import subprocess
import tempfile
from html import escape
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import httpx
from bs4 import BeautifulSoup, NavigableString, Tag
from protego import Protego

from osint.context import InvestigationContext
from osint.limits import BudgetExceeded, InvestigationLimits

from . import public_sources

_USER_AGENT = "Agata-Public-Reader/1.0"
_TAGS = frozenset(
    [
        "article",
        "section",
        "main",
        "div",
        "p",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "ul",
        "ol",
        "li",
        "dl",
        "dt",
        "dd",
        "pre",
        "blockquote",
        "table",
        "tr",
        "th",
        "td",
        "br",
        "hr",
    ]
)
_SKIP = frozenset(
    [
        "head",
        "script",
        "style",
        "template",
        "noscript",
        "frame",
        "iframe",
        "object",
        "embed",
        "svg",
        "math",
        "audio",
        "video",
        "canvas",
        "picture",
        "form",
        "nav",
        "header",
        "footer",
        "aside",
    ]
)
_CONTROL = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]"
)


class _ReadError(Exception):
    """A fixed Russian message that may be shown to the owner."""


def _binary():
    root = os.getenv("LOCALAPPDATA")
    return Path(root) / "Agata/Obscura/v0.2.7/obscura.exe" if root else None


def _snapshot(raw, kind):
    media_type = kind.partition(";")[0].strip()
    if media_type not in {"text/html", "application/xhtml+xml", "text/plain"}:
        raise _ReadError("Страница не является HTML или обычным текстом.")
    if media_type == "text/plain":
        decoded = httpx.Response(200, headers={"content-type": kind}, content=raw).text
        title, contents = "", "<pre>" + escape(decoded[:24576]) + "</pre>"
    else:
        encoding = httpx.Response(200, headers={"content-type": kind}).charset_encoding
        soup = BeautifulSoup(raw, "html.parser", from_encoding=encoding)
        title = " ".join(soup.title.stripped_strings)[:240] if soup.title else ""
        # Rebuild visible structure with a closed element set and zero source attributes.
        # Iterate so deeply nested input cannot recurse through Python's stack.
        stack = [(soup.body or soup, False)]
        fragments = []
        remaining = 24576
        visited = 0
        while stack and remaining > 0 and visited < 30000:
            node, closing = stack.pop()
            visited += 1
            if type(node) is NavigableString:
                value = str(node)[:remaining]
                fragments.append(escape(value))
                remaining -= len(value)
            elif isinstance(node, Tag):
                tag = node.name
                if closing:
                    fragments.append(f"</{tag}>")
                    continue
                if (
                    tag in _SKIP
                    or node.has_attr("hidden")
                    or node.get("aria-hidden") == "true"
                ):
                    continue
                if tag in _TAGS:
                    fragments.append(f"<{tag}>")
                    if tag not in {"br", "hr"}:
                        stack.append((node, True))
                stack.extend((child, False) for child in reversed(node.contents))
        contents = "".join(fragments)
    document = (
        '<!doctype html><html><head><meta charset="utf-8">'
        '<meta http-equiv="Content-Security-Policy" '
        "content=\"default-src 'none'; script-src 'none'; base-uri 'none'; form-action 'none'\">"
        "</head><body>" + contents + "</body></html>"
    )
    return _CONTROL.sub("", title), document


async def _download(url, context=None, *, allow_url=None):
    if context is None:
        limits = InvestigationLimits(max_requests=12, max_pages=12, max_runtime_seconds=18)
        context = InvestigationContext(url, "url", "quick", limits)
    rules = {}

    async def prepare(request):
        request.headers.pop("cookie", None)
        if allow_url is not None:
            destination = str(request.url.copy_with(host=request.headers["host"]))
            if not allow_url(destination):
                raise _ReadError("Этот адрес не является страницей источника.")

    async with httpx.AsyncClient(
        trust_env=False, timeout=7, event_hooks={"request": [prepare]}
    ) as robots:

        async def check(request):
            await prepare(request)
            host = request.headers["host"]
            origin = request.url.copy_with(
                host=host, path="/", query=None, fragment=None
            )
            if host not in rules:
                try:
                    _, _, data = await public_sources.fetch(
                        robots, str(origin.join("robots.txt")), context
                    )
                except ValueError as exc:
                    if str(exc) not in {"HTTP 404", "HTTP 410"}:
                        raise _ReadError(
                            "Не удалось проверить правила robots.txt."
                        ) from None
                    data = b""
                rules[host] = Protego.parse(data.decode("utf-8-sig", "replace"))
            if not rules[host].can_fetch(
                str(request.url.copy_with(host=host)), _USER_AGENT
            ):
                raise _ReadError("Сайт ограничил чтение этой страницы в robots.txt.")

        # Every redirect repeats the public DNS/IP check and this robots hook.
        async with httpx.AsyncClient(
            trust_env=False, timeout=7, event_hooks={"request": [check]}
        ) as client:
            return await public_sources.fetch(client, url, context)


async def _run(binary, directory, *args):
    env = {
        key: os.environ[key]
        for key in ("SystemRoot", "WINDIR", "SystemDrive")
        if key in os.environ
    }
    env.update(
        {
            key: str(directory)
            for key in ("HOME", "USERPROFILE", "LOCALAPPDATA", "APPDATA", "TMP", "TEMP")
        }
    )
    proc = await asyncio.create_subprocess_exec(
        str(binary),
        *args,
        cwd=directory,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        stdout, _ = await asyncio.wait_for(proc.communicate(), 8)
    finally:
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            await proc.wait()
    if proc.returncode:
        raise _ReadError("Obscura не смогла прочитать документ.")
    return stdout.decode("utf-8", "replace").strip()


async def _render(binary, document):
    # Under this user's LocalAppData, even on machines with a shared system TEMP.
    with tempfile.TemporaryDirectory(
        prefix="agata-page-", dir=binary.parent.parent
    ) as temp:
        directory = Path(temp)
        if await _run(binary, directory, "--version") != "obscura 0.2.7":
            raise _ReadError("Для чтения нужна Obscura 0.2.7.")
        snapshot = directory / "page.html"
        snapshot.write_text(document, encoding="utf-8")
        return await _run(
            binary,
            directory,
            "--storage-dir",
            str(directory / "storage"),
            "fetch",
            snapshot.as_uri(),
            "--dump",
            "text",
            "--wait",
            "0",
            "--timeout",
            "5",
            "--quiet",
        )


async def read_page(url: str) -> str:
    """Return a direct owner-facing excerpt. The page never enters a model prompt."""
    if not isinstance(url, str) or not 0 < len(url) <= 1600:
        return "Укажите одну публичную HTTPS-ссылку длиной до 1600 символов."
    binary = _binary()
    if not binary or not binary.is_file():
        return "Obscura 0.2.7 не установлена для этой учётной записи."
    try:
        async with asyncio.timeout(28):
            final, kind, raw = await _download(url)
            title, document = await asyncio.to_thread(_snapshot, raw, kind)
            text = _CONTROL.sub("", await _render(binary, document))
            parts = urlsplit(final)
            source = _CONTROL.sub("", urlunsplit(parts._replace(fragment="")))[:1600]
            heading = " ".join(title.split()) or parts.hostname or "Страница"
            prefix = f"{heading}\nИсточник: {source}\n\n"
            body = text or "На странице нет доступного для чтения текста."
            limit = 3500 - len(prefix)
            return prefix + (
                body if len(body) <= limit else body[: limit - 1].rstrip() + "…"
            )
    except _ReadError as exc:
        return str(exc)
    except (TimeoutError, BudgetExceeded):
        return "Время или лимит чтения страницы исчерпаны."
    except (OSError, httpx.HTTPError):
        return "Не удалось подключиться к странице или запустить Obscura."
    except ValueError as exc:
        if re.fullmatch(r"HTTP \d{3}", str(exc)):
            return f"Сайт вернул {exc}."
        return "Не удалось прочитать страницу. Нужна общедоступная HTTPS-страница поддерживаемого размера."
