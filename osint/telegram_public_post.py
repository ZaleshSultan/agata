"""Read a single public post from its official Telegram embed."""

import re

from bs4 import BeautifulSoup

from . import starred_sources

_POST = re.compile(
    r"https://t\.me/([A-Z][A-Z0-9_]{1,31})/([1-9][0-9]{0,9})/?", re.ASCII | re.IGNORECASE
)
# Service paths from https://core.telegram.org/api/links do not identify channels.
_SERVICE_PATHS = {
    "addemoji",
    "addlist",
    "addstickers",
    "addstyle",
    "addtheme",
    "auction",
    "auth",
    "bg",
    "boost",
    "call",
    "confirmphone",
    "contact",
    "giftcode",
    "invoice",
    "iv",
    "joinchat",
    "login",
    "nft",
    "proxy",
    "setlanguage",
    "share",
    "socks",
    "web",
    "www",
}
_HELP = "Укажи ссылку на одну публичную публикацию, например /osint telegram https://t.me/telegram/83."
_UNAVAILABLE = "Telegram не предоставил открытый виджет запрошенной публикации."


def _published_text(body, post):
    try:
        page = BeautifulSoup(body.decode("utf-8"), "html.parser")
    except UnicodeDecodeError:
        return "unavailable", ""
    widgets = page.select(".tgme_widget_message[data-post]")
    exact = [
        w
        for w in widgets
        if w["data-post"].isascii()
        and w["data-post"].lower() == post
        and w.find_parent(attrs={"data-post": True}) is None
    ]
    if len(exact) != 1:
        error = page.select_one(".tgme_widget_message_error")
        if (
            not widgets
            and error
            and error.get_text(strip=True).lower().rstrip(".")
            in {"post not found", "message not found"}
        ):
            return "not_found", ""
        return "unavailable", ""
    widget = exact[0]
    # An embed can also contain a reply, a link preview or another post.
    for extra in widget.select(
        "[data-post], .tgme_widget_message_reply, .tgme_widget_message_link_preview, "
        ".tgme_widget_message_forwarded_from, .tgme_widget_message_footer, "
        "script, style, template, noscript, iframe, [hidden]"
    ):
        extra.extract()
    if widget.select_one(".tgme_widget_message_error"):
        return "unavailable", ""
    blocks = widget.select(".tgme_widget_message_text")
    if not blocks:
        return "no_text", ""
    if len(blocks) != 1:
        return "unavailable", ""
    block = blocks[0]
    for line_break in block.find_all("br"):
        line_break.replace_with("\n")
    text = block.get_text().strip()
    return ("ok", text) if text else ("no_text", "")


async def read_telegram_post(target):
    match = _POST.fullmatch(target) if isinstance(target, str) else None
    if not match or match[1].lower() in _SERVICE_PATHS:
        raise ValueError(_HELP)
    post = f"{match[1].lower()}/{match[2]}"
    source = f"https://t.me/{post}"
    try:
        body = await starred_sources._get(
            source + "?embed=1", "Telegram", allow_missing=True
        )
    except starred_sources._SourceError as exc:
        return {
            "status": "unavailable",
            "source": source,
            "text": "",
            "detail": str(exc),
        }
    status, text = ("not_found", "") if body is None else _published_text(body, post)
    return {"status": status, "source": source, "text": text}


async def telegram_reply(target):
    row = await read_telegram_post(target)
    if row["status"] == "ok":
        return f"Публикация Telegram\n{row['text']}\n\n{row['source']}"
    note = {
        "unavailable": row.get("detail", _UNAVAILABLE),
        "not_found": "Telegram не нашёл открытую публикацию по этой ссылке.",
        "no_text": "Открытый виджет этой публикации не содержит текста сообщения.",
    }[row["status"]]
    return f"{note}\n{row['source']}"
