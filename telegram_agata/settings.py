"""Operator-owned JSON configuration outside Git. Environment takes precedence."""

import json
import os
from pathlib import Path
import re
import tempfile
from getpass import getpass

from filelock import FileLock
from .state import home


def _read(path):
    if not path.is_file():
        return {}
    try:
        values = json.loads(path.read_text(encoding="utf-8-sig"))
    except (UnicodeError, json.JSONDecodeError):
        raise ValueError(
            "Проверь формат UTF-8 и JSON в private/settings.json."
        ) from None
    if not isinstance(values, dict):
        raise ValueError("В private/settings.json нужен JSON-объект с настройками.")
    for name, value in values.items():
        if not name.startswith(("AGATA_", "TELEGRAM_")) or name in {
            "AGATA_HOME",
            "AGATA_AUTH_DIR",
        }:
            raise ValueError("Неизвестное поле локальной настройки")
        if type(value) not in (str, int):
            raise ValueError(
                "В private/settings.json значением должна быть строка или целое число."
            )
    return values


def load_settings():
    for name, value in _read(home() / "private" / "settings.json").items():
        if str(value).strip():
            os.environ.setdefault(name, str(value))


def ollama_port(*, for_brain=False):
    value = os.getenv("AGATA_OLLAMA_PORT", "11434")
    if for_brain:
        value = os.getenv("AGATA_LOCAL_MODEL_PORT") or value
    value = value.strip()
    port = int(value) if value.isascii() and value.isdigit() and len(value) <= 5 else 0
    return port if 0 < port <= 65535 else 0


def update_settings(changes):
    path = home() / "private" / "settings.json"
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with FileLock(str(path.parent / "settings.lock"), timeout=10):
        options = _read(path)
        options.update(changes)
        fd, name = tempfile.mkstemp(dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(options, f, indent=2, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(name, path)
        finally:
            Path(name).unlink(missing_ok=True)
    os.environ.update({k: str(v) for k, v in changes.items()})


def telegram_setup():
    params = {}
    for k, label in (
        ("TELEGRAM_API_ID", "api_id приложения Telegram"),
        ("TELEGRAM_OWNER_USER_ID", "Твой числовой Telegram ID (владелец)"),
    ):
        value = os.getenv(k) or input(label + ": ").strip()
        if not value.isascii() or not value.isdigit() or int(value) <= 0:
            raise ValueError("Нужен положительный числовой идентификатор.")
        params[k] = value
    configured = os.getenv("TELEGRAM_API_HASH_FILE")
    if configured:
        path = Path(configured).expanduser().resolve()
        try:
            secret = path.read_text("ascii").strip()
        except (OSError, UnicodeError):
            raise ValueError(
                "Проверь наличие и доступность файла TELEGRAM_API_HASH_FILE."
            ) from None
    else:
        folder = Path.home() / ".agata-telegram-auth"
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        path = folder / "api-hash"
        with FileLock(str(folder / "setup.lock"), timeout=30):
            candidate = os.getenv("TELEGRAM_API_HASH", "").strip()
            if path.exists():
                secret = path.read_text("ascii").strip()
                if candidate and candidate != secret:
                    raise ValueError(
                        "Сохранён другой api_hash. Укажи отдельный TELEGRAM_API_HASH_FILE."
                    )
            else:
                secret = candidate or getpass("api_hash приложения Telegram: ").strip()
                if re.fullmatch("[a-fA-F0-9]{32}", secret):
                    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                    with os.fdopen(fd, "w", encoding="ascii") as f:
                        f.write(secret)
    if not re.fullmatch("[a-fA-F0-9]{32}", secret):
        raise ValueError(
            "Проверь api_hash приложения Telegram (32 шестнадцатеричных символа)."
        )
    params["TELEGRAM_API_HASH_FILE"] = str(path)
    update_settings(params)
