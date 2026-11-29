"""
Рабочая память Агаты.

Хранит актуальный контекст (последние 1–3 дня) в виде Markdown-файла.
Передаётся как пользовательский контекст.
Обновляется вручную или через процесс консолидации ("сон").

Побочные эффекты: чтение/запись файла data/working_memory.md.
"""

import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import config

logger = logging.getLogger(__name__)

# Шаблон для первого запуска
_TEMPLATE: str = """\
# Рабочая память Агаты

## О пользователе
- (пока ничего не известно)

## Текущие задачи
- (нет активных задач)

## Важные факты
- (пусто)
"""


def read() -> str:
    """Прочитать рабочую память. Создаёт шаблон, если файл не существует."""
    path: Path = config.WORKING_MEMORY_PATH
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(_TEMPLATE)
        except FileExistsError:
            return path.read_text(encoding="utf-8")
        return _TEMPLATE


def write(content: str) -> None:
    """Перезаписать рабочую память новым содержимым."""
    path: Path = config.WORKING_MEMORY_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    logger.info("Рабочая память обновлена (%d символов)", len(content))
