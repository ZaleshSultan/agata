"""Owner's dedicated local exchange folder. Files are never executed or overwritten."""

import os
import re
import stat
from pathlib import Path, PureWindowsPath


def _ordinary(path):
    st = path.lstat()
    return (
        not path.is_symlink()
        and not (
            getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        )
        and (
            stat.S_ISDIR(st.st_mode) or (stat.S_ISREG(st.st_mode) and st.st_nlink == 1)
        )
    )


def open_shared_document(data_home, name):
    """Open a named document in its Windows viewer after an explicit owner request."""
    if (not re.fullmatch(r"[\w-][\w .-]{0,119}", name)
            or PureWindowsPath(name).is_reserved()
            or Path(name).suffix.casefold() not in {".txt", ".md", ".pdf", ".docx", ".xlsx", ".pptx", ".csv"}):
        return "error", "Укажи имя документа из папки обмена shared-files, например «Файл: графики.xlsx»."
    root = Path(data_home).resolve() / "shared-files"
    path = root / name
    try:
        if root.resolve() != root or not _ordinary(root) or not _ordinary(path) or not path.is_file():
            return "unavailable", "Документ недоступен в папке обмена shared-files."
        if not hasattr(os, "startfile"):
            return "unavailable", "Открыть документ в приложении можно на подключённом ПК с Windows."
        os.startfile(str(path), "open")
    except OSError:
        return "unavailable", "Не удалось открыть документ из папки обмена shared-files."
    return "success", f"Передала «{name}» приложению Windows для открытия."


def file_reply(data_home, operation, name="", body=""):
    root = Path(data_home).resolve() / "shared-files"
    if root.resolve() != root:
        return "error", "Папка обмена недоступна."
    try:
        root.mkdir(mode=0o700, exist_ok=True)
        if not _ordinary(root):
            return "error", "Папка обмена недоступна."
        if operation == "list":
            entries = sorted(
                p.name + ("/" if p.is_dir() else "")
                for p in root.iterdir()
                if _ordinary(p)
            )
            return "success", "Папка обмена — " + (
                ", ".join(entries[:50]) or "пуста"
            ) + "."
        if (
            not re.fullmatch(r"[\w\-][\w .\-]{0,79}", name)
            or name.endswith((" ", "."))
            or PureWindowsPath(name).is_reserved()
        ):
            return "error", "Укажи одно имя непосредственно в папке обмена."
        path = root / name
        if operation == "mkdir":
            path.mkdir(mode=0o700)
            return "success", "Создала папку."
        if path.suffix.casefold() not in (".txt", ".md"):
            return "error", "Для чтения и записи поддерживаются .txt и .md."
        if operation == "write" and 0 < len(body) <= 2000:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(body)
            return "success", "Сохранила новый файл."
        if operation == "read" and _ordinary(path) and path.is_file():
            with path.open("rb") as stream:
                st = os.fstat(stream.fileno())
                if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
                    return "error", "Файл недоступен."
                sample = stream.read(8193)
            if len(sample) > 8192:
                return "error", "Файл слишком длинный для отправки текстом."
            return "success", sample.decode("utf-8-sig") or "Файл пуст."
    except FileExistsError:
        return "error", "Такое имя уже занято."
    except (OSError, UnicodeError):
        return "error", "Не могу прочитать или создать этот файл в папке обмена."
    return (
        "error",
        "Используй /files list, read имя.txt, mkdir имя или write имя.txt | текст.",
    )
