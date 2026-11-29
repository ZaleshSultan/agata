"""Local operator entry points. No web listener except the temporary OAuth callback."""

import argparse
import asyncio
from contextlib import closing
import io
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile

from .auth import Accounts, ServiceError
from .provider import Subscription, configured_effort
from .state import home, migrate, snapshot, State


AUTH_HELP = {
    "reasoning_model_required": "Укажи AGATA_CHATGPT_MODEL из каталога аккаунта для выбранного уровня рассуждения.",
    "reasoning_effort_unsupported": "Проверь AGATA_CHATGPT_REASONING_EFFORT и поддерживаемые выбранной моделью уровни.",
    "login_required": "Для этого аккаунта нужен вход. Запусти python -m telegram_agata login.",
    "consent_required": "Разреши Агате использовать подписку через python -m telegram_agata login.",
    "authorization_declined_or_expired": "Вход отменён или истёк. Чтобы начать снова, запусти python -m telegram_agata login.",
    "registration_mismatch": "Не совпала регистрация ChatGPT. Проверь python -m telegram_agata accounts и выполни login для выбранного аккаунта.",
    "identity_mismatch": "Не совпал аккаунт ChatGPT. Запусти login для сохранённого аккаунта или login --new-account для другого.",
    "invalid_identity": "Проверка аккаунта не прошла. Проверь часы компьютера, сеть и повтори python -m telegram_agata login.",
    "unknown_registration": "Выбери ID из python -m telegram_agata accounts или зарегистрируй аккаунт через login --new-account.",
    "choose_separate_private_auth_directory": "Укажи AGATA_AUTH_DIR вне Git и каталога AGATA_HOME.",
    "remote_revocation_unconfirmed": "Локальный выход завершён. Проверь отключение Агаты в настройках ChatGPT.",
    "auth_network_error": "Проверь соединение с сервером авторизации OpenAI и повтори вход.",
    "invalid_client": "Проверь выбранную регистрацию через python -m telegram_agata accounts и повтори вход.",
    "usage_limit": "Проверь лимит Агаты в ChatGPT Settings → Usage. После восстановления доступа отправь /resume.",
}


def install_snapshot(source, destination):
    """Expose a complete snapshot atomically without replacing an existing file."""
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / "snapshot.db"
        snapshot(source, staged)
        try:
            os.link(staged, destination)
        except FileExistsError:
            raise ValueError(
                "Файл назначения уже существует. Выбери новое имя."
            ) from None
        except OSError:
            # Some removable disks and network shares do not support hard links.
            with destination.open("xb") as output:
                try:
                    with staged.open("rb") as input_file:
                        shutil.copyfileobj(input_file, output)
                    output.flush()
                    os.fsync(output.fileno())
                except BaseException:
                    output.close()
                    destination.unlink(missing_ok=True)
                    raise


def backup(root, destination):
    """Back up the live memory database with SQLite's snapshot API, including context."""
    dest = Path(destination).resolve()
    if dest.exists():
        raise ValueError("Укажи новое имя файла резервной копии.")
    dest.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    install_snapshot(root / "agata.db", dest)


def restore(source, destination):
    root = Path(destination)
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    if any(root.iterdir()):
        raise ValueError("Для восстановления нужна пустая отдельная папка.")
    with closing(
        sqlite3.connect(Path(source).resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        if not db.execute(
            "select 1 from sqlite_master where name='telegram_tombstones'"
        ).fetchone():
            raise ValueError("Это не резервная копия памяти Telegram-Агаты.")
    install_snapshot(Path(source), root / "agata.db")


async def verify():
    """Exercise the real provider using synthetic messages and rendered pixels only."""
    from PIL import Image, ImageDraw, ImageFont
    from .brain import Ollama, selected_provider
    from .entry import App
    from .media import prepare_image
    from .registry import Registry

    provider = selected_provider()
    if isinstance(provider, Ollama):
        from .registry import response_text

        print("Локальная модель:", provider.model)
        output = await provider.infer(
            "Ответь кратко по-русски.",
            [
                {
                    "role": "user",
                    "content": "Посчитай 31 + 12 и назови результат цифрами.",
                }
            ],
        )
        if "43" not in response_text(output):
            raise ServiceError("local_smoke_mismatch")
        print("Ответ локальной модели проверен.")
        return
    model = await provider.selected()
    print("Модель аккаунта:", model["slug"])
    if effort := configured_effort(model):
        print("Запрошенный уровень рассуждения:", effort)
    with tempfile.TemporaryDirectory() as temp:
        app = App(Path(temp), provider)
        for q in (
            "Мне привезли чужую пиццу.",
            "Я действительно расстроен и очень устал.",
            "Коротко объясни мне, как работает радуга.",
        ):
            r = Registry(app, q, {}, {})
            # Smoke test on authored synthetic cases, without personal context or Internet searches.
            r.allowed = {"calculate", "get_current_datetime"}
            print(q, await app.converse(q, r), sep="\n")
        img = Image.new("RGB", (700, 140), "white")
        ImageDraw.Draw(img).text(
            (20, 35),
            "ERROR 4827: Missing configuration",
            font=ImageFont.load_default(size=30),
            fill="black",
        )
        stream = io.BytesIO()
        img.save(stream, format="PNG")
        ready = prepare_image(stream.getvalue())
        question = "Прочитай номер ошибки со скриншота и коротко объясни сообщение."
        answer = await app.converse(
            question,
            Registry(
                app, question, {"sample": {"url": ready["data_url"], "caption": ""}}, {}
            ),
        )
        print(answer)
        if "4827" not in answer:
            raise ServiceError("vision_smoke_mismatch")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(prog="python -m telegram_agata")
    cmds = parser.add_subparsers(dest="cmd", required=True)
    transport = cmds.add_parser("telegram")
    transport.add_argument("action", choices=("probe", "setup", "login", "run"))
    login = cmds.add_parser("login", help="Continue with ChatGPT")
    login.add_argument("--new-account", action="store_true")
    for name in ("accounts", "logout", "models", "status", "verify"):
        cmds.add_parser(name)
    cmds.add_parser("select").add_argument("client_id")
    brain = cmds.add_parser("brain", help="Модель для ноутбука и Telegram")
    brain.add_argument("provider", choices=("chatgpt", "ollama"))
    brain.add_argument("model", nargs="?")
    cmds.add_parser("migrate").add_argument(
        "source", type=Path, help="Папка data исходной Агаты"
    )
    cmds.add_parser("seed").add_argument("file", type=Path)
    cmds.add_parser("backup").add_argument("destination", type=Path)
    r = cmds.add_parser("restore")
    r.add_argument("source", type=Path)
    r.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        from .settings import load_settings, telegram_setup, update_settings

        load_settings()
        if args.cmd == "telegram":
            repo = Path(
                os.getenv(
                    "AGATA_KUNI_DIR", Path(__file__).resolve().parents[2] / "kuni"
                )
            )
            if not (repo / "agata_transport" / "__main__.py").is_file():
                raise ValueError(
                    "Укажи AGATA_KUNI_DIR для ветки Kuni с agata_transport."
                )
            sys.path.insert(0, str(repo.resolve()))
            from agata_transport.__main__ import main as telegram
            from agata_transport.native import TelegramError

            if args.action == "setup":
                telegram_setup()
            action = "login" if args.action == "setup" else args.action
            try:
                account_id = asyncio.run(telegram(action))
            except KeyboardInterrupt:
                if action != "run":
                    raise
                print("Telegram-транспорт остановлен.")
                return
            except TelegramError as exc:
                if exc.code == 429:
                    raise ValueError(
                        f"Telegram просит подождать {exc.retry_after} с. Затем повтори команду."
                    ) from None
                raise ValueError(
                    "Telegram отклонил запрос. Проверь реквизиты приложения и вход отдельного аккаунта через python -m telegram_agata telegram setup."
                ) from None
            except (TimeoutError, OSError):
                raise ValueError(
                    "Проверь соединение с Telegram и доступ к локальной TDLib-сессии. Затем повтори команду."
                ) from None
            except ModuleNotFoundError as exc:
                if exc.name != "tdjson":
                    raise
                raise ValueError(
                    "Для Telegram установи зависимости транспорта Kuni с tdjson и повтори telegram probe."
                ) from None
            if action == "login" and type(account_id) is int and account_id > 0:
                update_settings({"TELEGRAM_ASSISTANT_ACCOUNT_ID": str(account_id)})
        elif args.cmd == "brain":
            if args.model and args.provider != "ollama":
                raise ValueError("Имя локальной модели указывается после brain ollama.")
            changes = {"AGATA_BRAIN": args.provider}
            if args.model:
                changes["AGATA_LOCAL_MODEL"] = args.model
            update_settings(changes)
            print(
                "Выбрана модель для обоих каналов. Перезапусти Агату на ноутбуке и службу Telegram."
            )
        elif args.cmd == "login":
            Accounts().login(args.new_account)
            print("Вход подтверждён. Список моделей: python -m telegram_agata models")
        elif args.cmd == "accounts":
            data = Accounts().read()
            for key, rec in data["accounts"].items():
                print("*" if key == data["active"] else "-", key, rec.get("email", ""))
        elif args.cmd == "select":
            Accounts().select(args.client_id)
        elif args.cmd == "logout":
            Accounts().logout()
        elif args.cmd == "models":
            for model in asyncio.run(Subscription().models(refresh=True)):
                print(model["slug"], model.get("display_name", ""))
        elif args.cmd == "status":
            from .entry import App

            if not (home() / "agata.db").exists():
                print(
                    "База ещё не создана. Если есть прежняя память, сначала выполни migrate."
                )
                return
            print(App(home()).status())
        elif args.cmd == "verify":
            asyncio.run(verify())
        elif args.cmd == "migrate":
            print(migrate(args.source, home()))
        elif args.cmd == "seed":
            print("Новых записей импорта:", State(home()).seed(args.file))
        elif args.cmd == "backup":
            backup(home(), args.destination)
        elif args.cmd == "restore":
            restore(args.source, args.destination)
    except ServiceError as exc:
        code = str(exc)
        raise SystemExit(
            AUTH_HELP.get(
                code,
                f"Сервис Агаты вернул ошибку {code}. Проверь настройки и повтори команду.",
            )
        ) from None
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise SystemExit(
            str(exc)
            if isinstance(exc, (ServiceError, ValueError))
            else type(exc).__name__
        ) from None


if __name__ == "__main__":
    main()
