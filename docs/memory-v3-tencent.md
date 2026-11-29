# TencentDB Agent Memory и Агата

Проверен commit `3eb5b04fcf6a19d9690467cbce0dbd515b239040` от 24 ноября 2026 года. На изолированных SQLite-базах подняты настоящий MemoryCore и MemoryKnowledge. Рабочий бот, его переписка, память и ключи в эксперименте не участвовали. Для Агаты режим по умолчанию — `native`. [Исходный код проверенной ревизии](https://github.com/TencentCloud/TencentDB-Agent-Memory/tree/3eb5b04fcf6a19d9690467cbce0dbd515b239040)

## Архитектура и совместимость

| Компонент Tencent | Фактическое поведение и применение |
|---|---|
| L0 Conversation | Сообщения с ролями, сессией и временными метками. Добавление включает асинхронную обработку. В Агате переписка остаётся в локальном контуре. |
| L1 Atomic | Из L0 извлекаются атомарные записи типов episodic, persona и instruction. В v3 доступны query/search/update/delete. Вывод экстрактора требует проверки перед применением. |
| L2 Scenario и L3 Core | L2 группирует опыт в файлы сценариев. Генератор L3 обновляет модель персоны по накопленным сценам и порогу срабатывания. При подключении Knowledge Агата сохраняет собственную личность и системный промпт. |
| Поиск | В Core FTS5/BM25 и отдельный векторный поиск объединяются RRF с константой 60. Для SQLite используются два ранжированных списка. В standalone-конфигурации embedding provider по умолчанию `none`, BM25 настроен на китайский. Wiki использует собственный полнотекстовый индекс и граф ссылок. |
| Skill Library | Хранит версии, файлы, ресурсы, поддерживает извлечение, маршрутизацию и поиск навыков. Независимая локальная библиотека Агаты отвечает за согласование навыков с побочными эффектами. |
| Memory Hub / Asset Management | Панель управляет командами, пользователями, агентами, задачами и активами. Есть владельцы, состояния, видимость, ACL и фиксированные привязки. Метаданные Wiki/CodeGraph хранятся в Core, содержимое и индексы — в Knowledge. |
| Wiki / CodeGraph | Wiki индексирует страницы. CodeGraph индексирует файлы, символы и связи вызовов. Адаптер выбирает фиксированные инструменты чтения. Он использует Wiki search/read_page и поиск символов CodeGraph. Содержимое возвращается как данные с идентификатором актива и источником. |

Контракты подтверждены по [API Core v3](https://github.com/TencentCloud/TencentDB-Agent-Memory/blob/3eb5b04fcf6a19d9690467cbce0dbd515b239040/MemoryCore/v3-api-memorycore-doc.md), [реализации поиска и RRF](https://github.com/TencentCloud/TencentDB-Agent-Memory/blob/3eb5b04fcf6a19d9690467cbce0dbd515b239040/MemoryCore/src/core/hooks/auto-recall.ts), [standalone-конфигурации](https://github.com/TencentCloud/TencentDB-Agent-Memory/blob/3eb5b04fcf6a19d9690467cbce0dbd515b239040/MemoryCore/tdai-gateway.standalone.yaml) и [обработчикам инструментов Wiki/CodeGraph](https://github.com/TencentCloud/TencentDB-Agent-Memory/blob/3eb5b04fcf6a19d9690467cbce0dbd515b239040/MemoryKnowledge/src/routes/tools.ts).

Апстрим распространяется под MIT с требованием сохранять уведомление об авторских правах и текст лицензии при распространении существенных частей. У npm-зависимостей собственные условия. У тестировавшегося пакета `@colbymchenry/codegraph` 1.6.2 указана MIT. Адаптер Агаты использует стандартную библиотеку Python. Полный стек Tencent содержит отдельные Node-приложения, SQLite/FTS, sqlite-vec, CodeGraph с платформенными бинарными модулями, SDK моделей и необязательные интеграции. Для standalone не требуются Redis, MongoDB, ClickHouse и TCVDB. У MemoryCore требование Node ≥22.16; конкретная сборка Node должна содержать FTS5. [Лицензия](https://github.com/TencentCloud/TencentDB-Agent-Memory/blob/3eb5b04fcf6a19d9690467cbce0dbd515b239040/LICENSE) · [Пакет Core](https://github.com/TencentCloud/TencentDB-Agent-Memory/blob/3eb5b04fcf6a19d9690467cbce0dbd515b239040/MemoryCore/package.json) · [Зависимости Knowledge](https://github.com/TencentCloud/TencentDB-Agent-Memory/blob/3eb5b04fcf6a19d9690467cbce0dbd515b239040/MemoryKnowledge/package-lock.json)

Telegram-версия Агаты вызывает Responses/SSE через существующую прямую авторизацию ChatGPT. Настройка Tencent для Codex переключает model provider, Responses base URL и bearer token на MemoryProxy. Рецепт OpenClaw описывает собственный прокси и заголовки сессии, отдельно доступен лёгкий клиент Core. Совместимость проксирования существующей подписки владельца не подтверждена. Наш адаптер подключается к API памяти отдельными учётными данными. Для разделения проектных знаний разным агентам назначают свои user/agent identities и привязывают к ним одни и те же одобренные проектные активы. [Codex](https://github.com/TencentCloud/TencentDB-Agent-Memory/blob/3eb5b04fcf6a19d9690467cbce0dbd515b239040/agents/codex/README.md) · [OpenClaw](https://github.com/TencentCloud/TencentDB-Agent-Memory/blob/3eb5b04fcf6a19d9690467cbce0dbd515b239040/agents/openclaw/README.md) · [Адаптер OpenClaw](https://github.com/TencentCloud/TencentDB-Agent-Memory/tree/3eb5b04fcf6a19d9690467cbce0dbd515b239040/MemoryCore/openclaw-plugin)

## Проверенные границы доступа

* Core принимает Bearer сервиса и `x-tdai-service-id`. Большинству `/v3/meta/*` нужен ещё `x-tdai-user-key`. Часть data-plane операций доверяет вызывающему сервису. Одного заголовка с именем агента для защиты данных недостаточно. [Аутентификация Core](https://github.com/TencentCloud/TencentDB-Agent-Memory/blob/3eb5b04fcf6a19d9690467cbce0dbd515b239040/MemoryCore/src/metadata/router/auth.ts)
* При проверке user key MemoryProxy вызывает Core `/v3/meta/auth/verify` без заголовка Authorization. Core с включённым gateway key требует Bearer. Для Агаты Proxy и панель не запускаются. [Код MemoryProxy](https://github.com/TencentCloud/TencentDB-Agent-Memory/blob/3eb5b04fcf6a19d9690467cbce0dbd515b239040/MemoryProxy/src/auth.ts)
* В проверенной версии Knowledge его service key защищает записи, но встроенное исключение оставляет чтение Wiki и `/v3/tools/list`, `/v3/tools/call` открытым. Штатная точка входа вызывает `serve` без hostname. Для опыта запускается только [защищённая точка входа](../deploy/tencent-memory/knowledge-loopback.mjs). Она использует тот же upstream app, слушает исключительно `127.0.0.1` и требует собственный Bearer на всех маршрутах. Самостоятельный `src/server.ts` одновременно запускать нельзя. [Политика Knowledge](https://github.com/TencentCloud/TencentDB-Agent-Memory/blob/3eb5b04fcf6a19d9690467cbce0dbd515b239040/MemoryKnowledge/src/middleware/auth.ts) · [Штатный listener](https://github.com/TencentCloud/TencentDB-Agent-Memory/blob/3eb5b04fcf6a19d9690467cbce0dbd515b239040/MemoryKnowledge/src/server.ts)
* Python-клиент использует два разных literal-loopback origin, исключает редиректы и прокси окружения. Перед передачей поисковой строки оба listener должны ответить 401 на обезличенную пробу. Для каждого запроса заново проверяются команда и статус агента, тип/статус/срок актива, fixed binding и `acl/check` от имени текущего user key. В название проекта или в запрос нельзя подставить произвольный asset ID, URL или имя инструмента. Содержимое личного диалога в эти вызовы не передаётся.
* Wiki/CodeGraph с именами Agata, LifeOS, TASTAMA и любые другие проекты требуют явной карты `имя → ID` владельца. Карта пуста по умолчанию. `/project Agata` показывает локальный контекст, `/project Agata <тема>` дополнительно ищет в разрешённых активах. Обычные разговоры, получение предпочтений, профиля, запись и удаление используют локальную БД. Результаты Knowledge не импортируются. Хеш удалённого локального текста исключает точное повторение из выдачи гибрида. Удаление на стороне владельца общего Wiki остаётся отдельной операцией над независимым источником.
* Изоляция защищает от случайного общего доступа в данной топологии. Root/администратор хоста, процессы с доступом к обоим служебным ключам, журналы upstream и резервные копии остаются доверенными. В эксперименте не подключались учётные данные репозиториев, облачная телеметрия, внешние модели и автообновление источников.

## Общая база проектов через MCP

[Сервер stdio](../scripts/project_knowledge_mcp.py) предоставляет Codex, совместимому клиенту OpenClaw и другим MCP-клиентам ровно один инструмент `search_project_knowledge(project, query, limit)`. Вход фиксирует разрешённый проект, поисковую фразу и максимум пять результатов. Выход содержит текст, ID актива и ссылку внутри него. Личная SQLite-база, чат, запись и файловые ресурсы отсутствуют в интерфейсе. В тестовой сессии сервер успешно выдал факт Heliotrope и отклонил обращение к незарегистрированному проекту. Реальные конфигурации Codex и OpenClaw владельца не изменялись. [Протокол stdio](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports) · [Спецификация tools](https://modelcontextprotocol.io/specification/2025-11-25/server/tools)

Для каждого клиента оператор готовит отдельный scope-файл на хосте Knowledge. JSON использует те же поля, что манифест синтетического опыта: `core_url`, `knowledge_url`, `gateway_key`, `knowledge_key`, `service_id`, `team_id`, `agent_id`, `user_key` и `projects`. Служебный аккаунт процесса читает файл через установленную оператором переменную `AGATA_TENCENT_SCOPE_FILE`. В POSIX требуется закрыть доступ группе и остальным (`0600` или `0400`). Пакет скрипта и родительские каталоги должны быть под контролем администратора. Начальный пользователь Tencent для каждого клиента имеет свои fixed bindings и user key. Имена проектов, видимые при `tools/list`, ограничены его картой. Внутри одной машины с единственным доверенным владельцем stdio-команда имеет вид `/путь/к/venv/bin/python /путь/к/agata/scripts/project_knowledge_mcp.py`.

Для взаимно недоверенных агентов нужна граница ОС. На Debian отдельная учётная запись сервиса может принимать stdio через SSH-ключ конкретного агента с фиксированной командой. В `authorized_keys` атрибуты `restrict,command="/opt/agata-mcp/bin/codex-readonly"` ограничивают этот ключ конкретной обёрткой. Обёртка запускает Python по абсолютному пути с чистым окружением и фиксированным путём к scope-файлу данного агента. Команда клиента MCP в таком случае — `ssh -T -o BatchMode=yes agata-codex-knowledge`. У OpenClaw используются отдельный SSH-ключ, endpoint и scope. Сервисный аккаунт не должен иметь файловых прав на личную БД, переписку, OAuth-файлы и каталоги кода владельца. Обычный запуск обоих процессов под одним Windows/Unix-пользователем не разделяет их файловые права. Настройки SSH и учётные записи в рамках проверки не создавались.

## Воспроизведение C-live

Нужны изолированный каталог вне Agata, свободные локальные порты 18420/18421, Python окружения Агаты и Node с FTS5. На Windows проверены Node 24.14.0 для Core, Node 22.22.1 с соответствующей нативной сборкой better-sqlite3 для Knowledge. На локальной машине обнаружена Ubuntu WSL2 x86_64. Команды ниже показывают эквивалент для отдельного пользователя Debian/WSL с Node 22+ и Bash. Архив исходников или git checkout следует получать до передачи каких-либо данных.

```bash
umask 077
export AGATA_REPO="$PWD"                       # из каталога кода Agata
export TEST_DIR="$(mktemp -d)"
export AGATA_TENCENT_CHECKOUT="$TEST_DIR/tencent"
git clone https://github.com/TencentCloud/TencentDB-Agent-Memory "$AGATA_TENCENT_CHECKOUT"
git -C "$AGATA_TENCENT_CHECKOUT" checkout --detach 3eb5b04fcf6a19d9690467cbce0dbd515b239040
(cd "$AGATA_TENCENT_CHECKOUT/MemoryCore" && npm install --omit=dev --ignore-scripts --no-audit --no-fund --legacy-peer-deps)
(cd "$AGATA_TENCENT_CHECKOUT/MemoryKnowledge" && npm ci --omit=dev --ignore-scripts --no-audit --no-fund --legacy-peer-deps && npm rebuild better-sqlite3)
node -e "new (require('node:sqlite').DatabaseSync)(':memory:').exec('CREATE VIRTUAL TABLE t USING fts5(body)')"
export TDAI_DATA_DIR="$TEST_DIR/core-data"
export TDAI_METADATA_SQLITE_BASE_DIR="$TEST_DIR/core-meta"
export TDAI_GATEWAY_CONFIG="$AGATA_TENCENT_CHECKOUT/MemoryCore/tdai-gateway.standalone.yaml"
export TDAI_GATEWAY_HOST=127.0.0.1 TDAI_GATEWAY_PORT=18420 PORT=18421
export TDAI_GATEWAY_API_KEY="$(openssl rand -hex 32)"
export KNOWLEDGE_SERVICE_KEY="$(openssl rand -hex 32)"
export KNOWLEDGE_DATA_DIR="$TEST_DIR/knowledge-data"
mkdir -p "$KNOWLEDGE_DATA_DIR"
export KNOWLEDGE_DB_PATH="$KNOWLEDGE_DATA_DIR/knowledge.db"
export TDAI_LLM_BASE_URL=http://127.0.0.1:9/v1 TDAI_LLM_MODEL=offline TDAI_LLM_API_KEY=offline
export LLM_MODE=custom LLM_BASE_URL="$TDAI_LLM_BASE_URL" LLM_MODEL=offline LLM_API_KEY=offline
export KNOWLEDGE_AUTO_SYNC_ENABLED=false KNOWLEDGE_CLICKHOUSE_ENABLED=false
unset LANGFUSE_PUBLIC_KEY LANGFUSE_SECRET_KEY TMC_CALLBACK_URL
TSX="$AGATA_TENCENT_CHECKOUT/MemoryCore/node_modules/tsx/dist/loader.mjs"
node --import "$TSX" "$AGATA_TENCENT_CHECKOUT/MemoryCore/src/gateway/server.ts" >"$TEST_DIR/core.log" 2>&1 &
CORE_PID=$!
node --import "$TSX" "$AGATA_REPO/deploy/tencent-memory/knowledge-loopback.mjs" >"$TEST_DIR/knowledge.log" 2>&1 &
KNOWLEDGE_PID=$!
```

После старта двух локальных listener’ов заполните синтетический tenant. Скрипт создаёт обычного пользователя, команду, агента, одобренный Wiki и его привязку. Корпус записывается в новый временный том как заранее подготовленные страницы. При перезапуске штатный восстановитель Knowledge строит индекс. Генерация страниц из необработанных документов в эту метрику не входит.

```bash
python benchmarks/memory_v3/seed_tencent.py --output "$TEST_DIR/fixture.json"
kill "$KNOWLEDGE_PID"
wait "$KNOWLEDGE_PID"
node --import "$TSX" "$AGATA_REPO/deploy/tencent-memory/knowledge-loopback.mjs" >"$TEST_DIR/knowledge-index.log" 2>&1 &
KNOWLEDGE_PID=$!
# После восстановления индекса
python scripts/bench_memory_v3.py --variants A B C-offline C-live --tencent-fixture "$TEST_DIR/fixture.json" --output "$TEST_DIR/results"
kill "$KNOWLEDGE_PID" "$CORE_PID"
```

При недоступности зеркала npm в `MemoryKnowledge/package-lock.json` для тестовой копии можно заменить префикс `https://mirrors.tencent.com/npm/` на `https://registry.npmjs.org/`. Проверка npm по записанным integrity-хешам сохраняется. MemoryCore не поставляет npm lockfile. SHA фиксирует проверенные исходники, но диапазоны транзитивных зависимостей Core могут измениться. Локальный Node/модули требуются только для дополнительного сервиса. Для режима native дополнительных серверов и npm-пакетов не требуется.

## Конфигурация адаптера и ограничения

Для синтетического контура задаются `AGATA_MEMORY_PROVIDER=hybrid` и отдельные `AGATA_TENCENT_CORE_URL`, `AGATA_TENCENT_KNOWLEDGE_URL`, `AGATA_TENCENT_GATEWAY_KEY`, `AGATA_TENCENT_KNOWLEDGE_KEY`, `AGATA_TENCENT_USER_KEY`, `AGATA_TENCENT_SERVICE_ID`, `AGATA_TENCENT_TEAM_ID`, `AGATA_TENCENT_AGENT_ID`. `AGATA_TENCENT_PROJECTS` содержит JSON, например `{"agata":["wiki-12345678"],"lifeos":["cg-abcdefgh"]}` с ID реально одобренных активов. Режим `tencent` предпочитает Knowledge для тематических запросов, при сбое также возвращается к нативному хранилищу. Возврат к `AGATA_MEMORY_PROVIDER=native` и перезапуск клиента отключают интеграцию.

В реальном опыте Wiki вернул отдельный факт про Heliotrope, отсутствующий в локальном корпусе. Для чужой команды клиент вернул пустую выдачу, неверный ключ Knowledge завершил healthcheck отрицательно. CodeGraph upstream отдельно проиндексировал учебный JS-файл и вернул функцию `syntheticLantern` с позицией `lantern.js:1`. Авторизация запроса CodeGraph и обработка ответа проверены контрактным тестом. На Windows upstream `read_page` вернул `invalid_path` для валидного Wiki-результата. Клиент сохраняет исходный поисковый фрагмент. Длинный факт за пределами этого фрагмента может потеряться. Сравнительные показатели и условия замера приведены в [результатах бенчмарка](../benchmarks/memory_v3/README.md).

На проверенном Debian 8 логических ядер, 3,2 ГиБ RAM, из которых около 2,3 ГиБ использовалось при проверке, и около 548 ГиБ свободного диска. Доступная память ограничивает параллельное размещение Core, Knowledge, индексатора и модели. Тест проводился в отдельном пользовательском окружении Windows. Данные для выбора нагрузки Debian и для промышленного многопользовательского развёртывания не измерялись. Запуск моделей extraction/embedding возможен через отдельный локальный OpenAI-совместимый endpoint. В числе доступных моделей Ollama были Qwen3 и nomic-embed-text. В опыте поиска по уже готовому Wiki модели Tencent не вызывались. Решение о подключении личных данных требует отдельного подтверждения владельца.
