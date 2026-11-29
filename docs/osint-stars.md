# OSINT и репозитории со звёздами

26 ноября 2026 года GitHub вернул для авторизованной учётной записи ZaleshSultan 40 уникальных репозиториев. Все поместились на первую страницу API при размере страницы 100. Ссылки на следующую страницу не было. [Звёзды ZaleshSultan](https://github.com/ZaleshSultan?tab=stars).

## Проверки, доступные из Агаты

| Проект со звёздочкой | Что использует Агата |
|---|---|
| [sherlock-project/sherlock](https://github.com/sherlock-project/sherlock) | Sherlock проверяет заданный ник на открытых площадках. Совпадение даёт ссылку для проверки владельцем. |
| [arxhr007/Aliens_eye](https://github.com/arxhr007/Aliens_eye) | Дополнительная проверка ника на GitLab, Chess.com и Bluesky через Aliens Eye. |
| [ythx-101/x-tweet-fetcher](https://github.com/ythx-101/x-tweet-fetcher) | Агата самостоятельно обращается к FxTwitter, публичному API для одной публикации, который использует этот проект. Перед показом сверяет автора, номер и ссылку. Сторонняя CLI не требуется. |

## Новостные и природные источники

Следующие пять проектов документируют подходящие источники данных. Агата обращается к первичным API и RSS самостоятельно. У автономных панелей есть собственные серверы, планировщики и хранилища.

| Проект со звёздочкой | Применение |
|---|---|
| [OpenOSINT/OpenOSINT](https://github.com/OpenOSINT/OpenOSINT) | Пассивный сбор DNS, RDAP и географических упоминаний GDELT. Для поиска заголовков Агата использует отдельный GDELT DOC API. DNS и RDAP уже были в проекте. |
| [calesthio/Crucix](https://github.com/calesthio/Crucix) | Агрегация GDELT и RSS. Команда новостей ищет конкретную тему по запросу пользователя. |
| [koala73/worldmonitor](https://github.com/koala73/worldmonitor) | Каталог новостных и природных источников. При недоступности GDELT Агата проверяет текущую ленту BBC World и указывает фактический источник. Для вызова размещённых инструментов World Monitor нужен ключ или OAuth. |
| [eli-labz/Third-Eye](https://github.com/eli-labz/Third-Eye) | Источник данных о землетрясениях — USGS. Агата показывает до пяти последних событий мировой суточной ленты M4.5+. |
| BigBodyCobain/Shadowbroker | Его слой землетрясений также использует USGS. Один запрос к USGS покрывает этот источник у обоих проектов. |

[FxTwitter Status API](https://github.com/FxEmbed/FxEmbed/wiki/Status-Fetch-API) · [GDELT DOC](https://blog.gdeltproject.org/gdelt-doc-2-0-api-debuts/) · [RSS BBC World](https://feeds.bbci.co.uk/news/world/rss.xml) · [Формат USGS](https://earthquake.usgs.gov/earthquakes/feed/v1.0/geojson.php).

## Справочники в каталоге Агаты

| Проект | Раздел в каталоге |
|---|---|
| [frangelbarrera/OSINT-BIBLE](https://github.com/frangelbarrera/OSINT-BIBLE#20-content-verification) | Проверка происхождения и содержания материалов. |
| [ubikron/Awesome-AI-OSINT](https://github.com/ubikron/Awesome-AI-OSINT#articles-and-videos) | Статьи и видео по ИИ в исследованиях открытых источников. |
| [Astrosp/Awesome-OSINT-List](https://github.com/Astrosp/Awesome-OSINT-List#video-osint--verification) | Проверка видеоматериалов. |

## Специализированные проекты

| Репозиторий | Назначение и решение |
|---|---|
| ninedter/pcap-hunter | Анализ переданных пользователем сетевых дампов. Для него нужны отдельная загрузка файлов и среда анализа трафика. |
| ALW1EZ/PANO | Настольная Qt-система построения графов, хронологии и анализа связей. У Агаты есть собственный формат графа и отчёта. |
| atiilla/GeoIntel | Отправляет изображение во внешний Gemini API для предположения о месте съёмки. Требует отдельного ключа и передачи изображения. |
| unicodeveloper/globalthreatmap | Интерактивные карты и отчёты, использующие сторонний Valyu API с оплатой и карты Mapbox. |
| KatrielMoses/voidaccess, apurvsinghgautam/robin | Поиск и автоматическая обработка ресурсов сети Tor. Для предметной проверки публичных веб-источников эти платформы не использованы. |
| chadi0x/TheBigBrother, samugit83/redamon | Комплексное отслеживание и автоматизированные наступательные сценарии выходят за рамки публичных справок Агаты. |
| FalconForceTeam/FalconFriday | Правила обнаружения для закрытой телеметрии предприятия, полезные в SOC. |
| LeakCheck/leakcheck-api | Клиент базы утечек. Данные утечек не входят в источники этого подключения. |
| mnasharifiya/aisec, mukul975/Anthropic-Cybersecurity-Skills | Контроль вызовов инструментов и сборник сценариев безопасности. Оба проекта выполняют другие задачи. |

## Остальные 17 репозиториев

| Назначение | Репозитории |
|---|---|
| Обучение и учебные приложения | sawayaka143/cinema-ticketing-system, zedsalim/moodle-scraper, AbGhost-cyber/CollegeCGPAios, UniStudents/unistudents-app, nst-sdc/Personalized-Academic-Tracker, academico-sis/academico, avinashkranjan/Friday |
| Игры и средства общения | Revivedx/SavageWindRecomp, gazijarin/itsgiving |
| Маркетинг и работа с моделями | ethanplusai/sellbird, experientiallabs/experiential, lyogavin/airllm |
| Ассистенты и персональные приложения | Genesis1231/Eva01, Ouru77/ev-assistant, lifeos-app/lifeos, atanasovmi/Grundlagen-Programmieren-G14, Robinson-AI-Lab/FridayOS1.0 |

## Дополнительный список из 13 проектов

| Репозиторий | Применение в Агате |
|---|---|
| [Web-Check](https://github.com/lissy93/web-check/blob/master/api/headers.js) | `/osint site` показывает публичные NS-записи, срок сертификата TLS и заголовки одного HTTPS-ответа. `/osint archive` проверяет наличие архивной копии указанной страницы. |
| [SpiderFoot](https://github.com/smicallef/spiderfoot/blob/master/README.md#L144) | Из справочника модулей использован публичный Wayback Machine. Интернет-архив проверяется отдельно по одному точному адресу. |
| [API-s-for-OSINT](https://github.com/cipher387/API-s-for-OSINT/blob/main/README.md#L300) | Раздел архивов ведёт к тому же источнику Wayback Machine, доступному в Агате через `/osint archive`. |
| [Awesome-Telegram-OSINT](https://github.com/ItIsMeCall911/Awesome-Telegram-OSINT#readme) | Справочник открытых каналов. `/osint telegram` сверяет конкретную публичную публикацию в оригинальном виджете Telegram. |
| [OSINT-Cheat-sheet](https://github.com/Jieyab89/OSINT-Cheat-sheet#readme) | Из каталога открытых данных подключён World Bank Indicators API. `/osint worldbank` показывает опубликованные значения указанного показателя по стране. |
| [Mr.Holmes](https://github.com/Lucksi/Mr.Holmes/blob/master/Core/Support/Phone/Numbers.py) | Для проверки телефона Mr.Holmes и [PhoneNumber-OSINT](https://github.com/spider863644/PhoneNumber-OSINT/blob/main/phonenumber_osint.py) используют `phonenumbers`. В Агате тот же справочник доступен через `/osint phone`. Поиск по никам и проверка регистрации домена доступны через Sherlock и RDAP. |
| [TorBot](https://github.com/DedSecInside/TorBot#readme) | Подход к визуализации ссылок сопоставлен с существующим графом `/osint compare`. Команда работает по публичным HTTPS-страницам профилей. |
| [Robin](https://github.com/apurvsinghgautam/robin#readme) | Сопоставлен с существующим отчётом Агаты по доказательствам и ссылкам. Основное назначение Robin — поиск в сети Tor. |
| [Osintgram](https://github.com/Datalux/Osintgram#readme) | В Агате уже доступно чтение видимых полей профиля Instagram. Osintgram получает данные через авторизованный API или сторонний сервис. |
| [X-osint](https://github.com/TermuxHackz/X-osint#readme) | В Агате уже есть публичные доменные проверки и извлечение технических метаданных из переданных изображений. X-osint также работает с персональными идентификаторами. |
| [Claude-OSINT](https://github.com/elementalsouls/Claude-OSINT#readme) | Набор инструкций для внешних проверок безопасности. В отчёте Агаты используются собственные правила проверки источников и маркировки косвенных сведений. |
| [whatsapp-osint](https://github.com/jasperan/whatsapp-osint#readme) | Проект записывает присутствие контактов через авторизованную сессию WhatsApp. Публичного источника для сравнения профилей в нём нет. |
| [Offensive-OSINT-Tools](https://github.com/wddadk/Offensive-OSINT-Tools#readme) | Каталог инструментов пентеста, где среди источников поиска ников указан уже подключённый Sherlock. |

Рабочие команды обращаются к первоисточникам. [Wayback Availability API](https://archive.org/help/wayback_api.php) · [Виджет публикации Telegram](https://core.telegram.org/widgets/post) · [World Bank Indicators API](https://datahelpdesk.worldbank.org/knowledgebase/articles/889392-about-the-indicators-api-documentation)

## Телефон и WhatsApp в каталоге HackUnderway

В Агате `/osint phoneweb` использует поиск по вариантам записи номера, в том числе Google через SerpAPI при наличии ключа. Команда `/osint whatsapp` читает опубликованные ссылки и явные подписи на найденных страницах и даёт ссылку на каждую публикацию. [SearchPhone](https://github.com/HackUnderway/SearchPhone/blob/main/search_phone.py) · [Извлечение ссылок в webspectre](https://github.com/HackUnderway/webspectre/blob/main/webspectre_scanner/scanner.py)

WhatsOSINT и whatslookup работают через сторонние API сведений о профилях. Источник результата команды Агаты — прочитанная страница. Пустая выдача означает, что доступные страницы не подтвердили контакт. [WhatsOSINT](https://github.com/HackUnderway/WhatsOSINT) · [whatslookup](https://github.com/HackUnderway/whatslookup)
