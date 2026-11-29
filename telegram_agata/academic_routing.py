"""Resolve an academic summary only from the owner's current request or its subject."""

from dataclasses import dataclass
import re


LIFEOS_NAME = re.compile(r"\b(?:life[\s-]*os|лайф[\s-]*ос)(?:а|е|у|ом)?\b", re.I)
_REPORT = re.compile(r"\b(?:отчет|сводк|обзор|резюм|итог|результат)\w*")
_SUBJECTS = re.compile(
    r"\b(?:предмет|дисциплин|успеваемост|оценк|оценок|учеб)\w*|\b(?:по|всем) курсам\b"
)
_READ = re.compile(
    r"\b(?:чекни|проверь|проверить|посмотри|покажи|открой|прочитай|глянь|дай|выведи|подведи|напиши|составь|сделай|расскажи)\b"
)
_DOCUMENT = re.compile(
    r"\b(?:файл|документ|pdf|пдф|загруженн|сохраненн|прикрепленн|оригинал)\w*"
)
_EXTERNAL_INPUT = r"\b(?:фото|скрин|картин|изображени|вложени)\w*|\bне (?:проверяй|читай|смотри|используй)\b"
_OTHER_INPUT = re.compile(_EXTERNAL_INPUT + r"|\bкак (?:составить|создать|написать)\b")
_FOLLOW_WORDS = set(
    """
а и тогда теперь ну да ладно все же я мне мои мой ты это эти этим этим-то ним них там оттуда
в вон из по на бд базе базу базы данных данные лайфос лайфосе lifeos лайф ос life os
чекни проверь посмотри глянь перечитай обнови покажи напиши дай скажи подведи сделай составь
коротко кратко краткий краткую краткие вкратце кратце короткий просто пожалуйста еще раз
итог итоги результата результаты результат сводку обзор резюме отчет отчеты общий общие
голосом текстом ответь только именно сами сохраненные отдельные загруженные прикрепленные
документы файлы ведомость ведомости без оценок дедлайнов открой прочитай нужны
""".split()
)


@dataclass(frozen=True)
class AcademicRequest:
    reports_only: bool = False
    course: str | None = None
    prefer_reports: bool = True


def _unquoted(question):
    return re.sub(r'«[^»]*»|“[^”]*”|"[^"]*"|`[^`]*`', " ", question)


def normalize(question):
    return " ".join(_unquoted(question).casefold().replace("ё", "е").split())


_SCHOLARSHIP = re.compile(r"\b(?:ст[ие]пень?ди\w*|ст[ие]пух\w*|стип(?:а|у|ы|е|ой))\b")
_TERM = re.compile(r"\b(?:триместр|семестр)\w*")
_STATUS = re.compile(
    r"\b(?:верн\w*|возвращ\w*|восстанов\w*|сохран\w*|потер\w*|лиш\w*|остал\w*|"
    r"получ\w*|положен\w*|назнач\w*|прохож\w*|прошел\w*|пройду|вышел\w*|претенд\w*|слет\w*|"
    r"выйду|светит|хват\w*|дотяг\w*|дотян\w*|будет|буду|дадут|есть)\b"
)
_ADVICE = re.compile(
    r"\b(?:как|сколько|чтобы|что (?:мне |еще |нужно |надо )*(?:сделать|сдать|закрыть|подтянуть|добрать)|"
    r"что делать|какие (?:предметы|курсы|задания|оценки|баллы)|с чего начать|посоветуй|помоги|план|"
    r"подтянуть|добрать)\b"
)
_TERM_WORK = re.compile(
    r"\b(?:закры\w*|сда\w*|закончи\w*|заверши\w*|подготов\w*|успе\w*|подтя\w*|балл\w*|"
    r"оценк\w*|набрать|добра\w*|делать|план)\b"
)


def _scholarship_topic(question, text):
    if _SCHOLARSHIP.search(text):
        return True
    # «Стёпу» and «вернул Степу домой» describe a person. Keep the spelling
    # of the original here because normalize() folds both case and ё.
    return bool(
        re.search(r"\bстеп(?:а|у|ы|е|ой)\b", _unquoted(question))
        and not re.search(
            r"\b(?:домой|друга|другу|другом|брата|сын[ау]|позвони\w*|из школы|"
            r"(?:деньги|долг|книгу|вещи) степе|у степы|к степе)\b", text
        )
    )


def _other_student(text, question):
    unquoted = _unquoted(question)
    return bool(
        re.search(
            r"\b(?:он|она|ему|ей|для (?:друга|подруги)|у (?:него|нее|них|степы|друга|подруги|"
            r"моего|моей)|мой друг|моя подруга)\b", text
        )
        or re.search(r"\b[Уу]\s+[А-ЯЁ][а-яё]+\b|\b(?:[Сс]тёп|Степ)[аеуы]\b", unquoted)
    )


def scholarship_context(question):
    text = normalize(question)
    return bool(
        not _other_student(text, question)
        and (_scholarship_topic(question, text) or _TERM.search(text) or _SUBJECTS.search(text))
    )


def scholarship_request(question, has_images=False, previous=""):
    """Return a personal status/plan request, including an immediately linked follow-up."""
    text = normalize(question)
    if (
        (has_images and not LIFEOS_NAME.search(text))
        or re.search(_EXTERNAL_INPUT, text)
        or _other_student(text, question)
        or re.search(
            r"\b(?:переведи|цитата|что (?:значит|такое)|как (?:пишется|перевести)|"
            r"не (?:ищи|показывай|проверяй))\b", text
        )
    ):
        return None
    scholarship = _scholarship_topic(question, text)
    # A hypothetical mark changes the question. Let the conversational model
    # evaluate the stated scenario instead of returning today's standing.
    if scholarship and re.search(r"\bесли\b", text):
        return None
    if scholarship and re.search(
        r"\b(?:выплат\w*|карт[ау]|поступлени\w*|перечисл\w*|денег|тенге|размер\w*|заявк\w*|документ\w*)\b", text
    ):
        return None
    study_period = _TERM.search(text) or re.search(
        r"\b(?:все (?:предметы|дисциплины)|(?:учебн\w+|экзаменационн\w+) сесси\w*)", text
    ) or re.fullmatch(
        r"(?:подскажи[, ]+)?как (?:мне |лучше |успешно |правильно )*(?:сдать|закрыть) "
        r"(?:зимнюю |летнюю )?сессию[?.! ]*", text
    )
    if study_period and _ADVICE.search(text) and _TERM_WORK.search(text):
        return "trimester_plan"
    if scholarship:
        if _ADVICE.search(text) and (_STATUS.search(text) or _TERM_WORK.search(text)):
            return "trimester_plan"
        if _STATUS.search(text) or re.search(
            r"\b(?:что (?:там )?(?:по|со?)|как (?:там|со|(?:у меня )?(?:обстоят )?дела со?)|"
            r"моя стипендия|рассчитыва\w*|шанс\w*|все (?:хорошо|в порядке)|"
            r"на (?:ст[ие]пень?дии|ст[ие]пе|ст[ие]пухе))\b", text
        ):
            return "scholarship"
    if previous and scholarship_context(previous):
        follow = text.strip(" .?!,")
        if (
            _scholarship_topic(previous, normalize(previous))
            and re.search(r"\b(?:предмет|курс|дисциплин)\w*", text)
            and re.search(r"\b(?:закрыл[аи]?|сдал[аи]?)\b", text)
        ):
            return "scholarship"
        if re.fullmatch(
            r"(?:(?:а|и|ну|тогда|теперь|мне|скажи|подскажи)[ ,]+)*(?:что (?:мне |еще |лучше |нужно |надо )*(?:подтянуть|закрыть|сдать|добрать|делать дальше)|"
            r"сколько (?:еще )?(?:баллов )?(?:добрать|набрать|не хватает)|с чего (?:мне )?начать)(?: дальше| первым делом)?", follow
        ):
            return "trimester_plan"
        if re.fullmatch(r"(?:(?:а|ну|значит|тогда|я|ее|её)[ ,]+)*(?:сохранил[аи]?|вернул[аи]?|получу)(?: (?:ли|я|ее|её))*", follow):
            return "scholarship"
    return None


_TOTAL_WORD = re.compile(
    r"\b(?:тотал(?:ьный балл)?|итог(?:овая|овый|овую)?(?:\s+(?:оценк[ау]|балл))?|"
    r"общ(?:ая оценка|ий балл)|(?:course|overall) (?:grade|total))\b"
)


def total_subject(question, has_images=False):
    """None leaves other intents alone; an empty subject asks for a course name."""
    text = " ".join(question.casefold().replace("ё", "е").split()).strip(" ?!.")
    if (
        has_images
        or len(text) > 240
        or _OTHER_INPUT.search(text)
        or re.search(
            r"\b(?:матч|голы|ставк|бюджет|зарплат|платеж|трениров|проект|работу|задани|контрольную|экзамен|итоги|отчет|договор|совещани|встреч|переговор|обсуждени)\w*",
            text,
        )
    ):
        return None
    intent = normalize(question)
    if not _TOTAL_WORD.search(intent) and not re.search(
        r"\bоценк[ау]\s+(?:у меня\s+)?(?:за|по)\b", intent
    ):
        return None
    if re.search(
        r"\b(?:как (?:счита|вычисл|рассчит)|что (?:значит|такое)|переведи|не (?:показывай|проверяй|смотри)|напиши пример)",
        text,
    ):
        return None
    match = re.search(
        r"\b(?:по|за|for|in)\s+(?:(?:предмету|предмет|курсу|курс)\s+)?(.+)$", text
    )
    if match:
        subject = match[1].strip(' «»"?.!')
        if re.search(r"\b(?:всем|предметам|курсам|семестр|год)\b", subject):
            return None
        return subject
    if re.fullmatch(
        r"(?:(?:а|мой|какой|какая|у меня|покажи|скажи|ну|там|тогда)\s+)*"
        + _TOTAL_WORD.pattern
        + r"(?:\s+(?:у меня|по курсу))?",
        text,
    ):
        return ""
    return None


def lifeos_tool_requested(question, has_images=False):
    text = normalize(question)
    if has_images and not LIFEOS_NAME.search(text):
        return False
    if scholarship_request(question, has_images):
        return True
    if _OTHER_INPUT.search(text) and not (
        LIFEOS_NAME.search(text) and re.search(r"\b(?:сравни|сверь)\b", text)
    ):
        return False
    return bool(
        total_subject(question, has_images) is not None
        or (not _other_student(text, question) and _scholarship_topic(question, text)
            and re.search(r"\bесли\b", text))
        or LIFEOS_NAME.search(text)
        or _SUBJECTS.search(text)
        or re.search(
            r"план|расписани|пар[аыу]\b|дедлайн|календар|трениров|источник|после обеда|"
            r"мои (?:задачи|проекты|цели|привычки|расходы|финансы)|статистик\w+ развития|"
            r"gpa\b|regterm|регтерм|my (?:projects|tasks|goals|habits|progress|expenses)",
            text,
        )
    )


def _saved_reports(text):
    return bool(
        re.search(r"\bведомост\w*", text)
        or re.search(r"\bотчет\w*", text)
        and (
            _DOCUMENT.search(text)
            or re.search(
                r"\b(?:только|именно) (?:сами )?отчет|\bотдельн\w* отчет|\bбез (?:оценок|дедлайнов)|\bстатус\w* (?:отправки|готовности)",
                text,
            )
        )
    )


def academic_request(question, has_images=False):
    text = normalize(question)
    if text.split() == ["/lifeos", "course_reports"]:
        return AcademicRequest(reports_only=True)
    if len(question) > 450 or _OTHER_INPUT.search(text):
        return None
    named = LIFEOS_NAME.search(text)
    if has_images and not named:
        return None
    academic = _SUBJECTS.search(text)
    named_card = re.search(r'[«"“]итоги по предметам[»"”]', question, re.I) and (
        named or _READ.search(text) or not text.strip("?.!")
    )
    ledger = re.search(r"\bведомост\w*", text)
    if not (named_card or ledger or _REPORT.search(text)):
        return None
    if not academic and re.search(r"\b(?:трениров|зарплат|финанс|платеж)\w*", text):
        return None
    report_in_lifeos = named and re.search(r"\bотчет\w*", text)
    plain_ledger = ledger and re.fullmatch(
        r"(?:(?:покажи|открой|проверь|принеси|мою|моя|мои|мне)\s+)*ведомост[ьи][?!.]?",
        text,
    )
    if not (
        academic or named_card or report_in_lifeos or ledger and (named or plain_ledger)
    ):
        return None
    if not (
        named_card
        or ledger
        or named
        or _READ.search(text)
        or re.search(
            r"\b(?:мои|моя|всем|мне)\b|^(?:итоги|сводка|обзор) по предметам\b", text
        )
    ):
        return None
    course = re.search(
        r"\bпо (?:предмету|дисциплине) [«\"]?([^,.!?\n»\"]{1,100})", question, re.I
    )
    selected = None
    if course:
        selected = re.split(
            r"\s+и\s+(?:напиши|подведи|скажи|покажи|дай)\b",
            course[1],
            maxsplit=1,
            flags=re.I,
        )[0].strip()
    reports_only = bool(named_card or _saved_reports(text))
    individual_records = re.search(r"\b(?:оценк|оценок|дедлайн|срок|задани)\w*", text)
    prefer_reports = (
        reports_only or bool(re.search(r"\bотчет\w*", text)) or not individual_records
    )
    return AcademicRequest(reports_only, selected, prefer_reports)


def summary_followup(question):
    text = normalize(question)
    if re.fullmatch(
        r"(?:(?:а|ну|тогда|теперь)\s+)*(?:(?:скажи|объясни|расскажи|перескажи|напиши)\s+)?"
        r"(?:это\s+)?(?:своими словами|по[ -]человечески|как человеку)[.!?]*",
        text,
    ):
        return True
    words = set(re.findall(r"[\w-]+", text))
    return bool(
        len(text) <= 180
        and words <= _FOLLOW_WORDS
        and (
            _REPORT.search(text)
            or _saved_reports(text)
            or (_READ.search(text) and words & {"бд", "базу", "базе", "данные"})
        )
    )


def prior_academic_request(question, history):
    only_reports = _saved_reports(normalize(question))
    for row in history:
        request = academic_request(row["question"], row["has_images"])
        if request:
            return AcademicRequest(
                only_reports or request.reports_only,
                request.course,
                only_reports or request.prefer_reports,
            )
        if row["has_images"] or not summary_followup(row["question"]):
            break
        only_reports |= _saved_reports(normalize(row["question"]))
    return None
