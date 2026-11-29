"""Extract the single number in an owner's conversational phone lookup."""

import re

_NUMBER = re.compile(
    r"(?<![\w+])\+?[0-9](?:[ .()\-\u00a0\u202f\u2010-\u2014]*[0-9])+(?![\w+])"
)
_PHONE = (
    r"(?:(?:про|по|о|об|у|для|с) )?(?:(?:это[тм]?|этого|этому|этой|этим) )?"
    r"(?:номер(?:а|у|ом|е)?(?: телефона)?|телефон(?:а|у|ом|е)?|(?:this |the )?(?:phone )?number)"
)
_VERB = (
    r"(?:проверь|проверить|пробей|пробить|посмотри|посмотреть|найди|найти|поищи|"
    r"узнай|узнать|покажи|показать|расскажи|рассказать|определи|определить|"
    r"погугли|загугли|check|look up|google|search for)"
)
_NAME = (
    r"(?:фио|ф и о|(?:полное )?имя(?: и фамилию)?|фамилию (?:и )?имя(?: (?:и )?отчество)?)"
    r"(?: (?:владельца|представителя|абонента))?"
)
_CONTACT = r"(?:опубликованн\w* |публичн\w* )?(?:рабоч(?:ий|ие) )?контакт(?:ы)?"
_GOOGLE = r"(?:(?:google|гугл(?:е|а)?)(?:[ -](?:доркинг|dorking))?)"
_DETAILS = (
    r"(?:вс[её](?: что (?:только )?(?:можно|возможно|известно))?|"
    r"(?:всю |публичную )?(?:информацию|инфу)|(?:доступные )?сведения|(?:публичные )?упоминания|"
    rf"{_NAME}|владельца|{_CONTACT}|страну(?: и оператора)?|оператора(?: и страну)?)"
)
_QUESTION = (
    r"(?:что (?:за|это за|известно|можно (?:узнать|найти)|можешь (?:сказать|узнать))|"
    r"кто (?:мне )?звонил|кто (?:владелец|владеет)|кому принадлежит|как зовут владельца|на кого зарегистрирован|"
    r"(?:из )?какой страны|какой (?:это )?оператор|чей(?: это)?)"
)
_PREFIX = r"(?:(?:агата|агаточка) )?(?:а )?(?:(?:пожалуйста|можешь|попробуй|please) )*"
_WHATSAPP = r"(?:whats[ -]?app|в[ао](?:тс|ц)апп?[ае]?)(?: business| бизнес)?"
_WHATSAPP_REQUEST = re.compile(
    rf"{_PREFIX}(?:"
    rf"(?:{_VERB}(?: пожалуйста)? (?:опубликованную )?(?:ссылку на )?|есть (?:ли )?){_WHATSAPP}(?: {_PHONE})?"
    rf"|{_VERB}(?: пожалуйста)?(?: {_PHONE})? (?:в|on) {_WHATSAPP}"
    rf"|{_PHONE} есть {_WHATSAPP})(?: пожалуйста)?"
)
_REQUEST = re.compile(
    rf"{_PREFIX}"
    rf"(?:(?:{_VERB}(?: пожалуйста)?(?: {_DETAILS})?|{_QUESTION}|{_NAME}|"
    rf"(?:сделай )?(?:осинт|osint|{_GOOGLE}))(?: (?:в|через) {_GOOGLE})?(?: {_PHONE})?"
    rf"(?: (?:через|в) (?:осинт|osint|{_GOOGLE}))?(?: и (?:найди|узнай|покажи) (?:{_NAME}|{_CONTACT}))?|"
    r"(?:(?:осы|мына) )?(?:телефон )?нөмір(?:ін|ді) (?:тексер|тексеріп бер))"
    r"(?: пожалуйста)?",
)
# Match these cues only after the whole utterance has matched a lookup request.
_PUBLIC = re.compile(
    r"\b(?:google|гугл\w*|погугли|загугли|фио|ф и о|имя|фамилию|владелец|владельца|владеет|"
    r"принадлежит|зарегистрирован|чей|звонил|упоминания|контакт\w*|всю|вс[её]|публичн\w*|"
    r"осинт|osint|информацию|инфу|что известно|что можно (?:узнать|найти)|пробей|пробить)\b"
)
_DATE_OR_IP = re.compile(
    r"(?:\d{1,3}\.){3}\d{1,3}|\d{4}-\d{2}-\d{2}|\d{2}[.-]\d{2}[.-]\d{4}"
)
_PUBLICATION_SITES = {
    "olx": re.compile(r"\b(?:olx|олх|оликс)(?: kz)?\b"),
    "vk": re.compile(r"\b(?:vk(?: com| ru)?|вк|вконтакте)\b"),
    "instagram": re.compile(r"\b(?:instagram(?: com)?|инст(?:ар?грамм?[ае]?|а|е))\b"),
}
_SITE_LIST = r"площадка(?: (?:(?:и|или) )?(?:(?:на|в) )?площадка)*"
_PAGE_TYPE = r"(?:объявлени\w*|публикаци\w*|пост(?:ы|ах|е|ов)|соцсет(?:ях|и))"
_PUBLICATION_PLACE = re.compile(
    rf"\b(?:(?:в|на|по) )?(?:(?:открыты\w*|публичны\w*) )?"
    rf"(?:{_PAGE_TYPE}(?: (?:(?:на|в) )?{_SITE_LIST})?|{_SITE_LIST})\b"
)
_POSTED = (
    r"(?:указан|опубликован|зарегистрирован|упоминался|встречался|публиковался|есть)"
)
_WHERE = r"(?:где|на каких сайтах)"
_PUBLICATION_QUESTION = re.compile(
    rf"{_PREFIX}(?:(?:{_VERB}|подскажи) )?"
    rf"(?:{_WHERE} (?:был )?{_POSTED}(?: {_PHONE})?"
    rf"|{_WHERE} {_PHONE} (?:был )?{_POSTED}|{_POSTED} ли {_PHONE})(?: пожалуйста)?"
)


def _publication_scope(wording):
    sites = []
    phrasing = wording.replace("/", " ")
    phrasing = re.sub(rf"\b(?:в|на) каких (?={_PAGE_TYPE}\b)", "где ", phrasing)
    for site, pattern in _PUBLICATION_SITES.items():
        phrasing, mentions = pattern.subn("площадка", phrasing)
        if mentions:
            sites.append(site)
    phrasing, places = _PUBLICATION_PLACE.subn(" ", phrasing)
    if not places and not re.search(rf"\b{_WHERE}\b", phrasing):
        return None
    phrasing = " ".join(phrasing.split())
    if not (
        _PUBLICATION_QUESTION.fullmatch(phrasing)
        or (places and _REQUEST.fullmatch(phrasing))
    ):
        return None
    if not sites and re.search(r"\bобъявлени\w*", wording):
        return ("olx",)
    if not sites and re.search(r"\bсоцсет(?:ях|и)\b", wording):
        return ("vk", "instagram")
    return tuple(sites) or True


def phone_request(
    text: str,
) -> tuple[str, str] | tuple[str, str, tuple[str, ...] | bool] | None:
    if not text or len(text) > 220 or text.lstrip().startswith("/"):
        return None
    numbers = list(_NUMBER.finditer(text))
    if len(numbers) != 1:
        return None
    match = numbers[0]
    number = match.group()
    digits = re.sub(r"\D", "", number)
    wording = text[: match.start()] + " " + text[match.end() :]
    wording = " ".join(re.sub(r"[,.:!?—–]", " ", wording.casefold()).split())
    whatsapp = bool(_WHATSAPP_REQUEST.fullmatch(wording))
    publications = _publication_scope(wording)
    if not whatsapp and not publications and not _REQUEST.fullmatch(wording):
        return None
    international = number.startswith(("+", "00"))
    if number.startswith("00"):
        digits = digits[2:]
    if len(digits) > 15:
        return None
    if not international or len(digits) < 7:
        # Short numbers and national notation need a phone label to distinguish them from other figures.
        if not re.search(r"\b(?:номер\w*|телефон\w*|нөмір\w*|number)\b", wording):
            return None
        if _DATE_OR_IP.fullmatch(number):
            return None
    if whatsapp:
        return "whatsapp", number
    if publications:
        return "publications", number, publications
    return ("phoneweb" if _PUBLIC.search(wording) else "phone", number)


def phone_target(text: str) -> str | None:
    request = phone_request(text)
    return request[1] if request else None
