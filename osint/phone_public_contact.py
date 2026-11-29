"""Read explicit work contacts from schema.org cards in an already fetched page."""

import json
import re
from urllib.parse import parse_qsl, urlsplit

import phonenumbers as pn
from bs4 import BeautifulSoup, Comment, NavigableString

_ORGANIZATIONS = {
    "Organization",
    "LocalBusiness",
    "ProfessionalService",
    "Corporation",
    "NGO",
    "GovernmentOrganization",
    "EducationalOrganization",
    "CollegeOrUniversity",
    "School",
    "MedicalOrganization",
    "MedicalClinic",
    "Dentist",
    "Physician",
    "LegalService",
    "AccountingService",
    "FinancialService",
    "RealEstateAgent",
    "Store",
    "Restaurant",
    "Hotel",
    "Library",
    "TravelAgency",
}
_SCHEMA = re.compile(r"^https?://(?:www\.)?schema\.org/")
_WHATSAPP = re.compile(
    r"^https://(?:wa\.me|(?:api|web)\.whatsapp\.com)(?:[:/])", re.IGNORECASE
)
_CHAT_NAME = re.compile(r"\b(?:whats\s?app|ватсапп?|вацап)\b", re.IGNORECASE)
_INTERNATIONAL = re.compile(
    r"(?<![\w+])(?:\+|00)[1-9][0-9 ().\t\-\u00a0\u202f\u2010-\u2014]{2,38}[0-9](?!\w)"
)
_CHAT_SEPARATOR = re.compile(
    r"[\s.:,()\[\]/—–-]*(?:(?:номер|нөмірі|телефон|number|для связи|написать|позвонить|chat|call)\b[\s.():—–-]*)?",
    re.IGNORECASE,
)
_BLOCKS = {
    "p",
    "li",
    "dt",
    "dd",
    "td",
    "th",
    "div",
    "section",
    "aside",
    "address",
    "article",
    "footer",
    "header",
    "main",
    "body",
}
_NOT_CONTACT = {
    "head",
    "textarea",
    "iframe",
    "object",
    "script",
    "style",
    "blockquote",
    "q",
    "del",
}
_SHARE = re.compile(r"shar(?:e|ing)|поделиться|переслать|бөлісу", re.IGNORECASE)


def _whatsapp_destination(href, e164):
    if len(href) > 2048 or re.search(r"[\s\\\x00-\x1f\x7f]", href):
        return False
    try:
        url = urlsplit(href)
        # Sites publish both literal and percent-encoded international plus signs.
        query = re.sub(r"(^|&)phone=\+(?=[0-9])", r"\1phone=%2B", url.query)
        fields = parse_qsl(query, keep_blank_values=True, max_num_fields=12)
    except ValueError:
        return False
    host = url.netloc.lower().removesuffix(":443")
    params = dict(fields)
    if url.scheme != "https" or url.fragment or len(fields) != len(params):
        return False
    if host == "wa.me":
        return url.path in ("/" + e164[1:], "/" + e164[1:] + "/") and params.keys() <= {
            "text"
        }
    return (
        host in {"api.whatsapp.com", "web.whatsapp.com"}
        and url.path in {"/send", "/send/"}
        and params.keys() <= {"phone", "text", "type", "app_absent"}
        and params.get("phone") in {e164, e164[1:]}
        and params.get("type", "phone_number") == "phone_number"
    )


def _editorial(tag):
    return (
        tag.name not in _NOT_CONTACT
        and "ugc" not in tag.get("rel", ())
        and tag.get("itemprop") not in ("comment", "review")
        and not _SHARE.search(" ".join(tag.get("class", ())))
    )


def _contact_context(tag):
    return _editorial(tag) and all(_editorial(parent) for parent in tag.parents)


def _published_chats(page, e164):
    links = []
    for link in page.find_all("a", href=_WHATSAPP):
        if not _whatsapp_destination(link["href"], e164) or not _contact_context(link):
            continue
        label = " ".join(
            (
                link.get_text(" ", strip=True),
                link.get("title", ""),
                link.get("aria-label", ""),
            )
        ).strip()
        if not label and not link.select_one("img, svg, i[class], span[class]"):
            continue
        if _SHARE.search(label):
            continue
        links.append(link)
    return links


def _inline_text(record, e164, depth=0):
    """Preserve line breaks and never borrow a number from a nested block or card."""
    for child in record.children:
        if isinstance(child, Comment):
            continue
        if isinstance(child, NavigableString):
            yield str(child)
        elif (
            child.name in _BLOCKS | {"br", "table"}
            or not _editorial(child)
            or depth >= 16
            or child.has_attr("itemscope")
            or _is_card(child)
        ):
            yield "\n"
        elif child.name == "a" and child.get("href", "").lower().startswith("tel:"):
            label = child.get_text(" ", strip=True)
            target = _matches(child["href"], e164, None)
            if not re.search(r"\d", label):
                destination = child["href"][4:].strip()
                yield (
                    f" {label} {destination} "
                    if _INTERNATIONAL.fullmatch(destination)
                    else "\n"
                )
            elif not any(
                _matches(m[0], e164, None) != target
                for m in _INTERNATIONAL.finditer(label)
            ):
                yield f" {label} "
            else:
                yield "\n"
        else:
            yield from _inline_text(child, e164, depth + 1)


def _labelled_line(line, e164):
    if len(line) > 512 or _SHARE.search(line):
        return False
    numbers = list(_INTERNATIONAL.finditer(line))
    if len(numbers) != 1 or not _matches(numbers[0][0], e164, None):
        return False
    number = numbers[0]
    for label in _CHAT_NAME.finditer(line):
        between = (
            line[label.end() : number.start()]
            if label.end() <= number.start()
            else line[number.end() : label.start()]
        )
        if _CHAT_SEPARATOR.fullmatch(between):
            return True
    return False


def _channel_column(cell, e164):
    table = cell.find_parent("table")
    if table is None or table.select_one("table, [rowspan], [colspan]"):
        return
    rows = table.find_all("tr", limit=512)
    row = cell.find_parent("tr")
    if row is None or not rows:
        return
    columns = row.find_all(["td", "th"], recursive=False)
    if len(columns) == 2 and columns[0] is cell:
        candidates = [columns[1]]
    else:
        candidates = []
    if row is rows[0] and all(column.name == "th" for column in columns):
        index = next((i for i, column in enumerate(columns) if column is cell), None)
        if index is None:
            return
        for data_row in rows[1:]:
            if data_row.select_one("th:not([scope=row])"):
                break
            values = data_row.find_all(["td", "th"], recursive=False)
            if len(values) == len(columns):
                candidates.append(values[index])
    for field in candidates:
        value = " ".join(" ".join(_inline_text(field, e164)).split())
        numbers = list(_INTERNATIONAL.finditer(value))
        if len(numbers) == 1 and _matches(numbers[0][0], e164, None):
            yield field


def _labelled_chats(page, e164):
    seen = set()
    for word in page.find_all(string=_CHAT_NAME, limit=128):
        if isinstance(word, Comment) or not _contact_context(word.parent):
            continue
        record = word.find_parent(
            lambda tag: (
                tag.name in _BLOCKS or tag.has_attr("itemscope") or _is_card(tag)
            )
        )
        if record is None:
            record = (
                word.parent.parent if word.parent.parent is not None else word.parent
            )
        if id(record) in seen:
            continue
        seen.add(id(record))
        content = "".join(_inline_text(record, e164))
        if any(_labelled_line(line, e164) for line in content.splitlines()):
            yield record
        elif record.name in {"th", "td"} and _CHAT_NAME.fullmatch(
            content.strip(" \t\n\r:")
        ):
            yield from _channel_column(record, e164)


def _items(value):
    return value[:64] if isinstance(value, list) else [value]


def _text(value):
    if not isinstance(value, str) or len(value) > 180:
        return ""
    value = " ".join(value.split())
    return (
        value
        if value.isprintable()
        and not re.search(r"[<>]|https?://", value, re.IGNORECASE)
        else ""
    )


def _microdata(scope, chats, e164, depth=0):
    node = {"@type": str(scope.get("itemtype", "")).split()}
    if id(scope) in chats:
        node["telephone"] = [e164]
    for field in scope.select("[itemprop]", limit=128):
        if field.find_parent(attrs={"itemscope": True}) is not scope:
            continue
        if field.has_attr("itemscope"):
            if depth >= 4:
                continue
            value = _microdata(field, chats, e164, depth + 1)
        else:
            value = (
                field.get("content")
                or field.get("href")
                or field.get_text(" ", strip=True)
            )
        for prop in str(field["itemprop"]).split():
            node.setdefault(prop, []).append(value)
    for key, values in node.items():
        if key != "@type" and len(values) == 1:
            node[key] = values[0]
    return node


def _card_groups(page, chats, e164):
    for script in page.select('script[type="application/ld+json"]', limit=32):
        try:
            data = json.loads(script.string or "")
        except (ValueError, RecursionError):
            continue
        nodes = data.get("@graph", data) if isinstance(data, dict) else data
        yield [item for item in _items(nodes) if isinstance(item, dict)]
    for scope in page.select("[itemscope][itemtype]", limit=64):
        if scope.find_parent(attrs={"itemscope": True}) is None:
            yield [_microdata(scope, chats, e164)]


def _types(node):
    return {
        _SCHEMA.sub("", value)
        for value in _items(node.get("@type"))
        if isinstance(value, str)
    }


def _country(node):
    for address in _items(node.get("address")):
        if isinstance(address, dict):
            country = address.get("addressCountry")
            if isinstance(country, dict):
                country = country.get("identifier") or country.get("name")
            if isinstance(country, str) and country.upper() in pn.SUPPORTED_REGIONS:
                return country.upper()
    return None


def _matches(value, e164, country):
    if not isinstance(value, str) or len(value) > 80:
        return False
    value = re.sub(r"^tel:", "", value.strip(), flags=re.IGNORECASE)
    if not re.fullmatch(r"[+(0-9][0-9\s().\-\u2010-\u2014]*[0-9]", value):
        return False
    if value.startswith("00"):
        value = "+" + value[2:]
    try:
        found = pn.parse(value, country)
    except pn.NumberParseException:
        return False
    return pn.format_number(found, pn.PhoneNumberFormat.E164) == e164


def _references(value, by_id):
    for item in _items(value):
        if (
            isinstance(item, dict)
            and set(item) == {"@id"}
            and isinstance(item["@id"], str)
        ):
            item = by_id.get(item["@id"])
        if isinstance(item, dict):
            yield item


def _publishes_number(node, e164, country, chat_hrefs):
    if any(_matches(value, e164, country) for value in _items(node.get("telephone"))):
        return True
    return any(
        isinstance(value, str) and value in chat_hrefs
        for key in ("telephone", "url", "sameAs")
        for value in _items(node.get(key))
    )


def _labels(
    node, e164, by_id, seen, chat_hrefs, employer="", country=None, profile=False
):
    identity = id(node), employer, country, profile
    if identity in seen or len(seen) >= 256:
        return
    seen.add(identity)
    kind = _types(node)
    country = _country(node) or country
    name = _text(node.get("name"))
    if kind & {"WebPage", "ContactPage", "ProfilePage"}:
        for main in _references(node.get("mainEntity"), by_id):
            yield from _labels(
                main, e164, by_id, seen, chat_hrefs, profile="ProfilePage" in kind
            )
    elif kind & _ORGANIZATIONS:
        employer = name or _text(node.get("legalName"))
        if employer and _publishes_number(node, e164, country, chat_hrefs):
            yield employer
        for prop in ("employee", "contactPoint", "department"):
            for contact in _references(node.get(prop), by_id):
                yield from _labels(
                    contact, e164, by_id, seen, chat_hrefs, employer, country
                )
    elif "Person" in kind:
        role = _text(node.get("jobTitle"))
        employer = _text(node.get("worksFor")) or employer
        for org in _references(node.get("worksFor"), by_id):
            if not _types(org) or _types(org) & _ORGANIZATIONS:
                employer = _text(org.get("name")) or employer
                country = _country(org) or country
                break
        matches = _publishes_number(node, e164, country, chat_hrefs)
        if not name:
            name = " ".join(
                filter(
                    None,
                    (
                        _text(node.get(key))
                        for key in ("givenName", "additionalName", "familyName")
                    ),
                )
            )
        if (employer or (profile and role)) and name and matches:
            yield " — ".join(filter(None, (name, role, employer)))
    elif "ContactPoint" in kind and employer:
        role = _text(node.get("contactType")) or _text(node.get("jobTitle"))
        if role.casefold() in {"home", "private", "personal", "домашний", "личный"}:
            return
        if _publishes_number(node, e164, country, chat_hrefs):
            yield " — ".join(dict.fromkeys(filter(None, (employer, name, role))))


def _is_card(tag):
    return bool({"h-card", "vcard"}.intersection(tag.get("class", ())))


def _card_field(card, selector):
    for field in card.select(selector, limit=64):
        if field.find_parent(_is_card) is card:
            yield field


def _card_text(card, selector):
    field = next(_card_field(card, selector), None)
    return _text(field.get_text(" ", strip=True)) if field else ""


def _hcard_labels(page, e164, chats):
    for card in page.select(".h-card, .vcard", limit=64):
        name = _card_text(card, ".p-name, .fn")
        org = _card_text(card, ".p-org, .org")
        role = _card_text(card, ".p-job-title, .title, .p-role, .role")
        if not (org or role) or not (name or org):
            continue
        if id(card) in chats:
            yield " — ".join(dict.fromkeys(filter(None, (name, role, org))))
            continue
        country = _card_text(card, ".p-country-name, .country-name").upper()
        for phone in _card_field(card, ".u-tel, .p-tel, .tel"):
            intent = phone.select_one(".type, .p-type")
            if intent and intent.get_text(strip=True).casefold() in {
                "home",
                "personal",
                "private",
                "личный",
                "домашний",
            }:
                continue
            value = phone.select_one(".value")
            raw = phone.get("href") or (value or phone).get_text(" ", strip=True)
            if _matches(
                raw, e164, country if country in pn.SUPPORTED_REGIONS else None
            ):
                yield " — ".join(dict.fromkeys(filter(None, (name, role, org))))
                break


_COLUMNS = {
    "name": {
        "фио",
        "ф и о",
        "фио сотрудника",
        "фамилия имя отчество",
        "аты-жөні",
        "full name",
        "name",
        "employee name",
    },
    "role": {"должность", "лауазымы", "job title", "position", "role"},
    "work_phone": {
        "рабочий телефон",
        "служебный телефон",
        "рабочий номер",
        "жұмыс телефоны",
        "work phone",
        "office phone",
        "business phone",
        "рабочий whatsapp",
        "work whatsapp",
    },
    "phone": {
        "телефон",
        "номер телефона",
        "телефон нөмірі",
        "phone",
        "phone number",
        "telephone",
        "whatsapp",
    },
}


def _table_labels(page, e164, chat_links, chat_cells):
    for table in page.find_all("table", limit=32):
        if table.select_one(
            'table, [colspan]:not([colspan="1"]), [rowspan]:not([rowspan="1"])'
        ):
            continue
        rows = table.find_all("tr", limit=512)
        if not rows:
            continue
        headers = rows[0].find_all(["th", "td"], recursive=False)
        names = [
            " ".join(
                th.get_text(" ", strip=True)
                .casefold()
                .replace(".", "")
                .replace(",", " ")
                .split()
            )
            for th in headers
        ]
        indices = {}
        for key, aliases in _COLUMNS.items():
            positions = [i for i, name in enumerate(names) if name in aliases]
            if len(positions) == 1:
                indices[key] = positions[0]
        phone = indices.get("work_phone", indices.get("phone"))
        if (
            "name" not in indices
            or phone is None
            or ("role" not in indices and "work_phone" not in indices)
        ):
            continue
        for row in rows[1:]:
            if row.select_one("th:not([scope=row])"):
                break
            cells = row.find_all(["th", "td"], recursive=False)
            if len(cells) != len(headers):
                continue
            field = cells[phone]
            link = field.select_one('a[href^="tel:" i]')
            value = link["href"] if link else field.get_text(" ", strip=True)
            if (
                id(field) not in chat_cells
                and not _matches(value, e164, None)
                and not any(
                    id(link) in chat_links for link in field.find_all("a", href=True)
                )
            ):
                continue
            name = _text(cells[indices["name"]].get_text(" ", strip=True))
            role = (
                _text(cells[indices["role"]].get_text(" ", strip=True))
                if "role" in indices
                else ""
            )
            if name and (role or "work_phone" in indices):
                yield " — ".join((name, role or "рабочий телефон"))


def inspect_phone_page_details(
    html: str, e164: str
) -> tuple[bool, list[str], str | None]:
    """Return number presence, linked work labels and the WhatsApp evidence kind."""
    if (
        not html
        or len(html) > 1_200_000
        or not re.fullmatch(r"\+[1-9][0-9]{1,14}", e164)
    ):
        return False, [], None
    try:
        number = pn.parse(e164)
        country = pn.region_code_for_number(number)
    except pn.NumberParseException:
        return False, [], None
    page = BeautifulSoup(html, "html.parser")
    for tag in page.select(
        "template, noscript, [hidden], [inert], .hidden, .d-none, [aria-hidden=true i]"
    ):
        if tag.parent:
            tag.decompose()
    for tag in page.select("[style]"):
        if tag.parent and re.search(
            r"(?:display\s*:\s*none|visibility\s*:\s*hidden)\b",
            tag["style"],
            re.IGNORECASE,
        ):
            tag.decompose()
    possible = pn.is_possible_number(number)
    links = _published_chats(page, e164) if possible else []
    labelled = list(_labelled_chats(page, e164)) if possible else []
    chat_hrefs = {link["href"] for link in links}
    cards = set()
    cells = set()
    for record in [*links, *labelled]:
        for owner in (record, *record.parents):
            if owner.name in {"td", "th"}:
                cells.add(id(owner))
                break
            if owner.has_attr("itemscope") or _is_card(owner):
                cards.add(id(owner))
                break
            if owner.name == "table":
                break
    labels = []
    for nodes in _card_groups(page, cards, e164):
        by_id = {
            node["@id"]: node for node in nodes if isinstance(node.get("@id"), str)
        }
        seen = set()
        for node in nodes:
            labels.extend(_labels(node, e164, by_id, seen, chat_hrefs))
    labels.extend(_hcard_labels(page, e164, cards))
    labels.extend(_table_labels(page, e164, {id(link) for link in links}, cells))
    if labels or links or labelled:
        channel = "link" if links else "label" if labelled else None
        return True, list(dict.fromkeys(labels))[:8], channel
    for tag in page.select("script, style, head"):
        if tag.parent:
            tag.decompose()
    for link in page.select('a[href^="tel:" i]'):
        if _matches(link["href"], e164, country):
            return True, [], None
    visible = page.get_text("\n", strip=True)
    matches = pn.PhoneNumberMatcher(visible, country, max_tries=128)
    return (
        any(
            not m.number.extension
            and pn.format_number(m.number, pn.PhoneNumberFormat.E164) == e164
            for m in matches
        ),
        [],
        None,
    )


def inspect_phone_page(html: str, e164: str) -> tuple[bool, list[str]]:
    match, labels, _ = inspect_phone_page_details(html, e164)
    return match, labels
