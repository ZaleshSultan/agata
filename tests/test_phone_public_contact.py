import json

import pytest

from osint.phone_public_contact import inspect_phone_page, inspect_phone_page_details

NUMBER = "+12025550142"
OTHER = "+12025550143"


def schema(*nodes):
    data = {"@context": "https://schema.org", "@graph": nodes}
    return '<script type="application/ld+json">' + json.dumps(data) + "</script>"


def test_org_graph_matches_exact_work_cards_and_ignores_other_employees():
    page = schema(
        {
            "@type": "LocalBusiness",
            "name": "Пример",
            "address": {"addressCountry": "US"},
            "employee": [{"@id": "#a"}, {"@id": "#b"}],
            "contactPoint": {"@id": "#office"},
        },
        {
            "@id": "#a",
            "@type": "Person",
            "name": "Анна Петрова",
            "jobTitle": "Секретарь",
            "telephone": "(202) 555-0142",
        },
        {"@id": "#b", "@type": "Person", "name": "Ирина", "telephone": OTHER},
        {
            "@id": "#office",
            "@type": "ContactPoint",
            "contactType": "Приёмная",
            "telephone": NUMBER,
        },
        {"@type": "Person", "name": "Сосед", "telephone": NUMBER},
    )
    assert inspect_phone_page(page, NUMBER) == (
        True,
        ["Анна Петрова — Секретарь — Пример", "Пример — Приёмная"],
    )


def test_explicit_role_on_profile_page_but_not_unrelated_person():
    person = {
        "@type": "Person",
        "@id": "#employee",
        "name": "Jane Example",
        "jobTitle": "Editor",
        "telephone": NUMBER,
    }
    assert inspect_phone_page(schema(person), NUMBER) == (False, [])
    page = schema(person, {"@type": "ProfilePage", "mainEntity": {"@id": "#employee"}})
    assert inspect_phone_page(page, NUMBER) == (True, ["Jane Example — Editor"])


def test_org_phone_is_not_inherited_by_an_employee_with_no_number():
    page = schema(
        {
            "@type": "Organization",
            "name": "ACME",
            "telephone": NUMBER,
            "employee": {"@type": "Person", "name": "Illustrative Name"},
        }
    )
    assert inspect_phone_page(page, NUMBER) == (True, ["ACME"])


def test_matched_number_in_microdata_points_to_its_own_contact_card():
    page = f"""<div itemscope itemtype="https://schema.org/Organization">
        <span itemprop="name">Example College</span>
        <div itemprop="employee" itemscope itemtype="https://schema.org/Person">
          <b itemprop="name">Jane Doe</b><i itemprop="jobTitle">Admissions adviser</i>
          <a itemprop="telephone" href="tel:{NUMBER}">Call</a>
        </div><div itemprop="employee" itemscope itemtype="https://schema.org/Person">
          <b itemprop="name">John Doe</b><meta itemprop="telephone" content="{OTHER}"></div></div>"""
    assert inspect_phone_page(page, NUMBER) == (
        True,
        ["Jane Doe — Admissions adviser — Example College"],
    )


def test_hcard_plain_or_repeated_work_contact():
    card = f"""<div class="h-card"><span class="p-name">J. Smith</span><i class="p-org">Example College</i>
                        <a class="u-tel" href="tel:{NUMBER}">Call</a></div>"""
    assert inspect_phone_page(card * 2, NUMBER) == (
        True,
        ["J. Smith — Example College"],
    )


def test_nested_vcard_and_plain_title_do_not_claim_other_people():
    page = f"""<title>Another Company</title><div class="vcard"><b class="fn">J. Smith</b>
        <b class="title">Manager</b><div class="vcard"><span class="fn">Other</span>
        <a class="tel" href="tel:{NUMBER}">Call</a></div></div>"""
    assert inspect_phone_page(page, NUMBER) == (True, [])


@pytest.mark.parametrize(
    "page",
    [
        "<p>Справочная: +1 (202) 555-0142.</p>",
        '<a href="tel:+1-202-555-0142">Позвонить</a>',
        '<div class="vcard"><b class="fn">Частное лицо</b><span class="tel">+1 202 555 0142</span></div>',
    ],
)
def test_number_only_has_no_attributed_name(page):
    assert inspect_phone_page(page, NUMBER) == (True, [])


@pytest.mark.parametrize(
    "page",
    [
        '<div hidden><a href="tel:+12025550142">Call</a></div>',
        '<div style="display: none"><span>+1 202 555 0142</span></div>',
        '<script>let number="+12025550142";</script><p>Call us</p>',
        "<p>Артикул: 12025550142123</p>",
        schema({"@type": "Organization", "name": "Пример", "telephone": OTHER}),
        schema(
            {
                "@type": "Organization",
                "name": "Пример",
                "@id": "#a",
                "department": {"@id": "#a"},
            }
        ),
    ],
)
def test_missing_or_hidden_number_is_not_confirmed(page):
    assert inspect_phone_page(page, NUMBER) == (False, [])


def test_staff_table_uses_labeled_cells_from_same_row():
    page = f"""<table><tr><th>Рабочий телефон</th><th>Ф.И.О.</th><th>Должность</th></tr>
        <tr><td>{OTHER}</td><td>Ирина Примерова</td><td>Редактор</td></tr>
        <tr><td><a href="tel:{NUMBER}">Позвонить</a></td><td>Антон Примеров</td>
        <td>Координатор</td></tr></table>"""
    assert inspect_phone_page(page, NUMBER) == (True, ["Антон Примеров — Координатор"])


def test_office_phone_header_is_explicit_work_context():
    page = f"<table><tr><th>Employee name</th><th>Office phone</th></tr><tr><td>A. Example</td><td>{NUMBER}</td></tr></table>"
    assert inspect_phone_page(page, NUMBER) == (True, ["A. Example — рабочий телефон"])


@pytest.mark.parametrize(
    ("phone_header", "role_header", "role", "span"),
    [
        ("Phone", "Note", "manager", ""),
        ("Phone", "Job title", "", ""),
        ("Personal phone", "Job title", "manager", ""),
        ("Office phone", "Job title", "manager", ' rowspan="2"'),
        ("Office phone", "Job title", "manager", ' colspan="2"'),
    ],
)
def test_private_or_ambiguous_table_does_not_attribute_a_name(
    phone_header, role_header, role, span
):
    page = f"""<table><tr><th>Full name</th><th>{phone_header}</th><th>{role_header}</th></tr>
        <tr><td{span}>A. Example</td><td>{NUMBER}</td><td>{role}</td></tr></table>"""
    assert inspect_phone_page(page, NUMBER) == (True, [])


@pytest.mark.parametrize(
    "href",
    [
        "https://wa.me/12025550142",
        "https://WA.ME:443/12025550142/?text=Hello",
        "https://api.whatsapp.com/send?phone=12025550142",
        "https://web.whatsapp.com/send/?text=Hello&phone=%2B12025550142",
        "https://api.whatsapp.com/send?phone=+12025550142&type=phone_number&app_absent=0",
    ],
)
def test_exact_visible_click_to_chat_is_publication_without_name(href):
    page = f'<a aria-label="WhatsApp" href="{href}"><svg></svg></a>'
    assert inspect_phone_page_details(page, NUMBER) == (True, [], "link")
    assert inspect_phone_page(page, NUMBER) == (True, [])


@pytest.mark.parametrize(
    "href",
    [
        "https://wa.me/12025550143",
        "https://wa.me/120255501420",
        "https://wa.me/12025550142/other",
        "https://wa.me/message/12025550142",
        "https://wa.me.evil.example/12025550142",
        "http://wa.me/12025550142",
        "https://example.test/share?dest=https://wa.me/12025550142",
        "https://api.whatsapp.com:444/send?phone=12025550142",
        "https://wa.me@elsewhere.test/12025550142",
        "https://api.whatsapp.com/send?text=12025550142",
        "https://web.whatsapp.com/send?phone=12025550143&phone=12025550142",
        "https://api.whatsapp.com/redirect?phone=12025550142",
        "https://wa.me/12025550142?redirect=https://example.test",
    ],
)
def test_other_targets_hosts_and_forwarding_routes_do_not_count(href):
    assert inspect_phone_page_details(f'<a href="{href}">Contact</a>', NUMBER) == (
        False,
        [],
        None,
    )


@pytest.mark.parametrize(
    "markup",
    [
        '<div hidden><a href="https://wa.me/12025550142">WhatsApp</a></div>',
        '<div aria-hidden="true"><a href="https://wa.me/12025550142">WhatsApp</a></div>',
        '<template><a href="https://wa.me/12025550142">WhatsApp</a></template>',
        '<blockquote><a href="https://wa.me/12025550142">WhatsApp</a></blockquote>',
        '<div itemprop="review"><a href="https://wa.me/12025550142">WhatsApp</a></div>',
        '<a rel="ugc" href="https://wa.me/12025550142">WhatsApp</a>',
        '<div class="share-buttons"><a href="https://wa.me/12025550142">WhatsApp</a></div>',
        '<a href="https://wa.me/12025550142">Поделиться в WhatsApp</a>',
        '<a href="https://wa.me/12025550142"></a>',
        schema(
            {
                "@type": "Organization",
                "name": "Example",
                "sameAs": "https://wa.me/12025550142",
            }
        ),
    ],
)
def test_hidden_or_share_controls_are_not_business_chat_links(markup):
    assert inspect_phone_page_details(markup, NUMBER) == (False, [], None)


def test_visible_chat_can_be_verified_against_explicit_structured_work_contact():
    page = schema(
        {
            "@type": "Organization",
            "name": "Example",
            "contactPoint": {
                "@type": "ContactPoint",
                "contactType": "Support",
                "url": "https://wa.me/12025550142",
            },
        }
    )
    assert inspect_phone_page_details(page, NUMBER) == (False, [], None)
    page += '<a href="https://wa.me/12025550142">Contact Support</a>'
    assert inspect_phone_page_details(page, NUMBER) == (
        True,
        ["Example — Support"],
        "link",
    )


def test_visible_chat_belongs_to_one_card_and_not_neighbouring_staff_or_footer():
    first = '<div class="h-card"><b class="p-name">A. Example</b><b class="p-job-title">Author</b></div>'
    second = '<div class="h-card"><b class="p-name">B. Example</b><b class="p-job-title">Editor</b>'
    link = '<a href="https://web.whatsapp.com/send?phone=12025550142">Chat</a>'
    assert inspect_phone_page_details(first + second + link + "</div>", NUMBER) == (
        True,
        ["B. Example — Editor"],
        "link",
    )
    assert inspect_phone_page_details(first + second + "</div>" + link, NUMBER) == (
        True,
        [],
        "link",
    )


def test_a_staff_table_can_identify_a_specific_work_chat():
    page = """<table><tr><th>Name</th><th>Job title</th><th>WhatsApp</th></tr>
        <tr><td>A. Example</td><td>Assistant</td><td><a href="https://wa.me/12025550143">Chat</a></td></tr>
        <tr><td>B. Example</td><td>Teacher</td><td><a href="https://wa.me/12025550142">Chat</a></td></tr></table>"""
    assert inspect_phone_page_details(page, NUMBER) == (
        True,
        ["B. Example — Teacher"],
        "link",
    )


def test_published_telephone_alone_does_not_imply_whatsapp_publication():
    assert inspect_phone_page_details(f'<a href="tel:{NUMBER}">Call</a>', NUMBER) == (
        True,
        [],
        None,
    )


@pytest.mark.parametrize(
    "markup",
    [
        f'<div class="rich-text">8 (XXXX) XXX-XXX\n<br/>Whatsapp: {NUMBER}\n</div>',
        "<p><b>WHATSAPP</b>: <span>+1 202-555-0142</span></p>",
        '<li><a href="tel:+12025550142">WhatsApp</a></li>',
        '<p><strong>WhatsApp</strong> <a href="tel:+12025550142">Написать</a></p>',
        "<p>+1 202 555 0142 (WhatsApp)</p>",
        f"<table><tr><th>WhatsApp</th><td>{NUMBER}</td></tr></table>",
    ],
)
def test_visible_channel_label_binds_one_number_in_one_record(markup):
    assert inspect_phone_page_details(markup, NUMBER) == (True, [], "label")


@pytest.mark.parametrize(
    "markup",
    [
        f"<div>WhatsApp: {OTHER}<br>Phone: {NUMBER}</div>",
        f"<p>WhatsApp</p><p>{NUMBER}</p>",
        f"<p>WhatsApp: {OTHER} / {NUMBER}</p>",
        f"<p>WhatsApp {OTHER}, {NUMBER}</p>",
        f"<p>WhatsApp instructions. Reception phone: {NUMBER}</p>",
        f"<p>Поделиться в WhatsApp: {NUMBER}</p>",
        f"<p>Phone: {NUMBER}</p><script>WhatsApp: {NUMBER}</script>",
        f"<p>Phone: {NUMBER}</p><blockquote>WhatsApp: {NUMBER}</blockquote>",
        f'<p>WhatsApp: <a rel="ugc" href="tel:{NUMBER}">{NUMBER}</a></p>',
        f"<table><tr><th>WhatsApp</th><td>{OTHER}</td></tr><tr><th>Office</th><td>{NUMBER}</td></tr></table>",
    ],
)
def test_adjacent_line_different_number_or_non_editorial_label_is_not_a_chat(markup):
    _, labels, evidence_type = inspect_phone_page_details(markup, NUMBER)
    assert labels == [] and evidence_type is None


def test_table_channel_column_is_specific_to_one_employee_and_number():
    page = f"""<table><tr><th>Name</th><th>Job title</th><th>WhatsApp</th></tr>
       <tr><td>A. Example</td><td>Assistant</td><td>{OTHER}</td></tr>
       <tr><td>B. Example</td><td>Editor</td><td>{NUMBER}</td></tr></table>"""
    assert inspect_phone_page_details(page, NUMBER) == (
        True,
        ["B. Example — Editor"],
        "label",
    )


def test_visible_link_takes_precedence_over_a_channel_label():
    page = (
        f'<p>WhatsApp: {NUMBER}</p><a href="https://wa.me/{NUMBER[1:]}">Message us</a>'
    )
    assert inspect_phone_page_details(page, NUMBER) == (True, [], "link")
