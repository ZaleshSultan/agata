"""Compare explicit public profile records and render a standalone evidence graph."""

import re
from collections import Counter, defaultdict
from functools import cache
from html import escape
from ipaddress import ip_address
from unicodedata import normalize
from urllib.parse import parse_qsl, urlsplit

from .profile_catalog import profile_key
from .profile_sources import normalize_profile_url

_TITLES = {
    "reciprocal_link": "Взаимные ссылки",
    "direct_link": "Прямая ссылка",
    "indirect": "Косвенные признаки",
    "handle_only": "Только совпадение ника",
    "no_evidence": "Связь не найдена",
    "unavailable": "Недостаточно данных",
    "not_found": "Страница не найдена",
}
_RANK = {name: i for i, name in enumerate(_TITLES)}
_STATUS = {
    "ok": "Страница прочитана",
    "not_found": "Страница не найдена",
    "unavailable": "Страница недоступна",
}
_GENERIC_PROJECTS = {
    "profile",
    "github",
    "readme",
    "website",
    "docs",
    "team",
    "blog",
    "main",
    "project",
    "demo",
    "test",
}
_CONTROLS = re.compile(r"[\x00-\x1f\x7f\u202a-\u202e\u2066-\u2069]")
_SCAN_STATES = {
    "possible": "Возможный профиль",
    "not_found": "Профиль не найден",
    "unavailable": "Источник недоступен",
    "invalid": "Ник не подходит площадке",
    "not_checked": "Проверка не началась",
}


def _text(value, limit=200):
    return (
        " ".join(_CONTROLS.sub(" ", value).split())[:limit]
        if isinstance(value, str)
        else ""
    )


def _words(value):
    return normalize("NFKC", _text(value, 4000)).casefold()


def _strings(values, limit=200):
    if not isinstance(values, (tuple, list)):
        return []
    return list(dict.fromkeys(text for item in values if (text := _text(item, limit))))


def _public_url(raw):
    """Accept clickable web URLs without credentials, local addresses or controls."""
    if (
        not isinstance(raw, str)
        or len(raw) > 2048
        or re.search(r'[\s\\<>"\x00-\x1f\x7f]', raw)
        or _CONTROLS.search(raw)
    ):
        return ""
    try:
        p = urlsplit(raw)
        host = (p.hostname or "").rstrip(".").encode("idna").decode("ascii").lower()
        if (
            p.scheme not in ("https", "http")
            or p.username is not None
            or p.password is not None
        ):
            return ""
        if p.port not in (None, 443 if p.scheme == "https" else 80):
            return ""
        if any(
            re.search(
                r"password|secret|credential|session|signature|(?:access[_-]?)?token|api[_-]?key",
                key,
                re.IGNORECASE,
            )
            for key, _ in parse_qsl(p.query, max_num_fields=40)
        ):
            return ""
        if not re.fullmatch(r"[a-z0-9-]+(?:\.[a-z0-9-]+)+", host) or host.endswith(
            (".local", ".localhost", ".internal", ".lan", ".onion")
        ):
            return ""
        try:
            ip = ip_address(host)
        except ValueError:
            # Browsers also interpret dotted numeric/octal/hex forms as IPs.
            if not re.search(r"[a-z]", host.rsplit(".", 1)[-1]) or re.fullmatch(
                r"(?:0x[\da-f]+|\d+)(?:\.(?:0x[\da-f]+|\d+))*", host
            ):
                return ""
        else:
            if not ip.is_global or ip.is_multicast or ip.is_reserved:
                return ""
    except (ValueError, UnicodeError):
        return ""
    return raw


def _url_key(url):
    if not url:
        return ""
    try:
        canonical = normalize_profile_url(url)
    except ValueError:
        return url
    return profile_key(canonical)


def _record(raw):
    raw = raw if isinstance(raw, dict) else {}
    url = _public_url(raw.get("url"))
    status = raw.get("status")
    status = (
        status
        if url and isinstance(status, str) and status in _STATUS
        else "unavailable"
    )
    links, origins, sources = [], {}, {}
    declared = raw.get("link_sources") or {}
    evidence_urls = raw.get("link_evidence_urls") or {}
    for value in (
        raw.get("links", []) if isinstance(raw.get("links"), (list, tuple)) else ()
    ):
        checked = _public_url(value)
        if not checked or checked in origins:
            continue
        origin = declared.get(value) if isinstance(declared, dict) else None
        origins[checked] = (
            origin
            if isinstance(origin, str)
            and origin in {"profile", "bio", "rel_me", "readme"}
            else "profile"
        )
        citation = evidence_urls.get(value) if isinstance(evidence_urls, dict) else None
        sources[checked] = _public_url(citation) or url
        links.append(checked)
    mentions = []
    for item in (
        raw.get("profile_mentions", [])
        if isinstance(raw.get("profile_mentions"), list)
        else ()
    ):
        if not isinstance(item, dict) or item.get("kind") not in (
            "config_example",
            "readme_mention",
        ):
            continue
        target, page = _public_url(item.get("url")), _public_url(item.get("source_url"))
        if target and page:
            mentions.append({"url": target, "source_url": page, "kind": item["kind"]})
    return {
        "url": url,
        "status": status,
        "platform": _text(raw.get("platform"), 60) or "Профиль",
        "handle": _text(raw.get("handle")),
        "name": _text(raw.get("name")),
        "bio": _text(raw.get("bio"), 4000),
        "links": links,
        "link_sources": origins,
        "link_evidence_urls": sources,
        "aliases": _strings(raw.get("aliases")),
        "declared_names": _strings(raw.get("declared_names")),
        "projects": _strings(raw.get("projects")),
        "profile_mentions": mentions,
        "limitations": _strings(raw.get("limitations"), 300),
    }


def _label(p):
    handle = p.get("handle", "")
    return p["platform"] + (" · @" + handle.lstrip("@") if handle else "")


def _evidence(kind, text, *urls):
    return {
        "kind": kind,
        "text": text,
        "urls": list(dict.fromkeys(u for u in urls if u)),
    }


def _handles(profile):
    return {
        _words(x).lstrip("@") for x in [profile["handle"], *profile["aliases"]] if x
    }


def _names(profile):
    handles = _handles(profile)
    return [
        name
        for name in dict.fromkeys([profile["name"], *profile["declared_names"]])
        if name and _words(name).lstrip("@") not in handles
    ]


def _name_match(a, b):
    for left in _names(a):
        for right in _names(b):
            if _words(left) == _words(right):
                return "name", f"Совпадает публичное имя «{left}»."
    for left in _names(a):
        tokens = _words(left).split()
        if (
            len(tokens) == 2
            and tokens[0] != tokens[1]
            and all(len(t) > 1 and t.isalpha() for t in tokens)
        ):
            for right in _names(b):
                if _words(right).split() == tokens[::-1]:
                    return (
                        "name_order",
                        f"Имя записано в разном порядке — «{left}» и «{right}».",
                    )
    return None


def _shared_links(a, b, reference_links, url_key):
    for other in b["links"]:
        key = url_key(other)
        if key not in reference_links or key in {url_key(a["url"]), url_key(b["url"])}:
            continue
        # A generic service front page provides no account-specific evidence.
        p = urlsplit(key)
        if (
            p.path in {"", "/"}
            and p.hostname
            and p.hostname.removeprefix("www.")
            in {
                "github.com",
                "instagram.com",
                "tiktok.com",
                "google.com",
                "youtube.com",
                "pinterest.com",
                "x.com",
                "twitch.tv",
                "linkedin.com",
                "facebook.com",
                "steamcommunity.com",
                "t.me",
            }
        ):
            continue
        for url in reference_links[key]:
            yield _evidence(
                "shared_link",
                "Оба профиля ссылаются на один адрес.",
                a["link_evidence_urls"][url],
                b["link_evidence_urls"][other],
                url,
            )


def _shared_projects(a, b):
    other = {_words(x) for x in b["projects"]}
    bio = _words(b["bio"])
    return [
        project
        for project in a["projects"]
        if len(key := _words(project)) >= 4
        and key not in _GENERIC_PROJECTS
        and (
            key in other
            or re.search(r"(?<![\w-])" + re.escape(key) + r"(?![\w-])", bio)
        )
    ]


def _comparison(reference, candidate, edges, reference_links, url_key):
    evidence, notes = [], []
    direct = set()
    for edge in edges:
        forward = edge["source"] == reference["url"]
        if edge["kind"] == "config_example":
            text = "В примере настройки проекта исходного профиля указан этот идентификатор."
            kind = "config_example"
        elif edge["kind"] == "readme_mention":
            text = "В README проекта исходного профиля упомянута эта страница."
            kind = "citation"
        elif edge["kind"] == "readme":
            text = (
                "README исходного профиля ссылается на кандидата."
                if forward
                else "README кандидата ссылается на исходный профиль."
            )
            kind = "citation"
        else:
            direct.add(forward)
            text = (
                "Исходный профиль ссылается на кандидата."
                if forward
                else "Кандидат ссылается на исходный профиль."
            )
            kind = "profile_link"
        evidence.append(_evidence(kind, text, edge["url"], edge["target"]))
    both_read = reference["status"] == candidate["status"] == "ok"
    if both_read:
        names = _name_match(reference, candidate)
        if names:
            evidence.append(_evidence(*names, reference["url"], candidate["url"]))
        elif _names(reference) and _names(candidate):
            notes.append("Публичные имена различаются.")
        evidence.extend(_shared_links(reference, candidate, reference_links, url_key))
        projects = _shared_projects(reference, candidate)
        if projects:
            evidence.append(
                _evidence(
                    "project",
                    "Упомянуты проекты исходного профиля — "
                    + ", ".join(projects)
                    + ".",
                    reference["url"],
                    candidate["url"],
                )
            )
        handles = sorted(_handles(reference) & _handles(candidate))
        if handles:
            evidence.append(
                _evidence(
                    "handle",
                    "Совпадает ник @" + ", @".join(handles) + ".",
                    reference["url"],
                    candidate["url"],
                )
            )
        if not any(
            (
                candidate["name"],
                candidate["bio"],
                candidate["links"],
                candidate["declared_names"],
            )
        ):
            notes.append("Помимо ника профиль не предоставил полей для сравнения.")
    else:
        if reference["status"] != "ok":
            notes.append("Исходный профиль недоступен для сравнения полей.")
        if candidate["status"] != "ok":
            notes.append(_STATUS[candidate["status"]] + ".")
    if direct:
        tier = "reciprocal_link" if len(direct) == 2 else "direct_link"
    elif any(item["kind"] != "handle" for item in evidence):
        tier = "indirect"
    elif evidence:
        tier = "handle_only"
    elif candidate["status"] == "not_found":
        tier = "not_found"
    elif not both_read:
        tier = "unavailable"
    else:
        tier = "no_evidence"
    return {
        "profile": candidate,
        "tier": tier,
        "evidence": evidence,
        "notes": list(dict.fromkeys(notes + candidate["limitations"])),
    }


def _peer_context(reference, results, edges):
    """One published hop to an independently supported peer. Never promote ownership."""
    anchors = {}
    anchor_sources = {}
    for row in results:
        profile = row["profile"]
        if row["tier"] in ("reciprocal_link", "direct_link"):
            anchors[profile["url"]] = (
                "есть отдельная прямая ссылка между этой страницей и исходным профилем"
            )
            anchor_sources[profile["url"]] = [
                url
                for item in row["evidence"]
                if item["kind"] == "profile_link"
                for url in item["urls"]
            ]
        elif any(item["kind"] in ("name", "name_order") for item in row["evidence"]):
            ref_names = {_words(name) for name in _names(reference)}
            if any(
                len(tokens := _words(name).split()) >= 2
                and (
                    " ".join(tokens) in ref_names
                    or (len(tokens) == 2 and " ".join(tokens[::-1]) in ref_names)
                )
                for name in _names(profile)
            ):
                anchors[profile["url"]] = (
                    "полное публичное имя на этой странице совпадает с исходным"
                )
                anchor_sources[profile["url"]] = [
                    url
                    for item in row["evidence"]
                    if item["kind"] in {"name", "name_order"}
                    for url in item["urls"]
                ]
    by_url = {r["profile"]["url"]: r for r in results if r["profile"]["url"]}
    for edge in edges:
        source, target = edge["source"], edge["target"]
        if (
            edge["kind"] not in ("profile", "bio", "rel_me")
            or source not in by_url
            or target not in by_url
        ):
            continue
        for current, peer in ((source, target), (target, source)):
            if peer not in anchors or by_url[current]["profile"]["status"] != "ok":
                continue
            row = by_url[current]
            text = f"{_label(by_url[source]['profile'])} ссылается на {_label(by_url[target]['profile'])}. Для {_label(by_url[peer]['profile'])} {anchors[peer]}."
            row["evidence"].append(
                _evidence(
                    "one_hop",
                    text,
                    edge["url"],
                    target,
                    reference["url"],
                    *anchor_sources[peer],
                )
            )
            if row["tier"] in ("handle_only", "no_evidence"):
                row["tier"] = "indirect"
                row["evidence"].sort(key=lambda item: item["kind"] == "handle")


def compare_profiles(reference: dict, candidates: list[dict]) -> dict:
    """Rank observed links and contextual signals. Do not propagate ownership."""
    ref = _record(reference)
    url_key = cache(_url_key)
    ref_key = url_key(ref["url"])
    unique, snapshots = {}, [ref]
    for number, item in enumerate(candidates):
        profile = _record(item)
        key = url_key(profile["url"]) or f"missing-{number}"
        if key == ref_key:
            continue
        snapshots.append(profile)
        if key not in unique or (
            unique[key]["status"] != "ok" and profile["status"] == "ok"
        ):
            unique[key] = profile
    by_key = {**unique, ref_key: ref}
    edges, seen = [], set()
    with_reference = defaultdict(list)

    def add_edge(source, target, kind, citation):
        key = (source, target, kind, citation)
        if source == target or key in seen:
            return
        seen.add(key)
        edge = {"source": source, "target": target, "kind": kind, "url": citation}
        edges.append(edge)
        if source == ref["url"]:
            with_reference[target].append(edge)
        elif target == ref["url"]:
            with_reference[source].append(edge)

    # Resolve each published link once, rather than testing every pair of accounts.
    # Distinct README line references remain separate pieces of evidence.
    for source in snapshots:
        if source["status"] != "ok" or not source["url"]:
            continue
        origin = by_key[url_key(source["url"])]["url"]
        for link in source["links"]:
            target = by_key.get(url_key(link))
            if target:
                add_edge(
                    origin,
                    target["url"],
                    source["link_sources"][link],
                    source["link_evidence_urls"][link],
                )
    for mention in ref["profile_mentions"]:
        target = unique.get(url_key(mention["url"]))
        if target and ref["url"]:
            add_edge(ref["url"], target["url"], mention["kind"], mention["source_url"])
    reference_links = defaultdict(list)
    for link in ref["links"]:
        reference_links[url_key(link)].append(link)
    results = [
        _comparison(ref, p, with_reference[p["url"]], reference_links, url_key)
        for p in unique.values()
    ]
    _peer_context(ref, results, edges)
    # Independent signals precede one-hop context and bare aliases within a tier.
    priority = {
        "citation": 0,
        "config_example": 0,
        "name": 1,
        "name_order": 2,
        "shared_link": 3,
        "project": 4,
        "one_hop": 5,
        "handle": 6,
    }
    results.sort(
        key=lambda row: (
            _RANK[row["tier"]],
            min((priority.get(e["kind"], 0) for e in row["evidence"]), default=7),
        )
    )
    return {
        "reference": ref,
        "candidates": results,
        "edges": edges,
        "counts": dict(Counter(row["tier"] for row in results)),
    }


def _summary(comparison):
    rows = comparison["candidates"]
    evidence = sum(
        r["tier"] in ("reciprocal_link", "direct_link", "indirect") for r in rows
    )
    unavailable = sum(r["profile"]["status"] == "unavailable" for r in rows)
    return f"Всего кандидатов — {len(rows)}. С признаками связи — {evidence}. Недоступных страниц — {unavailable}."


def format_profile_comparison(comparison: dict) -> str:
    ref = comparison["reference"]
    lines = [
        "Сравнение с " + _label(ref),
        ref["url"],
        _summary(comparison),
        "",
        "Прямая ссылка подтверждает публичную связь страниц. Общий владелец требует отдельного подтверждения.",
    ]
    if ref["status"] == "ok" and ref["name"]:
        lines.insert(2, "Публичное имя исходного профиля — " + ref["name"] + ".")
    bulk = len(comparison["candidates"]) > 24
    if bulk:
        rows = [
            r
            for r in comparison["candidates"]
            if r["tier"] in {"reciprocal_link", "direct_link", "indirect"}
        ][:10]
        lines.append("Все кандидаты и источники приведены в HTML-отчёте.")
    else:
        rows = comparison["candidates"]
    for row in rows:
        p = row["profile"]
        lines.extend(["", _label(p) + " — " + _TITLES[row["tier"]], p["url"]])
        for item in row["evidence"][:2] if bulk else row["evidence"]:
            lines.append(item["text"])
            lines.extend(u for u in item["urls"] if u not in {p["url"], ref["url"]})
        if row["tier"] == "handle_only":
            lines.append("Одного ника недостаточно для вывода о владельце.")
        lines.extend(row["notes"])
    if not comparison["candidates"]:
        lines.append("Других профилей для сравнения нет.")
    for run in comparison.get("scan_coverage", []):
        if isinstance(run, dict) and isinstance(run.get("rows"), list):
            counts = Counter(
                r["status"]
                for r in run["rows"]
                if isinstance(r, dict) and isinstance(r.get("status"), str)
            )
            lines.append(
                f"Sherlock · @{_text(run.get('handle'), 64)}: записей {len(run['rows'])}, возможных профилей {counts['possible']}."
            )
    notes = _strings(comparison.get("run_notes"), 2000)
    if notes:
        lines.extend(["", *notes])
    return "\n".join(lines)


def _anchor(url, text):
    href = _public_url(url)
    label = escape(text)
    return (
        f'<a href="{escape(href, quote=True)}" rel="noreferrer noopener">{label}</a>'
        if href
        else label
    )


def _public_fields_html(profile):
    if profile["status"] != "ok":
        return ""
    fields = [
        ("Публичное имя", profile["name"]),
        ("Биография", profile["bio"]),
        ("Другие подписи", ", ".join(profile["declared_names"])),
        ("Другие ники", ", ".join(profile["aliases"])),
        ("Проекты", ", ".join(profile["projects"])),
    ]
    items = [
        f"<dt>{label}</dt><dd>{escape(value)}</dd>" for label, value in fields if value
    ]
    if profile["links"]:
        links = []
        for url in profile["links"]:
            citation = profile["link_evidence_urls"][url]
            link = _anchor(url, url)
            if citation != profile["url"]:
                link += " · " + _anchor(citation, "Источник")
            links.append("<li>" + link + "</li>")
        items.append(
            "<dt>Опубликованные ссылки</dt><dd><ul>" + "".join(links) + "</ul></dd>"
        )
    return (
        '<details class="fields"><summary>Прочитанные поля профиля</summary><dl>'
        + "".join(items)
        + "</dl></details>"
        if items
        else ""
    )


def _coverage_html(comparison):
    runs = comparison.get("scan_coverage") or []
    if not runs:
        return ""
    out = [
        (
            '<section class="coverage" id="sherlock-coverage"><h2>Проверки Sherlock</h2><p class="claim">Статус поиска относится к нику на одной площадке. '
            "Отдельная проверка полей профиля и источников показана в колонке «Сравнение».</p>"
        )
    ]
    key = cache(_url_key)
    reference_key = key(comparison["reference"]["url"])
    candidate_index = {
        key(item["profile"]["url"]): (i, item)
        for i, item in enumerate(comparison["candidates"], 1)
        if item["profile"]["url"]
    }
    for run in runs:
        if not isinstance(run, dict) or not isinstance(run.get("rows"), list):
            continue
        rows = [row for row in run["rows"] if isinstance(row, dict)]
        counts = Counter(
            row["status"] for row in rows if isinstance(row.get("status"), str)
        )
        handle = _text(run.get("handle"), 64)
        out.append(
            f'<details class="scan"><summary>@{escape(handle)} · записей {len(rows)}, возможных профилей {counts["possible"]}</summary>'
        )
        out.append(
            '<p class="counts">'
            + " · ".join(
                escape(label) + " — " + str(counts[status])
                for status, label in _SCAN_STATES.items()
            )
            + "</p>"
        )
        out.append(
            '<div class="scroll"><table><thead><tr><th scope="col">Площадка</th><th scope="col">Результат поиска</th>'
            '<th scope="col">Сравнение</th></tr></thead><tbody>'
        )
        for row in rows:
            site = _text(row.get("site"), 200) or "Площадка без названия"
            url = _public_url(row.get("url"))
            status = _text(row.get("status"), 48)
            linked = (
                candidate_index.get(key(url)) if url and status == "possible" else None
            )
            detail = "—"
            if linked:
                number, candidate = linked
                state = _TITLES.get(candidate["tier"], _TITLES["unavailable"])
                detail = f'<a href="#candidate-{number}">{escape(state)}</a>'
                if candidate["profile"]["status"] != "ok":
                    detail += " · " + escape(_STATUS[candidate["profile"]["status"]])
            elif status == "possible" and url and key(url) == reference_key:
                detail = '<a href="#reference-profile">Исходный профиль</a>'
            elif status == "possible":
                detail = "Карточка сравнения отсутствует"
            out.extend(
                [
                    "<tr><td>",
                    _anchor(url, site),
                    "</td><td>",
                    escape(_SCAN_STATES.get(status, status)),
                    "</td><td>",
                    detail,
                    "</td></tr>",
                ]
            )
        out.append("</tbody></table></div></details>")
    out.append("</section>")
    return "".join(out)


def _edge_icon(symbol):
    color = {
        "both": "#176653",
        "out": "#176653",
        "in": "#176653",
        "hint": "#86551a",
        "alias": "#6b6577",
        "none": "#8b9596",
    }[symbol]
    if symbol == "none":
        parts = '<circle cx="33" cy="10" r="3" fill="none"/>'
    else:
        dash = {
            "hint": ' stroke-dasharray="5 4"',
            "alias": ' stroke-dasharray="1 5"',
        }.get(symbol, "")
        parts = f'<path d="M 5 10 H 61" fill="none"{dash}/>'
        if symbol in ("out", "both"):
            parts += '<path d="m 55 5 7 5 -7 5" fill="none"/>'
        if symbol in ("in", "both"):
            parts += '<path d="m 11 5 -7 5 7 5" fill="none"/>'
    return f'<svg aria-hidden="true" viewBox="0 0 66 20" width="66" height="20" stroke="{color}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">{parts}</svg>'


def _graph_symbol(row, outgoing_reference):
    if row["tier"] == "reciprocal_link":
        return "both"
    if row["tier"] == "direct_link":
        return "out" if row["profile"]["url"] in outgoing_reference else "in"
    return "hint" if row["tier"] == "indirect" else "none"


def _topology(comparison):
    ref = comparison["reference"]
    profiles = {
        p["url"]: p
        for p in (ref, *(r["profile"] for r in comparison["candidates"]))
        if p["url"]
    }
    # One edge per pair and type. A second published link makes the arrow two-way.
    pairs = {}
    for e in comparison["edges"]:
        a, b = e["source"], e["target"]
        if a not in profiles or b not in profiles or a == b:
            continue
        style = "observed" if e["kind"] in {"profile", "bio", "rel_me"} else "citation"
        key = (*sorted([a, b]), style)
        if key in pairs:
            if pairs[key]["a"] == b:
                pairs[key]["both"] = True
        else:
            pairs[key] = {"a": a, "b": b, "style": style, "both": False}
    for row in comparison["candidates"]:
        a, b = ref["url"], row["profile"]["url"]
        if (
            not a
            or not b
            or any(
                (*sorted([a, b]), style) in pairs for style in ("observed", "citation")
            )
        ):
            continue
        kinds = {e["kind"] for e in row["evidence"]}
        style = (
            "hint" if kinds & {"name", "name_order", "project", "shared_link"} else ""
        )
        if style:
            pairs[(*sorted([a, b]), style)] = {
                "a": a,
                "b": b,
                "style": style,
                "both": False,
            }
    edges = list(pairs.values())
    connected = {u for edge in edges for u in (edge["a"], edge["b"])}
    connected_candidates = sum(
        row["profile"]["url"] in connected for row in comparison["candidates"]
    )
    out = [
        '<h2 id="profile-graph">Граф связей</h2>',
        f'<p class="claim">Кандидатов с рёбрами — {connected_candidates}. Изолированных кандидатов — {len(comparison["candidates"]) - connected_candidates}.</p>',
    ]
    if edges:
        index = {url: i for i, url in enumerate(profiles)}
        adjacent = defaultdict(set)
        for edge in edges:
            adjacent[edge["a"]].add(edge["b"])
            adjacent[edge["b"]].add(edge["a"])
        reachable = {ref["url"]}
        pending = [ref["url"]]
        while pending:
            for neighbor in adjacent[pending.pop()] - reachable:
                reachable.add(neighbor)
                pending.append(neighbor)
        groups = (
            (
                "Связи в группе исходного профиля",
                [e for e in edges if e["a"] in reachable],
            ),
            (
                "Отдельные связи между кандидатами",
                [e for e in edges if e["a"] not in reachable],
            ),
        )
        # Each panel is independently legible, even for a large connected star.
        # Evidence and edge endpoints remain available in every panel.
        page, per_page = 0, 28
        for title, group in groups:
            if not group:
                continue
            out.append(f"<h3>{title}</h3>")
            for offset in range(0, len(group), per_page):
                page += 1
                subset = group[offset : offset + per_page]
                nodes = sorted(
                    {u for e in subset for u in (e["a"], e["b"])}, key=index.__getitem__
                )
                if len(group) > per_page:
                    out.append(
                        f'<details class="component"{" open" if page == 1 else ""}><summary>Часть графа {page} · рёбер {len(subset)}</summary>'
                    )
                out.append(_graph_page(ref, profiles, nodes, subset, page))
                if len(group) > per_page:
                    out.append("</details>")
    else:
        out.append(
            '<p class="claim">Для соединения страниц нет наблюдаемых признаков.</p>'
        )
    isolated = [
        r["profile"]
        for r in comparison["candidates"]
        if r["profile"]["url"] not in connected
    ]
    if isolated:
        opened = " open" if len(isolated) <= 12 else ""
        out.append(
            f'<details class="isolated"{opened}><summary>Профили без установленных рёбер ({len(isolated)})</summary><p>'
        )
        out.append(" · ".join(_anchor(p["url"], _label(p)) for p in isolated))
        out.append("</p></details>")
    return "".join(out)


def _graph_page(ref, profiles, nodes, edges, page):
    out = []
    labels = {
        "observed": "Опубликованная ссылка",
        "citation": "Упоминание в документе",
        "hint": "Косвенное совпадение",
    }
    colors = {
        "observed": "#176653",
        "citation": "#86551a",
        "hint": "#86551a",
    }
    index = {u: i for i, u in enumerate(nodes)}
    # Route edges through lanes left of the nodes. Lanes can be reused when
    # their intervals are disjoint; no line ever crosses another node's label.
    lanes = []
    for edge in sorted(edges, key=lambda e: sorted((index[e["a"]], index[e["b"]]))):
        left, right = sorted((index[edge["a"]], index[edge["b"]]))
        lane = next((i for i, end in enumerate(lanes) if end < left), len(lanes))
        if lane == len(lanes):
            lanes.append(right)
        else:
            lanes[lane] = right
        edge["lane"] = lane
    card_x = 40 + 15 * len(lanes)
    y = {u: 34 + 62 * i for u, i in index.items()}
    height, width = 62 * len(nodes) + 8, card_x + 266
    out.append(
        f'<div class="topology" tabindex="0" aria-label="Граф, область прокрутки"><svg role="img" aria-labelledby="graph-title-{page} graph-desc-{page}" '
        f'width="{width}" height="{height}" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">'
    )
    out.append(
        f'<title id="graph-title-{page}">Граф публичных профилей</title><desc id="graph-desc-{page}">Именованные узлы — страницы. '
        "Стрелки ведут от страницы, опубликовавшей ссылку, к её адресу. Штриховые линии обозначают косвенные признаки.</desc>"
        f'<defs><marker id="arrow-{page}" viewBox="0 0 10 10" markerWidth="5" markerHeight="5" refX="9" refY="5" orient="auto-start-reverse">'
        '<path d="M0 0 10 5 0 10Z" fill="#176653"/></marker></defs>'
    )
    incident = {u: [e for e in edges if u in (e["a"], e["b"])] for u in nodes}

    def port(edge, u):
        group = incident[u]
        return y[u] + (
            0 if len(group) == 1 else -14 + 28 * group.index(edge) / (len(group) - 1)
        )

    for edge in edges:
        a, b, style = edge["a"], edge["b"], edge["style"]
        x = card_x - 25 - 15 * edge["lane"]
        ya, yb = port(edge, a), port(edge, b)
        markers = f' marker-end="url(#arrow-{page})"' if style == "observed" else ""
        if edge["both"] and style == "observed":
            markers += f' marker-start="url(#arrow-{page})"'
        dash = {"citation": "8 3 2 3", "hint": "6 4"}.get(style, "")
        dashed = f' stroke-dasharray="{dash}"' if dash else ""
        fact = f"{_label(profiles[a])} — {labels[style]} — {_label(profiles[b])}"
        out.append(
            f'<path class="graph-edge" data-kind="{style}" d="M {card_x - 2} {ya:.1f} H {x} V {yb:.1f} H {card_x - 2}" '
            f'fill="none" stroke="{colors[style]}" stroke-width="2" stroke-linecap="round" '
            f'stroke-linejoin="round"{dashed}{markers}><title>{escape(fact)}</title></path>'
        )
    for u in nodes:
        p, cy = profiles[u], y[u]
        anchor = escape(_public_url(u), quote=True)
        fill = "#dcece0" if u == ref["url"] else "#ffffff"
        display = _text(p["platform"], 26)
        handle = (
            ("@" + p["handle"].lstrip("@"))
            if p["handle"]
            else _STATUS.get(p["status"], "")
        )
        caption = handle if len(handle) <= 30 else handle[:29] + "…"
        out.append(
            f'<a class="graph-node" href="{anchor}" rel="noreferrer noopener"><title>{escape(_label(p))}</title>'
            f'<rect x="{card_x}" y="{cy - 22}" width="250" height="44" rx="6" fill="{fill}" stroke="#8eaea4"/>'
            f'<text x="{card_x + 12}" y="{cy - 3}" font-size="14" font-weight="650" fill="#183633">'
            f"{escape(display)}{' · исходный' if u == ref['url'] else ''}</text>"
            f'<text x="{card_x + 12}" y="{cy + 14}" font-size="13" fill="#415953">{escape(caption)}</text></a>'
        )
    out.append("</svg></div>")
    return "".join(out)


_CSS = """
:root{color-scheme:light;--ink:#19302f;--muted:#526462;--line:#c7d1c9;--green:#176653}
*{box-sizing:border-box}body{margin:0;color:var(--ink);background:#f4f4ee;font:16px/1.5 system-ui,sans-serif}
main{max-width:1080px;margin:auto;padding:clamp(18px,4vw,52px)}h1,h2,h3,p{margin:0}h1,h2{line-height:1.12}
h1{font-size:clamp(1.9rem,4vw,3.1rem);font-weight:680;letter-spacing:-.045em}h2{font-size:1.45rem;margin:2rem 0 .75rem}
a{color:#145e55;text-decoration-thickness:1px;text-underline-offset:.17em;overflow-wrap:anywhere}
a:focus-visible,summary:focus-visible{outline:3px solid #9e581e;outline-offset:3px}
.intro{max-width:68ch;color:var(--muted);margin:.7rem 0 1.15rem}
.hub{background:#e2eee5;border:1px solid #bbd2c0;border-left:5px solid var(--green);padding:.9rem 1.15rem}
.hub small,.node small,.subjects{display:block;color:var(--muted)}.hub strong{font-size:1.2rem}
.legend{display:flex;gap:.4rem 1.15rem;flex-wrap:wrap;padding:.8rem 0;color:var(--muted);font-size:.84rem}
.legend span{display:flex;align-items:center;gap:.3rem}.legend svg{width:35px}
.nodes{list-style:none;padding:0;margin:0;border-top:1px solid var(--line)}
.node{display:grid;grid-template-columns:4.2rem minmax(7.5rem,.85fr) minmax(9rem,1.5fr);gap:.7rem;align-items:start;
 padding:.82rem .25rem;border-bottom:1px solid var(--line)}.node>svg{margin-top:.2rem;max-width:100%}
.node a{font-weight:640}.node small{font-size:.8rem}.claim{color:var(--muted);font-size:.91rem}
details{margin:.3rem 0 0}summary{cursor:pointer;color:var(--green);font-size:.82rem}
.proof{padding-left:1.1rem;margin:.45rem 0}.proof li{margin-bottom:.35rem}.refs{display:block;font-size:.8rem}
.topology{max-width:100%;overflow:auto;background:#fafbf7;border:1px solid var(--line);padding:.4rem}
.topology>svg{display:block}.topology .graph-node:hover rect,.topology .graph-node:focus rect{stroke:#176653;stroke-width:2}
.isolated{margin-top:.7rem;color:var(--muted);font-size:.86rem}
.coverage .scan,.component{margin:.6rem 0}.coverage .scan>summary,.component>summary,.isolated>summary,.group>summary{font-size:.96rem}
.coverage .scroll{overflow:auto}.coverage table{width:100%;border-collapse:collapse;font-size:.85rem}
.coverage td,.coverage th{text-align:left;padding:.25rem .55rem;border-bottom:1px solid var(--line)}
.coverage th{background:#e2eee5}.coverage .counts{font-size:.83rem;padding:.5rem 0}
.refs a{font-weight:450}.extra{padding-left:1.3rem}.extra li{margin:.4rem 0}.status{font-weight:620}
.fields dl,.fields ul{margin:.4rem 0}.fields dt{font-weight:600}.fields dd{margin:0 0 .4rem;overflow-wrap:anywhere}.fields ul{padding-left:1.1rem}
@media(max-width:560px){.node{grid-template-columns:2.7rem minmax(0,1fr);row-gap:.2rem}.node .body{grid-column:2}.node>svg{width:42px}}
@media print{body{background:white}main{padding:0}.node{break-inside:avoid}summary{display:none}details>*{display:block}}
"""


def render_profile_graph(comparison: dict) -> str:
    """Render an offline HTML graph. Outbound clicks are the only network activity."""
    ref, candidates, edges = (
        comparison["reference"],
        comparison["candidates"],
        comparison["edges"],
    )
    label = _label(ref)
    parts = [
        '<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
        '<meta http-equiv="Content-Security-Policy" content="default-src &#39;none&#39;; style-src &#39;unsafe-inline&#39;; base-uri &#39;none&#39;; form-action &#39;none&#39;">',
        '<meta name="referrer" content="no-referrer"><title>Сравнение публичных профилей</title><style>',
        _CSS,
        "</style></head><body><main>",
        (
            '<h1>Сравнение публичных профилей</h1><p class="intro">Сплошная стрелка показывает опубликованную ссылку и её направление. '
            "Совпадения имён и ссылок помогают сопоставлять страницы. Владение аккаунтами требует независимого подтверждения.</p>"
        ),
        '<section id="reference-profile" aria-label="Исходный профиль" class="hub"><small>Исходный профиль</small><strong>',
        _anchor(ref["url"], label),
        "</strong>",
        "<small>" + escape(ref["name"]) + "</small>"
        if ref["status"] == "ok" and ref["name"]
        else "",
        "<small>",
        escape(_STATUS.get(ref["status"], _STATUS["unavailable"])),
        "</small>",
        _public_fields_html(ref),
        "</section>",
        '<p class="intro">' + escape(_summary(comparison)) + "</p>",
        '<div class="legend" aria-label="Условные обозначения">',
    ]
    for symbol, text in (
        ("out", "Опубликованная ссылка"),
        ("hint", "Косвенный признак"),
        ("none", "Связь не установлена"),
    ):
        parts.extend(["<span>", _edge_icon(symbol), escape(text), "</span>"])
    bulk = len(candidates) > 24
    parts.append("</div>")
    if bulk:
        parts.append(
            '<nav aria-label="Разделы отчёта"><a href="#profile-graph">Граф</a> · <a href="#candidate-profiles">Карточки кандидатов</a>'
        )
        if comparison.get("scan_coverage"):
            parts.append(' · <a href="#sherlock-coverage">Проверки Sherlock</a>')
        parts.append("</nav>")
    parts.extend(
        [
            _topology(comparison),
            _coverage_html(comparison),
            '<h2 id="candidate-profiles">Профили для сравнения (',
            str(len(candidates)),
            ")</h2>",
        ]
    )
    active_tier = None
    if not bulk:
        parts.append('<ul class="nodes">')
    outgoing_reference = {
        e["target"]
        for e in edges
        if e["source"] == ref["url"] and e["kind"] in {"bio", "rel_me", "profile"}
    }
    for number, row in enumerate(candidates, 1):
        p, tier, items = row["profile"], row["tier"], row["evidence"]
        if bulk and tier != active_tier:
            if active_tier is not None:
                parts.append("</ul></details>")
            active_tier = tier
            count = comparison["counts"][tier]
            opened = (
                " open"
                if count <= 12
                and tier in {"reciprocal_link", "direct_link", "indirect"}
                else ""
            )
            parts.append(
                f'<details class="group"{opened}><summary>{escape(_TITLES[tier])} ({count})</summary><ul class="nodes">'
            )
        parts.extend(
            [
                f'<li class="node" id="candidate-{number}">',
                _edge_icon(_graph_symbol(row, outgoing_reference)),
                "<div>",
                _anchor(p["url"], _label(p)),
                "<small>",
                escape(_STATUS.get(p["status"], _STATUS["unavailable"])),
                '</small></div><div class="body"><p class="status">',
                escape(_TITLES.get(tier, _TITLES["unavailable"])),
                "</p>",
            ]
        )
        if items:
            parts.extend(['<p class="claim">', escape(items[0]["text"]), "</p>"])
        for note in row["notes"]:
            parts.extend(['<p class="claim">', escape(note), "</p>"])
        parts.append(_public_fields_html(p))
        if items:
            parts.append(
                '<details><summary>Основания и источники</summary><ul class="proof">'
            )
            for item in items:
                links = [
                    _anchor(
                        u,
                        u.partition("://")[2],
                    )
                    for u in item["urls"]
                    if _public_url(u)
                ]
                parts.extend(
                    [
                        "<li>",
                        escape(item["text"]),
                        '<span class="refs">',
                        " · ".join(links),
                        "</span></li>",
                    ]
                )
            parts.append("</ul></details>")
        parts.append("</div></li>")
    parts.append("</ul></details>" if bulk else "</ul>")
    peers = [e for e in edges if ref["url"] not in (e["source"], e["target"])]
    if peers:
        labels = {r["profile"]["url"]: _label(r["profile"]) for r in candidates}
        parts.append(
            '<h2>Ссылки между найденными профилями</h2><p class="claim">Эти ссылки соединяют указанные страницы. '
            'Оценка связи с исходным профилем рассчитывается отдельно.</p><ul class="extra">'
        )
        for edge in peers:
            parts.extend(
                [
                    "<li>",
                    _anchor(edge["source"], labels.get(edge["source"], "Профиль")),
                    " → ",
                    _anchor(edge["target"], labels.get(edge["target"], "Профиль")),
                ]
            )
            if edge["url"] != edge["source"] or edge["kind"] == "readme":
                parts.extend([" · ", _anchor(edge["url"], "Источник ссылки")])
            parts.append("</li>")
        parts.append("</ul>")
    notes = _strings(comparison.get("run_notes"), 2000)
    if notes:
        parts.append('<section><h2>Об этой проверке</h2><ul class="extra">')
        parts.extend("<li>" + escape(note) + "</li>" for note in notes)
        parts.append("</ul></section>")
    parts.append("</main></body></html>")
    return "".join(parts)
