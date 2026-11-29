from bs4 import BeautifulSoup

from osint.profile_comparison import (
    compare_profiles,
    format_profile_comparison,
    render_profile_graph,
)


def profile(url, platform="GitHub", handle="Example", **fields):
    return {
        "url": url,
        "platform": platform,
        "handle": handle,
        "status": "ok",
        **fields,
    }


def test_exact_profile_links_names_and_statuses():
    ref_url = "https://github.com/SomeOwner"
    social_url = "https://www.instagram.com/owner/"
    ref = profile(
        ref_url,
        name="Гульнара Абиева",
        links=[social_url],
        link_sources={social_url: "profile"},
    )
    reciprocal = profile(
        social_url,
        "Instagram",
        "owner",
        links=["https://github.com/someowner/"],
        name="Абиева Гульнара",
    )
    invalid_match = profile(
        "https://x.com/third",
        "X",
        "third",
        links=[
            ref_url + "/another",
            ref_url + "?tab=repositories",
            ref_url + "#top",
            ref_url + "123",
        ],
    )
    unavailable = profile(
        "https://www.twitch.tv/else",
        "Twitch",
        "else",
        status="unavailable",
        links=[ref_url],
    )
    not_found = profile(
        "https://www.pinterest.com/gone/", "Pinterest", "gone", status="not_found"
    )
    data = compare_profiles(ref, [unavailable, invalid_match, reciprocal, not_found])
    assert [r["tier"] for r in data["candidates"]] == [
        "reciprocal_link",
        "no_evidence",
        "unavailable",
        "not_found",
    ]
    assert len(data["edges"]) == 2
    assert {e["kind"] for e in data["candidates"][0]["evidence"]} == {
        "profile_link",
        "name_order",
    }
    assert data["counts"]["reciprocal_link"] == 1
    assert "Взаимные ссылки" in format_profile_comparison(data)


def test_names_and_project_clues_are_distinct_from_ownership():
    ref = profile(
        "https://github.com/example",
        name="Jane Smith",
        aliases=["brandAlias"],
        projects=["GradeDock", "team"],
        declared_names=["Maria Johnson"],
        links=["https://example.org/Products/Atlas"],
    )
    alias = profile(
        "https://www.twitch.tv/brandalias", "Twitch", "brandALIAS", name="brandAlias"
    )
    same_name = profile(
        "https://www.instagram.com/artist/",
        "Instagram",
        "artist",
        name="Maria Johnson",
        bio="Building GradeDock and teamwork",
        links=["https://example.org/Products/Atlas"],
    )
    clash = profile(
        "https://x.com/unrelated",
        "X",
        "unrelated",
        name="A different name",
        bio="Team. GradeDockPlus",
        links=["https://example.org/products/atlas"],
    )
    data = compare_profiles(ref, [alias, clash, same_name])
    by_url = {r["profile"]["url"]: r for r in data["candidates"]}
    assert by_url[alias["url"]]["tier"] == "handle_only"
    assert by_url[clash["url"]]["tier"] == "no_evidence"
    assert "различаются" in by_url[clash["url"]]["notes"][0]
    clue = by_url[same_name["url"]]
    assert clue["tier"] == "indirect"
    assert {e["kind"] for e in clue["evidence"]} == {"name", "project", "shared_link"}


def test_readme_citation_and_config_are_document_evidence():
    source = "https://github.com/example/repo/blob/main/README.md#L12"
    candidate = profile("https://steamcommunity.com/id/example", "Steam", "alias")
    mention = {"kind": "config_example", "source_url": source, "url": candidate["url"]}
    ref = profile("https://github.com/example", profile_mentions=[mention])
    data = compare_profiles(ref, [candidate])
    row = data["candidates"][0]
    assert row["tier"] == "indirect" and row["evidence"][0]["kind"] == "config_example"
    assert source in row["evidence"][0]["urls"] and source in format_profile_comparison(
        data
    )

    source_link = candidate["url"]
    ref.update(
        links=[source_link],
        link_sources={source_link: "readme"},
        link_evidence_urls={source_link: source},
    )
    result = compare_profiles(ref, [candidate])["candidates"][0]
    assert result["tier"] == "indirect" and result["evidence"][0]["kind"] == "citation"


def test_observed_peer_link_adds_only_one_hop():
    ref = profile("https://github.com/Owner", handle="Owner", name="Sultan Zalesh")
    ig = profile(
        "https://www.instagram.com/first/", "Instagram", "first", name="Zalesh Sultan"
    )
    yt = profile(
        "https://www.youtube.com/@second", "YouTube", "second", links=[ig["url"]]
    )
    next_peer = profile("https://x.com/last", "X", "last", links=[yt["url"]])
    comp = compare_profiles(ref, [next_peer, yt, ig])
    rows = {r["profile"]["url"]: r for r in comp["candidates"]}
    assert rows[yt["url"]]["tier"] == "indirect"
    evidence = rows[yt["url"]]["evidence"][0]
    assert evidence["kind"] == "one_hop"
    assert set(evidence["urls"]) == {ref["url"], yt["url"], ig["url"]}
    assert rows[next_peer["url"]]["tier"] == "no_evidence"
    assert len(comp["edges"]) == 2
    graph = BeautifulSoup(render_profile_graph(comp), "html.parser")
    assert len(graph.select(".extra li")) == 2
    assert len(graph.select(".topology a.graph-node[href]")) == 4
    assert (
        len(graph.select(".topology path.graph-edge[data-kind=observed][marker-end]"))
        == 2
    )
    assert len(graph.select(".topology path.graph-edge[data-kind=hint]")) == 1
    assert not graph.select("script,iframe,img,object")


def test_graph_is_safe_and_covers_nineteen_candidates():
    ref = profile(
        "https://github.com/ok", platform='<img src=x onerror="alert(1)">', name="Ref"
    )
    candidates = [
        profile(f"https://www.twitch.tv/name{i}", "Twitch", f"name{i}")
        for i in range(18)
    ]
    candidates.append(
        profile(
            "javascript:alert(1)",
            platform="<script>alert(1)</script>",
            links=["https://127.0.0.1/a"],
        )
    )
    graph = BeautifulSoup(
        render_profile_graph(compare_profiles(ref, candidates)), "html.parser"
    )
    assert len(graph.select("li.node")) == 19
    assert not graph.select("script,iframe,img,object,[onerror]")
    assert all(a["href"].startswith("https://") for a in graph.select("a[href]"))
    assert graph.find("meta", attrs={"http-equiv": "Content-Security-Policy"})


def test_graph_of_nineteen_candidates_labels_nodes_and_reuses_lanes():
    people = [
        profile(f"https://www.twitch.tv/name{i}", "Twitch", f"name{i}")
        for i in range(19)
    ]
    ref = profile(
        "https://github.com/owner",
        handle="owner",
        links=[p["url"] for p in people[:12]],
    )
    people[3]["links"] = [ref["url"], people[12]["url"]]
    people[12]["links"] = [people[13]["url"]]
    comp = compare_profiles(ref, people)
    graph = BeautifulSoup(render_profile_graph(comp), "html.parser")
    nodes = graph.select(".topology .graph-node")
    assert len(nodes) == 15
    assert all(n.find("text") and n.find("title") for n in nodes)
    assert len(graph.select(".topology .graph-edge")) == 14
    assert len(graph.select(".topology [marker-start]")) == 1
    assert len(graph.select(".isolated a")) == 5


def test_handle_alone_on_adjacent_peer_never_propagates():
    ref = profile("https://github.com/one", handle="Alias")
    a = profile("https://x.com/alias", "X", "Alias", name="Alias")
    b = profile("https://www.twitch.tv/another", "Twitch", "another", links=[a["url"]])
    rows = compare_profiles(ref, [a, b])["candidates"]
    assert [r["tier"] for r in rows] == ["handle_only", "no_evidence"]


def test_run_summary_and_notes_are_visible_and_safe():
    ref = profile("https://github.com/source", handle="source")
    candidate = profile("https://x.com/other", handle="other", status="unavailable")
    result = compare_profiles(ref, [candidate])
    result["run_notes"] = ["Пропущен 1 источник <script>пример</script>"]
    report = format_profile_comparison(result)
    graph = BeautifulSoup(render_profile_graph(result), "html.parser")
    assert (
        "Всего кандидатов — 1. С признаками связи — 0. Недоступных страниц — 1."
        in report
    )
    assert (
        result["run_notes"][0] in graph.get_text() and result["run_notes"][0] in report
    )
    assert not graph.find("script")


def test_handle_match_stays_isolated_and_peer_only_component_is_separate():
    ref = profile("https://github.com/source", handle="source")
    alias = profile("https://x.com/source", "X", "source")
    peer = profile("https://www.twitch.tv/independent", "Twitch", "independent")
    publisher = profile("https://github.com/third", handle="third", links=[peer["url"]])
    comparison = compare_profiles(ref, [alias, publisher, peer])
    graph = BeautifulSoup(render_profile_graph(comparison), "html.parser")
    assert [a["href"] for a in graph.select(".isolated a")] == [alias["url"]]
    assert {a["href"] for a in graph.select(".topology a")} == {
        publisher["url"],
        peer["url"],
    }
    assert "Отдельные связи между кандидатами" in graph.get_text()
    assert "С признаками связи — 0" in format_profile_comparison(comparison)


def test_exact_query_fragments_and_multiple_source_lines_survive():
    url = "https://example.org/profile?p=Case&next=%2F#bio"
    different = [
        "https://example.org/profile?p=case&next=%2F#bio",
        "https://example.org/profile?next=%2F&p=Case#bio",
        "https://example.org/profile?p=Case&next=%2f#bio",
        "https://example.org/profile?p=Case&next=%2F#other",
    ]
    source1 = "https://github.com/example/demo/blob/main/README.md#L12"
    source2 = source1.replace("L12", "L14")
    ref = profile("https://github.com/example", links=[url])
    peer = profile(
        "https://www.twitch.tv/peer",
        "Twitch",
        "peer",
        links=[ref["url"], url],
        link_evidence_urls={ref["url"]: source1},
    )
    duplicate = {**peer, "link_evidence_urls": {ref["url"]: source2}}
    other = profile("https://x.com/other", "X", "other", links=different)
    data = compare_profiles(ref, [peer, duplicate, other])
    first, second = data["candidates"]
    assert first["tier"] == "direct_link" and second["tier"] == "no_evidence"
    assert {e["url"] for e in data["edges"]} == {source1, source2}
    assert {u for e in first["evidence"] for u in e["urls"]} >= {url, source1, source2}
    graph = BeautifulSoup(render_profile_graph(data), "html.parser")
    assert {a["href"] for a in graph.select(".proof a")} >= {url, source1, source2}
    assert {a.get_text() for a in graph.select(".proof a")} >= {
        source1[8:],
        source2[8:],
    }


def test_large_scan_coverage_keeps_every_site_and_reading_outcome():
    statuses = ["possible", "unavailable", "invalid", "not_checked", "not_found"]
    candidates = []
    runs = []
    for n in range(4):
        rows = []
        for i in range(425):
            url = f"https://provider{i}.example.org/profile?handle=Alias{n}"
            status = statuses[i % len(statuses)]
            if status == "possible":
                fields = (
                    {
                        "limitations": ["Истекло время чтения страницы."],
                        "status": "unavailable",
                    }
                    if i == 0
                    else {}
                )
                candidates.append(profile(url, f"Provider{i}", f"Alias{n}", **fields))
            if i == 2:
                url = "javascript:alert(1)"
            rows.append(
                {
                    "site": "<script>тест</script>" if i == 2 else f"Provider{i}",
                    "url": url,
                    "status": status,
                }
            )
        runs.append({"handle": f"Alias{n}", "rows": rows})
    comparison = compare_profiles(
        profile("https://github.com/owner", handle="owner"), candidates
    )
    comparison["scan_coverage"] = runs
    html = render_profile_graph(comparison)
    graph = BeautifulSoup(html, "html.parser")
    assert len(graph.select(".coverage tbody tr")) == 1700
    assert len(graph.select(".scan")) == 4
    assert len(graph.select("li.node")) == 340
    assert len(graph.select(".isolated a")) == 340
    assert not graph.select("script,iframe,object,.graph-edge")
    assert not any(a["href"].startswith("javascript:") for a in graph.select("a[href]"))
    first_positive = graph.select_one(".scan tbody tr")
    assert "Возможный профиль" in first_positive.get_text()
    assert "Страница недоступна" in first_positive.get_text()
    target = first_positive.select_one('a[href^="#"]')["href"]
    assert "Истекло время чтения страницы." in graph.select_one(target).get_text()
    assert all(
        graph.select_one(a["href"])
        for a in graph.select(".scan tbody tr:first-child a[href^='#']")
    )
    assert html.count('href="https://provider0.example.org/profile?handle=Alias3"') >= 2
    report = format_profile_comparison(comparison)
    assert len(report) < 3500 and "Всего кандидатов — 340" in report
    assert all(f"@Alias{n}" in report for n in range(4))


def test_many_connected_urls_use_bounded_graph_panels_and_linear_lookups(monkeypatch):
    import osint.profile_comparison as module

    normalize = module.normalize_profile_url
    calls = []

    def count(url):
        calls.append(url)
        return normalize(url)

    monkeypatch.setattr(module, "normalize_profile_url", count)
    amount = 400
    urls = [f"https://www.twitch.tv/actor{i}" for i in range(amount)]
    candidates = [
        profile(
            url, "Twitch", f"actor{i}", links=[urls[i + 1]] if i + 1 < amount else []
        )
        for i, url in enumerate(urls)
    ]
    comparison = compare_profiles(
        profile("https://github.com/example", links=urls[:1]), candidates
    )
    assert len(calls) == amount + 1
    graph = BeautifulSoup(render_profile_graph(comparison), "html.parser")
    assert len(graph.select(".component")) == 15
    assert len(graph.select(".graph-edge")) == amount
    assert len(graph.select(".extra li")) == amount - 1
    marker_ids = {m["id"] for m in graph.select("marker[id]")}
    assert len(marker_ids) == 15
    for panel in graph.select(".component"):
        edges = panel.select(".graph-edge")
        assert 1 <= len(edges) <= 28
        assert {e["marker-end"] for e in edges} == {
            "url(#" + panel.select_one("marker")["id"] + ")"
        }


def test_sherlock_reference_account_points_to_anchor_card():
    data = compare_profiles(profile("https://github.com/Owner"), [])
    data["scan_coverage"] = [
        {
            "handle": "owner",
            "rows": [
                {
                    "site": "GitHub",
                    "url": "https://github.com/owner",
                    "status": "possible",
                }
            ],
        }
    ]
    graph = BeautifulSoup(render_profile_graph(data), "html.parser")
    link = graph.select_one(".scan tbody tr a[href^='#']")
    assert link.get_text() == "Исходный профиль" and graph.select_one(link["href"])
