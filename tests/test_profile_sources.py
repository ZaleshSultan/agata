import json
import socket
from urllib.parse import urlencode

import httpx
import pytest

from osint import profile_sources as sources


class Body(httpx.SyncByteStream):
    def __init__(self, data):
        self.data = data

    def __iter__(self):
        yield self.data


@pytest.fixture
def service(monkeypatch):
    requested, responses = [], {}
    original = httpx.Client

    def respond(request):
        url = str(request.url)
        requested.append(url)
        assert "cookie" not in request.headers
        assert "authorization" not in request.headers
        if request.url.host == "93.184.216.34":
            assert request.headers["host"] == "dev.to"
            assert request.extensions["sni_hostname"] == "dev.to"
            assert request.headers["accept-encoding"] == "identity"
        status, data, headers = responses[url]
        body = (
            data
            if isinstance(data, bytes)
            else (data.encode() if isinstance(data, str) else json.dumps(data).encode())
        )
        return httpx.Response(status, headers=headers, stream=Body(body))

    def client(**kwargs):
        assert kwargs["trust_env"] is False and kwargs["follow_redirects"] is False
        return original(transport=httpx.MockTransport(respond), **kwargs)

    monkeypatch.setattr(sources.httpx, "Client", client)
    return requested, responses


@pytest.mark.parametrize(
    "unsafe",
    [
        "http://github.com/example",
        "https://github.com.evil.org/example",
        "https://bob@github.com/example",
        "https://github.com:9443/example",
        "https://github.com/example/private",
        "https://github.com/%2f%2fevil.org",
        "https://github.com/example?token=x",
        "https://github.com/example#links",
        "https://github.com/logout",
        "https://www.github.com/logout",
        "https://youtube.com/@example/videos",
        "https://foo[.]example.com/a",
        "https://www.geocaching.com/p/default.aspx?u=name&b=2",
    ],
)
def test_only_exact_supported_profile_urls_are_accepted(service, unsafe):
    with pytest.raises(ValueError):
        sources.public_profile(unsafe)
    assert not service[0]


def test_normalization_and_candidates_use_same_registry():
    assert (
        sources.normalize_profile_url("https://example.itch.io/")
        == "https://itch.io/profile/example"
    )
    assert (
        sources.normalize_profile_url("https://threads.net/@TestUser")
        == "https://www.threads.com/@TestUser"
    )
    assert (
        sources.normalize_profile_url("https://youtube.com/@Sample/about")
        == "https://www.youtube.com/@Sample"
    )
    urls = sources.profile_urls_for_handle("@TestUser")
    assert len(urls) == len(set(urls)) == 15
    assert all(sources.normalize_profile_url(u) == u for u in urls)
    assert "https://github.com/foo_bar" not in sources.profile_urls_for_handle(
        "foo_bar"
    )
    assert "https://mastodon.social/@TestUser" in urls
    with pytest.raises(ValueError):
        sources.profile_urls_for_handle("a/b")


def test_github_reads_only_authored_fields_and_preserves_link_origin(service):
    requests, responses = service
    url = "https://github.com/Example"
    api = "https://api.github.com/users/Example/social_accounts"
    responses[url] = (
        200,
        """
      <meta name="octolytics-dimension-user_login" content="Example">
      <a href="https://unrelated.example.org/trending">Popular profiles</a>
      <span class="vcard-fullname">Example Name</span><div class="user-profile-bio">I make things.</div>
      <article class="markdown-body">
       I'm Example Name, and I go by test_alias.
       <a href="/Example/MyProject">MyProject</a>
       <blockquote>My username is other_user</blockquote>
       <a href="https://www.instagram.com/elsewhere/">Cited example</a>
      </article>""",
        {"set-cookie": "private=discarded; Domain=.github.com"},
    )
    responses[api] = (
        200,
        [{"provider": "site", "url": "https://www.twitch.tv/test_alias"}],
        {},
    )
    result = sources.public_profile(url)
    assert result["status"] == "ok" and result["name"] == "Example Name"
    assert result["bio"] == "I make things." and result["projects"] == ["MyProject"]
    assert result["aliases"] == ["test_alias"] and result["declared_names"] == [
        "Example Name"
    ]
    assert result["link_sources"]["https://www.instagram.com/elsewhere/"] == "readme"
    assert result["link_sources"]["https://www.twitch.tv/test_alias"] == "profile"
    assert all("unrelated" not in link for link in result["links"])
    assert requests == [url, api]


def test_github_requires_matching_identity_and_preserves_partial_read(service):
    _, responses = service
    url = "https://github.com/example"
    api = "https://api.github.com/users/example"
    responses[url] = (200, "<html>Generic profile</html>", {})
    responses[api] = (200, {"login": "other", "type": "User", "html_url": url}, {})
    assert sources.public_profile(url)["status"] == "unavailable"
    responses[api] = (
        200,
        {"login": "Example", "type": "User", "html_url": url, "name": "Example User"},
        {},
    )
    responses[api + "/social_accounts"] = (403, {}, {})
    result = sources.public_profile(url)
    assert (
        result["status"] == "ok"
        and result["name"] == "Example User"
        and result["limitations"]
    )


def test_youtube_owner_links_keep_exact_handle_and_ignore_unrelated_links(service):
    requests, responses = service
    url = "https://www.youtube.com/@example"
    other = "https://www.tiktok.com/@other6"
    redirect = "https://www.youtube.com/redirect?" + urlencode({"q": other})
    model = {
        "link": {
            "commandRuns": [
                {"onTap": {"innertubeCommand": {"urlEndpoint": {"url": redirect}}}}
            ]
        }
    }
    meta = {
        "title": "Example",
        "description": "My channel",
        "externalId": "UC" + "a" * 22,
        "vanityChannelUrl": "http://www.youtube.com/@Example",
    }
    lookup = {
        "metadata": {"channelMetadataRenderer": meta},
        "contents": [
            {
                "aboutChannelViewModel": {
                    "links": [{"channelExternalLinkViewModel": model}]
                }
            }
        ],
        "videoRecommendations": [{"url": "https://github.com/unrelated"}],
    }
    responses[url + "/about"] = (
        200,
        "<script>var ytInitialData = " + json.dumps(lookup) + ";</script>",
        {},
    )
    r = sources.public_profile(url)
    assert r["links"] == [other] and r["link_evidence_urls"][other] == url + "/about"
    assert requests == [url + "/about"]
    meta["vanityChannelUrl"] = "https://www.youtube.com/@other6"
    responses[url + "/about"] = (
        200,
        "<script>var ytInitialData = " + json.dumps(lookup) + ";</script>",
        {},
    )
    assert sources.public_profile(url)["status"] == "unavailable"


def test_steam_uses_public_auxiliary_name_and_never_follows_a_disclosed_url(service):
    requests, responses = service
    url = "https://steamcommunity.com/id/example"
    responses[url + "/?xml=1"] = (
        200,
        """<profile><customURL>example</customURL>
        <steamID64>76561199000000001</steamID64><realname>OtherNick</realname>
        <summary><![CDATA[Bio <a href="https://github.com/ExactCase">GitHub</a>]]></summary>
        </profile>""",
        {},
    )
    record = sources.public_profile(url)
    assert record["name"] == "OtherNick" and record["aliases"] == ["OtherNick"]
    assert record["links"] == ["https://github.com/ExactCase"]
    assert requests == [url + "/?xml=1"]
    responses[url + "/?xml=1"] = (200, "<!DOCTYPE foo><profile/>", {})
    assert sources.public_profile(url)["status"] == "unavailable"


@pytest.mark.parametrize(
    ("target", "body", "status"),
    [
        (
            "https://www.twitch.tv/example",
            '<meta property="og:type" content="website"><title>Example</title>',
            "unavailable",
        ),
        (
            "https://www.instagram.com/example/",
            '<meta property="og:type" content="profile"><meta property="og:title" content="Other (@other)"><meta property="og:url" content="https://www.instagram.com/other/">',
            "unavailable",
        ),
        (
            "https://www.geocaching.com/p/default.aspx?u=user",
            "<title>User Profile</title><h1>guest</h1>",
            "unavailable",
        ),
        (
            "https://itch.io/profile/name",
            '<meta property="og:title" content="name"><div class="user_links_widget"></div>',
            "ok",
        ),
    ],
)
def test_generic_pages_cannot_impersonate_named_accounts(service, target, body, status):
    _, responses = service
    responses[target] = (200, body, {})
    assert sources.public_profile(target)["status"] == status


def test_only_case_canonicalization_is_allowed_for_provider_reads(service):
    requests, responses = service
    url = "https://huggingface.co/Example"
    api = "https://huggingface.co/api/users/Example/overview"
    responses[api] = (307, "", {"location": api.lower(), "Set-Cookie": "x=y"})
    responses[api.lower()] = (
        200,
        {"type": "user", "user": "example", "fullname": "Author"},
        {},
    )
    assert sources.public_profile(url)["name"] == "Author"
    responses[api] = (302, "", {"location": "https://bad.example.com/example"})
    assert sources.public_profile(url)["status"] == "unavailable"
    assert not any("bad.example" in req for req in requests)
    responses[api] = (404, "", {})
    assert sources.public_profile(url)["status"] == "not_found"


@pytest.mark.parametrize(
    ("target", "api"),
    [
        ("https://www.tiktok.com/@example", "https://www.tiktok.com/oembed"),
        ("https://www.pinterest.com/example/", "https://www.pinterest.com/oembed.json"),
    ],
)
def test_embed_owner_url_must_be_the_actual_requested_account(service, target, api):
    requests, responses = service
    endpoint = api + "?" + urlencode({"url": target})
    responses[endpoint] = (
        200,
        {
            "author_name": "Owner",
            "author_url": target,
            "html": '<a href="https://github.com/unrelated">Widget</a>',
        },
        {},
    )
    row = sources.public_profile(target)
    assert row["status"] == "ok" and row["name"] == "Owner" and row["links"] == []
    responses[endpoint] = (
        200,
        {"author_name": "Owner", "author_url": target.replace("example", "other")},
        {},
    )
    assert sources.public_profile(target)["status"] == "unavailable"
    assert requests == [endpoint, endpoint]


def test_condensed_social_metadata_does_not_claim_navigation_links(service):
    requests, responses = service
    page = "https://www.instagram.com/example/"
    responses[page] = (
        200,
        f"""
        <meta property="og:type" content="profile"><meta property="og:url" content="{page}">
        <meta property="og:title" content="Author (@example) • Instagram photos and videos">
        <meta property="og:description" content='10 followers - Author on Instagram: "I create puzzle games"'>
        <a href="https://github.com/Someone">Who to follow</a>""",
        {},
    )
    row = sources.public_profile(page)
    assert row["status"] == "ok" and row["bio"] == "I create puzzle games"
    assert row["links"] == [] and requests == [page]


def test_bounded_enrichment_get_has_fixed_origins_and_no_redirects(service):
    requests, responses = service
    url = "https://api.github.com/users/Example"
    with pytest.raises(ValueError):
        sources.get_public("https://other.example.org/users/Example")
    responses[url] = (301, "", {"location": url.lower()})
    assert sources.get_public(url) == (301, b"")
    responses[url] = (200, b"12345", {})
    assert sources.get_public(url, max_bytes=4) == (0, b"")
    assert sources.get_public(url, max_bytes=5) == (200, b"12345")
    assert len(requests) == 3


@pytest.fixture
def catalog(service, monkeypatch):
    calls = []

    def dns(host, port, *, type):
        calls.append(host)
        return [(socket.AF_INET, type, 6, "", ("93.184.216.34", port))]

    monkeypatch.setattr(socket, "getaddrinfo", dns)
    requested, responses = service
    return requested, responses, calls


_PROFILE = "https://dev.to/Example"
_PIN = "https://93.184.216.34/Example"
_HTML = {"content-type": "text/html; charset=utf-8"}


def test_catalog_reads_only_main_entity_and_declared_links(catalog):
    req, res, dns = catalog
    entity = {
        "@type": "Person",
        "@id": "#owner",
        "alternateName": "@Example",
        "name": "Published Name",
        "description": "My site https://one.example.org/portfolio",
        "sameAs": ["https://github.com/Published", "https://localhost/password"],
    }
    graph = {
        "@graph": [
            {"@type": "ProfilePage", "url": _PROFILE, "mainEntity": {"@id": "#owner"}},
            entity,
            {
                "@type": "Person",
                "url": "https://dev.to/other",
                "alternateName": "other",
                "sameAs": ["https://github.com/Other"],
            },
        ]
    }
    res[_PIN] = (
        200,
        '<html><head><link rel="me" href="https://third.example.org/me">'
        '<script type="application/ld+json">'
        + json.dumps(graph)
        + '</script></head><body><footer><a rel="me" href="https://github.com/Staff">'
        "Footer</a></footer></body></html>",
        _HTML,
    )
    r = sources.public_profile(_PROFILE + "/")
    assert (r["url"], r["platform"], r["status"], r["name"]) == (
        _PROFILE,
        "DEV Community",
        "ok",
        "Published Name",
    )
    assert r["link_sources"] == {
        "https://third.example.org/me": "rel_me",
        "https://github.com/Published": "profile",
        "https://one.example.org/portfolio": "bio",
    }
    assert r["citation_url"] == _PROFILE
    assert set(r["link_evidence_urls"].values()) == {_PROFILE}
    assert req == [_PIN] and dns == ["dev.to"]


def test_catalog_reads_scoped_hcard_and_skips_nested_commenters(catalog):
    _, res, _ = catalog
    res[_PIN] = (
        200,
        """<html><head></head><body><main><div class=h-card>
        <a class=u-url href='/Example'>Profile</a><b class=p-nickname>@Example</b>
        <span class=p-name>The Owner</span>
        <p class=p-note>I write <a href="https://writing.example.org/">books</a>.</p>
        <a rel=me href="https://github.com/Author">Me</a><article>
        <div class=h-card><a rel=me href="https://github.com/Outsider">Reply</a></div>
        </article></div></main></body></html>""",
        _HTML,
    )
    row = sources.public_profile(_PROFILE)
    assert row["name"] == "The Owner" and row["status"] == "ok"
    assert row["link_sources"] == {
        "https://github.com/Author": "rel_me",
        "https://writing.example.org/": "bio",
    }


@pytest.mark.parametrize(
    "body",
    [
        "<head><title>Example</title></head><body>@Example</body>",
        (
            '<head><meta property="og:type" content="profile"><meta property="og:url" '
            'content="/Example"><meta property="profile:username" content="Example">'
            '<meta property="og:description" content="See the profile of Example"></head>'
        ),
        (
            '<head><meta property="og:type" content="profile"><meta property="og:url" '
            'content="/elsewhere"><meta property="og:title" content="Name (@Example)"></head>'
        ),
        (
            '<head><link rel="canonical" href="/Example"><link rel="me" href="https://example.org">'
            '<meta property="og:type" content="website"></head>'
        ),
        (
            '<head><meta property="og:type" content="profile"><meta property="og:url" '
            'content="/Example"><meta property="profile:username" content="other">'
            '<meta property="og:title" content="Display (@Example)"></head>'
        ),
        (
            '<body><script type="application/ld+json">{"@type":"Person","url":"/Example",'
            '"name":"Example","description":"Profile for Example"}</script></body>'
        ),
        (
            '<body><script type="application/ld+json">{"@type":"Organization","url":"/Example",'
            '"name":"Editor","alternateName":"other","sameAs":["https://github.com/Other"]}</script></body>'
        ),
    ],
)
def test_catalog_catchall_or_another_user_is_inconclusive(catalog, body):
    _, res, _ = catalog
    res[_PIN] = (200, "<html>" + body + "</html>", _HTML)
    r = sources.public_profile(_PROFILE)
    assert r["status"] == "unavailable" and not r["links"]


@pytest.mark.parametrize(
    ("status", "headers", "body", "expected"),
    [
        (404, _HTML, "", "not_found"),
        (429, _HTML, "", "unavailable"),
        (200, {"content-type": "application/json"}, "{}", "unavailable"),
        (200, {**_HTML, "content-encoding": "gzip"}, "fake", "unavailable"),
        (200, _HTML, "<title>Verify your age</title>", "unavailable"),
        (200, _HTML, "b" * 530_000, "unavailable"),
        (302, {"location": "https://dev.to/Other"}, "", "unavailable"),
        (302, {"location": "https://dev.to/Example?data=x"}, "", "unavailable"),
        (302, {"location": "https://other.test/Example"}, "", "unavailable"),
        (302, {"location": "https://dev.to:444/Example"}, "", "unavailable"),
    ],
)
def test_catalog_transport_preserves_failures_and_stays_on_target(
    catalog, status, headers, body, expected
):
    req, res, dns = catalog
    res[_PIN] = (status, body, headers)
    r = sources.public_profile(_PROFILE)
    assert r["status"] == expected and not r["links"]
    assert req == [_PIN] and dns == ["dev.to"]


def test_catalog_one_same_profile_redirect_checks_dns_again(catalog):
    req, res, dns = catalog
    res[_PIN] = (301, "", {"location": "/Example/", "set-cookie": "auth=discard"})
    res[_PIN + "/"] = (
        200,
        (
            '<head><meta property="og:type" content="profile">'
            '<meta property="og:url" content="/Example/"><meta property="og:title" '
            'content="Owner (@Example)"><meta property="og:description" '
            'content="Platform link https://github.com/NotAnOwnerField"></head>'
        ),
        _HTML,
    )
    result = sources.public_profile(_PROFILE)
    assert result["name"] == "Owner" and result["links"] == []
    assert result["citation_url"] == _PROFILE + "/"
    assert req == [_PIN, _PIN + "/"] and dns == ["dev.to", "dev.to"]


def test_catalog_private_dns_returns_without_http(service, monkeypatch):
    req, _ = service
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *args, **kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))
        ],
    )
    assert sources.public_profile(_PROFILE)["status"] == "unavailable"
    assert req == []


def test_generic_organization_card_scopes_owner_link_and_bio():
    from osint.profile_catalog_html import _profile_fields

    url = "https://codeberg.org/forgejo"
    fields = _profile_fields(
        b"""<head><meta property="og:type" content="profile">
        <meta property="og:url" content="/forgejo"></head><body><div id="org-info">
        <div class="org-title"><h1>Forgejo</h1></div>
        <div class="render-content">Published bio</div><div class="meta">
        <a rel="me" href="https://forgejo.org">Site</a></div></div>
        <a rel="me" href="https://third.example.org">Other</a></body>""",
        url,
        "forgejo",
    )
    assert fields == {
        "name": "Forgejo",
        "bio": "Published bio",
        "links": [("https://forgejo.org", "rel_me")],
    }
