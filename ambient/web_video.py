"""Play public web media in an isolated visible browser and verify the requested episode."""

from __future__ import annotations

import asyncio
import contextlib
import re
import tempfile
from urllib.parse import urlsplit

from playwright.async_api import Error as BrowserError
from playwright.async_api import async_playwright

from .video_network import PublicVideoProxy


class VideoUnavailable(Exception):
    pass


def _origin(url):
    parts = urlsplit(url)
    return parts.hostname or ""


def episode_path(path, season, episode):
    """Return the show's URL prefix when a URL explicitly identifies this episode."""
    expression = (
        rf"/(?:{season}-sezon|season[-/]0*{season})/"
        rf"(?:{episode}-seriya|episode[-/]0*{episode})(?:\.html?)?/?$"
    )
    match = re.search(expression, path, re.IGNORECASE)
    return path[: match.start()] if match else None


def episode_label(text, numbers):
    season, episode = numbers
    patterns = (
        rf"(?<!\w)s0*{season}e0*{episode}(?!\d)",
        rf"(?<!\d)0*{season}\s*(?:сезон\w*|season)\s*[,·:–—/\s-]*0*{episode}\s*сери\w*",
        rf"(?:сезон|season)\s*0*{season}\s*[,·:–—/\s-]*(?:серия|эпизод|episode)\s*0*{episode}(?!\d)",
    )
    return any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns)


def choose_episode(page_url, links, season, episode):
    catalog = urlsplit(page_url)
    # Require the same series even when a page links to recommended series.
    base = re.sub(
        r"/(?:\d+-sezon|season[-/]\d+)(?:/(?:\d+-seriya|episode[-/]\d+))?/?$",
        "",
        catalog.path.rstrip("/"),
        flags=re.IGNORECASE,
    ).rstrip("/")
    found = []
    for link in links:
        url = link["href"]
        parts = urlsplit(url)
        if parts.scheme not in {"http", "https"} or parts.netloc != catalog.netloc:
            continue
        if parts.path == catalog.path and parts.query == catalog.query:
            continue
        prefix = episode_path(parts.path, season, episode)
        if (
            prefix is not None
            and prefix.rstrip("/") == base
            or (
                base
                and parts.path.rstrip("/").startswith(base + "/")
                and episode_label(link.get("label", ""), (season, episode))
            )
        ):
            found.append(url)
    unique = set(found)
    return unique.pop() if len(unique) == 1 else None


async def verify_episode_page(page, season, episode):
    heading = await page.title()
    h1 = await page.locator("h1").all_text_contents()
    return episode_label(" ".join([heading, *h1]), (season, episode))


# Some embedded series players expose accessible selects with numeric options. Labels or
# option text must identify season/episode independently; a dubbing select is never used.
async def _episode_select(frame, unit, number):
    term = "сезон|season" if unit == "season" else "сери[яи]|эпизод|episode"
    selects = frame.locator("select:visible")
    for select in (await selects.all())[:16]:
        data = await select.evaluate(
            """s => ({
                label: [s.name,s.id,s.getAttribute('aria-label'),s.title,
                    ...Array.from(s.labels || [], l=>l.textContent)].join(' '),
                options: Array.from(s.options, o=>({label:o.text.trim(), value:o.value}))
            })"""
        )
        hint = re.search(term, data["label"], re.IGNORECASE) is not None
        candidates = []
        for option in data["options"]:
            text = option["label"]
            if re.fullmatch(
                rf"(?:0*{number}\s*(?:{term})|(?:{term})\s*0*{number})(?:\s*[-:–—].*)?",
                text,
                re.IGNORECASE,
            ) or (hint and re.fullmatch(rf"0*{number}", text)):
                candidates.append(option["value"])
        if len(candidates) == 1:
            selected = await select.input_value(timeout=1800)
            if selected != candidates[0]:
                await select.select_option(value=candidates[0], timeout=1800)
            return (select, candidates[0]), selected != candidates[0]
    return None


async def _eligible_frame(page, frame):
    if frame == page.main_frame:
        return True
    # Follow frame ancestry to reject invisible embeds, ad slots and unrelated widgets.
    nearest = frame
    while nearest.parent_frame:
        el = await nearest.frame_element()
        eligible = await el.evaluate(
            """f => {
                const r=f.getBoundingClientRect(), attr=[f.title,f.id,f.className,f.src].join(' ');
                if (!r.width || r.width<180 || r.height<100 ||
                    /doubleclick|adserver|banner|recaptcha/i.test(attr)) return false;
                return !!f.closest('.player,.video-player,#player,[class*="player" i]') ||
                    /player|embed|video|rutube|youtube|vkvideo/i.test(attr);
            }"""
        )
        if not eligible:
            return False
        nearest = nearest.parent_frame
    return True


async def select_episode(page, season, episode):
    if await verify_episode_page(page, season, episode):
        return None
    links = await page.locator("a[href]").evaluate_all(
        """a => a.slice(0,2500).map(l=>({href:l.href,label:l.textContent.trim()}))"""
    )
    target = choose_episode(page.url, links, season, episode)
    if target:
        await navigate(page, target)
        if await verify_episode_page(page, season, episode):
            return None
        raise VideoUnavailable("episode_unconfirmed")
    deadline = asyncio.get_running_loop().time() + 8
    while asyncio.get_running_loop().time() < deadline:
        for frame in list(page.frames)[:16]:
            try:
                if not await _eligible_frame(page, frame):
                    continue
                prior = await frame.locator("video").evaluate_all(
                    "els=>els.map(v=>v.currentSrc).filter(Boolean)"
                )
                season_control = await _episode_select(frame, "season", season)
                if season_control:
                    for _ in range(7):
                        ep_control = await _episode_select(frame, "episode", episode)
                        if ep_control:
                            changed = season_control[1] or ep_control[1]
                            return (
                                frame,
                                (season_control[0], ep_control[0]),
                                prior if changed else (),
                            )
                        await asyncio.sleep(0.25)
            except BrowserError:
                continue
        await asyncio.sleep(0.35)
    raise VideoUnavailable("episode_unconfirmed")


async def navigate(page, url):
    response = await page.goto(url, wait_until="domcontentloaded", timeout=18000)
    title = (await page.title()).casefold()
    if (response and response.status in (401, 403, 429, 451)) or any(
        v in title
        for v in ("just a moment", "один момент", "access denied", "доступ ограничен")
    ):
        raise VideoUnavailable("site_access_required")
    if response and response.status >= 400:
        raise VideoUnavailable("media_page_unavailable")
    return (
        response.headers.get("content-type", "").split(";")[0].strip().lower()
        if response
        else ""
    )


def regional_denial(text):
    return bool(
        re.search(
            r"(?:недоступ(?:ен|но|на)|заблокирован[ао]?|недоступно для просмотра)"
            r"\s+(?:для просмотра\s+)?в\s+ваш(?:ем регионе|ей стране)"
            r"|(?:unavailable|not (?:available|allowed)|blocked)\s+in your (?:country|region)",
            text,
            re.IGNORECASE,
        )
    )


_SAMPLE = """(v, directAudio) => {
    const ad = v.closest('.ad-showing,.video-ads,aside,footer,.trailer,[class*="ima-ad"],[data-ad-playing="true"]') ||
        Array.from(document.querySelectorAll('.ytp-ad-player-overlay,.vast-overlay,.ima-ad-container,[id*="vast" i],[data-ad-playing="true"]'))
             .some(n=>n.getBoundingClientRect().width>0 && n.getBoundingClientRect().height>0);
    const r=v.getBoundingClientRect();
    const nativeAudio = directAudio && v.controls && v.currentSrc &&
        v.currentSrc.split('#')[0]===location.href.split('#')[0];
    return {ad:!!ad, visible:r.width>=150 && r.height>=(nativeAudio ? 16 : 90) && getComputedStyle(v).visibility!=='hidden',
            src:v.currentSrc,t:v.currentTime, paused:v.paused,ended:v.ended,
            ready:v.readyState, seeking:v.seeking, decoded:directAudio ? !!nativeAudio : !!v.videoWidth};
}"""


async def _play_button(frame):
    buttons = frame.locator(
        ".vjs-big-play-button:visible,.plyr__control--overlaid:visible,"
        "#player-container > #pjs-plug-player-container:visible,"
        ".ytp-large-play-button:visible,.jw-display-icon-container .jw-icon-display:visible,"
        "button[aria-label='Play' i]:visible,button[aria-label='Воспроизвести' i]:visible,"
        "button[aria-label='Смотреть' i]:visible"
    )
    if await buttons.count() == 1:
        await buttons.click(timeout=1500)
        return True
    return False


async def _verified_video(
    page, *, selected_frame=None, prior_sources=(), direct_audio=False
):
    deadline = asyncio.get_running_loop().time() + 24
    attempted = set()
    while asyncio.get_running_loop().time() < deadline:
        frames = [page.main_frame] if direct_audio else list(page.frames)[:24]
        for frame in frames:
            try:
                if selected_frame is not None:
                    ancestor = frame
                    while ancestor and ancestor != selected_frame:
                        ancestor = ancestor.parent_frame
                    if ancestor is None:
                        continue
                if not await _eligible_frame(page, frame):
                    continue
                candidates = []
                selector = (
                    "audio[controls]:visible,video[controls]:visible"
                    if direct_audio
                    else "video:visible"
                )
                for video in (await frame.locator(selector).all())[:8]:
                    state = await video.evaluate(_SAMPLE, direct_audio, timeout=1500)
                    if (
                        state["visible"]
                        and not state["ad"]
                        and state["src"] not in prior_sources
                    ):
                        candidates.append(video)
                if len(candidates) > 1:
                    continue
                if not candidates:
                    notice = await frame.locator("body").evaluate(
                        "el=>el.innerText.slice(0,1200)", timeout=1200
                    )
                    if regional_denial(notice):
                        raise VideoUnavailable("media_region_restricted")
                    if frame not in attempted and await _play_button(frame):
                        attempted.add(frame)
                    continue
                video = candidates[0]
                state = await video.evaluate(_SAMPLE, direct_audio, timeout=1500)
                if state["paused"]:
                    # Fire play without waiting on a stalled stream; sample the same DOM node.
                    await video.evaluate("v=>{v.play().catch(()=>{});}", timeout=1500)
                    if frame not in attempted and await _play_button(frame):
                        attempted.add(frame)
                element = await video.element_handle(timeout=1500)
                try:
                    before = await element.evaluate(_SAMPLE, direct_audio)
                    await asyncio.sleep(1.1)
                    after = await element.evaluate(_SAMPLE, direct_audio)
                finally:
                    await element.dispose()
                if (
                    before["src"]
                    and before["src"] == after["src"]
                    and not before["ad"]
                    and not after["ad"]
                    and not after["paused"]
                    and not after["ended"]
                    and not after["seeking"]
                    and after["visible"]
                    and after["decoded"]
                    and after["ready"] >= 2
                    and 0.12 < after["t"] - before["t"] <= 5
                ):
                    return round(after["t"], 2)
            except BrowserError:
                if page.is_closed():
                    raise VideoUnavailable("player_closed") from None
        await asyncio.sleep(0.35)
    raise VideoUnavailable("web_playback_unconfirmed")


class _Player:
    def __init__(self):
        self.proxy = PublicVideoProxy()
        self.profile = tempfile.TemporaryDirectory(
            prefix="agata-player-", ignore_cleanup_errors=True
        )
        self.context = self.driver = None
        self.closed = False

    async def open(self, headless, muted, url):
        import config
        from browser.adblock import launch_options

        from .media_request import public_http_url

        if not config.BROWSER_ENABLED:
            raise VideoUnavailable("browser_disabled")
        self.driver = await async_playwright().start()
        options = launch_options()
        args = list(options.get("args", ())) + [
            "--autoplay-policy=no-user-gesture-required",
            "--disable-quic",
            "--force-webrtc-ip-handling-policy=disable_non_proxied_udp",
        ]
        if muted:
            args.append("--mute-audio")
        self.context = await self.driver.chromium.launch_persistent_context(
            self.profile.name,
            **{**options, "args": args},
            headless=config.BROWSER_HEADLESS if headless is None else headless,
            proxy=await self.proxy.start(),
            accept_downloads=False,
        )
        page = (
            self.context.pages[0]
            if self.context.pages
            else await self.context.new_page()
        )
        allowed = {_origin(url)}

        async def route(request_route):
            req = request_route.request
            if req.is_navigation_request():
                try:
                    frame = req.frame
                    if frame.page != page:
                        return await request_route.abort()
                    if frame == page.main_frame:
                        if not public_http_url(req.url):
                            return await request_route.abort()
                        origin = _origin(req.url)
                        if origin not in allowed:
                            if (
                                req.redirected_from
                                and _origin(req.redirected_from.url) in allowed
                            ):
                                allowed.add(origin)
                            else:
                                return await request_route.abort()
                except BrowserError:
                    return await request_route.abort()
            await request_route.continue_()

        await self.context.route("**/*", route)
        page.on("popup", lambda new: asyncio.create_task(new.close()))
        page.on("dialog", lambda dialog: asyncio.create_task(dialog.dismiss()))
        return page

    async def close(self):
        if self.closed:
            return
        self.closed = True
        if self.context:
            with contextlib.suppress(BrowserError):
                await self.context.close()
        if self.driver:
            with contextlib.suppress(BrowserError):
                await self.driver.stop()
        await self.proxy.close()
        self.profile.cleanup()


_current_player = None


async def play_url(
    url,
    *,
    season=None,
    episode=None,
    kinogo_query=None,
    headless=None,
    muted=False,
    close_after_verify=False,
):
    """Keep the visible verified player alive. Failed and test sessions are released."""
    import config

    from .media_request import public_http_url

    global _current_player
    if not public_http_url(url):
        return {"ok": False, "detail": "invalid_media_url"}
    if (season is None) != (episode is None) or any(
        type(n) is not int or not 1 <= n <= 9999
        for n in (season, episode)
        if n is not None
    ):
        return {"ok": False, "detail": "invalid_episode"}
    player = _Player()
    kept = False
    try:
        async with asyncio.timeout(78):
            page = await player.open(headless, muted, url)
            direct_audio = False
            if kinogo_query:
                from .kinogo import KinogoSearchError, search_kinogo_page

                try:
                    target = await search_kinogo_page(
                        page,
                        kinogo_query,
                        interactive=not (
                            config.BROWSER_HEADLESS if headless is None else headless
                        ),
                    )
                except KinogoSearchError as exc:
                    raise VideoUnavailable(exc.reason) from exc
                await navigate(page, target)
            else:
                content_type = await navigate(page, url)
                direct_audio = episode is None and content_type.startswith("audio/")
            controls = None
            if episode is not None:
                controls = await select_episode(page, season, episode)
            expected_url = page.url
            if controls:
                selected_frame, choices, prior_sources = controls
                seconds = await _verified_video(
                    page, selected_frame=selected_frame, prior_sources=prior_sources
                )
            else:
                seconds = await _verified_video(page, direct_audio=direct_audio)
            if page.url.split("#")[0] != expected_url.split("#")[0]:
                raise VideoUnavailable("media_page_changed")
            if episode is not None:
                if controls:
                    for control, expected in choices:
                        if await control.input_value(timeout=1500) != expected:
                            raise VideoUnavailable("episode_unconfirmed")
                elif not await verify_episode_page(page, season, episode):
                    raise VideoUnavailable("episode_unconfirmed")
            if not close_after_verify:
                old, _current_player = _current_player, player
                if old:
                    await old.close()
                page.once("close", lambda _: asyncio.create_task(player.close()))
                kept = True
            return {"ok": True, "detail": "verified", "position_seconds": seconds}
    except VideoUnavailable as exc:
        return {"ok": False, "detail": str(exc)}
    except (BrowserError, OSError, TimeoutError, ValueError):
        return {"ok": False, "detail": "web_player_unavailable"}
    finally:
        if not kept:
            await player.close()
