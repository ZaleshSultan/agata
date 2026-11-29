"""Live metadata for the active Windows system media session."""

import asyncio


async def now_playing():
    try:
        from winrt.windows.media.control import (
            GlobalSystemMediaTransportControlsSessionManager,
        )

        async with asyncio.timeout(4):
            manager = (
                await GlobalSystemMediaTransportControlsSessionManager.request_async()
            )
            session = manager.get_current_session()
            if session is None:
                return "empty", "Windows не видит активного медиаплеера."
            properties = await session.try_get_media_properties_async()
            state = session.get_playback_info().playback_status.name
    except (OSError, RuntimeError, ImportError, TimeoutError):
        return "unavailable", "Windows не предоставила сведения о воспроизведении."
    title = " — ".join(
        " ".join(s.split())[:160] for s in (properties.artist, properties.title) if s
    )
    status = {"PLAYING": "Играет", "PAUSED": "На паузе", "STOPPED": "Остановлено"}.get(
        state, "Текущая сессия"
    )
    return "success", f"{status} — {title or 'плеер не передал название'}."


async def native_transport(action):
    """None allows an alternative only when a native write has not been attempted."""
    dispatched = False
    try:
        from winrt.windows.media.control import (
            GlobalSystemMediaTransportControlsSessionManager,
        )

        async with asyncio.timeout(4):
            manager = (
                await GlobalSystemMediaTransportControlsSessionManager.request_async()
            )
            session = manager.get_current_session()
            if not session:
                return None
            commands = {
                "play": session.try_play_async,
                "resume": session.try_play_async,
                "pause": session.try_pause_async,
                "stop": session.try_stop_async,
                "next": session.try_skip_next_async,
                "previous": session.try_skip_previous_async,
                "play_pause": session.try_toggle_play_pause_async,
            }
            command = commands.get(action)
            if not command:
                return None
            before = session.get_playback_info().playback_status.name
            expected = {
                "play": "PLAYING",
                "resume": "PLAYING",
                "pause": "PAUSED",
                "stop": "STOPPED",
                "play_pause": "PAUSED" if before == "PLAYING" else "PLAYING",
            }.get(action)
            dispatched = True
            accepted = await command()
            if accepted and expected:
                for _ in range(4):
                    if session.get_playback_info().playback_status.name == expected:
                        return {
                            "success": True,
                            "verified": True,
                            "backend": "windows_media_session",
                        }
                    await asyncio.sleep(0.15)
            return {
                "success": bool(accepted),
                "verified": False,
                "backend": "windows_media_session",
            }
    except (OSError, RuntimeError, ImportError, TimeoutError):
        return (
            {"success": False, "backend": "windows_media_session"}
            if dispatched
            else None
        )
