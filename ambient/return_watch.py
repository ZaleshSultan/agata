"""Owner-selected entrance for a bounded wait initiated by a fresh room booking."""

LIMIT_SECONDS = 30 * 60


def entrances(profile):
    return [
        c
        for c in profile.get("cameras", [])
        if c.get("id") and c.get("entry_gate") and c.get("consent") is True
    ]


def selected_entrance(profile):
    selected = profile.get("return_watch_camera")
    device = profile.get("return_watch_device")
    return next(
        (
            c
            for c in entrances(profile)
            if c["id"] == selected and (not device or c.get("device_uid") == device)
        ),
        None,
    )


def set_return_watch(store, enabled):
    key, aad = store.token("profile"), "state:profile"
    with store.db(write=True) as db:
        row = db.execute("SELECT body FROM local_state WHERE key=?", (key,)).fetchone()
        profile = store.read(row[0], aad) if row else {}
        if enabled:
            choices = entrances(profile)
            source = selected_entrance(profile)
            if source is None:
                if len(choices) != 1:
                    raise ValueError(
                        "Выбери одну разрешённую камеру входа в локальном профиле."
                    )
                source = choices[0]
            if not any(
                profile.get("sensors", {}).get(r) for r in ("wifi", "bluetooth")
            ):
                raise ValueError(
                    "Для автоматического ожидания сначала привяжи телефон владельца."
                )
            profile["return_watch_camera"] = source["id"]
            profile["return_watch_enabled_at"] = store.clock()
            if source.get("device_uid"):
                profile["return_watch_device"] = source["device_uid"]
            else:
                profile.pop("return_watch_device", None)
        else:
            profile.pop("return_watch_camera", None)
            profile.pop("return_watch_device", None)
            profile.pop("return_watch_enabled_at", None)
        db.execute(
            "INSERT OR REPLACE INTO local_state VALUES (?, ?)",
            (key, store.seal(profile, aad)),
        )
    return profile
