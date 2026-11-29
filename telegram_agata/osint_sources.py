"""Owner-requested lookups in public sources added from the owner's GitHub stars."""

from datetime import UTC, datetime


def username_summary(counts):
    labels = {
        "possible": "совпадений ника",
        "not_found": "не найден",
        "unavailable": "недоступно",
        "invalid": "ник не поддерживается",
    }
    if counts.get("not_checked"):
        labels["not_checked"] = "не проверено"
    return ", ".join(f"{label} — {counts.get(key, 0)}" for key, label in labels.items())


async def source_reply(command, target, publications=True, *, on_profiles=None):
    from osint import sherlock_lookup, starred_sources

    try:
        if command == "sources":
            return starred_sources.catalog_text(target)
        if command == "phone":
            from osint.phone_lookup import phone_report

            return phone_report(target)
        if command in {"phoneweb", "whatsapp", "publications"}:
            from osint.phone_public_search import public_phone_report

            if command == "whatsapp":
                return await public_phone_report(target, whatsapp=True)
            if command == "publications":
                return await public_phone_report(target, publications=publications)
            return await public_phone_report(target)
        if command == "telegram":
            from osint.telegram_public_post import telegram_reply

            return await telegram_reply(target)
        if command == "site":
            from .site_check import site_reply

            return await site_reply(target)
        if command == "archive":
            from osint.wayback_lookup import archive_reply

            return await archive_reply(target)
        if command == "worldbank":
            from osint.worldbank_lookup import worldbank_reply

            return await worldbank_reply(target)
        if command in {"sherlock", "username", "aliens"}:
            username = sherlock_lookup.normalize_username(target)
            if command == "aliens":
                from osint.aliens_lookup import lookup_alias

                provider = "Aliens Eye"
                rows = await lookup_alias(username)
            else:
                provider = "Sherlock"
                # The owner transport cancels the whole request after six minutes.
                rows = await sherlock_lookup.lookup_username(username, timeout=315)
            counts = {}
            links = {}
            for row in rows:
                status = row["status"]
                counts[status] = counts.get(status, 0) + 1
                if status == "possible":
                    links.setdefault(row["url"], row["site"])
            summary = username_summary(counts)
            heading = (
                f"{provider} · {username} · площадок в проверке: {len(rows)}\n"
                + summary
            )
            if links:
                heading += "\nОдин ник могут использовать разные люди."
            if on_profiles:
                on_profiles(username, provider="aliens" if command == "aliens" else "sherlock",
                            urls=list(links), summary=summary)
            return "\n".join([heading, *(f"{site} — {url}" for url, site in links.items())])
        if command == "quakes" and target:
            return "Для последних землетрясений магнитудой 4,5 и выше напиши /osint quakes."
        kind = "x_post" if command == "post" else command
        rows = await starred_sources.lookup_source(kind, target)
        title = {
            "post": "Публикация в X",
            "news": "Новости",
            "quakes": "Землетрясения за сутки",
        }[command]
        checked = datetime.now(UTC).strftime("%d.%m.%Y %H:%M UTC")
        if not rows:
            return f"{title} · {checked}\nИсточник не вернул совпадений."
        parts = [f"{title} · {checked}"]
        for row in rows:
            # Keep each citation with its finding, including in long Telegram replies.
            item = f"{row['claim'][:1200]}\n{row['source']}"
            if sum(map(len, parts)) + len(item) + 2 * len(parts) > 3600:
                break
            parts.append(item)
        return "\n\n".join(parts)
    except (ValueError, RuntimeError) as exc:
        return str(exc)
