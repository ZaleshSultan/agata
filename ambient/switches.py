"""Order urgent stop switches across the Telegram and observer processes."""

from filelock import FileLock


def mark_stop(path):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with FileLock(path.parent / "switch.lock", timeout=2):
        path.touch(mode=0o600)


def clear_stop(path, sent_at=None):
    with FileLock(path.parent / "switch.lock", timeout=2):
        if (
            path.exists()
            and sent_at is not None
            and sent_at <= int(path.stat().st_mtime)
        ):
            return False
        path.unlink(missing_ok=True)
        return True
