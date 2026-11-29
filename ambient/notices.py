"""Short-lived, rate-limited notices. Image data never enters the event journal."""

from collections import OrderedDict
from datetime import datetime

SIGNIFICANT = {
    "vision.motion_detected",
    "vision.scene_changed",
    "vision.object_appeared",
    "vision.object_missing",
    "vision.door_opened",
    "vision.door_closed",
    "vision.object_moved",
    "presence.person_detected",
    "presence.person_left",
    "camera.connected",
    "camera.disconnected",
}


class Notices:
    def __init__(self, clock):
        self.clock = clock
        self.pending = OrderedDict()
        self.last_sent = {}

    def add(self, event):
        # Separate connectivity from scene changes so a burst cannot hide a broken camera.
        if event.type == "presence.entry_wait_ready":
            group = "entry_ready"
        elif event.type == "presence.unknown":
            group = "confirmation"
            self.pending.pop("entry_ready", None)
        else:
            group = "camera" if event.type.startswith("camera.") else "scene"
        bucket = self.pending.setdefault(group, [])
        bucket.append(event)
        del bucket[:-32]

    def clear(self):
        self.pending.clear()
        self.last_sent.clear()

    def take(self):
        now = self.clock()
        for group, bucket in list(self.pending.items()):
            bucket[:] = [e for e in bucket if now - 90 <= e.at <= now + 2]
            if not bucket:
                del self.pending[group]
                continue
            if (
                now - bucket[0].at < 2
                or now - self.last_sent.get(group, float("-inf")) < 60
            ):
                continue
            del self.pending[group]
            self.last_sent[group] = now
            if group == "entry_ready":
                return (
                    "Проход свободен. Камера готова. Когда войдёшь в комнату, напиши «Я в комнате».",
                    None,
                )
            if group == "confirmation":
                return (
                    (
                        "У входа обнаружен человек. Если это ты, напиши «Я в комнате»."
                        if bucket[-1].data.get("absence_scope") == "room"
                        else "Вижу признаки присутствия. Если ты вернулся, напиши «Агата, я дома»."
                    ),
                    None,
                )
            descriptions = list(
                dict.fromkeys(f"{e.source} — {e.description}" for e in bucket)
            )
            return "Наблюдение. " + " ".join(descriptions[-5:])[:900], bucket[-1]
        return None


def summarize(events, since):
    if not since:
        return "Период отсутствия ещё не отмечен."
    rows = [e for e in events if e.at >= since and e.type in SIGNIFICANT]
    if not rows:
        return "За этот период в журнале нет подтверждённых значимых событий."
    return "\n".join(
        f"{datetime.fromtimestamp(e.at):%H:%M} · {e.description}" for e in rows[-12:]
    )
