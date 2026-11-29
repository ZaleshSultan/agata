"""Owner-only Hybrid Memory view. Private event records never enter project retrieval."""

from datetime import UTC, datetime

from memory.models import Memory, MemorySource, MemoryType


class AmbientMemory:
    def __init__(self, store, days=7):
        self.store = store
        self.days = days

    def _records(self):
        cutoff = self.store.clock() - self.days * 86400
        return [r for r in self.store.get("private_memory", []) if r["time"] >= cutoff]

    def remember(self, key, content, kind):
        rows = [r for r in self._records() if r["key"] != key]
        rows.append(
            {
                "key": key,
                "text": content[:250],
                "kind": kind.value,
                "time": self.store.clock(),
            }
        )
        self.store.set("private_memory", rows[-150:])

    def prune(self):
        self.store.set("private_memory", self._records())

    def recent(self):
        return [
            Memory(
                None,
                r["text"],
                MemoryType(r["kind"]),
                source=MemorySource.SYSTEM,
                created_at=datetime.fromtimestamp(r["time"], UTC).isoformat(),
                metadata={"scope": "ambient_owner", "export": False},
            )
            for r in reversed(self._records())
        ]

    def observe(self, event):
        if event.type in {
            "camera.disconnected",
            "owner.arrived_home",
            "owner.left_home",
            "vision.scene_changed",
            "vision.object_missing",
            "vision.object_appeared",
        }:
            self.remember(event.id, event.description, MemoryType.EVENT)
        elif event.type == "automation.completed":
            self.remember(
                "rule:" + str(event.data.get("rule_id", event.id)),
                "Проверенный сценарий. " + event.description,
                MemoryType.ROUTINE,
            )
