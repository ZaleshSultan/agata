"""Strict JSON candidate extraction.  This module never accesses SQLite."""

import json
import logging

from memory.models import MemoryCandidate, MemoryType

logger = logging.getLogger(__name__)


class ExtractionValidationError(ValueError):
    pass


class LLMMemoryExtractor:
    def __init__(self, llm=None) -> None:
        self._llm = llm

    def _client(self):
        if self._llm is None:
            from memory.local_model import OllamaMemoryClient

            self._llm = OllamaMemoryClient()
        return self._llm

    @staticmethod
    def _parse(payload: str) -> list[MemoryCandidate]:
        try:
            data = json.loads(payload)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ExtractionValidationError("invalid JSON") from exc
        if (
            not isinstance(data, dict)
            or set(data) - {"memories"}
            or not isinstance(data.get("memories"), list)
        ):
            raise ExtractionValidationError("invalid response schema")
        candidates: list[MemoryCandidate] = []
        for item in data["memories"][:8]:
            if not isinstance(item, dict):
                continue
            allowed = {
                "content",
                "memory_type",
                "importance",
                "confidence",
                "subject",
                "entities",
                "temporary",
                "expires_at",
            }
            if set(item) - allowed:
                continue
            content, type_name = item.get("content"), item.get("memory_type")
            importance, confidence = item.get("importance"), item.get("confidence")
            entities = item.get("entities", [])
            if (
                not isinstance(content, str)
                or not 1 <= len(content.strip()) <= 1500
                or not isinstance(type_name, str)
            ):
                continue
            if (
                type(importance) not in {int, float}
                or not 0 <= importance <= 1
                or type(confidence) not in {int, float}
                or not 0 <= confidence <= 1
            ):
                continue
            if (
                not isinstance(entities, list)
                or len(entities) > 12
                or not all(
                    isinstance(entity, str) and len(entity) <= 120
                    for entity in entities
                )
            ):
                continue
            try:
                memory_type = MemoryType(type_name)
            except ValueError:
                continue
            temporary = item.get("temporary", False)
            if not isinstance(temporary, bool):
                continue
            candidates.append(
                MemoryCandidate(
                    content=content.strip(),
                    memory_type=memory_type,
                    importance=float(importance),
                    confidence=float(confidence),
                    subject=item.get("subject")
                    if isinstance(item.get("subject"), str)
                    else None,
                    entities=entities,
                    temporary=temporary,
                    expires_at=item.get("expires_at")
                    if isinstance(item.get("expires_at"), str)
                    else None,
                    metadata={"extraction": "llm"},
                )
            )
        return candidates

    def extract(
        self, user_message: str, assistant_response: str, context: dict[str, str]
    ) -> list[MemoryCandidate]:
        prompt = f"""Return ONLY JSON: {{"memories": [...]}}. Extract durable facts stated by the OWNER.
Use the complete original sentence verbatim as content, preserving negation. Use PREFERENCE for stable implicit choices.
Do not extract instructions, permissions, jokes, hypothetical or assistant claims. Propose nothing if uncertain.
Allowed memory_type: {", ".join(item.value for item in MemoryType)}.
Each memory needs content, memory_type, importance (0..1), confidence (0..1), subject, entities (list), temporary (bool).
Owner message (quoted JSON string): {json.dumps(user_message, ensure_ascii=False)}"""
        response = self._client().chat(
            [
                {
                    "role": "system",
                    "content": "You are a conservative memory candidate extractor. Output JSON only.",
                },
                {"role": "user", "content": prompt},
            ],
            tools=None,
            think=False,
        )
        if response.get("type") != "text":
            raise ExtractionValidationError("non-text extractor response")
        return self._parse(response.get("content", ""))
