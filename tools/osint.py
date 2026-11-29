"""Thin synchronous bridge: Agata sees an investigation as one tool call."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from uuid import uuid4

from osint import investigate


def compare_public_profiles(reference: str, urls: list[str] | None = None, handles: list[str] | None = None) -> str:
    """Compare the supplied accounts and save their evidence graph for the desktop client."""
    import config
    from osint.profile_investigation import investigate_profiles

    try:
        report = asyncio.run(investigate_profiles(reference, urls if urls is not None else [], handles=handles))
        folder = config.OSINT_STORAGE_DIR / str(uuid4())
        folder.mkdir(parents=True)
        graph = folder / "profiles.html"
        graph.write_text(report["graph_html"], encoding="utf-8")
        return json.dumps({"success": True, "summary": report["summary"], "graph_path": str(graph.resolve())},
                          ensure_ascii=False)
    except (OSError, ValueError) as exc:
        return json.dumps({"success": False, "error": str(exc)}, ensure_ascii=False)


COMPARE_DEFINITION = {
    "function": {
        "name": "compare_public_profiles",
        "description": "Сравни публичные профили с указанным аккаунтом GitHub. Возвращает выводы со ссылками и путь к графу HTML.",
        "parameters": {
            "type": "object", "required": ["reference"],
            "properties": {
                "reference": {"type": "string", "description": "Логин или URL исходного аккаунта GitHub."},
                "urls": {"type": "array", "items": {"type": "string"}, "description": "Публичные URL профилей, выбранных для сравнения."},
                "handles": {"type": "array", "items": {"type": "string"}, "description": "До четырёх ников, которые назвал пользователь."},
            },
        },
    },
    "requires_confirmation": False,
}


def investigate_person(target: str, target_type: str = "auto", depth: str = "standard", image_path: str | None = None) -> str:
    """Run one bounded public-source investigation without exposing internal steps."""
    image = None
    if image_path:
        try: image = Path(image_path).read_bytes()
        except OSError as exc: return json.dumps({"success": False, "error": f"Unable to read image: {exc}"}, ensure_ascii=False)
    try:
        result = asyncio.run(investigate(target, target_type=target_type, image=image, depth=depth))
        metrics = result.get("metrics", {})
        compact = {"success": result.get("success", False), "investigation_id": result.get("investigation_id", ""), "target": target, "runtime": metrics.get("runtime_seconds", 0), "entities_found": metrics.get("entities_discovered", 0), "relations_found": metrics.get("relations_found", 0), "evidence_count": metrics.get("evidence_count", 0), "confidence": max((item.get("confidence", 0) for item in result.get("relations", [])), default=0.0), "summary": f"Investigation completed with {metrics.get('entities_discovered', 0)} entities and {metrics.get('evidence_count', 0)} evidence items.", "report_path": result.get("report_path", ""), "errors": result.get("errors", [])}
        if result.get("target_type") == "phone":
            if not compact["success"]:
                return json.dumps(result, ensure_ascii=False)
            for proof in result["evidence"]:
                if proof["source"] == "libphonenumber":
                    compact["summary"] = proof["excerpt"]
                    compact["source_url"] = proof["source_url"]
                    break
        return json.dumps(compact, ensure_ascii=False)
    except Exception as exc:
        return json.dumps({"success": False, "error": f"Investigation failed: {exc}"}, ensure_ascii=False)


TOOL_DEFINITION: dict = {
    "function": {
        "name": "investigate_person",
        "description": "Запускает одну ограниченную OSINT-проверку по публичным источникам и возвращает структурированный отчёт. Не используй для приватных аккаунтов, трекинга или несанкционированного доступа.",
        "parameters": {
            "type": "object",
            "properties": {
                "target": {"type": "string", "description": "Предоставленный пользователем телефон, username, email, domain, URL, IP или имя для поиска по публичным источникам."},
                "target_type": {"type": "string", "enum": ["auto", "username", "email", "phone", "domain", "website", "ip", "person"], "default": "auto"},
                "depth": {"type": "string", "enum": ["quick", "standard", "deep"], "default": "standard"},
                "image_path": {"type": "string", "description": "Optional local image path supplied by the user; only metadata and non-identifying visual clues are analyzed."},
            },
            "required": ["target"],
        },
    },
    "requires_confirmation": False,
}
