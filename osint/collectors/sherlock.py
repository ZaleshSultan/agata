"""Collect candidate public profile URLs with Sherlock."""

from time import perf_counter

from osint.collectors.base import CollectorSpec
from osint.context import InvestigationContext
from osint.limits import BudgetExceeded
from osint.models import (
    AssertionStatus,
    CollectorOutcome,
    Entity,
    EntityType,
    Evidence,
    Observation,
)
from osint.sherlock_lookup import SITES, lookup_username, normalize_username


class SherlockCollector:
    spec = CollectorSpec("sherlock", (EntityType.USERNAME,), priority=15)

    async def collect(
        self, context: InvestigationContext, entity_id: str
    ) -> CollectorOutcome:
        started = perf_counter()
        subject = context.entities[entity_id]
        outcome = CollectorOutcome(self.spec.name, False)
        try:
            if subject.type is not EntityType.USERNAME:
                raise ValueError("Sherlock принимает только ник.")
            username = normalize_username(subject.label or subject.value)
            requested = 4 if context.depth == "quick" else len(SITES)
            count = min(
                requested, context.limits.max_requests - context.budget.requests
            )
            if count < 1:
                raise BudgetExceeded("Исчерпан лимит запросов Sherlock.")
            for _ in range(count):
                context.budget.consume_request()
                outcome.requests += 1
            remaining = (
                context.limits.max_runtime_seconds - context.budget.elapsed_seconds
            )
            rows = await lookup_username(username, max_sites=count, timeout=remaining)
            for row in rows:
                site, url, status = row["site"], row["url"], row["status"]
                if status == "unavailable":
                    outcome.errors.append(f"Sherlock: {site} — источник недоступен.")
                    continue
                if status == "not_checked":
                    outcome.errors.append(
                        f"Sherlock: {site} — время проверки истекло до запроса."
                    )
                    continue
                outcome.success = True
                if status != "possible":
                    continue
                claim = f"{site}: возможное совпадение ника {username}. Принадлежность профиля требует проверки."
                proof = Evidence(
                    claim, url, source=self.spec.name, status=AssertionStatus.POSSIBLE
                )
                profile = Entity(
                    EntityType.SOCIAL,
                    url,
                    site,
                    {"username": username, "platform": site},
                    [proof.id],
                )
                outcome.entities.append(profile)
                outcome.evidence.append(proof)
                outcome.observations.append(
                    Observation(
                        profile.id,
                        claim,
                        AssertionStatus.POSSIBLE,
                        0.35,
                        [proof.id],
                        site,
                    )
                )
        except (ValueError, RuntimeError, OSError) as exc:
            outcome.errors.append(str(exc))
        outcome.elapsed_ms = round((perf_counter() - started) * 1000)
        return outcome
