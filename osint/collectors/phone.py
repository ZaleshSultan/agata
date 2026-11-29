"""Look up the supplied phone number in the local numbering-plan metadata."""

from time import perf_counter

from osint.collectors.base import CollectorSpec
from osint.context import InvestigationContext
from osint.models import CollectorOutcome, Entity, EntityType, Evidence, Observation


class PhoneCollector:
    spec = CollectorSpec("phone", (EntityType.PHONE,), cost=0)

    async def collect(self, context: InvestigationContext, entity_id: str) -> CollectorOutcome:
        from osint.phone_lookup import SOURCE_URL, format_phone_details, phone_details

        started = perf_counter()
        subject = context.entities[entity_id]
        try:
            details = phone_details(subject.label or subject.value)
        except (ValueError, RuntimeError) as exc:
            return CollectorOutcome(self.spec.name, False, errors=[str(exc)])

        report = format_phone_details(details)
        proof = Evidence("Проверка по справочнику телефонной нумерации.", SOURCE_URL, excerpt=report, source="libphonenumber")
        phone = Entity(EntityType.PHONE, subject.value, attributes=details, evidence_ids=[proof.id])
        observation = Observation(subject.id, report, evidence_ids=[proof.id], source=proof.source)
        return CollectorOutcome(
            self.spec.name, True,
            entities=[phone], evidence=[proof], observations=[observation],
            elapsed_ms=round((perf_counter() - started) * 1000),
        )
