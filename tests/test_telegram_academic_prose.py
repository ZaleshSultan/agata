from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock

from telegram_agata.academic_prose import narrate_academics
from telegram_agata.academic_summary import AcademicBrief
from telegram_agata.auth import ServiceError

BRIEF = AcademicBrief(
    "Посмотрела твою ведомость в LifeOS.",
    [
        ("Астрономия", "83/100 за финальный контроль"),
        ("Ботаника — практика", "83/100 за финальный контроль"),
        ("Латынь", "61/100 за промежуточный контроль"),
    ],
    ["Ведомость обновилась 12 ноября. Данные неполные."],
)


def message(text):
    return [{"type": "message", "content": [{"type": "output_text", "text": text}]}]


class AcademicProseTests(IsolatedAsyncioTestCase):
    async def test_reorders_and_groups_whole_facts(self):
        draft = (
            "Я заглянула в ведомость LifeOS. Начну с [[S2]]: [[F2]]. "
            "А вот что приятно видеть — [[F1]] по [[S1]]."
        )
        provider = Mock(infer=AsyncMock(return_value=message(draft)))
        result = await narrate_academics(provider, "Агата.", BRIEF)
        self.assertIn(
            "Начну с предмета «Латынь»: 61/100 за промежуточный контроль", result
        )
        self.assertIn(
            "83/100 за финальный контроль по предметам «Астрономия» и «Ботаника — практика»",
            result,
        )
        self.assertEqual(result.count("83/100"), 1)
        self.assertTrue(result.endswith(BRIEF.notes[0]))
        self.assertEqual(provider.infer.await_args.kwargs, {"tools": ()})

    async def test_invalid_copy_never_replaces_a_verified_brief(self):
        valid = "Посмотрела ведомость. [[S1]] — [[F1]]. [[S2]] — [[F2]]."
        for draft in (
            valid.replace("[[F1]]", "[[F2]]", 1),
            valid.replace("[[F1]]", "[[F3]]")
            .replace("[[F2]]", "[[F1]]")
            .replace("[[F3]]", "[[F2]]"),
            valid + " До пересдачи 3 дня.",
            valid + " Значит, ты всё сдал.",
            valid + " [[лишнее]]",
            valid.replace("[[S2]] — [[F2]].", ""),
        ):
            with self.subTest(draft=draft):
                provider = Mock(infer=AsyncMock(return_value=message(draft)))
                self.assertEqual(
                    await narrate_academics(provider, "", BRIEF), BRIEF.text()
                )

    async def test_unavailable_inference_and_unexpected_tool_call_keep_facts(self):
        providers = [
            Mock(infer=AsyncMock(side_effect=error))
            for error in (ServiceError("usage_limit"), TimeoutError())
        ]
        providers.append(
            Mock(infer=AsyncMock(return_value=[{"type": "function_call"}]))
        )
        for provider in providers:
            self.assertEqual(await narrate_academics(provider, "", BRIEF), BRIEF.text())

    async def test_familiar_course_names_are_inflected_together(self):
        brief = AcademicBrief(
            "Посмотрела оценки в LifeOS.",
            [
                ("Компьютерные сети", "8/10 за практику"),
                ("Операционные системы", "8/10 за практику"),
            ],
            [],
        )
        provider = Mock(
            infer=AsyncMock(
                return_value=message("Заглянула в LifeOS. По [[S1]] у тебя [[F1]].")
            )
        )
        self.assertEqual(
            await narrate_academics(provider, "", brief),
            "Заглянула в LifeOS. По компьютерным сетям и операционным системам у тебя 8/10 за практику.",
        )
