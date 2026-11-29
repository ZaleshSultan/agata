import unittest
from unittest.mock import AsyncMock, Mock

from telegram_agata.next_class import next_class_answer, next_class_request


def timetable(
    day, *items, status=None, zone="Asia/Qyzylorda", stamp="2026-11-27T18:45:00Z"
):
    return {
        "status": status or ("success" if items else "empty"),
        "retrieved_at": stamp,
        "data": {"date": day, "timezone": zone, "items": list(items)},
    }


def lesson(name, at):
    return {"title": name, "starts_at": at}


class NextClass(unittest.IsolatedAsyncioTestCase):
    def test_recognizes_personal_requests_and_preserves_other_intents(self):
        for q in [
            "Какая у меня ближайшая пара?",
            "Во сколько начинается моя следующая пара?",
            "Подскажи, какое занятие у меня дальше?",
            "Ответь голосом, когда следующий урок?",
        ]:
            self.assertEqual("upcoming", next_class_request(q))
        self.assertEqual(
            "завтра", next_class_request("Какая у меня завтра ближайшая пара?")
        )
        for q in [
            "Какая ближайшая пара по фото?",
            "Когда ближайшая пара у друга?",
            "Объясни выражение «ближайшая пара»",
            "Сколько стоит следующая пара обуви?",
            "Какая пара дальше и как к ней подготовиться?",
        ]:
            self.assertIsNone(next_class_request(q))

    async def ask(self, *answers, request="upcoming"):
        registry = Mock()
        registry.call = AsyncMock(side_effect=answers)
        answer = await next_class_answer(registry, request)
        return answer, [
            c.args[1].get("date")
            if c.args[1]["operation"] == "schedule"
            else "calendar"
            for c in registry.call.await_args_list
        ]

    async def test_friday_evening_through_monday_and_exact_coverage_limit(self):
        days = ["2026-11-27", "2026-11-28", "2026-11-29", "2026-11-30"]
        schedule = [timetable(day) for day in days]
        answer, dates = await self.ask(*schedule)
        self.assertEqual([None, *days[1:]], dates)
        self.assertIn("27.11.2026–30.11.2026", answer)
        self.assertIn("предстоящих пар", answer)
        schedule[-1] = timetable(days[-1], lesson("Алгебра", "2026-11-30T07:20:00Z"))
        answer, _ = await self.ask(*schedule)
        self.assertIn("Алгебра, 30.11.2026 в 12:20", answer)

    async def test_stale_or_partial_data_cannot_establish_the_nearest_class(self):
        for status, word in [("stale", "устарели"), ("partial", "неполны")]:
            answer, dates = await self.ask(
                timetable("2026-11-27", status=status),
                {"status": "empty", "data": {"items": []}},
            )
            self.assertEqual([None, "calendar"], dates)
            self.assertIn(word, answer)
            self.assertIn("подтвердить не могу", answer)
            answer, _ = await self.ask(
                timetable(
                    "2026-11-27", lesson("Курс", "2026-11-27T23:50"), status=status
                )
            )
            self.assertIn("В расписании указано — Курс", answer)
            self.assertIn("подтвердить не могу", answer)
        incomplete = timetable(
            "2026-11-27",
            lesson("Ошибка", "2026-11-27"),
            lesson("Доступная строка", "2026-11-27T23:50"),
        )
        answer, _ = await self.ask(incomplete)
        self.assertIn("неполны", answer)
        broken = {"status": "unavailable", "data": None}
        answer, dates = await self.ask(timetable("2026-11-27"), broken)
        self.assertEqual([None, "2026-11-28"], dates)
        self.assertIn("Не удалось прочитать 28.11.2026", answer)

    async def test_missing_daily_timetable_rechecks_an_actual_confirmed_teaching_period(
        self,
    ):
        current = timetable("2026-11-27", status="unavailable")
        current["detail"] = "На выбранную дату нет подтверждённого расписания."
        term = {
            "kind": "calendar_period",
            "period": "teaching",
            "status": "confirmed",
            "starts_on": "2027-01-11",
            "ends_on": "2027-04-01",
        }
        calendar = {
            "status": "partial",
            "data": {
                "items": [
                    dict(term, starts_on="2027-01-03", period="exams"),
                    dict(term, starts_on="2027-01-02", status="draft"),
                    dict(term, starts_on="2027-03-03"),
                    term,
                ]
            },
        }
        answer, calls = await self.ask(
            current,
            calendar,
            timetable("2027-01-11"),
            timetable("2027-01-12", lesson("Физика", "2027-01-12T09:00")),
        )
        self.assertEqual([None, "calendar", "2027-01-11", "2027-01-12"], calls)
        for text in (
            "Ближайшая найденная пара",
            "Более ранние пары подтвердить не удалось",
            "Физика, 12.01.2027 в 09:00",
            "календаре LifeOS",
            current["detail"],
            "27.11.2026, 11.01.2027–12.01.2027",
        ):
            self.assertIn(text, answer)

    async def test_denied_schedule_and_explicit_day_do_not_trigger_a_calendar_read(
        self,
    ):
        for reason in (
            "invalid_or_revoked_grant",
            "scope_or_profile_denied",
            "connection_failed",
        ):
            answer, calls = await self.ask(
                {"status": "unavailable", "data": None, "detail": reason}
            )
            self.assertEqual([None], calls)
            self.assertIn("Ближайшую пару подтвердить не могу", answer)
        answer, calls = await self.ask(
            timetable("2026-11-27", status="unavailable"), request="сегодня"
        )
        self.assertEqual([None], calls)
        self.assertIn("за 27.11.2026 недоступны", answer)

    async def test_midnight_crossing_and_explicit_days_use_owner_timezone(self):
        # The read began before midnight and returned after midnight in Tokyo.
        kwargs = {"zone": "Asia/Tokyo", "stamp": "2026-12-31T15:00:00Z"}
        yesterday = timetable("2026-12-31", **kwargs)
        today = timetable("2027-01-01", lesson("Первая", "2027-01-01T00:00"), **kwargs)
        answer, dates = await self.ask(yesterday, today)
        self.assertEqual([None, "2027-01-01"], dates)
        self.assertIn("01.01.2027 в 00:00", answer)
        answer, dates = await self.ask(
            today, timetable("2027-01-02", **kwargs), request="завтра"
        )
        self.assertEqual([None, "2027-01-02"], dates)
        self.assertIn("за 02.01.2027", answer)
        answer, dates = await self.ask(
            timetable("2027-01-01", **kwargs), request="сегодня"
        )
        self.assertEqual([None], dates)
        self.assertIn("за 01.01.2027", answer)

    async def test_profile_zone_and_fetched_time_are_required(self):
        for response in [
            timetable("2026-11-27", zone="missing"),
            timetable("2026-11-27", stamp="2026-11-27T23:45"),
        ]:
            answer, dates = await self.ask(response)
            self.assertEqual([None], dates)
            self.assertIn("Не удалось подтвердить", answer)
