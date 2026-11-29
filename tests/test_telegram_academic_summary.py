import unittest

from telegram_agata.academic_summary import (
    AcademicBrief,
    build_academic_summary,
    build_course_reports,
    format_academic_summary,
    format_course_reports,
    has_course_reports,
)


def read(items, *, status="success", summary=None, truncated=False):
    return {
        "status": status,
        "retrieved_at": "2026-11-19T22:30:00Z",
        "updated_at": "2026-11-19T20:10:00Z",
        "data": {
            "items": items,
            "summary": summary or {},
            "truncated": truncated,
            "timezone": "Asia/Qyzylorda",
        },
    }


class AcademicSummary(unittest.TestCase):
    def test_courses_from_either_source_and_representative_evidence(self):
        grades = read(
            [
                {"title": "Этюд", "course": "Графика", "score": 0, "maximum": 10},
                {"title": "Проект", "course": "  графика  ", "value": "Зачёт"},
                {"title": "Тест", "course": "Логика", "percent": 57.25},
            ]
        )
        deadlines = read(
            [
                {
                    "title": "Реферат",
                    "course": "История",
                    "due_at": "2026-11-20T04:45:00Z",
                    "state": "unknown",
                },
                {
                    "title": "Заявка",
                    "course": None,
                    "scheduled_for": "2026-11-22",
                    "state": "open",
                },
            ]
        )
        answer = format_academic_summary(grades, deadlines)
        for expected in (
            "• Графика —",
            "0/10 за «Этюд»",
            "• Логика —",
            "57,25% за «Тест»",
            "• История —",
            "«Реферат» — до 20 ноября в 09:45, отметки о сдаче не вижу",
            "• Записи без указанного предмета —",
            "в плане на 22 ноября, без срока сдачи",
            "20 ноября в 01:10 по времени Кызылорды",
            "Посмотрела твои оценки и сроки в LifeOS",
        ):
            self.assertIn(expected, answer)
        self.assertNotIn("средн", answer.lower())
        self.assertEqual(1, answer.count("Портал обновлялся"))
        self.assertIn(
            "Зачёт за «Проект»",
            format_academic_summary(grades, deadlines, course="Графика"),
        )

    def test_explicit_truncation_and_independent_stale_or_inaccessible_sources(self):
        grades = read(
            [{"course": "Анатомия", "title": "Тест", "score": 4}],
            status="stale",
            truncated=True,
            summary={"courses": 12, "available_records": 83},
        )
        deadlines = {
            "status": "unavailable",
            "data": None,
            "detail": "invalid_or_revoked_grant",
        }
        answer = format_academic_summary(grades, deadlines)
        for expected in (
            "Анатомия",
            "об оценках устарели",
            "1 из 83",
            "1 из 12",
            "Сроки сейчас недоступны",
        ):
            self.assertIn(expected, answer)
        self.assertNotIn("invalid_or_revoked", answer)
        answer = format_academic_summary(
            read([], status="empty"),
            read(
                [{"title": "Только в сроках", "course": "Экология"}],
                status="partial",
                truncated=True,
            ),
        )
        for expected in (
            "Экология",
            "Портал показал только часть записей о сроках",
            "пока нет оценок",
        ):
            self.assertIn(expected, answer)

    def test_limits_examples_per_course_and_prioritizes_upcoming_unsubmitted_work(self):
        grades = read(
            [{"title": f"Задание {n}", "course": "Язык", "score": n} for n in range(6)]
        )
        deadlines = read(
            [
                {
                    "title": "Сдано раньше",
                    "course": "Язык",
                    "due_at": "2026-11-20T04:00:00Z",
                    "state": "submitted",
                },
                {
                    "title": "Старый срок",
                    "course": "Язык",
                    "due_at": "2026-11-12T00:00:00Z",
                    "state": "unknown",
                },
                {
                    "title": "Второй срок",
                    "course": "Язык",
                    "due_at": "2026-11-24T00:00:00Z",
                },
                {
                    "title": "Ближайший срок",
                    "course": "Язык",
                    "due_at": "2026-11-21T00:00:00Z",
                },
            ]
        )
        answer = format_academic_summary(grades, deadlines)
        self.assertIn("Ближайший срок", answer)
        self.assertNotIn("Второй срок", answer)
        self.assertNotIn("Сдано раньше", answer)
        scoped = format_academic_summary(grades, deadlines, course="язык")
        self.assertIn("Сдано раньше", scoped)
        missing = format_academic_summary(grades, deadlines, course="Материаловедение")
        self.assertIn("нет записей", missing)
        self.assertNotIn("Задание", missing)

    def test_bilingual_subjects_have_one_compact_line_and_actual_exam_evidence(self):
        pairs = [
            ("Computer Networks", "Компьютерные сети"),
            ("Operating Systems", "Операционные системы"),
            ("Database Management Systems", "Системы управления базами данных"),
            ("Digital Logic Design (lab.)", "Цифровой логический дизайн"),
            ("Kazakh (Russian) Language 1 (C1)", "Казахский (русский) язык 1 (С1)"),
        ]
        grades, tasks = [], []
        for en, ru in pairs:
            grades.extend(
                [
                    {"course": en + " | Teacher", "title": "Практикум", "score": 1},
                    {
                        "course": en + " | Teacher",
                        "title": "Examination",
                        "kind": "exam",
                        "score": 7,
                        "maximum": 10,
                    },
                ]
            )
            tasks.append(
                {"course": ru, "title": "Упражнение", "due_at": "2026-12-01T10:00:00Z"}
            )
        answer = format_academic_summary(
            read(grades, status="stale"), read(tasks, status="stale")
        )
        subjects = [line for line in answer.splitlines() if line.startswith("• ")]
        self.assertEqual(5, len(subjects))
        self.assertEqual(1, answer.count("устарели"))
        self.assertLess(len(answer), 1300)
        for en, ru in pairs:
            line = next(s for s in subjects if s.startswith(f"• {ru} — "))
            self.assertIn("7/10 за экзамен", line)
            self.assertIn("Упражнение", line)
            self.assertNotIn(en, answer)
        self.assertNotIn("Практикум", answer)
        self.assertIn(
            "экзамен",
            format_academic_summary(read(grades), read(tasks), course=pairs[0][0]),
        )

    def test_distinct_teachers_groups_and_language_levels_remain_distinct(self):
        named = [
            "Computer Networks | Taylor",
            "Computer Networks | Smith",
            "Компьютерные сети",
            "Operating Systems | GR-31",
            "Операционные системы",
            "Kazakh (Russian) Language 1 (B2) | Teacher",
            "Казахский (русский) язык 1 (С1)",
        ]
        answer = format_academic_summary(
            read([{"course": name, "title": "Работа", "score": 1} for name in named]),
            read([]),
        )
        self.assertEqual(
            len(named),
            len([line for line in answer.splitlines() if line.startswith("• ")]),
        )

    def test_a_work_titled_report_is_not_a_saved_course_report(self):
        answered = format_academic_summary(
            read(
                [
                    {
                        "title": "Отчёт по практике",
                        "kind": "assignment",
                        "score": True,
                        "course": "Практика",
                    }
                ]
            ),
            read([], status="empty"),
        )
        self.assertIn("оценки за «Отчёт по практике» пока нет", answered)
        self.assertNotIn("твою ведомость", answered)
        self.assertNotIn("True", answered)

    def test_moodle_labels_and_duplicate_values_become_conversational_facts(self):
        grades = read(
            [
                {
                    "course": "Химия",
                    "title": "Calculated grade Register Midterm",
                    "score": 4,
                    "maximum": 5,
                    "percent": 80,
                    "value": "80.00 %",
                },
                {
                    "course": "Этика",
                    "title": "Calculated grade Register Final",
                    "score": 18,
                    "maximum": 20,
                    "percent": 75,
                },
                {
                    "course": "Графика",
                    "title": "Course total",
                    "score": 71,
                    "value": "71.00",
                },
            ]
        )
        work = read(
            [
                {"course": "Химия", "title": "Assignment Endterm", "state": "unknown"},
                {
                    "course": "Этика",
                    "title": "Assignment Final Exam FX",
                    "state": "submitted",
                },
            ]
        )
        answer = format_academic_summary(grades, work)
        for fragment in (
            "• Химия — 4/5 за промежуточный контроль",
            "• Этика — 18/20, 75% за финальный контроль",
            "«задание к экзамену FX» — сдано",
            "• Графика — итог за курс — 71",
        ):
            self.assertIn(fragment, answer)
        for duplicate in (
            "Calculated",
            "Assignment",
            "Register",
            "Endterm",
            "80%",
            "71.00",
            "срок не указан",
        ):
            self.assertNotIn(duplicate, answer)

    def test_structured_facts_preserve_subject_names_with_dashes(self):
        subject = "Алгебра — практикум"
        grades = read(
            [{"course": subject, "title": "Работа — часть 2", "score": 2, "maximum": 4}]
        )
        deadlines = read([], status="empty")
        brief = build_academic_summary(grades, deadlines)
        self.assertIsInstance(brief, AcademicBrief)
        self.assertEqual([(subject, "2/4 за «Работа — часть 2»")], brief.subjects)
        self.assertEqual(format_academic_summary(grades, deadlines), brief.text())
        native = reports([record(subject, final=1)])
        self.assertEqual(subject, build_course_reports(native).subjects[0][0])
        self.assertEqual(
            format_course_reports(native), build_course_reports(native).text()
        )
        for status in ("empty", "unavailable"):
            empty = {"status": status, "data": {"items": []}}
            self.assertEqual([], build_course_reports(empty).subjects)
            self.assertEqual([], build_academic_summary(empty, empty).subjects)


def reports(items, status="success", coverage="complete", truncated=False):
    return {
        "status": status,
        "source": "LifeOS · Moodle course reports",
        "data": {
            "items": items,
            "coverage": coverage,
            "truncated": truncated,
            "timezone": "Asia/Qyzylorda",
        },
    }


def record(course, status="ready", **grades):
    return {
        "course": course,
        "report_status": status,
        "freshness": "current",
        "coverage": "complete",
        "synced_at": "2026-11-20T07:10:00Z",
        "final": None,
        "total": None,
        **grades,
    }


class NativeReports(unittest.TestCase):
    def test_five_subjects_preserve_marks_and_list_statuses_without_detail_fields(self):
        data = reports(
            [
                record(
                    "Computer Networks | Person Private",
                    "reported",
                    final=0,
                    total="B+",
                    registerDetails="unpublished detail",
                    deliveryRecipient="private-id",
                ),
                record("История", "ready", total=79.5),
                record("Логика", "awaiting_exam", total="68 / 95"),
                record("Практикум", "awaiting_grades"),
                record("Этика", "unconfirmed", final=True, total="—"),
            ]
        )
        self.assertTrue(has_course_reports(data))
        answer = format_course_reports(data)
        courses = [line for line in answer.splitlines() if line.startswith("•")]
        self.assertEqual(5, len(courses))
        self.assertLess(len(answer), 660)
        for phrase in (
            "Компьютерные сети — финальный контроль 0, итог за курс B+, отчёт отправлен в Telegram",
            "История — итог за курс 79,5, отчёт готов",
            "Логика — итог за курс 68 / 95, ждём экзамен",
            "Практикум — баллы не указаны, ждём оценки",
            "Этика — баллы не указаны, статус не подтверждён",
            "20 ноября 2026 в 12:10 по времени Кызылорды",
        ):
            self.assertIn(phrase, answer)
        for field in (
            "unpublished detail",
            "private-id",
            "Person Private",
            "%",
            "True",
        ):
            self.assertNotIn(field, answer)
        self.assertEqual(1, answer.count("Портал обновлялся"))
        self.assertEqual(
            answer, format_academic_summary(read([]), read([]), reports=data)
        )

    def test_row_quality_keeps_subjects_with_missing_values_and_per_course_sync(self):
        data = reports(
            [
                record(
                    "Алгебра",
                    freshness="stale",
                    coverage="partial",
                    synced_at="2026-11-18T19:30:00Z",
                ),
                record(
                    "Этика", freshness="unknown", coverage="unknown", synced_at=None
                ),
            ],
            status="partial",
            coverage="partial",
            truncated=True,
        )
        answer = format_course_reports(data)
        algebra = next(
            line for line in answer.splitlines() if line.startswith("• Алгебра")
        )
        for text in ("данные устарели", "данные неполные", "19 ноября 2026 в 00:30"):
            self.assertIn(text, algebra)
        ethics = next(
            line for line in answer.splitlines() if line.startswith("• Этика")
        )
        for text in (
            "свежесть неизвестна",
            "полнота неизвестна",
            "время синхронизации неизвестно",
        ):
            self.assertIn(text, ethics)
        self.assertIn("часть списка предметов", answer)

    def test_matching_uses_same_rows_as_formatter_and_preserves_empty_denied_reasons(
        self,
    ):
        data = reports([record("Operating Systems | Teacher"), record("Математика")])
        for name in (
            "Operating Systems",
            "Операционные системы",
            "Operating Systems | Teacher",
        ):
            self.assertTrue(has_course_reports(data, course=name))
            answer = format_course_reports(data, course=name)
            self.assertIn("• Операционные системы", answer)
            self.assertNotIn("Математика", answer)
        empty = reports([], status="empty")
        denied = {
            "status": "unavailable",
            "data": None,
            "detail": "scope_or_profile_denied",
        }
        for env, expected in [
            (empty, "нет записей"),
            (denied, "нет доступа к ведомости с итогами"),
            (
                {**denied, "detail": "Доступ LifeOS не настроен."},
                "с итогами пока не настроено",
            ),
            (data, "нет подходящих записей"),
        ]:
            self.assertFalse(has_course_reports(env, course="Архитектура"))
            self.assertIn(expected, format_course_reports(env, course="Архитектура"))
            self.assertIn(
                expected,
                format_academic_summary(
                    read([]), read([]), course="Архитектура", reports=env
                ),
            )
        fallback = reports([record("предмет", freshness="stale")], status="stale")
        self.assertIn(
            "Данные устарели", format_course_reports(fallback, course="другой")
        )
