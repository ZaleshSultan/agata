from datetime import datetime, timedelta, timezone

from telegram_agata.planning import planning_query, select_items


def test_personal_questions_select_typed_routes():
    for question, operation in [
        ("Что происходит с моими проектами?", "projects"),
        ("Какие задачи я ещё не выполнил?", "tasks"),
        ("Я сохранил степендию?", "academic_results"),
        ("Когда у меня следующая тренировка?", "workout_plan"),
        ("Проверь состояние LifeOS", "sources"),
    ]:
        assert planning_query(question, None) == ({"operation": operation}, False)


def test_nearby_deadlines_and_academic_result_use_evidence_from_the_response():
    now = datetime.now(timezone.utc)
    def due(days):
        return (now + timedelta(days=days)).isoformat()

    result = {"status": "stale", "data": {"items": [
        {"title": "Later", "due_at": due(3)}, {"title": "Earlier", "due_at": due(1)},
        {"title": "Old", "due_at": due(-1)}, {"title": "Done", "due_at": due(2), "state": "submitted"},
    ]}}
    selected = select_items(result, "deadlines", "Какие ближайшие дедлайны?")
    assert [r["title"] for r in selected["data"]["items"]] == ["Earlier", "Later"]
    assert selected["status"] == "stale"
    grades = {"status": "partial", "data": {"items": [{"kind": "gpa", "title": "Итог семестра", "value": 3.7}]}}
    assert select_items(grades, "academic_results", "Мой GPA?")["data"]["items"] == grades["data"]["items"]
    scholarship = select_items(grades, "academic_results", "Я сохранил стипендию?")
    assert scholarship["data"]["items"] == [] and "подтверждённого" in scholarship["detail"]
