from datetime import datetime, timedelta, timezone

import pytest

from app.core.config import settings
from app.services.callback_service import callback_service
from app.services.execution_log_service import execution_log_service
from app.services.redis_service import _memory_fallback, sync_redis_service
from app.services.submission_processor import submission_processor
from app.worker.celery_app import celery_app
from app.worker.tasks.submission_tasks import process_submission_task


@pytest.fixture(autouse=True)
def _eager_celery(monkeypatch):
    _memory_fallback._kv.clear()
    _memory_fallback._lists.clear()
    prev_eager = celery_app.conf.task_always_eager
    prev_propagates = celery_app.conf.task_eager_propagates
    celery_app.conf["task_always_eager"] = True
    celery_app.conf["task_eager_propagates"] = False
    monkeypatch.setattr(sync_redis_service, "_get_client", lambda: None)
    monkeypatch.setattr(execution_log_service, "write_run_log", lambda **kwargs: False)
    monkeypatch.setattr(callback_service, "send_submission_result", lambda result: False)
    try:
        yield
    finally:
        celery_app.conf["task_always_eager"] = prev_eager
        celery_app.conf["task_eager_propagates"] = prev_propagates


def _base_payload(**overrides) -> dict:
    now = datetime.now(timezone.utc)
    payload = {
        "event_id": "evt-celery-001",
        "submission_id": "sub-c-1",
        "attempt_id": "att-c-1",
        "assessment_id": "asm-c-1",
        "question_id": "q-c-1",
        "student_id": "stu-c-1",
        "tenant_id": "ten-c-1",
        "type": "MCQ",
        "submitted_at": now.isoformat(),
        "deadline_at": (now + timedelta(minutes=10)).isoformat(),
        "grace_period_seconds": 30,
        "selected_option_ids": ["B"],
        "correct_option_ids": ["B"],
    }
    payload.update(overrides)
    return payload


def test_celery_mcq_grading_and_worker_idempotency():
    payload = _base_payload(event_id="evt-celery-mcq-1")
    first = process_submission_task.apply(args=[payload]).get()
    assert first["status"] == "COMPLETED"
    assert first["score"] == 100.0
    assert first["passed"] is True
    assert first["is_late"] is False

    # Redelivery of same event_id is skipped idempotently at worker level
    second = process_submission_task.apply(args=[payload]).get()
    assert second["status"] == "DUPLICATE_SKIPPED"
    assert second["duplicate"] is True


def test_celery_server_side_deadline_rejects_late_submission():
    now = datetime.now(timezone.utc)
    late_payload = _base_payload(
        event_id="evt-celery-late-1",
        submitted_at=(now + timedelta(minutes=5)).isoformat(),
        deadline_at=now.isoformat(),
        grace_period_seconds=30,
    )
    result = process_submission_task.apply(args=[late_payload]).get()
    assert result["status"] == "LATE_REJECTED"
    assert result["is_late"] is True
    assert result["score"] == 0.0
    assert result["passed"] is False


def test_celery_simulation_ui_and_sql_evaluation():
    # Simulation with syntax error
    bad_sim = _base_payload(
        event_id="evt-sim-bad",
        type="SIMULATION",
        selected_option_ids=None,
        correct_option_ids=None,
        language="python",
        source_code="def broken(:\n    pass",
    )
    bad_sim_res = process_submission_task.apply(args=[bad_sim]).get()
    assert bad_sim_res["status"] == "COMPLETED"
    assert bad_sim_res["passed"] is False
    assert bad_sim_res["score"] == 0.0

    # UI task with acceptance criteria match
    ui_payload = _base_payload(
        event_id="evt-ui-ok",
        type="UI_TASK",
        selected_option_ids=None,
        correct_option_ids=None,
        jsx_code="<div className='md:grid-cols-3'><button aria-pressed='true'>Go</button></div>",
        acceptance_criteria=["md:grid-cols-3", "aria-pressed"],
    )
    ui_res = process_submission_task.apply(args=[ui_payload]).get()
    assert ui_res["score"] == 100.0
    assert ui_res["passed"] is True

    # SQL task rejecting dangerous DDL
    bad_sql = _base_payload(
        event_id="evt-sql-drop",
        type="SQL_TASK",
        selected_option_ids=None,
        correct_option_ids=None,
        sql_query="DROP TABLE users;",
        expected_keywords=["SELECT", "GROUP BY"],
    )
    bad_sql_res = process_submission_task.apply(args=[bad_sql]).get()
    assert bad_sql_res["passed"] is False
    assert bad_sql_res["score"] == 0.0

    # Valid SQL task
    good_sql = _base_payload(
        event_id="evt-sql-ok",
        type="SQL_TASK",
        selected_option_ids=None,
        correct_option_ids=None,
        sql_query="SELECT dept, COUNT(*) FROM submissions GROUP BY dept;",
        expected_keywords=["SELECT", "GROUP BY"],
    )
    good_sql_res = process_submission_task.apply(args=[good_sql]).get()
    assert good_sql_res["passed"] is True
    assert good_sql_res["score"] == 100.0


def test_celery_exhausted_retries_push_to_dlq(monkeypatch):
    monkeypatch.setattr(settings, "CELERY_RETRY_BACKOFF_BASE_SECONDS", 0)
    monkeypatch.setattr(
        submission_processor,
        "process",
        lambda payload: (_ for _ in ()).throw(RuntimeError("Simulated transient processor failure")),
    )

    payload = _base_payload(event_id="evt-dlq-exhaust-1")
    with pytest.raises(RuntimeError, match="Simulated transient processor failure"):
        process_submission_task.apply(args=[payload]).get()

    dlq_items = _memory_fallback.lrange(settings.DLQ_REDIS_KEY, 10)
    assert len(dlq_items) == 1
    assert "evt-dlq-exhaust-1" in dlq_items[0]
