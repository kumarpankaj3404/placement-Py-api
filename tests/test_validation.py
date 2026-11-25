from datetime import datetime, timezone
from fastapi.testclient import TestClient

from app.core.config import settings


def test_malformed_json_returns_422_with_correlation_id(client: TestClient):
    response = client.post(
        "/api/v1/workers/submissions/enqueue",
        content="{not-valid-json",
        headers={"Content-Type": "application/json", "X-Correlation-ID": "cid-malformed-1"},
    )
    assert response.status_code == 422
    data = response.json()
    assert data["code"] == "VALIDATION_ERROR"
    assert data["correlation_id"] == "cid-malformed-1"
    assert response.headers["x-correlation-id"] == "cid-malformed-1"


def test_extra_fields_forbidden_returns_422(client: TestClient):
    response = client.post(
        "/api/v1/system/test-redis",
        json={"key": "test:ok", "value": "hello", "ttl_seconds": 60, "unexpected_field": "boom"},
    )
    assert response.status_code == 422
    assert response.json()["code"] == "VALIDATION_ERROR"


def test_system_redis_bounds_validation(client: TestClient):
    bad_ttl = client.post(
        "/api/v1/system/test-redis",
        json={"key": "test:ttl", "value": "v", "ttl_seconds": 0},
    )
    assert bad_ttl.status_code == 422

    bad_key = client.post(
        "/api/v1/system/test-redis",
        json={"key": "bad key spaces", "value": "v", "ttl_seconds": 30},
    )
    assert bad_key.status_code == 422


def test_batch_generation_exceeding_budget_rejected(client: TestClient):
    response = client.post(
        "/api/v1/generate/batch",
        json={
            "items": [
                {"format": "MCQ", "topic": "Graphs", "count": 5},
                {"format": "SIMULATION", "topic": "Trees", "count": 5},
                {"format": "SQL_TASK", "topic": "Joins", "count": 1},
            ]
        },
    )
    assert response.status_code == 422
    assert response.json()["code"] == "VALIDATION_ERROR"


def test_submission_rejects_naive_datetime_and_invalid_type_fields(client: TestClient):
    # Naive datetime without timezone should fail 422
    naive_res = client.post(
        "/api/v1/workers/submissions/enqueue",
        json={
            "event_id": "evt-naive-001",
            "submission_id": "sub-1",
            "attempt_id": "att-1",
            "assessment_id": "asm-1",
            "question_id": "q-1",
            "student_id": "stu-1",
            "tenant_id": "ten-1",
            "type": "MCQ",
            "submitted_at": "2026-11-25T10:00:00",
            "deadline_at": "2026-11-25T10:30:00Z",
            "selected_option_ids": ["A"],
        },
    )
    assert naive_res.status_code == 422

    now_iso = datetime.now(timezone.utc).isoformat()
    # GAMIFIED rejected on Phase 2 worker
    gamified_res = client.post(
        "/api/v1/workers/submissions/enqueue",
        json={
            "event_id": "evt-game-001",
            "submission_id": "sub-2",
            "attempt_id": "att-2",
            "assessment_id": "asm-2",
            "question_id": "q-2",
            "student_id": "stu-2",
            "tenant_id": "ten-1",
            "type": "GAMIFIED",
            "submitted_at": now_iso,
            "deadline_at": now_iso,
        },
    )
    assert gamified_res.status_code == 422

    # SIMULATION missing language/source_code rejected
    sim_res = client.post(
        "/api/v1/workers/submissions/enqueue",
        json={
            "event_id": "evt-sim-001",
            "submission_id": "sub-3",
            "attempt_id": "att-3",
            "assessment_id": "asm-3",
            "question_id": "q-3",
            "student_id": "stu-3",
            "tenant_id": "ten-1",
            "type": "SIMULATION",
            "submitted_at": now_iso,
            "deadline_at": now_iso,
        },
    )
    assert sim_res.status_code == 422

    # UI_TASK missing any code/blob rejected
    ui_res = client.post(
        "/api/v1/workers/submissions/enqueue",
        json={
            "event_id": "evt-ui-001",
            "submission_id": "sub-4",
            "attempt_id": "att-4",
            "assessment_id": "asm-4",
            "question_id": "q-4",
            "student_id": "stu-4",
            "tenant_id": "ten-1",
            "type": "UI_TASK",
            "submitted_at": now_iso,
            "deadline_at": now_iso,
        },
    )
    assert ui_res.status_code == 422

    # SQL_TASK missing query/blob rejected
    sql_res = client.post(
        "/api/v1/workers/submissions/enqueue",
        json={
            "event_id": "evt-sql-001",
            "submission_id": "sub-5",
            "attempt_id": "att-5",
            "assessment_id": "asm-5",
            "question_id": "q-5",
            "student_id": "stu-5",
            "tenant_id": "ten-1",
            "type": "SQL_TASK",
            "submitted_at": now_iso,
            "deadline_at": now_iso,
        },
    )
    assert sql_res.status_code == 422


def test_internal_secret_enforcement_and_fail_closed_in_prod(client: TestClient, monkeypatch):
    monkeypatch.setattr(settings, "INTERNAL_API_KEY", "super-secret-internal-key")
    bad_resp = client.post(
        "/api/v1/generate/mcq",
        json={"topic": "Binary Search", "count": 1},
        headers={"X-Internal-Secret": "wrong-key"},
    )
    assert bad_resp.status_code == 401
    assert bad_resp.json()["code"] == "UNAUTHORIZED"

    # Production without real secret must fail closed with 503
    monkeypatch.setattr(settings, "INTERNAL_API_KEY", "")
    monkeypatch.setattr(settings, "ENVIRONMENT", "production")
    prod_resp = client.post(
        "/api/v1/generate/mcq",
        json={"topic": "Binary Search", "count": 1},
    )
    assert prod_resp.status_code == 503
    assert prod_resp.json()["code"] == "SERVICE_MISCONFIGURED"
