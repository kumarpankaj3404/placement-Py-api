import base64
import hashlib
import json
import time
from datetime import datetime, timezone
from types import SimpleNamespace

import jwt
from fastapi.testclient import TestClient

from app.core.config import settings
from app.services.redis_service import _memory_fallback, redis_service
from app.worker.tasks import submission_tasks


def _sign_qstash_payload(raw_body: bytes, signing_key: str, sub_url: str = "https://api.placeprep.local/api/v1/workers/qstash/submissions", exp_offset: int = 300) -> str:
    body_hash = base64.urlsafe_b64encode(hashlib.sha256(raw_body).digest()).rstrip(b"=").decode("ascii")
    now = int(time.time())
    claims = {
        "iss": "Upstash",
        "sub": sub_url,
        "exp": now + exp_offset,
        "nbf": now - 5,
        "jti": "msg_test_jwt_001",
        "body": body_hash,
    }
    return jwt.encode(claims, signing_key, algorithm="HS256")


def _sample_submission_body(event_id: str = "evt-qstash-001") -> dict:
    return {
        "event_id": event_id,
        "submission_id": "sub-101",
        "attempt_id": "att-101",
        "assessment_id": "asm-101",
        "question_id": "q-101",
        "student_id": "stu-101",
        "tenant_id": "ten-college-a",
        "type": "SIMULATION",
        "submitted_at": datetime.now(timezone.utc).isoformat(),
        "deadline_at": datetime.now(timezone.utc).isoformat(),
        "grace_period_seconds": 60,
        "language": "python",
        "source_code": "def solve(n):\n    return n * 2\n",
        "test_cases": [{"input": "4", "expected_output": "8", "is_hidden": False}],
    }


def test_qstash_webhook_verifies_jwt_and_deduplicates_idempotently(client: TestClient, monkeypatch):
    _memory_fallback._kv.clear()
    monkeypatch.setattr(settings, "QSTASH_VERIFY_SIGNATURE", True)
    monkeypatch.setattr(settings, "QSTASH_CURRENT_SIGNING_KEY", "sig_current_secret_key_1234567890")
    monkeypatch.setattr(settings, "QSTASH_NEXT_SIGNING_KEY", "sig_next_secret_key_0987654321")
    monkeypatch.setattr(settings, "QSTASH_EXPECTED_URL", "")
    monkeypatch.setattr(redis_service, "is_connected", False)

    dispatched_calls = []

    def fake_apply_async(*, args, queue, headers):
        dispatched_calls.append((args, queue, headers))
        return SimpleNamespace(id=f"celery-sub-{len(dispatched_calls)}")

    monkeypatch.setattr(submission_tasks.process_submission_task, "apply_async", fake_apply_async)

    body_dict = _sample_submission_body(event_id="evt-idempotent-999")
    raw_body = json.dumps(body_dict).encode("utf-8")
    sig = _sign_qstash_payload(raw_body, "sig_current_secret_key_1234567890")

    headers = {
        "Content-Type": "application/json",
        "Upstash-Signature": sig,
        "Upstash-Message-Id": "msg_999",
        "X-Correlation-ID": "cid-qstash-1",
    }

    first = client.post("/api/v1/workers/qstash/submissions", content=raw_body, headers=headers)
    assert first.status_code == 202
    assert first.json()["duplicate"] is False
    assert first.json()["status"] == "QUEUED"
    assert first.json()["task_id"] == "celery-sub-1"
    assert first.json()["qstash_message_id"] == "msg_999"
    assert len(dispatched_calls) == 1

    # Replay same event_id (at-least-once delivery) -> ignored safely
    second = client.post("/api/v1/workers/qstash/submissions", content=raw_body, headers=headers)
    assert second.status_code == 202
    assert second.json()["duplicate"] is True
    assert second.json()["status"] == "DUPLICATE_SKIPPED"
    assert len(dispatched_calls) == 1


def test_qstash_webhook_supports_key_rotation_and_rejects_tampering(client: TestClient, monkeypatch):
    _memory_fallback._kv.clear()
    monkeypatch.setattr(settings, "QSTASH_VERIFY_SIGNATURE", True)
    monkeypatch.setattr(settings, "QSTASH_CURRENT_SIGNING_KEY", "sig_current_secret_key_1234567890")
    monkeypatch.setattr(settings, "QSTASH_NEXT_SIGNING_KEY", "sig_next_secret_key_0987654321")
    monkeypatch.setattr(settings, "QSTASH_EXPECTED_URL", "")
    monkeypatch.setattr(
        submission_tasks.process_submission_task,
        "apply_async",
        lambda **kwargs: SimpleNamespace(id="celery-rot-1"),
    )

    body_dict = _sample_submission_body(event_id="evt-rotation-001")
    raw_body = json.dumps(body_dict).encode("utf-8")

    # Signed with NEXT key during rotation -> accepted
    next_sig = _sign_qstash_payload(raw_body, "sig_next_secret_key_0987654321")
    ok_resp = client.post(
        "/api/v1/workers/qstash/submissions",
        content=raw_body,
        headers={"Content-Type": "application/json", "Upstash-Signature": next_sig},
    )
    assert ok_resp.status_code == 202

    # Tampered body with old signature -> 401
    tampered_body = json.dumps(_sample_submission_body(event_id="evt-tampered-002")).encode("utf-8")
    bad_resp = client.post(
        "/api/v1/workers/qstash/submissions",
        content=tampered_body,
        headers={"Content-Type": "application/json", "Upstash-Signature": next_sig},
    )
    assert bad_resp.status_code == 401
    assert bad_resp.json()["code"] == "INVALID_SIGNATURE"

    # Missing signature -> 401
    missing_resp = client.post(
        "/api/v1/workers/qstash/submissions",
        content=tampered_body,
        headers={"Content-Type": "application/json"},
    )
    assert missing_resp.status_code == 401

    # Expired token -> 401
    expired_sig = _sign_qstash_payload(tampered_body, "sig_current_secret_key_1234567890", exp_offset=-60)
    expired_resp = client.post(
        "/api/v1/workers/qstash/submissions",
        content=tampered_body,
        headers={"Content-Type": "application/json", "Upstash-Signature": expired_sig},
    )
    assert expired_resp.status_code == 401


def test_qstash_broker_failure_rolls_back_idempotency_claim(client: TestClient, monkeypatch):
    _memory_fallback._kv.clear()
    monkeypatch.setattr(settings, "QSTASH_VERIFY_SIGNATURE", False)

    def failing_apply_async(**kwargs):
        raise RuntimeError("Upstash Redis broker timeout")

    monkeypatch.setattr(submission_tasks.process_submission_task, "apply_async", failing_apply_async)

    body = _sample_submission_body(event_id="evt-rollback-001")
    failed = client.post("/api/v1/workers/qstash/submissions", json=body)
    assert failed.status_code == 503
    assert failed.json()["code"] == "EXTERNAL_SERVICE_UNAVAILABLE"

    # Verify rollback allows retry once broker recovers (without manual fallback cleanup)
    monkeypatch.setattr(
        submission_tasks.process_submission_task,
        "apply_async",
        lambda **kwargs: SimpleNamespace(id="celery-recovered-1"),
    )

    recovered = client.post("/api/v1/workers/qstash/submissions", json=body)
    assert recovered.status_code == 202
    assert recovered.json()["duplicate"] is False


def test_qstash_dlq_ingestion_and_listing(client: TestClient, monkeypatch):
    _memory_fallback._lists.clear()
    monkeypatch.setattr(settings, "QSTASH_VERIFY_SIGNATURE", False)

    dlq_resp = client.post(
        "/api/v1/workers/qstash/dlq",
        json={
            "dlqId": "dlq_123",
            "sourceMessageId": "msg_abc",
            "status": 500,
            "retried": 3,
            "body": {"event_id": "evt-dead-001", "submission_id": "sub-dead-1"},
        },
    )
    assert dlq_resp.status_code == 202
    assert dlq_resp.json()["recorded"] is True

    list_resp = client.get("/api/v1/workers/dlq")
    assert list_resp.status_code == 200
    data = list_resp.json()
    assert data["count"] >= 1
    assert data["entries"][0]["event_id"] == "evt-dead-001"
    assert data["entries"][0]["source"] == "upstash_qstash_dlq"
