from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

from app.core.exceptions import LLMGenerationError
from app.prompts import (
    MCQBatchEnvelope,
    SimulationBatchEnvelope,
    SQLTaskBatchEnvelope,
    UITaskBatchEnvelope,
)
from app.services.llm_service import llm_service
from app.services.redis_service import redis_service
from app.worker.tasks import generation_tasks


def _sample_mcq_envelope() -> MCQBatchEnvelope:
    return MCQBatchEnvelope.model_validate(
        {
            "questions": [
                {
                    "format": "MCQ",
                    "title": "BFS Shortest Path Complexity",
                    "question_text": "Which traversal guarantees shortest unweighted path in a graph?",
                    "code_snippet": None,
                    "options": [
                        {"id": "A", "text": "Depth-First Search"},
                        {"id": "B", "text": "Breadth-First Search"},
                        {"id": "C", "text": "Topological Sort"},
                        {"id": "D", "text": "Prim's Algorithm"},
                    ],
                    "correct_option_ids": ["B"],
                    "explanation": "BFS explores vertices level-by-level in O(V + E).",
                    "difficulty": "MEDIUM",
                    "topic_tag": {"subject": "DSA", "topic": "Graphs", "subtopic": "BFS"},
                    "estimated_time_minutes": 2,
                }
            ]
        }
    )


def _sample_simulation_envelope() -> SimulationBatchEnvelope:
    return SimulationBatchEnvelope.model_validate(
        {
            "questions": [
                {
                    "format": "SIMULATION",
                    "title": "Payment Ledger Rate Limiter",
                    "story_context": "Your FinTech gateway receives bursts of merchant settlement requests across regions and needs per-merchant sliding window throttling.",
                    "problem_statement": "Given sorted request timestamps and a limit K per W seconds, determine which requests are accepted.",
                    "input_format": "First line: N K W. Next line: N integers.",
                    "output_format": "Space-separated 1/0 flags.",
                    "constraints": ["1 <= N <= 10^5", "1 <= W <= 10^4"],
                    "language": "python",
                    "starter_code": "def evaluate_requests(timestamps, k, window):\n    return []\n",
                    "reference_solution_outline": "Maintain a deque of active timestamps within [t - W + 1, t].",
                    "test_cases": [
                        {"input": "4 2 5\n1 2 3 7", "expected_output": "1 1 0 1", "is_hidden": False},
                        {"input": "3 1 10\n5 5 5", "expected_output": "1 0 0", "is_hidden": True},
                    ],
                    "time_limit_ms": 2000,
                    "memory_limit_mb": 256,
                    "difficulty": "MEDIUM",
                    "topic_tag": {"subject": "DSA", "topic": "Sliding Window", "subtopic": "Rate Limiting"},
                    "estimated_time_minutes": 25,
                }
            ]
        }
    )


def _sample_ui_envelope() -> UITaskBatchEnvelope:
    return UITaskBatchEnvelope.model_validate(
        {
            "questions": [
                {
                    "format": "UI_TASK",
                    "title": "Accessible Responsive Pricing Card",
                    "scenario": "A SaaS checkout page has overlapping pricing tiers on mobile viewports and missing ARIA labels on toggle buttons.",
                    "framework": "react_tailwind",
                    "requirements": [
                        "Use responsive grid classes for mobile and desktop breakpoints",
                        "Add aria-pressed attribute to billing cycle toggle",
                    ],
                    "starter_jsx": "export function Pricing() { return <div className='flex'>Pricing</div>; }",
                    "starter_css": None,
                    "starter_html": None,
                    "acceptance_criteria": [
                        {"criterion_id": "AC1", "description": "Responsive grid", "selector_or_rule": "md:grid-cols-3", "weight": 50},
                        {"criterion_id": "AC2", "description": "ARIA toggle state", "selector_or_rule": "aria-pressed", "weight": 50},
                    ],
                    "expected_solution_notes": "Wrap cards in grid-cols-1 md:grid-cols-3 and bind aria-pressed.",
                    "difficulty": "MEDIUM",
                    "topic_tag": {"subject": "Frontend", "topic": "Responsive Accessibility", "subtopic": "Tailwind & ARIA"},
                    "estimated_time_minutes": 20,
                }
            ]
        }
    )


def _sample_sql_envelope() -> SQLTaskBatchEnvelope:
    return SQLTaskBatchEnvelope.model_validate(
        {
            "questions": [
                {
                    "format": "SQL_TASK",
                    "title": "Top Placement Cohorts by Pass Rate",
                    "scenario": "The placement cell needs a report identifying top departments with at least 80% coding assessment pass rate.",
                    "dialect": "postgresql",
                    "tables": [
                        {
                            "table_name": "submissions",
                            "ddl": "CREATE TABLE submissions (id INT PRIMARY KEY, dept VARCHAR(50), passed BOOLEAN);",
                            "sample_rows_description": "Contains 500 student submission rows across CSE, ECE, IT.",
                        }
                    ],
                    "query_requirement": "Return dept and pass_rate rounded to 2 decimal places for departments above 80%.",
                    "expected_output_columns": ["dept", "pass_rate"],
                    "reference_query": "SELECT dept, ROUND(AVG(CASE WHEN passed THEN 100.0 ELSE 0.0 END), 2) AS pass_rate FROM submissions GROUP BY dept HAVING AVG(CASE WHEN passed THEN 1.0 ELSE 0.0 END) >= 0.8;",
                    "edge_cases": ["Department with zero passed rows", "Tie in pass_rate"],
                    "difficulty": "MEDIUM",
                    "topic_tag": {"subject": "DBMS", "topic": "SQL Aggregations", "subtopic": "GROUP BY & HAVING"},
                    "estimated_time_minutes": 15,
                }
            ]
        }
    )


def test_generate_all_four_formats_and_batch(client: TestClient, monkeypatch):
    async def fake_ainvoke(*, prompt, prompt_vars, output_schema, temperature=None):
        if output_schema is MCQBatchEnvelope:
            return _sample_mcq_envelope(), "llama-3.3-70b-versatile"
        if output_schema is SimulationBatchEnvelope:
            return _sample_simulation_envelope(), "llama-3.3-70b-versatile"
        if output_schema is UITaskBatchEnvelope:
            return _sample_ui_envelope(), "llama-3.3-70b-versatile"
        if output_schema is SQLTaskBatchEnvelope:
            return _sample_sql_envelope(), "llama-3.1-8b-instant"
        raise AssertionError(f"Unexpected schema {output_schema}")

    monkeypatch.setattr(llm_service, "ainvoke_structured", fake_ainvoke)
    monkeypatch.setattr(redis_service, "get_json", AsyncMock(return_value=None))
    monkeypatch.setattr(redis_service, "set_json", AsyncMock(return_value=True))

    mcq_resp = client.post("/api/v1/generate/mcq", json={"topic": "Graphs", "company_pattern": "TCS NQT"})
    assert mcq_resp.status_code == 200
    assert mcq_resp.json()["format"] == "MCQ"
    assert mcq_resp.json()["questions"][0]["topic_tag"]["topic"] == "Graphs"

    sim_resp = client.post("/api/v1/generate/simulation", json={"topic": "Sliding Window", "language": "python"})
    assert sim_resp.status_code == 200
    assert sim_resp.json()["format"] == "SIMULATION"
    assert len(sim_resp.json()["questions"][0]["test_cases"]) == 2

    ui_resp = client.post("/api/v1/generate/ui-task", json={"topic": "Responsive Layout", "framework": "react_tailwind"})
    assert ui_resp.status_code == 200
    assert ui_resp.json()["format"] == "UI_TASK"

    sql_resp = client.post("/api/v1/generate/sql-task", json={"topic": "SQL Aggregations", "dialect": "postgresql"})
    assert sql_resp.status_code == 200
    assert sql_resp.json()["format"] == "SQL_TASK"
    assert sql_resp.json()["metadata"]["model_used"] == "llama-3.1-8b-instant"

    batch_resp = client.post(
        "/api/v1/generate/batch",
        json={
            "use_cache": False,
            "items": [
                {"format": "MCQ", "topic": "Graphs", "count": 1},
                {"format": "SIMULATION", "topic": "Sliding Window", "count": 1},
                {"format": "UI_TASK", "topic": "Responsive Layout", "count": 1},
                {"format": "SQL_TASK", "topic": "SQL Aggregations", "count": 1},
            ],
        },
    )
    assert batch_resp.status_code == 200
    batch_data = batch_resp.json()
    assert batch_data["total_generated"] == 4
    assert [q["format"] for q in batch_data["questions"]] == ["MCQ", "SIMULATION", "UI_TASK", "SQL_TASK"]


def test_generation_redis_cache_hit_skips_llm(client: TestClient, monkeypatch):
    cached_payload = {
        "model_used": "llama-3.3-70b-versatile",
        "questions": [q.model_dump(mode="json") for q in _sample_mcq_envelope().questions],
    }
    llm_mock = AsyncMock()
    monkeypatch.setattr(llm_service, "ainvoke_structured", llm_mock)
    monkeypatch.setattr(redis_service, "get_json", AsyncMock(return_value=cached_payload))

    resp = client.post("/api/v1/generate/mcq", json={"topic": "Graphs", "use_cache": True})
    assert resp.status_code == 200
    assert resp.json()["metadata"]["cache_hit"] is True
    llm_mock.assert_not_awaited()


def test_generation_llm_failure_returns_502(client: TestClient, monkeypatch):
    monkeypatch.setattr(redis_service, "get_json", AsyncMock(return_value=None))
    monkeypatch.setattr(
        llm_service,
        "ainvoke_structured",
        AsyncMock(side_effect=LLMGenerationError("Both primary and fallback models failed.")),
    )

    resp = client.post("/api/v1/generate/simulation", json={"topic": "Dynamic Programming", "use_cache": False})
    assert resp.status_code == 502
    assert resp.json()["code"] == "LLM_GENERATION_FAILED"


def test_async_generation_enqueues_celery_task(client: TestClient, monkeypatch):
    mock_apply = lambda *args, **kwargs: SimpleNamespace(id="celery-gen-task-123")
    monkeypatch.setattr(generation_tasks.generate_questions_task, "apply_async", mock_apply)

    resp = client.post(
        "/api/v1/generate/async",
        json={"items": [{"format": "SQL_TASK", "topic": "Window Functions", "count": 1}]},
        headers={"X-Correlation-ID": "cid-async-gen-1"},
    )
    assert resp.status_code == 202
    data = resp.json()
    assert data["task_id"] == "celery-gen-task-123"
    assert data["queue"] == "ai_generation"
    assert data["correlation_id"] == "cid-async-gen-1"
