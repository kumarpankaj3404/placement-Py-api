import ast
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List

from app.core.logging import get_correlation_id
from app.schemas.common import AssessmentType, ProgrammingLanguage, SubmissionStatus
from app.schemas.submission import EvaluationResult, SubmissionJobPayload


class SubmissionProcessorService:
    """
    Phase 2 Multi-Format Submission Processing Engine.
    Responsibilities:
    1. Enforce authoritative server-side exam deadline checks.
    2. Validate & evaluate MCQ submissions deterministically.
    3. Perform safe static validation & test-harness preparation for SIMULATION,
       UI_TASK, and SQL_TASK (deferring untrusted Docker gVisor execution to Phase 3).
    """

    def __init__(self) -> None:
        self._handlers: Dict[AssessmentType, Callable[[SubmissionJobPayload], Dict[str, Any]]] = {
            AssessmentType.MCQ: self._evaluate_mcq,
            AssessmentType.SIMULATION: self._evaluate_simulation,
            AssessmentType.UI_TASK: self._evaluate_ui_task,
            AssessmentType.SQL_TASK: self._evaluate_sql_task,
        }

    def process(self, payload: SubmissionJobPayload) -> EvaluationResult:
        """Evaluates a validated submission payload with authoritative deadline enforcement."""
        now = datetime.now(timezone.utc)
        correlation_id = get_correlation_id()

        effective_deadline = payload.deadline_at + timedelta(seconds=payload.grace_period_seconds)
        if payload.submitted_at > effective_deadline:
            seconds_late = round((payload.submitted_at - effective_deadline).total_seconds(), 2)
            return EvaluationResult(
                event_id=payload.event_id,
                submission_id=payload.submission_id,
                attempt_id=payload.attempt_id,
                assessment_id=payload.assessment_id,
                question_id=payload.question_id,
                student_id=payload.student_id,
                tenant_id=payload.tenant_id,
                type=payload.type,
                status=SubmissionStatus.LATE_REJECTED,
                is_late=True,
                score=0.0,
                max_score=100.0,
                passed=False,
                feedback=f"Submission rejected by server-side timer ({seconds_late}s past deadline).",
                execution_details={
                    "submitted_at": payload.submitted_at.isoformat(),
                    "deadline_at": payload.deadline_at.isoformat(),
                    "grace_period_seconds": payload.grace_period_seconds,
                    "seconds_late": seconds_late,
                },
                processed_at=now,
                correlation_id=correlation_id,
            )

        handler = self._handlers.get(payload.type)
        if handler is None:
            raise ValueError(f"Unsupported submission type for Phase 2 worker: {payload.type}")

        outcome = handler(payload)
        return EvaluationResult(
            event_id=payload.event_id,
            submission_id=payload.submission_id,
            attempt_id=payload.attempt_id,
            assessment_id=payload.assessment_id,
            question_id=payload.question_id,
            student_id=payload.student_id,
            tenant_id=payload.tenant_id,
            type=payload.type,
            status=SubmissionStatus.COMPLETED,
            is_late=False,
            score=outcome["score"],
            max_score=100.0,
            passed=outcome["passed"],
            feedback=outcome["feedback"],
            execution_details=outcome["details"],
            processed_at=now,
            correlation_id=correlation_id,
        )

    @staticmethod
    def _evaluate_mcq(payload: SubmissionJobPayload) -> Dict[str, Any]:
        selected = sorted({opt.strip().upper() for opt in (payload.selected_option_ids or []) if opt.strip()})
        if payload.correct_option_ids:
            expected = sorted({opt.strip().upper() for opt in payload.correct_option_ids if opt.strip()})
            is_exact = selected == expected
            score = 100.0 if is_exact else 0.0
            return {
                "score": score,
                "passed": is_exact,
                "feedback": "Correct answer." if is_exact else f"Incorrect answer. Expected {expected}, received {selected}.",
                "details": {
                    "grading_mode": "authoritative_mcq",
                    "selected_option_ids": selected,
                    "expected_option_ids": expected,
                },
            }

        return {
            "score": 0.0,
            "passed": False,
            "feedback": "MCQ response validated and queued for core platform answer-key grading.",
            "details": {
                "grading_mode": "deferred_answer_key",
                "selected_option_ids": selected,
            },
        }

    @staticmethod
    def _evaluate_simulation(payload: SubmissionJobPayload) -> Dict[str, Any]:
        code = (payload.source_code or "").strip()
        syntax_valid = True
        syntax_error: str | None = None

        # Safe AST-only syntax verification for Python without executing untrusted code
        if code and payload.language == ProgrammingLanguage.PYTHON:
            try:
                ast.parse(code)
            except SyntaxError as exc:
                syntax_valid = False
                syntax_error = f"Line {exc.lineno}: {exc.msg}"

        if not syntax_valid:
            return {
                "score": 0.0,
                "passed": False,
                "feedback": f"Syntax validation failed: {syntax_error}",
                "details": {
                    "execution_stage": "phase2_static_precheck",
                    "language": payload.language.value if payload.language else None,
                    "syntax_valid": False,
                    "syntax_error": syntax_error,
                    "test_case_count": len(payload.test_cases),
                },
            }

        return {
            "score": 100.0 if code or payload.code_blob_url else 0.0,
            "passed": bool(code or payload.code_blob_url),
            "feedback": (
                "Simulation submission passed Phase 2 static validation and is ready for "
                "Phase 3 isolated Docker sandbox execution."
            ),
            "details": {
                "execution_stage": "phase2_static_precheck",
                "sandbox_status": "deferred_to_phase3_gvisor",
                "language": payload.language.value if payload.language else None,
                "syntax_valid": True,
                "code_length_chars": len(code),
                "has_blob_artifact": payload.code_blob_url is not None,
                "test_case_count": len(payload.test_cases),
            },
        }

    @staticmethod
    def _evaluate_ui_task(payload: SubmissionJobPayload) -> Dict[str, Any]:
        combined = "\n".join(
            part for part in (payload.html_code, payload.css_code, payload.jsx_code) if part
        )
        normalized = combined.lower()
        criteria = payload.acceptance_criteria

        matched: List[str] = []
        unmatched: List[str] = []
        for criterion in criteria:
            token = criterion.strip().lower()
            if token and token in normalized:
                matched.append(criterion)
            else:
                unmatched.append(criterion)

        if criteria:
            score = round((len(matched) / len(criteria)) * 100.0, 2)
            passed = score >= 60.0
        else:
            has_content = bool(combined.strip() or payload.code_blob_url)
            score = 100.0 if has_content else 0.0
            passed = has_content

        return {
            "score": score,
            "passed": passed,
            "feedback": (
                f"UI task evaluated against {len(criteria)} static criterion/criteria."
                if criteria
                else "UI task artifacts validated and logged."
            ),
            "details": {
                "execution_stage": "phase2_ui_static_rubric",
                "matched_criteria": matched,
                "unmatched_criteria": unmatched,
                "has_html": bool(payload.html_code),
                "has_css": bool(payload.css_code),
                "has_jsx": bool(payload.jsx_code),
                "has_blob_artifact": payload.code_blob_url is not None,
            },
        }

    @staticmethod
    def _evaluate_sql_task(payload: SubmissionJobPayload) -> Dict[str, Any]:
        query = (payload.sql_query or "").strip()
        stripped = re.sub(r"--.*?$", "", query, flags=re.MULTILINE)
        stripped = re.sub(r"/\*.*?\*/", "", stripped, flags=re.DOTALL).strip()
        upper_sql = stripped.upper()

        is_read_query = upper_sql.startswith(("SELECT", "WITH"))
        balanced_parens = query.count("(") == query.count(")")
        dangerous_ddl = any(
            re.search(rf"\b{kw}\b", upper_sql)
            for kw in ("DROP", "TRUNCATE", "ALTER", "GRANT", "REVOKE")
        )

        matched_keywords = [
            kw for kw in payload.expected_keywords if re.search(rf"\b{re.escape(kw.upper())}\b", upper_sql)
        ]

        if not query and payload.code_blob_url:
            return {
                "score": 100.0,
                "passed": True,
                "feedback": "SQL submission artifact URL validated and logged.",
                "details": {
                    "execution_stage": "phase2_sql_static_check",
                    "dialect": payload.dialect.value,
                    "has_blob_artifact": True,
                },
            }

        if dangerous_ddl or not balanced_parens or not is_read_query:
            reasons = []
            if dangerous_ddl:
                reasons.append("disallowed DDL/DCL statement detected")
            if not balanced_parens:
                reasons.append("unbalanced parentheses")
            if not is_read_query:
                reasons.append("query must begin with SELECT or WITH")
            return {
                "score": 0.0,
                "passed": False,
                "feedback": f"SQL static check failed: {', '.join(reasons)}.",
                "details": {
                    "execution_stage": "phase2_sql_static_check",
                    "dialect": payload.dialect.value,
                    "is_read_query": is_read_query,
                    "balanced_parens": balanced_parens,
                    "dangerous_ddl": dangerous_ddl,
                },
            }

        if payload.expected_keywords:
            score = round((len(matched_keywords) / len(payload.expected_keywords)) * 100.0, 2)
            passed = score >= 60.0
        else:
            score = 100.0
            passed = True

        return {
            "score": score,
            "passed": passed,
            "feedback": "SQL query passed Phase 2 structural and dialect safety checks.",
            "details": {
                "execution_stage": "phase2_sql_static_check",
                "dialect": payload.dialect.value,
                "is_read_query": is_read_query,
                "balanced_parens": balanced_parens,
                "matched_keywords": matched_keywords,
                "expected_keywords": payload.expected_keywords,
            },
        }


submission_processor = SubmissionProcessorService()
