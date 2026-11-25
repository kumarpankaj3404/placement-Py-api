# PlacePrep Secure - Backend Python AI & Worker Service (`placement-Py-api`)

[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg?style=flat&logo=FastAPI&logoColor=white)](https://fastapi.tiangolo.com)
[![Python 3.13+](https://img.shields.io/badge/Python-3.13+-3776AB.svg?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-LangChain--Groq-1C3C3C.svg?style=flat)](https://python.langchain.com/)
[![Celery](https://img.shields.io/badge/Celery-5.4+-37814A.svg?style=flat&logo=celery&logoColor=white)](https://docs.celeryq.dev/)
[![Redis](https://img.shields.io/badge/Upstash-Cloud%20Redis%20%2F%20QStash-00E9A3.svg?style=flat&logo=redis&logoColor=black)](https://upstash.com/)

**Role**: Pankaj Kumar — Senior Python Backend Developer  
**Current Phase**: Phase 2 (Core Assessment Engine & Multi-Format Evaluation)  
**System**: PlacePrep Secure Ecosystem (Cloud-Only Configuration)

---

## 1. Overview & Architecture

`placement-Py-api` is the asynchronous AI and worker engine in the PlacePrep Secure architecture. Built with **FastAPI**, **Celery**, **LangChain-Groq**, **Upstash Cloud Redis / QStash**, and **MongoDB Atlas (optional run logs)**, it handles:
1. **Multi-Format AI Question Generation (Phase 2)**: LangChain + Groq structured JSON generation for `MCQ`, `SIMULATION` (story-based coding), `UI_TASK` (HTML/CSS/React), and `SQL_TASK` matching MNC hiring patterns.
2. **Async Queue Bridge (`Node.js -> Upstash QStash -> FastAPI -> Celery`) (Phase 2)**: Cryptographically verifies Upstash QStash JWT signatures, enforces atomic Redis idempotency by `event_id`, dispatches tasks to Celery workers backed by Upstash Cloud Redis (`rediss://` TLS), and routes exhausted failures to a Dead Letter Queue (DLQ).
3. **Authoritative Submission Processing & Validation (Phase 2)**: Enforces strict Pydantic v2 contracts across all endpoints, validates server-side submission deadlines (`submitted_at <= deadline_at + grace_period_seconds`), evaluates MCQs and performs safe static validation for Simulation/UI/SQL tasks ahead of Phase 3's gVisor Docker sandbox.

### Phase 1 & Phase 2 Deliverables (Assigned to Pankaj Kumar)
- **FastAPI Production Boilerplate & Observability**: 12-factor config, lifespan management, `X-Correlation-ID` propagation (HTTP + Celery tasks), `X-Process-Time` headers, and unified `422`/`401`/`502`/`503` JSON error handlers.
- **LangChain / Groq Multi-Format Generator**: Structured prompt templates (`app/prompts/`) with `llama-3.3-70b-versatile` -> `llama-3.1-8b-instant` failover and Redis response caching.
- **Celery Worker & Upstash Cloud Setup**: TLS-enabled Upstash Redis broker/backend tuned to minimize free-tier idle commands, exponential backoff retries, QStash `Upstash-Signature` verification (with key rotation), DLQ tracking, optional MongoDB Atlas run logs, and optional Node.js HTTP callbacks.

---

## 2. Directory Structure

```text
placement-Py-api/
├── .env.example                          # Cloud-only environment variables template
├── .gitignore                            # Git ignore rules
├── Dockerfile                            # Production container build
├── docker-compose.yml                    # Cloud-only compose (FastAPI API + Celery Worker)
├── requirements.txt                      # Production dependencies
├── pytest.ini                            # Pytest configuration
├── README.md                             # Architecture and setup guide
├── app/
│   ├── __init__.py
│   ├── main.py                           # App factory, lifespan, middleware, exception handlers
│   ├── api/v1/
│   │   ├── router.py                     # Aggregates v1 routers
│   │   └── endpoints/
│   │       ├── health.py                 # GET /health, GET /api/v1/health
│   │       ├── system.py                 # Diagnostics (/system/info, /test-redis, /test-llm)
│   │       ├── generation.py             # POST /generate/{mcq,simulation,ui-task,sql-task,batch,async}
│   │       └── workers.py                # QStash webhook, direct enqueue, job status, DLQ endpoints
│   ├── core/
│   │   ├── config.py                     # Pydantic-settings config (Groq, Upstash Redis/QStash, Celery, Mongo)
│   │   ├── exceptions.py                 # Uniform validation, auth, LLM, and service error handlers
│   │   ├── logging.py                    # Structured logging with correlation ID propagation
│   │   ├── middlewares.py                # X-Correlation-ID & X-Process-Time middleware
│   │   └── security.py                   # X-Internal-Secret & Upstash QStash JWT verification
│   ├── prompts/
│   │   ├── base.py                       # Shared system persona, MNC guidance, LCEL builder
│   │   ├── mcq.py                        # Scenario & conceptual MCQ prompts
│   │   ├── simulation.py                 # Story-based simulation coding prompts
│   │   ├── ui_task.py                    # UI modification task prompts
│   │   └── sql_task.py                   # Multi-table SQL query task prompts
│   ├── schemas/
│   │   ├── common.py                     # StrictBaseModel, AssessmentType enums, TopicTag, UTC helpers
│   │   ├── health.py                     # Health & Celery readiness schemas
│   │   ├── system.py                     # Diagnostic request/response schemas
│   │   ├── generation.py                 # Strict multi-format AI request/response schemas
│   │   └── submission.py                 # QStash/Celery job payloads, evaluation result, DLQ schemas
│   ├── services/
│   │   ├── redis_service.py              # Async & Sync Upstash Redis clients, idempotency & DLQ helpers
│   │   ├── llm_service.py                # LangChain-Groq wrapper with structured output & failover
│   │   ├── question_generator.py         # Multi-format AI generation orchestrator + caching
│   │   ├── submission_processor.py       # Server-side deadline check + format evaluation engine
│   │   ├── execution_log_service.py      # Optional MongoDB Atlas run-log writer
│   │   └── callback_service.py           # Optional Node.js HTTP result callback client
│   └── worker/
│       ├── celery_app.py                 # Celery configuration (Upstash TLS, queues, CID signals)
│       └── tasks/
│           ├── submission_tasks.py       # `process_submission_task` (idempotent, retries, DLQ)
│           └── generation_tasks.py       # `generate_questions_task` (async batch generation)
└── tests/
    ├── conftest.py                       # Pytest fixtures & FastAPI TestClient
    ├── test_health.py                    # Health & middleware tests
    ├── test_services.py                  # Settings, Groq failover & Redis tests
    ├── test_validation.py                # Strict Pydantic v2 422/401/503 validation tests
    ├── test_question_generation.py       # Multi-format generation, caching & async enqueue tests
    ├── test_qstash_webhook.py            # QStash JWT verification, rotation, idempotency & DLQ tests
    └── test_celery_tasks.py              # Celery eager-mode evaluation, deadline & DLQ tests
```

---

## 3. Cloud-Only Configuration

Create your `.env` file from `.env.example` and populate cloud credentials:

```bash
cp .env.example .env
```

Key environment variables:
- **Groq Cloud**: `GROQ_API_KEY`, `GROQ_MODEL` (`llama-3.3-70b-versatile`), `GROQ_FALLBACK_MODEL` (`llama-3.1-8b-instant`)
- **Upstash Cloud Redis**: `REDIS_URL=rediss://default:<password>@<endpoint>.upstash.io:6379`, `REDIS_SSL=true`
- **Upstash QStash**: `QSTASH_CURRENT_SIGNING_KEY`, `QSTASH_NEXT_SIGNING_KEY`, `QSTASH_VERIFY_SIGNATURE=true`
- **Internal Service Auth**: `INTERNAL_API_KEY` (verified via `X-Internal-Secret` header)
- **Optional Integrations**: `MONGODB_URI` (MongoDB Atlas M0 run logs), `NODE_CALLBACK_URL` (Node.js result webhook)

---

## 4. Running Locally (Cloud-Backed)

### Activate Environment & Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Start FastAPI Server
```bash
uvicorn app.main:app --reload --port 8000
```
- Swagger UI: [http://localhost:8000/docs](http://localhost:8000/docs)
- Health Probe: [http://localhost:8000/health](http://localhost:8000/health)

### Start Celery Worker (Connected to Upstash Cloud Redis)
```bash
celery -A app.worker.celery_app:celery_app worker \
  --loglevel=info \
  --queues=submissions,ai_generation,default \
  --concurrency=2 \
  --without-gossip \
  --without-mingle \
  --without-heartbeat
```

### Docker Compose (API + Celery Worker)
```bash
docker compose up --build
```

---

## 5. Key Phase 2 Endpoints

| Method | Endpoint | Auth | Purpose |
|---|---|---|---|
| `POST` | `/api/v1/generate/mcq` | `X-Internal-Secret` | Generate MNC-style MCQs |
| `POST` | `/api/v1/generate/simulation` | `X-Internal-Secret` | Generate story-based coding problems |
| `POST` | `/api/v1/generate/ui-task` | `X-Internal-Secret` | Generate HTML/CSS/React UI modification tasks |
| `POST` | `/api/v1/generate/sql-task` | `X-Internal-Secret` | Generate multi-table SQL query tasks |
| `POST` | `/api/v1/generate/batch` | `X-Internal-Secret` | Generate mixed multi-format batches concurrently |
| `POST` | `/api/v1/generate/async` | `X-Internal-Secret` | Enqueue async AI generation onto Celery |
| `POST` | `/api/v1/workers/qstash/submissions` | `Upstash-Signature` | QStash webhook -> idempotency -> Celery `submissions` |
| `POST` | `/api/v1/workers/submissions/enqueue` | `X-Internal-Secret` | Direct internal submission enqueue |
| `POST` | `/api/v1/workers/qstash/dlq` | `Upstash-Signature` | Record QStash Dead Letter Queue events |
| `GET` | `/api/v1/workers/jobs/{task_id}` | `X-Internal-Secret` | Poll Celery task status & result |
| `GET` | `/api/v1/workers/dlq` | `X-Internal-Secret` | Inspect Dead Letter Queue entries |

---

## 6. Running Tests

```bash
pytest -v
```

All 26 automated unit & integration tests execute offline in `<0.2s` using mocked Groq/QStash/Celery-eager boundaries.

---

## 7. Upcoming Phases (Out of Phase 2 Scope)

- **Phase 3**: Isolated Docker (`gVisor/Kata`) untrusted code sandbox, LangChain ReAct web scraper (Reddit/GeeksforGeeks), Redis gamified leaderboards.
- **Phase 4**: Granular topic-level AI remediation study plans and AI resume parsing.
- **Phase 5**: Company-Specific Track prompt tuning and Human-in-the-Loop draft ingestion.
