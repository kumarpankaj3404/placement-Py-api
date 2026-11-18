# PlacePrep Secure - Backend Python AI & Worker Service (`placement-Py-api`)

[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg?style=flat&logo=FastAPI&logoColor=white)](https://fastapi.tiangolo.com)
[![Python 3.13+](https://img.shields.io/badge/Python-3.13+-3776AB.svg?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-LangChain--Groq-1C3C3C.svg?style=flat)](https://python.langchain.com/)
[![Redis](https://img.shields.io/badge/Redis-Upstash%20%2F%20Docker-DC382D.svg?style=flat&logo=redis&logoColor=white)](https://upstash.com/)

**Role**: Pankaj Kumar — Senior Python Backend Developer  
**Phase**: Phase 1 (Foundation, Identity & Infrastructure Setup)  
**System**: PlacePrep Secure Ecosystem

---

## 1. Overview & Architecture

`placement-Py-api` is the high-performance Python backend service in the PlacePrep Secure architecture. Built with **FastAPI**, **LangChain-Groq**, and **Upstash Redis**, it serves as the core engine for:
1. Ultra-fast LLM generation and agentic scraping (Phase 2 & 3).
2. Distributed caching, live leaderboards, and authoritative timers via Upstash Redis.
3. Asynchronous evaluation pipelines and Docker sandbox orchestration (Phase 3).

### Phase 1 Deliverables (Assigned to Pankaj Kumar)
- **FastAPI Production Boilerplate**: Clean layered architecture adhering to the 12-factor application pattern, lifespan management, asynchronous routing, and OpenAPI/Swagger documentation.
- **LangChain / Groq Wrapper**: Production wrapper around Groq Cloud API using `langchain-groq` (targeting `llama-3.3-70b-versatile` with `llama-3.1-8b-instant` fallback), connection diagnostics, and health probes.
- **Upstash Redis Integration**: Resilient async Redis connection pool supporting both local development (`redis://`) and Upstash TLS (`rediss://`), auto-reconnection, and cache operations.
- **Observability & Distributed Tracing**: Structured logging with `correlation_id` injection and `X-Process-Time` latency benchmarking headers.
- **DevOps Setup**: Multi-stage `Dockerfile`, `docker-compose.yml` for local Redis, environment templates, and automated pytest suite.

---

## 2. Directory Structure

```text
placement-Py-api/
├── .env.example              # Environment variables template
├── .gitignore                # Git ignore configuration
├── Dockerfile                # Production multi-stage Docker container build
├── docker-compose.yml        # Local development compose (FastAPI + Redis 7)
├── requirements.txt          # Production dependencies
├── pytest.ini                # Pytest configuration
├── README.md                 # Architecture and setup guide
├── app/
│   ├── __init__.py           # Application package metadata
│   ├── main.py               # App factory, lifespan context, and global middleware
│   ├── api/
│   │   ├── __init__.py
│   │   └── v1/
│   │       ├── __init__.py
│   │       ├── router.py     # Aggregates V1 endpoint routers
│   │       └── endpoints/
│   │           ├── __init__.py
│   │           ├── health.py # Cloud & container health probes (/health, /api/v1/health)
│   │           └── system.py # Diagnostics, Redis cache test, and Groq test endpoints
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py         # Pydantic-settings configuration with .env validation
│   │   ├── logging.py        # Structured logging with correlation ID propagation
│   │   └── middlewares.py    # X-Correlation-ID & X-Process-Time middlewares
│   ├── schemas/
│   │   ├── __init__.py
│   │   ├── health.py         # Health and readiness response models
│   │   └── system.py         # Diagnostic request/response schemas
│   └── services/
│       ├── __init__.py
│       ├── redis_service.py  # Async Upstash / Redis client manager & caching methods
│       └── llm_service.py    # LangChain-Groq wrapper with fallback and healthcheck
└── tests/
    ├── __init__.py
    ├── conftest.py           # Pytest fixtures and test client
    ├── test_health.py        # Health and middleware tests
    └── test_services.py      # Settings, Groq, and Redis unit tests
```

---

## 3. Configuration & Environment Variables

Create your `.env` file from `.env.example`:

```bash
cp .env.example .env
```

| Variable | Description | Default |
|---|---|---|
| `PROJECT_NAME` | Service display name | `"PlacePrep Secure AI Service"` |
| `ENVIRONMENT` | Runtime environment (`development`, `staging`, `production`) | `development` |
| `DEBUG` | Enable debug mode and interactive documentation | `true` |
| `API_V1_STR` | Prefix for API version 1 | `/api/v1` |
| `HOST` | Bind host address | `0.0.0.0` |
| `PORT` | Bind port number | `8000` |
| `CORS_ORIGINS` | JSON list or comma-separated origins allowed | `["http://localhost:3000", ...]` |
| `GROQ_API_KEY` | Groq Cloud API Key (`gsk_...`) | `""` |
| `GROQ_MODEL` | Primary LLM model | `llama-3.3-70b-versatile` |
| `GROQ_FALLBACK_MODEL`| Fallback fast model | `llama-3.1-8b-instant` |
| `GROQ_TEMPERATURE` | Default LLM generation temperature | `0.2` |
| `REDIS_URL` | Redis connection URL (`redis://` or `rediss://` for Upstash) | `redis://localhost:6379/0` |
| `REDIS_SSL` | Enable TLS/SSL connection (auto-detected if `rediss://`) | `false` |
| `REDIS_REQUIRED` | Fail startup if Redis is unreachable (set `true` in prod) | `false` |

---

## 4. Getting Started

### Local Setup (Virtual Environment)

1. **Create and activate a virtual environment**:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Start the FastAPI application**:
   ```bash
   uvicorn app.main:app --reload --port 8000
   ```

4. **Access the API Docs**:
   - Interactive Swagger UI: [http://localhost:8000/docs](http://localhost:8000/docs)
   - ReDoc documentation: [http://localhost:8000/redoc](http://localhost:8000/redoc)
   - Health Probe: [http://localhost:8000/health](http://localhost:8000/health)

---

### Docker Development Setup

To run the application alongside a local Redis container:

```bash
docker compose up --build
```

---

## 5. Running Tests

Run the test suite with `pytest`:

```bash
pytest -v
```

All 7 core test suites execute in `<0.1s` covering:
- Service health check probes
- Distributed tracing correlation ID headers
- Response time tracking
- Pydantic configuration parsing
- Groq wrapper status
- Redis connection failure resilience

---

## 6. Integration Roadmap (Upcoming Phases)

- **Phase 2**: Integration with Celery worker for async Upstash QStash consumption, multi-format AI generation (Simulation, UI, SQL) via Groq.
- **Phase 3**: Code execution in Azure Container Apps Docker sandbox, Anti-Cheat live proctoring telemetry, LangChain ReAct web scraper for MNC patterns.
- **Phase 4**: Granular analytics remediation generation (identifying sub-topic weaknesses from PostgreSQL / Azure SQL).
