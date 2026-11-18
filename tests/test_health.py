from fastapi.testclient import TestClient


def test_root_redirect(client: TestClient):
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 307
    assert response.headers["location"] == "/docs"


def test_health_check_endpoint(client: TestClient):
    response = client.get("/health")
    assert response.status_code == 200

    data = response.json()
    assert "status" in data
    assert "version" in data
    assert "uptime_seconds" in data
    assert "redis" in data
    assert "groq" in data

    # Verify custom middleware headers
    assert "x-correlation-id" in response.headers
    assert "x-process-time" in response.headers


def test_api_v1_health_check(client: TestClient):
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["project_name"] == "PlacePrep Secure AI Service"


def test_system_info_endpoint(client: TestClient):
    from app.core.config import settings
    response = client.get("/api/v1/system/info")
    assert response.status_code == 200
    data = response.json()
    assert "python_version" in data
    assert "groq_models" in data
    assert data["groq_models"]["primary"] == settings.GROQ_MODEL
