import os
import pytest
from fastapi.testclient import TestClient

# Set test environment flags
os.environ["ENVIRONMENT"] = "test"
os.environ["DEBUG"] = "false"
os.environ["REDIS_REQUIRED"] = "false"
os.environ["GROQ_API_KEY"] = "mock-groq-key-for-unit-tests"

from app.main import app


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)
