import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import pytest
from fastapi.testclient import TestClient

from api.main import create_app


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("RAG_VECTORSTORE_PROVIDER", "memory")
    monkeypatch.setenv("RAG_LLM_PROVIDER", "stub")
    app = create_app()
    with TestClient(app) as c:
        yield c


def test_healthz(client):
    assert client.get("/healthz").json()["status"] == "ok"


def test_query_endpoint_returns_refusal_on_empty_index(client):
    resp = client.post("/v1/query", json={"question": "What defines an 8/8 match?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["refused"] is True


def test_ingest_requires_api_key(client):
    resp = client.post("/v1/ingest", json={"corpus_dir": "/tmp", "rebuild": False})
    assert resp.status_code in (403, 503)
