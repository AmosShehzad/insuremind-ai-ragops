from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from services.gateway import main as gateway_main


class FakeResponse:
    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data
        self.status_code = 200

    def raise_for_status(self) -> None:
        pass

    def json(self) -> dict[str, Any]:
        return self._data


class FakeAsyncClient:
    def __init__(self, timeout: float, **kwargs: Any) -> None:
        pass

    async def __aenter__(self) -> FakeAsyncClient:
        return self

    async def __aexit__(self, exc_type, exc_value, traceback) -> None:
        pass

    async def post(self, url: str, *, json: dict[str, Any]) -> FakeResponse:
        if url.endswith("/embed"):
            return FakeResponse({"embeddings": [[0.0] * 384]})
        if url.endswith("/retrieve"):
            return FakeResponse({"chunks": []})
        if url.endswith("/generate"):
            return FakeResponse({"reply": "Test answer", "abstained": False})
        raise AssertionError(f"Unexpected internal service URL: {url}")


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(gateway_main.httpx, "AsyncClient", FakeAsyncClient)
    with TestClient(gateway_main.app) as test_client:
        yield test_client


def test_query_uses_question_field(client: TestClient) -> None:
    response = client.post(
        "/query",
        json={"question": "What risks are covered?"},
    )

    assert response.status_code == 200
    assert response.json()["question"] == "What risks are covered?"
    assert "query" not in response.json()


def test_query_accepts_legacy_query_field(client: TestClient) -> None:
    response = client.post(
        "/query",
        json={"query": "What risks are covered?"},
    )

    assert response.status_code == 200
    assert response.json()["question"] == "What risks are covered?"
    assert "query" not in response.json()


def test_query_rejects_conflicting_fields(client: TestClient) -> None:
    response = client.post(
        "/query",
        json={
            "question": "What risks are covered?",
            "query": "What are the exclusions?",
        },
    )

    assert response.status_code == 422


def test_query_rejects_empty_request(client: TestClient) -> None:
    response = client.post("/query", json={"top_k": 5})

    assert response.status_code == 422
