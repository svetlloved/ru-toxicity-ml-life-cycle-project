import json
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from toxicity.api import Version, create_app


class StubModel:
    def __init__(self) -> None:
        self.inputs: list[str] = []
        self.score = 0.5

    def predict_proba(self, texts: list[str]) -> list[float]:
        self.inputs.extend(texts)
        return [self.score]


@pytest.fixture
def model():
    return StubModel()


@pytest.fixture
def client(model):
    version = Version(version="test-v1", run_id="demo")
    with TestClient(create_app(lambda: (version, model))) as client:
        yield client


def test_status_and_version(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/version").json() == {"version": "test-v1", "run_id": "demo"}


def test_predict(client, model, capsys):
    text = "Синтетическое сообщение"
    response = client.post("/predict", json={"text": f"   {text}  "})
    assert response.status_code == 200
    payload = response.json()
    assert payload["request_id"] == str(UUID(response.headers["X-Request-ID"]))
    assert payload["label"] == "toxic"
    assert payload["toxic_probability"] == 0.5
    assert payload["version"] == "test-v1"
    assert model.inputs == [text]
    line = capsys.readouterr().out
    log = json.loads(line)
    assert log["request_id"] == payload["request_id"]
    assert log["input_chars"] == len(text)
    assert log["result"] == "toxic"
    assert text not in line


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"text": "  "},
        {"text": 1},
        {"text": None},
        {"text": "x" * 2001},
        {"text": "private\0example"},
        {"text": "x", "private": "do not log"},
    ],
)
def test_invalid_input(client, model, payload, capsys):
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    assert model.inputs == []
    assert response.json()["request_id"] == response.headers["X-Request-ID"]
    line = capsys.readouterr().out
    assert json.loads(line)["status"] == 422
    assert "private" not in line + response.text


def test_broken_model(client, model):
    model.score = float("nan")
    response = client.post("/predict", json={"text": "пример"})
    assert response.status_code == 503
    assert response.headers["X-Request-ID"]
