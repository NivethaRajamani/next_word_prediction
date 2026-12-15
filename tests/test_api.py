import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture(scope="module")
def client(trained):
    import os
    os.environ["NWP_ARTIFACT_DIR"] = str(trained)
    with TestClient(app) as c:
        yield c


def test_health_and_info(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True, "detail": None}
    info = client.get("/model-info").json()
    assert info["max_seq_len"] == 20 and info["parameters"] > 0


def test_ui_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "Next Word Prediction" in r.text


def test_predict(client):
    r = client.post("/predict", json={"text": "the government has", "top_k": 3})
    d = r.json()
    assert r.status_code == 200 and len(d["predictions"]) == 3
    assert d["predicted_word"] == d["predictions"][0]["word"] and d["generated_text"] is None


def test_predict_with_generation(client):
    d = client.post("/predict", json={"text": "the team", "num_words": 6, "seed": 1}).json()
    assert len(d["generated_text"].split()) == 6 and d["full_text"].startswith("the team ")
    again = client.post("/predict", json={"text": "the team", "num_words": 6, "seed": 1}).json()
    assert again["generated_text"] == d["generated_text"]


def test_oov_reported(client):
    d = client.post("/predict", json={"text": "the company zentronix"}).json()
    assert d["oov_tokens"] == ["zentronix"] and d["warnings"]


@pytest.mark.parametrize("payload", [{"text": ""}, {"text": "   "}, {}, {"text": "x", "top_k": 0},
                                      {"text": "x", "num_words": 1000}, {"text": "x", "temperature": -1}])
def test_validation_errors(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_503_when_model_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("NWP_ARTIFACT_DIR", str(tmp_path))
    with TestClient(app) as c:
        assert c.get("/health").json()["status"] == "degraded"
        assert c.post("/predict", json={"text": "hello"}).status_code == 503
