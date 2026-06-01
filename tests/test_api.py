import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)
SINGLE_PAYLOAD = json.loads(Path("sample_request_single.json").read_text())
BATCH_PAYLOAD = json.loads(Path("sample_request_batch.json").read_text())


def test_health_returns_ok():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True


def test_predict_returns_churn_response():
    response = client.post("/predict", json=SINGLE_PAYLOAD)
    assert response.status_code == 200
    data = response.json()
    assert data["customer_id"] == SINGLE_PAYLOAD["customer_id"]
    assert 0 <= data["churn_probability"] <= 1
    assert data["predicted_class"] in [0, 1]
    assert data["risk_level"] in ["low", "medium", "high"]
    assert data["risk_explanation"]


def test_batch_predict_returns_all_customers():
    response = client.post("/batch_predict", json=BATCH_PAYLOAD)
    assert response.status_code == 200
    data = response.json()
    assert data["count"] == len(BATCH_PAYLOAD)
    assert len(data["predictions"]) == len(BATCH_PAYLOAD)


def test_validation_rejects_invalid_return_rate():
    bad_payload = dict(SINGLE_PAYLOAD)
    bad_payload["return_rate_180d"] = 1.5
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


def test_empty_batch_rejected():
    response = client.post("/batch_predict", json=[])
    assert response.status_code == 400
