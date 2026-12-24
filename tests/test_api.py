from fastapi.testclient import TestClient
import sys
import os

sys.path.append(os.path.abspath("src"))
from mock_api import app

client = TestClient(app)

def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"

def test_recommend_contract():
    payload = {"session_items": ["21", "23"], "top_k": 3}
    res = client.post("/recommend", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert "recommendations" in data
    assert len(data["recommendations"]) <= 3
    for item in data["recommendations"]:
        assert "product_id" in item
        assert "score" in item

def test_forecast_contract():
    payload = {"category": "Plomberie", "history": [10, 12, 11, 14, 15], "horizon": 2}
    res = client.post("/forecast", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["category"] == "Plomberie"
    assert len(data["forecast"]) == 2
