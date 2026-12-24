import os
import sys

sys.path.append(os.path.abspath("src"))

from service import load_models, health, recommend, forecast


def test_service_functions():
    load_models(".")
    h = health()
    assert h["status"] == "ok"
    assert h["recommender_loaded"] is True
    assert h["forecaster_loaded"] is True

    r = recommend(["21", "23"], 3)
    assert "recommendations" in r
    assert len(r["recommendations"]) <= 3
    for item in r["recommendations"]:
        assert "product_id" in item
        assert "score" in item

    f = forecast("Plomberie", [10, 12, 11, 14, 15], 2)
    assert f["category"] == "Plomberie"
    assert len(f["forecast"]) == 2


from fastapi.testclient import TestClient
from api import app

client = TestClient(app)


def test_real_api_contract():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"

    res = client.post("/recommend", json={"session_items": ["21", "23"], "top_k": 2})
    assert res.status_code == 200
    assert "recommendations" in res.json()

    res = client.post("/forecast", json={"category": "Plomberie", "history": [10, 12, 11, 14, 15], "horizon": 2})
    assert res.status_code == 200
    assert len(res.json()["forecast"]) == 2