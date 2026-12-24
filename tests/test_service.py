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


def test_session_vide_ou_inconnue():
    # Sans produit connu, on propose les articles populaires.
    for session in ([], ["inconnu"]):
        r = recommend(session, 3)
        assert r["source"] == "popularite"
        assert len(r["recommendations"]) == 3


def test_recommandation_sans_repetition():
    r = recommend(["21", "23"], 50)
    ids = [x["product_id"] for x in r["recommendations"]]
    assert r["source"] == "session"
    assert len(set(ids)) == 50
    assert "21" not in ids and "23" not in ids


def test_prevision_suit_l_echelle():
    # Si la demande est 10 fois plus grande, la prévision aussi.
    petit = forecast("Plomberie", [10, 12, 11, 14, 15], 1)["forecast"][0]
    grand = forecast("Plomberie", [100, 120, 110, 140, 150], 1)["forecast"][0]
    assert abs(grand - 10 * petit) < 0.1
    assert 100 < grand < 150


def test_historique_court_ou_nul():
    assert len(forecast("Plomberie", [12], 3)["forecast"]) == 3
    assert len(forecast("Plomberie", [0, 0, 0, 0, 0], 3)["forecast"]) == 3


def test_entrees_invalides():
    assert client.post("/recommend", json={"session_items": ["21"], "top_k": 5000}).status_code == 422
    assert client.post("/forecast", json={"category": "Plomberie", "history": []}).status_code == 422


def test_modele_absent(monkeypatch):
    import service
    monkeypatch.setattr(service, "rec_model", None)
    assert client.post("/recommend", json={"session_items": ["21"]}).status_code == 503


def test_meme_format_que_la_doublure():
    import mock_service
    assert recommend(["21"], 2).keys() == mock_service.recommend(["21"], 2).keys()
    assert forecast("Plomberie", [10], 2).keys() == mock_service.forecast("Plomberie", [10], 2).keys()


def test_info():
    import mock_service
    data = client.get("/info").json()
    assert data["products"] == 1762
    assert data["data_version"]
    assert data.keys() == mock_service.info().keys()


def test_baseline_categorie():
    from baselines import CategoryBaseline
    b = CategoryBaseline({"a": "x", "b": "x", "c": "y"})
    b.fit([["a", "b"], ["c", "b"]])
    assert b.predict(["a"]) == ["b"]
    assert b.predict([]) == []
