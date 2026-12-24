def health():
    # État de la doublure.
    return {"status": "ok", "mode": "mock"}


def info():
    # Mêmes champs que le vrai service.
    return {
        "service": "recommandation",
        "version": "0.2.0",
        "models": {"recommend": "mock", "forecast": "mock"},
        "data_version": "mock",
        "products": 6,
    }


def recommend(session_items, top_k=5):
    # Réponses fabriquées fixes pour débloquer les autres modules.
    fake_catalog = ["21", "23", "27", "29", "30", "36"]
    recommendations = [item for item in fake_catalog if item not in session_items][:top_k]
    return {
        "recommendations": [
            {"product_id": pid, "score": round(0.9 - i * 0.1, 2)}
            for i, pid in enumerate(recommendations)
        ],
        "source": "mock",
        "note": "Réponse fabriquée (doublure)",
    }


def forecast(category, history, horizon=3):
    # Prévision fabriquée simple.
    last_val = history[-1] if history else 10.0
    preds = [round(last_val + (i + 1) * 1.5, 2) for i in range(horizon)]
    return {
        "category": category,
        "forecast": preds,
        "source": "mock",
        "note": "Réponse fabriquée (doublure)",
    }
