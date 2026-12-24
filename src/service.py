import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from models import SessionRNN, DemandLSTM

MODEL_DIR = os.getenv("MODEL_DIR", ".")
REC_PATH = os.path.join(MODEL_DIR, "gru_recommender.pt")
FORECAST_PATH = os.path.join(MODEL_DIR, "lstm_forecaster.pt")

VERSION = "0.2.0"

rec_model = None
data_version = None
item2idx = {}
idx2item = {}
popular_items = []
REC_NOTE = "Modèle entraîné sur sessions simulées sur le catalogue réel"

forecast_model = None
forecast_window = 5


def load_models(model_dir=None):
    # Charge les poids entraînés depuis le dossier indiqué.
    global rec_model, data_version, item2idx, idx2item, popular_items, forecast_model, forecast_window
    global MODEL_DIR, REC_PATH, FORECAST_PATH
    if model_dir is not None:
        MODEL_DIR = model_dir
        REC_PATH = os.path.join(MODEL_DIR, "gru_recommender.pt")
        FORECAST_PATH = os.path.join(MODEL_DIR, "lstm_forecaster.pt")

    if os.path.exists(REC_PATH):
        ckpt = torch.load(REC_PATH, map_location="cpu")
        item2idx = ckpt["item2idx"]
        idx2item = ckpt["idx2item"]
        popular_items = ckpt["popular_items"]
        data_version = ckpt["data_version"]
        rec_model = SessionRNN(len(item2idx), embed_dim=32, hidden_dim=64, rnn_type="GRU")
        rec_model.load_state_dict(ckpt["model_state"])
        rec_model.eval()

    if os.path.exists(FORECAST_PATH):
        ckpt = torch.load(FORECAST_PATH, map_location="cpu")
        forecast_model = DemandLSTM(input_size=1, hidden_size=32)
        forecast_model.load_state_dict(ckpt["model_state"])
        forecast_model.eval()
        forecast_window = ckpt["window"]


def health():
    # Indique si les modèles sont chargés.
    return {
        "status": "ok",
        "recommender_loaded": rec_model is not None,
        "forecaster_loaded": forecast_model is not None,
    }


def info():
    # Décrit la version du service, les modèles et les données.
    return {
        "service": "recommandation",
        "version": VERSION,
        "models": {"recommend": "GRU", "forecast": "LSTM"},
        "data_version": data_version,
        "products": len(item2idx),
    }


def recommend(session_items, top_k=5):
    # Recommande des articles à partir de la session courante.
    if rec_model is None:
        return {"error": "Modèle non chargé. Lancez d'abord le notebook module 5."}

    # On ignore les produits que le modèle ne connaît pas.
    ids = [item2idx[i] for i in session_items if i in item2idx][-6:]

    if not ids:
        # Session vide ou inconnue : on propose les articles populaires.
        recs = [p for p in popular_items if p not in session_items][:top_k]
        results = [{"product_id": p, "score": 0.0} for p in recs]
        return {"recommendations": results, "source": "popularite", "note": REC_NOTE}

    padded = [0] * (6 - len(ids)) + ids
    x = torch.tensor([padded], dtype=torch.long)

    with torch.no_grad():
        probs = torch.softmax(rec_model(x)[0], dim=0)
    scores, indices = torch.sort(probs, descending=True)

    results = []
    for score, idx in zip(scores.tolist(), indices.tolist()):
        if len(results) >= top_k:
            break
        pid = idx2item.get(idx)
        if pid and pid not in session_items:
            results.append({"product_id": pid, "score": round(score, 4)})

    return {"recommendations": results, "source": "session", "note": REC_NOTE}


def forecast(category, history, horizon=3):
    # Prévoit la demande future à partir de l'historique.
    if forecast_model is None:
        return {"error": "Modèle de prévision non chargé. Lancez d'abord le notebook module 5."}

    seq = list(history[-forecast_window:])
    # Historique trop court : on répète la première valeur.
    seq = [seq[0]] * (forecast_window - len(seq)) + seq
    preds = []

    with torch.no_grad():
        for _ in range(horizon):
            # Même normalisation que dans le notebook : on divise par la moyenne de la fenêtre.
            scale = sum(seq) / len(seq) or 1.0
            x = torch.tensor([[v / scale - 1 for v in seq]], dtype=torch.float32).unsqueeze(-1)
            next_val = max(0.0, (forecast_model(x).item() + 1) * scale)
            preds.append(round(next_val, 2))
            seq = seq[1:] + [next_val]

    return {
        "category": category,
        "forecast": preds,
        "source": "lstm",
        "note": "Prévision indicative basée sur données simulées",
    }
