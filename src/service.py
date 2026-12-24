import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from models import SessionRNN, DemandLSTM

MODEL_DIR = os.getenv("MODEL_DIR", ".")
REC_PATH = os.path.join(MODEL_DIR, "gru_recommender.pt")
FORECAST_PATH = os.path.join(MODEL_DIR, "lstm_forecaster.pt")

rec_model = None
item2idx = {}
idx2item = {}

forecast_model = None
forecast_stats = {"mean": 20.0, "std": 5.0, "window": 5}


def load_models(model_dir=None):
    # Charge les poids entraînés depuis le dossier indiqué.
    global rec_model, item2idx, idx2item, forecast_model, forecast_stats
    global MODEL_DIR, REC_PATH, FORECAST_PATH
    if model_dir is not None:
        MODEL_DIR = model_dir
        REC_PATH = os.path.join(MODEL_DIR, "gru_recommender.pt")
        FORECAST_PATH = os.path.join(MODEL_DIR, "lstm_forecaster.pt")

    if os.path.exists(REC_PATH):
        ckpt = torch.load(REC_PATH, map_location="cpu")
        item2idx = ckpt["item2idx"]
        idx2item = ckpt["idx2item"]
        rec_model = SessionRNN(len(item2idx), embed_dim=32, hidden_dim=64, rnn_type="GRU")
        rec_model.load_state_dict(ckpt["model_state"])
        rec_model.eval()

    if os.path.exists(FORECAST_PATH):
        ckpt = torch.load(FORECAST_PATH, map_location="cpu")
        forecast_model = DemandLSTM(input_size=1, hidden_size=32)
        forecast_model.load_state_dict(ckpt["model_state"])
        forecast_model.eval()
        forecast_stats = {"mean": ckpt["mean"], "std": ckpt["std"], "window": ckpt["window"]}


def health():
    # Indique si les modèles sont chargés.
    return {
        "status": "ok",
        "recommender_loaded": rec_model is not None,
        "forecaster_loaded": forecast_model is not None,
    }


def recommend(session_items, top_k=5):
    # Recommande des articles à partir de la session courante.
    if rec_model is None:
        return {"error": "Modèle non chargé. Lancez d'abord le notebook module 5."}

    ids = [item2idx.get(i, 0) for i in session_items[-6:]]
    padded = [0] * (6 - len(ids)) + ids
    x = torch.tensor([padded], dtype=torch.long)

    with torch.no_grad():
        logits = rec_model(x)[0]
        probs = torch.softmax(logits, dim=0)
        top_scores, top_indices = torch.topk(probs, k=top_k + len(session_items))

    results = []
    for score, idx in zip(top_scores.tolist(), top_indices.tolist()):
        pid = idx2item.get(idx)
        if pid and pid not in session_items:
            results.append({"product_id": pid, "score": round(score, 4)})
        if len(results) == top_k:
            break

    return {
        "recommendations": results,
        "note": "Modèle entraîné sur sessions simulées sur le catalogue réel",
    }


def forecast(category, history, horizon=3):
    # Prévoit la demande future à partir de l'historique.
    if forecast_model is None:
        return {"error": "Modèle de prévision non chargé. Lancez d'abord le notebook module 5."}

    w = forecast_stats["window"]
    mean_v, std_v = forecast_stats["mean"], forecast_stats["std"]
    seq = history[-w:]
    if len(seq) < w:
        seq = [mean_v] * (w - len(seq)) + seq

    norm_seq = [(v - mean_v) / std_v for v in seq]
    preds = []

    with torch.no_grad():
        for _ in range(horizon):
            x = torch.tensor([norm_seq], dtype=torch.float32).unsqueeze(-1)
            next_norm = forecast_model(x).item()
            next_val = next_norm * std_v + mean_v
            preds.append(round(max(0.0, next_val), 2))
            norm_seq = norm_seq[1:] + [next_norm]

    return {
        "category": category,
        "forecast": preds,
        "note": "Prévision indicative basée sur données simulées",
    }
