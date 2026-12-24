import os
import sys
from contextlib import asynccontextmanager

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI
from pydantic import BaseModel
from typing import List

from service import load_models, health, recommend, forecast
from models import SessionRNN, DemandLSTM  # noqa: F401 (compatibilité)

MODEL_DIR = os.getenv("MODEL_DIR", ".")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Charge les modèles au démarrage du serveur.
    load_models(MODEL_DIR)
    yield


app = FastAPI(title="AllYouNeed 237 - Service Recommandation & Prévision (C6)", lifespan=lifespan)


class RecommendRequest(BaseModel):
    session_items: List[str]
    top_k: int = 5


class ForecastRequest(BaseModel):
    category: str
    history: List[float]
    horizon: int = 3


@app.get("/health")
def health_endpoint():
    return health()


@app.post("/recommend")
def recommend_endpoint(req: RecommendRequest):
    return recommend(req.session_items, req.top_k)


@app.post("/forecast")
def forecast_endpoint(req: ForecastRequest):
    return forecast(req.category, req.history, req.horizon)