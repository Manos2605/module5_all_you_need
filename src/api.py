import os
import sys
from contextlib import asynccontextmanager

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List

from service import load_models, health, info, recommend, forecast

MODEL_DIR = os.getenv("MODEL_DIR", ".")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Charge les modèles au démarrage du serveur.
    load_models(MODEL_DIR)
    yield


app = FastAPI(title="AllYouNeed 237 - Service Recommandation & Prévision (C6)", lifespan=lifespan)


class RecommendRequest(BaseModel):
    session_items: List[str]
    top_k: int = Field(5, ge=1, le=50)


class ForecastRequest(BaseModel):
    category: str
    history: List[float] = Field(min_length=1)
    horizon: int = Field(3, ge=1, le=12)


def check(result):
    # Modèle absent : on renvoie une vraie erreur HTTP.
    if "error" in result:
        raise HTTPException(status_code=503, detail=result["error"])
    return result


@app.get("/health")
def health_endpoint():
    return health()


@app.get("/info")
def info_endpoint():
    return info()


@app.post("/recommend")
def recommend_endpoint(req: RecommendRequest):
    return check(recommend(req.session_items, req.top_k))


@app.post("/forecast")
def forecast_endpoint(req: ForecastRequest):
    return check(forecast(req.category, req.history, req.horizon))