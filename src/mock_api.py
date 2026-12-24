import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import List

from mock_service import health, info, recommend, forecast

app = FastAPI(title="Module 5 - Doublure C6 (Mock)")


class RecommendRequest(BaseModel):
    session_items: List[str]
    top_k: int = Field(5, ge=1, le=50)


class ForecastRequest(BaseModel):
    category: str
    history: List[float] = Field(min_length=1)
    horizon: int = Field(3, ge=1, le=12)


@app.get("/health")
def health_endpoint():
    return health()


@app.get("/info")
def info_endpoint():
    return info()


@app.post("/recommend")
def recommend_endpoint(req: RecommendRequest):
    return recommend(req.session_items, req.top_k)


@app.post("/forecast")
def forecast_endpoint(req: ForecastRequest):
    return forecast(req.category, req.history, req.horizon)


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", 8005))
    uvicorn.run(app, host="0.0.0.0", port=port)
