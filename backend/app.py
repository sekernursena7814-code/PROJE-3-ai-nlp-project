from __future__ import annotations

import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

try:
    from model.sentiment import SentimentService
except ModuleNotFoundError:
    from backend.model.sentiment import SentimentService

load_dotenv()


class PredictionRequest(BaseModel):
    text: str = Field(min_length=1, max_length=10000)


class PredictionResponse(BaseModel):
    label: str
    score: float


@asynccontextmanager
async def lifespan(_: FastAPI):
    app.state.sentiment_service = SentimentService()
    yield


app = FastAPI(
    title="AI NLP Sentiment API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:8501").split(","),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    try:
        result = app.state.sentiment_service.predict(request.text)
        return PredictionResponse(**result.to_dict())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
