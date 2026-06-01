from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, List, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.model_utils import predict_probability, risk_explanation, risk_level


MODEL_PATH = Path(__file__).resolve().parents[1] / "model.pkl"


def load_model() -> dict[str, Any]:
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model artifact not found at {MODEL_PATH}")
    with MODEL_PATH.open("rb") as f:
        return pickle.load(f)


model = load_model()
app = FastAPI(
    title="D2C Churn Scoring API",
    version="1.0.0",
    description="Internal API for scoring 60-day churn risk from pre-snapshot customer features.",
)


class CustomerFeatures(BaseModel):
    customer_id: str = Field(..., min_length=1, example="CUST00001")
    snapshot_date: str = Field("2025-09-30", example="2025-09-30")
    city_tier: str = Field(..., example="Tier 1")
    age_group: str = Field(..., example="25-34")
    acquisition_channel: str = Field(..., example="Instagram")
    loyalty_tier: Optional[str] = Field(None, example="Silver")
    preferred_category: str = Field(..., example="Skin Care")
    marketing_consent: str = Field(..., example="Yes")
    recency_days: int = Field(..., ge=0)
    frequency_180d: int = Field(..., ge=0)
    monetary_180d: float = Field(..., ge=0)
    return_rate_180d: float = Field(..., ge=0, le=1)
    avg_discount_pct_180d: float = Field(..., ge=0, le=1)
    avg_rating_180d: Optional[float] = Field(None, ge=1, le=5)
    category_diversity_180d: int = Field(..., ge=0)
    ticket_count_90d: int = Field(..., ge=0)
    negative_ticket_rate_90d: float = Field(..., ge=0, le=1)
    avg_resolution_hours_90d: float = Field(..., ge=0)
    days_since_signup: int = Field(..., ge=0)
    sessions_30d: int = Field(..., ge=0)
    product_views_30d: int = Field(..., ge=0)
    cart_adds_30d: int = Field(..., ge=0)
    wishlist_adds_30d: int = Field(..., ge=0)
    abandoned_carts_30d: int = Field(..., ge=0)
    email_opens_30d: int = Field(..., ge=0)
    campaign_clicks_30d: int = Field(..., ge=0)
    last_visit_days_ago: int = Field(..., ge=0)


class PredictionResponse(BaseModel):
    customer_id: str
    churn_probability: float
    predicted_class: int
    risk_level: str
    threshold: float
    risk_explanation: str


class BatchPredictionResponse(BaseModel):
    count: int
    predictions: List[PredictionResponse]


def to_dict(payload: CustomerFeatures) -> dict[str, Any]:
    # Pydantic v1/v2 compatible enough for common course environments.
    return payload.dict()


def score_rows(rows: list[dict[str, Any]]) -> list[PredictionResponse]:
    try:
        df = pd.DataFrame(rows)
        probabilities = predict_probability(df, model)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unable to score payload: {exc}") from exc

    threshold = float(model["threshold"])
    responses = []
    for row, probability in zip(rows, probabilities):
        probability = float(probability)
        responses.append(PredictionResponse(
            customer_id=row["customer_id"],
            churn_probability=round(probability, 4),
            predicted_class=int(probability >= threshold),
            risk_level=risk_level(probability),
            threshold=round(threshold, 4),
            risk_explanation=risk_explanation(row, probability, threshold),
        ))
    return responses


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": True,
        "model_type": model.get("model_type", "unknown"),
        "threshold": model.get("threshold"),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: CustomerFeatures) -> PredictionResponse:
    return score_rows([to_dict(payload)])[0]


@app.post("/batch_predict", response_model=BatchPredictionResponse)
def batch_predict(payloads: List[CustomerFeatures]) -> BatchPredictionResponse:
    if not payloads:
        raise HTTPException(status_code=400, detail="Batch payload must contain at least one customer.")
    predictions = score_rows([to_dict(payload) for payload in payloads])
    return BatchPredictionResponse(count=len(predictions), predictions=predictions)
