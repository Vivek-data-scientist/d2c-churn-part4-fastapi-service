from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def transform_features(df: pd.DataFrame, model: dict[str, Any]) -> np.ndarray:
    """Apply the saved preprocessing metadata from model.pkl."""
    parts = []

    for col in model["numeric_cols"]:
        if col not in df.columns:
            raise ValueError(f"Missing numeric feature: {col}")
        x = pd.to_numeric(df[col], errors="coerce").fillna(model["medians"][col]).to_numpy(float)
        x = (x - model["means"][col]) / model["stds"][col]
        parts.append(x.reshape(-1, 1))

    for col in model["categorical_cols"]:
        if col not in df.columns:
            raise ValueError(f"Missing categorical feature: {col}")
        vals = df[col].fillna("Missing").astype(str)
        for category in model["categories"][col]:
            parts.append((vals == category).astype(float).to_numpy().reshape(-1, 1))

    X = np.hstack(parts)
    return np.hstack([np.ones((len(df), 1)), X])


def predict_probability(df: pd.DataFrame, model: dict[str, Any]) -> np.ndarray:
    X = transform_features(df, model)
    weights = np.asarray(model["weights"], dtype=float)
    logits = np.clip(X @ weights, -35, 35)
    return 1 / (1 + np.exp(-logits))


def risk_level(probability: float) -> str:
    if probability >= 0.70:
        return "high"
    if probability >= 0.40:
        return "medium"
    return "low"


def risk_explanation(row: dict[str, Any], probability: float, threshold: float) -> str:
    reasons = []
    if row.get("recency_days", 0) >= 120:
        reasons.append("stale purchase recency")
    if row.get("last_visit_days_ago", 0) >= 14:
        reasons.append("low recent web/app activity")
    if row.get("frequency_180d", 0) <= 1:
        reasons.append("low recent order frequency")
    if row.get("return_rate_180d", 0) >= 0.25:
        reasons.append("elevated return rate")
    if row.get("negative_ticket_rate_90d", 0) > 0 or row.get("ticket_count_90d", 0) >= 2:
        reasons.append("recent support friction")
    if row.get("sessions_30d", 0) >= 8 and probability < threshold:
        reasons.append("recent engagement lowers risk")
    if row.get("monetary_180d", 0) >= 3000 and probability < threshold:
        reasons.append("recent spend lowers risk")
    if not reasons:
        reasons.append("combined customer profile and behavioral signals")
    state = "above" if probability >= threshold else "below"
    return f"Risk is {state} the action threshold due to " + ", ".join(reasons[:3]) + "."
