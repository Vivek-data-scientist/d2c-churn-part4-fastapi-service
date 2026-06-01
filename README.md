# Part 4: FastAPI Churn Scoring Service

This repository contains a standalone FastAPI service that loads a saved churn model and returns 60-day churn-risk predictions for a CRM system.

## Project Structure

```text
app/main.py              FastAPI app and endpoint definitions
app/model_utils.py       Model scoring and risk explanation helpers
model.pkl                Saved churn model artifact
sample_request_single.json
sample_request_batch.json
tests/test_api.py        API tests
monitoring_plan.md       Monitoring and responsible-use plan
data/raw/                Dataset package used for reproducibility
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the API

```bash
uvicorn app.main:app --reload
```

Open the interactive docs at `http://127.0.0.1:8000/docs`.

## Endpoints

### GET /health

Returns API and model status.

Sample response:

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_type": "regularized_logistic_classifier_numpy",
  "threshold": 0.24
}
```

### POST /predict

Scores one customer feature payload.

Sample request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d @sample_request_single.json
```

Sample response:

```json
{
  "customer_id": "CUST00001",
  "churn_probability": 0.722,
  "predicted_class": 1,
  "risk_level": "high",
  "threshold": 0.24,
  "risk_explanation": "Risk is above the action threshold due to low recent web/app activity, low recent order frequency."
}
```

### POST /batch_predict

Scores multiple customer payloads.

```bash
curl -X POST http://127.0.0.1:8000/batch_predict \
  -H "Content-Type: application/json" \
  -d @sample_request_batch.json
```

## Run Tests

```bash
pytest
```

The tests cover `/health`, `/predict`, `/batch_predict`, validation failure, and empty-batch error handling.

## Model and Data Notes

The API loads `model.pkl`, a plain pickle dictionary containing preprocessing metadata, model coefficients, and the selected decision threshold. The model uses the provided `rfm_modeling_snapshot.csv`, which contains features available on or before the customer snapshot date, 2025-09-30. Post-snapshot orders are not used as input features.

## Docker

Build and run:

```bash
docker build -t d2c-churn-api .
docker run -p 8000:8000 d2c-churn-api
```
