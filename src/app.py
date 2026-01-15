import json
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

from explain import band_for, make_explainer, top_reasons

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "churn_model.joblib"
FEATURE_COLUMNS_PATH = ROOT / "models" / "feature_columns.json"
BANDS_PATH = ROOT / "models" / "band_thresholds.json"

model = joblib.load(MODEL_PATH)
feature_columns = json.loads(FEATURE_COLUMNS_PATH.read_text())
if BANDS_PATH.exists():
    bands = json.loads(BANDS_PATH.read_text())
else:
    bands = {"high": 0.7, "medium": 0.4}

inner = model.estimators_[0] if hasattr(model, "estimators_") else model
prep = inner.named_steps["prep"]
explainer = make_explainer(inner.named_steps["clf"])

app = FastAPI(
    title="Customer churn scoring API",
    description="Scores customer snapshots: probability, risk band and SHAP reasons. "
                "Supports single, batch and top-N (call-capacity) scoring.",
)


class CustomerFeatures(BaseModel):
    tenure_months: int
    contract_type: str
    payment_method: str
    internet_service: str
    plan_tier: str
    auto_pay: int = 0
    monthly_charges: float
    price_increase_pct: float = 0.0
    support_tickets_90d: float | None = None
    complaints_12m: int = 0
    days_since_login: int
    avg_session_minutes: float
    email_open_rate: float | None = None
    region: str


class BatchRequest(BaseModel):
    customers: list[CustomerFeatures]


class TopNRequest(BatchRequest):
    k: int = 500


def frame(customer: CustomerFeatures) -> pd.DataFrame:
    return pd.DataFrame([customer.model_dump()])[feature_columns]


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/score")
def score(customer: CustomerFeatures):
    X = frame(customer)
    proba = float(model.predict_proba(X)[0, 1])
    return {
        "churn_probability": round(proba, 4),
        "risk_band": band_for(proba, bands),
        "reasons": top_reasons(explainer, prep, X, 3),
    }


@app.post("/score-batch")
def score_batch(request: BatchRequest):
    results = []
    for index, customer in enumerate(request.customers):
        X = frame(customer)
        proba = float(model.predict_proba(X)[0, 1])
        results.append({
            "index": index,
            "churn_probability": round(proba, 4),
            "risk_band": band_for(proba, bands),
        })
    return {"count": len(results), "results": results}


@app.post("/top-n")
def top_n(request: TopNRequest):
    scored = []
    for customer in request.customers:
        X = frame(customer)
        proba = float(model.predict_proba(X)[0, 1])
        scored.append((proba, customer))
    scored.sort(key=lambda pair: pair[0], reverse=True)

    k = max(0, min(request.k, len(scored)))
    results = []
    for proba, customer in scored[:k]:
        X = frame(customer)
        results.append({
            "customer": customer.model_dump(),
            "churn_probability": round(proba, 4),
            "risk_band": band_for(proba, bands),
            "reasons": top_reasons(explainer, prep, X, 2),
        })
    return {"k": k, "total": len(scored), "results": results}
