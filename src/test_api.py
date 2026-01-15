from fastapi.testclient import TestClient

from app import app

client = TestClient(app)

LOW_RISK_CUSTOMER = {
    "tenure_months": 55,
    "contract_type": "two_year",
    "payment_method": "credit_card",
    "internet_service": "fiber",
    "plan_tier": "premium",
    "auto_pay": 1,
    "monthly_charges": 61.0,
    "price_increase_pct": 0.0,
    "support_tickets_90d": 0,
    "complaints_12m": 0,
    "days_since_login": 1,
    "avg_session_minutes": 40.0,
    "email_open_rate": 0.65,
    "region": "west",
}

MEDIUM_RISK_CUSTOMER = {
    "tenure_months": 30,
    "contract_type": "one_year",
    "payment_method": "bank_transfer",
    "internet_service": "dsl",
    "plan_tier": "standard",
    "auto_pay": 0,
    "monthly_charges": 36.0,
    "price_increase_pct": 5.0,
    "support_tickets_90d": 1,
    "complaints_12m": 0,
    "days_since_login": 9,
    "avg_session_minutes": 18.0,
    "email_open_rate": 0.22,
    "region": "east",
}

HIGH_RISK_CUSTOMER = {
    "tenure_months": 2,
    "contract_type": "month_to_month",
    "payment_method": "cheque",
    "internet_service": "fiber",
    "plan_tier": "premium",
    "auto_pay": 0,
    "monthly_charges": 72.0,
    "price_increase_pct": 12.0,
    "support_tickets_90d": 5,
    "complaints_12m": 3,
    "days_since_login": 25,
    "avg_session_minutes": 5.0,
    "email_open_rate": 0.02,
    "region": "north",
}

BATCH = [LOW_RISK_CUSTOMER, MEDIUM_RISK_CUSTOMER, HIGH_RISK_CUSTOMER]


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_score_returns_probability_band_and_reasons():
    response = client.post("/score", json=HIGH_RISK_CUSTOMER)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["risk_band"] in {"low", "medium", "high"}
    assert 1 <= len(body["reasons"]) <= 3
    for reason in body["reasons"]:
        assert "feature" in reason and "impact" in reason


def test_score_with_missing_optional_fields():
    payload = dict(HIGH_RISK_CUSTOMER)
    payload.pop("support_tickets_90d")
    payload.pop("email_open_rate")
    response = client.post("/score", json=payload)
    assert response.status_code == 200


def test_high_risk_scores_above_low_risk():
    high = client.post("/score", json=HIGH_RISK_CUSTOMER).json()["churn_probability"]
    low = client.post("/score", json=LOW_RISK_CUSTOMER).json()["churn_probability"]
    assert high > low


def test_score_batch():
    response = client.post("/score-batch", json={"customers": BATCH})
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 3
    probabilities = [row["churn_probability"] for row in body["results"]]
    assert probabilities[2] > probabilities[0]


def test_top_n_ranks_and_caps():
    response = client.post("/top-n", json={"customers": BATCH, "k": 2})
    assert response.status_code == 200
    body = response.json()
    assert body["k"] == 2 and body["total"] == 3
    assert len(body["results"]) == 2
    first = body["results"][0]["churn_probability"]
    second = body["results"][1]["churn_probability"]
    assert first >= second
    for row in body["results"]:
        assert row["customer"]["contract_type"] in {
            "month_to_month", "one_year", "two_year"}
        assert 1 <= len(row["reasons"]) <= 2


if __name__ == "__main__":
    test_health()
    test_score_returns_probability_band_and_reasons()
    test_score_with_missing_optional_fields()
    test_high_risk_scores_above_low_risk()
    test_score_batch()
    test_top_n_ranks_and_caps()
    print("api smoke tests passed")
