# Customer Churn Prediction

Predicts which subscription customers are likely to churn in the next 60 days, so a retention team
can spend its limited call-out budget on the customers who matter.

I built this as a portfolio project: the full path from synthetic-but-realistic data, through a
leakage-safe training setup, to a served scoring API with calibrated probabilities and per-customer
explanations.

## Problem

- One row per customer per monthly snapshot.
- Binary label: `churn` = customer cancelled within 60 days after the snapshot.
- Churn is imbalanced (~8% of rows), so accuracy is the wrong headline metric; I report
  ROC-AUC, PR-AUC, precision/recall and Brier score instead.
- The dataset is synthetic (`src/generate_data.py`) but the pipeline is exactly what I would run on
  real CRM data.

## Key design decisions

- **Three time windows, no leakage.** Fit on snapshots before 2024-07-01, calibrate on
  2024-07..09, test on the last quarter (2024-10-01 onwards). Each later step only sees earlier data.
- **Calibrated probabilities.** The LightGBM scores are isotonic-calibrated on a separate, later
  window, so a "0.7" actually means roughly a 70% churn rate. Brier score is reported per model to
  prove it.
- **Risk bands from a gains curve, not guesswork.** `high` = top 10% of calibrated test scores,
  `medium` = next 20% - so a call-capacity plan ("we can contact 500 customers") maps directly onto
  a threshold, and `models/lift_curve.png` shows how many churners each slice captures.
- **Explainability with SHAP.** Every score comes with its top drivers (e.g. "month-to-month
  contract +0.18, 5 support tickets +0.12"), and `models/shap_importance.png` shows the global
  picture. Retention staff see *why*, not just a number.
- **One scikit-learn Pipeline.** Median imputation + scaling for numeric columns, most-frequent
  imputation + one-hot encoding for categoricals, all fit inside the pipeline on the fit window only.
- **Class imbalance** handled with `class_weight="balanced"` (logistic regression) and
  `scale_pos_weight` (LightGBM).
- **Baseline first.** Logistic regression sets the bar; LightGBM must beat it to justify the extra
  complexity.

## Quickstart

```bash
python -m venv .venv && .venv\Scripts\activate     # Windows (use source .venv/bin/activate on Linux)
pip install -r requirements.txt

python src/generate_data.py       # writes data/customers.csv (~28,800 rows)
python src/train.py               # trains, calibrates, lift analysis, SHAP; saves to models/
python src/test_api.py            # smoke-tests all endpoints offline
python src/predict_batch.py       # scores samples/sample_customers.csv -> predictions/
uvicorn app:app --app-dir src --port 8000
```

Batch scoring with the included sample data (10 customers, high/medium/low risk, some missing values):

```bash
python src/predict_batch.py --input samples/sample_customers.csv --output predictions/churn_scores.csv
```

## API

Interactive docs at `http://127.0.0.1:8000/docs`.

| Endpoint | Body | Returns |
|---|---|---|
| `POST /score` | one customer | probability, risk band, top-3 SHAP reasons |
| `POST /score-batch` | `{"customers": [...]}` | probability + band per customer |
| `POST /top-n` | `{"customers": [...], "k": 500}` | top-k by risk, with reasons - the call-capacity view |
| `GET /health` | - | status |

Example:

```json
{
  "churn_probability": 0.71,
  "risk_band": "high",
  "reasons": [
    {"feature": "contract_type_month_to_month", "impact": 0.21},
    {"feature": "support_tickets_90d", "impact": 0.14},
    {"feature": "days_since_login", "impact": 0.09}
  ]
}
```

## Results

`python src/train.py` prints the model comparison (ROC-AUC, PR-AUC, precision, recall, Brier) plus
"top 10% of scored customers contains X% of all churners", and writes to `models/`:

- `metrics.json` - per-model metrics, lift deciles, top SHAP features
- `band_thresholds.json` - the high/medium cut-offs derived from the gains curve
- `lift_curve.png`, `shap_importance.png`

Numbers come from the run, so anyone can reproduce them.

## Repo layout

```
customer-churn-prediction/
├── src/
│   ├── generate_data.py      # synthetic customer snapshots with ~8% churn
│   ├── train.py              # fit/calibration/test time splits, isotonic, lift, SHAP
│   ├── explain.py            # SHAP helpers shared by training, API and CLI
│   ├── app.py                # FastAPI: /score, /score-batch, /top-n, /health
│   ├── predict_batch.py      # CSV batch scoring CLI (uses samples/ by default)
│   └── test_api.py           # offline smoke tests for all endpoints
├── samples/
│   └── sample_customers.csv  # 10 ready-to-score test customers (some with missing values)
├── requirements.txt
└── README.md
data/, models/ and predictions/ are generated at runtime and git-ignored.
```

## TODO

- Survival analysis (time-to-churn) instead of a fixed 60-day window.
- Measure the real business metric: retained customers per 100 retention calls, via a holdout group
  the retention team does not contact.
- Feature drift monitoring between refreshes (PSI on features and scores).
- Hyperparameter search with TimeSeriesSplit once there is a tuning window.
