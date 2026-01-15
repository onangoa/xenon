import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from explain import band_for, make_explainer, top_reasons

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "churn_model.joblib"
FEATURE_COLUMNS_PATH = ROOT / "models" / "feature_columns.json"
BANDS_PATH = ROOT / "models" / "band_thresholds.json"
DEFAULT_INPUT = ROOT / "samples" / "sample_customers.csv"
DEFAULT_OUTPUT = ROOT / "predictions" / "churn_scores.csv"


def main():
    parser = argparse.ArgumentParser(description="Batch-score customer snapshots from a CSV")
    parser.add_argument("--input", type=str, default=str(DEFAULT_INPUT))
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT))
    parser.add_argument("--top-reasons", type=int, default=3)
    args = parser.parse_args()

    model = joblib.load(MODEL_PATH)
    feature_columns = json.loads(FEATURE_COLUMNS_PATH.read_text())
    bands = json.loads(BANDS_PATH.read_text()) if BANDS_PATH.exists() else {"high": 0.7, "medium": 0.4}

    df = pd.read_csv(args.input)
    missing = [c for c in feature_columns if c not in df.columns]
    if missing:
        raise SystemExit(f"input is missing required columns: {missing}")

    X = df[feature_columns].copy()
    inner = model.estimators_[0] if hasattr(model, "estimators_") else model
    prep = inner.named_steps["prep"]
    explainer = make_explainer(inner.named_steps["clf"])

    proba = model.predict_proba(X)[:, 1]
    out = df.copy()
    out["churn_probability"] = [round(float(p), 4) for p in proba]
    out["risk_band"] = [band_for(p, bands) for p in proba]

    for rank in range(1, args.top_reasons + 1):
        out[f"reason_{rank}"] = ""

    for i in range(len(out)):
        reasons = top_reasons(explainer, prep, X.iloc[[i]], args.top_reasons)
        for rank, reason in enumerate(reasons, start=1):
            out.loc[out.index[i], f"reason_{rank}"] = (
                f"{reason['feature']} ({reason['impact']:+.3f})"
            )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)

    print(f"scored {len(out)} customers -> {output_path}")
    print(out[["churn_probability", "risk_band"]].groupby("risk_band").size().to_string())
    print()
    print(out[["churn_probability", "risk_band", "reason_1"]].head(10).to_string())


if __name__ == "__main__":
    main()
