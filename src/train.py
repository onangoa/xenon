import json
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from explain import make_explainer, shap_row_values, clean_feature_names

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "customers.csv"
MODELS_DIR = ROOT / "models"

CALIB_CUTOFF = "2024-07-01"
TEST_CUTOFF = "2024-10-01"
DROP_COLS = ["customer_id", "snapshot_date", "churn"]


def load_splits():
    df = pd.read_csv(DATA_PATH, parse_dates=["snapshot_date"])
    fit = df[df["snapshot_date"] < CALIB_CUTOFF]
    calib = df[(df["snapshot_date"] >= CALIB_CUTOFF) & (df["snapshot_date"] < TEST_CUTOFF)]
    test = df[df["snapshot_date"] >= TEST_CUTOFF]

    def xy(part):
        return part.drop(columns=DROP_COLS), part["churn"]

    X_fit, y_fit = xy(fit)
    X_calib, y_calib = xy(calib)
    X_test, y_test = xy(test)
    return X_fit, y_fit, X_calib, y_calib, X_test, y_test


def build_preprocessor(X):
    num_cols = X.select_dtypes("number").columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])


def evaluate(pipeline, X_eval, y_eval):
    proba = pipeline.predict_proba(X_eval)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_eval, proba)), 4),
        "pr_auc": round(float(average_precision_score(y_eval, proba)), 4),
        "precision": round(float(precision_score(y_eval, pred)), 4),
        "recall": round(float(recall_score(y_eval, pred)), 4),
        "brier": round(float(brier_score_loss(y_eval, proba)), 4),
    }


def build_lgbm(scale_pos_weight, prep):
    return Pipeline([
        ("prep", prep),
        ("clf", lgb.LGBMClassifier(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=31,
            scale_pos_weight=scale_pos_weight,
            random_state=42,
            verbose=-1,
        )),
    ])


def lift_deciles(proba, y_true):
    order = np.argsort(proba)[::-1]
    y_sorted = np.asarray(y_true)[order]
    total_positive = y_sorted.sum()
    cumulative = np.cumsum(y_sorted)
    n = len(y_sorted)

    deciles = []
    for pct in (10, 20, 30, 40, 50, 60, 70, 80, 90, 100):
        i = max(1, int(round(n * pct / 100)))
        deciles.append({
            "top_pct": pct,
            "capture": round(float(cumulative[i - 1] / total_positive), 4),
            "precision": round(float(y_sorted[:i].mean()), 4),
        })
    return deciles, y_sorted, cumulative, total_positive, n


def save_lift_curve(y_sorted, cumulative, total_positive, n, out_path):
    pct_contacted = np.arange(1, n + 1) / n * 100.0
    pct_captured = cumulative / total_positive * 100.0

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(pct_contacted, pct_captured, label="model")
    ax.plot([0, 100], [0, 100], "--", color="grey", label="random")
    ax.set_xlabel("% of customers contacted")
    ax.set_ylabel("% of churners captured")
    ax.set_title("Gains curve (calibrated model, test quarter)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def save_shap_importance(lgbm, X_test, out_path, top_n=15):
    prep = lgbm.named_steps["prep"]
    clf = lgbm.named_steps["clf"]
    explainer = make_explainer(clf)
    X_transformed = prep.transform(X_test)
    values = shap_row_values(explainer, X_transformed)
    mean_abs = np.abs(values).mean(axis=0)
    names = clean_feature_names(prep)

    top = sorted(zip(names, mean_abs), key=lambda kv: kv[1], reverse=True)[:top_n]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh([k for k, _ in top][::-1], [v for _, v in top][::-1])
    ax.set_xlabel("mean |SHAP value|")
    ax.set_title("What drives churn (SHAP, test quarter)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)

    all_pairs = sorted(zip(names, mean_abs), key=lambda kv: kv[1], reverse=True)
    return [
        {"feature": name, "mean_abs_shap": round(float(value), 4)}
        for name, value in all_pairs[:10]
    ]


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    X_fit, y_fit, X_calib, y_calib, X_test, y_test = load_splits()
    print(f"fit rows: {len(X_fit)}  calib rows: {len(X_calib)}  test rows: {len(X_test)}  "
          f"churn rates: fit={y_fit.mean():.3f} calib={y_calib.mean():.3f} test={y_test.mean():.3f}")

    scale_pos_weight = float((y_fit == 0).sum()) / float((y_fit == 1).sum())

    logreg = Pipeline([
        ("prep", build_preprocessor(X_fit)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    lgbm = build_lgbm(scale_pos_weight, build_preprocessor(X_fit))

    logreg.fit(X_fit, y_fit)
    lgbm.fit(X_fit, y_fit)

    try:
        from sklearn.frozen import FrozenEstimator
        calibrated = CalibratedClassifierCV(FrozenEstimator(lgbm), method="isotonic")
    except ImportError:
        calibrated = CalibratedClassifierCV(lgbm, method="isotonic", cv="prefit")
    calibrated.fit(X_calib, y_calib)

    results = {
        "logreg_baseline": evaluate(logreg, X_test, y_test),
        "lightgbm_raw": evaluate(lgbm, X_test, y_test),
        "lightgbm_calibrated": evaluate(calibrated, X_test, y_test),
    }
    for name, metrics in results.items():
        print(f"{name:>22}: {metrics}")
    print("selected model: lightgbm_calibrated (isotonic, fit on 2024-07..09 window)")

    proba = calibrated.predict_proba(X_test)[:, 1]
    deciles, y_sorted, cumulative, total_positive, n = lift_deciles(proba, y_test)
    top10_capture = deciles[0]["capture"]
    print(f"top 10% of scored customers contains {top10_capture:.1%} of all churners")

    bands = {
        "high": round(float(np.quantile(proba, 0.90)), 4),
        "medium": round(float(np.quantile(proba, 0.70)), 4),
        "basis": "calibrated probabilities on the held-out test quarter; high = top 10%, medium = next 20%",
    }

    top_shap = save_shap_importance(lgbm, X_test, MODELS_DIR / "shap_importance.png")
    save_lift_curve(y_sorted, cumulative, total_positive, n, MODELS_DIR / "lift_curve.png")

    joblib.dump(calibrated, MODELS_DIR / "churn_model.joblib")
    (MODELS_DIR / "feature_columns.json").write_text(
        json.dumps(list(X_fit.columns), indent=2)
    )
    (MODELS_DIR / "band_thresholds.json").write_text(json.dumps(bands, indent=2))
    (MODELS_DIR / "metrics.json").write_text(json.dumps({
        "selected_model": "lightgbm_calibrated_isotonic",
        "results": results,
        "test": {
            "rows": len(X_test),
            "churn_rate": round(float(y_test.mean()), 4),
        },
        "lift": {
            "deciles": deciles,
            "top10_capture": top10_capture,
            "top30_capture": deciles[2]["capture"],
        },
        "top_shap_features": top_shap,
    }, indent=2))

    print(f"wrote churn_model.joblib, band_thresholds.json, metrics.json")
    print(f"wrote lift_curve.png and shap_importance.png in models/")


if __name__ == "__main__":
    main()
