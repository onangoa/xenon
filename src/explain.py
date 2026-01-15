import numpy as np
import shap


def make_explainer(clf):
    return shap.TreeExplainer(clf)


def shap_row_values(explainer, X_transformed):
    values = explainer.shap_values(X_transformed)
    if isinstance(values, list):
        values = values[-1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, values.shape[2] - 1]
    return values


def clean_feature_names(prep):
    return [name.split("__", 1)[-1] for name in prep.get_feature_names_out()]


def top_reasons(explainer, prep, X_df, n=3):
    X_transformed = prep.transform(X_df)
    names = clean_feature_names(prep)
    values = shap_row_values(explainer, X_transformed)[0]
    order = np.argsort(np.abs(values))[::-1][:n]
    return [
        {"feature": names[i], "impact": round(float(values[i]), 4)}
        for i in order
    ]


def band_for(proba, bands):
    if proba >= bands["high"]:
        return "high"
    if proba >= bands["medium"]:
        return "medium"
    return "low"
