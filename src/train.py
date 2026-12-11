"""Compare models with cross-validation, pick a retention threshold by expected savings,
evaluate once on the test set, explain the model and save it.

Run from the repo root:  python -m src.train
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, accuracy_score,
                             average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline

from src import business
from src.data import RANDOM_STATE, load_data, split
from src.features import FEATURES, preprocessor

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "images"
MODELS = ROOT / "models"


def candidates():
    return {
        "Logistic Regression": Pipeline([
            ("prep", preprocessor()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE))]),
        "Random Forest": Pipeline([
            ("prep", preprocessor(scale_numeric=False)),
            ("clf", RandomForestClassifier(n_estimators=400, min_samples_leaf=5, class_weight="balanced",
                                           n_jobs=-1, random_state=RANDOM_STATE))]),
        "Gradient Boosting": Pipeline([
            ("prep", preprocessor(scale_numeric=False)),
            ("clf", HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_leaf_nodes=15,
                                                   class_weight="balanced", random_state=RANDOM_STATE))]),
    }


def compare(X_train, y_train, cv):
    rows = []
    for name, model in candidates().items():
        s = cross_validate(model, X_train, y_train, cv=cv,
                           scoring=["roc_auc", "average_precision", "recall", "precision"])
        rows.append({"model": name,
                     "cv_roc_auc": s["test_roc_auc"].mean(),
                     "cv_pr_auc": s["test_average_precision"].mean(),
                     "cv_recall": s["test_recall"].mean(),
                     "cv_precision": s["test_precision"].mean()})
    return pd.DataFrame(rows).sort_values("cv_roc_auc", ascending=False).reset_index(drop=True)


def metrics(y, proba, threshold):
    pred = (proba >= threshold).astype(int)
    return {"threshold": threshold,
            "accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred),
            "roc_auc": roc_auc_score(y, proba), "pr_auc": average_precision_score(y, proba),
            "confusion_matrix": confusion_matrix(y, pred).tolist()}


def main():
    IMAGES.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    X, y = load_data()
    X = X[FEATURES]
    X_train, X_test, y_train, y_test = split(X, y)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    table = compare(X_train, y_train, cv)
    print(table.round(4).to_string(index=False))
    best_name = table.loc[0, "model"]

    # Threshold chosen on out-of-fold training predictions only; the test set stays untouched.
    oof = cross_val_predict(candidates()[best_name], X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    threshold, grid, curve = business.best_threshold(y_train, oof, X_train["MonthlyCharges"])

    model = candidates()[best_name].fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    m_default, m_tuned = metrics(y_test, proba, 0.5), metrics(y_test, proba, threshold)

    monthly = X_test["MonthlyCharges"].to_numpy()
    savings = {
        "contact_nobody": 0.0,
        "contact_everyone": business.net_savings(y_test, np.ones(len(y_test), bool), monthly),
        "model_threshold_0_5": business.net_savings(y_test, proba >= 0.5, monthly),
        "model_tuned_threshold": business.net_savings(y_test, proba >= threshold, monthly),
        "customers_contacted_tuned": int((proba >= threshold).sum()),
        "assumptions": {"offer_cost": business.OFFER_COST, "save_rate": business.SAVE_RATE,
                        "months_kept": business.MONTHS_KEPT},
    }
    fmt = lambda d: json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()})
    print(f"\nBest model: {best_name}")
    print("Test, threshold 0.50:", fmt(m_default))
    print(f"Test, threshold {threshold:.2f}:", fmt(m_tuned))
    print("Net savings on the test set ($):", fmt({k: v for k, v in savings.items() if k != "assumptions"}))

    # --- Charts ---
    ax = table.set_index("model")[["cv_roc_auc", "cv_pr_auc", "cv_recall"]].plot.barh(figsize=(7, 3.6))
    ax.set_xlim(0.4, 0.9); ax.set_title("5-fold cross-validation on the training set"); ax.set_xlabel("score")
    ax.set_ylabel(""); ax.legend(["ROC-AUC", "PR-AUC", "Recall"], loc="lower left",
                                 bbox_to_anchor=(0, -0.42), ncol=3, frameon=False)
    plt.savefig(IMAGES / "model_comparison.png", dpi=120, bbox_inches="tight"); plt.close()

    ConfusionMatrixDisplay(confusion_matrix(y_test, (proba >= threshold).astype(int)),
                           display_labels=["stays", "churns"]).plot(cmap="Blues", values_format="d")
    plt.title(f"{best_name}: test set (threshold {threshold:.2f})"); plt.tight_layout()
    plt.savefig(IMAGES / "confusion_matrix.png", dpi=120); plt.close()

    PrecisionRecallDisplay.from_predictions(y_test, proba, name=best_name)
    plt.axhline(y_test.mean(), ls="--", c="gray", label=f"no-skill ({y_test.mean():.2f})")
    plt.legend(); plt.title("Precision-recall curve: test set"); plt.tight_layout()
    plt.savefig(IMAGES / "pr_curve.png", dpi=120); plt.close()

    plt.figure(figsize=(7, 3.8))
    plt.plot(grid, curve / 1000)
    plt.axvline(threshold, ls="--", c="tab:red", label=f"chosen threshold {threshold:.2f}")
    plt.xlabel("contact customers with churn probability above"); plt.ylabel("net savings ($ thousands)")
    plt.title("Expected savings vs threshold (out-of-fold, training set)"); plt.legend(); plt.tight_layout()
    plt.savefig(IMAGES / "savings_vs_threshold.png", dpi=120); plt.close()

    # Permutation importance on the raw columns, so each bar is a column a manager recognises.
    pi = permutation_importance(model, X_test, y_test, scoring="roc_auc", n_repeats=10,
                                random_state=RANDOM_STATE, n_jobs=-1)
    imp = pd.Series(pi.importances_mean, index=X_test.columns).sort_values()
    imp.tail(10).plot.barh(figsize=(7, 4))
    plt.title("Top 10 drivers of churn (permutation importance)"); plt.xlabel("drop in test ROC-AUC")
    plt.tight_layout(); plt.savefig(IMAGES / "top_features.png", dpi=120); plt.close()

    rate = pd.concat([X["Contract"], y], axis=1).groupby("Contract")["Churn"].mean().sort_values()
    ax = (rate * 100).plot.barh(figsize=(7, 3), color="tab:orange")
    ax.set_xlabel("churn rate (%)"); ax.set_ylabel(""); ax.set_title("Churn rate by contract type (all data)")
    ax.set_xlim(0, rate.max() * 100 * 1.12)
    for i, v in enumerate(rate * 100):
        ax.text(v + 0.5, i, f"{v:.0f}%", va="center")
    plt.tight_layout(); plt.savefig(IMAGES / "churn_by_contract.png", dpi=120); plt.close()

    joblib.dump({"model": model, "features": FEATURES, "name": best_name, "threshold": threshold},
                MODELS / "model.joblib")
    (ROOT / "results.json").write_text(json.dumps({
        "best_model": best_name, "threshold": threshold,
        "test_metrics_threshold_0_5": m_default, "test_metrics": m_tuned,
        "net_savings_test": savings,
        "cv_comparison": table.round(4).to_dict(orient="records"),
        "top_features": imp.sort_values(ascending=False).head(10).round(4).to_dict()}, indent=2))
    print(f"\nSaved model to {MODELS / 'model.joblib'}")


if __name__ == "__main__":
    main()
