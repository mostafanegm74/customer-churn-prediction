"""Score customers and flag who should get a retention offer.

    python -m src.predict data/telco_churn.csv --out predictions.csv
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.data import clean

ENGINEERED = {"services_count", "avg_monthly_spend"}  # added by clean()
MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "model.joblib"


def load_bundle(path: Path = MODEL_PATH):
    if not path.exists():
        raise FileNotFoundError("Model not trained yet. Run: python -m src.train")
    return joblib.load(path)


def score(raw: pd.DataFrame, bundle) -> pd.DataFrame:
    """Return the input rows with churn_probability, risk and contact columns added."""
    missing = [c for c in bundle["features"] if c not in raw.columns and c not in ENGINEERED]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    df = clean(raw.drop(columns=["Churn"], errors="ignore"))
    p = bundle["model"].predict_proba(df[bundle["features"]])[:, 1]
    out = raw.copy()
    out["churn_probability"] = p.round(4)
    out["risk"] = pd.cut(p, [-0.01, 0.3, 0.6, 1.0], labels=["low", "medium", "high"]).astype(str)
    out["contact"] = p >= bundle["threshold"]
    return out.sort_values("churn_probability", ascending=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out", default="predictions.csv")
    a = ap.parse_args()
    out = score(pd.read_csv(a.csv), load_bundle())
    out.to_csv(a.out, index=False)
    print(f"Scored {len(out)} customers, {int(out['contact'].sum())} flagged for a retention offer -> {a.out}")


if __name__ == "__main__":
    main()
