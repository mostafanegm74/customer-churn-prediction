"""Fast tests that need no download: they train on a small synthetic table."""
import numpy as np
import pandas as pd
import pytest

from src import business
from src.data import clean
from src.features import FEATURES
from src.predict import score
from src.train import candidates

rng = np.random.default_rng(0)


def fake_rows(n=200):
    yn = lambda: rng.choice(["Yes", "No"], n)
    tenure = rng.integers(0, 72, n)
    monthly = rng.uniform(20, 110, n).round(2)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n)
    df = pd.DataFrame({
        "customerID": [f"C{i}" for i in range(n)], "gender": rng.choice(["Male", "Female"], n),
        "SeniorCitizen": rng.integers(0, 2, n), "Partner": yn(), "Dependents": yn(), "tenure": tenure,
        "PhoneService": yn(), "MultipleLines": yn(), "InternetService": rng.choice(["DSL", "Fiber optic", "No"], n),
        "OnlineSecurity": yn(), "OnlineBackup": yn(), "DeviceProtection": yn(), "TechSupport": yn(),
        "StreamingTV": yn(), "StreamingMovies": yn(), "Contract": contract, "PaperlessBilling": yn(),
        "PaymentMethod": rng.choice(["Electronic check", "Mailed check"], n), "MonthlyCharges": monthly,
        "TotalCharges": (monthly * tenure).round(2).astype(str),
    })
    df.loc[0, ["tenure", "TotalCharges"]] = [0, " "]  # a brand-new customer, as in the real data
    churn = (contract == "Month-to-month") & (tenure < 24)
    df["Churn"] = np.where(churn, "Yes", "No")
    return df


def test_clean_fixes_blank_total_charges():
    df = clean(fake_rows())
    assert df["TotalCharges"].dtype == float
    assert df.loc[0, "TotalCharges"] == 0.0
    assert df.loc[0, "avg_monthly_spend"] == df.loc[0, "MonthlyCharges"]
    assert set(df["Churn"].unique()) <= {0, 1}


@pytest.fixture(scope="module")
def bundle():
    df = clean(fake_rows())
    model = candidates()["Logistic Regression"].fit(df[FEATURES], df["Churn"])
    return {"model": model, "features": FEATURES, "name": "Logistic Regression", "threshold": 0.5}


def test_score_adds_columns_and_learns_pattern(bundle):
    raw = fake_rows(50)
    out = score(raw, bundle)
    assert len(out) == 50
    assert {"churn_probability", "risk", "contact"} <= set(out.columns)
    assert out["churn_probability"].between(0, 1).all()
    truth = (raw.set_index("customerID")["Churn"] == "Yes")
    pred = out.set_index("customerID")["contact"]
    assert (pred == truth.loc[pred.index]).mean() > 0.8


def test_score_rejects_missing_column(bundle):
    with pytest.raises(ValueError, match="Contract"):
        score(fake_rows(5).drop(columns=["Contract"]), bundle)


def test_net_savings_math():
    y = np.array([1, 0, 1]); contact = np.array([True, True, False]); monthly = np.array([100, 50, 70])
    expected = business.SAVE_RATE * business.MONTHS_KEPT * 100 - 2 * business.OFFER_COST
    assert business.net_savings(y, contact, monthly) == pytest.approx(expected)
