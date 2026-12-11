"""Load and clean the IBM Telco Customer Churn data."""
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
DATA_URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
            "master/data/Telco-Customer-Churn.csv")
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "telco_churn.csv"

SERVICE_COLS = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
                "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]


def download(path: Path = DATA_PATH) -> Path:
    """Download the CSV once and cache it in data/."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(DATA_URL, path)
    return path


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix types and add a few simple features. Works on raw rows with or without the Churn column."""
    df = df.copy()
    # TotalCharges is text and blank for brand-new customers (tenure 0): they have paid nothing yet.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    df["SeniorCitizen"] = df["SeniorCitizen"].map({1: "Yes", 0: "No"}).fillna(df["SeniorCitizen"]).astype(str)
    df["services_count"] = (df[SERVICE_COLS] == "Yes").sum(axis=1) + (df["InternetService"] != "No").astype(int)
    df["avg_monthly_spend"] = (df["TotalCharges"] / df["tenure"].where(df["tenure"] > 0)).fillna(df["MonthlyCharges"])
    if "Churn" in df.columns:
        df["Churn"] = (df["Churn"] == "Yes").astype(int)
    return df


def load_data(path: Path = DATA_PATH):
    df = clean(pd.read_csv(download(path)))
    y = df.pop("Churn")
    X = df.drop(columns=["customerID"])
    return X, y


def split(X, y, test_size=0.2):
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE)
