"""Feature engineering shared by training and prediction."""

import pandas as pd

NUMERICAL_COLS = ["Tenure Months", "Monthly Charges", "Total Charges", "Avg Monthly Spend"]
CATEGORICAL_COLS = [
    "Contract", "Internet Service", "Payment Method",
    "Tenure Group", "Senior Citizen", "Dependents",
    "Tech Support", "Online Security",
]
FEATURES = NUMERICAL_COLS + CATEGORICAL_COLS


def tenure_group(months):
    if months <= 12:
        return "New"
    if months <= 24:
        return "Growing"
    if months <= 48:
        return "Mature"
    return "Loyal"


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Return the model's input columns without changing `raw`."""
    df = raw.copy()
    # New customers have a blank total rather than a zero.
    df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce").fillna(0)
    df["Avg Monthly Spend"] = df["Total Charges"] / (df["Tenure Months"] + 1)
    df["Tenure Group"] = df["Tenure Months"].apply(tenure_group)
    df[NUMERICAL_COLS] = df[NUMERICAL_COLS].fillna(0)
    df[CATEGORICAL_COLS] = df[CATEGORICAL_COLS].astype(object).fillna("Unknown").astype(str)
    return df[FEATURES]
