import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from preprocessing import FEATURES, build_features, tenure_group


def customer(**changes):
    row = {
        "Tenure Months": 10, "Monthly Charges": 50.0, "Total Charges": "495.0",
        "Contract": "One year", "Internet Service": "DSL", "Payment Method": "Mailed check",
        "Senior Citizen": "No", "Dependents": "No", "Tech Support": "Yes", "Online Security": "Yes",
    }
    return pd.DataFrame([{**row, **changes}])


@pytest.mark.parametrize("months, group", [
    (0, "New"), (12, "New"), (13, "Growing"), (24, "Growing"),
    (25, "Mature"), (48, "Mature"), (49, "Loyal"), (72, "Loyal"),
])
def test_tenure_group_boundaries(months, group):
    assert tenure_group(months) == group


def test_average_spend_counts_the_current_month():
    assert build_features(customer())["Avg Monthly Spend"].item() == pytest.approx(45.0)


def test_blank_total_is_treated_as_zero():
    features = build_features(customer(**{"Tenure Months": 0, "Total Charges": " "}))
    assert features["Total Charges"].item() == 0
    assert features["Avg Monthly Spend"].item() == 0


def test_missing_category_becomes_unknown():
    assert build_features(customer(**{"Tech Support": None}))["Tech Support"].item() == "Unknown"


def test_returns_model_columns_and_leaves_the_input_alone():
    raw = customer()
    before = raw.copy()
    assert list(build_features(raw).columns) == FEATURES
    pd.testing.assert_frame_equal(raw, before)
