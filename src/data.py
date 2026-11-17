"""Load the competition CSVs with consistent dtypes for train and test."""
import pandas as pd

from . import config as C

NUM_COLS = [
    "amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km",
    "card_age_months", "customer_age", "account_balance_usd", "cvv_retry_count",
    "velocity_score", "time_of_day_hour", "day_of_week", "merchant_risk_score", "prior_disputes",
]
CAT_COLS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
BOOL_COLS = [
    "is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch",
    "billing_shipping_mismatch", "is_ai_generated_scam_attempt",
]
FEATURES = NUM_COLS + CAT_COLS + BOOL_COLS


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    """CSV as-is (pandas' inferred dtypes). Fails loudly if the schema is not what we expect."""
    train = pd.read_csv(C.TRAIN_CSV)
    test = pd.read_csv(C.TEST_CSV)
    expected = {C.ID, *FEATURES}
    assert set(test.columns) == expected, f"unexpected test columns: {set(test.columns) ^ expected}"
    assert set(train.columns) == expected | {C.TARGET}, "unexpected train columns"
    return train, test


def prepare(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Model-ready dtypes. No target information is used here (safe to run before CV).

    - booleans -> int8 0/1 (missing stays NaN as float)
    - categoricals -> one CategoricalDtype built from train+test values, so the integer
      codes LightGBM sees mean the same category in both files
    - target -> int8
    """
    train, test = train.copy(), test.copy()
    for col in BOOL_COLS:
        for df in (train, test):
            mapped = df[col].map({True: 1, False: 0, "True": 1, "False": 0})
            df[col] = mapped.astype("int8") if mapped.notna().all() else mapped.astype("float32")
    for col in CAT_COLS:
        values = pd.concat([train[col], test[col]]).dropna().unique()
        dtype = pd.CategoricalDtype(categories=sorted(map(str, values)))
        train[col] = train[col].astype(dtype)
        test[col] = test[col].astype(dtype)
    if C.TARGET in train:
        assert train[C.TARGET].isin([0, 1]).all(), "target has values other than 0/1"
        train[C.TARGET] = train[C.TARGET].astype("int8")
    return train, test


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    return prepare(*load_raw())
