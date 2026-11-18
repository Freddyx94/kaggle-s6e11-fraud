"""Feature engineering, split by whether the target is involved.

1. add_features(train, test, groups)  target-free. May use train+test *feature* values (e.g. how
                                      often a value occurs) but never labels, so it is safe to
                                      run once before CV. Groups are switched on with --fe.
2. InFoldTargetEncoder                uses labels, so it is only ever called inside the CV loop
                                      (run_cv's fold_transform hook) with the training fold's labels.
"""
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import TargetEncoder

from . import config as C


def _spend_ratio(train, test, both):
    """Purchase size relative to the account balance."""
    for df in (train, test):
        df["spend_ratio"] = df["amount_usd"] / df["account_balance_usd"]


def _amount_vs_category(train, test, both):
    """Amount relative to the median amount in the same merchant_category."""
    median = both.groupby("merchant_category", observed=True)["amount_usd"].median()
    for df in (train, test):
        df["amount_vs_category"] = df["amount_usd"] / df["merchant_category"].map(median).astype("float64")


def _value_counts(train, test, both):
    """How often each exact value occurs (train+test), for the two strongest many-valued columns."""
    for col in ("merchant_risk_score", "velocity_score"):
        counts = both[col].value_counts()
        for df in (train, test):
            df[f"count_{col}"] = df[col].map(counts).astype("int32")


FEATURE_GROUPS = {
    "spend_ratio": _spend_ratio,
    "amount_vs_category": _amount_vs_category,
    "value_counts": _value_counts,
}


def add_features(train: pd.DataFrame, test: pd.DataFrame, groups=()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add the requested target-free feature groups (keys of FEATURE_GROUPS) to train and test."""
    train, test = train.copy(), test.copy()
    both = pd.concat([train.drop(columns=C.TARGET), test], ignore_index=True)  # features only, no labels
    for group in groups:
        FEATURE_GROUPS[group](train, test, both)
    return train, test


class InFoldTargetEncoder:
    """Smoothed mean-target encoding, fitted on the training fold only.

    Used as  X_tr, X_va, X_te = enc(X_tr, y_tr, X_va, X_te)  once per outer fold:
      * training-fold rows are encoded by inner StratifiedKFold cross-fitting, so a row's own
        label never feeds its own encoding (otherwise the model learns to over-trust TE values
        that are cleaner than anything it will see on validation/test);
      * validation and test rows are encoded with statistics from the whole training fold.
    It never receives validation labels, so it cannot leak them.
    Unseen categories get the training-fold prior. Works for numeric columns too (each distinct
    value is treated as a category).
    """

    def __init__(self, cols, inner_splits: int = 5, seed: int = C.SEED, keep_original: bool = True):
        self.cols = list(cols)
        self.inner_splits = inner_splits
        self.seed = seed
        self.keep_original = keep_original

    def __call__(self, X_tr, y_tr, X_va, X_te):
        inner_cv = StratifiedKFold(self.inner_splits, shuffle=True, random_state=self.seed)
        enc = TargetEncoder(target_type="binary", smooth="auto", cv=inner_cv)
        names = [f"te_{c}" for c in self.cols]
        encoded = (enc.fit_transform(X_tr[self.cols], y_tr), enc.transform(X_va[self.cols]),
                   enc.transform(X_te[self.cols]))
        out = []
        for X, E in zip((X_tr, X_va, X_te), encoded):
            X = X.assign(**dict(zip(names, E.T)))
            out.append(X if self.keep_original else X.drop(columns=self.cols))
        return tuple(out)
