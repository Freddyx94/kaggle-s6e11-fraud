"""Feature engineering, split by whether the target is involved.

1. add_features(df)       target-free, row-wise. Safe to run once on train and test before CV.
2. InFoldTargetEncoder    uses labels, so it is only ever called inside the CV loop
                          (run_cv's fold_transform hook) with the training fold's labels.
"""
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import TargetEncoder

from . import config as C


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Target-free engineered features. Baseline: raw columns only."""
    return df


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
