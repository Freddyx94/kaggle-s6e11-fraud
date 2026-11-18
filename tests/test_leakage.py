"""Leakage tests for the CV loop, the in-fold target encoder and each model.

Core check: fold k's validation predictions must not depend on fold k's validation labels.
Fold 0 is trained twice - with the real labels, and with fold 0's labels replaced by random
ones - and its validation predictions must be identical. Run for every model: for CatBoost this
also covers its built-in categorical target statistics. Positive control: target encoding
computed on all train rows before splitting (the classic leak) must be caught by the same check.

    .venv/bin/python -m pytest -q
"""
import numpy as np
import pandas as pd
import pytest

from src import config as C
from src.cv import get_folds, run_cv
from src.data import FEATURES, load_data
from src.features import InFoldTargetEncoder
from src.models import make_catboost, make_lgbm, make_xgboost

TE_COLS = ["merchant_category", "card_age_months"]  # one categorical, one numeric-as-category
FAST_LGB = dict(learning_rate=0.1, num_leaves=15, deterministic=True, force_row_wise=True, num_threads=4)
FAST_CAT = dict(learning_rate=0.1, depth=4, thread_count=4)
FAST_XGB = dict(learning_rate=0.1, max_depth=4, nthread=4)
MODELS = {  # no early stopping, so the validation fold is never passed to the model
    "lightgbm": lambda: make_lgbm(FAST_LGB, num_boost_round=100, early_stopping_rounds=None),
    "catboost": lambda: make_catboost(FAST_CAT, iterations=100, early_stopping_rounds=None),
    "xgboost": lambda: make_xgboost(FAST_XGB, num_boost_round=100, early_stopping_rounds=None),
}


@pytest.fixture(scope="module")
def full():
    return load_data()


@pytest.fixture(scope="module")
def small(full):
    train, test = full
    train = train.sample(40_000, random_state=0).reset_index(drop=True)
    fold = np.arange(len(train)) % C.N_FOLDS  # rows are already in random order
    return train, test.head(2_000), fold


def randomize_fold0_labels(train, fold):
    out = train.copy()
    va = fold == 0
    out.loc[va, C.TARGET] = (np.random.default_rng(1).random(va.sum()) < 0.5).astype("int8")
    return out


def fold0_valid_preds(train, test, fold, features, fold_transform=None, model="lightgbm"):
    res = run_cv(train, test, features, MODELS[model](), fold_transform, fold=fold, folds_to_run=[0], verbose=False)
    return res["oof"][fold == 0]


def global_target_encoding(train, test):
    """The mistake we guard against: target means from ALL train rows, before splitting."""
    train, test = train.copy(), test.copy()
    for c in TE_COLS:
        means = train.groupby(c, observed=True)[C.TARGET].mean()
        train[f"te_{c}"] = train[c].map(means).astype(float)
        test[f"te_{c}"] = test[c].map(means).astype(float)
    return train, test


@pytest.mark.parametrize("model", list(MODELS))
def test_fold_predictions_ignore_validation_labels(small, model):
    train, test, fold = small
    te = InFoldTargetEncoder(TE_COLS)
    real = fold0_valid_preds(train, test, fold, FEATURES, te, model)
    randomized = fold0_valid_preds(randomize_fold0_labels(train, fold), test, fold, FEATURES, te, model)
    assert np.isfinite(real).all() and real.std() > 0, "fold 0 produced no usable predictions"
    np.testing.assert_array_equal(real, randomized)


def test_check_catches_global_target_encoding(small):
    train, test, fold = small
    features = FEATURES + [f"te_{c}" for c in TE_COLS]
    real = fold0_valid_preds(*global_target_encoding(train, test), fold, features)
    randomized = fold0_valid_preds(*global_target_encoding(randomize_fold0_labels(train, fold), test), fold, features)
    assert np.abs(real - randomized).max() > 1e-3, "positive control failed: the check cannot see this leak"


def test_saved_folds_are_a_stratified_partition(full):
    train, _ = full
    fold = get_folds(train)
    sizes = np.bincount(fold)
    assert len(sizes) == C.N_FOLDS and sizes.sum() == len(train) and sizes.max() - sizes.min() <= 1
    y = train[C.TARGET].to_numpy()
    fold_rates = pd.Series(y).groupby(fold).mean()
    assert (fold_rates - y.mean()).abs().max() < 1e-4
