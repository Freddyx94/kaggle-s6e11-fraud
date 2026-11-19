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
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import TargetEncoder

from src import config as C
from src.cv import get_folds, run_cv
from src.data import FEATURES, load_data
from src.features import KEY_KINDS, InFoldKeyEncoder, InFoldTargetEncoder, add_digit_keys, add_features
from src.models import make_catboost, make_glm, make_glm_boost, make_lgbm, make_xgb_glm_boost, make_xgboost

TE_COLS = ["merchant_category", "card_age_months"]  # one categorical, one numeric-as-category
FAST_LGB = dict(learning_rate=0.1, num_leaves=15, deterministic=True, force_row_wise=True, num_threads=4)
FAST_CAT = dict(learning_rate=0.1, depth=4, thread_count=4)
FAST_XGB = dict(learning_rate=0.1, max_depth=4, nthread=4)
MODELS = {  # no early stopping, so the validation fold is never passed to the model
    "lightgbm": lambda: make_lgbm(FAST_LGB, num_boost_round=100, early_stopping_rounds=None),
    "catboost": lambda: make_catboost(FAST_CAT, iterations=100, early_stopping_rounds=None),
    "xgboost": lambda: make_xgboost(FAST_XGB, num_boost_round=100, early_stopping_rounds=None),
    "glm": lambda: make_glm(dict(spline_knots=8)),
    "glm_boost": lambda: make_glm_boost(FAST_LGB, num_boost_round=100, early_stopping_rounds=None),
    "glm_boost_cross_fit": lambda: make_glm_boost(FAST_LGB, dict(train_cv=3), num_boost_round=100,
                                                  early_stopping_rounds=None),
    "xgb_glm_boost": lambda: make_xgb_glm_boost(FAST_XGB, num_boost_round=100, early_stopping_rounds=None),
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


def test_key_encoding_ignores_validation_labels(small):
    train, test, fold = small
    train, test, key_cols = add_digit_keys(train, test)
    enc = InFoldKeyEncoder(key_cols)
    real = fold0_valid_preds(train, test, fold, FEATURES + key_cols, enc)
    randomized = fold0_valid_preds(randomize_fold0_labels(train, fold), test, fold, FEATURES + key_cols, enc)
    assert np.isfinite(real).all() and real.std() > 0, "fold 0 produced no usable predictions"
    np.testing.assert_array_equal(real, randomized)


@pytest.mark.parametrize("ms", [(20.0,), (5.0, 100.0)])
def test_key_encoder_matches_sklearn(small, ms):
    train, test, fold = small
    train, test, key_cols = add_digit_keys(train, test)
    cols = key_cols[::7]  # a spread of columns and key kinds
    tr, va = fold != 0, fold == 0
    X_tr, X_va, X_te = train.loc[tr, cols], train.loc[va, cols], test[cols]
    y_tr = train.loc[tr, C.TARGET].to_numpy()
    enc = InFoldKeyEncoder(cols, m=ms)
    ours = enc(X_tr, y_tr, X_va, X_te)
    for got in ours:
        assert list(got.columns) == enc.names(), "raw keys must be replaced by one te_ column per key and m"
    for j, m in enumerate(ms):
        sk = TargetEncoder(target_type="binary", smooth=m, cv=StratifiedKFold(5, shuffle=True, random_state=C.SEED))
        expected = (sk.fit_transform(X_tr, y_tr), sk.transform(X_va), sk.transform(X_te))
        for got, exp in zip(ours, expected):
            np.testing.assert_allclose(got.to_numpy(dtype=np.float64)[:, j::len(ms)], exp, rtol=1e-6)


def test_digit_key_kinds():
    v = np.array([126935, 57, 550])  # 1269.35, 0.57, 5.50 in cents
    got = {kind: f(v).tolist() for kind, f in KEY_KINDS.items() if "tok" not in kind}
    assert got == {"exact": [126935, 57, 550], "int": [1269, 0, 5], "tens": [126, 0, 0], "dec1": [12693, 5, 55],
                   "cents": [35, 57, 50], "d1": [3, 5, 5], "d2": [5, 7, 0], "ilast": [9, 0, 5],
                   "i1": [1, 0, 5], "i2": [12, 0, 5], "i3": [126, 0, 5], "i4": [1269, 0, 5],
                   "lead1": [1, 5, 5], "lead2": [12, 57, 55], "lead3": [126, 57, 550],
                   "itail2": [69, 0, 5], "itail3": [269, 0, 5], "len": [8, 2, 3]}


def test_gpt2_token_keys():
    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    v = np.array([126935, 9970139, 6116])  # 1269.35, 99701.39, 61.16 in cents

    def text(kind):
        return [enc.decode([i]) if i >= 0 else None for i in KEY_KINDS[kind](v)]

    assert text("tok1") == [" 12", " 9", " 61"]
    assert text("tok2") == ["69", "97", None]
    assert text("tok3") == [None, "01", None]
    assert KEY_KINDS["ntok"](v).tolist() == [2, 3, 1]
    assert text("tok1ns") == ["12", "997", "61"]
    assert text("tok2ns") == ["69", "01", None]


def test_orig_artefacts_ignore_labels(small):
    train, test, fold = small
    real, _ = add_features(train, test, ["orig"])
    randomized, _ = add_features(randomize_fold0_labels(train, fold), test, ["orig"])
    cols = [c for c in real.columns if c.startswith("orig_")]
    assert cols, "no original-data features were built"
    pd.testing.assert_frame_equal(real[cols], randomized[cols])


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
