"""Model wrappers with the signature run_cv expects:
    fit_predict(X_tr, y_tr, X_va, y_va, X_te) -> (va_pred, te_pred, info)
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import QuantileTransformer, SplineTransformer

from . import config as C
from .data import NUM_COLS

LGB_PARAMS = dict(
    objective="binary",
    metric="auc",
    learning_rate=0.02,
    num_leaves=7,            # tuned 31 -> 15 (exp016) -> 7 (exp020); simpler trees won every round
    min_child_samples=100,
    feature_fraction=0.3,    # tuned 0.8 -> 0.5 (exp016) -> 0.3 (exp020)
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=1.0,
    seed=C.SEED,
    verbose=-1,
)
NUM_BOOST_ROUND = 10_000
EARLY_STOPPING_ROUNDS = 200


def make_lgbm(params: dict | None = None, num_boost_round: int = NUM_BOOST_ROUND,
              early_stopping_rounds: int | None = EARLY_STOPPING_ROUNDS, init_model=None):
    """LightGBM with native categorical handling (pandas 'category' columns).

    Early stopping watches the validation fold. That is standard practice but makes CV very
    slightly optimistic (the tree count is chosen on the fold being scored); test predictions
    are unaffected. Pass early_stopping_rounds=None for a fixed number of rounds.

    init_model(X_tr, y_tr, X_va, X_te) -> log-odds for each set: if given, the trees start from
    those log-odds instead of the base rate and only learn what that model misses (GLM boost).
    """
    params = {**LGB_PARAMS, **(params or {})}

    def fit_predict(X_tr, y_tr, X_va, y_va, X_te):
        z_tr, z_va, z_te = init_model(X_tr, y_tr, X_va, X_te) if init_model else (None, None, None)
        cats = [c for c in X_tr.columns if isinstance(X_tr[c].dtype, pd.CategoricalDtype)]
        dtr = lgb.Dataset(X_tr, y_tr, categorical_feature=cats, init_score=z_tr)
        kwargs = {}
        if early_stopping_rounds:
            kwargs = dict(valid_sets=[lgb.Dataset(X_va, y_va, reference=dtr, init_score=z_va)],
                          callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)])
        model = lgb.train(params, dtr, num_boost_round=num_boost_round, **kwargs)
        best = model.best_iteration if model.best_iteration > 0 else model.current_iteration()
        info = dict(best_iteration=best, n_features=X_tr.shape[1],
                    importance=pd.Series(model.feature_importance("gain", iteration=best), index=X_tr.columns))

        def predict(X, z):
            if z is None:
                return model.predict(X, num_iteration=best)
            return expit(model.predict(X, num_iteration=best, raw_score=True) + z)

        return predict(X_va, z_va), predict(X_te, z_te), info

    return fit_predict


GLM_PARAMS = dict(C=0.01, max_iter=2000,
                  spline_knots=0,  # > 0: + cubic splines of each raw numeric column (on its quantile scale)
                  train_cv=0)      # > 0: training-fold log-odds by inner cross-fitting (for GLM boost)


def _glm_design(X_tr, X_va, X_te, spline_knots: int = 0):
    """GLM inputs: te_* columns as log-odds, categoricals one-hot, other columns as they are, plus
    optional splines; then everything standardised. Transforms are fitted on the training fold."""
    def design(X):
        te = [c for c in X.columns if c.startswith("te_")]
        cats = [c for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype)]
        rest = [c for c in X.columns if c not in te and c not in cats]
        p = X[te].to_numpy(np.float64).clip(1e-6, 1 - 1e-6)
        one_hot = [pd.get_dummies(X[c]).to_numpy(np.float64) for c in cats]  # all categories, same order
        return np.hstack([np.log(p / (1 - p)), X[rest].to_numpy(np.float64), *one_hot])

    sets = (X_tr, X_va, X_te)
    A = [design(X) for X in sets]
    if spline_knots:
        num = [c for c in NUM_COLS if c in X_tr.columns]
        qt = QuantileTransformer(n_quantiles=1000, random_state=C.SEED).fit(X_tr[num])
        st = SplineTransformer(n_knots=spline_knots, degree=3).fit(qt.transform(X_tr[num]))
        A = [np.hstack([a, st.transform(qt.transform(X[num]))]) for a, X in zip(A, sets)]
    mean, std = A[0].mean(axis=0), A[0].std(axis=0)
    std[std == 0] = 1.0
    for a in A:  # in place: with several m per key the design runs to gigabytes
        a -= mean
        a /= std
    return A


def glm_logits(params: dict | None = None):
    """Fit function for an L2 logistic regression on the training fold; returns log-odds for the
    training, validation and test rows (the init_model of GLM boost).

    With train_cv=k the training rows' log-odds come from k inner GLMs, each scoring the part it
    was not fitted on - like validation rows - instead of from the GLM that saw them (whose
    in-sample log-odds are slightly over-confident, so the trees would learn residuals that
    do not hold on validation and test rows)."""
    params = {**GLM_PARAMS, **(params or {})}
    spline_knots, train_cv = params.pop("spline_knots"), params.pop("train_cv")

    def fit(X_tr, y_tr, X_va, X_te):
        A_tr, A_va, A_te = _glm_design(X_tr, X_va, X_te, spline_knots)
        model = LogisticRegression(**params).fit(A_tr, y_tr)
        z_tr = model.decision_function(A_tr)
        if train_cv:
            y = np.asarray(y_tr)
            inner_cv = StratifiedKFold(train_cv, shuffle=True, random_state=C.SEED)
            for rest, part in inner_cv.split(np.zeros(len(y)), y):
                z_tr[part] = LogisticRegression(**params).fit(A_tr[rest], y[rest]).decision_function(A_tr[part])
        return z_tr, model.decision_function(A_va), model.decision_function(A_te)

    return fit


def make_glm(params: dict | None = None):
    """L2 logistic regression (GLM) on the fold's columns - strongest on in-fold TE keys, which
    it reads as log-odds. Fitted on the training fold only; no early stopping."""
    fit = glm_logits(params)

    def fit_predict(X_tr, y_tr, X_va, y_va, X_te):
        _, z_va, z_te = fit(X_tr, y_tr, X_va, X_te)
        return expit(z_va), expit(z_te), dict(n_features=X_tr.shape[1])

    return fit_predict


def make_glm_boost(params: dict | None = None, glm_params: dict | None = None, **kwargs):
    """GLM boost: LightGBM (params) whose trees start from the in-fold GLM's log-odds."""
    return make_lgbm(params, init_model=glm_logits(glm_params), **kwargs)


CAT_PARAMS = dict(
    loss_function="Logloss",
    eval_metric="AUC",
    learning_rate=0.05,
    depth=4,                 # tuned 6 -> 4 (exp024), better on 5/5 folds
    l2_leaf_reg=3.0,
    random_seed=C.SEED,
    allow_writing_files=False,
    verbose=0,
)


def make_catboost(params: dict | None = None, iterations: int = NUM_BOOST_ROUND,
                  early_stopping_rounds: int | None = EARLY_STOPPING_ROUNDS):
    """CatBoost with its built-in categorical handling (ordered target statistics).

    Those statistics are a form of target encoding; CatBoost computes them from the rows passed
    to fit() - the training fold - only. The validation fold is used for early stopping only.
    Categoricals are passed as integer codes (one shared dtype for train/test, see data.py).
    """
    from catboost import CatBoostClassifier, Pool  # imported here so LightGBM runs don't need it

    params = {**CAT_PARAMS, **(params or {})}

    def fit_predict(X_tr, y_tr, X_va, y_va, X_te):
        cats = [c for c in X_tr.columns if isinstance(X_tr[c].dtype, pd.CategoricalDtype)]

        def pool(X, y=None):
            return Pool(X.assign(**{c: X[c].cat.codes.astype("int32") for c in cats}), y, cat_features=cats)

        model = CatBoostClassifier(iterations=iterations, **params)
        fit_kw = {}
        if early_stopping_rounds:
            fit_kw = dict(eval_set=pool(X_va, y_va), early_stopping_rounds=early_stopping_rounds,
                          use_best_model=True)
        model.fit(pool(X_tr, y_tr), **fit_kw)
        info = dict(best_iteration=model.tree_count_, n_features=X_tr.shape[1],
                    importance=pd.Series(model.get_feature_importance(), index=X_tr.columns))
        return model.predict_proba(pool(X_va))[:, 1], model.predict_proba(pool(X_te))[:, 1], info

    return fit_predict


XGB_PARAMS = dict(
    objective="binary:logistic",
    eval_metric="auc",
    tree_method="hist",
    learning_rate=0.03,
    max_depth=4,             # tuned 6 -> 4 (exp021), better on 5/5 folds
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.7,
    reg_lambda=1.0,
    seed=C.SEED,
)


def make_xgboost(params: dict | None = None, num_boost_round: int = NUM_BOOST_ROUND,
                 early_stopping_rounds: int | None = EARLY_STOPPING_ROUNDS, init_model=None):
    """XGBoost: depth-wise trees (LightGBM grows leaf-wise), native categorical splits.

    Categorical splits are learned from the training fold like any other split - no target
    encoding involved. The validation fold is used for early stopping only.
    init_model: as in make_lgbm - the trees start from its log-odds (passed as base_margin).
    """
    import xgboost as xgb  # imported here so other models don't need it

    params = {**XGB_PARAMS, **(params or {})}

    def fit_predict(X_tr, y_tr, X_va, y_va, X_te):
        z_tr, z_va, z_te = init_model(X_tr, y_tr, X_va, X_te) if init_model else (None, None, None)

        def dmat(X, y=None, z=None):
            return xgb.DMatrix(X, label=y, base_margin=z, enable_categorical=True)

        kwargs = {}
        if early_stopping_rounds:
            kwargs = dict(evals=[(dmat(X_va, y_va, z_va), "valid")], early_stopping_rounds=early_stopping_rounds,
                          verbose_eval=False)
        model = xgb.train(params, dmat(X_tr, y_tr, z_tr), num_boost_round=num_boost_round, **kwargs)
        n_trees = model.best_iteration + 1 if early_stopping_rounds else num_boost_round
        gain = pd.Series(model.get_score(importance_type="total_gain"), dtype="float64")
        info = dict(best_iteration=n_trees, n_features=X_tr.shape[1],
                    importance=gain.reindex(X_tr.columns, fill_value=0.0))

        def predict(X, z):  # with base_margin set, predict() adds it before the sigmoid
            return model.predict(dmat(X, z=z), iteration_range=(0, n_trees))

        return predict(X_va, z_va), predict(X_te, z_te), info

    return fit_predict


def make_xgb_glm_boost(params: dict | None = None, glm_params: dict | None = None, **kwargs):
    """GLM boost with XGBoost's depth-wise trees (params) instead of LightGBM's."""
    return make_xgboost(params, init_model=glm_logits(glm_params), **kwargs)
