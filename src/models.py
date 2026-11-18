"""Model wrappers with the signature run_cv expects:
    fit_predict(X_tr, y_tr, X_va, y_va, X_te) -> (va_pred, te_pred, info)
"""
import lightgbm as lgb
import pandas as pd

from . import config as C

LGB_PARAMS = dict(
    objective="binary",
    metric="auc",
    learning_rate=0.02,
    num_leaves=31,
    min_child_samples=100,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=1.0,
    seed=C.SEED,
    verbose=-1,
)
NUM_BOOST_ROUND = 10_000
EARLY_STOPPING_ROUNDS = 200


def make_lgbm(params: dict | None = None, num_boost_round: int = NUM_BOOST_ROUND,
              early_stopping_rounds: int | None = EARLY_STOPPING_ROUNDS):
    """LightGBM with native categorical handling (pandas 'category' columns).

    Early stopping watches the validation fold. That is standard practice but makes CV very
    slightly optimistic (the tree count is chosen on the fold being scored); test predictions
    are unaffected. Pass early_stopping_rounds=None for a fixed number of rounds.
    """
    params = {**LGB_PARAMS, **(params or {})}

    def fit_predict(X_tr, y_tr, X_va, y_va, X_te):
        cats = [c for c in X_tr.columns if isinstance(X_tr[c].dtype, pd.CategoricalDtype)]
        dtr = lgb.Dataset(X_tr, y_tr, categorical_feature=cats)
        kwargs = {}
        if early_stopping_rounds:
            kwargs = dict(valid_sets=[lgb.Dataset(X_va, y_va, reference=dtr)],
                          callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)])
        model = lgb.train(params, dtr, num_boost_round=num_boost_round, **kwargs)
        best = model.best_iteration if model.best_iteration > 0 else model.current_iteration()
        info = dict(best_iteration=best, n_features=X_tr.shape[1],
                    importance=pd.Series(model.feature_importance("gain", iteration=best), index=X_tr.columns))
        return model.predict(X_va, num_iteration=best), model.predict(X_te, num_iteration=best), info

    return fit_predict


CAT_PARAMS = dict(
    loss_function="Logloss",
    eval_metric="AUC",
    learning_rate=0.05,
    depth=6,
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
