"""Fixed 5-fold StratifiedKFold split + the CV loop every experiment goes through."""
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from . import config as C


def get_folds(train: pd.DataFrame) -> np.ndarray:
    """Fold id (0..N_FOLDS-1) for every train row.

    Created once and saved to data/folds.csv, so every experiment - and every OOF file you
    blend later - uses exactly the same split.
    """
    if C.FOLDS_CSV.exists():
        saved = pd.read_csv(C.FOLDS_CSV)
        assert saved[C.ID].equals(train[C.ID].reset_index(drop=True)), "folds.csv does not match train ids"
        return saved["fold"].to_numpy()
    fold = np.full(len(train), -1, dtype=np.int8)
    skf = StratifiedKFold(n_splits=C.N_FOLDS, shuffle=True, random_state=C.SEED)
    for k, (_, va_idx) in enumerate(skf.split(np.zeros(len(train)), train[C.TARGET])):
        fold[va_idx] = k
    pd.DataFrame({C.ID: train[C.ID], "fold": fold}).to_csv(C.FOLDS_CSV, index=False)
    return fold


def run_cv(train, test, features, fit_predict, fold_transform=None, fold=None, folds_to_run=None, verbose=True):
    """Train one model per fold; return out-of-fold and fold-averaged test predictions.

    fit_predict(X_tr, y_tr, X_va, y_va, X_te) -> (va_pred, te_pred, info: dict)
    fold_transform(X_tr, y_tr, X_va, X_te) -> (X_tr, X_va, X_te)
        Hook for anything fitted on labels (target encoding, ...). It runs inside the fold
        and receives the training-fold labels only - never the validation labels.
    """
    fold = get_folds(train) if fold is None else np.asarray(fold)
    folds_to_run = list(range(C.N_FOLDS)) if folds_to_run is None else list(folds_to_run)
    y = train[C.TARGET].to_numpy()
    oof = np.full(len(train), np.nan)
    test_pred = np.zeros(len(test))
    fold_aucs, infos = [], []

    for k in folds_to_run:
        t0 = time.time()
        tr, va = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        X_tr, X_va, X_te = train.iloc[tr][features], train.iloc[va][features], test[features]
        y_tr, y_va = y[tr], y[va]
        if fold_transform is not None:
            X_tr, X_va, X_te = fold_transform(X_tr, y_tr, X_va, X_te)
        va_pred, te_pred, info = fit_predict(X_tr, y_tr, X_va, y_va, X_te)
        oof[va] = va_pred
        test_pred += te_pred / len(folds_to_run)
        fold_aucs.append(roc_auc_score(y_va, va_pred))
        infos.append(info)
        if verbose:
            iters = f"  best_iter {info['best_iteration']:>5}" if "best_iteration" in info else ""
            print(f"fold {k}: AUC {fold_aucs[-1]:.5f}{iters}  ({time.time() - t0:.0f}s)", flush=True)

    done = ~np.isnan(oof)
    return dict(oof=oof, test_pred=test_pred, fold=fold, fold_aucs=fold_aucs, infos=infos,
                oof_auc=roc_auc_score(y[done], oof[done]))
