"""Stack saved runs: a logistic regression on their out-of-fold log-odds, scored by nested CV.

    python -m src.stack exp026 exp028 exp031 --change "stack: ..."

* Each member's predictions are turned into log-odds and the stacker learns one weight per
  member (plus an intercept), so it scales to many members.
* Nested CV: for each fold k the stacker is fitted on the other folds' out-of-fold predictions
  and scores fold k, so the stack's CV is as honest as its members'.
* Test: a stacker fitted on all out-of-fold rows, applied to the members' test predictions.
* Members must be model runs (probabilities); blends (rank scores, from the removed blend.py)
  and stacks are rejected.
* Saved like any run: runs/<exp_id>/, a row in experiments.csv, root submission.csv only if
  it beats the best CV so far.
"""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from . import config as C
from .experiments import next_exp_id, save_run


def fold_aucs(y, pred, fold) -> list[float]:
    return [roc_auc_score(y[fold == k], pred[fold == k]) for k in range(C.N_FOLDS)]


def log_odds(p) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="model runs to stack, e.g. exp026 exp028 exp031")
    ap.add_argument("--change", required=True, help="description for experiments.csv")
    ap.add_argument("--C", type=float, default=1.0, dest="c", help="inverse L2 strength of the stacker")
    args = ap.parse_args()
    assert len(args.runs) >= 2, "need at least two runs"

    for e in args.runs:
        model = json.loads((C.RUNS_DIR / e / "params.json").read_text()).get("model")
        assert model not in ("blend", "stack"), f"{e} is a {model}; only model runs can be stacked"
    oofs = [pd.read_csv(C.RUNS_DIR / e / "oof.csv") for e in args.runs]
    subs = [pd.read_csv(C.RUNS_DIR / e / "submission.csv") for e in args.runs]
    ref = oofs[0]
    for e, o, s in zip(args.runs, oofs, subs):
        assert o[C.ID].equals(ref[C.ID]) and o["fold"].equals(ref["fold"]), f"{e}: different rows or folds"
        assert s[C.ID].equals(subs[0][C.ID]), f"{e}: different test ids"
    y, fold = ref[C.TARGET].to_numpy(), ref["fold"].to_numpy()
    Z = np.column_stack([log_odds(o["oof"]) for o in oofs])
    Z_test = np.column_stack([log_odds(s[C.TARGET]) for s in subs])

    def stacker(rows):
        return LogisticRegression(C=args.c, max_iter=1000).fit(Z[rows], y[rows])

    oof = np.empty(len(y))
    for k in range(C.N_FOLDS):  # nested: fold k is scored by a stacker that never saw its labels
        oof[fold == k] = stacker(fold != k).decision_function(Z[fold == k])
    final = stacker(np.ones(len(y), dtype=bool))
    oof, test_pred = expit(oof), expit(final.decision_function(Z_test))
    oof_auc = roc_auc_score(y, oof)

    table = pd.DataFrame({e: fold_aucs(y, Z[:, i], fold) for i, e in enumerate(args.runs)})
    table["stack"] = fold_aucs(y, oof, fold)
    table.loc["OOF"] = [roc_auc_score(y, Z[:, i]) for i in range(len(args.runs))] + [oof_auc]
    best_single = table.loc["OOF", args.runs].idxmax()
    table["stack - best single"] = table["stack"] - table[best_single]
    weights = dict(zip(args.runs, final.coef_[0].round(3).tolist()))
    print("weights on log-odds:", weights, f"intercept {final.intercept_[0]:.3f}")
    print(table.rename_axis("fold").round(5).to_string())
    gains = table["stack - best single"].iloc[:C.N_FOLDS]
    print(f"stack beats {best_single} on {(gains > 0).sum()}/{C.N_FOLDS} folds")

    result = dict(oof=oof, test_pred=test_pred, fold=fold, fold_aucs=table["stack"].iloc[:C.N_FOLDS].tolist(),
                  oof_auc=oof_auc, infos=[{}])
    exp_id = next_exp_id()
    log, is_best = save_run(exp_id, args.change, ref[[C.ID, C.TARGET]], subs[0][[C.ID]], result,
                            params=dict(model="stack", method="logistic regression on member log-odds, nested CV",
                                        runs=args.runs, C=args.c, weights=final.coef_[0].tolist(),
                                        intercept=float(final.intercept_[0])))
    root = C.SUBMISSION_CSV.name
    print(f"\nsaved runs/{exp_id}/ -- " + (f"new best CV, also written to {root}" if is_best
                                           else f"not the best CV, {root} left unchanged") + "\n")
    print(log.tail(5).to_string(index=False))


if __name__ == "__main__":
    main()
