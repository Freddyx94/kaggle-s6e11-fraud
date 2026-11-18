"""Blend saved runs using their out-of-fold predictions.

    python -m src.blend exp002 exp004 --change "blend LightGBM exp002 + CatBoost exp004"

* Every run's predictions are turned into ranks scaled to 0..1 before averaging. AUC only
  depends on the order of predictions, so rank averaging combines models safely even when
  their probabilities are on different scales.
* Weights (summing to 1) are picked by grid search on the out-of-fold AUC. With two runs that
  is one number fitted on 700k rows, so the optimism it adds to CV is negligible. Test
  predictions are never used to choose anything.
* The blend is saved like any run: runs/<exp_id>/, a row in experiments.csv, and the root
  submission.csv is replaced only if the blend beats the best CV so far.
"""
import argparse
import itertools

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from . import config as C
from .experiments import next_exp_id, save_run


def to_rank(x) -> np.ndarray:
    return rankdata(x) / len(x)


def weight_grid(n: int, step: float):
    """All weight vectors of length n on a `step` grid that sum to 1."""
    ticks = np.round(np.arange(0, 1 + 1e-9, step), 10)
    for head in itertools.product(ticks, repeat=n - 1):
        if sum(head) <= 1 + 1e-9:
            yield np.array([*head, max(0.0, 1 - sum(head))])


def make_auc(y):
    """ROC AUC for fixed labels via the rank (Mann-Whitney) formula. Same value as sklearn's
    roc_auc_score (tied scores get average ranks), but faster - it matters because the weight
    search scores thousands of candidate blends."""
    pos = np.asarray(y) == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())

    def auc(score) -> float:
        return float((rankdata(score)[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))

    return auc


def fold_aucs(y, pred, fold) -> list[float]:
    return [roc_auc_score(y[fold == k], pred[fold == k]) for k in range(C.N_FOLDS)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="experiment ids to blend, e.g. exp002 exp004")
    ap.add_argument("--change", required=True, help="description for experiments.csv")
    ap.add_argument("--step", type=float, default=0.05, help="weight grid step")
    args = ap.parse_args()
    assert len(args.runs) >= 2, "need at least two runs"

    oofs = [pd.read_csv(C.RUNS_DIR / e / "oof.csv") for e in args.runs]
    subs = [pd.read_csv(C.RUNS_DIR / e / "submission.csv") for e in args.runs]
    ref = oofs[0]
    for e, o, s in zip(args.runs, oofs, subs):
        assert o[C.ID].equals(ref[C.ID]) and o["fold"].equals(ref["fold"]), f"{e}: different rows or folds"
        assert s[C.ID].equals(subs[0][C.ID]), f"{e}: different test ids"
    y, fold = ref[C.TARGET].to_numpy(), ref["fold"].to_numpy()
    R_oof = np.column_stack([to_rank(o["oof"]) for o in oofs])
    R_test = np.column_stack([to_rank(s[C.TARGET]) for s in subs])

    auc = make_auc(y)
    grid = list(weight_grid(len(args.runs), args.step))
    print(f"searching {len(grid)} weight combinations ...", flush=True)
    best_w, best_auc = None, -1.0
    for w in grid:
        score = auc(R_oof @ w)
        if score > best_auc:
            best_w, best_auc = w, score
    oof, test_pred = np.clip(R_oof @ best_w, 0, 1), np.clip(R_test @ best_w, 0, 1)  # guard float round-off
    best_auc = roc_auc_score(y, oof)  # report the same sklearn number as every other run

    table = pd.DataFrame({e: fold_aucs(y, R_oof[:, i], fold) for i, e in enumerate(args.runs)})
    table["blend"] = fold_aucs(y, oof, fold)
    table.loc["OOF"] = [roc_auc_score(y, R_oof[:, i]) for i in range(len(args.runs))] + [best_auc]
    best_single = table.loc["OOF", args.runs].idxmax()
    table["blend - best single"] = table["blend"] - table[best_single]
    print("weights:", dict(zip(args.runs, best_w.round(3).tolist())))
    print(table.rename_axis("fold").round(5).to_string())
    gains = table["blend - best single"].iloc[:C.N_FOLDS]
    print(f"blend beats {best_single} on {(gains > 0).sum()}/{C.N_FOLDS} folds")

    result = dict(oof=oof, test_pred=test_pred, fold=fold, fold_aucs=table["blend"].iloc[:C.N_FOLDS].tolist(),
                  oof_auc=best_auc, infos=[{}])
    exp_id = next_exp_id()
    log, is_best = save_run(exp_id, args.change, ref[[C.ID, C.TARGET]], subs[0][[C.ID]], result,
                            params=dict(model="blend", method="rank average", runs=args.runs,
                                        weights=best_w.tolist(), step=args.step))
    root = C.SUBMISSION_CSV.name
    print(f"\nsaved runs/{exp_id}/ -- " + (f"new best CV, also written to {root}" if is_best
                                           else f"not the best CV, {root} left unchanged") + "\n")
    print(log.tail(5).to_string(index=False))


if __name__ == "__main__":
    main()
