"""Per-run artifacts + the experiments.csv log.

Each run writes runs/<exp_id>/:
    oof.csv                 id, fold, is_fraud, oof   (out-of-fold predictions, for stacking)
    submission.csv          id, is_fraud              (mean of the 5 fold models on test)
    params.json             everything needed to reproduce the run
    feature_importance.csv  mean gain share over folds

The root submission.csv is replaced only when a run beats the best CV AUC so far.

experiments.csv gets one row per run. public_lb / private_lb stay empty until Kaggle scores it:
    python -m src.experiments --lb exp001 0.91234        public leaderboard
    python -m src.experiments --private exp001 0.91111   private leaderboard (after the competition)
Compare runs fold by fold against a reference run:
    python -m src.experiments --compare exp002 exp009 exp010
"""
import argparse
import json
import re
from datetime import datetime

import numpy as np
import pandas as pd

from . import config as C

LOG_COLUMNS = ["exp_id", "date", "change", "cv_auc", "cv_std", "public_lb", "private_lb", "n_features", "run_dir"]


def read_log() -> pd.DataFrame:
    if C.EXPERIMENTS_CSV.exists():
        return _tidy(pd.read_csv(C.EXPERIMENTS_CSV, dtype={"public_lb": "float64", "private_lb": "float64"}))
    return pd.DataFrame(columns=LOG_COLUMNS)


def _tidy(log: pd.DataFrame) -> pd.DataFrame:
    """Columns in LOG_COLUMNS order (private_lb added to older logs); whole-number n_features,
    blank for blends and stacks (which have no feature count)."""
    log = log.reindex(columns=LOG_COLUMNS)
    return log.assign(n_features=pd.to_numeric(log["n_features"]).astype("Int64"))


def next_exp_id() -> str:
    """One past the highest id in experiments.csv or runs/ (so a crashed run never gets reused)."""
    run_dirs = [p.name for p in C.RUNS_DIR.glob("exp*")] if C.RUNS_DIR.exists() else []
    ids = [*map(str, read_log()["exp_id"]), *run_dirs]
    nums = [int(m.group(1)) for e in ids if (m := re.fullmatch(r"exp(\d+)", e))]
    return f"exp{max(nums, default=0) + 1:03d}"


def make_submission(test: pd.DataFrame, test_pred: np.ndarray) -> pd.DataFrame:
    """Submission in sample_submission's row order, with sanity checks."""
    sub = pd.read_csv(C.SAMPLE_SUB_CSV)
    assert sub[C.ID].equals(test[C.ID].reset_index(drop=True)), "test ids differ from sample_submission"
    assert len(test_pred) == len(sub) and np.isfinite(test_pred).all(), "bad test predictions"
    assert ((test_pred >= 0) & (test_pred <= 1)).all(), "predictions outside [0, 1]"
    sub[C.TARGET] = test_pred
    return sub


def save_run(exp_id: str, change: str, train: pd.DataFrame, test: pd.DataFrame, result: dict,
             params: dict) -> tuple[pd.DataFrame, bool]:
    """Write runs/<exp_id>/, append to experiments.csv; returns (log, is_best_cv_so_far)."""
    run_dir = C.RUNS_DIR / exp_id
    run_dir.mkdir(parents=True, exist_ok=False)

    pd.DataFrame({C.ID: train[C.ID].to_numpy(), "fold": result["fold"],
                  C.TARGET: train[C.TARGET].to_numpy(), "oof": result["oof"]}).to_csv(run_dir / "oof.csv", index=False)

    sub = make_submission(test, result["test_pred"])
    sub.to_csv(run_dir / "submission.csv", index=False)
    prev_best = pd.to_numeric(read_log()["cv_auc"]).max()  # NaN before the first run
    is_best = not prev_best >= result["oof_auc"]
    if is_best:  # the root submission.csv always holds the best-CV run
        sub.to_csv(C.SUBMISSION_CSV, index=False)

    importances = [i["importance"] for i in result["infos"] if "importance" in i]  # blends and stacks have none
    if importances:
        imp = pd.concat(importances, axis=1).mean(axis=1)
        (imp / imp.sum()).sort_values(ascending=False).rename("gain_share").to_csv(
            run_dir / "feature_importance.csv", index_label="feature")

    params = {**params, "change": change, "oof_auc": result["oof_auc"], "fold_aucs": result["fold_aucs"],
              "best_iterations": [i.get("best_iteration") for i in result["infos"]]}
    (run_dir / "params.json").write_text(json.dumps(params, indent=2, default=str))

    row = dict(exp_id=exp_id, date=datetime.now().strftime("%Y-%m-%d %H:%M"), change=change,
               cv_auc=round(result["oof_auc"], 6), cv_std=round(float(np.std(result["fold_aucs"])), 6),
               public_lb=np.nan, private_lb=np.nan, n_features=result["infos"][0].get("n_features", np.nan), run_dir=f"runs/{exp_id}")
    log = read_log()
    log = pd.DataFrame([row]) if log.empty else pd.concat([log, pd.DataFrame([row])], ignore_index=True)
    log = _tidy(log[LOG_COLUMNS])
    log.to_csv(C.EXPERIMENTS_CSV, index=False)
    return log, is_best


def compare(ref: str, others: list[str]) -> None:
    """Per-fold AUC change of each run vs a reference run. All runs share the same folds, so
    the differences are paired: a gain on every fold is likely real, a mixed one likely noise."""
    aucs = {e: np.array(json.loads((C.RUNS_DIR / e / "params.json").read_text())["fold_aucs"])
            for e in [ref, *others]}
    table = pd.DataFrame({e: aucs[e] - aucs[ref] for e in others}).rename_axis("fold")
    print(f"AUC change vs {ref}, fold by fold (positive = better):")
    print(table.round(5).to_string())
    for e in others:
        d = table[e]
        print(f"{e}: mean {d.mean():+.5f}, better on {(d > 0).sum()}/{len(d)} folds")


def set_score(exp_id: str, column: str, score: float) -> None:
    """Record a leaderboard score (public_lb or private_lb) for one run."""
    log = read_log()
    assert (log["exp_id"] == exp_id).any(), f"{exp_id} not in {C.EXPERIMENTS_CSV.name}"
    log.loc[log["exp_id"] == exp_id, column] = score
    log.to_csv(C.EXPERIMENTS_CSV, index=False)
    print(log.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Record a leaderboard score, or compare runs fold by fold")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--lb", nargs=2, metavar=("EXP_ID", "SCORE"), help="record a public LB score")
    mode.add_argument("--private", nargs=2, metavar=("EXP_ID", "SCORE"), help="record a private LB score")
    mode.add_argument("--compare", nargs="+", metavar="EXP_ID", help="reference run first, then runs to compare")
    a = ap.parse_args()
    if a.lb or a.private:
        exp_id, score = a.lb or a.private
        set_score(exp_id, "public_lb" if a.lb else "private_lb", float(score))
    else:
        compare(a.compare[0], a.compare[1:])
