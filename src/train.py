"""Run one experiment: 5-fold CV -> OOF + test predictions -> runs/<exp_id>/ + experiments.csv.

    python -m src.train --change "LightGBM baseline: raw features, native categoricals"
    python -m src.train --change "+ in-fold TE of card_age_months" --te card_age_months
    python -m src.train --change "CatBoost, same features" --model catboost

Every run keeps runs/<exp_id>/submission.csv; the root submission.csv is replaced only when
the run beats the best CV AUC so far.
"""
import argparse
import time

from . import config as C
from .cv import run_cv
from .data import load_data
from .experiments import next_exp_id, save_run
from .features import InFoldTargetEncoder, add_features
from .models import CAT_PARAMS, EARLY_STOPPING_ROUNDS, LGB_PARAMS, NUM_BOOST_ROUND, make_catboost, make_lgbm

MODELS = {  # --model name -> (factory, model params recorded in params.json)
    "lightgbm": (make_lgbm, dict(lgb_params=LGB_PARAMS)),
    "catboost": (make_catboost, dict(cat_params=CAT_PARAMS)),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--change", required=True, help="what this run changes (goes into experiments.csv)")
    ap.add_argument("--te", nargs="*", default=[], metavar="COL", help="columns to target-encode inside each fold")
    ap.add_argument("--model", choices=list(MODELS), default="lightgbm")
    args = ap.parse_args()

    t0 = time.time()
    train, test = load_data()
    train, test = add_features(train), add_features(test)
    features = [c for c in train.columns if c not in (C.ID, C.TARGET)]
    fold_transform = InFoldTargetEncoder(args.te) if args.te else None

    exp_id = next_exp_id()
    make_model, model_params = MODELS[args.model]
    print(f"{exp_id} [{args.model}]: {args.change}\n{len(features)} input features, in-fold TE on: {args.te or 'none'}")
    result = run_cv(train, test, features, make_model(), fold_transform)

    params = dict(model=args.model, **model_params, num_boost_round=NUM_BOOST_ROUND,
                  early_stopping_rounds=EARLY_STOPPING_ROUNDS, features=features, te_cols=args.te,
                  n_folds=C.N_FOLDS, fold_seed=C.SEED)
    log, is_best = save_run(exp_id, args.change, train, test, result, params)

    fa = result["fold_aucs"]
    print(f"\nOOF AUC {result['oof_auc']:.5f} | fold mean {sum(fa) / len(fa):.5f} "
          f"(min {min(fa):.5f}, max {max(fa):.5f}) | {time.time() - t0:.0f}s")
    root = C.SUBMISSION_CSV.name
    print(f"saved runs/{exp_id}/ -- " + (f"new best CV, also written to {root}" if is_best
                                         else f"not the best CV, {root} left unchanged") + "\n")
    print(log.tail(5).to_string(index=False))


if __name__ == "__main__":
    main()
