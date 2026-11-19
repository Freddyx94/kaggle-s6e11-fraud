"""Run one experiment: 5-fold CV -> OOF + test predictions -> runs/<exp_id>/ + experiments.csv.

    python -m src.train --change "LightGBM baseline: raw features, native categoricals"
    python -m src.train --change "+ in-fold TE of card_age_months" --te card_age_months
    python -m src.train --change "CatBoost, same features" --model catboost
    python -m src.train --change "XGBoost, same features" --model xgboost
    python -m src.train --change "+ spend ratio" --fe spend_ratio
    python -m src.train --change "num_leaves 31 -> 63" --param num_leaves=63
    python -m src.train --change "+ in-fold TE of all digit keys" --keys
    python -m src.train --change "+ in-fold TE of exact values and cents, m=100" --keys exact cents --te-m 100

Every run keeps runs/<exp_id>/submission.csv; the root submission.csv is replaced only when
the run beats the best CV AUC so far.
"""
import argparse
import time

from . import config as C
from .cv import run_cv
from .data import load_data
from .experiments import next_exp_id, save_run
from .features import (FEATURE_GROUPS, KEY_KINDS, InFoldKeyEncoder, InFoldTargetEncoder, add_digit_keys,
                       add_features, chain)
from .models import (CAT_PARAMS, EARLY_STOPPING_ROUNDS, GLM_PARAMS, LGB_PARAMS, NUM_BOOST_ROUND, XGB_PARAMS,
                     make_catboost, make_glm, make_glm_boost, make_lgbm, make_xgb_glm_boost, make_xgboost)

MODELS = {  # --model name -> (factory, model params recorded in params.json; --param overrides the first)
    "lightgbm": (make_lgbm, dict(lgb_params=LGB_PARAMS)),
    "catboost": (make_catboost, dict(cat_params=CAT_PARAMS)),
    "xgboost": (make_xgboost, dict(xgb_params=XGB_PARAMS)),
    "glm": (make_glm, dict(glm_params=GLM_PARAMS)),
    "glm_boost": (make_glm_boost, dict(lgb_params=LGB_PARAMS, glm_params=GLM_PARAMS)),  # glm.KEY=VALUE for the GLM
    "xgb_glm_boost": (make_xgb_glm_boost, dict(xgb_params=XGB_PARAMS, glm_params=GLM_PARAMS)),
}


def parse_param(text: str) -> tuple[str, object]:
    """'num_leaves=63' -> ('num_leaves', 63). Numbers become int/float, anything else stays text."""
    key, sep, raw = text.partition("=")
    if not sep or not key.strip():
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got {text!r}")
    for cast in (int, float):
        try:
            return key.strip(), cast(raw)
        except ValueError:
            pass
    return key.strip(), raw


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--change", required=True, help="what this run changes (goes into experiments.csv)")
    ap.add_argument("--te", nargs="*", default=[], metavar="COL", help="columns to target-encode inside each fold")
    ap.add_argument("--model", choices=list(MODELS), default="lightgbm")
    ap.add_argument("--fe", nargs="*", default=[], choices=list(FEATURE_GROUPS), metavar="GROUP",
                    help=f"target-free feature groups to add: {', '.join(FEATURE_GROUPS)}")
    ap.add_argument("--param", action="append", default=[], type=parse_param, metavar="KEY=VALUE",
                    help="override one model setting for this run, e.g. --param num_leaves=63 (repeatable)")
    ap.add_argument("--keys", nargs="*", default=None, choices=list(KEY_KINDS), metavar="KIND",
                    help=f"target-encode digit keys inside each fold; no KIND = all: {', '.join(KEY_KINDS)}")
    ap.add_argument("--te-m", nargs="+", type=float, default=[20.0], metavar="M",
                    help="smoothing strength m of the --keys encoding; several values = one encoding per m")
    args = ap.parse_args()

    t0 = time.time()
    train, test = load_data()
    train, test = add_features(train, test, args.fe)
    kinds, key_cols = [], []
    if args.keys is not None:
        kinds = args.keys or list(KEY_KINDS)
        train, test, key_cols = add_digit_keys(train, test, kinds)
    features = [c for c in train.columns if c not in (C.ID, C.TARGET)]
    transforms = ([InFoldTargetEncoder(args.te)] if args.te else []) + \
                 ([InFoldKeyEncoder(key_cols, m=args.te_m)] if key_cols else [])
    fold_transform = chain(*transforms) if transforms else None

    exp_id = next_exp_id()
    make_model, model_params = MODELS[args.model]
    overrides = dict(args.param)
    names = list(model_params)  # KEY=VALUE goes to the first params; PREFIX.KEY=VALUE to <PREFIX>_params
    routed = {name: {} for name in names}
    for key, value in overrides.items():
        prefix, dot, sub = key.rpartition(".")
        name = f"{prefix}_params" if dot else names[0]
        if name not in routed:
            ap.error(f"--param {key}: {args.model} has no {prefix} settings (it has {', '.join(names)})")
        if sub not in model_params[name]:
            print(f"note: '{sub}' is not one of the default {name} - check the spelling")
        routed[name][sub] = value
    model_params = {name: {**p, **routed[name]} for name, p in model_params.items()}
    model_kwargs = dict(params=routed[names[0]], **{name: routed[name] for name in names[1:]})
    m_text = ",".join(f"{m:g}" for m in args.te_m)
    keys_text = f"{len(key_cols)} (m={m_text})" if key_cols else "none"
    print(f"{exp_id} [{args.model}]: {args.change}\n{len(features) - len(key_cols)} input features "
          f"(engineered groups: {args.fe or 'none'}), in-fold TE on: {args.te or 'none'}, "
          f"digit keys: {keys_text}, setting overrides: {overrides or 'none'}")
    result = run_cv(train, test, features, make_model(**model_kwargs), fold_transform)

    params = dict(model=args.model, **model_params, param_overrides=overrides, num_boost_round=NUM_BOOST_ROUND,
                  early_stopping_rounds=EARLY_STOPPING_ROUNDS, fe_groups=args.fe, features=features, te_cols=args.te,
                  key_kinds=kinds, key_cols=key_cols, te_m=args.te_m if key_cols else None,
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
