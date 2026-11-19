# Kaggle Playground S6E11 — credit card fraud (ROC AUC)

## Setup
```bash
brew install libomp                      # macOS only, required by LightGBM
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
```
Put `train.csv`, `test.csv`, `sample_submission.csv` in `data/`, plus the original dataset
`credit_card_fraud_2026.csv` (Kaggle: uditjain13/credit-card-fraud-detection-2026) for `--fe orig`.
The GPT-2 token keys use `tiktoken`, which downloads GPT-2's public vocabulary on first use.

## Workflow
```bash
.venv/bin/python -m src.eda                                   # EDA -> reports/
.venv/bin/python -m pytest -q                                 # leakage + fold tests
.venv/bin/python -m src.train --change "what changed"         # 5-fold CV run
.venv/bin/python -m src.train --change "+ TE of X" --te X     # with in-fold target encoding
.venv/bin/python -m src.train --change "..." --model catboost # or xgboost, glm, glm_boost, xgb_glm_boost (default lightgbm)
.venv/bin/python -m src.train --change "..." --model glm_boost --param glm.spline_knots=8  # glm.KEY: GLM part
.venv/bin/python -m src.blend exp002 exp004 --change "..."    # rank-average blend of saved runs
.venv/bin/python -m src.stack exp026 exp028 --change "..."    # logistic stack on log-odds, nested CV
.venv/bin/python -m src.train --change "..." --fe spend_ratio # add target-free feature groups
.venv/bin/python -m src.train --change "..." --param num_leaves=63  # override one model setting
.venv/bin/python -m src.train --change "..." --keys           # + in-fold TE of all digit keys (m=20)
.venv/bin/python -m src.train --change "..." --keys exact cents --te-m 100  # chosen key kinds, smoothing
.venv/bin/python -m src.experiments --lb exp001 0.95          # record public LB after submitting
.venv/bin/python -m src.experiments --compare exp002 exp009   # fold-by-fold change vs exp002
```

Each run writes `runs/expNNN/` (`oof.csv`, `submission.csv`, `params.json`,
`feature_importance.csv`) and appends a row to `experiments.csv`. The root `submission.csv`
is replaced only when a run beats the best CV AUC so far, so it always holds the best run.

## Layout
| file | role |
|---|---|
| `src/config.py` | paths, id/target names, `N_FOLDS=5`, `SEED=42` |
| `src/data.py` | load CSVs; bools → 0/1, categoricals share one dtype across train/test |
| `src/features.py` | `add_features`, `add_digit_keys` (target-free); `InFoldTargetEncoder`, `InFoldKeyEncoder` (fold-only) |
| `src/cv.py` | fixed StratifiedKFold split (`data/folds.csv`) and the CV loop |
| `src/models.py` | LightGBM, CatBoost, XGBoost, GLM (L2 logistic) and GLM boost (LightGBM or XGBoost started from the GLM's log-odds) |
| `src/blend.py` | rank-average blend of saved runs, weights chosen on OOF AUC |
| `src/stack.py` | logistic-regression stack of saved model runs on their log-odds, scored by nested CV |
| `src/experiments.py` | run artifacts, `experiments.csv`, LB recording |
| `src/train.py` | entry point for one experiment |
| `tests/test_leakage.py` | proves fold-k predictions ignore fold-k labels |

## Digit keys
The data was synthesised from a 20k-row original ("Credit Card Fraud Detection 2026" on Kaggle)
by a generator that writes numbers digit by digit, so fraud signal sits in exact values and digit
patterns (cents, leading digits) that trees cannot reach with range splits. `--keys` cuts every
numeric column into keys (exact value, integer part, tens, 0.1 step, cents, each decimal digit,
last integer digit, leading digits, last 2/3 integer digits, printed length, GPT-2 tokens of
the integer part), target-encodes them inside each fold with m-estimate smoothing
(`--te-m 5 20 100` gives one encoding per m), and drops the raw keys - fed to trees as raw
categoricals they hurt badly.

`--fe orig` adds label-free traces of the generation: whether each value occurs in the original
20k rows (invented values are more often fraud) and whether pairs of values were copied together
from one original row (copied pairs are less often fraud).

## Rules
- Anything fitted on the target goes through `run_cv(..., fold_transform=...)`, which only
  ever sees training-fold labels. Never compute target statistics in `add_features`.
- All experiments share `data/folds.csv`, so OOF files line up for blending.
- Public LB is a small, noisy slice of test (train/test are indistinguishable; adversarial
  AUC 0.499). Trust CV. All runs share the same folds, so judge a change fold by fold
  (`fold_aucs` in each `params.json`): a small gain on all 5 folds is likely real, a mixed
  result is likely noise.
