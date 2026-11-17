"""Quick EDA.   Run:  python -m src.eda

Prints a summary and writes reports/eda_columns.csv and reports/eda_values.csv.

Train-vs-test checks
  * numeric columns: KS statistic (0 = identical distributions, 1 = no overlap)
  * categorical / bool columns: total-variation distance between value shares (0 = identical)
  * adversarial validation: a LightGBM that tries to tell train rows from test rows.
    AUC ~0.50 -> same distribution -> local CV should be a reliable guide to the LB.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import TargetEncoder

from . import config as C
from .data import BOOL_COLS, CAT_COLS, FEATURES, NUM_COLS, load_raw, prepare

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 300)

LOW_CARD = 25  # numeric columns with <= this many unique values also get a per-value table


def section(title: str) -> None:
    print(f"\n{'=' * 6} {title} {'=' * max(4, 74 - len(title))}")


def column_table(train_raw: pd.DataFrame, train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    y = train[C.TARGET]
    rows = []
    for col in FEATURES:
        kind = "numeric" if col in NUM_COLS else "categorical" if col in CAT_COLS else "bool"
        tr, te = train[col], test[col]
        if kind == "numeric":
            shift = ks_2samp(tr.dropna(), te.dropna()).statistic
            auc = roc_auc_score(y, tr.fillna(tr.median()))
        else:
            p_tr = tr.value_counts(normalize=True, dropna=False)
            p_te = te.value_counts(normalize=True, dropna=False)
            shift = 0.5 * p_tr.subtract(p_te, fill_value=0).abs().sum()
            if kind == "categorical":
                # cross-fitted (out-of-fold) target encoding, so this number is leak-free too
                inner_cv = StratifiedKFold(5, shuffle=True, random_state=C.SEED)
                enc = TargetEncoder(target_type="binary", cv=inner_cv).fit_transform(tr.to_frame(), y)
                auc = roc_auc_score(y, enc[:, 0])
            else:
                auc = roc_auc_score(y, tr.fillna(-1))
        rows.append(dict(
            column=col, raw_dtype=str(train_raw[col].dtype), kind=kind,
            nunique_train=tr.nunique(), nunique_test=te.nunique(),
            missing_train=int(tr.isna().sum()), missing_test=int(te.isna().sum()),
            test_values_unseen_in_train=len(set(te.dropna().unique()) - set(tr.dropna().unique())),
            shift_train_vs_test=round(float(shift), 4),
            auc_vs_target=round(float(auc), 4),
        ))
    return pd.DataFrame(rows)


def value_table(train: pd.DataFrame, test: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Share in train/test and fraud rate for every value of low-cardinality columns."""
    out = []
    for col in cols:
        g = train.groupby(col, observed=False, dropna=False)[C.TARGET].agg(n_train="size", fraud_rate="mean")
        g["share_train"] = g["n_train"] / len(train)
        g["share_test"] = test[col].value_counts(normalize=True, dropna=False).reindex(g.index).fillna(0)
        g = g.reset_index().rename(columns={col: "value"})
        g.insert(0, "column", col)
        out.append(g[["column", "value", "n_train", "share_train", "share_test", "fraud_rate"]])
    return pd.concat(out, ignore_index=True)


def adversarial_validation(train: pd.DataFrame, test: pd.DataFrame, n_splits: int = 3):
    X = pd.concat([train[FEATURES], test[FEATURES]], ignore_index=True)
    is_test = np.r_[np.zeros(len(train)), np.ones(len(test))]
    oof, gain = np.zeros(len(X)), np.zeros(len(FEATURES))
    for tr_idx, va_idx in StratifiedKFold(n_splits, shuffle=True, random_state=C.SEED).split(X, is_test):
        m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.1, subsample=0.5, subsample_freq=1,
                               colsample_bytree=0.8, random_state=C.SEED, verbose=-1)
        m.fit(X.iloc[tr_idx], is_test[tr_idx])
        oof[va_idx] = m.predict_proba(X.iloc[va_idx])[:, 1]
        gain += m.booster_.feature_importance("gain")
    imp = pd.Series(gain / gain.sum(), index=FEATURES).sort_values(ascending=False)
    return roc_auc_score(is_test, oof), imp


def main() -> None:
    C.REPORTS_DIR.mkdir(exist_ok=True)
    train_raw, test_raw = load_raw()
    train, test = prepare(train_raw, test_raw)
    y = train[C.TARGET]

    section("Shapes")
    print(f"train {train.shape}   test {test.shape}")

    section("Target")
    print(y.value_counts().rename_axis(C.TARGET).to_frame("rows").assign(share=lambda d: d.rows / len(y)))
    print(f"fraud rate = {y.mean():.6f}  (1 positive per {1 / y.mean():.0f} rows)")
    sample_const = pd.read_csv(C.SAMPLE_SUB_CSV)[C.TARGET].iloc[0]
    print(f"sample_submission constant = {sample_const:.6f}")

    section("Ids")
    for name, df in (("train", train), ("test", test)):
        ids = df[C.ID]
        print(f"{name}: {ids.min()}..{ids.max()}  unique={ids.is_unique}  contiguous={ids.max() - ids.min() + 1 == len(ids)}")
    print(f"AUC of id vs target in train = {roc_auc_score(y, train[C.ID]):.4f}  (0.5 = row order carries no signal)")

    section("Duplicates")
    h_tr = pd.util.hash_pandas_object(train[FEATURES], index=False)
    h_te = pd.util.hash_pandas_object(test[FEATURES], index=False)
    print(f"duplicated feature rows within train: {h_tr.duplicated().sum()}")
    print(f"duplicated feature rows within test:  {h_te.duplicated().sum()}")
    print(f"test rows whose features appear in train: {h_te.isin(set(h_tr)).sum()}")

    section("Columns (types, uniques, missing, train-vs-test shift, univariate AUC)")
    cols = column_table(train_raw, train, test)
    print(cols.to_string(index=False))
    cols.to_csv(C.REPORTS_DIR / "eda_columns.csv", index=False)
    print("\nshift: KS stat (numeric) or total-variation distance (cat/bool); 0 = identical")
    print("auc_vs_target: single-column AUC; 0.5 = no signal, <0.5 = lower values -> more fraud")

    section("Numeric columns: train vs test")
    stats = ["mean", "std", "min", "50%", "max"]
    desc = pd.concat({"train": train[NUM_COLS].describe().T[stats], "test": test[NUM_COLS].describe().T[stats]}, axis=1)
    print(desc.round(2).to_string())

    section(f"Value tables (categorical, bool, numeric with <= {LOW_CARD} uniques)")
    low_card = [c for c in NUM_COLS if train[c].nunique() <= LOW_CARD]
    vals = value_table(train, test, CAT_COLS + BOOL_COLS + low_card)
    vals.to_csv(C.REPORTS_DIR / "eda_values.csv", index=False)
    print(vals.round(4).to_string(index=False))

    section("Adversarial validation (train vs test)")
    auc, imp = adversarial_validation(train, test)
    print(f"adversarial AUC = {auc:.4f}   (0.50 = indistinguishable)")
    print("top gain share in the adversarial model:", imp.head(5).round(3).to_dict())

    print(f"\nwrote {C.REPORTS_DIR / 'eda_columns.csv'} and {C.REPORTS_DIR / 'eda_values.csv'}")


if __name__ == "__main__":
    main()
