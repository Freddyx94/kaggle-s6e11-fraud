"""Feature engineering, split by whether the target is involved.

1. add_features(train, test, groups)  target-free. May use train+test *feature* values (e.g. how
                                      often a value occurs) but never labels, so it is safe to
                                      run once before CV. Groups are switched on with --fe.
   add_digit_keys(train, test, kinds) target-free: integer key columns (exact value, cents,
                                      leading digits, ...) that only InFoldKeyEncoder consumes.
2. InFoldTargetEncoder,               use labels, so they are only ever called inside the CV loop
   InFoldKeyEncoder                   (run_cv's fold_transform hook) with the training fold's labels.
"""
import itertools

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import TargetEncoder

from . import config as C
from .data import BOOL_COLS, NUM_COLS

DECIMAL_COLS = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd",
                "velocity_score", "merchant_risk_score"]


def _cents(df: pd.DataFrame, col: str) -> np.ndarray:
    """Column values as integer cents, so values compare exactly (every value has <= 2 decimals)."""
    return np.rint(df[col].to_numpy(np.float64) * 100).astype(np.int64)


def _spend_ratio(train, test, both):
    """Purchase size relative to the account balance."""
    for df in (train, test):
        df["spend_ratio"] = df["amount_usd"] / df["account_balance_usd"]


def _amount_vs_category(train, test, both):
    """Amount relative to the median amount in the same merchant_category."""
    median = both.groupby("merchant_category", observed=True)["amount_usd"].median()
    for df in (train, test):
        df["amount_vs_category"] = df["amount_usd"] / df["merchant_category"].map(median).astype("float64")


def _value_counts(train, test, both):
    """How often each exact value occurs (train+test), for the two strongest many-valued columns."""
    for col in ("merchant_risk_score", "velocity_score"):
        counts = both[col].value_counts()
        for df in (train, test):
            df[f"count_{col}"] = df[col].map(counts).astype("int32")


def _orig_artefacts(train, test, both):
    """Traces of how the rows were generated from the original 20k rows (C.ORIGINAL_CSV), from
    feature values only - no labels: does each value occur in the original (invented values are
    more often fraud), and was a pair of values copied together from one original row (copied
    pairs are less often fraud), plus how many of each a row has."""
    orig = pd.read_csv(C.ORIGINAL_CSV)
    new = {}
    for col in NUM_COLS:
        has = np.isin(_cents(both, col), _cents(orig, col))
        if not has.all():
            new[f"orig_has_{col}"] = has
    n_absent = sum(~has for has in new.values())
    pairs = {f"orig_pair_{a}_{b}": np.isin(_cents(both, a) * 10**8 + _cents(both, b),
                                           _cents(orig, a) * 10**8 + _cents(orig, b))
             for a, b in itertools.combinations(DECIMAL_COLS, 2)}
    new |= pairs | {"orig_n_absent": n_absent, "orig_n_pairs": sum(pairs.values())}
    for name, values in new.items():
        train[name] = values[:len(train)].astype(np.int8)
        test[name] = values[len(train):].astype(np.int8)


FEATURE_GROUPS = {
    "spend_ratio": _spend_ratio,
    "amount_vs_category": _amount_vs_category,
    "value_counts": _value_counts,
    "orig": _orig_artefacts,
}


def add_features(train: pd.DataFrame, test: pd.DataFrame, groups=()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add the requested target-free feature groups (keys of FEATURE_GROUPS) to train and test."""
    train, test = train.copy(), test.copy()
    both = pd.concat([train.drop(columns=C.TARGET), test], ignore_index=True)  # features only, no labels
    for group in groups:
        FEATURE_GROUPS[group](train, test, both)
    return train, test


class InFoldTargetEncoder:
    """Smoothed mean-target encoding, fitted on the training fold only.

    Used as  X_tr, X_va, X_te = enc(X_tr, y_tr, X_va, X_te)  once per outer fold:
      * training-fold rows are encoded by inner StratifiedKFold cross-fitting, so a row's own
        label never feeds its own encoding (otherwise the model learns to over-trust TE values
        that are cleaner than anything it will see on validation/test);
      * validation and test rows are encoded with statistics from the whole training fold.
    It never receives validation labels, so it cannot leak them.
    Unseen categories get the training-fold prior. Works for numeric columns too (each distinct
    value is treated as a category).
    """

    def __init__(self, cols, inner_splits: int = 5, seed: int = C.SEED, keep_original: bool = True):
        self.cols = list(cols)
        self.inner_splits = inner_splits
        self.seed = seed
        self.keep_original = keep_original

    def __call__(self, X_tr, y_tr, X_va, X_te):
        inner_cv = StratifiedKFold(self.inner_splits, shuffle=True, random_state=self.seed)
        enc = TargetEncoder(target_type="binary", smooth="auto", cv=inner_cv)
        names = [f"te_{c}" for c in self.cols]
        encoded = (enc.fit_transform(X_tr[self.cols], y_tr), enc.transform(X_va[self.cols]),
                   enc.transform(X_te[self.cols]))
        out = []
        for X, E in zip((X_tr, X_va, X_te), encoded):
            X = X.assign(**dict(zip(names, E.T)))
            out.append(X if self.keep_original else X.drop(columns=self.cols))
        return tuple(out)


# ---- Digit keys --------------------------------------------------------------------------------
# The data was synthesised from a 20k-row original by a generator that writes numbers digit by
# digit, so fraud signal sits in exact values and digit patterns (cents, leading digits), which
# trees cannot express with range splits. Each numeric column is cut into keys; the keys are
# target-encoded inside each fold (InFoldKeyEncoder) and never reach a model as raw codes.
# All kinds work on the value in integer cents, v = round(x * 100) (every value has <= 2 decimals).

_POW10 = 10 ** np.arange(1, 19, dtype=np.int64)


def _n_digits(a: np.ndarray) -> np.ndarray:
    """Number of digits of each non-negative integer (0 has one)."""
    return 1 + np.searchsorted(_POW10, a, side="right")


def _prefix(a: np.ndarray, k: int) -> np.ndarray:
    """First k digits of each non-negative integer ('1269' -> 12 for k=2); shorter numbers stay whole."""
    return a // 10 ** np.maximum(_n_digits(a) - k, 0)


def _token_key(ints: np.ndarray, position: int | None, space: bool = True) -> np.ndarray:
    """GPT-2 token id at `position` of each integer written as text (' 1269' -> ' 12', '69'),
    -1 if it has fewer tokens; position None gives the number of tokens."""
    import tiktoken  # only the token keys need it

    enc = tiktoken.get_encoding("gpt2")
    uniq, inverse = np.unique(ints, return_inverse=True)
    pieces = enc.encode_ordinary_batch([f" {u}" if space else str(u) for u in uniq])
    if position is None:
        values = np.array([len(p) for p in pieces])
    else:
        values = np.array([p[position] if len(p) > position else -1 for p in pieces])
    return values[inverse]


KEY_KINDS = {
    "exact": lambda v: v,                   # the exact value
    "int": lambda v: v // 100,              # integer part
    "tens": lambda v: v // 1000,            # integer part // 10
    "dec1": lambda v: v // 10,              # value at 0.1 resolution
    "cents": lambda v: v % 100,             # both decimal digits
    "d1": lambda v: v // 10 % 10,           # first decimal digit
    "d2": lambda v: v % 10,                 # second decimal digit
    "ilast": lambda v: v // 100 % 10,       # last digit of the integer part
    "i1": lambda v: _prefix(v // 100, 1),   # first 1..4 digits of the integer part
    "i2": lambda v: _prefix(v // 100, 2),
    "i3": lambda v: _prefix(v // 100, 3),
    "i4": lambda v: _prefix(v // 100, 4),
    "lead1": lambda v: _prefix(v, 1),       # first 1..3 significant digits, ignoring the decimal point
    "lead2": lambda v: _prefix(v, 2),
    "lead3": lambda v: _prefix(v, 3),
    "itail2": lambda v: v // 100 % 100,     # last two / three digits of the integer part: GPT-2 splits
    "itail3": lambda v: v // 100 % 1000,    # long integers into pieces like '12' + '69'
    "len": lambda v: _n_digits(v // 100) * 2 + (v % 10 == 0),  # printed length: integer digits, 1 or 2 decimals
    # GPT-2 tokens of the integer part as a text generator writes it after 'column is':
    # ' 1269' -> ' 12' + '69', ' 3233' -> ' 3' + '233', ' 99701' -> ' 9' + '97' + '01'
    "tok1": lambda v: _token_key(v // 100, 0),
    "tok2": lambda v: _token_key(v // 100, 1),
    "tok3": lambda v: _token_key(v // 100, 2),
    "ntok": lambda v: _token_key(v // 100, None),
    "tok1ns": lambda v: _token_key(v // 100, 0, space=False),  # without the leading space: '99701' -> '997' + '01'
    "tok2ns": lambda v: _token_key(v // 100, 1, space=False),
}


def add_digit_keys(train: pd.DataFrame, test: pd.DataFrame, kinds=tuple(KEY_KINDS)):
    """Add integer key columns key_<col>_<kind> for every numeric column (plus n_flags, the number
    of yes/no flags set). Codes are shared by train and test and built from feature values only.
    A key whose grouping repeats an earlier key, or that has a single value, is skipped.
    Returns (train, test, key_cols)."""
    both = pd.concat([train[NUM_COLS + BOOL_COLS], test[NUM_COLS + BOOL_COLS]], ignore_index=True)
    sources = {c: both[c].to_numpy(dtype=np.float64) for c in NUM_COLS}
    sources["n_flags"] = both[BOOL_COLS].sum(axis=1).to_numpy(dtype=np.float64)
    keys, seen = {}, {}
    for col, x in sources.items():
        v = np.rint(x * 100).astype(np.int64)
        assert (v >= 0).all(), f"{col}: digit keys assume non-negative values"
        for kind in kinds:
            codes, uniques = pd.factorize(KEY_KINDS[kind](v))
            sig = (len(uniques), hash(codes.tobytes()))
            if len(uniques) < 2 or (sig in seen and np.array_equal(codes, keys[seen[sig]])):
                continue
            seen[sig] = name = f"key_{col}_{kind}"
            keys[name] = codes.astype(np.int32)
    codes = pd.DataFrame(keys)
    train = pd.concat([train, codes.iloc[:len(train)].set_axis(train.index)], axis=1)
    test = pd.concat([test, codes.iloc[len(train):].set_axis(test.index)], axis=1)
    return train, test, list(keys)


class InFoldKeyEncoder:
    """m-estimate target encoding of integer key columns, fitted on the training fold only.

    Same fold logic as InFoldTargetEncoder: training-fold rows are encoded by inner StratifiedKFold
    cross-fitting, validation and test rows with the whole training fold, and validation labels
    are never seen. Encoding = (frauds + m * prior) / (rows + m): rare values are pulled towards
    the prior, unseen values get the prior. Equals sklearn's TargetEncoder(smooth=m) (tested), but
    uses np.bincount, so ~100 keys encode in seconds. The key columns are replaced by te_<key>
    columns (te_<key>_m<m> for each m when m is a list), so models never see raw key codes.
    """

    def __init__(self, cols, m: float | list[float] = 20.0, inner_splits: int = 5, seed: int = C.SEED):
        self.cols = list(cols)
        self.ms = [float(v) for v in np.atleast_1d(m)]
        self.inner_splits = inner_splits
        self.seed = seed

    def names(self) -> list[str]:
        suffixes = [""] if len(self.ms) == 1 else [f"_m{m:g}" for m in self.ms]
        return [f"te_{c.removeprefix('key_')}{s}" for c in self.cols for s in suffixes]

    def __call__(self, X_tr, y_tr, X_va, X_te):
        y = np.asarray(y_tr, dtype=np.float64)
        inner_cv = StratifiedKFold(self.inner_splits, shuffle=True, random_state=self.seed)
        inner = [idx for _, idx in inner_cv.split(np.zeros(len(y)), y)]
        prior, n_m = y.mean(), len(self.ms)
        enc = [np.empty((len(X), len(self.cols) * n_m), dtype=np.float32) for X in (X_tr, X_va, X_te)]
        for i, col in enumerate(self.cols):
            k_tr, k_va, k_te = (X[col].to_numpy() for X in (X_tr, X_va, X_te))
            size = int(max(k_tr.max(), k_va.max(), k_te.max())) + 1
            frauds = np.bincount(k_tr, weights=y, minlength=size)
            rows = np.bincount(k_tr, minlength=size)
            outside = []  # training-fold statistics without each inner part
            for idx in inner:
                k, yk = k_tr[idx], y[idx]
                outside.append((idx, k, frauds - np.bincount(k, weights=yk, minlength=size),
                                rows - np.bincount(k, minlength=size), (y.sum() - yk.sum()) / (len(y) - len(idx))))
            for j, m in enumerate(self.ms):
                o = i * n_m + j
                full = (frauds + m * prior) / (rows + m)
                enc[1][:, o], enc[2][:, o] = full[k_va], full[k_te]
                for idx, k, f_out, r_out, prior_out in outside:  # each inner part from the other parts
                    enc[0][idx, o] = ((f_out + m * prior_out) / (r_out + m))[k]
        names = self.names()
        return tuple(pd.concat([X.drop(columns=self.cols), pd.DataFrame(E, columns=names, index=X.index)], axis=1)
                     for X, E in zip((X_tr, X_va, X_te), enc))


def chain(*transforms):
    """Run several fold_transforms one after another (each still sees training-fold labels only)."""
    def fold_transform(X_tr, y_tr, X_va, X_te):
        for transform in transforms:
            X_tr, X_va, X_te = transform(X_tr, y_tr, X_va, X_te)
        return X_tr, X_va, X_te
    return fold_transform
