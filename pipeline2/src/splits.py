"""Four ways to divide the data, from leaky to honest.

Pipeline 1 taught this the hard way: a random 5-fold split made clock and
calendar features look excellent (6.69 bpm) when they were worthless on an
unseen day (8.59 bpm), because neighbouring windows were near-duplicates. The
same hazard lives in a photo archive, in two layers.

    random    - no grouping. Near-identical burst frames land on both sides.
    burst     - a burst is never split. Removes the near-duplicate shortcut,
                but the same trip still appears in train and test.
    trip      - a whole visit is held out. Predicting a city from a stay the
                model has never seen.
    time      - train on the past, test on the future. Hardest, because each
                rotation city occupies one disjoint block of the archive.

Each rung removes one more shortcut, so accuracy should fall monotonically. How
FAR it falls is the actual result -- that is what `leakage_gap` measures.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedGroupKFold

N_FOLDS = 5


def folds(df: pd.DataFrame, scheme: str, n_folds: int = N_FOLDS):
    """Yield (train_idx, test_idx) positional arrays for the chosen scheme."""
    if scheme == "random":
        yield from KFold(n_folds, shuffle=True, random_state=156).split(df)

    elif scheme in ("burst", "trip"):
        # Stratified, not plain GroupKFold: with only 33 trips a plain group
        # split can put every trip of a city in the test fold, so the model is
        # asked about a city it never saw. That is an artefact of the split,
        # not a finding, and it drags accuracy below chance for the wrong
        # reason. Stratifying keeps each city present in training while still
        # never splitting a group across the two sides.
        groups = df["burst_id" if scheme == "burst" else "trip_id"]
        yield from StratifiedGroupKFold(
            n_folds, shuffle=True, random_state=156
        ).split(df, df["city"], groups=groups)

    elif scheme == "time":
        # Expanding window: each fold trains on everything before a cut and
        # tests on the slice after it. No shuffling, no peeking forward.
        # Note: cutting purely by index can bisect a multi-month trip across
        # train/test, which re-introduces within-trip leakage. See `split_diagnostics`.
        order = np.argsort(df["taken"].values)
        cuts = np.linspace(len(df) / (n_folds + 1), len(df), n_folds + 1).astype(int)
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            yield order[:lo], order[lo:hi]

    else:
        raise ValueError(f"unknown scheme: {scheme}")


def split_diagnostics(df: pd.DataFrame, scheme: str, n_folds: int = N_FOLDS) -> dict:
    """Measure leakage and class-imbalance properties of a split scheme.

    Returns test-photo rates of burst leakage, trip leakage, unseen cities
    (test photos whose true city has 0 training examples in that fold), and
    the worst train-fold max/min class count ratio across folds.
    """
    n_test = 0
    burst_leaked = 0
    trip_leaked = 0
    unseen_city = 0
    worst_imbalance = 1.0

    for tr, te in folds(df, scheme, n_folds=n_folds):
        tr_bursts = set(df["burst_id"].iloc[tr])
        tr_trips = set(df["trip_id"].iloc[tr])
        tr_cities = set(df["city"].iloc[tr])

        n_test += len(te)
        burst_leaked += int(df["burst_id"].iloc[te].isin(tr_bursts).sum())
        trip_leaked += int(df["trip_id"].iloc[te].isin(tr_trips).sum())
        unseen_city += int((~df["city"].iloc[te].isin(tr_cities)).sum())

        counts = df["city"].iloc[tr].value_counts()
        if len(counts) > 0 and counts.min() > 0:
            worst_imbalance = max(worst_imbalance, float(counts.max() / counts.min()))

    return {
        "scheme": scheme,
        "n_tested": n_test,
        "pct_burst_overlap": 100.0 * burst_leaked / max(n_test, 1),
        "pct_trip_overlap": 100.0 * trip_leaked / max(n_test, 1),
        "pct_unseen_city": 100.0 * unseen_city / max(n_test, 1),
        "max_train_imbalance": worst_imbalance,
    }


def leakage_gap(acc_leaky: float, acc_honest: float, n_classes: int) -> float:
    """How much of a model's skill was an artefact of the split?

        L = (acc_leaky - acc_honest) / (acc_leaky - chance)

    Normalising by headroom above chance makes the number comparable across
    models of different strength: a weak model losing 5 points off a 20% score
    is in far more trouble than a strong one losing 5 off 90%.

    L = 0  the honest split costs nothing; the model learned the place.
    L = 1  every point above chance came from the shortcut.
    """
    chance = 1.0 / n_classes
    headroom = acc_leaky - chance
    if headroom <= 0:
        return float("nan")
    return (acc_leaky - acc_honest) / headroom
