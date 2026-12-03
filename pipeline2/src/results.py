"""Turn the cached out-of-fold predictions into the tables for the write-up.

Every number here is a slice of the same stored prediction arrays, so the
overall / face / no-face columns are guaranteed to come from identical models
rather than from three separate training runs.
"""

import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment import REPS, CLFS, SCHEMES   # noqa: E402
from splits import leakage_gap               # noqa: E402

CHANCE = 1 / 8


def accuracy(preds, truth, mask):
    """Accuracy over tested photos inside a subset. -1 means never tested."""
    sel = mask & (preds >= 0)
    return float((preds[sel] == truth[sel]).mean()) if sel.sum() else np.nan


def table(cache: Path) -> pd.DataFrame:
    df = pd.read_csv(cache / "faces.csv").drop_duplicates("path").reset_index(drop=True)
    classes = np.load(cache / "classes.npy", allow_pickle=True)
    truth = np.searchsorted(classes, df.city.values)

    subsets = {
        "all": np.ones(len(df), bool),
        "face": df.has_face.values,
        "no_face": ~df.has_face.values,
    }

    rows = []
    for rep, clf, scheme in product(REPS, CLFS, SCHEMES):
        path = cache / "preds" / f"{rep}__{clf}__{scheme}.npy"
        if not path.exists():
            continue
        preds = np.load(path)
        rows.append({
            "representation": rep, "classifier": clf, "split": scheme,
            **{name: accuracy(preds, truth, mask) for name, mask in subsets.items()},
            "n_tested": int((preds >= 0).sum()),
        })
    return pd.DataFrame(rows)


def gaps(results: pd.DataFrame) -> pd.DataFrame:
    """Leakage gap from the leaky random split to each honest split."""
    rows = []
    for (rep, clf), grp in results.groupby(["representation", "classifier"]):
        by_split = grp.set_index("split")["all"]
        if "random" not in by_split:
            continue
        row = {"representation": rep, "classifier": clf,
               "acc_random": by_split["random"]}
        for scheme in ["burst", "trip", "time"]:
            if scheme in by_split:
                row[f"acc_{scheme}"] = by_split[scheme]
                row[f"L_{scheme}"] = leakage_gap(by_split["random"],
                                                 by_split[scheme], 8)
        rows.append(row)
    return pd.DataFrame(rows)


def remedy_table(cache: Path) -> pd.DataFrame:
    """Summary table for the balanced + regularised remedy models (PCA, MobileNet, CLIP, SigLIP)."""
    df = pd.read_csv(cache / "faces.csv").drop_duplicates("path").reset_index(drop=True)
    classes = np.load(cache / "classes.npy", allow_pickle=True)
    truth = np.searchsorted(classes, df.city.values)
    pred_dir = cache / "remedy" / "preds"

    subsets = {
        "all": np.ones(len(df), bool),
        "face": df.has_face.values,
        "no_face": ~df.has_face.values,
    }
    rows = []
    for rep in ["pca", "mobilenet", "clip", "siglip", "joint"]:
        for clf in ["logistic", "svm", "xgboost", "map_prior"]:
            for scheme in SCHEMES:
                path = pred_dir / f"{rep}__{clf}__{scheme}.npy"
                if not path.exists():
                    continue
                preds = np.load(path)
                rows.append({
                    "representation": rep, "classifier": clf, "split": scheme,
                    **{name: accuracy(preds, truth, mask) for name, mask in subsets.items()},
                    "n_tested": int((preds >= 0).sum()),
                })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    cache = Path(__file__).resolve().parent.parent / "data_private" / "cache"
    res = table(cache)
    res.to_csv(cache / "results.csv", index=False)

    pd.set_option("display.width", 130)
    print(f"chance = {CHANCE:.3f}\n")
    print("=== accuracy by representation / classifier / split ===")
    print(res.round(3).to_string(index=False))
    print("\n=== leakage gap L (0 = honest, 1 = all skill was shortcut) ===")
    print(gaps(res).round(3).to_string(index=False))
