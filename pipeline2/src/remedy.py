"""Remedy stage: diagnose fold imbalance, regularise in-class models, and add CLIP probes.

The baseline grid in `experiment.py` deliberately stays untouched as the
"diagnosis" (untuned hyperparameters, no class balancing, PCA + MobileNetV2).
This module tests the targeted remedies:

1. Split diagnostics: quantify burst overlap, trip overlap, unseen cities,
   and worst-case train-fold class imbalance across all four split schemes.
2. Balanced + regularised probes across ALL THREE representations
   (PCA, MobileNetV2, CLIP) x 3 in-class classifiers (logistic, RBF SVM,
   XGBoost) x 4 splits:
   - L2 normalisation (`Normalizer`) for neural embeddings (preserves cosine
     geometry instead of inflating low-variance noise channels).
   - `class_weight="balanced"` (or balanced sample weights for XGBoost) to
     counteract the 16:1 fold imbalance when a 2-trip city's main stay is
     held out.
   - Strong regularisation tuned for ~33 effective groups (Session 15).
3. Regularisation sweep (Session 15): Ridge/L2 strength C vs accuracy on
   random vs trip splits for MobileNetV2 and CLIP.
4. No-face training ablation: does dropping selfies/portraits from the
   *training* set improve honest accuracy on scenery?
"""

import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, Normalizer, StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from splits import folds, leakage_gap, split_diagnostics  # noqa: E402

N_PCA = 150
SEED = 156
SCHEMES = ["random", "burst", "trip", "time"]
REPS = ["pca", "mobilenet", "clip"]
CLFS = ["logistic", "svm", "xgboost"]
REG_CS = [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 20.0]


class XGBBalanced(BaseEstimator, ClassifierMixin):
    """Shallow, strongly regularised, class-balanced XGBoost safe for missing fold classes."""

    def __init__(self, n_estimators=150, max_depth=2, learning_rate=0.05,
                 subsample=0.7, colsample_bytree=0.3, reg_lambda=10.0,
                 random_state=SEED, n_jobs=4):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        lookup = {c: i for i, c in enumerate(self.classes_)}
        y_idx = np.array([lookup[v] for v in y])
        sw = compute_sample_weight("balanced", y_idx)
        self.model_ = XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            reg_lambda=self.reg_lambda,
            tree_method="hist",
            n_jobs=self.n_jobs,
            random_state=self.random_state,
            verbosity=0,
        )
        self.model_.fit(X, y_idx, sample_weight=sw)
        return self

    def predict(self, X):
        return self.classes_[self.model_.predict(X)]


def make_remedy_model(rep: str, clf: str):
    """Regularised, class-balanced pipeline fitted strictly inside each fold."""
    steps = []
    if rep == "pca":
        steps.append(("pca", PCA(n_components=N_PCA, random_state=SEED)))
        steps.append(("scale", StandardScaler()))
    else:
        steps.append(("norm", Normalizer(norm="l2")))

    if clf == "logistic":
        steps.append(("clf", LogisticRegression(
            C=0.1, class_weight="balanced", max_iter=2000)))
    elif clf == "svm":
        steps.append(("clf", SVC(
            kernel="rbf", C=1.0, gamma="scale", class_weight="balanced")))
    elif clf == "xgboost":
        steps.append(("clf", XGBBalanced(random_state=SEED)))
    else:
        raise ValueError(f"unknown classifier: {clf}")
    return Pipeline(steps)


def run_grid(data: dict, y_enc: np.ndarray, df: pd.DataFrame, out_dir: Path, force=False):
    pred_dir = out_dir / "preds"
    pred_dir.mkdir(parents=True, exist_ok=True)

    for rep in REPS:
        X = data[rep]
        for clf in CLFS:
            for scheme in SCHEMES:
                out = pred_dir / f"{rep}__{clf}__{scheme}.npy"
                if out.exists() and not force:
                    continue
                t0 = time.time()
                preds = np.full(len(df), -1, dtype=int)
                for tr, te in folds(df, scheme):
                    model = make_remedy_model(rep, clf)
                    model.fit(X[tr], y_enc[tr])
                    preds[te] = model.predict(X[te])
                np.save(out, preds)
                tested = preds >= 0
                acc = (preds[tested] == y_enc[tested]).mean()
                print(f"  [remedy] {rep:9s} {clf:8s} {scheme:7s} acc={acc:.3f} "
                      f"({time.time()-t0:.1f}s)", flush=True)


def run_reg_sweep(data: dict, y_enc: np.ndarray, df: pd.DataFrame, out_csv: Path, force=False):
    if out_csv.exists() and not force:
        return pd.read_csv(out_csv)
    rows = []
    for rep in ["mobilenet", "clip"]:
        X = data[rep]
        for scheme in ["random", "trip"]:
            split_list = list(folds(df, scheme))
            for C in REG_CS:
                preds = np.full(len(df), -1, dtype=int)
                tr_accs = []
                for tr, te in split_list:
                    m = Pipeline([
                        ("norm", Normalizer(norm="l2")),
                        ("clf", LogisticRegression(C=C, class_weight="balanced", max_iter=2000)),
                    ])
                    m.fit(X[tr], y_enc[tr])
                    tr_accs.append(float((m.predict(X[tr]) == y_enc[tr]).mean()))
                    preds[te] = m.predict(X[te])
                tested = preds >= 0
                rows.append({
                    "representation": rep,
                    "scheme": scheme,
                    "C": C,
                    "train_acc": float(np.mean(tr_accs)),
                    "test_acc": float((preds[tested] == y_enc[tested]).mean()),
                    "no_face_acc": float((preds[tested & (~df.has_face.values)]
                                          == y_enc[tested & (~df.has_face.values)]).mean()),
                })
                print(f"  [sweep] {rep:9s} {scheme:6s} C={C:<6} "
                      f"train={rows[-1]['train_acc']:.3f} test={rows[-1]['test_acc']:.3f}",
                      flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(out_csv, index=False)
    return res


def run_correction_ablation(data: dict, y_enc: np.ndarray, df: pd.DataFrame,
                            out_csv: Path, force=False):
    """Isolate the three baseline mistakes: StandardScaler vs L2, imbalance, and C."""
    if out_csv.exists() and not force:
        return pd.read_csv(out_csv)
    configs = [
        ("StandardScaler + LR (C=1, unbalanced)",
         lambda: Pipeline([("s", StandardScaler()), ("c", LogisticRegression(C=1.0, max_iter=2000))])),
        ("StandardScaler + LR (C=1, balanced)",
         lambda: Pipeline([("s", StandardScaler()), ("c", LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))])),
        ("L2 norm + LR (C=1, unbalanced)",
         lambda: Pipeline([("s", Normalizer()), ("c", LogisticRegression(C=1.0, max_iter=2000))])),
        ("L2 norm + LR (C=1, balanced)",
         lambda: Pipeline([("s", Normalizer()), ("c", LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))])),
        ("L2 norm + LR (C=0.1, balanced)",
         lambda: Pipeline([("s", Normalizer()), ("c", LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000))])),
        ("L2 norm + LR (C=0.01, balanced)",
         lambda: Pipeline([("s", Normalizer()), ("c", LogisticRegression(C=0.01, class_weight="balanced", max_iter=2000))])),
    ]
    rand_folds = list(folds(df, "random"))
    trip_folds = list(folds(df, "trip"))
    rows = []
    for label, mk in configs:
        row = {"setup": label}
        for rep in ["mobilenet", "clip"]:
            X = data[rep]
            pr_r, pr_t = np.full(len(df), -1), np.full(len(df), -1)
            for tr, te in rand_folds:
                pr_r[te] = mk().fit(X[tr], y_enc[tr]).predict(X[te])
            for tr, te in trip_folds:
                pr_t[te] = mk().fit(X[tr], y_enc[tr]).predict(X[te])
            ar, at = float((pr_r == y_enc).mean()), float((pr_t == y_enc).mean())
            row[f"{rep}_random"] = ar
            row[f"{rep}_trip"] = at
            row[f"{rep}_L"] = leakage_gap(ar, at, 8)
        rows.append(row)
        print(f"  [ablation] {label:38s} MN trip={row['mobilenet_trip']:.3f} CLIP trip={row['clip_trip']:.3f}",
              flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(out_csv, index=False)
    return res


def run_noface_ablation(data: dict, y_enc: np.ndarray, df: pd.DataFrame, out_csv: Path, force=False):
    """Compare training on all photos vs non-portraits vs no-face photos on the trip split."""
    if out_csv.exists() and not force:
        return pd.read_csv(out_csv)
    masks = {
        "all_photos": np.ones(len(df), dtype=bool),
        "no_portraits": ~df.is_portrait.values,
        "no_face_only": ~df.has_face.values,
    }
    no_face_eval = ~df.has_face.values
    face_eval = df.has_face.values
    split_list = list(folds(df, "trip"))
    rows = []
    for rep in ["mobilenet", "clip"]:
        X = data[rep]
        for train_filter, mask in masks.items():
            preds = np.full(len(df), -1, dtype=int)
            for tr, te in split_list:
                tr_sub = tr[mask[tr]]
                m = Pipeline([
                    ("norm", Normalizer(norm="l2")),
                    ("clf", LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000)),
                ])
                m.fit(X[tr_sub], y_enc[tr_sub])
                preds[te] = m.predict(X[te])
            rows.append({
                "representation": rep,
                "train_subset": train_filter,
                "n_train_total": int(mask.sum()),
                "eval_all": float((preds == y_enc).mean()),
                "eval_face": float((preds[face_eval] == y_enc[face_eval]).mean()),
                "eval_no_face": float((preds[no_face_eval] == y_enc[no_face_eval]).mean()),
            })
            print(f"  [noface] {rep:9s} train={train_filter:13s} "
                  f"all={rows[-1]['eval_all']:.3f} no_face={rows[-1]['eval_no_face']:.3f}",
                  flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(out_csv, index=False)
    return res


def summarise_remedy(cache: Path) -> pd.DataFrame:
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
    for rep, clf, scheme in product(REPS, CLFS, SCHEMES):
        path = pred_dir / f"{rep}__{clf}__{scheme}.npy"
        if not path.exists():
            continue
        preds = np.load(path)
        row = {"representation": rep, "classifier": clf, "split": scheme,
               "n_tested": int((preds >= 0).sum())}
        for name, mask in subsets.items():
            sel = mask & (preds >= 0)
            row[name] = float((preds[sel] == truth[sel]).mean()) if sel.sum() else np.nan
        rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(cache / "remedy" / "results.csv", index=False)
    return res


if __name__ == "__main__":
    here = Path(__file__).resolve().parent.parent
    cache = here / "data_private" / "cache"
    out_dir = cache / "remedy"
    out_dir.mkdir(parents=True, exist_ok=True)
    force = "--force" in sys.argv

    df = pd.read_csv(cache / "faces.csv", parse_dates=["taken"]).drop_duplicates("path")
    df = df.reset_index(drop=True)
    encoder = LabelEncoder().fit(df.city)
    y_enc = encoder.transform(df.city)

    # 1. Split diagnostics
    diag = pd.DataFrame([split_diagnostics(df, s) for s in SCHEMES])
    diag.to_csv(out_dir / "split_diagnostics.csv", index=False)
    print("=== Split diagnostics ===")
    print(diag.round(2).to_string(index=False))

    data = {
        "pca": np.load(cache / "pixels64.npy"),
        "mobilenet": np.load(cache / "mobilenet.npy"),
        "clip": np.load(cache / "clip.npy"),
    }

    # 2. Balanced + regularised grid across all 3 representations
    print("\n=== Remedy grid (balanced + regularised) ===")
    run_grid(data, y_enc, df, out_dir, force=force)
    res = summarise_remedy(cache)
    print("\n=== Remedy summary ===")
    print(res.pivot_table(index=["representation", "classifier"],
                          columns="split", values="all")[SCHEMES].round(3))

    # 3. Regularisation sweep
    print("\n=== Regularisation sweep (Session 15) ===")
    run_reg_sweep(data, y_enc, df, out_dir / "reg_sweep.csv", force=force)

    # 4. Step-by-step correction ablation (StandardScaler vs L2, balance, C)
    print("\n=== Step-by-step correction ablation ===")
    run_correction_ablation(data, y_enc, df, out_dir / "correction_ablation.csv", force=force)

    # 5. No-face training ablation
    print("\n=== No-face training ablation ===")
    run_noface_ablation(data, y_enc, df, out_dir / "noface_ablation.csv", force=force)
    print("\nremedy stage complete")
