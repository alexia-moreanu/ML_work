"""Every (representation x classifier x split) combination, cached.

For each combination we store one out-of-fold prediction per photo. Every
number in the write-up -- overall, face-only, no-face -- is then a slice of
that same array, so the subsets are guaranteed to come from identical models.

PCA is fitted INSIDE each fold. Fitting it on all the data first would let the
basis see the test photos, which is the very leakage this pipeline is about.
Classifier choices follow the course: logistic regression (Session 2), an RBF
kernel SVM (Session 13), and XGBoost (Session 14, Chen & Guestrin 2016).
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


class ClampedPCA(PCA):
    """PCA that never asks for more components than the fold can supply.

    At the small end of a learning curve a training fold can hold fewer rows
    than the requested component count, which plain PCA rejects. Clamping keeps
    the curve defined all the way down; at full fold sizes (~3,000 rows) the
    clamp never engages, so the main experiment is unaffected.
    """

    def _clamp(self, X):
        self.n_components = min(self.n_components, *X.shape)

    def fit(self, X, y=None):
        self._clamp(X)
        return super().fit(X, y)

    def fit_transform(self, X, y=None):
        # Pipeline calls fit_transform on intermediate steps, not fit, so the
        # clamp has to live on both paths.
        self._clamp(X)
        return super().fit_transform(X, y)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.base import BaseEstimator, ClassifierMixin
from xgboost import XGBClassifier


class XGBSafe(BaseEstimator, ClassifierMixin):
    """XGBoost demands labels 0..k-1 in every training set.

    A grouped fold can still leave a city out, so we re-index whichever
    classes are actually present and map the predictions back afterwards.
    """

    def __init__(self, n_estimators=200, max_depth=4, learning_rate=0.15,
                 colsample_bytree=0.3, random_state=156, n_jobs=4):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.colsample_bytree = colsample_bytree
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        lookup = {c: i for i, c in enumerate(self.classes_)}
        self.model_ = XGBClassifier(
            n_estimators=self.n_estimators, max_depth=self.max_depth,
            learning_rate=self.learning_rate, tree_method="hist",
            colsample_bytree=self.colsample_bytree,
            n_jobs=self.n_jobs, random_state=self.random_state, verbosity=0)
        self.model_.fit(X, np.array([lookup[v] for v in y]))
        return self

    def predict(self, X):
        return self.classes_[self.model_.predict(X)]

sys.path.insert(0, str(Path(__file__).resolve().parent))
from splits import folds  # noqa: E402

N_PCA = 150
SEED = 156
SCHEMES = ["random", "burst", "trip", "time"]
REPS = ["pca", "mobilenet", "clip"]
CLFS = ["logistic", "svm", "xgboost"]


def make_model(rep: str, clf: str):
    """A full pipeline. Anything fitted on data lives inside it, so the
    cross-validation loop can never leak a fitted object across folds."""
    steps = []
    if rep == "pca":
        steps.append(("pca", ClampedPCA(n_components=N_PCA, random_state=SEED)))
    steps.append(("scale", StandardScaler()))

    if clf == "logistic":
        steps.append(("clf", LogisticRegression(max_iter=3000, n_jobs=-1)))
    elif clf == "svm":
        steps.append(("clf", SVC(kernel="rbf", C=10.0, gamma="scale")))
    elif clf == "xgboost":
        steps.append(("clf", XGBSafe(random_state=SEED)))
    return Pipeline(steps)


def out_of_fold(X, y_enc, df, rep, clf, scheme, fold_dir, deadline=None):
    """Predict every photo from a model that never saw it. -1 = never tested.

    Each fold is written to disk as soon as it finishes. A single MobileNet +
    XGBoost fold takes the best part of a minute, so a run that is interrupted
    must not throw away the folds it already paid for.
    """
    preds = np.full(len(df), -1, dtype=int)
    done = True
    for k, (train_idx, test_idx) in enumerate(folds(df, scheme)):
        part = fold_dir / f"{rep}__{clf}__{scheme}__f{k}.npz"
        if part.exists():
            saved = np.load(part)
            preds[saved["test_idx"]] = saved["preds"]
            continue
        if deadline and time.time() > deadline:
            done = False
            break
        model = make_model(rep, clf)
        model.fit(X[train_idx], y_enc[train_idx])
        fold_preds = model.predict(X[test_idx])
        np.savez(part, test_idx=test_idx, preds=fold_preds)
        preds[test_idx] = fold_preds
        print(f"    fold {k} done", flush=True)
    return preds, done


if __name__ == "__main__":
    here = Path(__file__).resolve().parent.parent
    cache = here / "data_private" / "cache"
    pred_dir = cache / "preds"
    fold_dir = cache / "preds_folds"
    pred_dir.mkdir(parents=True, exist_ok=True)
    fold_dir.mkdir(parents=True, exist_ok=True)
    deadline = float(sys.argv[1]) if len(sys.argv) > 1 else None

    df = pd.read_csv(cache / "faces.csv", parse_dates=["taken"]).drop_duplicates("path")
    df = df.reset_index(drop=True)
    encoder = LabelEncoder().fit(df.city)
    y_enc = encoder.transform(df.city)
    np.save(cache / "classes.npy", encoder.classes_)

    data = {"pca": np.load(cache / "pixels64.npy"),
            "mobilenet": np.load(cache / "mobilenet.npy"),
            # CLIP embeddings are already L2-normalised by clip_zeroshot.py.
            # Used here as *features for a trained probe*, which is a different
            # question from the zero-shot result: zero-shot asks what CLIP
            # already knows, the probe asks whether its representation is a
            # better basis for learning this task than ImageNet features are.
            "clip": np.load(cache / "clip.npy")}

    started = time.time()
    for rep in REPS:
        for clf in CLFS:
            for scheme in SCHEMES:
                out = pred_dir / f"{rep}__{clf}__{scheme}.npy"
                if out.exists() and "--force" not in sys.argv:
                    continue
                t0 = time.time()
                preds, done = out_of_fold(data[rep], y_enc, df, rep, clf,
                                          scheme, fold_dir,
                                          deadline=started + deadline if deadline else None)
                if not done:
                    print("  deadline reached mid-combination, rerun to resume", flush=True)
                    sys.exit(0)
                np.save(out, preds)
                tested = preds >= 0
                acc = (preds[tested] == y_enc[tested]).mean()
                print(f"  {rep:9s} {clf:8s} {scheme:7s} acc={acc:.3f} "
                      f"({time.time()-t0:.0f}s)", flush=True)
                if deadline and time.time() - started > deadline:
                    print("  deadline reached, rerun to resume", flush=True)
                    sys.exit(0)
    print("\nall combinations complete")
