"""Does tuning rescue the honest accuracy?

There is no validation layer in this pipeline: hyperparameters were fixed in
advance and never searched. That is defensible only because no model selection
was performed against the reported scores -- but it leaves one objection open,
namely that the models were never given a fair shot.

This closes it empirically. Sweep the SVM's C over four orders of magnitude on
BOTH the leaky and the honest split. If tuning mainly moves the leaky number,
then tuning raises the leakage gap rather than the conclusion.

Scored with the same out-of-fold procedure as the main experiment, so the
numbers are directly comparable.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from splits import folds, leakage_gap  # noqa: E402

C_GRID = [0.1, 1.0, 10.0, 100.0]
REPS = ["clip", "mobilenet"]
SCHEMES = ["random", "trip"]


def score(X, y, df, scheme, C):
    preds = np.full(len(df), -1, dtype=int)
    for train_idx, test_idx in folds(df, scheme):
        model = Pipeline([("scale", StandardScaler()),
                          ("clf", SVC(kernel="rbf", C=C, gamma="scale"))])
        model.fit(X[train_idx], y[train_idx])
        preds[test_idx] = model.predict(X[test_idx])
    tested = preds >= 0
    return float((preds[tested] == y[tested]).mean())


if __name__ == "__main__":
    here = Path(__file__).resolve().parent.parent
    cache = here / "data_private" / "cache"
    deadline = float(sys.argv[1]) if len(sys.argv) > 1 else None
    out_csv = cache / "sweep.csv"

    df = pd.read_csv(cache / "faces.csv", parse_dates=["taken"]).drop_duplicates("path")
    df = df.reset_index(drop=True)
    y = LabelEncoder().fit_transform(df.city)
    data = {"clip": np.load(cache / "clip.npy"),
            "mobilenet": np.load(cache / "mobilenet.npy")}

    done = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()
    rows = done.to_dict("records")
    started = time.time()

    for rep in REPS:
        for scheme in SCHEMES:
            for C in C_GRID:
                if len(done) and ((done.rep == rep) & (done.scheme == scheme)
                                  & (done.C == C)).any():
                    continue
                acc = score(data[rep], y, df, scheme, C)
                rows.append({"rep": rep, "scheme": scheme, "C": C, "acc": acc})
                pd.DataFrame(rows).to_csv(out_csv, index=False)
                print(f"  {rep:9s} {scheme:6s} C={C:<6} acc={acc:.3f}", flush=True)
                if deadline and time.time() - started > deadline:
                    print("  deadline reached, rerun to resume", flush=True)
                    sys.exit(0)

    sweep = pd.DataFrame(rows)
    print("\n=== best C per representation ===")
    for rep in REPS:
        s = sweep[sweep.rep == rep].pivot(index="C", columns="scheme", values="acc")
        best_honest_C = s["trip"].idxmax()
        best_leaky_C = s["random"].idxmax()
        print(f"\n{rep}")
        print(s.round(3).to_string())
        print(f"  best on trip:   C={best_honest_C}  acc={s['trip'].max():.3f}")
        print(f"  best on random: C={best_leaky_C}  acc={s['random'].max():.3f}")
        print(f"  L at best-random C: "
              f"{leakage_gap(s.loc[best_leaky_C,'random'], s.loc[best_leaky_C,'trip'], 8):.2f}")
