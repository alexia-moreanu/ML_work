"""How performance changes as training data is added, across representations.

Seeding is deterministic PER POINT (representation, scheme, fold, frac), never
once per run -- so an interrupted and resumed job draws the exact same
subsamples as a fresh run.
"""

import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, Normalizer, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from splits import folds  # noqa: E402

FRACTIONS = [0.05, 0.1, 0.25, 0.5, 0.75, 1.0]
MAX_FOLDS = 3          # three folds is enough for a curve and keeps it cheap
SEED = 156


def point_seed(rep: str, scheme: str, fold: int, frac: float) -> int:
    """Deterministic 32-bit seed per (rep, scheme, fold, frac) point."""
    key = f"{SEED}:{rep}:{scheme}:{fold}:{frac:.4f}".encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=4).digest(), "little")


def _make_pipe(mode: str):
    if mode == "mobilenet_baseline":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    return make_pipeline(Normalizer(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000))


def curve(X, y, df, rep_label: str, scheme: str, out_csv: Path, deadline_s=None):
    done = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()
    if len(done) and "rep" not in done.columns:
        done["rep"] = "mobilenet_baseline"
    rows = done.to_dict("records")
    started = time.time()

    for k, (train_idx, test_idx) in enumerate(folds(df, scheme)):
        if k >= MAX_FOLDS:
            break
        for frac in FRACTIONS:
            if len(done) and ((done.rep == rep_label) & (done.scheme == scheme)
                              & (done.fold == k) & (done.frac == frac)).any():
                continue
            rng = np.random.default_rng(point_seed(rep_label, scheme, k, frac))
            n = max(int(len(train_idx) * frac), 50)
            sub = rng.choice(train_idx, size=n, replace=False)
            model = _make_pipe(rep_label)
            model.fit(X[sub], y[sub])
            rows.append({
                "rep": rep_label, "scheme": scheme, "fold": k, "frac": frac, "n_train": n,
                "train_acc": float((model.predict(X[sub]) == y[sub]).mean()),
                "test_acc": float((model.predict(X[test_idx]) == y[test_idx]).mean()),
            })
            pd.DataFrame(rows).to_csv(out_csv, index=False)
            print(f"  {rep_label:18s} {scheme:6s} fold{k} n={n:4d} "
                  f"train={rows[-1]['train_acc']:.3f} test={rows[-1]['test_acc']:.3f}",
                  flush=True)
            if deadline_s and time.time() - started > deadline_s:
                print("  deadline reached, rerun to resume", flush=True)
                return None
    return pd.DataFrame(rows)


if __name__ == "__main__":
    here = Path(__file__).resolve().parent.parent
    cache = here / "data_private" / "cache"
    deadline = float(sys.argv[1]) if len(sys.argv) > 1 else None

    df = pd.read_csv(cache / "faces.csv", parse_dates=["taken"]).drop_duplicates("path")
    df = df.reset_index(drop=True)
    y = LabelEncoder().fit_transform(df.city)

    out = cache / "remedy" / "learning_curves_multi.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    if "--force" in sys.argv and out.exists():
        out.unlink()

    reps = [
        ("mobilenet_baseline", np.load(cache / "mobilenet.npy")),
        ("mobilenet_remedy",   np.load(cache / "mobilenet.npy")),
        ("clip_remedy",        np.load(cache / "clip.npy")),
    ]
    for rep_label, X in reps:
        for scheme in ["random", "trip"]:
            if curve(X, y, df, rep_label, scheme, out, deadline) is None:
                sys.exit(0)
    print("\nlearning curves complete")
