"""Display helpers for the write-up.

Every number in the notebook is read back from a cached CSV rather than
recomputed, so a cell can never quietly disagree with the pipeline that
produced it. Each function returns a DataFrame or shows a figure; the prose
around it in the notebook does the interpreting.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import Image, display

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data_private" / "cache"
REMEDY = CACHE / "remedy"
FIGS = ROOT / "figures"
CHANCE = 1 / 8
SPLITS = ["random", "burst", "trip", "time"]


def show(*names, width=None):
    """Display one or more figures from figures/ by filename."""
    for name in names:
        display(Image(filename=str(FIGS / name), width=width))


def photos() -> pd.DataFrame:
    return pd.read_csv(CACHE / "faces.csv").drop_duplicates("path").reset_index(drop=True)


def leakage_gap(leaky, honest, k=8):
    head = leaky - 1 / k
    return np.where(head > 0, (leaky - honest) / head, np.nan)


# ----------------------------------------------------------------- section 3 --
def per_city_summary() -> pd.DataFrame:
    """One row per city: how many photos, how many independent visits, how
    many bursts, and how often a human face is in frame."""
    df = photos()
    out = (df.groupby("city")
             .agg(photos=("path", "size"),
                  trips=("trip_id", "nunique"),
                  bursts=("burst_id", "nunique"),
                  pct_face=("has_face", lambda s: round(100 * s.mean(), 1)),
                  pct_portrait=("is_portrait", lambda s: round(100 * s.mean(), 1))))
    # The sizes of each city's individual visits -- the number that ambushes
    # the baseline models later.
    out["trip_photo_counts"] = (df.groupby(["city", "trip_id"]).size()
                                  .groupby("city")
                                  .apply(lambda s: sorted(s, reverse=True)))
    return out


# ----------------------------------------------------------------- section 5 --
def split_diagnostics() -> pd.DataFrame:
    """What each split actually puts in train vs test."""
    d = pd.read_csv(REMEDY / "split_diagnostics.csv").set_index("scheme")
    return d.round(2)


def gap_table(source="baseline") -> pd.DataFrame:
    """Accuracy per split plus the leakage gap, for one results grid.

    source="baseline" is the untuned grid (StandardScaler, C=1, unbalanced);
    source="remedy" is the fixed grid (L2-normalised, balanced, regularised).
    """
    path = CACHE / "results.csv" if source == "baseline" else REMEDY / "results.csv"
    res = pd.read_csv(path)
    wide = res.pivot_table(index=["representation", "classifier"],
                           columns="split", values="all")
    wide = wide.reindex(columns=[s for s in SPLITS if s in wide.columns])
    wide["L_trip"] = leakage_gap(wide["random"], wide["trip"])
    return wide.sort_values("trip", ascending=False).round(3)


def face_table(representation="mobilenet", source="baseline") -> pd.DataFrame:
    """Face vs no-face accuracy for one representation, per split.

    The detector never touches training -- these are the same predictions as
    the table above, sliced two ways.
    """
    path = CACHE / "results.csv" if source == "baseline" else REMEDY / "results.csv"
    res = pd.read_csv(path)
    sub = res[res.representation == representation]
    out = sub.pivot_table(index="classifier", columns="split",
                          values=["face", "no_face"])
    out = out.reorder_levels([1, 0], axis=1).sort_index(axis=1)
    keep = [s for s in ["random", "trip"] if s in out.columns.get_level_values(0)]
    out = out[keep].round(3)
    # Positive = faces helped, negative = faces hurt.
    for s in keep:
        out[(s, "face_advantage")] = (out[(s, "face")] - out[(s, "no_face")]).round(3)
    return out.sort_index(axis=1)


# ----------------------------------------------------------------- section 6 --
def correction_ablation() -> pd.DataFrame:
    """The six-step fix: StandardScaler -> L2 norm, +class balancing, +ridge."""
    return pd.read_csv(REMEDY / "correction_ablation.csv").set_index("setup").round(3)


def reg_sweep_table(representation="mobilenet") -> pd.DataFrame:
    """Ridge penalty C against accuracy, on a leaky split and an honest one.

    The point of the table is that the two columns move in opposite
    directions, so tuning C on a random split picks the worst C for real use.
    """
    s = pd.read_csv(REMEDY / "reg_sweep.csv")
    s = s[s.representation == representation]
    return s.pivot_table(index="C", columns="scheme", values="test_acc").round(3)


# ----------------------------------------------------------------- section 8 --
def map_sweep() -> pd.DataFrame:
    """How the MAP prior strength lambda trades zero-shot against trained."""
    frames = []
    for f, name in [("clip_map_sweep.csv", "CLIP"), ("siglip_map_sweep.csv", "SigLIP")]:
        p = REMEDY / f
        if p.exists():
            frames.append(pd.read_csv(p))
    s = pd.concat(frames)
    return s.pivot_table(index="lam", columns=["backbone", "scheme"],
                         values="all").round(3)


def noface_ablation() -> pd.DataFrame:
    """Does deleting selfies from TRAINING help? (Short answer: no.)"""
    return (pd.read_csv(REMEDY / "noface_ablation.csv")
              .set_index(["representation", "train_subset"]).round(3))


def per_city_recovery() -> pd.DataFrame:
    """Per-city accuracy from raw zero-shot through to the joint MAP model."""
    d = pd.read_csv(REMEDY / "per_city_remedy.csv").set_index("city")
    out = d.round(3)
    out["x_above_chance"] = (d.iloc[:, -1] / CHANCE).round(1)
    return out


def placeness_coverage() -> pd.DataFrame:
    """Accuracy as the model is allowed to abstain on low place-ness photos."""
    d = pd.read_csv(REMEDY / "placeness_coverage.csv")
    return (d.pivot_table(index=["coverage", "n_photos"], columns="model",
                          values="accuracy")
             .sort_index(ascending=False).round(3))
