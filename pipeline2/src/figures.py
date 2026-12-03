"""Every figure in the write-up.

Colour follows a three-slot categorical palette checked for colour-vision
deficiency separation (worst all-pairs CVD dE 12.6, normal-vision dE 23.0), with
one sequential blue ramp for the confusion matrices. Categorical slots are
assigned in fixed order and never cycled; nothing relies on colour alone, so
every series is also direct-labelled or named in an accompanying table.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

SERIES = ["#257de0", "#f47230", "#00b894", "#6c5ce7"]     # blue, orange, aqua, violet
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#257de0"])
CHANCE = 1 / 8
SPLIT_ORDER = ["random", "burst", "trip", "time"]
SPLIT_LABEL = {"random": "random", "burst": "burst-grouped",
               "trip": "trip-grouped", "time": "chronological"}

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 130, "savefig.bbox": "tight",
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "lines.linewidth": 2,
})


def _save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    fig.savefig(path)
    plt.close(fig)
    return path


# ------------------------------------------------------------- the pipeline --
def pipeline_diagram(out: Path):
    """Two columns, each a straight top-to-bottom flow: prepare, then model.

    Drawn as two independent stacks. The headers carry the ordering between
    them, so no connector has to cross the gap and clip a box on the way.
    """
    prepare = [
        ("61 GB Takeout, 31 zip parts", "10,131 photos + 2,073 videos"),
        ("Stream JSON sidecars", "never unpack the archives"),
        ("Label offline by GPS", "haversine to 8 cities, 100 km"),
        ("Group into bursts and trips", "1,449 sampled bursts · 32 trips"),
        ("Decode in place to 256px", "3,831 JPEGs (478–479 per city)"),
    ]
    model = [
        ("Represent", "PCA · MobileNetV2 · CLIP · SigLIP"),
        ("In-class classifiers", "L2 logistic · RBF SVM · XGBoost"),
        ("Four-rung leakage ladder", "random → burst → trip → time"),
        ("Diagnose shortcuts", "leakage gap L · face vs no-face"),
        ("Remedy & out-of-syllabus", "balanced L2 · debiased ZS · MAP prior"),
    ]
    fill_a, fill_b = "#eef4fd", "#e6f7f2"

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    ax.set_xlim(0, 16); ax.set_ylim(1.2, 11.4); ax.axis("off"); ax.grid(False)

    def stack(items, x0, fill, header):
        ax.text(x0 + 3.4, 10.9, header, ha="center", fontsize=9.5,
                color=INK, fontweight="medium")
        for i, (title, sub) in enumerate(items):
            y = 9.0 - i * 1.85
            ax.add_patch(FancyBboxPatch((x0, y), 6.8, 1.3,
                                        boxstyle="round,pad=0.07",
                                        fc=fill, ec=MUTED, lw=0.6))
            ax.text(x0 + 3.4, y + 0.84, title, ha="center", va="center", fontsize=8.6)
            ax.text(x0 + 3.4, y + 0.38, sub, ha="center", va="center",
                    fontsize=7.4, color=MUTED)
            if i < len(items) - 1:
                ax.add_patch(FancyArrowPatch((x0 + 3.4, y), (x0 + 3.4, y - 0.55),
                                             arrowstyle="-|>", mutation_scale=10,
                                             color=MUTED, lw=1.0))

    stack(prepare, 0.3, fill_a, "Stage 0 — prepare")
    stack(model, 8.9, fill_b, "Stages 1–5 — diagnose & remedy")
    return _save(fig, out, "pipeline.png")


# ------------------------------------------------------------- eigen-photos --
def eigenphotos(components, mean_image, out: Path, px=64, n=8):
    fig, axes = plt.subplots(1, n + 1, figsize=(1.15 * (n + 1), 1.5))
    for ax in axes:
        ax.axis("off"); ax.grid(False)
    axes[0].imshow(mean_image.reshape(px, px, 3))
    axes[0].set_title("mean", fontsize=8)
    for i in range(n):
        comp = components[i].reshape(px, px, 3)
        comp = (comp - comp.min()) / (np.ptp(comp) + 1e-9)
        axes[i + 1].imshow(comp)
        axes[i + 1].set_title(f"PC{i+1}", fontsize=8)
    return _save(fig, out, "eigenphotos.png")


def pca_variance(explained, out: Path):
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    cum = np.cumsum(explained)
    ax.plot(range(1, len(cum) + 1), cum, color=SERIES[0])
    for k in (10, 50, 150):
        if k <= len(cum):
            ax.plot(k, cum[k - 1], "o", ms=5, color=SERIES[0])
            ax.annotate(f"{k} PCs: {cum[k-1]:.0%}", (k, cum[k - 1]),
                        textcoords="offset points", xytext=(6, -9),
                        fontsize=8, color=MUTED)
    ax.set_xlabel("principal components"); ax.set_ylabel("cumulative variance explained")
    ax.set_ylim(0, 1)
    return _save(fig, out, "pca_variance.png")


# ----------------------------------------------------------- learning curve --
def learning_curve(lc: pd.DataFrame, out: Path):
    """Held-out accuracy against training size, under two splits.

    Both training curves sit at 1.00 -- logistic regression on 1280 dimensions
    separates any training set perfectly -- so they are drawn with different
    dash patterns to stop one hiding the other.
    """
    fig, ax = plt.subplots(figsize=(5.6, 3.5))
    dashes = {"random": (5, 2), "trip": (1.5, 2)}
    for colour, scheme in zip(SERIES, ["random", "trip"]):
        g = lc[lc.scheme == scheme].groupby("frac")[["n_train", "train_acc", "test_acc"]].mean()
        ax.plot(g.n_train, g.train_acc, color=colour, lw=1.3, alpha=0.75,
                dashes=dashes[scheme], label=f"{SPLIT_LABEL[scheme]} — training")
        ax.plot(g.n_train, g.test_acc, color=colour, lw=2, marker="o", ms=4,
                label=f"{SPLIT_LABEL[scheme]} — held out")
    ax.axhline(CHANCE, color=MUTED, lw=1, ls=":")
    ax.annotate("chance", (lc.n_train.max(), CHANCE), textcoords="offset points",
                xytext=(-2, 6), ha="right", fontsize=8, color=MUTED)
    ax.set_xlabel("training photos"); ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1.08)
    ax.legend(fontsize=7.5, loc="center right", bbox_to_anchor=(1.0, 0.45))
    return _save(fig, out, "learning_curve.png")


# ------------------------------------------ multi-rep learning curves (S7) --
def learning_curves_multi(lc: pd.DataFrame, out: Path):
    """Learning curves across untuned MobileNet, balanced L2 MobileNet, and balanced L2 CLIP."""
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.2), sharey=True)
    panels = [
        ("mobilenet_baseline", "MobileNetV2 (untuned baseline)"),
        ("mobilenet_remedy",   "MobileNetV2 (L2 + balanced, C=0.1)"),
        ("clip_remedy",        "CLIP ViT-B/32 (L2 + balanced, C=0.1)"),
    ]
    dashes = {"random": (5, 2), "trip": (1.5, 2)}
    for ax, (rep, title) in zip(axes, panels):
        sub = lc[lc.rep == rep]
        for colour, scheme, mk in zip(SERIES[:2], ["random", "trip"], ["o", "s"]):
            g = sub[sub.scheme == scheme].groupby("frac")[["n_train", "train_acc", "test_acc"]].mean()
            ax.plot(g.n_train, g.train_acc, color=colour, lw=1.2, alpha=0.7,
                    dashes=dashes[scheme], label=f"{SPLIT_LABEL[scheme]} — train")
            ax.plot(g.n_train, g.test_acc, color=colour, lw=2.0, marker=mk, ms=4.0,
                    label=f"{SPLIT_LABEL[scheme]} — held out")
        ax.axhline(CHANCE, color=MUTED, lw=1, ls=":")
        ax.set_xlabel("training photos")
        ax.set_title(title, fontsize=9)
        ax.set_ylim(0, 1.07)
    axes[0].set_ylabel("accuracy")
    axes[2].legend(fontsize=7.2, loc="lower right")
    fig.tight_layout()
    return _save(fig, out, "learning_curves_multi.png")


# ----------------------------------------------------------- leakage ladder --
def leakage_ladder(results: pd.DataFrame, out: Path, clip_zeroshot=None):
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    styles = {"logistic": ":", "svm": "-", "xgboost": "--"}
    for colour, rep in zip(SERIES, ["clip", "mobilenet", "pca"]):
        for clf, ls in styles.items():
            sub = results[(results.representation == rep) & (results.classifier == clf)]
            sub = sub.set_index("split").reindex(SPLIT_ORDER)["all"]
            ax.plot(range(len(SPLIT_ORDER)), sub.values, color=colour, ls=ls,
                    marker="o", ms=4, lw=1.8,
                    label=f"{rep} + {clf}")
    ax.axhline(CHANCE, color=MUTED, lw=1, ls=":")
    ax.annotate("chance", (-0.05, CHANCE), textcoords="offset points",
                xytext=(0, 5), fontsize=8, color=MUTED)
    if clip_zeroshot is not None:
        ax.axhline(clip_zeroshot, color=INK, lw=1.2, ls="-.")
        ax.annotate("CLIP zero-shot (never trained)", (1.55, clip_zeroshot),
                    textcoords="offset points", xytext=(0, 6), fontsize=8, color=INK)
    ax.set_xticks(range(len(SPLIT_ORDER)))
    ax.set_xticklabels([SPLIT_LABEL[s] for s in SPLIT_ORDER])
    ax.set_ylabel("accuracy"); ax.set_ylim(0, 0.95)
    ax.set_xlabel("← more leakage          split          less leakage →")
    ax.legend(fontsize=7, ncol=3, loc="upper right")
    return _save(fig, out, "leakage_ladder.png")


# ---------------------------------------------------------- face vs no-face --
def face_reversal(results: pd.DataFrame, clip: dict, out: Path, siglip_map: dict | None = None):
    best = results[(results.representation == "mobilenet") & (results.classifier == "svm")]
    best = best.set_index("split")
    bars = [
        ("MobileNet+SVM\n(baseline random)", best.loc["random", "face"], best.loc["random", "no_face"]),
        ("MobileNet+SVM\n(baseline trip)",   best.loc["trip", "face"],   best.loc["trip", "no_face"]),
        ("CLIP zero-shot\n(no training)",    clip["face"],               clip["no_face"]),
    ]
    if siglip_map is not None:
        bars.append(("CLIP+SigLIP MAP\n(remedy trip)", siglip_map["face"], siglip_map["no_face"]))

    fig, ax = plt.subplots(figsize=(6.4 if siglip_map else 5.2, 3.4))
    width, xs = 0.35, np.arange(len(bars))
    face = [b[1] for b in bars]
    noface = [b[2] for b in bars]

    ax.bar(xs - width / 2, face, width, color=SERIES[0], label="photos with a face")
    ax.bar(xs + width / 2, noface, width, color=SERIES[1], label="photos without")
    for x, (f, nf) in enumerate(zip(face, noface)):
        ax.text(x - width / 2, f + 0.015, f"{f:.2f}", ha="center", fontsize=8)
        ax.text(x + width / 2, nf + 0.015, f"{nf:.2f}", ha="center", fontsize=8)
    ax.axhline(CHANCE, color=MUTED, lw=1, ls=":")
    ax.set_xticks(xs)
    ax.set_xticklabels([b[0] for b in bars], fontsize=8)
    ax.set_ylabel("accuracy"); ax.set_ylim(0, 1.0); ax.legend(fontsize=8)
    return _save(fig, out, "face_reversal.png")


# ------------------------------------------------------- confusion matrices --
def confusion(preds, truth, classes, title, out: Path, name: str):
    tested = preds >= 0
    k = len(classes)
    cm = np.zeros((k, k))
    for t, p in zip(truth[tested], preds[tested]):
        cm[t, p] += 1
    cm = cm / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    ax.grid(False)
    im = ax.imshow(cm, cmap=BLUES, vmin=0, vmax=1)
    ax.set_xticks(range(k)); ax.set_yticks(range(k))
    ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=7.5)
    ax.set_yticklabels(classes, fontsize=7.5)
    for i in range(k):
        for j in range(k):
            if cm[i, j] >= 0.08:
                ax.text(j, i, f"{cm[i,j]:.2f}", ha="center", va="center",
                        fontsize=6.8, color="white" if cm[i, j] > 0.55 else INK)
    ax.set_xlabel("predicted"); ax.set_ylabel("true city")
    ax.set_title(title, fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return _save(fig, out, name)


def clip_by_city(per_city: pd.Series, out: Path):
    s = per_city.sort_values()
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    ax.barh(range(len(s)), s.values, color=SERIES[0], height=0.62)
    ax.axvline(CHANCE, color=MUTED, lw=1, ls=":")
    ax.annotate("chance", (CHANCE, len(s) - 0.4), fontsize=8, color=MUTED)
    ax.set_yticks(range(len(s))); ax.set_yticklabels(s.index, fontsize=8)
    for i, v in enumerate(s.values):
        ax.text(v + 0.012, i, f"{v:.2f}", va="center", fontsize=8)
    ax.set_xlabel("CLIP zero-shot accuracy"); ax.set_xlim(0, 1)
    ax.grid(axis="y", visible=False)
    return _save(fig, out, "clip_by_city.png")


# ------------------------------------------------ regularisation sweep (S15) --
def reg_sweep_fig(sweep: pd.DataFrame, out: Path):
    """Accuracy vs inverse L2 penalty C under random vs trip splits (Session 15)."""
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.3), sharey=True)
    titles = {"mobilenet": "MobileNetV2 (balanced L2 logistic)",
              "clip": "CLIP ViT-B/32 (balanced L2 logistic)"}
    for ax, rep in zip(axes, ["mobilenet", "clip"]):
        sub = sweep[sweep.representation == rep]
        for colour, scheme, mk in zip(SERIES[:2], ["random", "trip"], ["o", "s"]):
            g = sub[sub.scheme == scheme].sort_values("C")
            ax.plot(g.C, g.train_acc, color=colour, ls="--", lw=1.2, alpha=0.6,
                    label=f"{SPLIT_LABEL[scheme]} — train")
            ax.plot(g.C, g.test_acc, color=colour, ls="-", lw=2.0, marker=mk, ms=4,
                    label=f"{SPLIT_LABEL[scheme]} — held out")
        ax.axhline(CHANCE, color=MUTED, lw=1, ls=":")
        ax.set_xscale("log")
        ax.set_xlabel("inverse L2 penalty C  (← stronger Ridge   weaker →)")
        ax.set_title(titles[rep], fontsize=9.5)
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("accuracy")
    axes[1].legend(fontsize=7.3, loc="lower right")
    fig.tight_layout()
    return _save(fig, out, "reg_sweep.png")


# -------------------------------------------- diagnosis vs remedy ladder --
def remedy_ladder_fig(remedy: pd.DataFrame, baseline: pd.DataFrame, out: Path):
    """Compare baseline diagnosis against balanced regularised & MAP prior models."""
    fig, ax = plt.subplots(figsize=(6.4, 3.9))

    # Baseline untuned MobileNet + SVM
    b = baseline[(baseline.representation == "mobilenet") & (baseline.classifier == "svm")]
    b = b.set_index("split").reindex(SPLIT_ORDER)["all"]
    L_base = (b["random"] - b["trip"]) / (b["random"] - CHANCE)
    ax.plot(range(4), b.values, color=MUTED, ls="--", marker="x", ms=5, lw=1.6,
            label=f"Baseline: untuned MobileNet+SVM (L={L_base:.2f})")

    series_spec = [
        ("mobilenet", "logistic",  SERIES[0], ":",  "o", "Remedy: MobileNet + bal. L2 logistic"),
        ("clip",      "logistic",  SERIES[1], "-.", "s", "Remedy: CLIP + bal. L2 logistic"),
        ("clip",      "map_prior", SERIES[2], "-",  "^", "Remedy: CLIP MAP prior-anchored"),
        ("joint",     "map_prior", SERIES[3], "-",  "D", "Remedy: CLIP+SigLIP Joint MAP"),
    ]
    for rep, clf, colour, ls, mk, label in series_spec:
        sub = remedy[(remedy.representation == rep) & (remedy.classifier == clf)]
        if sub.empty:
            continue
        s = sub.set_index("split").reindex(SPLIT_ORDER)["all"]
        L_val = (s["random"] - s["trip"]) / (s["random"] - CHANCE)
        ax.plot(range(4), s.values, color=colour, ls=ls, marker=mk, ms=5, lw=2.1,
                label=f"{label} (L={L_val:.2f})")

    ax.axhline(CHANCE, color=MUTED, lw=1, ls=":")
    ax.annotate("chance (0.125)", (0.02, CHANCE), textcoords="offset points",
                xytext=(0, 5), ha="left", fontsize=7.8, color=MUTED)
    ax.set_xticks(range(4))
    ax.set_xticklabels([SPLIT_LABEL[s] for s in SPLIT_ORDER])
    ax.set_ylabel("accuracy"); ax.set_ylim(0, 0.92)
    ax.set_xlabel("← more leakage          split          less leakage →")
    ax.legend(fontsize=7.6, loc="upper right")
    return _save(fig, out, "remedy_ladder.png")


# ------------------------------------------------------- MAP prior sweep --
def map_sweep_fig(clip_sw: pd.DataFrame, siglip_sw: pd.DataFrame, out: Path):
    """How MAP prior strength lambda bridges supervised probe and zero-shot."""
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.3), sharey=True)
    for ax, df_sw, title in zip(axes, [clip_sw, siglip_sw],
                                ["CLIP ViT-B/32 — MAP prior", "SigLIP ViT-B/16 — MAP prior"]):
        for colour, scheme, mk in zip(SERIES[:2], ["random", "trip"], ["o", "s"]):
            g = df_sw[df_sw.scheme == scheme].sort_values("lam")
            ax.plot(g.lam, g["all"], color=colour, lw=2.0, marker=mk, ms=4,
                    label=f"{SPLIT_LABEL[scheme]} (all)")
            if scheme == "trip":
                ax.plot(g.lam, g["no_face"], color=SERIES[2], ls="--", lw=1.8, marker="^",
                        ms=4, label="trip-grouped (no face)")
        ax.set_xscale("log")
        ax.set_xlabel("prior strength λ  (← probe    zero-shot →)")
        ax.set_title(title, fontsize=9.5)
        ax.set_ylim(0.25, 0.92)
    axes[0].set_ylabel("accuracy")
    axes[1].legend(fontsize=7.6, loc="lower right")
    fig.tight_layout()
    return _save(fig, out, "map_sweep.png")


# --------------------------------------------------- per-city recovery --
def city_recovery_fig(per_city: pd.DataFrame, out: Path):
    """Per-city comparison showing Bucharest's recovery from web bias."""
    df = per_city.sort_values("clip_zs_raw")
    y = np.arange(len(df))
    h = 0.26
    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    best_col = "joint_map_trip" if "joint_map_trip" in df.columns else "siglip_map_trip"
    ax.barh(y - h, df["clip_zs_raw"], h, color=MUTED, alpha=0.75,
            label="CLIP ViT-B/32 zero-shot (raw)")
    ax.barh(y,     df["clip_zs_debiased"] if "clip_zs_debiased" in df.columns else df["siglip_zs_debiased"],
            h, color=SERIES[0],
            label="CLIP ViT-B/32 zero-shot (debiased, 0 labels)")
    ax.barh(y + h, df[best_col], h, color=SERIES[2],
            label="CLIP+SigLIP Joint MAP (honest trip split)")

    for i, (v0, v2) in enumerate(zip(df["clip_zs_raw"], df[best_col])):
        ax.text(v2 + 0.012, i + h, f"{v2:.2f}", va="center", fontsize=7.5, color=INK)
        if i == 0:  # highlight Bucharest's raw failure too
            ax.text(v0 + 0.012, i - h, f"{v0:.2f}", va="center", fontsize=7.2, color=MUTED)

    ax.axvline(CHANCE, color=MUTED, lw=1, ls=":")
    ax.set_yticks(y); ax.set_yticklabels(df.index, fontsize=8.5)
    ax.set_xlabel("per-city accuracy")
    ax.set_xlim(0, 1.08)
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=7.4, loc="lower right", bbox_to_anchor=(1.02, 0.01))
    return _save(fig, out, "city_recovery.png")


# ----------------------------------------- unsupervised place-ness curve --
def placeness_coverage_fig(cov_df: pd.DataFrame, out: Path):
    """Accuracy vs fraction of archive classified, ranked by unsupervised place-ness."""
    fig, ax = plt.subplots(figsize=(6.3, 3.7))
    style_map = [
        ("MobileNetV2 + SVM (baseline, trip)",   MUTED,     "--", "x"),
        ("CLIP ViT-B/32 zero-shot (raw)",        SERIES[1], ":",  "o"),
        ("CLIP ViT-B/32 MAP prior (trip)",       SERIES[0], "-.", "^"),
        ("SigLIP ViT-B/16 MAP prior (trip)",     SERIES[2], "--", "s"),
        ("CLIP+SigLIP Joint MAP (trip)",         SERIES[3], "-",  "D"),
    ]
    for label, colour, ls, mk in style_map:
        sub = cov_df[cov_df.model == label].sort_values("coverage", ascending=False)
        if sub.empty:
            continue
        ax.plot(sub.coverage * 100, sub.accuracy, color=colour, ls=ls,
                marker=mk, ms=4.5, lw=2.0, label=label)
        top_val = sub.iloc[-1]["accuracy"]
        if label == "CLIP+SigLIP Joint MAP (trip)":
            ax.annotate(f"{top_val:.2f}", (20, top_val), textcoords="offset points",
                        xytext=(6, 4), fontsize=8, color=SERIES[3], fontweight="bold")

    ax.axhline(CHANCE, color=MUTED, lw=1, ls=":")
    ax.invert_xaxis()
    ax.set_xlabel("% of archive classified  (100% = all photos  →  20% = most outdoor/city-like)")
    ax.set_ylabel("accuracy on kept photos")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7.4, loc="upper left")
    return _save(fig, out, "placeness_coverage.png")


def learning_curve_by_rep(lc: pd.DataFrame, out: Path, clip_zeroshot=None):
    """Held-out accuracy against training size, per representation, two splits.

    The question this answers is where each representation *converges*. Under a
    random split all three keep climbing, because more photos means more
    near-duplicates of the test set. Under a trip-grouped split each one
    flattens, and the level it flattens at is what that representation actually
    knows about places.

    Shaded bands are +/- 1 SD across folds. They are wide on the trip split
    because which trips land in the test fold matters more than how many
    photos are in it.
    """
    reps = ["clip", "mobilenet", "pca"]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), sharey=True)
    for ax, scheme in zip(axes, ["random", "trip"]):
        for colour, rep in zip(SERIES, reps):
            # Average over folds by FRACTION, not by n_train: trip folds have
            # different sizes, so their n_train values never coincide and a
            # groupby on it returns one point per fold instead of a mean.
            sub = lc[(lc.scheme == scheme) & (lc.rep == rep)]
            g = sub.groupby("frac").agg(acc=("test_acc", "mean"),
                                        sd=("test_acc", "std"),
                                        n=("n_train", "mean"))
            ax.plot(g.n, g.acc, color=colour, lw=2, marker="o", ms=3.5, label=rep)
            ax.fill_between(g.n, g.acc - g.sd, g.acc + g.sd,
                            color=colour, alpha=0.13, lw=0)
            ax.annotate(rep, (g.n.iloc[-1], g.acc.iloc[-1]),
                        textcoords="offset points", xytext=(-3, 7),
                        ha="right", fontsize=8, color=colour)
        ax.axhline(CHANCE, color=MUTED, lw=1, ls=":")
        ax.set_title(SPLIT_LABEL[scheme], fontsize=9, loc="left", color=MUTED)
        ax.set_xlabel("training photos")
    if clip_zeroshot is not None:
        axes[1].axhline(clip_zeroshot, color=INK, lw=1.2, ls="-.")
        axes[1].annotate("CLIP zero-shot", (100, clip_zeroshot),
                         textcoords="offset points", xytext=(0, 5),
                         fontsize=8, color=INK)
    axes[0].annotate("chance", (100, CHANCE), textcoords="offset points",
                     xytext=(0, 5), fontsize=8, color=MUTED)
    axes[0].set_ylabel("held-out accuracy")
    axes[0].set_ylim(0, 0.85)
    return _save(fig, out, "learning_curve_by_rep.png")


def svm_weight_images(means, weights, classes, out: Path, px=64):
    """Top row: each city's mean photo. Bottom row: the linear SVM's weights
    for that city, projected back through the PCA basis into pixel space.

    Weight images are signed, so they are shown on a diverging red/blue scale
    with a neutral midpoint: red pushes toward the class, blue away from it.
    """
    k = len(classes)
    fig, axes = plt.subplots(2, k, figsize=(1.3 * k, 3.1))
    for ax in axes.ravel():
        ax.axis("off"); ax.grid(False)

    for i, city in enumerate(classes):
        m = means[i].reshape(px, px, 3)
        axes[0, i].imshow(np.clip(m, 0, 1))
        axes[0, i].set_title(city, fontsize=7.5)

        w = weights[i].reshape(px, px, 3).mean(axis=2)   # collapse to one channel
        lim = np.abs(w).max()
        axes[1, i].imshow(w, cmap="RdBu_r", vmin=-lim, vmax=lim)

    axes[0, 0].set_ylabel("mean photo", fontsize=8)
    axes[1, 0].set_ylabel("SVM weights", fontsize=8)
    fig.text(0.085, 0.70, "mean\nphoto", fontsize=8, ha="center", va="center", color=MUTED)
    fig.text(0.085, 0.29, "SVM\nweights", fontsize=8, ha="center", va="center", color=MUTED)
    fig.subplots_adjust(left=0.13, wspace=0.05, hspace=0.12)
    return _save(fig, out, "svm_weight_images.png")
