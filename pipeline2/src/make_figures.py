"""Regenerate every figure in figures/ from the cached results."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figures as F                      # noqa: E402
from results import table, remedy_table  # noqa: E402

here = Path(__file__).resolve().parent.parent
cache = here / "data_private" / "cache"
remedy_dir = cache / "remedy"
out = here / "figures"

df = pd.read_csv(cache / "faces.csv").drop_duplicates("path").reset_index(drop=True)
classes = list(np.load(cache / "classes.npy", allow_pickle=True))
truth = np.searchsorted(classes, df.city.values)
res = table(cache)
rem = remedy_table(cache)

print(F.pipeline_diagram(out))

pix = np.load(cache / "pixels64.npy")
pca = PCA(n_components=150, random_state=156).fit(pix)
print(F.eigenphotos(pca.components_, pca.mean_, out))
print(F.pca_variance(pca.explained_variance_ratio_, out))

print(F.learning_curve(pd.read_csv(cache / "learning_curve.csv"), out))
if (remedy_dir / "learning_curves_multi.csv").exists():
    print(F.learning_curves_multi(pd.read_csv(remedy_dir / "learning_curves_multi.csv"), out))
if (remedy_dir / "reg_sweep.csv").exists():
    print(F.reg_sweep_fig(pd.read_csv(remedy_dir / "reg_sweep.csv"), out))

print(F.leakage_ladder(res, out))
if not rem.empty:
    print(F.remedy_ladder_fig(rem, res, out))

clip_preds = np.load(cache / "preds" / "clip__zeroshot__none.npy")
clip_correct = clip_preds == truth
clip_stats = {"all": clip_correct.mean(),
              "face": clip_correct[df.has_face.values].mean(),
              "no_face": clip_correct[~df.has_face.values].mean()}

best_map_path = remedy_dir / "preds" / "joint__map_prior__trip.npy"
if not best_map_path.exists():
    best_map_path = remedy_dir / "preds" / "siglip__map_prior__trip.npy"
best_stats = None
if best_map_path.exists():
    sm_preds = np.load(best_map_path)
    sm_ok = sm_preds == truth
    best_stats = {"all": sm_ok.mean(),
                  "face": sm_ok[df.has_face.values].mean(),
                  "no_face": sm_ok[~df.has_face.values].mean()}

print(F.face_reversal(res, clip_stats, out, siglip_map=best_stats))

if (remedy_dir / "clip_map_sweep.csv").exists() and (remedy_dir / "siglip_map_sweep.csv").exists():
    print(F.map_sweep_fig(pd.read_csv(remedy_dir / "clip_map_sweep.csv"),
                          pd.read_csv(remedy_dir / "siglip_map_sweep.csv"), out))

if (remedy_dir / "per_city_remedy.csv").exists():
    print(F.city_recovery_fig(pd.read_csv(remedy_dir / "per_city_remedy.csv", index_col=0), out))

if (remedy_dir / "placeness_coverage.csv").exists():
    print(F.placeness_coverage_fig(pd.read_csv(remedy_dir / "placeness_coverage.csv"), out))

print(F.confusion(np.load(cache / "preds" / "mobilenet__svm__random.npy"), truth,
                  classes, "MobileNetV2 + SVM, baseline random split (acc 0.81)",
                  out, "confusion_random.png"))
print(F.confusion(np.load(cache / "preds" / "mobilenet__svm__trip.npy"), truth,
                  classes, "MobileNetV2 + SVM, baseline trip split (acc 0.14)",
                  out, "confusion_trip.png"))
print(F.confusion(clip_preds, truth, classes,
                  f"CLIP ViT-B/32 zero-shot, raw (acc {clip_correct.mean():.2f})",
                  out, "confusion_clip.png"))
if best_map_path.exists():
    sm_preds = np.load(best_map_path)
    sm_acc = (sm_preds == truth).mean()
    print(F.confusion(sm_preds, truth, classes,
                      f"CLIP+SigLIP Joint MAP, honest trip split (acc {sm_acc:.2f})",
                      out, "confusion_best.png"))

per_city = pd.DataFrame({"city": df.city, "ok": clip_correct}).groupby("city").ok.mean()
print(F.clip_by_city(per_city, out))
print("\nall figures written")
