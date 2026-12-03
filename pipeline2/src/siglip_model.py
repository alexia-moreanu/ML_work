"""Second out-of-syllabus model: SigLIP (Zhai et al., 2023).

Why SigLIP after CLIP?
1. Architectural resolution: ViT-B/16 uses 16x16 patches (196 tokens per 224px
   image), 4x the spatial token resolution of CLIP ViT-B/32 (49 tokens). That
   preserves small geographic cues -- street signs, scripts (Hangul, Chinese,
   Romanian), licence plates, and architectural trim -- that 32x32 patches blur.
2. Different training objective: instead of CLIP's batch-coupled softmax InfoNCE
   loss, SigLIP uses a pairwise binary sigmoid contrastive loss:

       L_SigLIP = -(1 / |B|) sum_i sum_j log( 1 / (1 + exp(-z_ij (t * I_i . T_j + b))) )

   where z_ij = +1 for matching image-text pairs (i == j) and -1 otherwise, with
   learnable scale t and negative bias b. Because every pair is scored
   independently, SigLIP decouples the loss from batch size and produces sharper
   zero-shot calibration.

This module extracts and caches SigLIP image & text embeddings on MPS/CPU,
computes raw and unsupervised prior-calibrated zero-shot predictions, runs
balanced linear probes and MAP prior-anchored probes across all four splits,
and builds the unsupervised place-ness selective-prediction curve.

Reference
    Zhai, X., Mustafa, B., Kolesnikov, A., & Beyer, L. (2023). Sigmoid loss
    for language image pre-training. ICCV.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, Normalizer
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prior_anchored import (  # noqa: E402
    RICH_TEMPLATES,
    coverage_curve,
    encode_city_texts,
    encode_placeness_axis,
    eval_prior_anchored,
    l2_norm,
    placeness_scores,
    zeroshot_debiased,
    zeroshot_debiased_inductive,
    zeroshot_raw,
)
from remedy import XGBBalanced  # noqa: E402
from splits import folds  # noqa: E402

MODEL_NAME = "ViT-B-16-SigLIP"
PRETRAINED = "webli"
BATCH = 64
SCHEMES = ["random", "burst", "trip", "time"]


def get_device() -> str:
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def resolve_image_path(p: str, images_dir: Path) -> Path:
    """Resolve stored manifest path even if it came from another mount/container."""
    cand = Path(p)
    if cand.exists():
        return cand
    return images_dir / cand.parent.name / cand.name


def embed_images(model, preprocess, paths, images_dir: Path, cache_dir: Path,
                 device: str, chunk=512) -> np.ndarray:
    import torch
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = [resolve_image_path(p, images_dir) for p in paths]
    chunks = [(i, paths[i : i + chunk]) for i in range(0, len(paths), chunk)]
    t0 = time.time()

    for start, group in chunks:
        part = cache_dir / f"siglip_{start:06d}.npy"
        if part.exists():
            continue
        feats = []
        for i in range(0, len(group), BATCH):
            imgs = torch.stack([
                preprocess(Image.open(p).convert("RGB")) for p in group[i : i + BATCH]
            ]).to(device)
            with torch.no_grad():
                emb = model.encode_image(imgs)
            emb = emb / emb.norm(dim=-1, keepdim=True)
            feats.append(emb.cpu().numpy().astype(np.float32))
        np.save(part, np.concatenate(feats))
        print(f"  [SigLIP] embedded {start + len(group)}/{len(paths)} ({time.time()-t0:.1f}s)",
              flush=True)

    return np.concatenate([np.load(cache_dir / f"siglip_{s:06d}.npy") for s, _ in chunks])


def run_siglip_suite(cache: Path, force: bool = False):
    out_dir = cache / "remedy"
    pred_dir = out_dir / "preds"
    pred_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(cache / "faces.csv", parse_dates=["taken"]).drop_duplicates("path")
    df = df.reset_index(drop=True)
    classes = list(np.load(cache / "classes.npy", allow_pickle=True))
    y_enc = LabelEncoder().fit_transform(df.city)
    no_face = ~df.has_face.values

    emb_path = cache / "siglip.npy"
    txt_path = out_dir / "siglip_text_rich.npy"
    place_path = out_dir / "siglip_placeness.npy"

    if not (emb_path.exists() and txt_path.exists() and place_path.exists()) or force:
        import open_clip
        device = get_device()
        print(f"Loading {MODEL_NAME} ({PRETRAINED}) on {device}...", flush=True)
        model, _, preprocess = open_clip.create_model_and_transforms(
            MODEL_NAME, pretrained=PRETRAINED)
        model = model.to(device).eval()
        tokenizer = open_clip.get_tokenizer(MODEL_NAME)

        if not emb_path.exists() or force:
            images_dir = cache.parent / "images"
            img = embed_images(model, preprocess, df.path, images_dir,
                               cache / "siglipemb", device=device)
            np.save(emb_path, img)
        else:
            img = np.load(emb_path)

        txt = encode_city_texts(model, tokenizer, classes, RICH_TEMPLATES, device=device)
        np.save(txt_path, txt)

        t_place, t_non = encode_placeness_axis(model, tokenizer, device=device)
        np.save(place_path, placeness_scores(img, t_place, t_non))
    else:
        img = np.load(emb_path)
        txt = np.load(txt_path)

    # 1. Zero-shot raw, transductive debiased, and inductive (train-only) debiased
    p_raw = zeroshot_raw(img, txt)
    p_deb = zeroshot_debiased(img, txt)
    p_ind = zeroshot_debiased_inductive(img, txt, df, scheme="trip")
    np.save(pred_dir / "siglip__zs_raw__none.npy", p_raw)
    np.save(pred_dir / "siglip__zs_debiased__none.npy", p_deb)
    np.save(pred_dir / "siglip__zs_inductive__trip.npy", p_ind)
    print(f"\nSigLIP ViT-B/16 ZS raw         : all={(p_raw==y_enc).mean():.3f}  "
          f"face={(p_raw[df.has_face.values]==y_enc[df.has_face.values]).mean():.3f}  "
          f"no_face={(p_raw[no_face]==y_enc[no_face]).mean():.3f}", flush=True)
    print(f"SigLIP ViT-B/16 ZS transductive: all={(p_deb==y_enc).mean():.3f}  "
          f"face={(p_deb[df.has_face.values]==y_enc[df.has_face.values]).mean():.3f}  "
          f"no_face={(p_deb[no_face]==y_enc[no_face]).mean():.3f}", flush=True)
    print(f"SigLIP ViT-B/16 ZS inductive   : all={(p_ind==y_enc).mean():.3f}  "
          f"face={(p_ind[df.has_face.values]==y_enc[df.has_face.values]).mean():.3f}  "
          f"no_face={(p_ind[no_face]==y_enc[no_face]).mean():.3f}", flush=True)

    # 2. Balanced in-class probes on SigLIP embeddings across all 4 splits
    print("\n=== SigLIP balanced in-class probes ===", flush=True)
    for clf_name, clf_factory in [
        ("logistic", lambda: LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000)),
        ("svm",      lambda: SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced")),
        ("xgboost",  lambda: XGBBalanced(random_state=156)),
    ]:
        for scheme in SCHEMES:
            out = pred_dir / f"siglip__{clf_name}__{scheme}.npy"
            if out.exists() and not force:
                preds = np.load(out)
            else:
                t0 = time.time()
                preds = np.full(len(df), -1, dtype=int)
                for tr, te in folds(df, scheme):
                    m = Pipeline([("norm", Normalizer(norm="l2")), ("clf", clf_factory())])
                    m.fit(img[tr], y_enc[tr])
                    preds[te] = m.predict(img[te])
                np.save(out, preds)
                print(f"  [SigLIP] {clf_name:8s} {scheme:7s} "
                      f"acc={(preds[preds>=0]==y_enc[preds>=0]).mean():.3f} ({time.time()-t0:.1f}s)",
                      flush=True)

    # 3. Prior-Anchored SigLIP (MAP sweep with train-calibrated gamma + all 4 splits)
    print("\n=== Prior-Anchored SigLIP (MAP, auto-calibrated gamma) ===", flush=True)
    sweep_rows = []
    for lam in [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.5, 2.0]:
        for scheme in ["random", "trip"]:
            p = eval_prior_anchored(img, txt, y_enc, df, scheme, lam=lam, gamma="auto")
            sweep_rows.append({
                "backbone": "siglip",
                "lam": lam,
                "scheme": scheme,
                "all": float((p == y_enc).mean()),
                "face": float((p[df.has_face.values] == y_enc[df.has_face.values]).mean()),
                "no_face": float((p[no_face] == y_enc[no_face]).mean()),
            })
        r_tr = [r for r in sweep_rows if r["lam"] == lam and r["scheme"] == "trip"][0]
        r_ra = [r for r in sweep_rows if r["lam"] == lam and r["scheme"] == "random"][0]
        print(f"  [MAP SigLIP] lam={lam:<5} random={r_ra['all']:.3f}  "
              f"trip={r_tr['all']:.3f}  trip_nf={r_tr['no_face']:.3f}", flush=True)

    pd.DataFrame(sweep_rows).to_csv(out_dir / "siglip_map_sweep.csv", index=False)

    best_lam = 0.005
    for scheme in SCHEMES:
        p = eval_prior_anchored(img, txt, y_enc, df, scheme, lam=best_lam, gamma="auto")
        np.save(pred_dir / f"siglip__map_prior__{scheme}.npy", p)
        tested = p >= 0
        print(f"  [MAP SigLIP lam={best_lam}] {scheme:7s} "
              f"all={(p[tested]==y_enc[tested]).mean():.3f}  "
              f"no_face={(p[tested & no_face]==y_enc[tested & no_face]).mean():.3f}",
              flush=True)

    # 3b. Joint CLIP + SigLIP MAP Prior Ensemble (concatenated L2-normalised embeddings)
    clip_img_path = cache / "clip.npy"
    clip_txt_path = out_dir / "clip_text_rich.npy"
    if clip_img_path.exists() and clip_txt_path.exists():
        print("\n=== Joint CLIP + SigLIP MAP Prior Ensemble (auto-calibrated gamma) ===", flush=True)
        X_c, T_c = l2_norm(np.load(clip_img_path)), l2_norm(np.load(clip_txt_path))
        X_s, T_s = l2_norm(img), l2_norm(txt)
        X_j = np.hstack([X_c, X_s]) / np.sqrt(2.0)
        T_j = np.hstack([T_c, T_s]) / np.sqrt(2.0)
        for scheme in SCHEMES:
            p_j = eval_prior_anchored(X_j, T_j, y_enc, df, scheme, lam=best_lam, gamma="auto")
            np.save(pred_dir / f"joint__map_prior__{scheme}.npy", p_j)
            tested = p_j >= 0
            print(f"  [Joint MAP] {scheme:7s} "
                  f"all={(p_j[tested]==y_enc[tested]).mean():.3f}  "
                  f"face={(p_j[tested & df.has_face.values]==y_enc[tested & df.has_face.values]).mean():.3f}  "
                  f"no_face={(p_j[tested & no_face]==y_enc[tested & no_face]).mean():.3f}",
                  flush=True)

    # 4. Unsupervised place-ness selective-prediction curves (average CLIP + SigLIP place-ness)
    scores = np.load(place_path)
    clip_place_path = out_dir / "clip_placeness.npy"
    if clip_place_path.exists():
        sc_c = np.load(clip_place_path)
        scores = 0.5 * ((scores - scores.mean()) / (scores.std() + 1e-9)) + \
                 0.5 * ((sc_c - sc_c.mean()) / (sc_c.std() + 1e-9))
    curves = []
    for label, pred_file in [
        ("MobileNetV2 + SVM (baseline, trip)", cache / "preds" / "mobilenet__svm__trip.npy"),
        ("CLIP ViT-B/32 zero-shot (raw)",      cache / "preds" / "clip__zeroshot__none.npy"),
        ("CLIP ViT-B/32 MAP prior (trip)",     pred_dir / "clip__map_prior__trip.npy"),
        ("SigLIP ViT-B/16 zero-shot (debiased)", pred_dir / "siglip__zs_debiased__none.npy"),
        ("SigLIP ViT-B/16 MAP prior (trip)",   pred_dir / "siglip__map_prior__trip.npy"),
        ("CLIP+SigLIP Joint MAP (trip)",       pred_dir / "joint__map_prior__trip.npy"),
    ]:
        if not pred_file.exists():
            continue
        p = np.load(pred_file)
        cc = coverage_curve(p, y_enc, scores)
        cc["model"] = label
        curves.append(cc)
    if curves:
        cov_df = pd.concat(curves, ignore_index=True)
        cov_df.to_csv(out_dir / "placeness_coverage.csv", index=False)
        print("\n=== Unsupervised place-ness coverage curve ===")
        print(cov_df.pivot(index="coverage", columns="model", values="accuracy").round(3))

    # Print per-city comparison for Bucharest recovery
    p_clip_zs = np.load(cache / "preds" / "clip__zeroshot__none.npy")
    p_clip_deb = np.load(pred_dir / "clip__zs_debiased__none.npy")
    p_sig_map = np.load(pred_dir / "siglip__map_prior__trip.npy")
    p_joint = np.load(pred_dir / "joint__map_prior__trip.npy")
    per_city = pd.DataFrame({
        "city": df.city,
        "clip_zs_raw": (p_clip_zs == y_enc).astype(float),
        "clip_zs_debiased": (p_clip_deb == y_enc).astype(float),
        "siglip_zs_debiased": (p_deb == y_enc).astype(float),
        "siglip_map_trip": (p_sig_map == y_enc).astype(float),
        "joint_map_trip": (p_joint == y_enc).astype(float),
    }).groupby("city").mean().round(3)
    per_city.to_csv(out_dir / "per_city_remedy.csv")
    print("\n=== Per-city accuracy ===")
    print(per_city.to_string())


if __name__ == "__main__":
    cache = Path(__file__).resolve().parent.parent / "data_private" / "cache"
    run_siglip_suite(cache, force="--force" in sys.argv)
