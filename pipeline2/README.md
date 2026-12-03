# Does my camera roll know *where* I was, or *when* I was there?

CS156 Second Pipeline · Alexia Moreanu · December 2026

Eight cities, 3,831 of my own photographs, diagnosing why a seemingly 81%-accurate city
classifier collapsed on unseen visits — and then fixing it.

The full executed write-up, with every figure, equation, and result, is
[`notebooks/second_pipeline.ipynb`](notebooks/second_pipeline.ipynb) (HTML export:
[`notebooks/second_pipeline.html`](notebooks/second_pipeline.html)).

---

## The short version

I have lived in eight cities since 2022, moving every four months, so **each city occupies
one disjoint block of my life**. That makes "which city is this?" nearly the same question as
"which chapter of my life is this?", and a model can answer the second while appearing to
answer the first.

| stage / model | random | burst | trip (honest) | no-face (trip) | Bucharest | $L_{\text{trip}}$ |
|:--|--:|--:|--:|--:|--:|--:|
| Baseline: untuned MobileNetV2 + RBF SVM | **0.812** | 0.497 | 0.137 | 0.168 | 0.165 | 0.982 |
| Remedy: MobileNetV2 + balanced L2 logistic | 0.449 | 0.399 | 0.300 | 0.264 | 0.429 | 0.458 |
| Remedy: CLIP ViT-B/32 + balanced L2 logistic | 0.607 | 0.546 | 0.414 | 0.420 | 0.575 | 0.401 |
| Zero-shot: CLIP ViT-B/32 raw (no training) | — | — | 0.461 | 0.521 | 0.096 | — |
| Zero-shot: CLIP ViT-B/32 inductive debias | — | — | 0.485 | 0.530 | 0.343 | — |
| Zero-shot: SigLIP ViT-B/16 inductive debias | — | — | 0.474 | 0.528 | 0.226 | — |
| Remedy: CLIP MAP prior-anchored | 0.566 | 0.541 | 0.491 | 0.540 | 0.412 | 0.170 |
| Remedy: SigLIP MAP prior-anchored | 0.579 | 0.552 | 0.499 | 0.531 | 0.441 | 0.178 |
| **Final: CLIP + SigLIP Joint MAP** | 0.593 | 0.582 | **0.529** | **0.568** | **0.460** | **0.136** |

Chance is 0.125. When the Joint MAP model abstains on selfies, food and indoor close-ups using
an unsupervised "place-ness" text axis (zero ground-truth labels), honest trip-split accuracy
reaches **0.783 at 40% coverage** and **0.796 at 20% coverage** (vs **0.207–0.248** for the
baseline on those exact same photos).

## Install

```bash
git clone https://github.com/alexia-moreanu/ML_work.git
cd ML_work/pipeline2
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10+. Runs on Apple Silicon MPS or CPU.

## Run the full pipeline

Every stage caches to `data_private/cache/` and is resumable:

```bash
python src/takeout_index.py      # stream JSON sidecars from 31 zips without unpacking
python src/prepare_images.py     # balanced whole-burst sample, decode in place to 256px
python src/faces.py              # YuNet face detection, used only to partition results
python src/features.py           # PCA pixels + frozen MobileNetV2 embeddings
python src/experiment.py         # baseline diagnosis grid (PCA + MobileNetV2)
python src/learning_curve.py     # accuracy vs training size, random vs trip
python src/clip_zeroshot.py      # CLIP ViT-B/32 embeddings + raw zero-shot
python src/remedy.py             # split diagnostics, balanced L2 probes, Ridge sweep, ablation
python src/prior_anchored.py     # CLIP zero-shot debiasing + MAP prior-anchored probe
python src/siglip_model.py       # SigLIP ViT-B/16, Joint CLIP+SigLIP MAP, place-ness curve
python src/make_figures.py       # regenerate all 16 figures in figures/
python build_notebook.py         # assemble notebooks/second_pipeline.ipynb
```

Run unit tests:

```bash
pytest -q tests
```

## What is where

| File | What it does |
|:--|:--|
| `src/takeout_index.py` | streams JSON sidecars out of 31 Takeout zips without unpacking |
| `src/geo.py` | offline haversine labelling to 8 fixed cities |
| `src/grouping.py` | bursts (20 s apart) and trips (7-day gaps) — the two leakage units |
| `src/prepare_images.py` | balanced sampling by whole bursts, parallel in-place decoding |
| `src/faces.py` | YuNet face detection, as a confound probe only |
| `src/features.py` | PCA eigen-photos and frozen MobileNetV2 features |
| `src/splits.py` | the four splits, `leakage_gap` ($L$), and `split_diagnostics` |
| `src/experiment.py` | untuned baseline diagnosis grid, cached per fold |
| `src/clip_zeroshot.py` | CLIP ViT-B/32 image embeddings & raw zero-shot reference |
| `src/remedy.py` | balanced + regularised probes (PCA/MobileNet/CLIP), Session 15 Ridge sweep, no-face ablation |
| `src/prior_anchored.py` | unsupervised zero-shot debiasing, MAP Prior-Anchored Logistic Regression, place-ness scores |
| `src/siglip_model.py` | SigLIP ViT-B/16 embeddings, probes, Joint CLIP+SigLIP MAP ensemble, coverage curves |
| `src/results.py`, `src/figures.py`, `src/make_figures.py` | summary tables and all 16 figures |
| `tests/test_splits.py`, `tests/test_remedy.py` | 10 unit tests verifying split leakage, debiasing, MAP prior, and coverage curves |

## Privacy

**Never commit raw photos or caches.** Both `data_private/` and `.venv/` are git-ignored. The
repository contains code, aggregate figures, and executed notebook outputs only — no individual
photograph appears anywhere in it.

## License

MIT, see [`../LICENSE`](../LICENSE).
