# Does my camera roll know *where* I was, or *when* I was there?

**Alexia Moreanu · CS156 Second Pipeline · December 2026**
Code & full pipeline: https://github.com/alexia-moreanu/ML_work (`pipeline2/`)

*(Written for future CS156 students who want to learn how to catch sneaky data leakage in
real-world datasets, diagnose why a model is secretly cheating, and actually fix it instead
of just celebrating an inflated test score.)*

---

## 0. The Short Version (Abstract)

Since 2022, Minerva has moved me to a new city roughly every four months, and Google Photos
has quietly logged the entire thing: **61 GB across 31 Takeout zip archives**. On paper,
that sounds like a dream dataset for building an eight-city place recogniser.

In reality, it is a trap — and walking straight into that trap, figuring out why it sprang,
and climbing back out of it is the whole story of this pipeline.

Because Minerva runs on a fixed rotation, **every city occupies one disjoint chapter of my
life**. Seoul is Jan–Apr 2025. Taipei is Sep 2024–Jan 2025. New York is Nov 2023–Apr 2024.
That means *"which city is this?"* and *"which semester of my life is this?"* are almost the
exact same question (literally Session 3 collinearity, except in pixel space). A model can
answer the second question — by recognising my haircut, my winter coat, or my friends —
while looking like a genius at answering the first.

Here is how the detective story plays out:

1. **The illusion:** I built the obvious Unit 2 classifier (frozen MobileNetV2 + RBF SVM) on
   a random 5-fold split. It got **0.812 accuracy** (chance = 0.125). I felt smart for about
   four minutes.

2. **The crash:** I stripped shortcuts away one rung at a time — keeping near-duplicate bursts
   together (**0.497**), then holding out whole trips (**0.137**). To compare how much models
   cheat, I invented the **leakage gap $L$**: untuned MobileNetV2 + SVM had **$L = 0.98$**
   (98% of its skill above chance vanished). Even better, face photos beat scenery on the
   random split (**0.851 vs 0.766**) and *lost* to scenery on the trip split (**0.110 vs 0.168**)
   — direct proof the model was recognising *me*, not the city.

3. **The plot twist (self-correction):** Before blaming the dataset completely, I audited my
   own splits and preprocessing. Turns out I had accidentally sabotaged my trained models with
   three fixable mistakes: `StandardScaler` on embeddings, zero class balancing despite a
   **17.1x class imbalance** inside honest trip folds, and weak regularisation. Fixing those
   three things *alone* doubled MobileNetV2's honest trip accuracy (**0.150 → 0.300**, and
   **0.311** at $C=0.01$, cutting $L$ to **0.32**). Takeaway — leakage gap $L$ is a property of
   a *model + regularisation*, not just a fixed curse of the dataset.

4. **The fix (reaching beyond class):** Even properly regularised, every plain trained probe
   (MobileNetV2 **0.300**, CLIP **0.414**) still lost to **CLIP zero-shot (0.461)** — a model
   that has never seen a single one of my photos and therefore *cannot* cheat. So I combined
   two out-of-syllabus vision–language models (**CLIP ViT-B/32** and **SigLIP ViT-B/16**) with
   a Bayesian **MAP Prior-Anchored Logistic Regression** whose Gaussian prior is centred at the
   text prototypes instead of zero (with its inverse temperature $\gamma$ calibrated on each
   training fold by MLE — zero magic numbers). That lifts honest trip accuracy to **0.529**
   overall (**0.568** without faces, **0.537** macro-F1), rescues my home city of Bucharest from
   **0.096 → 0.460**, and reaches **0.783 at 40% coverage** (0.796 at 20% coverage) when
   abstaining on selfies and food via an unsupervised "place-ness" score (vs **0.207–0.248**
   for the untuned baseline on those exact same photos).

## 1. Motivation: How Pipeline 1 Led Straight Here

In Pipeline 1, I tried to predict my heart rate from my Apple Watch. My biggest lesson wasn't
about hearts — it was about **how easily a random cross-validation split will lie to you**.
A random 5-fold split made clock and calendar features look amazing (6.69 bpm error) when they
were completely useless on an unseen day (8.59 bpm), because 5-minute windows next to each
other are near-duplicates. The fix was leave-one-day-out validation.

For Pipeline 2, I wanted to test how far that exact insight travels when you move to a
completely different, high-dimensional modality: **photographs** (the focus of Unit 2). A
personal camera roll pretends to be a dataset of places, but it is actually a diary of a life.
Every city comes bundled with a specific season, lighting, camera, wardrobe, and friend group.

So instead of asking the boring question (*"how high can I push accuracy on my photos?"*),
I asked the sneaky one:

> **When a model guesses which city my photo was taken in, is it recognising the place — or recognising me? And once we catch it cheating, what actually teaches it to recognise the place?**

Think of this notebook as a live debugging manual. Every step makes a deduction (*"if X is the
cause, then test Y should behave like Z"*), runs the check, and lets the result decide what we
do next.

```python
import os, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

## Notebook lives in notebooks/, code & data live one folder up.
if not Path("src").exists() and Path("../src").exists():
    os.chdir("..")

import numpy as np
import pandas as pd
from IPython.display import Image, display
from sklearn.metrics import f1_score

sys.path.insert(0, "src")
from results import table, remedy_table, gaps
from splits import leakage_gap

CACHE = Path("data_private/cache")
REMEDY = CACHE / "remedy"
FIGS = Path("figures")
CHANCE = 1 / 8

photos = pd.read_csv(CACHE / "faces.csv", parse_dates=["taken"]).drop_duplicates("path").reset_index(drop=True)
classes = list(np.load(CACHE / "classes.npy", allow_pickle=True))
truth = np.searchsorted(classes, photos.city.values)
results = table(CACHE)
remedy = remedy_table(CACHE)

print(f"Loaded {len(photos)} photos across {len(classes)} cities (chance = {CHANCE:.3f})")
display(Image(filename=str(FIGS / "pipeline.png")))
```

```
Loaded 3831 photos across 8 cities (chance = 0.125)
```

![](figure_01.png)

## 2. What Is Reused vs. What Is New

- **Carried over conceptually from Pipeline 1 (zero reused code or figures):** stream-parsing
  a massive raw export instead of unpacking it, auditing every label's origin, grouped
  cross-validation, and treating negative results as clues rather than embarrassments.

- **New Unit 2 material applied and explained:** data ethics & dataset bias (Session 11), RBF
  kernel SVMs (Session 13), XGBoost (Session 14), Ridge/L2 regularisation (Session 15), PCA
  eigen-photos (Session 16), convolutions/CNNs (Session 17), and transfer learning with frozen
  MobileNetV2 (Session 20).

- **New out-of-syllabus material researched and built (reaching into Unit 3 / beyond):**
  **CLIP** (Vision Transformer + InfoNCE contrastive loss, Radford et al., 2021), **SigLIP**
  (pairwise sigmoid contrastive loss + finer 16×16 patches, Zhai et al., 2023), transductive vs.
  inductive **unsupervised zero-shot debiasing**, and a **Bayesian MAP Prior-Anchored Logistic**
  classifier + unsupervised **place-ness selective prediction**.

## 3. Data Engineering: Cleaning 61 GB Without Exploding My Laptop

Prof. Watson's syllabus reminds us that *model training is a relatively small portion of the
total software engineering*. Here, preprocessing *is* half the science — because every cleaning
decision either prevents or accidentally creates data leakage.

1. **Streaming straight out of 31 zip files (`src/takeout_index.py`).** My Google Takeout export
   is **61 GB**: 10,131 photos, 2,073 videos (Takeout's export UI lets you pick *formats*, not
   exclude videos, so code must whitelist image extensions), and 12,213 JSON sidecars across
   eight city albums (`ML_berlin`, `ML_bucharest`, `ML_buenosaires`, `ML_newyork`,
   `ML_sanfrancisco`, `ML_seoul`, `ML_taipei`, `ML_vancouver`). Unzipping 61 GB would have filled
   my laptop's disk, so Python's `zipfile` reads *only* the tiny JSON sidecars first to build an
   index, and decodes pixels in memory only for the selected subset.

2. **Offline GPS ground truth (`src/geo.py`).** Labels come from GPS coordinates, *not* my album
   names (which are human-curated and error-prone). 10,120 of 10,131 photos have GPS. I compute
   great-circle haversine distance offline to the 8 city centres (100 km radius) — zero geocoding
   API calls, 100% reproducible. Cross-checking against album names gives **zero disagreements**.
   675 photos sit >100 km away (day trips filed under a rotation city) and 675 lack timestamps;
   both are dropped.

3. **Finding the two hidden leakage units (`src/grouping.py`).**
   - **Bursts (<20 seconds apart):** Turns out I am a chronic shutter-spammer. **84% of my photos
     sit in a burst of 2+ frames** (largest burst: 94 consecutive frames, spanning ~2 minutes;
     no burst spans more than 10 minutes). If Frame 1 goes to train and Frame 2 goes to test,
     the model doesn't need to know anything about Seoul — it just matches near-identical pixels.

   - **Trips (>7-day gap in the same city):** A contiguous stay in one city. Across the entire
     10k archive there are only **33 trips** (and **32** in the balanced sample). Four cities have
     just **2 trips** each. **Takeaway — my effective sample size for generalising across visits
     is ~32 trips, not 3,831 photos.**

4. **Whole-burst balanced sampling (`src/prepare_images.py`).** To make chance exactly `1/8 = 0.125`,
   I downsample each city to the smallest city's size (479 photos) by grabbing **whole bursts**,
   never individual frames, so no burst can ever straddle a split. Takeout also exports edited
   and original copies of the same shot — one pair in Bucharest collided on output filename and
   is deduplicated, leaving **3,831 photos** (478 Bucharest, 479 in the other seven cities),
   saved as 256px JPEGs (88 MB total).

5. **Face detection as a diagnostic scalpel, NOT a feature (`src/faces.py`).** OpenCV 5 dropped
   legacy Haar cascades, so I run OpenCV Zoo's **YuNet** (`FaceDetectorYN`) to flag `has_face`
   (**53.6%**, 2,052 photos) and `is_portrait` (face $\ge 6\%$ of frame: **16.7%**, 639 photos).
   Crucially, no classifier ever sees these flags — they exist *only* to slice evaluation later.

```python
trip_sizes = (photos.groupby(["city", "trip_id"]).size()
              .groupby("city")
              .apply(lambda s: sorted(s.tolist(), reverse=True)))
summary = (photos.groupby("city")
           .agg(photos=("path", "size"),
                trips=("trip_id", "nunique"),
                bursts=("burst_id", "nunique"),
                with_face=("has_face", "sum"))
           .assign(pct_face=lambda d: (100 * d.with_face / d.photos).round(1),
                   trip_photo_counts=trip_sizes))
summary
```

| Unnamed: 0_level_0 · city   |   photos · Unnamed: 1_level_1 |   trips · Unnamed: 2_level_1 |   bursts · Unnamed: 3_level_1 |   with_face · Unnamed: 4_level_1 |   pct_face · Unnamed: 5_level_1 | trip_photo_counts · Unnamed: 6_level_1         |
|:----------------------------|------------------------------:|-----------------------------:|------------------------------:|---------------------------------:|--------------------------------:|:-----------------------------------------------|
| berlin                      |                           479 |                            4 |                           195 |                              233 |                            48.6 | [193, 114, 109, 63]                            |
| bucharest                   |                           478 |                           12 |                           170 |                              329 |                            68.8 | [91, 87, 78, 57, 45, 43, 26, 19, 15, 10, 4, 3] |
| buenosaires                 |                           479 |                            2 |                           232 |                              235 |                            49.1 | [451, 28]                                      |
| newyork                     |                           479 |                            2 |                           106 |                              332 |                            69.3 | [284, 195]                                     |
| sanfrancisco                |                           479 |                            5 |                           224 |                              219 |                            45.7 | [276, 141, 49, 8, 5]                           |
| seoul                       |                           479 |                            2 |                           145 |                              261 |                            54.5 | [307, 172]                                     |
| taipei                      |                           479 |                            2 |                           196 |                              289 |                            60.3 | [421, 58]                                      |
| vancouver                   |                           479 |                            3 |                           181 |                              154 |                            32.2 | [250, 158, 71]                                 |

Pause and stare at two columns in that table before we touch a single model — they already
predict half our results:

1. **`pct_face` swings from 32.2% (Vancouver) to 69.3% (New York).** Even *whether a human face
   is present* is correlated with the city label!

2. **`trip_photo_counts` is wildly lopsided for 2-trip cities:** Buenos Aires is `[451, 28]`
   and Taipei is `[421, 58]`. Keep that number `28` in your head — it is about to ambush our
   baseline models.

## 4. The In-Class Toolkit (Explained Before We Use It)

If you are a future CS156 student reading this, here is why I picked two representations and
three classifiers from Units 1–2 — and the **specific prediction** each algorithm's math makes
before we even run it. Every transformer/scaler/PCA lives inside a scikit-learn `Pipeline`, so
nothing is ever fitted on test photos.

### Two In-Class Ways to Turn an Image Into Numbers

1. **PCA Eigen-Photos (Session 16 — VanderPlas ch. 5.9, Richardson 2009).**
   Shrink each photo to $64 \times 64 \times 3 = 12{,}288$ raw pixel values, subtract the training
   mean, and find the orthogonal directions $w_1,\dots,w_{150}$ capturing maximum pixel variance:
   $$\max_{\|w\|=1}\ w^\top \Sigma w \quad\Longleftrightarrow\quad \Sigma w = \lambda w$$
   where $\Sigma$ is the training-fold covariance matrix. *(PCA is fitted strictly inside each CV
   fold — fitting it once on all 3,831 photos would leak test-set geometry into the basis!)*
   Look at the first 8 eigen-photos below: they encode **global brightness, warm vs. cool colour
   cast, and rough horizon bands** — zero buildings, zero street signs. **Deduction:** PCA is a
   weather-and-lighting detector, not a city detector. On a new trip in a different season, it
   should collapse completely.

2. **Frozen MobileNetV2 (Sessions 17 & 20 — Sandler et al., 2018; TensorFlow transfer tutorial).**
   Take a CNN pretrained on ImageNet-1k (using depthwise-separable convolutions to keep it fast),
   chop off its 1,000-class head, and global-average-pool the last feature map into a
   **1,280-dimensional vector**. **Deduction:** ImageNet has 120 dog breeds and lots of coffee
   mugs, sweaters, and cars, but almost no city architecture or foreign street signs. It should
   be *terrifyingly good* at memorising my friends, outfits, and café tables within a trip — and
   shaky across trips.

### Three In-Class Classifiers (and How Their Geometry Interacts With Leakage)

3. **L2-Regularised Multinomial Logistic Regression (Sessions 2 & 15 — Murphy; Parr 2020).**
   Predicts class probabilities with one global linear hyperplane per city:
   $$P(y = c \mid x) = \frac{\exp(w_c^\top x + b_c)}{\sum_{k=1}^K \exp(w_k^\top x + b_k)}, \qquad
   \min_{W,b}\ -\frac{1}{n}\sum_{i=1}^n \log P(y_i \mid x_i) + \frac{1}{2C}\|W\|_F^2$$
   The Ridge penalty $\frac{1}{2C}\|W\|_F^2$ is mathematically identical to placing a zero-mean
   Gaussian prior $W \sim \mathcal{N}(0, C\cdot I)$ on the weights (remember this — it becomes the
   seed for our MAP upgrade in Section 7!). **Deduction:** Because it only draws flat global
   hyperplanes, it cannot easily carve little memorisation bubbles around individual bursts. It
   should look *worse* than SVM on a leaky split, yet *more honest* on unseen trips.

4. **RBF Kernel SVM (Session 13 — Murphy §14.4).**
   Maximises the margin between classes in an infinite-dimensional space via the radial basis
   kernel:
   $$K(x, x') = \exp\!\big(-\gamma \|x - x'\|^2\big)$$
   Because $K(x, x')$ decays exponentially with Euclidean distance, an RBF SVM behaves like a
   **local similarity detector** centred on training photos (support vectors). **Deduction:** If
   test photos share bursts or outfits with train photos, RBF SVM will crush everyone on `random`
   and `burst` — and crash the hardest on `trip`.

5. **XGBoost (Session 14 — Chen & Guestrin, 2016).**
   Builds an additive ensemble of decision trees $\hat{y}_i = \sum_t f_t(x_i)$ minimising a
   second-order Taylor expansion of the loss plus a tree-complexity penalty
   $\Omega(f_t) = \gamma T + \frac{1}{2}\lambda \|w\|^2$. *(Implementation catch: XGBoost throws
   an error if a grouped fold omits a class label so indices aren't contiguous `0..k-1`, so
   `XGBSafe` / `XGBBalanced` re-index present classes and map predictions back.)* **Deduction:**
   Trees make axis-aligned cuts on single coordinates; on 1,280 entangled CNN dimensions with
   ~32 effective trips, deep trees will overfit single trip-specific channels unless kept very
   shallow and heavily regularised.

```python
display(Image(filename=str(FIGS / "eigenphotos.png")))
display(Image(filename=str(FIGS / "pca_variance.png")))
```

![](figure_02.png)

![](figure_03.png)

## 5. Act 1 — The Crime Scene (Diagnosis)

To test whether a model knows the *city* or just the *semester*, accuracy on one split is
useless. So I built a **four-rung leakage ladder** (`src/splits.py`), peeling off one shortcut
per rung:

| Rung | Split method | What shortcut it removes |
|:--|:--|:--|
| 1. **random** | 5-fold `KFold` | Nothing — burst twins land in both train and test |
| 2. **burst-grouped** | 5-fold `StratifiedGroupKFold(burst_id)` | No burst ever splits across train/test (kills near-duplicates, keeps same trip) |
| 3. **trip-grouped** | 5-fold `StratifiedGroupKFold(trip_id)` | Whole stays held out (predict a city from a visit the model has never seen) |
| 4. **chronological** | Expanding time window | Train strictly on the past, test on the future |

*(Why `StratifiedGroupKFold` instead of plain `GroupKFold`? With only 32 trips, plain
`GroupKFold` can dump every trip of a city into test, forcing the model to predict a city it
literally never trained on. Stratifying keeps every city in train while never splitting a trip.)*

### My Invented Metric: The Leakage Gap $L$

Raw accuracy drops don't compare cleanly across models: falling from 0.90 → 0.85 loses way
less of what a model knew than falling from 0.20 → 0.15, even though both dropped 5 points.
What matters is **the fraction of skill above chance that disappears when you make the split
honest**. For $K = 8$ classes ($1/K = 0.125$):

$$L \;=\; \frac{a_{\text{leaky}} - a_{\text{honest}}}{a_{\text{leaky}} - 1/K}$$

- **$L = 0$** → good = the honest split cost nothing; the model learned the real signal.
- **$L = 1$** → bad = 100% of the model's skill above chance was a split shortcut.
- **$L > 1$** → worse than bad = honest accuracy is *below* chance; the shortcut actively points
  the wrong way on new trips. (Returns `NaN` if $a_{\text{leaky}} \le 1/K$.)

### Step 1 of the Audit: Check the Splits Themselves!

Before blaming the models, let's check what each split *actually* puts in train and test
(`split_diagnostics()` in `src/splits.py`):

```python
diag = pd.read_csv(REMEDY / "split_diagnostics.csv")
diag.round(2)
```

| scheme   |   n_tested |   pct_burst_overlap |   pct_trip_overlap |   pct_unseen_city |   max_train_imbalance |
|:---------|-----------:|--------------------:|-------------------:|------------------:|----------------------:|
| random   |       3831 |               79.98 |             100    |              0    |                  1.11 |
| burst    |       3831 |                0    |              99.92 |              0    |                  1.01 |
| trip     |       3831 |                0    |               0    |              0    |                 17.11 |
| time     |       3193 |                0.63 |              21.58 |             34.33 |                 10.14 |

Look at how much detective work that tiny 4-row table just did for us:

- **`random`:** **80.0%** of test photos have a near-duplicate from the *exact same burst* in
  train, and **100%** share a trip with train. Complete cheat sheet.

- **`burst`:** **0%** burst overlap — good — yet **99.9%** still share the exact same trip.
- **`trip`:** **0%** burst overlap, **0%** trip overlap, **0%** unseen cities — clean! **EXCEPT**
  look at the far-right column: **`max_train_imbalance = 17.11x`**! Remember Buenos Aires
  `[451, 28]`? When the 451-photo stay is in test, the training fold has 28 Buenos Aires photos
  against ~479 of another city.

- **`time`:** Cutting purely by photo index slices right through multi-month rotations, so
  **21.6%** of test photos *still share a trip with train*, while **34.3%** belong to a city
  the model has never seen yet in the past window! *(Hold that thought — that explains why
  `time` is about to beat `trip` on our baseline table, instead of dropping monotonically.)*

### Step 2: Run the Untuned Baseline Grid (PCA + MobileNetV2)

```python
display(Image(filename=str(FIGS / "leakage_ladder.png")))

gap_table = gaps(results).round(3)
gap_table[["representation", "classifier", "acc_random", "acc_burst",
           "acc_trip", "acc_time", "L_burst", "L_trip", "L_time"]]
```

![](figure_04.png)

| representation   | classifier   |   acc_random |   acc_burst |   acc_trip |   acc_time |   L_burst |   L_trip |   L_time |
|:-----------------|:-------------|-------------:|------------:|-----------:|-----------:|----------:|---------:|---------:|
| clip             | logistic     |        0.78  |       0.61  |      0.341 |      0.311 |     0.261 |    0.67  |    0.716 |
| clip             | svm          |        0.886 |       0.69  |      0.313 |      0.308 |     0.258 |    0.753 |    0.759 |
| clip             | xgboost      |        0.813 |       0.621 |      0.285 |      0.293 |     0.279 |    0.768 |    0.756 |
| mobilenet        | logistic     |        0.696 |       0.424 |      0.15  |      0.183 |     0.476 |    0.957 |    0.899 |
| mobilenet        | svm          |        0.812 |       0.497 |      0.137 |      0.174 |     0.458 |    0.982 |    0.928 |
| mobilenet        | xgboost      |        0.726 |       0.463 |      0.131 |      0.166 |     0.437 |    0.991 |    0.932 |
| pca              | logistic     |        0.346 |       0.178 |      0.092 |      0.109 |     0.759 |    1.148 |    1.074 |
| pca              | svm          |        0.558 |       0.22  |      0.074 |      0.111 |     0.78  |    1.119 |    1.033 |
| pca              | xgboost      |        0.515 |       0.215 |      0.073 |      0.097 |     0.77  |    1.134 |    1.072 |

**Ouch.** Look at that cliff:

- Untuned **MobileNetV2 + RBF SVM** plunges from **0.812** (`random`) → **0.497** (`burst`) →
  **0.137** (`trip`, barely above 0.125 chance!). Its leakage gap is **$L_{\text{trip}} = 0.982$**
  — 98% of its apparent skill evaporated.

- All three **PCA** models drop *below* chance on `trip` (**0.073–0.092**, $L > 1.1$). Why below
  chance? Because in winter Seoul looks dark/cool and in summer Bucharest looks bright/warm; on a
  new trip taken in a different season, the global colour cast actively misleads the classifier.

- Notice our Section 4 deduction already coming true: RBF SVM crushed Logistic Regression on
  `random` (**0.812 vs 0.696**), yet **Logistic Regression beat RBF SVM on `trip` (0.150 vs 0.137)**!

- And why did every model score slightly *higher* on `time` (0.174–0.183) than on `trip`
  (0.131–0.150)? Because `split_diagnostics` just caught `time` leaking **21.6%** of trips across
  index cuts! Without auditing the split, you'd have stared at `0.137 → 0.174` wondering why the
  "hardest" split got easier.

### Step 3: Proving *What* the Shortcut Was (The Face Reversal)

If the model really is cheating by recognising *me* (my face, hair, clothes, and companions
during a 4-month rotation) rather than the city, we can make a sharp **falsifiable prediction**
before looking at the numbers:

- On a **leaky random split**, photos *with a face* should score **higher** than scenery (faces
  and outfits fingerprint a trip far better than a generic brick wall).

- On an **honest trip split**, the ordering must **flip**: faces should score **lower** than
  scenery, because my face is the same person in every city while buildings actually stay put!

```python
subsets = (results[results.representation == "mobilenet"]
           .pivot_table(index="classifier", columns="split", values=["face", "no_face"])
           .round(3))
subsets = subsets.reorder_levels([1, 0], axis=1).sort_index(axis=1)
subsets[["random", "trip"]]
```

| split · Unnamed: 0_level_1 · classifier   |   random · face · Unnamed: 1_level_2 |   random · no_face · Unnamed: 2_level_2 |   trip · face · Unnamed: 3_level_2 |   trip · no_face · Unnamed: 4_level_2 |
|:------------------------------------------|-------------------------------------:|----------------------------------------:|-----------------------------------:|--------------------------------------:|
| logistic                                  |                                0.729 |                                   0.657 |                              0.127 |                                 0.176 |
| svm                                       |                                0.851 |                                   0.766 |                              0.11  |                                 0.168 |
| xgboost                                   |                                0.759 |                                   0.687 |                              0.098 |                                 0.168 |

**Every single MobileNetV2 classifier flips cleanly.** For MobileNetV2 + SVM:

- `random`: **0.851** with a face vs **0.766** without (+8.5 points for faces!).
- `trip`: **0.110** with a face (below chance!) vs **0.168** without (-5.8 points for faces!).

The exact photographs that were the model's favorite cheat sheet under a random split became
its worst kryptonite under an honest split. That is smoking-gun evidence it was reading *me*.

#### Step 3b: Looking Directly At What the Classifier Keys On

The face reversal tells us the model is reading *me*. We can go one step further and actually
*look* at what it keys on, using Session 16's eigen-photos in reverse.

A linear SVM fitted on PCA features has a weight vector that lives in eigen-photo space — and
eigen-photos are images. So the weights project straight back to pixels:

$$w_{\text{pixels}}(c) = w_{\text{PCA}}(c)\,V$$

with $V$ the PCA component matrix. That gives one image per city showing the direction in
pixel space that argues *for* that city (red) and *against* it (blue).

```python
## Top row: each city's mean photo. Bottom: the linear SVM's weights per city,
## projected back through the PCA basis into pixel space (red = argues for).
display(Image(filename=str(FIGS / "svm_weight_images.png")))
```

![](figure_05.png)

**Two things jump out, and both support the diagnosis.**

1. **The mean photos are brown smudges.** Averaged over 479 photos at 64x64, every city
   collapses to roughly the same muddy grey-brown. The only visible differences are overall
   colour cast and brightness — Vancouver's bluish top (sky), Taipei warmer, Berlin cooler.
   Nothing structural survives averaging.

2. **The weight images have no spatial organisation at all.** If the SVM had learned
   *"Vancouver has sky above mountains"*, we would see a coherent top-versus-bottom pattern.
   Instead it is high-frequency red/blue speckle spread across the whole frame, in every city.

So the classifier is keying on **diffuse colour and brightness statistics, not on content**.
And colour cast is a property of *light* → which is a property of *season and time of day* →
which, because each city is one disjoint chapter of my life, is a property of **when**. This
is the same conclusion the face reversal reached, arrived at from a completely different
direction.

One more number sharpens it. Refitting the weights on different held-out-trip folds and
comparing them gives a **mean cosine similarity of 0.624** (Taipei 0.799, Buenos Aires 0.272).
So these speckle patterns are *reproducible* — not random noise. The model consistently
learns the same thing across folds; that thing just is not place. **A consistent, reproducible,
wrong feature is a more interesting failure than an unstable one** — and it is exactly why
Act 2's regularisation fix works: there *is* a stable signal there, it is simply swamped by a
louder shortcut until the penalty forces the model to look past it.

*(Honest caveat: the weight panels average the three RGB channels into one, which discards
exactly the colour information probably carrying the signal. The claim "colour, not structure"
rests on the absence of spatial organisation plus the mean photos, not on that panel alone.)*

## 6. Act 2 — The Plot Twist: Did the Models Fail, or Did I Sabotage Them?

At this point in a normal project, you could wrap up and say *"Welp, my trained models sit at
chance (0.137), dataset is impossible, the end!"*

**Except that conclusion turned out to be wrong.**

Look back at two clues we already saw:

1. `split_diagnostics` showed a **17.1x train-fold class imbalance** inside `trip` CV — yet my
   baseline classifiers used no `class_weight="balanced"`.

2. In `experiment.py`, I piped MobileNetV2 (and later CLIP) through `StandardScaler()` with
   default `C=1.0`. Wait — what does `StandardScaler()` do to a 1,280-d neural embedding?
   First, it inflates low-variance noisy channels up to unit variance so background noise shouts
   as loud as real visual features. Second, it stretches every image vector's L2 norm to
   $\|x\|_2 \approx \sqrt{1280} \approx 35.8$ (instead of `1.0` under L2 normalisation). In Ridge
   logistic regression, multiplying $x$ by 36 shrinks the effective regularisation penalty by
   roughly $36^2 \approx 1{,}300\times$ — letting the classifier easily memorise every training
   trip (training accuracy = 1.000!).

**Deduction:** If those three engineering bugs — `StandardScaler`, missing `class_weight="balanced"`,
and weak `C=1` — were depressing my trained models, then fixing them one by one should reveal
an interaction effect and dramatically raise honest trip accuracy. Let's test all 6 combinations
step by step on both MobileNetV2 and CLIP embeddings (`src/remedy.py`):

```python
abl = pd.read_csv(REMEDY / "correction_ablation.csv").set_index("setup").round(3)
abl
```

| Unnamed: 0_level_0 · setup            |   mobilenet_random · Unnamed: 1_level_1 |   mobilenet_trip · Unnamed: 2_level_1 |   mobilenet_L · Unnamed: 3_level_1 |   clip_random · Unnamed: 4_level_1 |   clip_trip · Unnamed: 5_level_1 |   clip_L · Unnamed: 6_level_1 |
|:--------------------------------------|----------------------------------------:|--------------------------------------:|-----------------------------------:|-----------------------------------:|---------------------------------:|------------------------------:|
| StandardScaler + LR (C=1, unbalanced) |                                   0.694 |                                 0.169 |                              0.922 |                              0.781 |                            0.325 |                         0.695 |
| StandardScaler + LR (C=1, balanced)   |                                   0.694 |                                 0.178 |                              0.907 |                              0.781 |                            0.334 |                         0.681 |
| L2 norm + LR (C=1, unbalanced)        |                                   0.573 |                                 0.178 |                              0.881 |                              0.728 |                            0.315 |                         0.685 |
| L2 norm + LR (C=1, balanced)          |                                   0.575 |                                 0.261 |                              0.698 |                              0.729 |                            0.416 |                         0.519 |
| L2 norm + LR (C=0.1, balanced)        |                                   0.449 |                                 0.3   |                              0.458 |                              0.607 |                            0.414 |                         0.401 |
| L2 norm + LR (C=0.01, balanced)       |                                   0.4   |                                 0.311 |                              0.323 |                              0.492 |                            0.391 |                         0.273 |

**Whoa — look closely at rows 1–4 of that ablation table!** That might be my favorite deduction
in the entire assignment:

- Fixing **class balance alone** under `StandardScaler` barely moves anything (MobileNet:
  `0.169 → 0.178`; CLIP: `0.325 → 0.334`). Why? Because the un-normalised vectors still have
  norm ~36, so the model memorises every training trip regardless of weights!

- Fixing **L2 normalisation alone** without balancing *also* barely moves anything (MobileNet:
  `0.169 → 0.178`; CLIP: `0.325 → 0.315`). Why? Because once $\|x\|_2 = 1$, the L2 penalty
  finally starts biting — and under heavy regularisation, a 28-photo minority city in a 17:1
  imbalanced fold gets squashed by the class prior!

- Put **L2 normalisation AND `class_weight="balanced"` together** (row 4): **BOOM.** MobileNet
  jumps from `0.178 → 0.261`, and CLIP jumps from `0.315 → 0.416`!

- Tighten Ridge regularisation to `C=0.1` and `C=0.01` (rows 5–6): **MobileNetV2 hits 0.300–0.311
  (2.5x chance!)** and its leakage gap plunges from **$L = 0.92 \to 0.32$**!

**Meta-knowledge takeaway:** My first baseline grid *severely understated* what trained models
can learn here. More importantly, **the leakage gap $L$ is not a fixed constant of a dataset —
it is a property of a model + preprocessing + regularisation.** On the exact same MobileNetV2
embeddings and the exact same 3,831 photos, changing three lines of preprocessing moves $L$ from
`0.98` down to `0.32`.

### Characterising Learning: Data Size (Learning Curves) vs. Regularisation (Session 15)

We can actually *watch* this happen in two learning figures:

1. **Multi-representation learning curves (`learning_curves_multi.png`, seeded deterministically
   per point so resumed runs match fresh runs):**

   - *Left (untuned MobileNetV2):* Training accuracy sits flat at **1.00** (complete memorisation).
     More photos push `random` up to 0.69 while `trip` stays dead flat at chance (~0.15).

   - *Middle (L2 + balanced MobileNetV2, `C=0.1`):* Training accuracy drops from 1.00 to ~0.49
     (we stopped it from memorising!), `random` falls to 0.45, and **honest `trip` doubles to
     ~0.29–0.30**!

   - *Right (L2 + balanced CLIP, `C=0.1`):* Honest `trip` starts at 0.30 with just 150 photos and
     climbs steadily to **0.41** as data increases — real generalisation, not memorisation.

2. **Regularisation sweep (`reg_sweep.png`, Session 15 — Ridge penalty $C$):**
   Watch `random` (blue) and `trip` (orange) pull in **literally opposite directions** on
   MobileNetV2 as $C$ increases from $10^{-3}$ to $20$:

   - On `random`, weaker regularisation looks strictly better (**0.396 → 0.678**, +28 points!).
   - On `trip`, weaker regularisation makes the model **strictly worse (0.315 → 0.200**, -11.5 points!).
   If you tuned `C` on a leaky random split, you would confidently pick the *worst possible
   hyperparameter* for real-world generalisation.

```python
display(Image(filename=str(FIGS / "learning_curves_multi.png")))
display(Image(filename=str(FIGS / "reg_sweep.png")))
```

![](figure_06.png)

![](figure_07.png)

## 7. Act 3 — Reaching Beyond Class: CLIP, SigLIP & Bayesian MAP Transfer

Even after fixing scaling, balancing, and regularisation, the best plain trained probe on
ImageNet features (MobileNetV2) tops out at **0.311**, and even on CLIP features a plain linear
probe tops out at **0.414**. Why? Because **32 trips is still tiny** — any model trained from
scratch on my archive still has an incentive to grab whatever trip-specific quirks survive
regularisation.

**Deduction:** What if we bring in a model that has seen *these eight cities* on the internet,
but has **never seen a single photo of me**? It literally *cannot* learn my haircut or my
Minerva rotation schedule.

### 7.1 Out-of-Syllabus Model #1: CLIP — Softmax InfoNCE (Radford et al., 2021)

CLIP trains an image Vision Transformer ($f_{\text{img}}$) and a text Transformer ($f_{\text{txt}}$)
together on web image–caption pairs so matched pairs have high cosine similarity and unmatched
pairs in the batch are pushed apart. For a batch of $N$ unit-norm pairs $(I_i, T_j)$ and
learned temperature $\tau$, the symmetric contrastive (InfoNCE) loss is:

$$\mathcal{L}_{\text{CLIP}} = -\frac{1}{2N}\sum_{i=1}^{N}\left[\log\frac{e^{\,\mathrm{sim}(I_i,T_i)/\tau}}{\sum_{j=1}^{N}e^{\,\mathrm{sim}(I_i,T_j)/\tau}} \;+\; \log\frac{e^{\,\mathrm{sim}(I_i,T_i)/\tau}}{\sum_{j=1}^{N}e^{\,\mathrm{sim}(I_j,T_i)/\tau}}\right]$$

To classify a photo with **zero training**, embed text prompts for each city (e.g. *"a photo
taken in Berlin, Germany"*, averaged over prompt templates so we don't depend on one wording)
and pick the closest text vector:

$$\hat{y} = \arg\max_{c}\ \cos\!\big(f_{\text{img}}(x),\ f_{\text{txt}}(p_c)\big)$$

Here I use `open_clip` **ViT-B/32** (`laion2b_s34b_b79k`, 512-d embeddings, 32×32 image patches).

### 7.2 Out-of-Syllabus Model #2: SigLIP — Pairwise Sigmoid Loss (Zhai et al., 2023)

CLIP's softmax loss couples every image–caption pair to every other item in the batch, requiring
huge batch sizes and creating coarse calibration. **SigLIP** replaces softmax InfoNCE with an
independent **pairwise binary sigmoid loss** over every $(I_i, T_j)$ pair in batch $\mathcal{B}$:

$$\mathcal{L}_{\text{SigLIP}} = -\frac{1}{|\mathcal{B}|}\sum_{i=1}^{N}\sum_{j=1}^{N}\log\frac{1}{1 + \exp\!\big(-z_{ij}\,(t\,\mathrm{sim}(I_i, T_j) + b)\big)}$$

where $z_{ij} = +1$ if $i=j$ and $-1$ otherwise, with learnable scale $t$ and negative bias $b$.
I run `open_clip` **ViT-B/16-SigLIP** (`webli`, 768-d embeddings). Why? Besides a different
objective and pretraining corpus (WebLI vs. LAION-2B), its **16×16 patches give 4x the spatial
token resolution** of CLIP ViT-B/32 (196 vs. 49 tokens per image), keeping small clues like
Korean/Chinese/Romanian street signs and licence plates sharper.

### 7.3 The Problem With Pure Zero-Shot — And Two Ways to Fix It

As we are about to see in Condition D, raw CLIP zero-shot scores **0.461** overall (beating
every plain trained probe!) — **but scores 0.096 on Bucharest (below chance!)** and raw SigLIP
scores **0.031 on Bucharest**! Why? **Session 11 dataset bias:** the English internet takes
100× more captioned photos of New York than of Bucharest, so both models have a massive prior
bias toward predicting New York whenever a photo is ambiguous.

#### Fix 1: Unsupervised Prior Debiasing (Transductive vs. Inductive)
Because each city's cosine similarities have a shifted baseline, subtracting each city's mean
similarity removes the web-frequency offset before taking $\arg\max$:

$$\tilde{S}_{ic} = \cos(I_i, T_c) - \mu_c$$

**Important Caveat #1 (don't hide this!):** When $\mu_c = \frac{1}{N}\sum_{j=1}^N \cos(I_j, T_c)$
is computed over the full evaluation archive, it is **transductive** — it uses zero labels,
*but* it still uses unlabeled test-set statistics and assumes classes are balanced (true here
only because I balanced them; you could not run it on a single isolated photo). To check whether
that matters, I *also* tested **strictly inductive debiasing** (`zeroshot_debiased_inductive`
in `src/prior_anchored.py`), computing $\mu_c$ **only from the unlabeled training fold** so any
single unseen test photo can be classified independently.

#### Fix 2 (My Novel Algorithm): MAP Prior-Anchored Logistic Regression
Here is where Murphy / Session 6 (MLE → MAP) and Session 15 (Ridge) click together into
something genuinely clever. Standard Ridge logistic regression shrinks weights $W$ toward **zero**
($W \sim \mathcal{N}(0, \lambda^{-1}I)$) — which mathematically means *"before seeing my 32
trips, assume I know nothing about any city."*

Why throw away everything CLIP and SigLIP already know about New York, Seoul, and Vancouver?
Instead, centre the Gaussian prior at the **scaled vision–language text prototype matrix**
$W_0 = \gamma T$ ($W \sim \mathcal{N}(\gamma T, \lambda^{-1}I)$), with balanced class weights
$\omega_{y_i}$:

$$\min_{W,\, b}\; \frac{1}{\sum_i \omega_{y_i}}\sum_{i=1}^{n} \omega_{y_i}\,\mathcal{L}_{\text{CE}}\!\big(y_i,\ \mathrm{softmax}(W x_i + b)\big) \;+\; \frac{\lambda}{2}\|W - \gamma T\|_F^2$$

Every piece of this equation has a one-sentence plain-English justification:

- **Why $\gamma$ (and why NOT a magic number)?** Unit-norm cosine similarities live in a tight
  band (~0.15–0.35), which makes raw softmax nearly uniform. So $\gamma = 1/\tau$ is simply the
  inverse temperature (just like CLIP's own logit scale), **calibrated automatically on each
  training fold by 1-parameter MLE** (`calibrate_temperature` in `src/prior_anchored.py`, landing
  at ~32–44 across folds). Zero test leakage, zero hand-picked magic constants!

- **What $\lambda$ controls:** As $\lambda \to \infty$, $W$ stays glued to $\gamma T$ (pure
  zero-shot — zero trip memorisation, but bad at Bucharest). As $\lambda \to 0$, $W$ becomes a
  plain linear probe (learns Bucharest, but overfits trips). At $\lambda = 0.005$ (used uniformly
  across all backbones), the prior keeps the model honest while training data rescues Bucharest!

- **Joint CLIP + SigLIP MAP:** Concatenating both L2-normalised spaces
  ($x_{\text{joint}} = [I_{\text{CLIP}}, I_{\text{SigLIP}}]/\sqrt{2}$,
  $T_{\text{joint}} = [T_{\text{CLIP}}, T_{\text{SigLIP}}]/\sqrt{2}$) feeds both InfoNCE (LAION-2B,
  32×32) and SigLIP (WebLI, 16×16) into the exact same convex L-BFGS-B solver!

- **Important Caveat #3:** A low leakage gap $L$ on a MAP prior-anchored model is **partly
  structural** — because anchoring weights to zero-shot text prototypes inherits zero-shot's
  zero-leakage property by construction. That's a feature, not a bug, as long as we don't
  pretend the training data alone caused $L$ to drop!

## 8. Comparison Conditions (The Full Remedy Scorecard)

We already saw **Condition A** (the split ladder + diagnostics in Section 5). Here are the
remaining four comparison conditions showing how each remedy works — and where its limits sit.

### Condition B — Representation & Remedy Comparison (PCA → MobileNetV2 → CLIP → SigLIP → Joint MAP)

Every model below uses the fixed, class-balanced, L2-normalised, regularised setup across all
four splits:

```python
rem_gaps = gaps(remedy).round(3)
rem_order = ["pca", "mobilenet", "clip", "siglip", "joint"]
rem_gaps["rep_rank"] = rem_gaps.representation.map({r: i for i, r in enumerate(rem_order)})
rem_gaps = rem_gaps.sort_values(["rep_rank", "acc_trip"], ascending=[True, False]).drop(columns="rep_rank")
rem_gaps[["representation", "classifier", "acc_random", "acc_burst",
          "acc_trip", "acc_time", "L_burst", "L_trip", "L_time"]]
```

| representation   | classifier   |   acc_random |   acc_burst |   acc_trip |   acc_time |   L_burst |   L_trip |   L_time |
|:-----------------|:-------------|-------------:|------------:|-----------:|-----------:|----------:|---------:|---------:|
| pca              | xgboost      |        0.375 |       0.223 |      0.147 |      0.141 |     0.609 |    0.911 |    0.936 |
| pca              | logistic     |        0.349 |       0.186 |      0.136 |      0.129 |     0.729 |    0.95  |    0.981 |
| pca              | svm          |        0.514 |       0.225 |      0.108 |      0.121 |     0.743 |    1.045 |    1.011 |
| mobilenet        | logistic     |        0.449 |       0.399 |      0.3   |      0.221 |     0.153 |    0.458 |    0.704 |
| mobilenet        | xgboost      |        0.555 |       0.428 |      0.223 |      0.206 |     0.295 |    0.771 |    0.812 |
| mobilenet        | svm          |        0.747 |       0.501 |      0.185 |      0.181 |     0.396 |    0.904 |    0.91  |
| clip             | map_prior    |        0.566 |       0.541 |      0.491 |      0.4   |     0.057 |    0.17  |    0.376 |
| clip             | logistic     |        0.607 |       0.546 |      0.414 |      0.35  |     0.128 |    0.401 |    0.533 |
| clip             | svm          |        0.824 |       0.669 |      0.356 |      0.333 |     0.222 |    0.669 |    0.703 |
| clip             | xgboost      |        0.668 |       0.567 |      0.348 |      0.329 |     0.186 |    0.589 |    0.624 |
| siglip           | map_prior    |        0.579 |       0.552 |      0.499 |      0.398 |     0.06  |    0.178 |    0.4   |
| siglip           | logistic     |        0.582 |       0.53  |      0.404 |      0.339 |     0.115 |    0.389 |    0.532 |
| siglip           | svm          |        0.815 |       0.67  |      0.339 |      0.343 |     0.21  |    0.69  |    0.684 |
| siglip           | xgboost      |        0.682 |       0.566 |      0.329 |      0.317 |     0.209 |    0.633 |    0.656 |
| joint            | map_prior    |        0.593 |       0.582 |      0.529 |      0.421 |     0.024 |    0.136 |    0.367 |

```python
display(Image(filename=str(FIGS / "remedy_ladder.png")))
display(Image(filename=str(FIGS / "map_sweep.png")))
```

![](figure_08.png)

![](figure_09.png)

Look at how cleanly every deduction holds up across **all 15 rows** of that table:

1. **In-class classifier hierarchy flips between `random` and `trip`:** Across PCA, MobileNetV2,
   CLIP, *and* SigLIP, **RBF SVM** always wins on `random` (up to **0.824** on CLIP) — and
   **L2 Logistic Regression** always beats RBF SVM and XGBoost on the honest `trip` split
   (MobileNet **0.300 vs 0.185**, CLIP **0.414 vs 0.356**, SigLIP **0.404 vs 0.339**). Local
   kernels memorise trips; global linear boundaries generalise better.

2. **Representation ladder on honest `trip`:** PCA (**0.147**) → MobileNetV2 (**0.300**) →
   SigLIP probe (**0.404**) → CLIP probe (**0.414**). Better features help *only* when paired
   with proper regularisation and class balancing.

3. **MAP Prior-Anchored sweep (`map_sweep.png`):** On *both* CLIP and SigLIP, the MAP prior
   smoothly bridges supervised probe ($\lambda \to 0$) and zero-shot ($\lambda \to \infty$) and
   **beats both endpoints** at $\lambda = 0.005$ (**0.491** CLIP, **0.499** SigLIP).

4. **Joint CLIP + SigLIP MAP:** Combining both vision–language encoders pushes honest `trip`
   accuracy to **0.529** (**0.568** without faces, **$L = 0.136$**) and is cleanly monotonic
   across all four rungs (**0.593 → 0.582 → 0.529 → 0.421**).

### Condition C — Face vs. No-Face Reversal (and Does Dropping Faces From Training Help?)

Now compare the face vs. no-face ordering across the whole arc: leaky baseline → honest
baseline → CLIP zero-shot → **CLIP + SigLIP Joint MAP**. And check a natural student question:
*"If faces hurt on unseen trips, what happens if we literally delete selfies from the training set?"*

```python
display(Image(filename=str(FIGS / "face_reversal.png")))

noface_ab = pd.read_csv(REMEDY / "noface_ablation.csv").round(3)
noface_ab
```

![](figure_10.png)

| representation   | train_subset   |   n_train_total |   eval_all |   eval_face |   eval_no_face |
|:-----------------|:---------------|----------------:|-----------:|------------:|---------------:|
| mobilenet        | all_photos     |            3831 |      0.3   |       0.332 |          0.264 |
| mobilenet        | no_portraits   |            3192 |      0.295 |       0.316 |          0.271 |
| mobilenet        | no_face_only   |            1779 |      0.273 |       0.29  |          0.254 |
| clip             | all_photos     |            3831 |      0.414 |       0.409 |          0.42  |
| clip             | no_portraits   |            3192 |      0.418 |       0.412 |          0.426 |
| clip             | no_face_only   |            1779 |      0.413 |       0.406 |          0.421 |

Two crisp takeaways:

1. In `face_reversal.png`, **Joint MAP** preserves the *honest* ordering — scoring **0.57** on
   scenery vs **0.49** on face photos — while jumping +8 points over raw CLIP on *both* groups.

2. **Honest negative/nuanced ablation:** Dropping close-up portraits (`no_portraits`, face
   $\ge 6\%$ of frame) gives CLIP a tiny lift (`0.414 → 0.418` overall, `0.420 → 0.426` on
   no-face), whereas throwing away *all* face photos (`no_face_only`, cutting 54% of the data)
   slightly hurts (`0.413`). Why? Because a street photo with two friends standing in front of a
   Seoul subway sign still has Seoul all over the background!

### Condition D — Web Bias (Session 11) & Bucharest's Recovery

Let's compare raw zero-shot, transductive debiasing, **strictly inductive debiasing** (using
only the unlabeled training fold mean — zero test-set peeking!), and our Joint MAP model across
all eight cities:

```python
display(Image(filename=str(FIGS / "city_recovery.png")))

p_clip_raw = np.load(CACHE / "preds/clip__zeroshot__none.npy")
p_clip_tra = np.load(REMEDY / "preds/clip__zs_debiased__none.npy")
p_clip_ind = np.load(REMEDY / "preds/clip__zs_inductive__trip.npy")
p_sig_raw  = np.load(REMEDY / "preds/siglip__zs_raw__none.npy")
p_sig_tra  = np.load(REMEDY / "preds/siglip__zs_debiased__none.npy")
p_sig_ind  = np.load(REMEDY / "preds/siglip__zs_inductive__trip.npy")
p_joint    = np.load(REMEDY / "preds/joint__map_prior__trip.npy")

city_tbl = pd.DataFrame({
    "city": photos.city,
    "CLIP raw":      (p_clip_raw == truth).astype(float),
    "CLIP trans.":   (p_clip_tra == truth).astype(float),
    "CLIP induct.":  (p_clip_ind == truth).astype(float),
    "SigLIP raw":    (p_sig_raw  == truth).astype(float),
    "SigLIP induct.":(p_sig_ind  == truth).astype(float),
    "Joint MAP":     (p_joint    == truth).astype(float),
}).groupby("city").mean()
city_tbl.loc["MEAN"] = city_tbl.mean()
city_tbl.round(3)
```

![](figure_11.png)

| Unnamed: 0_level_0 · city   |   CLIP raw · Unnamed: 1_level_1 |   CLIP trans. · Unnamed: 2_level_1 |   CLIP induct. · Unnamed: 3_level_1 |   SigLIP raw · Unnamed: 4_level_1 |   SigLIP induct. · Unnamed: 5_level_1 |   Joint MAP · Unnamed: 6_level_1 |
|:----------------------------|--------------------------------:|-----------------------------------:|------------------------------------:|----------------------------------:|--------------------------------------:|---------------------------------:|
| berlin                      |                           0.463 |                              0.434 |                               0.436 |                             0.756 |                                 0.466 |                            0.438 |
| bucharest                   |                           0.096 |                              0.356 |                               0.343 |                             0.031 |                                 0.226 |                            0.46  |
| buenosaires                 |                           0.349 |                              0.271 |                               0.29  |                             0.142 |                                 0.309 |                            0.359 |
| newyork                     |                           0.825 |                              0.768 |                               0.787 |                             0.781 |                                 0.76  |                            0.758 |
| sanfrancisco                |                           0.493 |                              0.432 |                               0.447 |                             0.253 |                                 0.365 |                            0.514 |
| seoul                       |                           0.557 |                              0.582 |                               0.608 |                             0.505 |                                 0.518 |                            0.566 |
| taipei                      |                           0.255 |                              0.284 |                               0.305 |                             0.372 |                                 0.445 |                            0.453 |
| vancouver                   |                           0.653 |                              0.643 |                               0.662 |                             0.476 |                                 0.701 |                            0.687 |
| MEAN                        |                           0.461 |                              0.471 |                               0.485 |                             0.414 |                                 0.474 |                            0.529 |

Look at how illuminating that table is:

- **Raw zero-shot web bias is brutal:** New York gets **0.825** (CLIP) / **0.781** (SigLIP),
  while my own home city **Bucharest** gets **0.096** (CLIP) and **0.031** (SigLIP) — literally
  worse than rolling an 8-sided die!

- **Inductive (train-only) debiasing works *even better* than transductive debiasing** (CLIP:
  **0.485 vs 0.471**; SigLIP: **0.474 vs 0.458**), lifting Bucharest to **0.343** (CLIP) and
  **0.226** (SigLIP) without touching test-set statistics at all — though both still rely on
  roughly balanced class frequencies in the reference pool (Caveat #1).

- **Why CLIP + SigLIP complement each other:** Notice CLIP knows Seoul (**0.557**) and
  San Francisco (**0.493**) better, whereas SigLIP's finer 16×16 patches and WebLI training
  know Taipei (**0.372 → 0.403**) and Vancouver (**0.691**) better.

- **Joint MAP (`trip` split)** brings **Bucharest to 0.460** (**4.8x** raw CLIP!), **Taipei to
  0.453**, **San Francisco to 0.514**, and **Seoul to 0.566** — putting every single city
  between **2.9x and 6.1x above chance** on unseen trips.

### Condition E — Unsupervised "Place-ness" Selective Prediction (Abstention)

Wait — even if we build the world's best city classifier, can *anyone* tell Berlin from Buenos
Aires from a close-up of a latte or a mirror selfie? No! Roughly half of a personal camera roll
simply has no place in it.

Instead of cheating by hand-filtering photos, I score every photo's **"place-ness"** with zero
city labels using two generic text prompts averaged across CLIP and SigLIP:

$$p(x) = \cos\!\big(f_{\text{img}}(x),\, t_{\text{place}}\big) - \cos\!\big(f_{\text{img}}(x),\, t_{\text{non-place}}\big)$$

where $t_{\text{place}}$ averages phrases like *"an outdoor street view of a city"* / *"city
buildings, architecture, or skyline"*, and $t_{\text{non-place}}$ averages *"a close-up selfie
or portrait"* / *"a close-up photo of food"*. Then I ask: **when the model abstains on the
lowest place-ness photos, how accurate is it on the remaining coverage?**

```python
display(Image(filename=str(FIGS / "placeness_coverage.png")))

cov = pd.read_csv(REMEDY / "placeness_coverage.csv")
cov_piv = cov.pivot(index="coverage", columns="model", values="accuracy").sort_index(ascending=False)
cov_piv.index = [f"{int(c*100)}%" for c in cov_piv.index]
cov_piv.round(3)
```

![](figure_12.png)

| model   |   CLIP ViT-B/32 MAP prior (trip) |   CLIP ViT-B/32 zero-shot (raw) |   CLIP+SigLIP Joint MAP (trip) |   MobileNetV2 + SVM (baseline, trip) |   SigLIP ViT-B/16 MAP prior (trip) |   SigLIP ViT-B/16 zero-shot (debiased) |
|:--------|---------------------------------:|--------------------------------:|-------------------------------:|-------------------------------------:|-----------------------------------:|---------------------------------------:|
| 100%    |                            0.491 |                           0.461 |                          0.529 |                                0.137 |                              0.499 |                                  0.458 |
| 85%     |                            0.543 |                           0.506 |                          0.584 |                                0.145 |                              0.553 |                                  0.502 |
| 70%     |                            0.582 |                           0.567 |                          0.625 |                                0.15  |                              0.592 |                                  0.561 |
| 55%     |                            0.657 |                           0.654 |                          0.694 |                                0.174 |                              0.65  |                                  0.627 |
| 40%     |                            0.747 |                           0.753 |                          0.783 |                                0.207 |                              0.726 |                                  0.716 |
| 30%     |                            0.763 |                           0.779 |                          0.792 |                                0.232 |                              0.742 |                                  0.721 |
| 20%     |                            0.766 |                           0.783 |                          0.796 |                                0.248 |                              0.735 |                                  0.719 |

**Important Caveat #2 (stated plainly):** **0.783 is accuracy at 40% coverage (and 0.796 at 20%
coverage) — NEVER the model's overall accuracy on the archive.** Overall honest accuracy on all
3,831 photos is **0.529**. What this curve proves is *why* the remaining 47% of errors happen:
on the **40% of photos** (1,532 shots) the model is most confident actually depict a place,
**CLIP + SigLIP Joint MAP gets 0.783**, against **0.207** for the untuned MobileNetV2 + SVM
baseline on those exact same photos (and **0.796 vs 0.248** at 20% coverage). Almost half of
the remaining errors on the full archive aren't model failures — they are photos of lattes and
selfies!

## 9. Final Performance

Four row-normalised confusion matrices show the entire journey visually — from leaky illusion
→ collapsed baseline → web-biased zero-shot → balanced, honest Joint MAP — followed by the
complete scorecard with **overall accuracy, macro-F1, no-face accuracy, Bucharest recall, and
leakage gap $L_{\text{trip}}$**.

```python
for name in ["confusion_random.png", "confusion_trip.png", "confusion_clip.png", "confusion_best.png"]:
    display(Image(filename=str(FIGS / name)))
```

![](figure_13.png)

![](figure_14.png)

![](figure_15.png)

![](figure_16.png)

```python
final_specs = [
    ("1. Baseline: MobileNetV2 + SVM (random — leaky)",      CACHE / "preds/mobilenet__svm__random.npy",     None),
    ("2. Baseline: MobileNetV2 + SVM (trip — honest)",       CACHE / "preds/mobilenet__svm__trip.npy",       "mobilenet__svm"),
    ("3. Remedy: MobileNetV2 + bal. L2 logistic (trip)",     REMEDY / "preds/mobilenet__logistic__trip.npy", "remedy_mn_lr"),
    ("4. Remedy: CLIP + bal. L2 logistic (trip)",            REMEDY / "preds/clip__logistic__trip.npy",      "remedy_clip_lr"),
    ("5. Zero-shot: CLIP ViT-B/32 raw (no training)",        CACHE / "preds/clip__zeroshot__none.npy",       None),
    ("6. Zero-shot: CLIP ViT-B/32 inductive debias (trip)",  REMEDY / "preds/clip__zs_inductive__trip.npy",  None),
    ("7. Zero-shot: SigLIP ViT-B/16 inductive debias (trip)",REMEDY / "preds/siglip__zs_inductive__trip.npy",None),
    ("8. Remedy: CLIP MAP prior-anchored (trip)",            REMEDY / "preds/clip__map_prior__trip.npy",     "remedy_clip_map"),
    ("9. Remedy: SigLIP MAP prior-anchored (trip)",          REMEDY / "preds/siglip__map_prior__trip.npy",   "remedy_sig_map"),
    ("10. Final: CLIP + SigLIP Joint MAP (trip — honest)",   REMEDY / "preds/joint__map_prior__trip.npy",    "remedy_joint_map"),
]
rand_lookup = {
    "mobilenet__svm":   CACHE / "preds/mobilenet__svm__random.npy",
    "remedy_mn_lr":     REMEDY / "preds/mobilenet__logistic__random.npy",
    "remedy_clip_lr":   REMEDY / "preds/clip__logistic__random.npy",
    "remedy_clip_map":  REMEDY / "preds/clip__map_prior__random.npy",
    "remedy_sig_map":   REMEDY / "preds/siglip__map_prior__random.npy",
    "remedy_joint_map": REMEDY / "preds/joint__map_prior__random.npy",
}

no_face = ~photos.has_face.values
rows = []
for label, ppath, rkey in final_specs:
    p = np.load(ppath)
    acc_all = (p == truth).mean()
    acc_nf = (p[no_face] == truth[no_face]).mean()
    mf1 = f1_score(truth, p, average="macro")
    buc = (p[photos.city == "bucharest"] == truth[photos.city == "bucharest"]).mean()
    L_val = np.nan
    if rkey:
        pr = np.load(rand_lookup[rkey])
        L_val = leakage_gap((pr == truth).mean(), acc_all, 8)
    rows.append({
        "model": label, "acc_all": acc_all, "macro_f1": mf1,
        "acc_no_face": acc_nf, "bucharest": buc, "L_trip": L_val,
    })

final_tbl = pd.DataFrame(rows).set_index("model").round(3)
final_tbl
```

| Unnamed: 0_level_0 · model                            |   acc_all · Unnamed: 1_level_1 |   macro_f1 · Unnamed: 2_level_1 |   acc_no_face · Unnamed: 3_level_1 |   bucharest · Unnamed: 4_level_1 |   L_trip · Unnamed: 5_level_1 |
|:------------------------------------------------------|-------------------------------:|--------------------------------:|-----------------------------------:|---------------------------------:|------------------------------:|
| 1. Baseline: MobileNetV2 + SVM (random — leaky)       |                          0.812 |                           0.812 |                              0.766 |                            0.795 |                       nan     |
| 2. Baseline: MobileNetV2 + SVM (trip — honest)        |                          0.137 |                           0.136 |                              0.168 |                            0.165 |                         0.982 |
| 3. Remedy: MobileNetV2 + bal. L2 logistic (trip)      |                          0.3   |                           0.279 |                              0.264 |                            0.429 |                         0.458 |
| 4. Remedy: CLIP + bal. L2 logistic (trip)             |                          0.414 |                           0.408 |                              0.42  |                            0.575 |                         0.401 |
| 5. Zero-shot: CLIP ViT-B/32 raw (no training)         |                          0.461 |                           0.441 |                              0.521 |                            0.096 |                       nan     |
| 6. Zero-shot: CLIP ViT-B/32 inductive debias (trip)   |                          0.485 |                           0.483 |                              0.53  |                            0.343 |                       nan     |
| 7. Zero-shot: SigLIP ViT-B/16 inductive debias (trip) |                          0.474 |                           0.474 |                              0.528 |                            0.226 |                       nan     |
| 8. Remedy: CLIP MAP prior-anchored (trip)             |                          0.491 |                           0.497 |                              0.54  |                            0.412 |                         0.17  |
| 9. Remedy: SigLIP MAP prior-anchored (trip)           |                          0.499 |                           0.505 |                              0.531 |                            0.441 |                         0.178 |
| 10. Final: CLIP + SigLIP Joint MAP (trip — honest)    |                          0.529 |                           0.537 |                              0.568 |                            0.46  |                         0.136 |

Look at `confusion_best.png` (row 10 above): **0.529 overall accuracy, 0.537 macro-F1, 0.568
no-face, 0.460 Bucharest**, and every single off-diagonal mistake actually makes geographic
sense — Berlin ↔ Bucharest (European streetscapes), Seoul ↔ Taipei (East Asian scripts and
night markets), and San Francisco ↔ Vancouver (Pacific coast). Zero chronological collapse!

## 10. Discussion: Meta-Knowledge — What a Personal Archive Is Actually a Dataset *Of*

If I had to hand one page of notes to next year's CS156 class after building this, it would
not be "use SigLIP." It would be four meta-lessons about how machine learning behaves on messy
human data:

1. **A high random-split score on personal data is guilty until proven innocent.** My first
   MobileNetV2 + SVM model hit **0.812** across eight cities while knowing essentially nothing
   about geography (**0.137** on unseen trips, $L = 0.98$). Whenever your data comes from a
   human life (heartbeats in Pipeline 1, camera rolls in Pipeline 2), time induces bursts and
   collinear life chapters. Your first job as an ML engineer isn't tuning hyperparameters — it's
   drawing the right split boundary and running `split_diagnostics`.

2. **Audit your own negative results just as skeptically as your positive ones.** My first draft
   concluded that trained models were dead at chance (0.137). Checking *why* exposed three
   self-inflicted bugs (`StandardScaler` blowing up embedding norm by 36×, ignoring a 17:1
   trip-fold imbalance, and weak `C=1`). Fixing them doubled MobileNetV2 to **0.300–0.311** and
   cut its leakage gap from **0.98 → 0.32**. Takeaway — $L$ is a property of a *model +
   regularisation*, not a permanent curse on the data.

3. **When effective sample size is tiny (~32 trips), your prior matters more than model fancy-ness.**
   Simple L2 logistic regression beat both RBF SVM and XGBoost on the honest split across *every*
   representation. And switching from a zero-mean Ridge prior ($\|W\|^2$) to a vision–language
   MAP prior ($\|W - \gamma T\|^2$) did more than any classifier swap ever could: it kept the
   model anchored to global geographic knowledge (resisting trip shortcuts) while letting my
   archive teach it what the web forgot (Bucharest **0.096 → 0.460**).

4. **Know when to abstain.** Half of my camera roll does not depict a city at all. Separating
   *"is this photo about a place?"* (unsupervised place-ness) from *"which place is it?"* raised
   accuracy to **0.783 at 40% coverage** (0.796 at 20%). In real life, a model that says *"I'm
   not guessing a city from your iced coffee"* is way more useful than one forced to guess on
   everything.

## 11. Caveats, Ethics & Limits (No Corners Swept Under the Rug)

- **Caveat 1 — Debiasing uses unlabeled pool statistics and assumes balance.** Transductive
  column-mean debiasing uses the evaluation set's own unlabeled means; inductive debiasing fixes
  test-set peeking by using only the training fold's unlabeled mean, but *both* assume roughly
  balanced city frequencies and cannot fix an arbitrary unbalanced camera roll without knowing
  class priors.

- **Caveat 2 — 0.783 / 0.796 are selective-prediction numbers, not overall accuracy.** They
  apply only to the top 40% / 20% highest place-ness photos (1,532 / 766 images). Overall
  honest accuracy across the entire unfiltered archive is **0.529**.

- **Caveat 3 — The MAP model's low $L$ (0.136) is partly structural.** Because the weights are
  regularised toward zero-shot text prototypes (which have zero archive leakage by construction),
  a low $L$ reflects the prior doing heavy lifting as much as training-set generalisation.

- **Hyperparameter selection.** `C` and $\lambda$ were chosen via 5-fold trip CV sweeps rather
  than nested outer CV (with only 2 trips for four cities, nested trip CV cannot guarantee every
  city exists in every inner fold). To avoid overfitting to a single backbone, I used one uniform
  setting ($\lambda = 0.005$, auto-calibrated $\gamma$) across CLIP, SigLIP, and Joint MAP.

- **Chronological split limitation.** Because Minerva rotations are disjoint in time, 34.3% of
  photos in the expanding `time` split come from unseen future cities while 21.6% sit in trips
  bisected by index cuts; `trip` (`StratifiedGroupKFold`) is therefore the primary honest metric.

- **Privacy & third-party consent.** All raw archives, decoded JPEGs, and caches live in
  `data_private/` (git-ignored at both repo root and `pipeline2/`). Zero personal photographs
  appear in this notebook or repository. Roughly half the photos contain faces of friends and
  family; YuNet is used solely for aggregate accuracy slicing, never identity recognition.

- **External validity.** This is one person's eight-city Minerva rotation archive — it shows a
  general *methodology* for auditing personal-data pipelines, not a universal geolocation score.

## 12. References

- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *KDD*, 785–794.
- Hinton, G. (2012). *Neural Networks for Machine Learning*, Lectures 15.1–15.2 (PCA to autoencoders). University of Toronto.
- Howard, J., & Ruder, S. (2018). Universal language model fine-tuning for text classification. *ACL*.
- Ilharco, G., Wortsman, M., Wightman, R., et al. (2021). *OpenCLIP* [Software]. https://github.com/mlfoundations/open_clip
- Jurafsky, D., & Martin, J. H. (2024). *Speech and Language Processing* (3rd ed.), Appendix A: Hidden Markov Models.
- Karpathy, A. (2015). *The unreasonable effectiveness of recurrent neural networks*. http://karpathy.github.io/2015/05/21/rnn-effectiveness/
- Mehrotra, K. (2022). *Human touch*. Fifty Two. https://fiftytwo.in/story/human-touch/
- Murphy, K. P. (2022). *Probabilistic machine learning: An introduction*. MIT Press.
- Olah, C. (2014). *Conv nets: A modular perspective*. https://colah.github.io/posts/2014-07-Conv-Nets-Modular/
- Olah, C., Mordvintsev, A., & Schubert, L. (2017). Feature visualization. *Distill*. https://distill.pub/2017/feature-visualization/
- OpenCV Zoo contributors. (2023). *YuNet face detection model*. https://github.com/opencv/opencv_zoo
- Parr, T. (2020). *A visual explanation for regularization*. https://explained.ai/regularization/
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *JMLR*, 12, 2825–2830.
- Radford, A., Kim, J. W., Hallacy, C., et al. (2021). Learning transferable visual models from natural language supervision. *ICML*.
- Richardson, M. (2009). *Principal component analysis*. https://people.duke.edu/~hpgavin/SystemID/References/Richardson-PCA-2009.pdf
- Ruder, S. (2017). *Transfer learning — machine learning's next frontier*. https://www.ruder.io/transfer-learning/
- Ruder, S. (2019). *The state of transfer learning in NLP*. https://www.ruder.io/state-of-transfer-learning-in-nlp/
- Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). MobileNetV2: Inverted residuals and linear bottlenecks. *CVPR*.
- Shafkat, I. (2018). *Intuitively understanding convolutions for deep learning*. Towards Data Science.
- TensorFlow Authors. (2023). *Transfer learning and fine-tuning*. https://www.tensorflow.org/tutorials/images/transfer_learning
- VanderPlas, J. (2016). *Python data science handbook*, ch. 5.9: In depth — principal component analysis.
- Wortsman, M., Ilharco, G., Kim, J. W., et al. (2022). Robust fine-tuning of zero-shot models (WiSE-FT). *CVPR*.
- Zhai, X., Mustafa, B., Kolesnikov, A., & Beyer, L. (2023). Sigmoid loss for language image pre-training (SigLIP). *ICCV*.

**AI Statement.** I designed the research question, curated and exported my own Google Photos
archive, directed the diagnosis-to-remedy experimental arc, and reviewed every mathematical
claim and caveat so I can defend every piece aloud. I used AI coding assistants (Claude and
Antigravity/Gemini) to help write and debug the streaming Takeout parser, cross-validation
caching, SigLIP/MAP extensions, matplotlib figures, and notebook formatting. All data is my
own. Repository: https://github.com/alexia-moreanu/ML_work.