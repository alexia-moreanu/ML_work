"""Vision-language remedies: zero-shot prior debiasing, MAP prior-anchored probe,
and unsupervised place-ness selective prediction.

Works identically on any vision-language embedding space (CLIP ViT-B/32 and
SigLIP ViT-B/16).

1. Unsupervised Zero-Shot Prior Calibration (Debiasing):
   Raw zero-shot similarity S_ic = cos(I_i, T_c) inherits web-frequency bias
   (e.g. NYC over-predicted, Bucharest below chance). Knowing the archive is
   class-balanced, subtracting the unlabeled column mean per city:
       S_tilde_ic = S_ic - mean_j(S_jc)
   removes the web prior without using a single label.

2. MAP Prior-Anchored Logistic Regression (Gaussian prior centred at text
   prototypes):
   Standard L2 logistic regression shrinks weights W toward 0 (a zero-mean
   Gaussian prior). Instead, place a Gaussian prior centred at the scaled
   zero-shot text prototypes W_0 = gamma * T:
       min_{W, b}  sum_i w_i * CE(y_i, softmax(W x_i + b))
                   + (lambda / 2) * ||W - gamma * T||_F^2
   - As lambda -> infinity: recovers calibrated zero-shot classification.
   - As lambda -> 0: recovers a standard supervised linear probe.
   - Intermediate lambda: stays anchored to global geographic knowledge
     (resisting trip memorisation) while adapting to under-represented cities
     like Bucharest using the archive.

3. Unsupervised Place-ness Selective Prediction:
   Scores every photo by cos(I_i, t_place) - cos(I_i, t_nonplace) using text
   prompts alone (no labels), then tracks accuracy as the model abstains on
   selfies, food, and close-ups.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

sys.path.insert(0, str(Path(__file__).resolve().parent))
from splits import folds, leakage_gap  # noqa: E402

CITY_NAMES = {
    "berlin": "Berlin, Germany",
    "bucharest": "Bucharest, Romania",
    "buenosaires": "Buenos Aires, Argentina",
    "newyork": "New York City, United States",
    "sanfrancisco": "San Francisco, United States",
    "seoul": "Seoul, South Korea",
    "taipei": "Taipei, Taiwan",
    "vancouver": "Vancouver, Canada",
}

RICH_TEMPLATES = [
    "a photo taken in {}",
    "a photo of {}",
    "a street in {}",
    "a holiday snapshot from {}",
    "buildings and architecture in {}",
    "an outdoor city scene in {}",
    "a photograph of everyday life in {}",
    "street signs and shops in {}",
]

PLACE_PROMPTS = [
    "an outdoor street view of a city",
    "city buildings, architecture, or skyline",
    "a public square, transit station, or street signs",
    "a scenic outdoor landscape, bridge, or landmark",
]

NON_PLACE_PROMPTS = [
    "a close-up selfie or portrait of a person's face",
    "friends posing together indoors",
    "a close-up photo of food or a drink on a table",
    "an indoor bedroom, laptop screen, or close-up object",
]


def l2_norm(X: np.ndarray) -> np.ndarray:
    return X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-12)


def encode_prompt_set(model, tokenizer, prompts: list[str], device="cpu") -> np.ndarray:
    import torch
    tokens = tokenizer(prompts).to(device)
    with torch.no_grad():
        emb = model.encode_text(tokens)
    emb = emb / emb.norm(dim=-1, keepdim=True)
    mean = emb.mean(dim=0)
    mean = mean / mean.norm()
    return mean.cpu().numpy().astype(np.float32)


def encode_city_texts(model, tokenizer, classes: list[str], templates=RICH_TEMPLATES,
                      device="cpu") -> np.ndarray:
    vecs = [
        encode_prompt_set(model, tokenizer, [t.format(CITY_NAMES[c]) for t in templates], device)
        for c in classes
    ]
    return np.stack(vecs)


def encode_placeness_axis(model, tokenizer, device="cpu") -> tuple[np.ndarray, np.ndarray]:
    t_place = encode_prompt_set(model, tokenizer, PLACE_PROMPTS, device)
    t_non = encode_prompt_set(model, tokenizer, NON_PLACE_PROMPTS, device)
    return t_place, t_non


def placeness_scores(img_emb: np.ndarray, t_place: np.ndarray, t_non: np.ndarray) -> np.ndarray:
    I = l2_norm(img_emb)
    return (I @ t_place) - (I @ t_non)


def zeroshot_raw(img_emb: np.ndarray, txt_emb: np.ndarray) -> np.ndarray:
    sims = l2_norm(img_emb) @ l2_norm(txt_emb).T
    return sims.argmax(axis=1)


def zeroshot_debiased(img_emb: np.ndarray, txt_emb: np.ndarray) -> np.ndarray:
    """Transductive column-mean calibration (uses evaluation batch means, 0 labels)."""
    sims = l2_norm(img_emb) @ l2_norm(txt_emb).T
    sims_cal = sims - sims.mean(axis=0, keepdims=True)
    return sims_cal.argmax(axis=1)


def zeroshot_debiased_inductive(img_emb: np.ndarray, txt_emb: np.ndarray,
                                df: pd.DataFrame, scheme: str = "trip") -> np.ndarray:
    """Strictly inductive column-mean calibration (mean from unlabeled train fold only)."""
    sims = l2_norm(img_emb) @ l2_norm(txt_emb).T
    preds = np.full(len(df), -1, dtype=int)
    for tr, te in folds(df, scheme):
        mu_tr = sims[tr].mean(axis=0, keepdims=True)
        preds[te] = (sims[te] - mu_tr).argmax(axis=1)
    return preds


def calibrate_temperature(X_tr: np.ndarray, y_tr: np.ndarray, T: np.ndarray) -> float:
    """Fit 1-parameter inverse temperature gamma = 1/tau on the training fold by MLE.

    Unit-vector cosine similarities sit in a narrow band (~0.15-0.35), so raw
    cosine logits make softmax almost flat. Fitting a single scalar gamma on
    training photos calibrates the prior's sharpness with zero magic numbers.
    """
    S = l2_norm(X_tr).astype(np.float64) @ l2_norm(T).astype(np.float64).T
    idx = np.arange(len(y_tr))
    sw = compute_sample_weight("balanced", y_tr)
    sw = sw / sw.sum()

    def nll_and_grad(g):
        logits = g[0] * S
        lse = logsumexp(logits, axis=1, keepdims=True)
        P = np.exp(logits - lse)
        loss = float(np.sum(sw * (lse[:, 0] - logits[idx, y_tr])))
        grad = float(np.sum(sw * (np.sum(P * S, axis=1) - S[idx, y_tr])))
        return loss, np.array([grad], dtype=np.float64)

    res = minimize(nll_and_grad, [20.0], jac=True, bounds=[(1.0, 100.0)], method="L-BFGS-B")
    return float(res.x[0])


class PriorAnchoredLogistic:
    """Multinomial logistic regression with Gaussian prior centred at gamma * T.

    Minimises:
        (1 / sum(sw)) * sum_i sw_i * CE(y_i, softmax(W x_i + b))
        + (lam / 2) * ||W - gamma * T||_F^2 + (1e-3 / 2) * ||b||_2^2

    where T (K x d) is the matrix of normalised vision-language text prototypes,
    and gamma = 1/tau is the inverse temperature (calibrated on the training
    fold by MLE when gamma="auto").
    """

    def __init__(self, T: np.ndarray, lam: float = 0.005, gamma="auto",
                 max_iter: int = 300):
        self.T = l2_norm(T).astype(np.float64)
        self.lam = float(lam)
        self.gamma = gamma
        self.max_iter = max_iter

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = l2_norm(X).astype(np.float64)
        n, d = X.shape
        K = self.T.shape[0]
        self.gamma_ = (calibrate_temperature(X, y, self.T)
                       if self.gamma == "auto" else float(self.gamma))
        W0 = self.gamma_ * self.T

        # Balanced sample weights over present classes so small-trip cities are not erased.
        present = np.unique(y)
        sw = compute_sample_weight("balanced", y)
        sw = sw / sw.sum()

        # One-hot target matrix
        Y = np.zeros((n, K), dtype=np.float64)
        Y[np.arange(n), y] = 1.0

        # Initialise at the zero-shot prior + zero-shot mean-calibrated bias
        init_logits = X @ W0.T
        b0 = -init_logits.mean(axis=0)
        b0 -= b0.mean()
        theta0 = np.concatenate([W0.ravel(), b0])

        lam = self.lam
        b_reg = 1e-3

        def loss_and_grad(theta):
            W = theta[: K * d].reshape(K, d)
            b = theta[K * d :]
            logits = X @ W.T + b[None, :]
            lse = logsumexp(logits, axis=1, keepdims=True)
            log_p = logits - lse
            P = np.exp(log_p)

            ce = -np.sum(sw[:, None] * Y * log_p)
            dW_prior = W - W0
            reg = 0.5 * lam * np.sum(dW_prior * dW_prior) + 0.5 * b_reg * np.sum(b * b)

            diff = sw[:, None] * (P - Y)
            grad_W = diff.T @ X + lam * dW_prior
            grad_b = diff.sum(axis=0) + b_reg * b
            return float(ce + reg), np.concatenate([grad_W.ravel(), grad_b])

        res = minimize(
            loss_and_grad,
            theta0,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": self.max_iter},
        )
        self.W_ = res.x[: K * d].reshape(K, d)
        self.b_ = res.x[K * d :]
        self.present_ = present
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return l2_norm(X).astype(np.float64) @ self.W_.T + self.b_[None, :]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.decision_function(X).argmax(axis=1)


def eval_prior_anchored(X: np.ndarray, T: np.ndarray, y_enc: np.ndarray,
                        df: pd.DataFrame, scheme: str,
                        lam: float = 0.005, gamma="auto") -> np.ndarray:
    preds = np.full(len(df), -1, dtype=int)
    for tr, te in folds(df, scheme):
        model = PriorAnchoredLogistic(T, lam=lam, gamma=gamma).fit(X[tr], y_enc[tr])
        preds[te] = model.predict(X[te])
    return preds


def coverage_curve(preds: np.ndarray, truth: np.ndarray, scores: np.ndarray,
                   coverages=(1.0, 0.85, 0.70, 0.55, 0.40, 0.30, 0.20)) -> pd.DataFrame:
    tested = preds >= 0
    ok = (preds == truth)[tested]
    sc = scores[tested]
    order = np.argsort(-sc)
    rows = []
    for cov in coverages:
        k = max(1, int(round(len(order) * cov)))
        sel = order[:k]
        rows.append({
            "coverage": cov,
            "n_photos": k,
            "accuracy": float(ok[sel].mean()),
        })
    return pd.DataFrame(rows)


def run_clip_prior_suite(cache: Path, force: bool = False):
    """Run CLIP text encoding, zero-shot debiasing, MAP sweep, and place-ness curve."""
    import open_clip
    import torch

    out_dir = cache / "remedy"
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = out_dir / "preds"
    pred_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(cache / "faces.csv", parse_dates=["taken"]).drop_duplicates("path")
    df = df.reset_index(drop=True)
    classes = list(np.load(cache / "classes.npy", allow_pickle=True))
    y_enc = LabelEncoder().fit_transform(df.city)
    X = np.load(cache / "clip.npy")

    txt_path = out_dir / "clip_text_rich.npy"
    place_path = out_dir / "clip_placeness.npy"
    if not txt_path.exists() or not place_path.exists() or force:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        print(f"Loading CLIP ViT-B-32 text encoder on {device}...", flush=True)
        model, _, _ = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k")
        model = model.to(device).eval()
        tok = open_clip.get_tokenizer("ViT-B-32")

        T_rich = encode_city_texts(model, tok, classes, RICH_TEMPLATES, device=device)
        np.save(txt_path, T_rich)
        t_place, t_non = encode_placeness_axis(model, tok, device=device)
        np.save(place_path, placeness_scores(X, t_place, t_non))
    else:
        T_rich = np.load(txt_path)

    p_raw = zeroshot_raw(X, T_rich)
    p_deb = zeroshot_debiased(X, T_rich)
    p_ind = zeroshot_debiased_inductive(X, T_rich, df, scheme="trip")
    np.save(pred_dir / "clip__zs_rich__none.npy", p_raw)
    np.save(pred_dir / "clip__zs_debiased__none.npy", p_deb)
    np.save(pred_dir / "clip__zs_inductive__trip.npy", p_ind)

    no_face = ~df.has_face.values
    print(f"CLIP ViT-B/32 rich ZS raw      : all={(p_raw==y_enc).mean():.3f}  no_face={(p_raw[no_face]==y_enc[no_face]).mean():.3f}")
    print(f"CLIP ViT-B/32 ZS transductive  : all={(p_deb==y_enc).mean():.3f}  no_face={(p_deb[no_face]==y_enc[no_face]).mean():.3f}")
    print(f"CLIP ViT-B/32 ZS inductive(tr) : all={(p_ind==y_enc).mean():.3f}  no_face={(p_ind[no_face]==y_enc[no_face]).mean():.3f}")

    # Sweep prior strength lambda on trip vs random (with train-calibrated gamma)
    sweep_rows = []
    for lam in [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.5, 2.0]:
        for scheme in ["random", "trip"]:
            p = eval_prior_anchored(X, T_rich, y_enc, df, scheme, lam=lam, gamma="auto")
            sweep_rows.append({
                "backbone": "clip",
                "lam": lam,
                "scheme": scheme,
                "all": float((p == y_enc).mean()),
                "face": float((p[df.has_face.values] == y_enc[df.has_face.values]).mean()),
                "no_face": float((p[no_face] == y_enc[no_face]).mean()),
            })
        r_tr = [r for r in sweep_rows if r["lam"] == lam and r["scheme"] == "trip"][0]
        r_ra = [r for r in sweep_rows if r["lam"] == lam and r["scheme"] == "random"][0]
        print(f"  [MAP CLIP] lam={lam:<5} random={r_ra['all']:.3f}  trip={r_tr['all']:.3f}  trip_nf={r_tr['no_face']:.3f}", flush=True)

    pd.DataFrame(sweep_rows).to_csv(out_dir / "clip_map_sweep.csv", index=False)

    # Uniform prior strength across all backbones (lam=0.005, auto-calibrated gamma)
    best_lam = 0.005
    for scheme in ["random", "burst", "trip", "time"]:
        p = eval_prior_anchored(X, T_rich, y_enc, df, scheme, lam=best_lam, gamma="auto")
        np.save(pred_dir / f"clip__map_prior__{scheme}.npy", p)
        tested = p >= 0
        print(f"  [MAP CLIP lam={best_lam}] {scheme:7s} all={(p[tested]==y_enc[tested]).mean():.3f} "
              f"no_face={(p[tested & no_face]==y_enc[tested & no_face]).mean():.3f}", flush=True)


if __name__ == "__main__":
    cache = Path(__file__).resolve().parent.parent / "data_private" / "cache"
    run_clip_prior_suite(cache, force="--force" in sys.argv)
