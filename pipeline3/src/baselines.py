"""CS156 in-class apples-to-apples baselines (Units 1-2: PCA, L2 Cox/Logistic, RBF Kernel/SVM, XGBoost, MLP, k-NN).

Every scaler, PCA projection, kernel basis, and hyperparameter is fit strictly inside
each training fold (zero test-fold leakage). Remember the Pipeline 2 self-correction:
- Balanced class weighting for binary classification
- Proper L2 regularization sweeps via inner validation
- L2-normalized embeddings where appropriate
"""

from __future__ import annotations

import platform
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Tuple

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import SEED, set_seed
from survival import cox_ph_loss, safe_c_index


def _run_xgb_subprocess(mode: str, arrays: dict) -> np.ndarray:
    """Run XGBoost in a torch-free child process (avoids macOS ARM64 dual-libomp SIGSEGV)."""
    worker = Path(__file__).resolve().parent / "_xgb_worker.py"
    with tempfile.TemporaryDirectory() as td:
        in_npz = Path(td) / "in.npz"
        out_npy = Path(td) / "out.npy"
        np.savez(in_npz, **arrays)
        subprocess.run([sys.executable, str(worker), mode, str(in_npz), str(out_npy)], check=True)
        return np.load(out_npy).astype(np.float32)


# ------------------------------------------------ Inner validation split helper --
def make_inner_val_split(
    strata: np.ndarray,
    val_frac: float = 0.18,
    seed: int = SEED,
) -> Tuple[np.ndarray, np.ndarray]:
    """Stratified train/inner-val split strictly inside a fold (never touches outer test)."""
    # Fall back gracefully if a stratum has < 2 samples
    unique, counts = np.unique(strata, return_counts=True)
    safe_strata = strata.copy()
    if counts.min() < 2:
        safe_strata = np.zeros_like(strata)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    tr_sub, va_sub = next(sss.split(np.zeros(len(strata)), safe_strata))
    return tr_sub, va_sub


# -------------------------------------------------------- L2 Linear Cox (PyTorch) --
def fit_predict_l2_cox(
    X_tr: np.ndarray,
    t_tr: np.ndarray,
    e_tr: np.ndarray,
    X_te: np.ndarray,
    strata_tr: np.ndarray,
    l2_grid: Tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 5.0),
    seed: int = SEED,
) -> np.ndarray:
    """Exact L2-regularized Cox Proportional Hazards model (Sessions 15-16), tuned on inner val."""
    set_seed(seed)
    tr_sub, va_sub = make_inner_val_split(strata_tr, seed=seed)

    def _fit_one(X_a, t_a, e_a, lam):
        d = X_a.shape[1]
        w = nn.Parameter(torch.zeros(d, dtype=torch.float32))
        opt = torch.optim.LBFGS([w], lr=0.5, max_iter=80, line_search_fn="strong_wolfe")
        Xt = torch.tensor(X_a, dtype=torch.float32)
        tt = torch.tensor(t_a, dtype=torch.float32)
        et = torch.tensor(e_a, dtype=torch.float32)

        def closure():
            opt.zero_grad()
            loss = cox_ph_loss(Xt @ w, tt, et, l2_risk=0.0) + 0.5 * lam * (w.pow(2).sum())
            loss.backward()
            return loss

        opt.step(closure)
        return w.detach().numpy()

    best_lam, best_c = l2_grid[0], -1.0
    for lam in l2_grid:
        w = _fit_one(X_tr[tr_sub], t_tr[tr_sub], e_tr[tr_sub], lam)
        c_va = safe_c_index(t_tr[va_sub], X_tr[va_sub] @ w, e_tr[va_sub])
        if np.isfinite(c_va) and c_va > best_c:
            best_c, best_lam = c_va, lam

    w_final = _fit_one(X_tr, t_tr, e_tr, best_lam)
    return (X_te @ w_final).astype(np.float32)


def fit_predict_pca_cox(
    X_tr: np.ndarray,
    t_tr: np.ndarray,
    e_tr: np.ndarray,
    X_te: np.ndarray,
    strata_tr: np.ndarray,
    n_components: int = 32,
    scale: bool = True,
    seed: int = SEED,
) -> np.ndarray:
    """CS156 Session 16 PCA + Session 15 L2 Ridge Cox survival baseline."""
    if scale:
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)
    else:
        X_tr_s, X_te_s = X_tr, X_te
    k = min(n_components, X_tr_s.shape[0] - 2, X_tr_s.shape[1])
    pca = PCA(n_components=k, random_state=seed)
    Z_tr = pca.fit_transform(X_tr_s)
    Z_te = pca.transform(X_te_s)
    return fit_predict_l2_cox(Z_tr, t_tr, e_tr, Z_te, strata_tr, seed=seed)


def fit_predict_rbf_kernel_cox(
    X_tr: np.ndarray,
    t_tr: np.ndarray,
    e_tr: np.ndarray,
    X_te: np.ndarray,
    strata_tr: np.ndarray,
    n_components: int = 128,
    scale: bool = True,
    seed: int = SEED,
) -> np.ndarray:
    """CS156 Session 13 RBF Kernel features (Random Fourier Features) + L2 Cox survival."""
    if scale:
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)
    else:
        X_tr_s, X_te_s = X_tr, X_te
    # Reduce first with PCA if very high-dim so median-heuristic gamma is well-conditioned
    if X_tr_s.shape[1] > 64:
        pca = PCA(n_components=min(64, X_tr_s.shape[0] - 2), random_state=seed)
        X_tr_s = pca.fit_transform(X_tr_s)
        X_te_s = pca.transform(X_te_s)
    gamma = 1.0 / max(X_tr_s.shape[1] * float(np.var(X_tr_s)), 1e-6)
    rff = RBFSampler(gamma=gamma, n_components=n_components, random_state=seed)
    Z_tr = rff.fit_transform(X_tr_s)
    Z_te = rff.transform(X_te_s)
    return fit_predict_l2_cox(Z_tr, t_tr, e_tr, Z_te, strata_tr, seed=seed)


def fit_predict_xgboost_cox(
    X_tr: np.ndarray,
    t_tr: np.ndarray,
    e_tr: np.ndarray,
    X_te: np.ndarray,
    strata_tr: np.ndarray,
    seed: int = SEED,
    use_subprocess: bool | None = None,
) -> np.ndarray:
    """CS156 Session 14 XGBoost Cox survival baseline (signed survival time: +t event, -t censored)."""
    if use_subprocess is None:
        use_subprocess = platform.system() == "Darwin"
    if use_subprocess:
        return _run_xgb_subprocess(
            "cox",
            {"X_tr": X_tr, "t_tr": t_tr, "e_tr": e_tr, "X_te": X_te, "strata_tr": strata_tr, "seed": np.int64(seed)},
        )

    from xgboost import XGBRegressor

    tr_sub, va_sub = make_inner_val_split(strata_tr, seed=seed)
    # XGBoost survival:cox convention: positive time = event observed, negative time = right-censored
    y_tr = np.where(e_tr > 0.5, t_tr, -t_tr).astype(np.float32)

    best_cfg, best_c = (3, 0.03), -1.0
    for depth, lr in ((2, 0.03), (3, 0.03), (4, 0.02)):
        model = XGBRegressor(
            objective="survival:cox",
            eval_metric="cox-nloglik",
            n_estimators=220,
            max_depth=depth,
            learning_rate=lr,
            subsample=0.8,
            colsample_bytree=0.5,
            reg_lambda=5.0,
            random_state=seed,
            n_jobs=4,
            verbosity=0,
        )
        model.fit(X_tr[tr_sub], y_tr[tr_sub])
        pred_va = np.log(np.maximum(model.predict(X_tr[va_sub]), 1e-8))
        c_va = safe_c_index(t_tr[va_sub], pred_va, e_tr[va_sub])
        if np.isfinite(c_va) and c_va > best_c:
            best_c, best_cfg = c_va, (depth, lr)

    final_model = XGBRegressor(
        objective="survival:cox",
        eval_metric="cox-nloglik",
        n_estimators=220,
        max_depth=best_cfg[0],
        learning_rate=best_cfg[1],
        subsample=0.8,
        colsample_bytree=0.5,
        reg_lambda=5.0,
        random_state=seed,
        n_jobs=4,
        verbosity=0,
    )
    final_model.fit(X_tr, y_tr)
    # XGBoost outputs hazard ratio exp(r); log gives additive log-hazard risk score
    return np.log(np.maximum(final_model.predict(X_te), 1e-8)).astype(np.float32)


def fit_predict_tabular_mlp_cox(
    X_tr: np.ndarray,
    t_tr: np.ndarray,
    e_tr: np.ndarray,
    X_te: np.ndarray,
    strata_tr: np.ndarray,
    device: torch.device,
    hidden_dim: int = 128,
    epochs: int = 100,
    seed: int = SEED,
    scale: bool = True,
) -> np.ndarray:
    """CS156 Session 7 Feed-Forward MLP trained with exact Breslow Cox loss + inner-val checkpointing."""
    set_seed(seed)
    if scale:
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr).astype(np.float32)
        X_te_s = scaler.transform(X_te).astype(np.float32)
    else:
        X_tr_s, X_te_s = X_tr.astype(np.float32), X_te.astype(np.float32)

    tr_sub, va_sub = make_inner_val_split(strata_tr, seed=seed)
    model = nn.Sequential(
        nn.Linear(X_tr_s.shape[1], hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.GELU(),
        nn.Dropout(0.35),
        nn.Linear(hidden_dim, hidden_dim // 2),
        nn.LayerNorm(hidden_dim // 2),
        nn.GELU(),
        nn.Dropout(0.30),
        nn.Linear(hidden_dim // 2, 1),
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    X_a = torch.tensor(X_tr_s[tr_sub], device=device)
    t_a = torch.tensor(t_tr[tr_sub], dtype=torch.float32, device=device)
    e_a = torch.tensor(e_tr[tr_sub], dtype=torch.float32, device=device)
    X_v = torch.tensor(X_tr_s[va_sub], device=device)

    best_state, best_c = None, -1.0
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        risk = model(X_a).squeeze(-1)
        loss = cox_ph_loss(risk, t_a, e_a)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if (ep + 1) % 2 == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                r_v = model(X_v).squeeze(-1).cpu().numpy()
            c_v = safe_c_index(t_tr[va_sub], r_v, e_tr[va_sub])
            if np.isfinite(c_v) and c_v > best_c:
                best_c = c_v
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        tr_pred = model(torch.tensor(X_tr_s, device=device)).squeeze(-1).cpu().numpy()
        te_pred = model(torch.tensor(X_te_s, device=device)).squeeze(-1).cpu().numpy()
    mu_tr, sd_tr = float(np.mean(tr_pred)), max(float(np.std(tr_pred)), 1e-5)
    return ((te_pred - mu_tr) / sd_tr).astype(np.float32)


# ---------------------------------------------- Binary WHO IDH Classifiers --
def fit_predict_classical_binary(
    kind: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    scale: bool = True,
    seed: int = SEED,
) -> np.ndarray:
    """CS156 binary classifiers for WHO CNS5 IDH mutation status: pca_l2, rbf_svm, xgboost."""
    if scale:
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)
    else:
        X_tr_s, X_te_s = X_tr, X_te

    if kind == "pca_l2":
        k = min(32, X_tr_s.shape[0] - 2, X_tr_s.shape[1])
        pca = PCA(n_components=k, random_state=seed)
        Z_tr, Z_te = pca.fit_transform(X_tr_s), pca.transform(X_te_s)
        clf = LogisticRegression(C=0.2, class_weight="balanced", max_iter=1000, random_state=seed)
        clf.fit(Z_tr, y_tr)
        return clf.predict_proba(Z_te)[:, 1].astype(np.float32)

    if kind == "rbf_svm":
        clf = SVC(C=1.0, kernel="rbf", class_weight="balanced", probability=True, random_state=seed)
        clf.fit(X_tr_s, y_tr)
        return clf.predict_proba(X_te_s)[:, 1].astype(np.float32)

    if kind == "xgboost":
        if platform.system() == "Darwin":
            return _run_xgb_subprocess(
                "binary",
                {"X_tr": X_tr, "y_tr": y_tr, "X_te": X_te, "seed": np.int64(seed)},
            )
        from xgboost import XGBClassifier

        pos = max(float(y_tr.sum()), 1.0)
        neg = max(float(len(y_tr) - pos), 1.0)
        clf = XGBClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.04,
            subsample=0.8,
            colsample_bytree=0.5,
            scale_pos_weight=neg / pos,
            reg_lambda=3.0,
            random_state=seed,
            n_jobs=4,
            eval_metric="logloss",
            verbosity=0,
        )
        clf.fit(X_tr, y_tr)
        return clf.predict_proba(X_te)[:, 1].astype(np.float32)

    raise ValueError(f"Unknown binary baseline kind: {kind}")


def fit_predict_tabular_mlp_binary(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    device: torch.device,
    hidden_dim: int = 128,
    epochs: int = 80,
    seed: int = SEED,
    scale: bool = True,
) -> np.ndarray:
    """CS156 Session 7 FFNN binary classifier with class-balanced BCE + inner-val checkpointing."""
    set_seed(seed)
    if scale:
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr).astype(np.float32)
        X_te_s = scaler.transform(X_te).astype(np.float32)
    else:
        X_tr_s, X_te_s = X_tr.astype(np.float32), X_te.astype(np.float32)

    tr_sub, va_sub = make_inner_val_split(y_tr.astype(int), seed=seed)
    model = nn.Sequential(
        nn.Linear(X_tr_s.shape[1], hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.GELU(),
        nn.Dropout(0.35),
        nn.Linear(hidden_dim, hidden_dim // 2),
        nn.LayerNorm(hidden_dim // 2),
        nn.GELU(),
        nn.Dropout(0.30),
        nn.Linear(hidden_dim // 2, 1),
    ).to(device)

    pos = max(float(y_tr[tr_sub].sum()), 1.0)
    neg = max(float(len(tr_sub) - pos), 1.0)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / pos], device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    X_a = torch.tensor(X_tr_s[tr_sub], device=device)
    y_a = torch.tensor(y_tr[tr_sub], dtype=torch.float32, device=device)
    X_v = torch.tensor(X_tr_s[va_sub], device=device)

    from sklearn.metrics import roc_auc_score
    best_state, best_auc = None, -1.0
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        loss = criterion(model(X_a).squeeze(-1), y_a)
        loss.backward()
        opt.step()
        sched.step()

        if (ep + 1) % 2 == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                p_v = torch.sigmoid(model(X_v).squeeze(-1)).cpu().numpy()
            if len(np.unique(y_tr[va_sub])) == 2:
                auc = float(roc_auc_score(y_tr[va_sub], p_v))
                if auc > best_auc:
                    best_auc = auc
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(torch.tensor(X_te_s, device=device)).squeeze(-1)).cpu().numpy()
    return probs.astype(np.float32)


# ------------------------------------ Non-parametric k-NN Label Propagation --
def knn_label_propagation_inductive(
    A_inductive: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    y_train_values: np.ndarray,
) -> np.ndarray:
    """Zero-parameter graph baseline: weighted average of each test node's k training neighbors."""
    W = A_inductive[np.ix_(test_idx, train_idx)]  # (n_test, n_train)
    row_sums = np.maximum(W.sum(axis=1, keepdims=True), 1e-12)
    return ((W / row_sums) @ y_train_values).astype(np.float32)
