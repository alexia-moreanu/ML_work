"""Isolated subprocess worker for XGBoost (avoids macOS ARM64 PyTorch/XGBoost dual-libomp SIGSEGV).

On macOS Apple Silicon, importing ``torch`` and ``xgboost`` inside the same process loads
two conflicting ``libomp.dylib`` OpenMP runtimes and causes a segmentation fault during
``XGBRegressor.fit()`` / ``XGBClassifier.fit()``. Running XGBoost in this torch-free child
process keeps both libraries 100% isolated with identical math.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from lifelines.utils import concordance_index
from sklearn.model_selection import StratifiedShuffleSplit
from xgboost import XGBClassifier, XGBRegressor


def _inner_split(strata: np.ndarray, val_frac: float = 0.18, seed: int = 156):
    _, counts = np.unique(strata, return_counts=True)
    safe = strata if counts.min() >= 2 else np.zeros_like(strata)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    return next(sss.split(np.zeros(len(strata)), safe))


def _safe_c(time: np.ndarray, risk: np.ndarray, event: np.ndarray) -> float:
    mask = np.isfinite(time) & np.isfinite(risk) & np.isfinite(event) & (time > 0)
    t, r, e = time[mask], risk[mask], event[mask]
    if len(t) < 5 or e.sum() < 2:
        return float("nan")
    try:
        return float(concordance_index(t, -r, e))
    except ZeroDivisionError:
        return float("nan")


def run_cox(data_npz: Path, out_npy: Path) -> None:
    d = np.load(data_npz)
    X_tr = d["X_tr"]
    t_tr = d["t_tr"]
    e_tr = d["e_tr"]
    X_te = d["X_te"]
    strata_tr = d["strata_tr"]
    seed = int(d["seed"])

    tr_sub, va_sub = _inner_split(strata_tr, seed=seed)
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
            n_jobs=2,
            verbosity=0,
        )
        model.fit(X_tr[tr_sub], y_tr[tr_sub])
        pred_va = np.log(np.maximum(model.predict(X_tr[va_sub]), 1e-8))
        c_va = _safe_c(t_tr[va_sub], pred_va, e_tr[va_sub])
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
        n_jobs=2,
        verbosity=0,
    )
    final_model.fit(X_tr, y_tr)
    pred = np.log(np.maximum(final_model.predict(X_te), 1e-8)).astype(np.float32)
    np.save(out_npy, pred)


def run_binary(data_npz: Path, out_npy: Path) -> None:
    d = np.load(data_npz)
    X_tr = d["X_tr"]
    y_tr = d["y_tr"]
    X_te = d["X_te"]
    seed = int(d["seed"])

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
        n_jobs=2,
        eval_metric="logloss",
        verbosity=0,
    )
    clf.fit(X_tr, y_tr)
    pred = clf.predict_proba(X_te)[:, 1].astype(np.float32)
    np.save(out_npy, pred)


if __name__ == "__main__":
    mode = sys.argv[1]
    in_path = Path(sys.argv[2])
    out_path = Path(sys.argv[3])
    if mode == "cox":
        run_cox(in_path, out_path)
    elif mode == "binary":
        run_binary(in_path, out_path)
    else:
        raise ValueError(f"Unknown _xgb_worker mode: {mode}")
