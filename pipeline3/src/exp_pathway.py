"""Experiment 1: Graph-Level GNNs on the Glioma Biological Pathway Graph (TCGA-LGG + TCGA-GBM).

Evaluates whether encoding real biological STRING v12 PPI topology over 260 curated glioma
& cancer-hallmark genes beats CS156 baselines (PCA+L2, RBF Kernel/SVM, XGBoost, Tabular MLP,
Complete-Graph Set Transformer) AND survives three causal null graph controls:
  - Degree-preserving Maslov-Sneppen rewired graph
  - Erdős–Rényi random graph
  - Identity / zero-edge graph

Two clinical tasks on the exact same 5 stratified folds (random_state=156):
  1. Right-censored Pan-Glioma Survival (PFI primary, OS in full mode): evaluated Pan-Glioma,
     Within-LGG, and Within-GBM (preventing pan-cancer Simpson's paradox).
  2. WHO CNS5 IDH Mutation Classification with IDH1 & IDH2 strictly MASKED OUT to eliminate
     direct target leakage — testing whether network neighbors reveal the IDH epigenetic signature.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from baselines import (
    fit_predict_classical_binary,
    fit_predict_pca_cox,
    fit_predict_rbf_kernel_cox,
    fit_predict_tabular_mlp_binary,
    fit_predict_tabular_mlp_cox,
    fit_predict_xgboost_cox,
    make_inner_val_split,
)
from build_graphs import (
    add_self_loops_mask,
    make_graph_variants,
    normalize_adj_gcn,
    normalize_adj_sage,
    normalized_laplacian,
)
from config import (
    CACHE_DIR,
    MULTI_SEEDS_FULL,
    MULTI_SEEDS_QUICK,
    N_FOLDS,
    PROC_DIR,
    RESULTS_DIR,
    SEED,
    get_device,
    set_seed,
)
from gnn_layers import PathwayGNN
from survival import (
    cox_ph_loss,
    evaluate_binary_oof,
    evaluate_survival_oof,
    paired_bootstrap_delta_c,
    safe_c_index,
    topological_gain_ratio,
)

MASK_IDH_GENES = {"IDH1", "IDH2"}


# ------------------------------------------------------- Preprocessing & tensors --
def load_pathway_cohort() -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """Load cached Pan-Glioma biological pathway tensor X:(N,V,3), A_bin:(V,V), genes, clinical."""
    npz = np.load(PROC_DIR / "pathway_cohort.npz", allow_pickle=True)
    clin = pd.read_csv(PROC_DIR / "pathway_clinical.csv")
    return npz["X"].astype(np.float32), npz["A_bin"].astype(np.float32), npz["genes"], clin


def normalize_fold_omics(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    genes: Optional[np.ndarray] = None,
    mask_idh: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit channel normalization strictly on training fold (zero test leakage).

    - Channel 0 (mRNA log2 expression): gene-wise z-score fit on train fold, clipped to [-5, 5].
    - Channel 1 (GISTIC2 CNA in [-2, +2]): scaled by 0.5 -> [-1, +1].
    - Channel 2 (MC3 somatic mutation): binary {0, 1}.
    - If ``mask_idh=True``, zeroes all 3 channels of IDH1 & IDH2 to prevent target leakage!
    """
    Xtr = X_tr.copy()
    Xte = X_te.copy()

    mu = Xtr[:, :, 0].mean(axis=0, keepdims=True)
    sd = np.maximum(Xtr[:, :, 0].std(axis=0, keepdims=True), 1e-5)
    Xtr[:, :, 0] = np.clip((Xtr[:, :, 0] - mu) / sd, -5.0, 5.0)
    Xte[:, :, 0] = np.clip((Xte[:, :, 0] - mu) / sd, -5.0, 5.0)

    Xtr[:, :, 1] = np.clip(Xtr[:, :, 1] / 2.0, -1.0, 1.0)
    Xte[:, :, 1] = np.clip(Xte[:, :, 1] / 2.0, -1.0, 1.0)

    if mask_idh and genes is not None:
        for i, g in enumerate(genes):
            if str(g).upper() in MASK_IDH_GENES:
                Xtr[:, i, :] = 0.0
                Xte[:, i, :] = 0.0
    return Xtr, Xte


def prepare_graph_tensors(A_bin: np.ndarray, device: torch.device) -> Dict[str, torch.Tensor]:
    """Precompute MPS-safe PyTorch graph operators & edge indices for one adjacency matrix."""
    A_hat = torch.tensor(normalize_adj_gcn(A_bin, add_self_loops=True), device=device)
    A_mean = torch.tensor(normalize_adj_sage(A_bin), device=device)
    L_sym = torch.tensor(normalized_laplacian(A_bin, add_self_loops=True), device=device)
    mask = add_self_loops_mask(A_bin)
    dst, src = np.where(mask > 0)
    mask_t = torch.tensor(mask > 0, dtype=torch.bool, device=device)
    attn_bias = torch.where(mask_t, 0.0, float("-inf")).view(1, 1, mask.shape[0], mask.shape[1])
    return {
        "A_hat": A_hat,
        "A_mean": A_mean,
        "L_sym": L_sym,
        "attn_bias": attn_bias,
        "edge_dst": torch.tensor(dst, dtype=torch.long, device=device),
        "edge_src": torch.tensor(src, dtype=torch.long, device=device),
    }


# ------------------------------------------------------- Single-fold GNN trainer --
def train_eval_pathway_gnn_fold(
    arch: str,
    X_tr: np.ndarray,
    X_te: np.ndarray,
    y_tr: Tuple[np.ndarray, np.ndarray] | np.ndarray,
    strata_tr: np.ndarray,
    g_ops: Dict[str, torch.Tensor],
    task: str,
    device: torch.device,
    hidden_dim: int = 48,
    num_layers: int = 2,
    num_heads: int = 4,
    epochs: int = 65,
    batch_size: int = 128,
    lr: float = 1.5e-3,
    weight_decay: float = 2e-2,
    dropout: float = 0.25,
    seed: int = SEED,
    eval_every: int = 4,
    readout: str = "aligned",
    record_history: bool = False,
    extract_attention: bool = False,
) -> Dict[str, object]:
    """Train one fold of PathwayGNN with strict inner-val checkpointing (never peeks at test)."""
    set_seed(seed)
    tr_sub, va_sub = make_inner_val_split(strata_tr, val_frac=0.18, seed=seed)

    model = PathwayGNN(
        arch=arch,
        in_channels=X_tr.shape[2],
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        dropout=dropout,
        out_dim=1,
        use_node_id_emb=True,
        num_nodes=X_tr.shape[1],
        readout=readout,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    if task == "survival":
        t_tr, e_tr = y_tr
        t_a, e_a = t_tr[tr_sub], e_tr[tr_sub]
        t_v, e_v = t_tr[va_sub], e_tr[va_sub]
    else:
        y_bin = y_tr.astype(np.float32)
        y_a, y_v = y_bin[tr_sub], y_bin[va_sub]
        pos = max(float(y_a.sum()), 1.0)
        neg = max(float(len(y_a) - pos), 1.0)
        bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / pos], device=device))

    X_a_np = X_tr[tr_sub]
    X_v_t = torch.tensor(X_tr[va_sub], device=device)
    X_te_t = torch.tensor(X_te, device=device)

    rng = np.random.default_rng(seed)
    best_state = None
    best_score = -1.0
    history = []

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(X_a_np))
        ep_losses = []

        # Full-batch or large mini-batches (>= 64) keep Cox risk sets well-populated
        step_bs = max(batch_size, 64) if task == "survival" else batch_size
        for start in range(0, len(perm), step_bs):
            idx = perm[start : start + step_bs]
            if task == "survival" and len(idx) < 16:
                continue
            xb = torch.tensor(X_a_np[idx], device=device)
            opt.zero_grad()
            pred, _, _, _ = model(
                xb, g_ops["A_hat"], g_ops["A_mean"], g_ops["edge_dst"], g_ops["edge_src"],
                attn_bias=g_ops.get("attn_bias"),
            )
            if task == "survival":
                tb = torch.tensor(t_a[idx], dtype=torch.float32, device=device)
                eb = torch.tensor(e_a[idx], dtype=torch.float32, device=device)
                if eb.sum() < 1.0:
                    continue
                loss = cox_ph_loss(pred, tb, eb)
            else:
                yb = torch.tensor(y_a[idx], dtype=torch.float32, device=device)
                loss = bce(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_losses.append(float(loss.item()))

        sched.step()

        # Inner validation checkpoint selection
        if (ep + 1) % eval_every == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                pv, _, _, _ = model(
                    X_v_t, g_ops["A_hat"], g_ops["A_mean"], g_ops["edge_dst"], g_ops["edge_src"],
                    attn_bias=g_ops.get("attn_bias"),
                )
                if task == "survival":
                    val_loss = float(cox_ph_loss(
                        pv,
                        torch.tensor(t_v, dtype=torch.float32, device=device),
                        torch.tensor(e_v, dtype=torch.float32, device=device),
                    ).item())
                    val_metric = safe_c_index(t_v, pv.cpu().numpy(), e_v)
                else:
                    val_loss = float(bce(pv, torch.tensor(y_v, dtype=torch.float32, device=device)).item())
                    probs_v = torch.sigmoid(pv).cpu().numpy()
                    val_metric = float(roc_auc_score(y_v, probs_v)) if len(np.unique(y_v)) == 2 else 0.5

            if record_history:
                history.append({
                    "epoch": ep + 1,
                    "train_loss": float(np.mean(ep_losses)) if ep_losses else float("nan"),
                    "val_loss": val_loss,
                    "val_metric": float(val_metric),
                })

            if np.isfinite(val_metric) and val_metric > best_score:
                best_score = val_metric
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        # Compute training-fold risk mean/std for zero-leakage cross-fold Cox calibration
        if task == "survival":
            tr_preds = []
            for s in range(0, len(X_tr), 64):
                xb = torch.tensor(X_tr[s : s + 64], device=device)
                o_tr, _, _, _ = model(
                    xb, g_ops["A_hat"], g_ops["A_mean"], g_ops["edge_dst"], g_ops["edge_src"],
                    attn_bias=g_ops.get("attn_bias"),
                )
                tr_preds.append(o_tr.cpu().numpy())
            tr_all = np.concatenate(tr_preds, axis=0)
            tr_mu, tr_sd = float(np.mean(tr_all)), max(float(np.std(tr_all)), 1e-5)
        else:
            tr_mu, tr_sd = 0.0, 1.0

        preds_chunks, attn_sum, node_w_sum = [], None, None
        n_te = len(X_te)
        energies_last = []
        for s in range(0, n_te, 32):
            xb = X_te_t[s : s + 32]
            out, energies, attn, nw = model(
                xb, g_ops["A_hat"], g_ops["A_mean"], g_ops["edge_dst"], g_ops["edge_src"],
                L_sym=g_ops["L_sym"],
                attn_bias=g_ops.get("attn_bias"),
                return_diagnostics=extract_attention or (s == 0),
            )
            if s == 0:
                energies_last = energies
            preds_chunks.append(out.cpu().numpy())
            if extract_attention and attn is not None:
                attn_np = attn.cpu().numpy().sum(axis=0)
                attn_sum = attn_np if attn_sum is None else attn_sum + attn_np
            if extract_attention and nw is not None:
                nw_np = nw.cpu().numpy().sum(axis=0)
                node_w_sum = nw_np if node_w_sum is None else node_w_sum + nw_np

    raw_pred = np.concatenate(preds_chunks, axis=0).astype(np.float32)
    if task == "survival":
        final_pred = ((raw_pred - tr_mu) / tr_sd).astype(np.float32)
    else:
        final_pred = (1.0 / (1.0 + np.exp(-np.clip(raw_pred, -20, 20)))).astype(np.float32)

    return {
        "pred": final_pred,
        "val_best": float(best_score),
        "energies": energies_last,
        "history": history,
        "attn_mean": (attn_sum / n_te).astype(np.float32) if attn_sum is not None else None,
        "node_w_mean": (node_w_sum / n_te).astype(np.float32) if node_w_sum is not None else None,
    }


# ----------------------------------------------------------- Full 5-fold runner --
def run_pathway_experiments(
    mode: str = "quick",
    device_pref: str = "auto",
    force: bool = False,
) -> Dict[str, object]:
    """Run all Experiment 1 models, CS156 baselines, and causal null graph controls."""
    out_json = RESULTS_DIR / f"exp1_pathway_{mode}.json"
    cache_preds = CACHE_DIR / f"exp1_pathway_{mode}_oof.npz"
    if not force and out_json.exists() and cache_preds.exists():
        print(f"[exp1] using cached results at {out_json}")
        return json.loads(out_json.read_text())

    t0 = time.time()
    device = get_device(device_pref)
    print(f"[exp1] running Biological Pathway Graph experiments (mode={mode}, device={device})")

    X_raw, A_real, genes, clin = load_pathway_cohort()
    N, V, C = X_raw.shape
    cohorts = clin["cohort"].to_numpy()
    seeds = MULTI_SEEDS_FULL if mode == "full" else MULTI_SEEDS_QUICK
    epochs = 80 if mode == "full" else 30
    hidden_dim = 64 if mode == "full" else 32
    num_heads = 4 if mode == "full" else 2
    lr = 1.5e-3 if mode == "full" else 3.0e-3
    batch_size = 128
    endpoints = ["PFI", "OS"] if mode == "full" else ["PFI"]

    ckpt_json = CACHE_DIR / f"exp1_pathway_{mode}_partial.json"
    ckpt_oof = CACHE_DIR / f"exp1_pathway_{mode}_partial_oof.npz"
    if not force and ckpt_json.exists() and ckpt_oof.exists():
        all_results = json.loads(ckpt_json.read_text())
        oof_store = dict(np.load(ckpt_oof))
        print(f"[exp1] resuming from partial checkpoint ({len(oof_store)} cached model OOFs)")
    else:
        all_results = {
            "mode": mode,
            "device": str(device),
            "n_patients": int(N),
            "n_genes": int(V),
            "n_edges": int(A_real.sum() // 2),
            "seeds": seeds,
            "survival": {},
            "idh": {},
            "learning_curves": {},
            "paired_tests": {},
        }
        oof_store = {}

    def _save_partial() -> None:
        ckpt_json.write_text(json.dumps(all_results, indent=2))
        np.savez_compressed(ckpt_oof, **oof_store)

    # ---------------------------------------------- 1A. Survival endpoints (PFI / OS) --
    for ep_name in endpoints:
        print(f"\n[exp1:survival:{ep_name}] evaluating across {N_FOLDS} folds x {len(seeds)} seed(s)")
        t_arr = clin[f"{ep_name}.time"].to_numpy(dtype=np.float32)
        e_arr = clin[ep_name].to_numpy(dtype=np.float32)
        strata = (clin["is_gbm"].to_numpy() * 2 + e_arr.astype(int)).astype(int)
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        folds = list(skf.split(np.zeros(N), strata))

        classical_specs = [
            ("PCA + L2 Cox (CS156)", "pca_cox"),
            ("RBF Kernel Cox (CS156)", "rbf_cox"),
            ("XGBoost Cox (CS156)", "xgb_cox"),
            ("Tabular MLP (CS156)", "tab_mlp"),
        ]
        # Tuple: (label, arch, graph_type, readout)
        gnn_specs = [
            ("Set Transformer (Complete Graph)", "set_transformer", "real", "aligned"),
            ("ResGCN (Global Pool — Naive Readout)", "resgcn", "real", "global_pool"),
            ("GCN (Real STRING PPI)", "gcn", "real", "aligned"),
            ("ResGCN (Real STRING PPI)", "resgcn", "real", "aligned"),
            ("GraphSAGE (Real STRING PPI)", "sage", "real", "aligned"),
            ("GATv2 (Real STRING PPI)", "gatv2", "real", "aligned"),
            ("GCN (Rewired Degree-Preserving Null)", "gcn", "rewired", "aligned"),
            ("GCN (Erdos-Renyi Random Null)", "gcn", "random_er", "aligned"),
            ("GCN (Identity No-Edge Null)", "gcn", "no_edge", "aligned"),
            ("ResGCN (Rewired Degree-Preserving Null)", "resgcn", "rewired", "aligned"),
            ("ResGCN (Identity No-Edge Null)", "resgcn", "no_edge", "aligned"),
            ("GATv2 (Rewired Degree-Preserving Null)", "gatv2", "rewired", "aligned"),
            ("GATv2 (Identity No-Edge Null)", "gatv2", "no_edge", "aligned"),
            ("GraphSAGE (Rewired Degree-Preserving Null)", "sage", "rewired", "aligned"),
            ("GraphSAGE (Identity No-Edge Null)", "sage", "no_edge", "aligned"),
        ]

        ep_rows: Dict[str, Dict[str, float]] = all_results["survival"].get(ep_name, {}).get("models", {})
        ep_oofs: Dict[str, np.ndarray] = {}

        # Run classical CS156 baselines
        for label, kind in classical_specs:
            store_key = f"surv_{ep_name}__{kind}"
            if label in ep_rows and store_key in oof_store:
                ep_oofs[label] = oof_store[store_key]
                print(f"  [cached] {label:33s} | Pan={ep_rows[label]['c_pan']:.4f}")
                continue
            oof_seeds = []
            for sd in seeds:
                oof = np.zeros(N, dtype=np.float32)
                for f_idx, (tr, te) in enumerate(folds):
                    Xtr_n, Xte_n = normalize_fold_omics(X_raw[tr], X_raw[te])
                    Xtr_flat = Xtr_n.reshape(len(tr), -1)
                    Xte_flat = Xte_n.reshape(len(te), -1)
                    f_seed = sd + f_idx * 17
                    if kind == "pca_cox":
                        oof[te] = fit_predict_pca_cox(Xtr_flat, t_arr[tr], e_arr[tr], Xte_flat, strata[tr], scale=False, seed=f_seed)
                    elif kind == "rbf_cox":
                        oof[te] = fit_predict_rbf_kernel_cox(Xtr_flat, t_arr[tr], e_arr[tr], Xte_flat, strata[tr], scale=False, seed=f_seed)
                    elif kind == "xgb_cox":
                        oof[te] = fit_predict_xgboost_cox(Xtr_flat, t_arr[tr], e_arr[tr], Xte_flat, strata[tr], seed=f_seed)
                    elif kind == "tab_mlp":
                        oof[te] = fit_predict_tabular_mlp_cox(
                            Xtr_flat, t_arr[tr], e_arr[tr], Xte_flat, strata[tr],
                            device=device, epochs=epochs, seed=f_seed, scale=False,
                        )
                oof_seeds.append(oof)

            mean_oof = np.mean(np.stack(oof_seeds, axis=0), axis=0)
            fold_cs = [safe_c_index(t_arr[te], mean_oof[te], e_arr[te]) for _, te in folds]
            metrics = evaluate_survival_oof(mean_oof, t_arr, e_arr, cohorts, n_boot=400, seed=SEED)
            metrics["c_pan_fold_mean"] = float(np.nanmean(fold_cs))
            metrics["c_pan_fold_sd"] = float(np.nanstd(fold_cs))
            metrics["category"] = "CS156 Baseline"
            metrics["graph_type"] = "none"
            ep_rows[label] = metrics
            ep_oofs[label] = mean_oof
            oof_store[store_key] = mean_oof
            all_results["survival"].setdefault(ep_name, {})["models"] = ep_rows
            _save_partial()
            print(f"  {label:42s} | Pan={metrics['c_pan']:.4f} (fold={metrics['c_pan_fold_mean']:.4f}±{metrics['c_pan_fold_sd']:.3f}) "
                  f"| LGG={metrics['c_lgg']:.4f} | GBM={metrics['c_gbm']:.4f}")

        # Run GNNs + Set Transformer + Readout Ablation + Null Graph Controls
        for label, arch, gtype, readout in gnn_specs:
            key_sfx = f"{arch}_{gtype}" if readout == "aligned" else f"{arch}_{gtype}_{readout}"
            store_key = f"surv_{ep_name}__{key_sfx}"
            if label in ep_rows and store_key in oof_store:
                ep_oofs[label] = oof_store[store_key]
                print(f"  [cached] {label:33s} | Pan={ep_rows[label]['c_pan']:.4f}")
                continue
            oof_seeds = []
            attn_acc = None
            node_w_acc = None
            n_attn = 0
            lc_folds = []

            for s_idx, sd in enumerate(seeds):
                variants = make_graph_variants(A_real, seed=sd)
                g_ops = prepare_graph_tensors(variants[gtype], device=device)
                oof = np.zeros(N, dtype=np.float32)

                for f_idx, (tr, te) in enumerate(folds):
                    Xtr_n, Xte_n = normalize_fold_omics(X_raw[tr], X_raw[te])
                    want_lc = (ep_name == "PFI") and (s_idx == 0) and (gtype == "real") and (readout == "aligned")
                    want_attn = (ep_name == "PFI") and (arch == "gatv2") and (gtype in ("real", "rewired")) and (s_idx == 0)
                    res = train_eval_pathway_gnn_fold(
                        arch=arch,
                        X_tr=Xtr_n,
                        X_te=Xte_n,
                        y_tr=(t_arr[tr], e_arr[tr]),
                        strata_tr=strata[tr],
                        g_ops=g_ops,
                        task="survival",
                        device=device,
                        hidden_dim=hidden_dim,
                        num_layers=2,
                        num_heads=num_heads,
                        epochs=epochs,
                        batch_size=batch_size,
                        lr=lr,
                        seed=sd + f_idx * 17,
                        readout=readout,
                        record_history=want_lc,
                        extract_attention=want_attn,
                    )
                    oof[te] = res["pred"]
                    if want_lc and res["history"]:
                        lc_folds.append(res["history"])
                    if want_attn and res["attn_mean"] is not None:
                        attn_acc = res["attn_mean"] if attn_acc is None else attn_acc + res["attn_mean"]
                        n_attn += 1
                    if want_attn and res["node_w_mean"] is not None:
                        node_w_acc = res["node_w_mean"] if node_w_acc is None else node_w_acc + res["node_w_mean"]
                oof_seeds.append(oof)

            mean_oof = np.mean(np.stack(oof_seeds, axis=0), axis=0)
            fold_cs = [safe_c_index(t_arr[te], mean_oof[te], e_arr[te]) for _, te in folds]
            metrics = evaluate_survival_oof(mean_oof, t_arr, e_arr, cohorts, n_boot=400, seed=SEED)
            metrics["c_pan_fold_mean"] = float(np.nanmean(fold_cs))
            metrics["c_pan_fold_sd"] = float(np.nanstd(fold_cs))
            metrics["category"] = (
                "CS156 Complete Graph" if arch == "set_transformer"
                else ("Readout Ablation" if readout != "aligned"
                      else ("Null Graph Control" if gtype != "real" else "GNN (Real PPI)"))
            )
            metrics["graph_type"] = gtype
            metrics["arch"] = arch
            metrics["readout"] = readout
            ep_rows[label] = metrics
            ep_oofs[label] = mean_oof
            oof_store[store_key] = mean_oof
            all_results["survival"].setdefault(ep_name, {})["models"] = ep_rows

            if lc_folds:
                df_lc = pd.concat([pd.DataFrame(h) for h in lc_folds], ignore_index=True)
                all_results["learning_curves"][label] = (
                    df_lc.groupby("epoch")[["train_loss", "val_loss", "val_metric"]].mean().reset_index().to_dict("records")
                )

            if attn_acc is not None and n_attn > 0:
                np.savez_compressed(
                    CACHE_DIR / f"gatv2_pathway_attn_{gtype}.npz",
                    attn=(attn_acc / n_attn).astype(np.float32),
                    node_w=(node_w_acc / n_attn).astype(np.float32) if node_w_acc is not None else np.zeros(V),
                    genes=genes,
                )

            _save_partial()
            print(f"  {label:42s} | Pan={metrics['c_pan']:.4f} (fold={metrics['c_pan_fold_mean']:.4f}±{metrics['c_pan_fold_sd']:.3f}) "
                  f"| LGG={metrics['c_lgg']:.4f} | GBM={metrics['c_gbm']:.4f}")

        # Compute Topological Gain Ratio Gamma_topo for each GNN family
        gamma_summary = {}
        for fam, lbl_r, lbl_rw, lbl_ne in [
            ("GCN", "GCN (Real STRING PPI)", "GCN (Rewired Degree-Preserving Null)", "GCN (Identity No-Edge Null)"),
            ("ResGCN", "ResGCN (Real STRING PPI)", "ResGCN (Rewired Degree-Preserving Null)", "ResGCN (Identity No-Edge Null)"),
            ("GATv2", "GATv2 (Real STRING PPI)", "GATv2 (Rewired Degree-Preserving Null)", "GATv2 (Identity No-Edge Null)"),
            ("GraphSAGE", "GraphSAGE (Real STRING PPI)", "GraphSAGE (Rewired Degree-Preserving Null)", "GraphSAGE (Identity No-Edge Null)"),
        ]:
            gamma_summary[fam] = {
                "gamma_pan": topological_gain_ratio(ep_rows[lbl_r]["c_pan"], ep_rows[lbl_rw]["c_pan"], ep_rows[lbl_ne]["c_pan"]),
                "gamma_lgg": topological_gain_ratio(ep_rows[lbl_r]["c_lgg"], ep_rows[lbl_rw]["c_lgg"], ep_rows[lbl_ne]["c_lgg"]),
                "gamma_gbm": topological_gain_ratio(ep_rows[lbl_r]["c_gbm"], ep_rows[lbl_rw]["c_gbm"], ep_rows[lbl_ne]["c_gbm"]),
                "delta_real_vs_rewired_pan": ep_rows[lbl_r]["c_pan"] - ep_rows[lbl_rw]["c_pan"],
                "delta_real_vs_rewired_lgg": ep_rows[lbl_r]["c_lgg"] - ep_rows[lbl_rw]["c_lgg"],
                "delta_real_vs_rewired_gbm": ep_rows[lbl_r]["c_gbm"] - ep_rows[lbl_rw]["c_gbm"],
            }

        # Paired bootstrap tests for primary PFI endpoint
        if ep_name == "PFI":
            for a_lbl, b_lbl in [
                ("ResGCN (Real STRING PPI)", "ResGCN (Global Pool — Naive Readout)"),
                ("ResGCN (Real STRING PPI)", "ResGCN (Rewired Degree-Preserving Null)"),
                ("ResGCN (Real STRING PPI)", "Tabular MLP (CS156)"),
                ("GATv2 (Real STRING PPI)", "GATv2 (Rewired Degree-Preserving Null)"),
                ("GATv2 (Real STRING PPI)", "Set Transformer (Complete Graph)"),
                ("GraphSAGE (Real STRING PPI)", "GraphSAGE (Rewired Degree-Preserving Null)"),
                ("GCN (Real STRING PPI)", "GCN (Rewired Degree-Preserving Null)"),
            ]:
                all_results["paired_tests"][f"{a_lbl} vs {b_lbl}"] = paired_bootstrap_delta_c(
                    ep_oofs[a_lbl], ep_oofs[b_lbl], t_arr, e_arr, n_boot=800, seed=SEED
                )

        all_results["survival"][ep_name] = {
            "models": ep_rows,
            "gamma_topo": gamma_summary,
        }

    # ------------------------------------ 1B. WHO CNS5 IDH Prediction (IDH1/2 masked!) --
    print("\n[exp1:idh] WHO CNS5 IDH Mutation Classification (IDH1 & IDH2 strictly MASKED out!)")
    idh_valid = clin["idh_mutant"].notna().to_numpy()
    X_idh = X_raw[idh_valid]
    y_idh = clin.loc[idh_valid, "idh_mutant"].to_numpy(dtype=np.int64)
    c_idh = clin.loc[idh_valid, "cohort"].to_numpy()
    N_idh = len(y_idh)
    strata_idh = (clin.loc[idh_valid, "is_gbm"].to_numpy() * 2 + y_idh).astype(int)
    skf_idh = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds_idh = list(skf_idh.split(np.zeros(N_idh), strata_idh))

    idh_rows: Dict[str, Dict[str, float]] = all_results["idh"].get("models", {})

    for label, kind in [
        ("PCA + L2 Logistic (CS156)", "pca_l2"),
        ("RBF SVM (CS156)", "rbf_svm"),
        ("XGBoost (CS156)", "xgboost"),
        ("Tabular MLP (CS156)", "tab_mlp"),
    ]:
        store_key = f"idh__{kind}"
        if label in idh_rows and store_key in oof_store:
            print(f"  [cached] {label:33s} | AUROC={idh_rows[label]['auroc']:.4f}")
            continue
        oof = np.zeros(N_idh, dtype=np.float32)
        for f_idx, (tr, te) in enumerate(folds_idh):
            Xtr_n, Xte_n = normalize_fold_omics(X_idh[tr], X_idh[te], genes=genes, mask_idh=True)
            Xtr_flat, Xte_flat = Xtr_n.reshape(len(tr), -1), Xte_n.reshape(len(te), -1)
            if kind == "tab_mlp":
                oof[te] = fit_predict_tabular_mlp_binary(
                    Xtr_flat, y_idh[tr], Xte_flat, device=device, epochs=60, seed=SEED + f_idx * 17, scale=False
                )
            else:
                oof[te] = fit_predict_classical_binary(kind, Xtr_flat, y_idh[tr], Xte_flat, scale=False, seed=SEED + f_idx * 17)
        m = evaluate_binary_oof(oof, y_idh, cohorts=c_idh)
        m["category"] = "CS156 Baseline"
        idh_rows[label] = m
        oof_store[store_key] = oof
        all_results["idh"]["models"] = idh_rows
        _save_partial()
        print(f"  {label:42s} | AUROC={m['auroc']:.4f} | LGG={m['auroc_lgg']:.4f} | BalAcc={m['bal_acc']:.4f}")

    variants_idh = make_graph_variants(A_real, seed=SEED)
    for label, arch, gtype in [
        ("Set Transformer (Complete Graph)", "set_transformer", "real"),
        ("GCN (Real STRING PPI)", "gcn", "real"),
        ("ResGCN (Real STRING PPI)", "resgcn", "real"),
        ("GraphSAGE (Real STRING PPI)", "sage", "real"),
        ("GATv2 (Real STRING PPI)", "gatv2", "real"),
        ("GATv2 (Rewired Degree-Preserving Null)", "gatv2", "rewired"),
        ("GATv2 (Identity No-Edge Null)", "gatv2", "no_edge"),
    ]:
        store_key = f"idh__{arch}_{gtype}"
        if label in idh_rows and store_key in oof_store:
            print(f"  [cached] {label:33s} | AUROC={idh_rows[label]['auroc']:.4f}")
            continue
        g_ops = prepare_graph_tensors(variants_idh[gtype], device=device)
        oof = np.zeros(N_idh, dtype=np.float32)
        for f_idx, (tr, te) in enumerate(folds_idh):
            Xtr_n, Xte_n = normalize_fold_omics(X_idh[tr], X_idh[te], genes=genes, mask_idh=True)
            res = train_eval_pathway_gnn_fold(
                arch=arch,
                X_tr=Xtr_n,
                X_te=Xte_n,
                y_tr=y_idh[tr],
                strata_tr=strata_idh[tr],
                g_ops=g_ops,
                task="binary",
                device=device,
                hidden_dim=hidden_dim,
                num_layers=2,
                num_heads=num_heads,
                epochs=30 if mode == "quick" else 75,
                batch_size=batch_size,
                lr=lr,
                seed=SEED + f_idx * 17,
            )
            oof[te] = res["pred"]
        m = evaluate_binary_oof(oof, y_idh, cohorts=c_idh)
        m["category"] = (
            "CS156 Complete Graph" if arch == "set_transformer"
            else ("Null Graph Control" if gtype != "real" else "GNN (Real PPI)")
        )
        idh_rows[label] = m
        oof_store[store_key] = oof
        all_results["idh"]["models"] = idh_rows
        _save_partial()
        print(f"  {label:42s} | AUROC={m['auroc']:.4f} | LGG={m['auroc_lgg']:.4f} | BalAcc={m['bal_acc']:.4f}")

    all_results["idh"] = {
        "models": idh_rows,
        "gamma_topo_gatv2": topological_gain_ratio(
            idh_rows["GATv2 (Real STRING PPI)"]["auroc"],
            idh_rows["GATv2 (Rewired Degree-Preserving Null)"]["auroc"],
            idh_rows["GATv2 (Identity No-Edge Null)"]["auroc"],
        ),
    }

    all_results["elapsed_sec"] = round(time.time() - t0, 1)
    out_json.write_text(json.dumps(all_results, indent=2))
    np.savez_compressed(cache_preds, **oof_store)
    print(f"\n[exp1] saved {out_json} in {all_results['elapsed_sec']}s")
    return all_results


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["quick", "full"], default="quick")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    run_pathway_experiments(mode=args.mode, device_pref=args.device, force=args.force)
