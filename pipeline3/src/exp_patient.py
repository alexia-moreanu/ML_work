"""Experiment 2: Node-Level GNNs on the Slide-Space Patient Similarity Graph (Capstone Payoff).

Directly tackles the Capstone's missing-genomics clinical question across BOTH TCGA-LGG
and TCGA-GBM (869 patients, 1,690 H&E slides aggregated strictly at the patient level):

  2A. Slide-Only Prognosis & WHO IDH Inference via Patient-Graph Message Passing:
      - Representations compared: TITAN (768-d), Prov-GigaPath (768-d), Joint TITAN+GigaPath (1536-d)
      - Clinically honest *Inductive* graph (test patients connect ONLY to training neighbors;
        zero test-to-test edges!) contrasted directly against *Transductive* patient graphs.
      - Apples-to-apples against CS156 baselines (PCA+L2 Cox/LogReg, RBF Kernel/SVM, XGBoost,
        Slide MLP, k-NN Label Propagation) AND an Inductive Rewired Null Graph Control!

  2B. Sequenced-Neighbor Genomic Feature Propagation (Missing Genomics at Inference):
      - On the 571 multimodal glioma patients, training nodes carry BOTH slide embeddings AND
        fold-safe genomic representations (PCA-16 of multi-omics + genomic survival signal),
        with 45% random node masking during training so the GNN learns to infer missing genomics
        from morphologically similar sequenced neighbors!
      - At inference, 100% of test patients have ZERO genomics (slide-only!).
      - Computes Capstone Gap Recovered vs. Oracle Multi-Omics + Rewired Null Control,
        and audits whether GATv2 puts higher attention on IDH-homophilic morphological neighbors!
"""

from __future__ import annotations

import json
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from baselines import (
    fit_predict_classical_binary,
    fit_predict_pca_cox,
    fit_predict_rbf_kernel_cox,
    fit_predict_tabular_mlp_binary,
    fit_predict_tabular_mlp_cox,
    fit_predict_xgboost_cox,
    knn_label_propagation_inductive,
    make_inner_val_split,
)
from build_graphs import (
    add_self_loops_mask,
    build_patient_knn_inductive,
    build_patient_knn_transductive,
    edge_homophily,
    morans_i,
    normalize_adj_sage,
    normalize_directed_inductive_gcn,
    normalized_laplacian,
    rewire_patient_graph_inductive,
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
from gnn_layers import PatientGraphGNN
from survival import (
    cox_ph_loss,
    evaluate_binary_oof,
    evaluate_survival_oof,
    gap_recovered,
    paired_bootstrap_delta_c,
    safe_c_index,
    topological_gain_ratio,
)


def load_patient_slide_cohort() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """Load cached slide embeddings (TITAN, Prov-GigaPath), aligned omics, mask, and clinical."""
    npz = np.load(PROC_DIR / "patient_slide_cohort.npz", allow_pickle=True)
    clin = pd.read_csv(PROC_DIR / "patient_slide_clinical.csv")
    return (
        npz["X_titan"].astype(np.float32),
        npz["X_gigapath"].astype(np.float32),
        npz["X_omics"].astype(np.float32),
        npz["has_omics"].astype(bool),
        clin,
    )


def _l2_norm(X: np.ndarray) -> np.ndarray:
    return (X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)).astype(np.float32)


def _prep_patient_graph_ops(A: np.ndarray, device: torch.device) -> Dict[str, torch.Tensor]:
    A_hat = torch.tensor(normalize_directed_inductive_gcn(A), device=device)
    A_mean = torch.tensor(normalize_adj_sage(A), device=device)
    # Symmetrized Laplacian for spectral Dirichlet energy diagnostic
    A_sym = np.maximum(A, A.T)
    L_sym = torch.tensor(normalized_laplacian(A_sym, add_self_loops=True), device=device)
    mask = add_self_loops_mask(A)
    dst, src = np.where(mask > 0)
    return {
        "A_hat": A_hat,
        "A_mean": A_mean,
        "L_sym": L_sym,
        "edge_dst": torch.tensor(dst, dtype=torch.long, device=device),
        "edge_src": torch.tensor(src, dtype=torch.long, device=device),
    }


def train_eval_patient_gnn_fold(
    arch: str,
    X_all: np.ndarray,
    A_train_val: np.ndarray,
    A_full_eval: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    y_all: Tuple[np.ndarray, np.ndarray] | np.ndarray,
    task: str,
    device: torch.device,
    hidden_dim: int = 128,
    num_layers: int = 2,
    epochs: int = 120,
    lr: float = 1.5e-3,
    weight_decay: float = 2e-2,
    dropout: float = 0.35,
    seed: int = SEED,
    omic_slice: Optional[Tuple[int, int]] = None,
    omic_mask_prob: float = 0.45,
    extract_attention: bool = False,
) -> Dict[str, object]:
    """Train a node-level PatientGraphGNN strictly on ``train_idx``, validate on ``val_idx``,
    and evaluate on ``test_idx`` using the clinically honest inductive graph ``A_full_eval``.

    When ``omic_slice=(start, end)`` is provided (Experiment 2B: Sequenced-Neighbor Propagation),
    ``omic_mask_prob`` of training nodes have their genomic features & observation-flag masked
    each epoch so the GNN learns to propagate genomic signal from sequenced neighbors; validation
    and test nodes ALWAYS have their genomic features 100% zeroed (slide-only inference!).
    """
    set_seed(seed)
    N, D = X_all.shape
    model = PatientGraphGNN(
        arch=arch,
        in_dim=D,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_heads=4,
        dropout=dropout,
        out_dim=1,
    ).to(device)

    ops_tv = _prep_patient_graph_ops(A_train_val, device)
    ops_ev = _prep_patient_graph_ops(A_full_eval, device)

    X_base = torch.tensor(X_all, dtype=torch.float32, device=device)
    tr_t = torch.tensor(train_idx, dtype=torch.long, device=device)
    va_t = torch.tensor(val_idx, dtype=torch.long, device=device)
    te_t = torch.tensor(test_idx, dtype=torch.long, device=device)

    if task == "survival":
        t_all, e_all = y_all
        t_tr = torch.tensor(t_all[train_idx], dtype=torch.float32, device=device)
        e_tr = torch.tensor(e_all[train_idx], dtype=torch.float32, device=device)
    else:
        y_bin = y_all.astype(np.float32)
        y_tr = torch.tensor(y_bin[train_idx], dtype=torch.float32, device=device)
        pos = max(float(y_bin[train_idx].sum()), 1.0)
        neg = max(float(len(train_idx) - pos), 1.0)
        bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / pos], device=device))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # Pre-build masked eval input tensor (val & test nodes NEVER see their own genomics!)
    X_eval_masked = X_base.clone()
    if omic_slice is not None:
        s0, s1 = omic_slice
        X_eval_masked[va_t, s0:s1] = 0.0
        X_eval_masked[te_t, s0:s1] = 0.0

    best_state = None
    best_score = -1.0
    rng = np.random.default_rng(seed)

    for ep in range(epochs):
        model.train()
        opt.zero_grad()

        if omic_slice is not None:
            s0, s1 = omic_slice
            X_in = X_eval_masked.clone()
            # Randomly drop genomics on a subset of training nodes each epoch so GNN learns to propagate
            drop_mask = rng.random(len(train_idx)) < omic_mask_prob
            drop_nodes = train_idx[drop_mask]
            if len(drop_nodes) > 0:
                X_in[torch.tensor(drop_nodes, dtype=torch.long, device=device), s0:s1] = 0.0
        else:
            X_in = X_base

        out_all, _, _ = model(
            X_in, ops_tv["A_hat"], ops_tv["A_mean"], ops_tv["edge_dst"], ops_tv["edge_src"]
        )
        out_tr = out_all[tr_t]
        if task == "survival":
            loss = cox_ph_loss(out_tr, t_tr, e_tr)
        else:
            loss = bce(out_tr, y_tr)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if (ep + 1) % 4 == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                out_v_all, _, _ = model(
                    X_eval_masked, ops_tv["A_hat"], ops_tv["A_mean"], ops_tv["edge_dst"], ops_tv["edge_src"]
                )
                out_v = out_v_all[va_t].cpu().numpy()
                if task == "survival":
                    score_v = safe_c_index(t_all[val_idx], out_v, e_all[val_idx])
                else:
                    pv = 1.0 / (1.0 + np.exp(-np.clip(out_v, -20, 20)))
                    score_v = float(roc_auc_score(y_bin[val_idx], pv)) if len(np.unique(y_bin[val_idx])) == 2 else 0.5
            if np.isfinite(score_v) and score_v > best_score:
                best_score = score_v
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        # For final test evaluation, val nodes are part of the historical training reference
        X_test_in = X_base.clone()
        if omic_slice is not None:
            s0, s1 = omic_slice
            X_test_in[te_t, s0:s1] = 0.0
        out_te_all, energies, attn = model(
            X_test_in, ops_ev["A_hat"], ops_ev["A_mean"], ops_ev["edge_dst"], ops_ev["edge_src"],
            L_sym=ops_ev["L_sym"],
            return_diagnostics=True,
        )
        raw_all = out_te_all.cpu().numpy().astype(np.float32)
        raw_te = raw_all[test_idx]
        if task == "survival":
            tr_vals = raw_all[train_idx]
            mu_tr, sd_tr = float(np.mean(tr_vals)), max(float(np.std(tr_vals)), 1e-5)
            pred_te = ((raw_te - mu_tr) / sd_tr).astype(np.float32)
        else:
            pred_te = (1.0 / (1.0 + np.exp(-np.clip(raw_te, -20, 20)))).astype(np.float32)

    attn_np = attn.cpu().numpy().astype(np.float32) if (extract_attention and attn is not None) else None
    return {"pred": pred_te, "energies": energies, "attn": attn_np}


# ----------------------------------------------------------- Full Exp 2 Runner --
def run_patient_graph_experiments(
    mode: str = "quick",
    device_pref: str = "auto",
    k_default: int = 10,
    force: bool = False,
) -> Dict[str, object]:
    """Run Experiment 2A (Slide-Only Patient Graphs) + 2B (Sequenced-Neighbor Genomic Propagation)."""
    out_json = RESULTS_DIR / f"exp2_patient_{mode}.json"
    cache_preds = CACHE_DIR / f"exp2_patient_{mode}_oof.npz"
    if not force and out_json.exists() and cache_preds.exists():
        print(f"[exp2] using cached results at {out_json}")
        return json.loads(out_json.read_text())

    t0 = time.time()
    device = get_device(device_pref)
    print(f"[exp2] running Slide-Space Patient Similarity Graph experiments (mode={mode}, device={device}, k={k_default})")

    X_titan, X_giga, X_omics, has_omics, clin = load_patient_slide_cohort()
    X_joint = _l2_norm(np.concatenate([_l2_norm(X_titan), _l2_norm(X_giga)], axis=1))
    N = len(clin)
    cohorts = clin["cohort"].to_numpy()
    t_pfi = clin["PFI.time"].to_numpy(dtype=np.float32)
    e_pfi = clin["PFI"].to_numpy(dtype=np.float32)
    y_idh = clin["idh_mutant"].to_numpy(dtype=np.float32)

    seeds = MULTI_SEEDS_FULL if mode == "full" else MULTI_SEEDS_QUICK
    epochs = 110 if mode == "full" else 55
    hidden_dim = 128 if mode == "full" else 64

    # Structural topology audit of the slide-space patient graph before any training
    A_titan_full = build_patient_knn_transductive(X_titan, k=k_default)
    A_giga_full = build_patient_knn_transductive(X_giga, k=k_default)
    A_joint_full = build_patient_knn_transductive(X_joint, k=k_default)

    topo_audit = {}
    for rep_name, A_mat in [("TITAN", A_titan_full), ("Prov-GigaPath", A_giga_full), ("Joint (TITAN+GigaPath)", A_joint_full)]:
        h_coh, h_coh_adj = edge_homophily(A_mat, clin["is_gbm"].to_numpy(dtype=float))
        h_idh, h_idh_adj = edge_homophily(A_mat, y_idh)
        mi_pfi = morans_i(A_mat, np.log1p(t_pfi))
        topo_audit[rep_name] = {
            "cohort_homophily": round(h_coh, 4),
            "cohort_homophily_adj": round(h_coh_adj, 4),
            "idh_homophily": round(h_idh, 4),
            "idh_homophily_adj": round(h_idh_adj, 4),
            "log_pfi_morans_i": round(mi_pfi, 4),
        }
    print("[exp2:topology audit]", json.dumps(topo_audit, indent=2))

    ckpt_json = CACHE_DIR / f"exp2_patient_{mode}_partial.json"
    ckpt_oof = CACHE_DIR / f"exp2_patient_{mode}_partial_oof.npz"
    if not force and ckpt_json.exists() and ckpt_oof.exists():
        results = json.loads(ckpt_json.read_text())
        oof_store = dict(np.load(ckpt_oof))
        print(f"[exp2] resuming from partial checkpoint ({len(oof_store)} cached OOF arrays)")
    else:
        results = {
            "mode": mode,
            "device": str(device),
            "n_patients": int(N),
            "n_multimodal": int(has_omics.sum()),
            "k_default": k_default,
            "topology_audit": topo_audit,
            "slide_only_pfi": {},
            "slide_only_idh": {},
            "representation_comparison": {},
            "missing_genomics_propagation": {},
            "gat_neighbor_homophily_audit": {},
            "paired_tests": {},
        }
        oof_store = {}

    def _save_partial() -> None:
        ckpt_json.write_text(json.dumps(results, indent=2))
        np.savez_compressed(ckpt_oof, **oof_store)

    # --------------------------------------- 2A. Slide-Only Survival (PFI, N=869) --
    print(f"\n[exp2A:slide-only PFI survival] N={N} patients (LGG={(cohorts=='TCGA-LGG').sum()}, GBM={(cohorts=='TCGA-GBM').sum()})")
    strata_pfi = (clin["is_gbm"].to_numpy() * 2 + e_pfi.astype(int)).astype(int)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = list(skf.split(np.zeros(N), strata_pfi))

    pfi_rows: Dict[str, Dict[str, float]] = results.get("slide_only_pfi", {}).get("models", {})
    pfi_oofs: Dict[str, np.ndarray] = {}

    for label, kind in [
        ("PCA + L2 Cox (CS156)", "pca_cox"),
        ("RBF Kernel Cox (CS156)", "rbf_cox"),
        ("XGBoost Cox (CS156)", "xgb_cox"),
        ("Slide MLP (CS156, No Graph)", "mlp"),
        ("k-NN Risk Propagation (Non-Parametric)", "knn_prop"),
    ]:
        skey = f"pat_pfi__{kind}"
        if label in pfi_rows and skey in oof_store:
            pfi_oofs[label] = oof_store[skey]
            print(f"  [cached] {label:33s} | Pan={pfi_rows[label]['c_pan']:.4f}")
            continue
        oof = np.zeros(N, dtype=np.float32)
        for f_idx, (tr, te) in enumerate(folds):
            fs = SEED + f_idx * 17
            if kind == "pca_cox":
                oof[te] = fit_predict_pca_cox(X_joint[tr], t_pfi[tr], e_pfi[tr], X_joint[te], strata_pfi[tr], n_components=48, scale=False, seed=fs)
            elif kind == "rbf_cox":
                oof[te] = fit_predict_rbf_kernel_cox(X_joint[tr], t_pfi[tr], e_pfi[tr], X_joint[te], strata_pfi[tr], scale=False, seed=fs)
            elif kind == "xgb_cox":
                oof[te] = fit_predict_xgboost_cox(X_joint[tr], t_pfi[tr], e_pfi[tr], X_joint[te], strata_pfi[tr], seed=fs)
            elif kind == "mlp":
                oof[te] = fit_predict_tabular_mlp_cox(X_joint[tr], t_pfi[tr], e_pfi[tr], X_joint[te], strata_pfi[tr], device=device, epochs=epochs, seed=fs, scale=False)
            elif kind == "knn_prop":
                A_ind = build_patient_knn_inductive(X_joint, tr, te, k=k_default)
                tr_risk_proxy = fit_predict_pca_cox(X_joint[tr], t_pfi[tr], e_pfi[tr], X_joint[tr], strata_pfi[tr], n_components=32, scale=False, seed=fs)
                oof[te] = knn_label_propagation_inductive(A_ind, tr, te, tr_risk_proxy)
        m = evaluate_survival_oof(oof, t_pfi, e_pfi, cohorts, n_boot=400, seed=SEED)
        m["category"] = "CS156 Baseline"
        pfi_rows[label] = m
        pfi_oofs[label] = oof
        oof_store[skey] = oof
        results.setdefault("slide_only_pfi", {})["models"] = pfi_rows
        _save_partial()
        print(f"  {label:42s} | Pan={m['c_pan']:.4f} | LGG={m['c_lgg']:.4f} | GBM={m['c_gbm']:.4f}")

    pat_specs = [
        ("Patient GCN (Inductive)", "gcn", "inductive"),
        ("Patient ResGCN (Inductive)", "resgcn", "inductive"),
        ("Patient GraphSAGE (Inductive)", "sage", "inductive"),
        ("Patient GATv2 (Inductive)", "gatv2", "inductive"),
        ("Patient GATv2 (Transductive)", "gatv2", "transductive"),
        ("Patient GCN (Rewired Null)", "gcn", "rewired"),
        ("Patient GATv2 (Rewired Null)", "gatv2", "rewired"),
    ]
    for label, arch, gmode in pat_specs:
        skey = f"pat_pfi__{arch}_{gmode}"
        if label in pfi_rows and skey in oof_store:
            pfi_oofs[label] = oof_store[skey]
            print(f"  [cached] {label:33s} | Pan={pfi_rows[label]['c_pan']:.4f}")
            continue
        oof_seeds = []
        for sd in seeds:
            oof = np.zeros(N, dtype=np.float32)
            for f_idx, (tr, te) in enumerate(folds):
                tr_loc, va_loc = make_inner_val_split(strata_pfi[tr], val_frac=0.18, seed=sd + f_idx * 17)
                tr_sub, va_sub = tr[tr_loc], tr[va_loc]

                if gmode == "inductive":
                    A_tv = build_patient_knn_inductive(X_joint, tr_sub, va_sub, k=k_default)
                    A_ev = build_patient_knn_inductive(X_joint, tr, te, k=k_default)
                elif gmode == "transductive":
                    A_tv = build_patient_knn_transductive(X_joint, k=k_default)
                    A_ev = A_tv
                else:
                    A_tv = rewire_patient_graph_inductive(
                        build_patient_knn_inductive(X_joint, tr_sub, va_sub, k=k_default), tr_sub, va_sub, seed=sd + f_idx
                    )
                    A_ev = rewire_patient_graph_inductive(
                        build_patient_knn_inductive(X_joint, tr, te, k=k_default), tr, te, seed=sd + f_idx + 99
                    )

                res = train_eval_patient_gnn_fold(
                    arch=arch,
                    X_all=X_joint,
                    A_train_val=A_tv,
                    A_full_eval=A_ev,
                    train_idx=tr_sub,
                    val_idx=va_sub,
                    test_idx=te,
                    y_all=(t_pfi, e_pfi),
                    task="survival",
                    device=device,
                    hidden_dim=hidden_dim,
                    num_layers=2,
                    epochs=epochs,
                    seed=sd + f_idx * 17,
                )
                oof[te] = res["pred"]
            oof_seeds.append(oof)

        mean_oof = np.mean(np.stack(oof_seeds, axis=0), axis=0)
        m = evaluate_survival_oof(mean_oof, t_pfi, e_pfi, cohorts, n_boot=400, seed=SEED)
        m["category"] = "Null Graph Control" if gmode == "rewired" else ("Transductive GNN" if gmode == "transductive" else "Inductive GNN")
        pfi_rows[label] = m
        pfi_oofs[label] = mean_oof
        oof_store[skey] = mean_oof
        results.setdefault("slide_only_pfi", {})["models"] = pfi_rows
        _save_partial()
        print(f"  {label:42s} | Pan={m['c_pan']:.4f} | LGG={m['c_lgg']:.4f} | GBM={m['c_gbm']:.4f}")

    results["slide_only_pfi"] = {
        "models": pfi_rows,
        "gamma_topo_gatv2": topological_gain_ratio(
            pfi_rows["Patient GATv2 (Inductive)"]["c_pan"],
            pfi_rows["Patient GATv2 (Rewired Null)"]["c_pan"],
            pfi_rows["Slide MLP (CS156, No Graph)"]["c_pan"],
        ),
        "gamma_topo_gcn": topological_gain_ratio(
            pfi_rows["Patient GCN (Inductive)"]["c_pan"],
            pfi_rows["Patient GCN (Rewired Null)"]["c_pan"],
            pfi_rows["Slide MLP (CS156, No Graph)"]["c_pan"],
        ),
    }
    _save_partial()

    # Representation ablation: TITAN vs Prov-GigaPath vs Joint
    print("\n[exp2A:slide representation ablation] TITAN vs Prov-GigaPath vs Joint")
    for rep_name, X_rep in [("TITAN (20x)", X_titan), ("Prov-GigaPath (20x)", X_giga), ("Joint (TITAN+GigaPath)", X_joint)]:
        if rep_name in results.get("representation_comparison", {}):
            print(f"  [cached] {rep_name}")
            continue
        oof_mlp = np.zeros(N, dtype=np.float32)
        oof_gat = np.zeros(N, dtype=np.float32)
        for f_idx, (tr, te) in enumerate(folds):
            fs = SEED + f_idx * 17
            oof_mlp[te] = fit_predict_tabular_mlp_cox(X_rep[tr], t_pfi[tr], e_pfi[tr], X_rep[te], strata_pfi[tr], device=device, epochs=epochs, seed=fs, scale=False)
            tr_loc, va_loc = make_inner_val_split(strata_pfi[tr], val_frac=0.18, seed=fs)
            tr_sub, va_sub = tr[tr_loc], tr[va_loc]
            A_tv = build_patient_knn_inductive(X_rep, tr_sub, va_sub, k=k_default)
            A_ev = build_patient_knn_inductive(X_rep, tr, te, k=k_default)
            res = train_eval_patient_gnn_fold(
                "gatv2", X_rep, A_tv, A_ev, tr_sub, va_sub, te, (t_pfi, e_pfi), "survival",
                device=device, hidden_dim=hidden_dim, epochs=epochs, seed=fs,
            )
            oof_gat[te] = res["pred"]
        results["representation_comparison"][rep_name] = {
            "slide_mlp": evaluate_survival_oof(oof_mlp, t_pfi, e_pfi, cohorts, n_boot=300, seed=SEED),
            "patient_gatv2": evaluate_survival_oof(oof_gat, t_pfi, e_pfi, cohorts, n_boot=300, seed=SEED),
        }
        _save_partial()
        print(f"  {rep_name:24s} | MLP Pan={results['representation_comparison'][rep_name]['slide_mlp']['c_pan']:.4f} "
              f"| GATv2 Pan={results['representation_comparison'][rep_name]['patient_gatv2']['c_pan']:.4f}")

    # ---------------------------- 2A-IDH. Slide-Only WHO CNS5 IDH Classification --
    print("\n[exp2A:slide-only WHO IDH prediction] predicting molecular IDH from H&E slides alone!")
    idh_mask = ~np.isnan(y_idh)
    X_idh = X_joint[idh_mask]
    y_idh_clean = y_idh[idh_mask].astype(np.int64)
    c_idh = cohorts[idh_mask]
    N_idh = len(y_idh_clean)
    strata_idh = ((c_idh == "TCGA-GBM").astype(int) * 2 + y_idh_clean).astype(int)
    folds_idh = list(StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(np.zeros(N_idh), strata_idh))

    idh_rows = results.get("slide_only_idh", {}).get("models", {})
    for label, kind in [
        ("PCA + L2 Logistic (CS156)", "pca_l2"),
        ("RBF SVM (CS156)", "rbf_svm"),
        ("XGBoost (CS156)", "xgboost"),
        ("Slide MLP (CS156, No Graph)", "mlp"),
        ("k-NN Label Propagation", "knn_prop"),
    ]:
        if label in idh_rows:
            print(f"  [cached] {label:33s} | AUROC={idh_rows[label]['auroc']:.4f}")
            continue
        oof = np.zeros(N_idh, dtype=np.float32)
        for f_idx, (tr, te) in enumerate(folds_idh):
            fs = SEED + f_idx * 17
            if kind == "mlp":
                oof[te] = fit_predict_tabular_mlp_binary(X_idh[tr], y_idh_clean[tr], X_idh[te], device=device, epochs=60, seed=fs, scale=False)
            elif kind == "knn_prop":
                A_ind = build_patient_knn_inductive(X_idh, tr, te, k=k_default)
                oof[te] = knn_label_propagation_inductive(A_ind, tr, te, y_idh_clean[tr].astype(np.float32))
            else:
                oof[te] = fit_predict_classical_binary(kind, X_idh[tr], y_idh_clean[tr], X_idh[te], scale=False, seed=fs)
        m = evaluate_binary_oof(oof, y_idh_clean, cohorts=c_idh)
        m["category"] = "CS156 Baseline"
        idh_rows[label] = m
        results.setdefault("slide_only_idh", {})["models"] = idh_rows
        _save_partial()
        print(f"  {label:42s} | AUROC={m['auroc']:.4f} | LGG={m['auroc_lgg']:.4f} | BalAcc={m['bal_acc']:.4f}")

    same_idh_attn_vals, diff_idh_attn_vals = [], []
    for label, arch, gmode in [
        ("Patient GCN (Inductive)", "gcn", "inductive"),
        ("Patient ResGCN (Inductive)", "resgcn", "inductive"),
        ("Patient GraphSAGE (Inductive)", "sage", "inductive"),
        ("Patient GATv2 (Inductive)", "gatv2", "inductive"),
        ("Patient GATv2 (Rewired Null)", "gatv2", "rewired"),
    ]:
        skey = f"pat_idh__{arch}_{gmode}"
        if label in idh_rows and skey in oof_store and (arch != "gatv2" or results.get("gat_neighbor_homophily_audit")):
            print(f"  [cached] {label:33s} | AUROC={idh_rows[label]['auroc']:.4f}")
            continue
        oof = np.zeros(N_idh, dtype=np.float32)
        for f_idx, (tr, te) in enumerate(folds_idh):
            fs = SEED + f_idx * 17
            tr_loc, va_loc = make_inner_val_split(strata_idh[tr], val_frac=0.18, seed=fs)
            tr_sub, va_sub = tr[tr_loc], tr[va_loc]
            if gmode == "inductive":
                A_tv = build_patient_knn_inductive(X_idh, tr_sub, va_sub, k=k_default)
                A_ev = build_patient_knn_inductive(X_idh, tr, te, k=k_default)
            else:
                A_tv = rewire_patient_graph_inductive(build_patient_knn_inductive(X_idh, tr_sub, va_sub, k=k_default), tr_sub, va_sub, seed=fs)
                A_ev = rewire_patient_graph_inductive(build_patient_knn_inductive(X_idh, tr, te, k=k_default), tr, te, seed=fs + 99)

            want_attn = (arch == "gatv2" and gmode == "inductive")
            res = train_eval_patient_gnn_fold(
                arch, X_idh, A_tv, A_ev, tr_sub, va_sub, te, y_idh_clean, "binary",
                device=device, hidden_dim=hidden_dim, epochs=55 if mode == "quick" else 110, seed=fs, extract_attention=want_attn,
            )
            oof[te] = res["pred"]

            if want_attn and res["attn"] is not None:
                attn = res["attn"]
                for u in te:
                    nbrs = np.where(A_ev[u] > 0)[0]
                    for v in nbrs:
                        if y_idh_clean[u] == y_idh_clean[v]:
                            same_idh_attn_vals.append(float(attn[u, v]))
                        else:
                            diff_idh_attn_vals.append(float(attn[u, v]))

        m = evaluate_binary_oof(oof, y_idh_clean, cohorts=c_idh)
        m["category"] = "Null Graph Control" if gmode == "rewired" else "Inductive GNN"
        idh_rows[label] = m
        oof_store[skey] = oof
        results.setdefault("slide_only_idh", {})["models"] = idh_rows
        _save_partial()
        print(f"  {label:42s} | AUROC={m['auroc']:.4f} | LGG={m['auroc_lgg']:.4f} | BalAcc={m['bal_acc']:.4f}")

    results["slide_only_idh"] = {
        "models": idh_rows,
        "gamma_topo_gatv2": topological_gain_ratio(
            idh_rows["Patient GATv2 (Inductive)"]["auroc"],
            idh_rows["Patient GATv2 (Rewired Null)"]["auroc"],
            idh_rows["Slide MLP (CS156, No Graph)"]["auroc"],
        ),
    }
    if same_idh_attn_vals and diff_idh_attn_vals:
        from scipy.stats import mannwhitneyu
        u_stat, p_val = mannwhitneyu(same_idh_attn_vals, diff_idh_attn_vals, alternative="greater")
        results["gat_neighbor_homophily_audit"] = {
            "mean_attn_same_idh": float(np.mean(same_idh_attn_vals)),
            "mean_attn_diff_idh": float(np.mean(diff_idh_attn_vals)),
            "ratio_same_over_diff": float(np.mean(same_idh_attn_vals) / max(np.mean(diff_idh_attn_vals), 1e-8)),
            "n_same_edges": len(same_idh_attn_vals),
            "n_diff_edges": len(diff_idh_attn_vals),
            "mannwhitney_p": float(p_val),
        }
    _save_partial()

    # ---------------- 2B. Capstone Missing-Genomics: Sequenced-Neighbor Propagation --
    print(f"\n[exp2B:missing-genomics propagation] N={has_omics.sum()} multimodal patients -> 100% genomics withheld at test!")
    mm_idx = np.where(has_omics)[0]
    X_mm_slide = X_joint[mm_idx]
    X_mm_omics = X_omics[mm_idx]
    t_mm = t_pfi[mm_idx]
    e_mm = e_pfi[mm_idx]
    c_mm = cohorts[mm_idx]
    N_mm = len(mm_idx)
    strata_mm = ((c_mm == "TCGA-GBM").astype(int) * 2 + e_mm.astype(int)).astype(int)
    folds_mm = list(StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(np.zeros(N_mm), strata_mm))

    mm_rows = results.get("missing_genomics_propagation", {}).get("models", {})
    mm_oofs: Dict[str, np.ndarray] = {}

    if not ("Oracle Multimodal (Slide + True Omics)" in mm_rows and "mm_prop__slide_only" in oof_store):
        oof_oracle = np.zeros(N_mm, dtype=np.float32)
        oof_slide_only = np.zeros(N_mm, dtype=np.float32)
        oof_knn_omic_imp = np.zeros(N_mm, dtype=np.float32)

        for f_idx, (tr, te) in enumerate(folds_mm):
            fs = SEED + f_idx * 17
            om_tr_flat = X_mm_omics[tr].reshape(len(tr), -1)
            om_te_flat = X_mm_omics[te].reshape(len(te), -1)
            sc = StandardScaler()
            om_tr_s = sc.fit_transform(om_tr_flat)
            om_te_s = sc.transform(om_te_flat)
            pca = PCA(n_components=24, random_state=fs)
            z_om_tr = pca.fit_transform(om_tr_s).astype(np.float32)
            z_om_te = pca.transform(om_te_s).astype(np.float32)
            z_om_tr_n = _l2_norm(z_om_tr)
            z_om_te_n = _l2_norm(z_om_te)

            # Balanced multimodal late-fusion Cox (avoids 1536 slide dims drowning out 24 omics PCs!)
            r_slide_tr = fit_predict_pca_cox(X_mm_slide[tr], t_mm[tr], e_mm[tr], X_mm_slide[tr], strata_mm[tr], n_components=32, scale=False, seed=fs)
            r_slide_te = fit_predict_pca_cox(X_mm_slide[tr], t_mm[tr], e_mm[tr], X_mm_slide[te], strata_mm[tr], n_components=32, scale=False, seed=fs)
            r_om_tr = fit_predict_pca_cox(z_om_tr_n, t_mm[tr], e_mm[tr], z_om_tr_n, strata_mm[tr], n_components=24, scale=False, seed=fs)
            r_om_te = fit_predict_pca_cox(z_om_tr_n, t_mm[tr], e_mm[tr], z_om_te_n, strata_mm[tr], n_components=24, scale=False, seed=fs)
            z_s_te = (r_slide_te - np.mean(r_slide_tr)) / max(float(np.std(r_slide_tr)), 1e-5)
            z_o_te = (r_om_te - np.mean(r_om_tr)) / max(float(np.std(r_om_tr)), 1e-5)
            oof_oracle[te] = (0.5 * z_s_te + 0.5 * z_o_te).astype(np.float32)

            oof_slide_only[te] = fit_predict_tabular_mlp_cox(
                X_mm_slide[tr], t_mm[tr], e_mm[tr], X_mm_slide[te], strata_mm[tr],
                device=device, epochs=epochs, seed=fs, scale=False,
            )

            A_ind = build_patient_knn_inductive(X_mm_slide, tr, te, k=k_default)
            z_om_imp_te = _l2_norm(knn_label_propagation_inductive(A_ind, tr, te, z_om_tr_n))
            r_imp_te = fit_predict_pca_cox(z_om_tr_n, t_mm[tr], e_mm[tr], z_om_imp_te, strata_mm[tr], n_components=24, scale=False, seed=fs)
            z_imp_te = (r_imp_te - np.mean(r_om_tr)) / max(float(np.std(r_om_tr)), 1e-5)
            oof_knn_omic_imp[te] = (0.5 * z_s_te + 0.5 * z_imp_te).astype(np.float32)

        for lbl, skey, oof_v, cat in [
            ("Oracle Multimodal (Slide + True Omics)", "mm_prop__oracle", oof_oracle, "Upper Bound"),
            ("Slide-Only MLP (0% Omics)", "mm_prop__slide_only", oof_slide_only, "Slide-Only Baseline"),
            ("Slide k-NN Omics Imputation + Cox", "mm_prop__knn_imp", oof_knn_omic_imp, "Non-Parametric Graph"),
        ]:
            m = evaluate_survival_oof(oof_v, t_mm, e_mm, c_mm, n_boot=400, seed=SEED)
            m["category"] = cat
            mm_rows[lbl] = m
            mm_oofs[lbl] = oof_v
            oof_store[skey] = oof_v
            print(f"  {lbl:44s} | Pan={m['c_pan']:.4f} | LGG={m['c_lgg']:.4f} | GBM={m['c_gbm']:.4f}")
        results.setdefault("missing_genomics_propagation", {})["models"] = mm_rows
        _save_partial()
    else:
        mm_oofs["Oracle Multimodal (Slide + True Omics)"] = oof_store["mm_prop__oracle"]
        mm_oofs["Slide-Only MLP (0% Omics)"] = oof_store["mm_prop__slide_only"]
        mm_oofs["Slide k-NN Omics Imputation + Cox"] = oof_store["mm_prop__knn_imp"]
        print("  [cached] Oracle / Slide-Only MLP / k-NN Imputation")

    for lbl, arch, gmode in [
        ("Seq-Neighbor Propagated GCN (Inductive)", "gcn", "inductive"),
        ("Seq-Neighbor Propagated ResGCN (Inductive)", "resgcn", "inductive"),
        ("Seq-Neighbor Propagated GraphSAGE (Inductive)", "sage", "inductive"),
        ("Seq-Neighbor Propagated GATv2 (Inductive)", "gatv2", "inductive"),
        ("Seq-Neighbor Propagated GATv2 (Rewired Null)", "gatv2", "rewired"),
    ]:
        skey = f"mm_prop__{arch}_{gmode}"
        if lbl in mm_rows and skey in oof_store:
            mm_oofs[lbl] = oof_store[skey]
            print(f"  [cached] {lbl:35s} | Pan={mm_rows[lbl]['c_pan']:.4f}")
            continue
        oof = np.zeros(N_mm, dtype=np.float32)
        for f_idx, (tr, te) in enumerate(folds_mm):
            fs = SEED + f_idx * 17
            tr_loc, va_loc = make_inner_val_split(strata_mm[tr], val_frac=0.18, seed=fs)
            tr_sub, va_sub = tr[tr_loc], tr[va_loc]

            om_all_flat = X_mm_omics.reshape(N_mm, -1)
            sc = StandardScaler().fit(om_all_flat[tr_sub])
            pca = PCA(n_components=24, random_state=fs).fit(sc.transform(om_all_flat[tr_sub]))
            z_om_all = _l2_norm(pca.transform(sc.transform(om_all_flat)))
            obs_flag = np.ones((N_mm, 1), dtype=np.float32)

            X_combo = np.concatenate([X_mm_slide, z_om_all, obs_flag], axis=1).astype(np.float32)
            omic_slice = (X_mm_slide.shape[1], X_combo.shape[1])

            if gmode == "inductive":
                A_tv = build_patient_knn_inductive(X_mm_slide, tr_sub, va_sub, k=k_default)
                A_ev = build_patient_knn_inductive(X_mm_slide, tr, te, k=k_default)
            else:
                A_tv = rewire_patient_graph_inductive(build_patient_knn_inductive(X_mm_slide, tr_sub, va_sub, k=k_default), tr_sub, va_sub, seed=fs)
                A_ev = rewire_patient_graph_inductive(build_patient_knn_inductive(X_mm_slide, tr, te, k=k_default), tr, te, seed=fs + 99)

            res = train_eval_patient_gnn_fold(
                arch=arch,
                X_all=X_combo,
                A_train_val=A_tv,
                A_full_eval=A_ev,
                train_idx=tr_sub,
                val_idx=va_sub,
                test_idx=te,
                y_all=(t_mm, e_mm),
                task="survival",
                device=device,
                hidden_dim=hidden_dim,
                num_layers=2,
                epochs=epochs,
                seed=fs,
                omic_slice=omic_slice,
                omic_mask_prob=0.45,
            )
            oof[te] = res["pred"]

        m = evaluate_survival_oof(oof, t_mm, e_mm, c_mm, n_boot=400, seed=SEED)
        m["category"] = "Null Graph Control" if gmode == "rewired" else "Missing-Genomics GNN"
        m["gap_recovered_pan"] = gap_recovered(m["c_pan"], mm_rows["Slide-Only MLP (0% Omics)"]["c_pan"], mm_rows["Oracle Multimodal (Slide + True Omics)"]["c_pan"])
        m["gap_recovered_lgg"] = gap_recovered(m["c_lgg"], mm_rows["Slide-Only MLP (0% Omics)"]["c_lgg"], mm_rows["Oracle Multimodal (Slide + True Omics)"]["c_lgg"])
        mm_rows[lbl] = m
        mm_oofs[lbl] = oof
        oof_store[skey] = oof
        results.setdefault("missing_genomics_propagation", {})["models"] = mm_rows
        _save_partial()
        print(f"  {lbl:44s} | Pan={m['c_pan']:.4f} (GapRec={m['gap_recovered_pan']:.2f}) "
              f"| LGG={m['c_lgg']:.4f} | GBM={m['c_gbm']:.4f}")

    for lbl, m in mm_rows.items():
        if m.get("category") in ("Missing-Genomics GNN", "Null Graph Control", "Non-Parametric Graph"):
            m["gap_recovered_pan"] = gap_recovered(m["c_pan"], mm_rows["Slide-Only MLP (0% Omics)"]["c_pan"], mm_rows["Oracle Multimodal (Slide + True Omics)"]["c_pan"])
            m["gap_recovered_lgg"] = gap_recovered(m["c_lgg"], mm_rows["Slide-Only MLP (0% Omics)"]["c_lgg"], mm_rows["Oracle Multimodal (Slide + True Omics)"]["c_lgg"])
            m["gap_recovered_gbm"] = gap_recovered(m["c_gbm"], mm_rows["Slide-Only MLP (0% Omics)"]["c_gbm"], mm_rows["Oracle Multimodal (Slide + True Omics)"]["c_gbm"])

    results["missing_genomics_propagation"] = {
        "models": mm_rows,
        "gamma_topo_gatv2": topological_gain_ratio(
            mm_rows["Seq-Neighbor Propagated GATv2 (Inductive)"]["c_pan"],
            mm_rows["Seq-Neighbor Propagated GATv2 (Rewired Null)"]["c_pan"],
            mm_rows["Slide-Only MLP (0% Omics)"]["c_pan"],
        ),
    }

    results["paired_tests"] = {
        "Patient GATv2 vs Slide MLP (PFI, N=869)": paired_bootstrap_delta_c(
            pfi_oofs["Patient GATv2 (Inductive)"], pfi_oofs["Slide MLP (CS156, No Graph)"], t_pfi, e_pfi, n_boot=800, seed=SEED
        ),
        "Patient GATv2 vs Rewired Null (PFI, N=869)": paired_bootstrap_delta_c(
            pfi_oofs["Patient GATv2 (Inductive)"], pfi_oofs["Patient GATv2 (Rewired Null)"], t_pfi, e_pfi, n_boot=800, seed=SEED
        ),
        "Seq-Neighbor GATv2 vs Slide-Only MLP (N=571)": paired_bootstrap_delta_c(
            mm_oofs["Seq-Neighbor Propagated GATv2 (Inductive)"], mm_oofs["Slide-Only MLP (0% Omics)"], t_mm, e_mm, n_boot=800, seed=SEED
        ),
        "Seq-Neighbor GATv2 vs Rewired Null (N=571)": paired_bootstrap_delta_c(
            mm_oofs["Seq-Neighbor Propagated GATv2 (Inductive)"], mm_oofs["Seq-Neighbor Propagated GATv2 (Rewired Null)"], t_mm, e_mm, n_boot=800, seed=SEED
        ),
    }

    results["elapsed_sec"] = round(time.time() - t0, 1)
    out_json.write_text(json.dumps(results, indent=2))
    np.savez_compressed(cache_preds, **oof_store)
    print(f"\n[exp2] saved {out_json} in {results['elapsed_sec']}s")
    return results


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["quick", "full"], default="quick")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    run_patient_graph_experiments(mode=args.mode, device_pref=args.device, force=args.force)
