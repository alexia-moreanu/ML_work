"""Deep Geometric Deep Learning Diagnostics (Oversmoothing, Homophily k-Sweep, Pathway Attention, Cox F3 Bug).

Produces the mechanistic evidence that transforms GNN experiments into deep ML meta-knowledge:
1. Oversmoothing Depth Sweep (L = 1, 2, 3, 4, 6, 8) on BOTH the Pathway Graph and Patient Graph:
   Tracks exact final-layer Normalized Dirichlet Energy E(H^{(L)}) alongside held-out C-index
   for vanilla GCN vs. ResGCN vs. GraphSAGE vs. GATv2.
2. Neighborhood Size k-Sweep (k = 3, 5, 10, 15, 25, 40) on the Slide-Space Patient Graph:
   Tracks Edge Homophily (h_edge, h_adj for WHO IDH & Cohort), Moran's I survival autocorrelation,
   and held-out Inductive GATv2 / GCN performance as neighborhoods widen from sparse to dense.
3. Biological Pathway Interpretability Audit:
   Analyzes GATv2's learned PPI edge attention weights (Real STRING vs. Rewired Null) and tests
   statistical enrichment on canonical WHO CNS5 glioma drivers (IDH1/2, EGFR, PTEN, TP53, CDKN2A,
   CDK4, PIK3CA, VEGFA, HIF1A, ATRX).
4. Exact Breslow Cox vs. Unsorted CoxLoss2 (Capstone Finding F3 Bridge):
   Directly measures the C-index cost of unsorted risk sets on identical shuffled glioma batches.
"""

from __future__ import annotations

import json
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.stats import mannwhitneyu
from sklearn.model_selection import StratifiedKFold

from baselines import make_inner_val_split
from build_graphs import (
    build_patient_knn_inductive,
    build_patient_knn_transductive,
    edge_homophily,
    make_graph_variants,
    morans_i,
)
from config import (
    CACHE_DIR,
    CORE_GLIOMA_DRIVERS,
    N_FOLDS,
    PROC_DIR,
    RESULTS_DIR,
    SEED,
    get_device,
    set_seed,
)
from exp_pathway import load_pathway_cohort, normalize_fold_omics, prepare_graph_tensors, train_eval_pathway_gnn_fold
from exp_patient import _l2_norm, load_patient_slide_cohort, train_eval_patient_gnn_fold
from gnn_layers import PathwayGNN
from survival import cox_ph_loss, cox_ph_loss_unsorted_buggy, safe_c_index


# -------------------------------------------- 1. Oversmoothing Depth Sweep --
def run_oversmoothing_sweep(
    device: torch.device,
    depths: Tuple[int, ...] = (1, 2, 3, 4, 6, 8),
    mode: str = "quick",
    existing: Dict[str, List[Dict]] | None = None,
    on_update=None,
) -> Dict[str, object]:
    """Measure Dirichlet Energy E(H^{(L)}) and held-out C-index across GNN depth L = 1..8."""
    print(f"\n[diag:oversmoothing] sweeping depths {depths} on Pathway Graph & Patient Graph...")
    archs = ["gcn", "resgcn", "sage", "gatv2"]
    n_eval_folds = N_FOLDS if mode == "full" else 2

    pw_records: List[Dict] = list((existing or {}).get("pathway", []))
    pat_records: List[Dict] = list((existing or {}).get("patient", []))
    done_pw = {(r["arch"], int(r["depth"])) for r in pw_records}
    done_pat = {(r["arch"], int(r["depth"])) for r in pat_records}

    # A. Biological Pathway Graph depth sweep
    X_pw, A_pw, genes, clin_pw = load_pathway_cohort()
    t_pw = clin_pw["PFI.time"].to_numpy(dtype=np.float32)
    e_pw = clin_pw["PFI"].to_numpy(dtype=np.float32)
    strata_pw = (clin_pw["is_gbm"].to_numpy() * 2 + e_pw.astype(int)).astype(int)
    folds_pw = list(StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(np.zeros(len(t_pw)), strata_pw))
    g_ops_pw = prepare_graph_tensors(A_pw, device)

    for arch in archs:
        for L in depths:
            if (arch, int(L)) in done_pw:
                print(f"  [cached pathway] {arch:7s} L={L}")
                continue
            cs, e_finals = [], []
            for f_idx in range(n_eval_folds):
                tr, te = folds_pw[f_idx]
                Xtr_n, Xte_n = normalize_fold_omics(X_pw[tr], X_pw[te])
                res = train_eval_pathway_gnn_fold(
                    arch=arch,
                    X_tr=Xtr_n,
                    X_te=Xte_n,
                    y_tr=(t_pw[tr], e_pw[tr]),
                    strata_tr=strata_pw[tr],
                    g_ops=g_ops_pw,
                    task="survival",
                    device=device,
                    hidden_dim=32 if mode == "quick" else 48,
                    num_layers=L,
                    num_heads=2 if mode == "quick" else 4,
                    epochs=22 if mode == "quick" else 55,
                    batch_size=128,
                    lr=3.0e-3 if mode == "quick" else 1.5e-3,
                    seed=SEED + f_idx * 17,
                )
                cs.append(safe_c_index(t_pw[te], res["pred"], e_pw[te]))
                if res["energies"]:
                    e_finals.append(res["energies"][-1])
            rec = {
                "arch": arch,
                "depth": int(L),
                "c_index_mean": float(np.nanmean(cs)),
                "c_index_sd": float(np.nanstd(cs)),
                "dirichlet_energy": float(np.nanmean(e_finals)) if e_finals else float("nan"),
            }
            pw_records.append(rec)
            if on_update is not None:
                on_update({"pathway": pw_records, "patient": pat_records})
            print(f"  [pathway] {arch:7s} L={L} | C={rec['c_index_mean']:.4f} | E(H^L)={rec['dirichlet_energy']:.4f}")

    # B. Slide-Space Patient Similarity Graph depth sweep
    X_titan, X_giga, _, _, clin_sl = load_patient_slide_cohort()
    X_joint = _l2_norm(np.concatenate([_l2_norm(X_titan), _l2_norm(X_giga)], axis=1))
    t_sl = clin_sl["PFI.time"].to_numpy(dtype=np.float32)
    e_sl = clin_sl["PFI"].to_numpy(dtype=np.float32)
    strata_sl = (clin_sl["is_gbm"].to_numpy() * 2 + e_sl.astype(int)).astype(int)
    folds_sl = list(StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(np.zeros(len(t_sl)), strata_sl))

    for arch in archs:
        for L in depths:
            if (arch, int(L)) in done_pat:
                print(f"  [cached patient] {arch:7s} L={L}")
                continue
            cs, e_finals = [], []
            for f_idx in range(n_eval_folds):
                tr, te = folds_sl[f_idx]
                fs = SEED + f_idx * 17
                tr_loc, va_loc = make_inner_val_split(strata_sl[tr], val_frac=0.18, seed=fs)
                tr_sub, va_sub = tr[tr_loc], tr[va_loc]
                A_tv = build_patient_knn_inductive(X_joint, tr_sub, va_sub, k=10)
                A_ev = build_patient_knn_inductive(X_joint, tr, te, k=10)
                res = train_eval_patient_gnn_fold(
                    arch=arch,
                    X_all=X_joint,
                    A_train_val=A_tv,
                    A_full_eval=A_ev,
                    train_idx=tr_sub,
                    val_idx=va_sub,
                    test_idx=te,
                    y_all=(t_sl, e_sl),
                    task="survival",
                    device=device,
                    hidden_dim=64 if mode == "quick" else 96,
                    num_layers=L,
                    epochs=36 if mode == "quick" else 95,
                    seed=fs,
                )
                cs.append(safe_c_index(t_sl[te], res["pred"], e_sl[te]))
                if res["energies"]:
                    e_finals.append(res["energies"][-1])
            rec = {
                "arch": arch,
                "depth": int(L),
                "c_index_mean": float(np.nanmean(cs)),
                "c_index_sd": float(np.nanstd(cs)),
                "dirichlet_energy": float(np.nanmean(e_finals)) if e_finals else float("nan"),
            }
            pat_records.append(rec)
            if on_update is not None:
                on_update({"pathway": pw_records, "patient": pat_records})
            print(f"  [patient] {arch:7s} L={L} | C={rec['c_index_mean']:.4f} | E(H^L)={rec['dirichlet_energy']:.4f}")

    return {"pathway": pw_records, "patient": pat_records}


# ------------------------------------ 2. Patient Graph k-Sweep & Homophily --
def run_k_homophily_sweep(
    device: torch.device,
    ks: Tuple[int, ...] = (3, 5, 10, 15, 25, 40),
    mode: str = "quick",
    existing: List[Dict[str, float]] | None = None,
    on_update=None,
) -> List[Dict[str, float]]:
    """Sweep neighborhood size k on the slide patient graph: homophily, Moran's I, and GNN C-index."""
    print(f"\n[diag:k-sweep] sweeping patient graph k in {ks}...")
    X_titan, X_giga, _, _, clin = load_patient_slide_cohort()
    X_joint = _l2_norm(np.concatenate([_l2_norm(X_titan), _l2_norm(X_giga)], axis=1))
    t_pfi = clin["PFI.time"].to_numpy(dtype=np.float32)
    e_pfi = clin["PFI"].to_numpy(dtype=np.float32)
    y_idh = clin["idh_mutant"].to_numpy(dtype=np.float32)
    strata = (clin["is_gbm"].to_numpy() * 2 + e_pfi.astype(int)).astype(int)
    folds = list(StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(np.zeros(len(t_pfi)), strata))
    n_eval_folds = N_FOLDS if mode == "full" else 2

    rows: List[Dict[str, float]] = list(existing or [])
    done_k = {int(r["k"]) for r in rows}

    for k in ks:
        if int(k) in done_k:
            print(f"  [cached k-sweep] k={k}")
            continue
        A_full = build_patient_knn_transductive(X_joint, k=k)
        h_coh, h_coh_adj = edge_homophily(A_full, clin["is_gbm"].to_numpy(dtype=float))
        h_idh, h_idh_adj = edge_homophily(A_full, y_idh)
        mi_pfi = morans_i(A_full, np.log1p(t_pfi))

        c_gcn, c_gat = [], []
        for f_idx in range(n_eval_folds):
            tr, te = folds[f_idx]
            fs = SEED + f_idx * 17
            tr_loc, va_loc = make_inner_val_split(strata[tr], val_frac=0.18, seed=fs)
            tr_sub, va_sub = tr[tr_loc], tr[va_loc]
            A_tv = build_patient_knn_inductive(X_joint, tr_sub, va_sub, k=k)
            A_ev = build_patient_knn_inductive(X_joint, tr, te, k=k)
            for arch, bucket in (("gcn", c_gcn), ("gatv2", c_gat)):
                res = train_eval_patient_gnn_fold(
                    arch, X_joint, A_tv, A_ev, tr_sub, va_sub, te, (t_pfi, e_pfi), "survival",
                    device=device, hidden_dim=64 if mode == "quick" else 96, num_layers=2,
                    epochs=36 if mode == "quick" else 95, seed=fs,
                )
                bucket.append(safe_c_index(t_pfi[te], res["pred"], e_pfi[te]))

        rec = {
            "k": int(k),
            "idh_homophily": round(h_idh, 4),
            "idh_homophily_adj": round(h_idh_adj, 4),
            "cohort_homophily_adj": round(h_coh_adj, 4),
            "log_pfi_morans_i": round(mi_pfi, 4),
            "gcn_c_index": float(np.nanmean(c_gcn)),
            "gatv2_c_index": float(np.nanmean(c_gat)),
        }
        rows.append(rec)
        if on_update is not None:
            on_update(rows)
        print(f"  k={k:2d} | IDH h_adj={rec['idh_homophily_adj']:.3f} | MoranI={rec['log_pfi_morans_i']:.3f} "
              f"| GCN C={rec['gcn_c_index']:.4f} | GATv2 C={rec['gatv2_c_index']:.4f}")
    return rows


# ----------------------------------- 3. Biological Pathway Attention Audit --
def run_pathway_attention_audit() -> Dict[str, object]:
    """Analyze exported GATv2 attention on real STRING PPI vs. rewired null for driver enrichment."""
    attn_real_path = CACHE_DIR / "gatv2_pathway_attn_real.npz"
    attn_rw_path = CACHE_DIR / "gatv2_pathway_attn_rewired.npz"
    if not attn_real_path.exists():
        return {"status": "missing_exp1_attention_cache"}

    meta = json.loads((PROC_DIR / "pathway_graph.json").read_text())
    gene_pathways = meta["gene_pathways"]
    drivers = set(CORE_GLIOMA_DRIVERS)

    X_pw, A_real, genes, _ = load_pathway_cohort()
    real_npz = np.load(attn_real_path, allow_pickle=True)
    attn_real = real_npz["attn"]
    node_w_real = real_npz["node_w"]

    # Symmetrize non-self edge attention scores across directed edge pairs
    n = len(genes)
    edge_records = []
    driver_attns, bg_attns = [], []
    for i in range(n):
        for j in range(i + 1, n):
            if A_real[i, j] > 0:
                score = 0.5 * (float(attn_real[i, j]) + float(attn_real[j, i]))
                ga, gb = str(genes[i]), str(genes[j])
                n_drv = int(ga in drivers) + int(gb in drivers)
                edge_records.append({
                    "gene_a": ga,
                    "gene_b": gb,
                    "attention": score,
                    "both_drivers": n_drv == 2,
                    "any_driver": n_drv >= 1,
                    "pathways_a": gene_pathways.get(ga, []),
                    "pathways_b": gene_pathways.get(gb, []),
                })
                if n_drv >= 1:
                    driver_attns.append(score)
                else:
                    bg_attns.append(score)

    edge_records.sort(key=lambda r: r["attention"], reverse=True)
    u_stat, p_drv = mannwhitneyu(driver_attns, bg_attns, alternative="greater") if (driver_attns and bg_attns) else (np.nan, np.nan)

    # Top genes by readout attention gate weight
    top_genes = sorted(
        [{"gene": str(genes[i]), "weight": float(node_w_real[i]), "is_driver": str(genes[i]) in drivers,
          "pathways": gene_pathways.get(str(genes[i]), [])} for i in range(n)],
        key=lambda r: r["weight"],
        reverse=True,
    )
    drv_node_w = [r["weight"] for r in top_genes if r["is_driver"]]
    bg_node_w = [r["weight"] for r in top_genes if not r["is_driver"]]
    _, p_node_drv = mannwhitneyu(drv_node_w, bg_node_w, alternative="greater") if (drv_node_w and bg_node_w) else (np.nan, np.nan)

    # Compare attention entropy (sharpness) real vs rewired
    def _mean_row_entropy(mat: np.ndarray, adj_mask: np.ndarray) -> float:
        ent = []
        for i in range(mat.shape[0]):
            p = mat[i][adj_mask[i] > 0]
            p = p / np.maximum(p.sum(), 1e-12)
            p = p[p > 1e-12]
            ent.append(float(-np.sum(p * np.log(p))))
        return float(np.mean(ent))

    mask_real = A_real.copy()
    np.fill_diagonal(mask_real, 1.0)
    ent_real = _mean_row_entropy(attn_real, mask_real)

    ent_rw = float("nan")
    if attn_rw_path.exists():
        attn_rw = np.load(attn_rw_path, allow_pickle=True)["attn"]
        A_rw = make_graph_variants(A_real, seed=SEED)["rewired"]
        np.fill_diagonal(A_rw, 1.0)
        ent_rw = _mean_row_entropy(attn_rw, A_rw)

    return {
        "top_20_edges": edge_records[:20],
        "top_20_genes": top_genes[:20],
        "driver_edge_mean_attn": float(np.mean(driver_attns)),
        "background_edge_mean_attn": float(np.mean(bg_attns)),
        "driver_edge_enrichment_p": float(p_drv),
        "driver_gene_mean_readout_w": float(np.mean(drv_node_w)),
        "background_gene_mean_readout_w": float(np.mean(bg_node_w)),
        "driver_gene_enrichment_p": float(p_node_drv),
        "attn_entropy_real": round(ent_real, 4),
        "attn_entropy_rewired": round(ent_rw, 4),
    }


# --------------------- 4. Exact Breslow Cox vs. CATfusion F3 Unsorted Bug --
def run_cox_f3_ablation(device: torch.device, mode: str = "quick") -> Dict[str, float]:
    """Quantify the direct C-index cost of unsorted risk sets (CATfusion Finding F3) on Pan-Glioma."""
    print("\n[diag:cox-f3] comparing Exact Time-Sorted Breslow Cox vs. Unsorted CoxLoss2 (CATfusion F3 bug)...")
    X_pw, A_pw, _, clin = load_pathway_cohort()
    t_arr = clin["PFI.time"].to_numpy(dtype=np.float32)
    e_arr = clin["PFI"].to_numpy(dtype=np.float32)
    strata = (clin["is_gbm"].to_numpy() * 2 + e_arr.astype(int)).astype(int)
    folds = list(StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(np.zeros(len(t_arr)), strata))
    g_ops = prepare_graph_tensors(A_pw, device)

    results = {}
    for loss_name, use_buggy in [("exact_breslow_cox", False), ("unsorted_coxloss2_buggy", True)]:
        oof = np.zeros(len(t_arr), dtype=np.float32)
        for f_idx, (tr, te) in enumerate(folds):
            fs = SEED + f_idx * 17
            set_seed(fs)
            Xtr_n, Xte_n = normalize_fold_omics(X_pw[tr], X_pw[te])
            tr_sub, va_sub = make_inner_val_split(strata[tr], val_frac=0.18, seed=fs)
            model = PathwayGNN("gatv2", in_channels=3, hidden_dim=32 if mode == "quick" else 48, num_layers=2, dropout=0.25, num_nodes=X_pw.shape[1]).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3 if mode == "quick" else 1.5e-3, weight_decay=2e-2)
            rng = np.random.default_rng(fs)
            best_state, best_c = None, -1.0
            epochs = 32 if mode == "quick" else 70

            for ep in range(epochs):
                model.train()
                perm = rng.permutation(len(tr_sub))
                for s in range(0, len(perm), 128):
                    idx = tr_sub[perm[s : s + 128]]
                    if len(idx) < 16 or e_arr[tr[idx]].sum() < 1:
                        continue
                    opt.zero_grad()
                    pred, _, _, _ = model(
                        torch.tensor(Xtr_n[idx], device=device), g_ops["A_hat"], g_ops["A_mean"],
                        g_ops["edge_dst"], g_ops["edge_src"], attn_bias=g_ops.get("attn_bias"),
                    )
                    tb = torch.tensor(t_arr[tr[idx]], dtype=torch.float32, device=device)
                    eb = torch.tensor(e_arr[tr[idx]], dtype=torch.float32, device=device)
                    loss = cox_ph_loss_unsorted_buggy(pred, tb, eb) if use_buggy else cox_ph_loss(pred, tb, eb)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()

                if (ep + 1) % 5 == 0 or ep == epochs - 1:
                    model.eval()
                    with torch.no_grad():
                        pv, _, _, _ = model(
                            torch.tensor(Xtr_n[va_sub], device=device), g_ops["A_hat"], g_ops["A_mean"],
                            g_ops["edge_dst"], g_ops["edge_src"], attn_bias=g_ops.get("attn_bias"),
                        )
                    cv = safe_c_index(t_arr[tr[va_sub]], pv.cpu().numpy(), e_arr[tr[va_sub]])
                    if np.isfinite(cv) and cv > best_c:
                        best_c = cv
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            if best_state is not None:
                model.load_state_dict(best_state)
            model.eval()
            with torch.no_grad():
                ptr, _, _, _ = model(
                    torch.tensor(Xtr_n, device=device), g_ops["A_hat"], g_ops["A_mean"],
                    g_ops["edge_dst"], g_ops["edge_src"], attn_bias=g_ops.get("attn_bias"),
                )
                pt, _, _, _ = model(
                    torch.tensor(Xte_n, device=device), g_ops["A_hat"], g_ops["A_mean"],
                    g_ops["edge_dst"], g_ops["edge_src"], attn_bias=g_ops.get("attn_bias"),
                )
            p_tr_np = ptr.cpu().numpy()
            p_te_np = pt.cpu().numpy()
            oof[te] = (p_te_np - float(np.mean(p_tr_np))) / max(float(np.std(p_tr_np)), 1e-5)

        cohorts = clin["cohort"].to_numpy()
        c_pan = safe_c_index(t_arr, oof, e_arr)
        c_lgg = safe_c_index(t_arr[cohorts == "TCGA-LGG"], oof[cohorts == "TCGA-LGG"], e_arr[cohorts == "TCGA-LGG"])
        c_gbm = safe_c_index(t_arr[cohorts == "TCGA-GBM"], oof[cohorts == "TCGA-GBM"], e_arr[cohorts == "TCGA-GBM"])
        results[loss_name] = {"c_pan": c_pan, "c_lgg": c_lgg, "c_gbm": c_gbm}
        print(f"  {loss_name:26s} | Pan={c_pan:.4f} | LGG={c_lgg:.4f} | GBM={c_gbm:.4f}")

    results["delta_pan"] = results["exact_breslow_cox"]["c_pan"] - results["unsorted_coxloss2_buggy"]["c_pan"]
    return results


def run_all_diagnostics(mode: str = "quick", device_pref: str = "auto", force: bool = False) -> Dict[str, object]:
    """Run all four deep GNN diagnostic suites with per-suite resumable caching."""
    out_json = RESULTS_DIR / f"diagnostics_{mode}.json"
    ckpt_json = CACHE_DIR / f"diagnostics_{mode}_partial.json"
    if not force and out_json.exists():
        print(f"[diag] using cached results at {out_json}")
        return json.loads(out_json.read_text())

    t0 = time.time()
    device = get_device(device_pref)
    if not force and ckpt_json.exists():
        out = json.loads(ckpt_json.read_text())
        print(f"[diag] resuming diagnostics from partial checkpoint: {list(out.keys())}")
    else:
        out = {"mode": mode, "device": str(device)}

    def _save_partial() -> None:
        ckpt_json.write_text(json.dumps(out, indent=2))

    # Run fast suites first so attention audit + Cox F3 are cached right away
    if "pathway_attention_audit" not in out:
        out["pathway_attention_audit"] = run_pathway_attention_audit()
        _save_partial()
    if "cox_f3_ablation" not in out:
        out["cox_f3_ablation"] = run_cox_f3_ablation(device=device, mode=mode)
        _save_partial()

    os_existing = out.get("oversmoothing", {})
    if len(os_existing.get("pathway", [])) < 24 or len(os_existing.get("patient", [])) < 24:
        def _on_os(val):
            out["oversmoothing"] = val
            _save_partial()
        out["oversmoothing"] = run_oversmoothing_sweep(device=device, mode=mode, existing=os_existing, on_update=_on_os)
        _save_partial()

    ks_existing = out.get("k_sweep", [])
    if len(ks_existing) < 6:
        def _on_ks(val):
            out["k_sweep"] = val
            _save_partial()
        out["k_sweep"] = run_k_homophily_sweep(device=device, mode=mode, existing=ks_existing, on_update=_on_ks)
        _save_partial()

    out["elapsed_sec"] = round(time.time() - t0, 1)
    out_json.write_text(json.dumps(out, indent=2))
    print(f"\n[diag] saved {out_json} in {out['elapsed_sec']}s")
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["quick", "full"], default="quick")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    run_all_diagnostics(mode=args.mode, device_pref=args.device, force=args.force)
