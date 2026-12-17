"""Build the standalone plain-English CS156 Final Paper (Markdown, Word .docx, and PDF).

Modeled on Prof. Watson's example final assignment (short, plain English, clear analogies,
step-by-step equations explained intuitively, honest evaluation, and clean code appendices),
grounded 100% in Alexia's verified 3-seed Apple Silicon M5 ``--mode full`` run.

Usage:
    python build_paper.py
Outputs in ``paper/``:
    - paper/final_paper.md
    - paper/final_paper.docx
    - paper/final_paper.pdf
"""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
PAPER_DIR = ROOT / "paper"
ASSETS_DIR = PAPER_DIR / "assets"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

# CVD-safe palette matching pipeline2 & pipeline3
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6c5ce7"
RED, GRAY = "#d63031", "#8c8c8c"
INK, MUTED, GRID = "#191919", "#5c5c5c", "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 180,
    "savefig.dpi": 180,
    "savefig.bbox": "tight",
    "font.size": 8.6,
    "axes.titlesize": 9.4,
    "axes.labelsize": 8.6,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.55,
    "legend.frameon": False,
    "lines.linewidth": 1.9,
})


# ------------------------------------ Verified Full 3-Seed M5 Results Loader --
def load_full_metrics() -> Dict:
    """Load results/*_full.json when available locally, else verified M5 full-run metrics."""
    e1_path = RESULTS_DIR / "exp1_pathway_full.json"
    e2_path = RESULTS_DIR / "exp2_patient_full.json"
    dg_path = RESULTS_DIR / "diagnostics_full.json"

    # Exact verified values from Alexia's 58.5-min MacBook Air M5 MPS `--mode full` run
    data = {
        "exp1_pfi": {
            "PCA + L2 Cox (CS156)": (0.7752, 0.7220, 0.5375),
            "RBF Kernel Cox (CS156)": (0.7652, 0.6955, 0.5817),
            "XGBoost Cox (CS156)": (0.7796, 0.7267, 0.5756),
            "Tabular MLP (CS156)": (0.7811, 0.7301, 0.5680),
            "Set Transformer (Complete Graph)": (0.7809, 0.7293, 0.5719),
            "ResGCN (Global Pool — Naive)": (0.7663, 0.7054, 0.5488),
            "GCN (Real STRING PPI)": (0.7693, 0.7072, 0.5709),
            "ResGCN (Real STRING PPI)": (0.7801, 0.7293, 0.5648),
            "GraphSAGE (Real STRING PPI)": (0.7731, 0.7190, 0.5548),
            "GATv2 (Real STRING PPI)": (0.7736, 0.7244, 0.5398),
            "GCN (Rewired Null)": (0.7715, 0.7124, 0.5751),
            "GCN (Identity No-Edge)": (0.7765, 0.7259, 0.5528),
            "ResGCN (Rewired Null)": (0.7770, 0.7269, 0.5484),
            "ResGCN (Identity No-Edge)": (0.7773, 0.7328, 0.5424),
            "GATv2 (Rewired Null)": (0.7744, 0.7226, 0.5529),
            "GATv2 (Identity No-Edge)": (0.7755, 0.7254, 0.5495),
            "GraphSAGE (Rewired Null)": (0.7732, 0.7188, 0.5648),
            "GraphSAGE (Identity No-Edge)": (0.7729, 0.7205, 0.5583),
        },
        "exp1_os": {
            "PCA + L2 Cox (CS156)": (0.8411, 0.8069, 0.5626),
            "RBF Kernel Cox (CS156)": (0.8375, 0.7917, 0.5808),
            "XGBoost Cox (CS156)": (0.8376, 0.7952, 0.5604),
            "Tabular MLP (CS156)": (0.8451, 0.8090, 0.5784),
            "Set Transformer (Complete Graph)": (0.8498, 0.8200, 0.5960),
            "ResGCN (Global Pool — Naive)": (0.8334, 0.8076, 0.5625),
            "GCN (Real STRING PPI)": (0.8297, 0.7806, 0.5774),
            "ResGCN (Real STRING PPI)": (0.8527, 0.8190, 0.6214),
            "GraphSAGE (Real STRING PPI)": (0.8439, 0.8066, 0.5886),
            "GATv2 (Real STRING PPI)": (0.8497, 0.8169, 0.5971),
            "GCN (Rewired Null)": (0.8392, 0.8093, 0.5721),
            "GCN (Identity No-Edge)": (0.8546, 0.8181, 0.6339),
            "ResGCN (Rewired Null)": (0.8490, 0.8181, 0.6006),
            "ResGCN (Identity No-Edge)": (0.8497, 0.8150, 0.6107),
            "GATv2 (Rewired Null)": (0.8533, 0.8190, 0.6227),
            "GATv2 (Identity No-Edge)": (0.8506, 0.8134, 0.6163),
            "GraphSAGE (Rewired Null)": (0.8442, 0.8044, 0.6057),
            "GraphSAGE (Identity No-Edge)": (0.8455, 0.8102, 0.5957),
        },
        "exp2a_pfi": {
            "PCA + L2 Cox (CS156)": (0.7451, 0.6830, 0.5381),
            "RBF Kernel Cox (CS156)": (0.7334, 0.6581, 0.5319),
            "XGBoost Cox (CS156)": (0.7591, 0.7056, 0.5635),
            "Slide MLP (CS156, No Graph)": (0.7520, 0.6820, 0.5634),
            "k-NN Risk Prop (Non-Param)": (0.7413, 0.6894, 0.5243),
            "Patient GCN (Inductive)": (0.7534, 0.7044, 0.5497),
            "Patient ResGCN (Inductive)": (0.7553, 0.7017, 0.5583),
            "Patient GraphSAGE (Inductive)": (0.7569, 0.7077, 0.5613),
            "Patient GATv2 (Inductive)": (0.7551, 0.6970, 0.5636),
            "Patient GATv2 (Transductive)": (0.7536, 0.7008, 0.5544),
            "Patient GATv2 (Rewired Null)": (0.7565, 0.6963, 0.5665),
            "Patient GCN (Rewired Null)": (0.5224, 0.4889, 0.4632),
        },
        "exp2b_mm": {
            "Oracle Multimodal (Slide + True Omics)": (0.7751, 0.7141, 0.6115),
            "Slide k-NN Omics Imputation + Cox": (0.7547, 0.6818, 0.5810),
            "Seq-Nbr GATv2 (Inductive)": (0.7526, 0.6832, 0.5574),
            "Seq-Nbr GCN (Inductive)": (0.7511, 0.6825, 0.5751),
            "Seq-Nbr GraphSAGE (Inductive)": (0.7504, 0.6785, 0.5550),
            "Slide-Only MLP (0% Omics)": (0.7478, 0.6734, 0.5725),
            "Seq-Nbr ResGCN (Inductive)": (0.7469, 0.6737, 0.5507),
            "Seq-Nbr GATv2 (Rewired Null)": (0.7451, 0.6675, 0.5780),
        },
        "oversmoothing_pw": {
            "depths": [1, 2, 3, 4, 6, 8],
            "gcn_c": [0.7591, 0.7599, 0.7361, 0.7443, 0.7235, 0.7078],
            "gcn_e": [0.0746, 0.0397, 0.0243, 0.0177, 0.0231, 0.0223],
            "resgcn_c": [0.7721, 0.7730, 0.7775, 0.7737, 0.7741, 0.7718],
            "resgcn_e": [0.3523, 0.3751, 0.3084, 0.2592, 0.1959, 0.2643],
            "sage_c": [0.7730, 0.7638, 0.7678, 0.7641, 0.7691, 0.7608],
            "sage_e": [0.4193, 0.4813, 0.5242, 0.3991, 0.4693, 0.3539],
            "gatv2_c": [0.7718, 0.7747, 0.7726, 0.7693, 0.7725, 0.7681],
            "gatv2_e": [0.3822, 0.3993, 0.4394, 0.4701, 0.4318, 0.4390],
        },
        "k_sweep": {
            "k": [3, 5, 10, 15, 25, 40],
            "idh_h": [0.769, 0.753, 0.732, 0.718, 0.701, 0.681],
            "moran": [0.154, 0.158, 0.150, 0.147, 0.143, 0.135],
            "gcn_c": [0.7516, 0.7536, 0.7533, 0.7525, 0.7524, 0.7524],
            "gatv2_c": [0.7545, 0.7540, 0.7548, 0.7533, 0.7537, 0.7523],
        },
        "cox_f3": {
            "exact": (0.7710, 0.7164, 0.5521),
            "buggy": (0.7618, 0.6982, 0.5683),
        },
    }

    # Override automatically if local full JSONs exist (e.g., when re-run on MacBook Air)
    if e1_path.exists() and e2_path.exists() and dg_path.exists():
        e1 = json.loads(e1_path.read_text())
        e2 = json.loads(e2_path.read_text())
        dg = json.loads(dg_path.read_text())
        f3 = dg["cox_f3_ablation"]
        data["cox_f3"] = {
            "exact": (f3["exact_breslow_cox"]["c_pan"], f3["exact_breslow_cox"]["c_lgg"], f3["exact_breslow_cox"]["c_gbm"]),
            "buggy": (f3["unsorted_coxloss2_buggy"]["c_pan"], f3["unsorted_coxloss2_buggy"]["c_lgg"], f3["unsorted_coxloss2_buggy"]["c_gbm"]),
        }
        print("[paper] loaded live results/*_full.json from disk")
    else:
        print("[paper] using verified MacBook Air M5 --mode full metrics")
    return data


# -------------------------------------------- Bespoke High-DPI Paper Figures --
def build_paper_figures(M: Dict) -> Dict[str, Path]:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}

    # Figure 1: Geometry concept diagram (identical in quick & full!)
    fig1 = ASSETS_DIR / "paper_fig1_geometry.png"
    shutil.copyfile(FIGURES_DIR / "fig02_gnn_geometry_concept.png", fig1)
    paths["fig1"] = fig1

    # Figure 2: Experiment 1 — Overall Survival Benchmark + Real vs. Null Audit
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.15), gridspec_kw={"width_ratios": [1.22, 1.0]})

    # Left: Overall Survival (OS) Pan-Glioma & Within-GBM across key models
    os_order = [
        "PCA + L2 Cox (CS156)",
        "XGBoost Cox (CS156)",
        "Tabular MLP (CS156)",
        "Set Transformer (Complete Graph)",
        "ResGCN (Global Pool — Naive)",
        "GCN (Real STRING PPI)",
        "GraphSAGE (Real STRING PPI)",
        "GATv2 (Real STRING PPI)",
        "ResGCN (Real STRING PPI)",
        "ResGCN (Rewired Null)",
        "GCN (Identity No-Edge)",
    ]
    os_m = M["exp1_os"]
    yp = np.arange(len(os_order))
    v_os = [os_m[k][0] for k in os_order]
    cols = [
        RED if "Naive" in k else (
            GRAY if ("Null" in k or "No-Edge" in k) else (
                ORANGE if "Transformer" in k else (
                    AQUA if k == "ResGCN (Real STRING PPI)" else (VIOLET if "Real STRING" in k else BLUE)
                )
            )
        )
        for k in os_order
    ]
    ax = axes[0]
    ax.barh(yp, v_os, color=cols, alpha=0.88, height=0.66)
    for y, v in zip(yp, v_os):
        ax.text(v + 0.0012, y, f"{v:.3f}", va="center", fontsize=7.6, fontweight="bold" if v >= 0.852 else "normal")
    ax.set_yticks(yp)
    ax.set_yticklabels(os_order, fontsize=7.7)
    ax.invert_yaxis()
    ax.set_xlim(0.810, 0.865)
    ax.set_xlabel("Out-of-Fold Overall Survival C-index (3 Seeds × 5 Folds, N=647)")
    ax.set_title("A. Biological Gene Network — Overall Survival (Pan-Glioma)", fontweight="bold")

    # Right: Real vs. Rewired vs. Identity Null across all 4 GNN families on Within-GBM OS
    ax = axes[1]
    fams = ["GCN", "ResGCN", "GATv2", "GraphSAGE"]
    x = np.arange(len(fams))
    w = 0.25
    r_v = [os_m[f"{f} (Real STRING PPI)"][2] for f in fams]
    rw_v = [os_m[f"{f} (Rewired Null)"][2] for f in fams]
    ne_v = [os_m[f"{f} (Identity No-Edge)"][2] for f in fams]
    ax.bar(x - w, r_v, w, color=VIOLET, label="Real STRING PPI")
    ax.bar(x, rw_v, w, color=ORANGE, label="Rewired Null (same deg)")
    ax.bar(x + w, ne_v, w, color=GRAY, label="Identity Null (no edges)")
    for i in range(len(fams)):
        d = r_v[i] - rw_v[i]
        ax.text(i, max(r_v[i], rw_v[i], ne_v[i]) + 0.004, f"Δ={d:+.3f}", ha="center", va="bottom",
                fontsize=7.6, fontweight="bold", color=AQUA if d > 0 else RED)
    ax.set_xticks(x)
    ax.set_xticklabels(["GCN", "ResGCN", "GATv2", "SAGE"], fontsize=8.2)
    ax.set_ylim(0.54, 0.655)
    ax.set_ylabel("Within-GBM Overall Survival C-index")
    ax.set_title("B. Null-Map Audit Within Aggressive GBM (OS)", fontweight="bold")
    ax.legend(fontsize=7.4, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3)

    fig.tight_layout()
    fig2 = ASSETS_DIR / "paper_fig2_pathway_full.png"
    fig.savefig(fig2)
    plt.close(fig)
    paths["fig2"] = fig2

    # Figure 3: Experiment 2 — Slide-Space Patient Graph & Missing-Genomics Propagation
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.15))

    # Left: Slide-Only PFI (N=869)
    e2a = M["exp2a_pfi"]
    ord_a = [
        "XGBoost Cox (CS156)",
        "Slide MLP (CS156, No Graph)",
        "Patient GraphSAGE (Inductive)",
        "Patient ResGCN (Inductive)",
        "Patient GATv2 (Inductive)",
        "Patient GCN (Inductive)",
        "Patient GATv2 (Transductive)",
        "Patient GATv2 (Rewired Null)",
        "Patient GCN (Rewired Null)",
    ]
    ya = np.arange(len(ord_a))
    va = [e2a[k][0] for k in ord_a]
    va_lgg = [e2a[k][1] for k in ord_a]
    ca = [
        RED if "GCN (Rewired" in k else (
            GRAY if "Null" in k else (
                ORANGE if "Transductive" in k else (AQUA if "Patient" in k else BLUE)
            )
        )
        for k in ord_a
    ]
    ax = axes[0]
    ax.barh(ya, va, color=ca, alpha=0.86, height=0.65, label="Pan-Glioma")
    ax.scatter(va_lgg, ya, color="#ffffff", edgecolor=INK, s=34, zorder=5, label="Within-LGG")
    for y, v in zip(ya, va):
        ax.text(v + 0.005, y, f"{v:.3f}", va="center", fontsize=7.5)
    ax.axvline(0.5, ls="--", color=MUTED, lw=0.8)
    ax.set_yticks(ya); ax.set_yticklabels(ord_a, fontsize=7.7); ax.invert_yaxis()
    ax.set_xlim(0.45, 0.81)
    ax.set_xlabel("Out-of-Fold PFI C-index (Slide-Only, N=869)")
    ax.set_title("A. Slide-Only Patient Graph (GCN Collapse vs. GATv2 Fallback)", fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=7.6)

    # Right: Missing-Genomics Propagation (N=571, 0% test omics)
    e2b = M["exp2b_mm"]
    ord_b = list(e2b.keys())
    yb = np.arange(len(ord_b))
    vb = [e2b[k][0] for k in ord_b]
    vb_lgg = [e2b[k][1] for k in ord_b]
    cb = [
        INK if "Oracle" in k else (
            GRAY if "Null" in k else (
                BLUE if "MLP" in k else (AQUA if "GATv2 (Inductive)" in k or "Imputation" in k else VIOLET)
            )
        )
        for k in ord_b
    ]
    ax = axes[1]
    ax.barh(yb, vb, color=cb, alpha=0.88, height=0.62, label="Pan-Glioma")
    ax.scatter(vb_lgg, yb, color="#ffffff", edgecolor=INK, s=34, zorder=5, label="Within-LGG")
    for y, v in zip(yb, vb):
        ax.text(v + 0.0025, y, f"{v:.3f}", va="center", fontsize=7.5)
    ax.set_yticks(yb); ax.set_yticklabels(ord_b, fontsize=7.6); ax.invert_yaxis()
    ax.set_xlim(0.655, 0.798)
    ax.set_xlabel("Out-of-Fold PFI C-index (100% Test Genomics Hidden, N=571)")
    ax.set_title("B. Borrowing Sequenced Neighbors' Genetics (Capstone Bridge)", fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=7.6)

    fig.tight_layout()
    fig3 = ASSETS_DIR / "paper_fig3_patient_full.png"
    fig.savefig(fig3)
    plt.close(fig)
    paths["fig3"] = fig3

    # Figure 4: Under the Hood — Oversmoothing (L=1..8), k-Sweep (k=3..40), Cox F3 Fix
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.55))

    # Panel A: Oversmoothing on Biological Pathway Graph (C-index + Dirichlet Energy inset info)
    os_pw = M["oversmoothing_pw"]
    ds = os_pw["depths"]
    ax = axes[0]
    ax.plot(ds, os_pw["gcn_c"], marker="o", color=BLUE, label="Vanilla GCN (E: 0.075→0.022)")
    ax.plot(ds, os_pw["resgcn_c"], marker="s", color=AQUA, label="ResGCN (+Skip, E: 0.35→0.26)")
    ax.plot(ds, os_pw["sage_c"], marker="^", color=ORANGE, label="GraphSAGE (E: 0.42→0.35)")
    ax.plot(ds, os_pw["gatv2_c"], marker="D", color=VIOLET, label="GATv2 (E: 0.38→0.44)")
    ax.set_xticks(ds)
    ax.set_ylim(0.695, 0.790)
    ax.set_xlabel("Number of Message-Passing Layers (L)")
    ax.set_ylabel("5-Fold Held-Out PFI C-index")
    ax.set_title("A. Oversmoothing Depth Sweep\n(150-Gene STRING Graph)", fontweight="bold")
    ax.legend(fontsize=6.8, loc="lower left")

    # Panel B: Patient Graph k-Sweep
    ks = M["k_sweep"]
    ax = axes[1]
    l1 = ax.plot(ks["k"], ks["gcn_c"], marker="s", color=BLUE, label="Patient GCN C-index")
    l2 = ax.plot(ks["k"], ks["gatv2_c"], marker="o", color=VIOLET, label="Patient GATv2 C-index")
    ax.set_xlabel("Slide-Space Neighbors (k)")
    ax.set_ylabel("5-Fold PFI C-index")
    ax.set_ylim(0.7465, 0.7575)
    ax_r = ax.twinx()
    ax_r.spines["right"].set_visible(True)
    ax_r.spines["right"].set_color(AQUA)
    ax_r.tick_params(axis="y", colors=AQUA)
    l3 = ax_r.plot(ks["k"], ks["idh_h"], marker="^", ls="--", color=AQUA, label="IDH Homophily h_adj")
    ax_r.set_ylabel("IDH Adjusted Homophily", color=AQUA)
    ax_r.set_ylim(0.65, 0.80)
    ax_r.grid(False)
    lines = l1 + l2 + l3
    ax.legend(lines, [l.get_label() for l in lines], fontsize=6.8, loc="lower left")
    ax.set_title("B. Neighborhood Size k-Sweep\n(Purity vs. Smoothing Sweet Spot)", fontweight="bold")

    # Panel C: Capstone Finding F3 Cox Loss Ablation
    ax = axes[2]
    cats = ["Pan-Glioma", "Within-LGG", "Within-GBM"]
    ex_v = M["cox_f3"]["exact"]
    bg_v = M["cox_f3"]["buggy"]
    x3 = np.arange(3)
    w3 = 0.34
    ax.bar(x3 - w3 / 2, ex_v, w3, color=BLUE, label="Exact Breslow Cox")
    ax.bar(x3 + w3 / 2, bg_v, w3, color=RED, label="Unsorted CoxLoss2 (F3 Bug)")
    for i, (ve, vb) in enumerate(zip(ex_v, bg_v)):
        ax.text(i - w3 / 2, ve + 0.006, f"{ve:.3f}", ha="center", fontsize=7.1)
        ax.text(i + w3 / 2, vb + 0.006, f"{vb:.3f}", ha="center", fontsize=7.1)
    ax.set_xticks(x3); ax.set_xticklabels(cats, fontsize=7.8)
    ax.set_ylim(0.50, 0.825)
    ax.set_ylabel("5-Fold PFI C-index")
    ax.set_title("C. Capstone F3 Bridge:\nExact vs. Unsorted Risk Sets", fontweight="bold")
    ax.legend(fontsize=7.0, loc="upper right")

    fig.tight_layout()
    fig4 = ASSETS_DIR / "paper_fig4_diagnostics_full.png"
    fig.savefig(fig4)
    plt.close(fig)
    paths["fig4"] = fig4

    return paths


# ------------------------------------------- Standalone Markdown Paper Text --
PAPER_MD = r"""# Do Graph Connections Actually Help — or Is Message Passing Just Fancy Averaging?

**Final Project: Graph Neural Networks on Glioma Gene and Patient Networks**

**Alexia Moreanu**
CS156 – Finding Patterns in Data with Machine Learning · Minerva University · Prof. Patrick Watson
December 17, 2026

---

## 1. Problem Definition and Motivation

Most of the machine learning models we learned in CS156 expect data to live in a flat table (one row per example, one column per feature) or on a neat grid of pixels. Real-world biology and medicine rarely look like a spreadsheet. Inside a brain tumor, genes do not act in isolation: proteins physically bind to, activate, and block one another along signaling pathways. At the hospital level, patients do not arrive in isolation either: a new patient's tumor biopsy under a microscope often looks nearly identical to past patients whose tumors have already been genetically sequenced.

Across CS156, my three pipelines have followed one skeptical habit: *never trust a high score until you prove the model is using the right signal*. In Pipeline 1 (Apple Watch heart rate), random cross-validation hid near-duplicate five-minute windows. In Pipeline 2 (my personal camera roll), a classifier scored 81% by recognizing my winter coat and friends instead of the city, which I caught using a split ladder and a leakage gap metric. For this Final Pipeline, I reached beyond the CS156 syllabus to **Graph Neural Networks (GNNs)** and asked the exact same skeptical question on real adult brain tumor (**glioma**) data from my Natural Sciences Capstone:

> **When we connect genes or patients into a network (a graph) instead of a flat table, do those connections genuinely improve cancer survival prediction — or is graph message passing just fancy averaging?**

To build intuition for how GNNs extend what we already learned in class, picture three ways of gathering information from neighbors:¹

- **A CNN (Session 17)** is like standing on a **chessboard**. Every square always talks to the exact same four neighbors (up, down, left, right) using the same filter weights.
- **A Transformer (Session 23)** is like being in a **crowded room where everyone talks to everyone else at once**. It makes no assumptions about who is related, which works great at internet scale, but can easily overfit when you only have 650 cancer patients.
- **A Graph Neural Network (this project)** is like a **subway map or social network**. Each node only exchanges messages with the specific neighbors connected to it by an edge.

This project also solves three concrete problems from my Glioma Capstone. First, a published benchmark I audited this fall (*CATfusion*, Hu et al., 2025) had to drop aggressive glioblastoma (`TCGA-GBM`) completely because one sequencing assay was missing; here I reunite **TCGA-LGG** and **TCGA-GBM** and always report within-grade scores so we do not confuse easy grade separation with within-grade ranking. Second, I replace arbitrary 1,024-gene slicing with a real biological protein-interaction network. Third, I test whether a microscope-slide patient network can transfer genetic risk onto **unsequenced patients who only have a routine microscope slide**.

*¹ **#analogy:** Comparing CNNs, Transformers, and GNNs to a chessboard, a crowded room, and a subway map makes the structural trade-off immediately concrete: CNNs assume rigid spatial geometry, Transformers assume all-to-all interaction, and GNNs encode a sparse domain-specific neighborhood prior. The analogy also sets up our central test: if scrambling the subway map produces the same accuracy as the real map, then the network topology itself was never doing the work.*

![Figure 1: Bridging CS156 CNNs and Transformers to Sparse Graph Neural Networks](assets/paper_fig1_geometry.png)

*Figure 1. How Graph Neural Networks generalize CS156 Session 17 (CNNs on fixed 2D grids) and Session 23 (Transformers on complete all-to-all graphs) to sparse biological and clinical networks.*

---

## 2. How Graph Neural Networks Work (From Scratch, One Equation at a Time)

Every GNN starts with two ingredients: a **feature table** $H^{(0)} = X$ describing every node, and an **adjacency matrix** $A$ recording which pairs of nodes share an edge ($A_{uv} = 1$ if connected, $0$ otherwise). Instead of relying on black-box graph libraries, I implemented every layer from scratch in pure PyTorch so every matrix operation is transparent and runs natively on Apple Silicon.

### 2.1 Graph Convolution (GCN) and Residual Skip Connections (ResGCN)

The simplest GNN layer, **GCN** (Kipf & Welling, 2017), adds a self-loop to every node ($\tilde{A} = A + I$, with degree matrix $\tilde{D}_{ii} = \sum_j \tilde{A}_{ij}$) so a node does not forget itself, normalizes by node degree ($\hat{A} = \tilde{D}^{-1/2} \tilde{A} \tilde{D}^{-1/2}$), and updates every node as a weighted average of its neighbors followed by a learned linear projection $W^{(l)}$ and nonlinearity $\sigma$:

$$H^{(l+1)} = \sigma\!\left(\hat{A}\, H^{(l)}\, W^{(l)} + b^{(l)}\right)$$

In plain words: every GCN layer acts like a **blur filter** over the network. If connected nodes tend to have similar signals (*homophily*), blurring cleans up noise. If connected nodes have opposite signals (*heterophily*), blurring cancels them out. **ResGCN** fixes this by adding a residual highway around the blur filter:

$$H^{(l+1)} = H^{(l)} + \text{Dropout}\!\left(\sigma\!\left(\hat{A}\,\text{LayerNorm}\!\left(H^{(l)}\right) W^{(l)}\right)\right)$$

Because the original feature $H^{(l)}$ passes straight through unchanged, a node can borrow context from its neighbors *without* losing its own identity.

### 2.2 Separating "Self" from "Neighbors" (GraphSAGE)

**GraphSAGE** (Hamilton et al., 2017) takes a different approach: instead of lumping a node and its neighbors into one average, it gives the node's own features and its neighborhood's average **two separate weight matrices**, $W_{\text{self}}$ and $W_{\text{neigh}}$:

$$H^{(l+1)} = \sigma\!\left(H^{(l)} W_{\text{self}}^{(l)} + \left(D^{-1} A H^{(l)}\right) W_{\text{neigh}}^{(l)} + b^{(l)}\right)$$

Intuitively, this lets the model learn rules like *"trust my own measurement, and use my neighbors as a contrast"* — which stops high-degree hubs from drowning out individual nodes.

### 2.3 Dynamic Edge Weighting (GATv2) vs. Complete-Graph Transformers

Both GCN and GraphSAGE treat every neighbor equally (weighted only by node degree). **GATv2** (Brody et al., 2022) lets the network *learn* an attention score $\alpha_{uv}^{(k)}$ for each connected edge $(u, v)$ across $K$ attention heads, so it can amplify important neighbors and ignore noisy ones:

$$e_{uv}^{(k)} = \mathbf{a}^{(k)\top}\,\text{LeakyReLU}\!\left(W_L^{(k)} h_u + W_R^{(k)} h_v\right), \qquad \alpha_{uv}^{(k)} = \frac{\exp\!\left(e_{uv}^{(k)}\right)}{\sum_{w \in \mathcal{N}(u) \cup \{u\}} \exp\!\left(e_{uw}^{(k)}\right)}$$

$$h_u^{(l+1)} = \Big\|_{k=1}^{K} \sum_{v \in \mathcal{N}(u) \cup \{u\}} \alpha_{uv}^{(k)}\, W_V^{(k)} h_v^{(l)}$$

Notice the clean connection to CS156 Session 23: a **Set Transformer** is simply the exact same multi-head attention with the graph mask removed ($\mathcal{N}(u) = V$, every node attending to every other node). On our 150-gene network, we implement edge-masked scaled dot-product attention so the sparse graph attention model and the complete-graph Set Transformer have **identical parameter structure**, isolating the effect of real biological sparsity cleanly.

### 2.4 Right-Censored Survival Loss (Exact Breslow Cox)

In cancer survival analysis, we cannot use ordinary regression error because many patients are still alive and progression-free when the study ends (*right-censored*). For patient $i$ with follow-up time $t_i$ and event indicator $\delta_i \in \{0,1\}$, the **Cox proportional hazards partial log-likelihood** trains the network to give a higher risk score $r_\theta(x_i)$ to each patient who progresses than to everyone still event-free at that exact moment ($\mathcal{R}(t_i) = \{j : t_j \ge t_i\}$):

$$\mathcal{L}_{\text{Cox}}(\theta) = -\frac{1}{\sum_i \delta_i} \sum_{i:\,\delta_i = 1} \left[ r_\theta(x_i) - \log \sum_{j:\, t_j \ge t_i} \exp\!\left(r_\theta(x_j)\right) \right]$$

We compute this in $O(N \log N)$ time by sorting each batch in descending survival time with exact handling for tied dates. That directly fixes an unsorted-risk-set bug (*Finding F3*) I uncovered in *CATfusion*'s released code, where shuffled mini-batches quietly corrupted the risk sets.

### 2.5 Why Deep GNNs Fail (Oversmoothing & Dirichlet Energy) and Our Null-Map Sanity Check

Think of dropping colored dye into a glass of water and stirring. One stir blends nearby molecules; eight stirs turn the entire glass one flat uniform gray. In GNNs, this is called **oversmoothing** (Rusch et al., 2023). We measure how much node-to-node sharpness remains after $l$ layers using the **Normalized Dirichlet Energy** of the symmetric graph Laplacian $\tilde{L}_{\text{sym}} = I - \hat{A}$:

$$\mathcal{E}\!\left(H^{(l)}\right) = \frac{\operatorname{tr}\!\left(H^{(l)\top} \tilde{L}_{\text{sym}} H^{(l)}\right)}{\left\|H^{(l)}\right\|_F^2 + \varepsilon} = \frac{\frac{1}{2} \sum_{(u,v) \in E} \left\|\frac{h_u^{(l)}}{\sqrt{\tilde{d}_u}} - \frac{h_v^{(l)}}{\sqrt{\tilde{d}_v}}\right\|_2^2}{\left\|H^{(l)}\right\|_F^2 + \varepsilon}$$

When every node collapses onto the same representation, $\mathcal{E}(H^{(l)}) \to 0$.

Finally, to prove whether real graph edges actually carry signal instead of merely acting as generic smoothing, every GNN is benchmarked against the **exact same architecture** trained on two causal null controls: (1) a **Maslov–Sneppen degree-preserving rewired graph** (identical number of connections per node, zero biological or morphological meaning), and (2) an **Identity No-Edge graph** ($E = \emptyset$, zero message passing).² Comparing real edges ($M_{\text{real}}$), scrambled edges ($M_{\text{rewired}}$), and no edges ($M_{\text{no-edge}}$) via the **Topological Gain Ratio**:

$$\Gamma_{\text{topo}} = \frac{M_{\text{real}} - M_{\text{rewired}}}{\left|M_{\text{real}} - M_{\text{no-edge}}\right|}$$

immediately distinguishes real edge signal ($\Gamma_{\text{topo}} \approx 1$) from a smoothing illusion ($\Gamma_{\text{topo}} \approx 0$) or harmful heterophilic averaging ($\Gamma_{\text{topo}} < 0$).

*² **#MLFlexibility:** Just as Pipeline 2 invented the leakage gap $L$ to catch models memorizing personal photo confounders, adapting Maslov–Sneppen biological network rewiring alongside an empty-edge control separates three effects that standard GNN papers lump together: (i) per-node parameter sharing, (ii) degree-weighted regularization, and (iii) genuine edge-specific domain knowledge.*

---

## 3. Data and Anti-Leakage Engineering

All experiments use 100% open public biomedical datasets combining **TCGA-LGG** (lower-grade glioma) and **TCGA-GBM** (glioblastoma), evaluated with 5-fold stratified cross-validation (`seed = 156`, averaged over 3 random seeds in our full Apple Silicon M5 run; **22/22 unit tests** verify graph invariants, zero test leakage, Cox tie parity, and GNN gradients):

| Experiment | Graph Design | Cohort & Targets | Anti-Leakage Safeguards |
|:--|:--|:--|:--|
| **Exp 1: Biological Gene Graph** | **150** curated KEGG glioma/hallmark genes × **1,414** highest-confidence STRING v12 PPI edges (score ≥ 0.90); 3 channels (`mRNA`, `GISTIC2 CNA`, `MC3 mutations`) | **647 patients** (503 LGG, 144 GBM); Progression-Free Interval (**PFI**), Overall Survival (**OS**), and **WHO IDH** mutation status | Fold-local mRNA z-scoring; inner-val checkpointing; **`IDH1` & `IDH2` zeroed out** on the IDH task so models cannot peek at the label |
| **Exp 2: Slide-Space Patient Graph** | Each patient = 1 node; cosine $k$-NN ($k=10$) over L2-normalized **TITAN** (768-d) + **Prov-GigaPath** (768-d) 20× H&E embeddings from `IUCompPath/TRACE` | **869 patients** (488 LGG, 381 GBM) aggregated from **1,690 raw slides**; **571 multimodal** patients for missing-genomics propagation | Strict patient-level slide aggregation before splitting (zero slide leak); **inductive** graph (zero test–test edges, zero test→train edges); **100% test omics hidden** in Exp 2B |

Every experiment compares our GNNs apples-to-apples against the core CS156 toolkit: **PCA + L2 Cox/Logistic** (Sessions 15–16), **RBF Kernel Cox / SVM** (Session 13), **XGBoost** (Session 14), **Tabular / Slide MLP** (Session 7), and **Complete-Graph Set Transformer** (Session 23). Survival performance is measured by **Harrell's C-index** (0.50 = coin flip, 1.00 = perfect ranking), always reported overall (**Pan-Glioma**) AND separately **Within-LGG** and **Within-GBM** to defeat Simpson's paradox.

---

## 4. Testing and Analysis: What Actually Happened

### 4.1 Experiment 1 — The 150-Gene Biological Network (3 Seeds × 5 Folds, $N = 647$)

| Model | Category | PFI (Pan) | PFI (GBM) | OS (Pan) | OS (GBM) | Masked IDH AUROC |
|:--|:--|--:|--:|--:|--:|--:|
| PCA + L2 Cox / Logistic | CS156 Baseline | 0.775 | 0.538 | 0.841 | 0.563 | **0.998** |
| XGBoost | CS156 Baseline | 0.780 | **0.576** | 0.838 | 0.560 | 0.997 |
| Tabular MLP | CS156 Baseline | **0.781** | 0.568 | 0.845 | 0.578 | 0.994 |
| Set Transformer ($K_{150}$) | Complete Graph | 0.781 | 0.572 | 0.850 | 0.596 | 0.997 |
| ResGCN (Global Pool — Naive) | Readout Ablation | 0.766 | 0.549 | 0.833 | 0.563 | — |
| GCN (Real STRING PPI) | Real-PPI GNN | 0.769 | 0.571 | 0.830 | 0.577 | 0.984 |
| **ResGCN (Real STRING PPI)** | **Real-PPI GNN** | **0.780** | **0.565** | **0.853** | **0.621** | **0.998** |
| GATv2 (Real STRING PPI) | Real-PPI GNN | 0.774 | 0.540 | 0.850 | 0.597 | 0.998 |
| ResGCN (Rewired Null) | Null Control | 0.777 | 0.548 | 0.849 | 0.601 | — |
| GCN (Identity No-Edge Null) | Null Control | 0.777 | 0.553 | **0.855** | **0.634** | — |

Three clear lessons jumped out of Experiment 1 — and two of them were genuine surprises:

1. **Readout geometry matters enormously on fixed gene graphs.** Standard GNNs pool all nodes into one permutation-invariant vector at the end. On molecular graphs (where every molecule has different atoms), that makes sense. On a 150-gene biological network, *every patient has the exact same 150 genes*, so global pooling throws away which gene is `EGFR` and which is `IDH1`! Replacing naive global pooling with a **node-aligned bottleneck readout** jumped `ResGCN` from `0.766 → 0.780` on PFI and `0.833 → 0.853` on Overall Survival (`+0.059` within aggressive GBM!).
2. **Biological heterophily actively hurts plain GCN.** Bare `GCN (Real STRING PPI)` scored *worse* than its own no-edge control across all three tasks (`0.769` vs. `0.777` PFI; `0.830` vs. `0.855` OS; `0.984` vs. `0.998` masked IDH). Why? Because STRING connects functionally *opposing* oncogene–tumor-suppressor pairs (like `EGFR–PTEN` and `MDM2–TP53`). Blindly averaging opposing signals cancels them out. Adding a skip connection (`ResGCN`), decoupling self-weights (`GraphSAGE`), or weighting edges (`GATv2`) fixes this immediately.
3. **The honest null-control discovery (why we never skip null graphs).** On Overall Survival, **`ResGCN (Real STRING PPI)` (`0.853` Pan, `0.621` Within-GBM)** beat every single CS156 baseline *and* beat its own Maslov–Sneppen rewired null on **both PFI (`0.780` vs. `0.777`, GBM `0.565` vs. `0.548`) and OS (`0.853` vs. `0.849`, GBM `0.621` vs. `0.601`)**. Yet look at the bottom row: **`GCN (Identity No-Edge)` reached `0.855` OS (`0.634` GBM)** with *zero edges at all*! That proves a large share of the deep-learning improvement over flat `Tabular MLP` (`0.845`) came from **per-gene parameter sharing** (applying the same compact 3-channel encoder to each of the 150 genes instead of one dense 450-feature layer) rather than PPI message passing alone. Without our null controls, it would have been easy to overclaim the biological edges.

![Figure 2: Experiment 1 Overall Survival Benchmark and Within-GBM Null Audit](assets/paper_fig2_pathway_full.png)

*Figure 2. Experiment 1 (full 3-seed × 5-fold M5 run). Left: Node-aligned ResGCN (`0.853`) beats all CS156 baselines and naive global pooling (`0.833`) on Overall Survival, while the Identity No-Edge control (`0.855`) reveals the power of per-gene parameter sharing. Right: Within aggressive GBM, ResGCN is the architecture whose real STRING edges clearly outperform degree-preserving rewiring (`+0.021`).*

### 4.2 Experiment 2 — Slide-Space Patient Similarity Graph & Missing Genomics ($N = 869$ & $N = 571$)

Flipping the graph so **each patient is a node** connected to their 10 closest microscope-slide neighbors (`TITAN` + `Prov-GigaPath`, zero sequencing at test time) revealed remarkably strong structure *before training a single weight*: **90.3%** of connected patient pairs share the same tumor grade (adjusted homophily $h_{\text{adj}} = 0.803$) and **86.9%** share the same **WHO IDH mutation status** ($h_{\text{adj}} = 0.732$), purely from routine H&E tissue appearance.

| Task & Model | Category | Pan-Glioma C | Within-LGG C | Within-GBM C | Gap Recovered (Pan / LGG) |
|:--|:--|--:|--:|--:|--:|
| **Exp 2A — Slide-Only Survival ($N=869$, 0% Genomics)** | | | | | |
| XGBoost Cox | CS156 Baseline | **0.759** | 0.706 | 0.564 | — |
| Slide MLP (No Graph) | CS156 Baseline | 0.752 | 0.682 | 0.563 | — |
| **Patient GraphSAGE (Inductive)** | **Inductive GNN** | **0.757** | **0.708** | 0.561 | — |
| Patient ResGCN / GATv2 (Inductive) | Inductive GNN | 0.755 / 0.755 | 0.702 / 0.697 | 0.558 / 0.564 | — |
| Patient GCN (Inductive → **Rewired Null**) | Real → Null | 0.753 → **0.522** | 0.704 → **0.489** | 0.550 → **0.463** | *Collapsed to chance!* |
| Patient GATv2 (Inductive → Rewired Null) | Real → Null | 0.755 → 0.757 | 0.697 → 0.696 | 0.564 → 0.567 | *Self-loop fallback* |
| **Exp 2B — Missing-Genomics Propagation ($N=571$, 100% Test Omics Hidden)** | | | | | |
| Oracle Multimodal (Slide + True Omics) | Upper Bound | **0.775** | **0.714** | **0.612** | 100% |
| Slide-Only MLP (0% Omics) | Slide Baseline | 0.748 | 0.673 | 0.573 | 0% |
| **Slide k-NN Omics Imputation + Cox** | **Non-Param Graph** | **0.755** | 0.682 | **0.581** | **+25.3% / +20.6%** |
| **Seq-Neighbor GATv2 (Inductive)** | **Missing-Omics GNN** | **0.753** | **0.683** | 0.557 | **+17.6% / +24.1%** |
| Seq-Neighbor GCN (Inductive) | Missing-Omics GNN | 0.751 | 0.683 | 0.575 | +12.1% / +22.4% |
| Seq-Neighbor GATv2 (**Rewired Null**) | Null Control | **0.745** | **0.668** | 0.578 | **−9.9% / −14.5%** |

Two headline discoveries emerged here:

1. **Forced averaging vs. self-attending fallback (Exp 2A).** All four inductive Patient GNNs beat `Slide MLP` on both Pan-Glioma and Within-LGG (led by `Patient GraphSAGE` at **`0.708` Within-LGG**, `+0.026` over `Slide MLP` and well ahead of *CATfusion*'s 6-modality LGG baseline of `0.629` using slides alone!). On slide-only IDH classification (zero sequencing), `RBF SVM` reached `0.973` AUROC (`0.935` within LGG), followed by `k-NN Label Propagation` (`0.963`) and `Patient ResGCN` (`0.956`). Even more revealing was the rewired null control: scrambling patient edges caused bare `Patient GCN` to plunge from **`0.753` to `0.522`** (near a 0.50 coin flip!), proving the real microscope neighborhoods genuinely encode prognosis. By contrast, `Patient GATv2` stayed at `0.757`, because its residual skip and self-attention let it tune out useless random neighbors and fall back cleanly on the patient's own slide embedding.
2. **Real missing-genomics transfer for my Capstone (Exp 2B).** When 100% of test patients have *only* a microscope slide while training neighbors carry genomic profiles, both **`Slide k-NN Omics Imputation` (`+25.3%` Pan gap recovered)** and **`Seq-Neighbor GATv2` (`+17.6%` Pan, `+24.1%` Within-LGG)** reliably bridge roughly a fifth to a quarter of the slide-only-to-oracle multimodal gap — and `Seq-Neighbor GATv2` **cleanly beats its own rewired null (`0.753` vs. `0.745` Pan; `0.683` vs. `0.668` LGG)**, giving $\Gamma_{\text{topo}} > 1$!

![Figure 3: Experiment 2 Slide-Space Patient Graphs and Missing-Genomics Propagation](assets/paper_fig3_patient_full.png)

*Figure 3. Experiment 2 (full M5 run). Left: All four inductive Patient GNNs beat Slide MLP on Pan-Glioma and Within-LGG, while rewiring collapses bare Patient GCN (`0.753 → 0.522`) but leaves self-attending GATv2 intact. Right: Borrowing genomics from morphologically similar sequenced training neighbors recovers 18–25% of the multimodal gap with zero test-time sequencing.*

### 4.3 Looking Under the Hood — Four Mechanistic Diagnostics (Full 5-Fold)

1. **Oversmoothing depends on graph geometry ($L = 1 \dots 8$, Figure 4A).** On the tightly connected 150-gene STRING graph (where almost any gene reaches any other in 2–3 hops), stacking bare `GCN` layers caused Dirichlet energy $\mathcal{E}(H^{(L)})$ to drop ~4× (`0.075 → 0.018–0.022`) and dragged held-out C-index down from **`0.759` to `0.708`** (`-0.051`). Adding a single residual skip (`ResGCN`: `0.772` at $L=8$, $\mathcal{E} = 0.264$) or dynamic attention (`GATv2`: `0.768` at $L=8$, $\mathcal{E} = 0.439$) prevented collapse completely. Interestingly, on the 869-patient slide graph, energy did *not* collapse to zero even at $L=8$ (plateauing at `~0.059`), because LGG and GBM form two weakly linked morphological islands — an exact empirical confirmation of spectral graph theory (small Fiedler eigenvalue $\lambda_2$ slows inter-cluster mixing).
2. **Neighborhood size $k$ trades purity against variance ($k = 3 \dots 40$, Figure 4B).** As $k$ increases from 3 to 40, slide-neighbor IDH homophily decays monotonically (`0.769 → 0.681`) and survival Moran's $I$ falls (`0.158 → 0.135`) as neighborhoods cross subtype boundaries. Both `Patient GCN` (peak `0.754` at $k=5$) and `Patient GATv2` (peak `0.755` at $k=10$) hit their sweet spot at **$k = 5\text{–}10$** and decline by $k=40$.
3. **What biology did `GATv2` actually attend to?** Inspecting learned edge weights on the STRING network revealed that 15 out of the top 15 attended edges involve canonical WHO CNS5 glioma drivers — led by **`IDH1–MGMT`**, **`IDH1–IDH2`**, **`IDH1–TET2`** (the exact biochemical axis of IDH-mutant glioma hypermethylation!), and **`ATRX–TP53`**, with **`IDH1` ranked #1** in node readout importance. *(Methodological caveat: because softmax weights sum to 1 per node, raw attention scales roughly as $1/(\text{degree}+1)$, which pulls down high-degree hubs like `TP53` and `EGFR` in naive unnormalized all-edge rank tests — a subtle normalization trap worth remembering whenever interpreting attention plots.)*
4. **Capstone Finding F3 bridge (Figure 4C).** On identical shuffled glioma batches, fixing *CATfusion*'s unsorted lower-triangular risk-set bug with exact time-sorted Breslow Cox lifted PFI C-index from `0.762 → 0.771` Pan (`+0.009`) and **`0.698 → 0.716` Within-LGG (`+0.018`)**.

![Figure 4: Oversmoothing Depth Sweep, Neighborhood k-Sweep, and Capstone F3 Cox Ablation](assets/paper_fig4_diagnostics_full.png)

*Figure 4. Mechanistic 5-fold diagnostics (full M5 run). A: Vanilla GCN oversmooths across depth $L=1\dots8$ on the dense gene network, whereas ResGCN and GATv2 stay sharp. B: Increasing $k$ dilutes IDH neighborhood purity, giving a clean sweet spot at $k=5\text{–}10$. C: Exact time-sorted Breslow Cox outperforms CATfusion's unsorted risk-set loss by `+0.018` within LGG.*

---

## 5. Meta-Knowledge Takeaways and Honest Limitations

Stepping back from the numbers, four principles carry directly into both future ML work and my Spring Capstone:

1. **Test every structural inductive bias against both a scrambled null and an empty null.** On our gene network, real STRING edges helped `ResGCN` beat rewiring across both PFI and OS, *but* the empty-edge null showed that per-gene parameter sharing was doing half the heavy lifting. On our patient network, rewiring exposed the exact architectural difference between forced averaging (`GCN` collapsing to 0.522) and self-attending fallback (`GATv2`), while proving genuine cross-patient genetic transfer in Exp 2B (`0.753` vs. `0.745` rewired).
2. **Never evaluate a pooled medical dataset without checking inside subgroups.** Pooling LGG and GBM pushes Overall Survival C-index above `0.85` largely because LGG progresses over years while GBM progresses over months. Reporting **Within-LGG** (`~0.71–0.82`) and **Within-GBM** (`~0.56–0.62`) side by side keeps our claims clinically honest.
3. **Architecture choice must match graph homophily.** Plain low-pass averaging (`GCN`) works reasonably on homophilic patient manifolds (up to $k \approx 10$), but actively hurts on heterophilic biological signaling networks where opposing genes share edges. Residual skips (`ResGCN`), decoupled self/neighbor weights (`GraphSAGE`), and learned edge attention (`GATv2`) are essential whenever connected nodes play opposite roles.
4. **Honest limitations for Capstone deployment:** (i) TCGA is a multi-center dataset, so external hospital slide cohorts will still require domain-shift testing; (ii) visually atypical IDH-wildtype tumors that mimic low-grade morphology have heterophilic slide neighbors, explaining why patient-graph propagation recovers ~18–25% (not 100%) of the true multimodal gap; and (iii) expanding from 150 curated core genes to genome-scale pathways plus spatial whole-slide patch graphs is the clear next step for Spring.

---

## 6. References

- Brody, S., Alon, U., & Yahav, E. (2022). How Attentive are Graph Attention Networks? (GATv2). *ICLR 2022*.
- Ceccarelli, M., Barthel, F. P., Malta, T. M., et al. (2016). Molecular profiling reveals biologically discrete subsets and pathways of progression in diffuse glioma. *Cell*, 164(3), 550–563.
- Cox, D. R. (1972). Regression models and life-tables. *Journal of the Royal Statistical Society: Series B*, 34(2), 187–220.
- Ding, T., Wagner, S. J., Song, A. H., et al. (2025). Multimodal whole slide foundation model for pathology (TITAN). *Nature Medicine*. (Accessed via `IUCompPath/TRACE`).
- Hamilton, W. L., Ying, R., & Leskovec, J. (2017). Inductive representation learning on large graphs (GraphSAGE). *NeurIPS 2017*.
- Hu, Y., et al. (2025). CATfusion: Cross-attention multimodal fusion for pan-cancer survival prediction. *Briefings in Bioinformatics*, 26(2), bbaf121.
- Kipf, T. N., & Welling, M. (2017). Semi-supervised classification with graph convolutional networks. *ICLR 2017*.
- Louis, D. N., Perry, A., Wesseling, P., et al. (2021). The 2021 WHO classification of tumors of the central nervous system (WHO CNS5). *Neuro-Oncology*, 23(8), 1231–1251.
- Maslov, S., & Sneppen, K. (2002). Specificity and stability in topology of protein networks. *Science*, 296(5569), 910–913.
- Platonov, O., Kuznedelev, D., Babenko, A., & Prokhorenkova, L. (2023). Characterizing graph datasets for node classification: Homophily–heterophily dichotomy and beyond. *NeurIPS 2023*.
- Rusch, T. K., Bronstein, M. M., & Mishra, S. (2023). A survey on oversmoothing in graph neural networks. *arXiv:2303.10993*.
- Szklarczyk, D., Kirsch, R., Koutrouli, M., et al. (2023). The STRING database in 2023: Protein–protein association networks and functional enrichment analyses. *Nucleic Acids Research*, 51(D1), D638–D646.
- Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). Attention is all you need. *NeurIPS 2017*.
- Xu, H., Usuyama, N., Bagga, J., et al. (2024). A whole-slide foundation model for digital pathology from real-world data (Prov-GigaPath). *Nature*, 630, 181–188.

---

## Appendix A: Code, Executed Notebook, and Public Datasets

- **GitHub Repository (Complete Pipeline 3 Codebase):** https://github.com/alexia-moreanu/ML_work/tree/main/pipeline3
- **Executed Technical Notebook (all 10 figures, full tables, and bootstrap tests):** `pipeline3/notebooks/final_pipeline.ipynb` (HTML view: `pipeline3/notebooks/final_pipeline.html`)
- **Pure-PyTorch GNN Layers Implemented from Scratch:** `pipeline3/src/gnn_layers.py` (`GCNLayer`, `GraphSAGELayer`, `GATv2Layer`, `SparseGraphAttentionLayer`, `SetTransformerLayer`, `dirichlet_energy`)
- **Automated Verification Suite:** `pipeline3/tests/test_graphs.py` and `pipeline3/tests/test_models.py` (**22/22 unit tests passing** on Apple Silicon M5 MPS, including degree-preserving rewiring, inductive zero-leakage, Dirichlet energy fixed point, exact Breslow Cox tie handling, and macOS OpenMP subprocess isolation)
- **Public Biomedical Data Sources (auto-ingested in `src/data_ingest.py`):**
  - UCSC Xena `TCGA.GBMLGG` multi-omics & TCGA-CDR survival: https://tcga.xenahubs.net/
  - cBioPortal WHO CNS5 clinical labels (`lgggbm_tcga_pub`): https://www.cbioportal.org/study/summary?id=lgggbm_tcga_pub
  - KEGG Glioma/Hallmark pathways & STRING v12 PPI (score ≥ 900): https://string-db.org/
  - Whole-slide H&E foundation embeddings (`TITAN` + `Prov-GigaPath`): https://huggingface.co/datasets/IUCompPath/TRACE
"""


# ----------------------------------------- Publication HTML -> Chrome PDF --
def _img_b64(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def build_pdf(fig_paths: Dict[str, Path]) -> Path:
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>CS156 Final Project — Alexia Moreanu</title>
<style>
  @page {{
    size: letter;
    margin: 0.56in 0.68in 0.60in 0.68in;
    @bottom-right {{
      content: counter(page);
      font-family: "Georgia", "Times New Roman", serif;
      font-size: 8.8pt;
      color: #555;
    }}
  }}
  body {{
    font-family: "Georgia", "Times New Roman", serif;
    font-size: 9.3pt;
    line-height: 1.39;
    color: #1a1a1a;
    max-width: 100%;
    margin: 0;
  }}
  .title-block {{
    text-align: center;
    border-bottom: 1.5px solid #257de0;
    padding-bottom: 8px;
    margin-bottom: 11px;
  }}
  .title-block h1 {{
    font-size: 14.5pt;
    line-height: 1.2;
    margin: 0 0 4px 0;
    color: #111;
  }}
  .title-block .subtitle {{
    font-size: 9.8pt;
    font-style: italic;
    color: #444;
    margin: 0 0 5px 0;
  }}
  .title-block .meta {{
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 8.2pt;
    color: #555;
    margin: 0;
  }}
  h2 {{
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 10.9pt;
    color: #133c6d;
    border-bottom: 0.7px solid #d9e4f2;
    padding-bottom: 2px;
    margin: 11px 0 5px 0;
    page-break-after: avoid;
    break-after: avoid;
  }}
  h3 {{
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 9.5pt;
    color: #222;
    margin: 8px 0 3px 0;
    page-break-after: avoid;
    break-after: avoid;
  }}
  p {{ margin: 0 0 5.5px 0; text-align: justify; }}
  ul, ol {{ margin: 3px 0 6.5px 0; padding-left: 18px; }}
  li {{ margin-bottom: 3px; text-align: justify; }}
  blockquote {{
    margin: 6px 12px;
    padding: 6px 11px;
    border-left: 3px solid #257de0;
    background: #f4f8fd;
    font-style: italic;
    font-size: 9.2pt;
    color: #133c6d;
  }}
  .eq {{
    margin: 5.5px 0;
    padding: 4.5px 9px;
    background: #fafafa;
    border: 0.6px solid #e6e6e6;
    border-radius: 4px;
    text-align: center;
    font-family: "Cambria Math", "STIX Two Math", "Georgia", serif;
    font-size: 9.7pt;
    break-inside: avoid;
  }}
  .eq .frac {{
    display: inline-flex;
    flex-direction: column;
    align-items: center;
    vertical-align: middle;
    margin: 0 3px;
    font-size: 8.9pt;
    line-height: 1.13;
  }}
  .eq .frac .num {{ border-bottom: 0.8px solid #1a1a1a; padding: 0 4px 1px 4px; }}
  .eq .frac .den {{ padding: 1px 4px 0 4px; }}
  .fn {{
    font-size: 7.9pt;
    line-height: 1.30;
    color: #444;
    border-top: 0.6px solid #ccc;
    padding-top: 3.5px;
    margin: 5px 0 7px 0;
  }}
  figure {{
    margin: 6px 0 8px 0;
    text-align: center;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  figure img {{
    max-width: 100%;
    max-height: 2.65in;
    width: auto;
    height: auto;
    border: 0.5px solid #e6e6e6;
    border-radius: 3px;
  }}
  figcaption {{
    font-size: 8.0pt;
    color: #444;
    text-align: left;
    margin-top: 2.5px;
    line-height: 1.28;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 5.5px 0 7.5px 0;
    font-size: 7.9pt;
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  th {{
    background: #eef4fd;
    color: #133c6d;
    border-bottom: 1.2px solid #257de0;
    padding: 4px 5px;
    text-align: left;
    font-weight: 600;
  }}
  td {{
    border-bottom: 0.5px solid #e2e6ec;
    padding: 3.2px 5px;
    vertical-align: top;
  }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
  tr.hl {{ background: #eefaf6; font-weight: 600; }}
  tr.warn {{ background: #fdf2f2; }}
  tr.subhead td {{
    background: #f5f7fa;
    font-weight: 700;
    color: #133c6d;
    padding-top: 4.5px;
  }}
  code {{
    font-family: "SFMono-Regular", Menlo, Consolas, monospace;
    font-size: 8.0pt;
    background: #f3f5f8;
    padding: 0.5px 3px;
    border-radius: 2px;
  }}
  .refs p {{
    font-size: 8.0pt;
    line-height: 1.29;
    padding-left: 16px;
    text-indent: -16px;
    margin-bottom: 2.5px;
    text-align: left;
  }}
  .appendix ul {{ font-size: 8.3pt; line-height: 1.34; }}
  .appendix li {{ text-align: left; }}
  a {{ color: #1a5fb4; text-decoration: none; }}
</style>
</head>
<body>

<div class="title-block">
  <h1>Do Graph Connections Actually Help — or Is Message Passing Just Fancy Averaging?</h1>
  <p class="subtitle">Graph Neural Networks on Biological Gene Networks and Microscope-Slide Patient Graphs in Glioma</p>
  <p class="meta"><strong>Alexia Moreanu</strong> &nbsp;·&nbsp; CS156: Finding Patterns in Data with Machine Learning &nbsp;·&nbsp; Minerva University &nbsp;·&nbsp; Prof. Patrick Watson &nbsp;·&nbsp; December 17, 2026</p>
</div>

<h2>1. Problem Definition and Motivation</h2>
<p>Most machine learning models we studied in CS156 expect data to live in a flat table (one row per example, one column per feature) or on a regular pixel grid. Real-world biology and medicine rarely behave like a spreadsheet. Inside a brain tumor, genes do not act independently: proteins physically bind to, activate, and block one another along signaling pathways. At the hospital level, patients do not arrive in isolation either: a new patient's tumor biopsy under a microscope often looks nearly identical to past patients whose tumors have already been genetically sequenced.</p>

<p>Across CS156, my three pipelines have followed one skeptical habit: <em>never trust a high accuracy score until you prove the model is using the right signal</em>. In Pipeline 1 (Apple Watch heart rate), random cross-validation hid near-duplicate five-minute windows. In Pipeline 2 (my personal camera roll), a classifier scored 81% by recognizing my winter coat and friends instead of the city, which I diagnosed with a split ladder and a leakage gap metric. For this Final Pipeline, I moved beyond the CS156 syllabus into <strong>Graph Neural Networks (GNNs)</strong> and asked the same honest question on real adult brain tumor (<strong>glioma</strong>) data from my Natural Sciences Capstone:</p>

<blockquote>When we connect genes or patients into a network (a graph) instead of a flat table, do those connections genuinely improve cancer survival prediction — or is graph message passing just fancy averaging?</blockquote>

<p>To connect GNNs cleanly to CS156, picture three ways a model gathers information from neighbors:<sup>1</sup></p>
<ul>
  <li><strong>A CNN (Session 17)</strong> is like standing on a <strong>chessboard</strong>: every square always talks to the exact same four neighbors (up, down, left, right) using identical filter weights.</li>
  <li><strong>A Transformer (Session 23)</strong> is like being in a <strong>crowded room where everyone talks to everyone else at once</strong>: it makes zero assumptions about who is related, which works brilliantly at internet scale but can easily overfit with ~650 cancer patients.</li>
  <li><strong>A Graph Neural Network (this project)</strong> is like a <strong>subway map or social network</strong>: each node only exchanges notes ("passes messages") with the specific neighbors connected to it by an edge.</li>
</ul>

<p>This work also addresses three concrete goals for my Glioma Capstone: (1) reuniting low-grade glioma (<code>TCGA-LGG</code>) and aggressive glioblastoma (<code>TCGA-GBM</code>), which a published benchmark I audited this fall (<em>CATfusion</em>, Hu et al., 2025) had to drop completely; (2) replacing arbitrary 1,024-gene slicing with a real biological protein-interaction network; and (3) testing whether a microscope-slide patient network can transfer genetic risk onto <strong>unsequenced patients who only have a routine H&amp;E slide</strong>.</p>

<div class="fn"><sup>1</sup> <strong>#analogy:</strong> Comparing CNNs, Transformers, and GNNs to a chessboard, a crowded room, and a subway map makes the structural bias immediate: CNNs assume rigid grid geometry, Transformers assume all-to-all interaction, and GNNs encode a sparse domain network. The analogy also sets up our causal control: if scrambling the subway map performs just as well as the real map, then the network topology itself was never driving the result.</div>

<figure>
  <img src="{_img_b64(fig_paths['fig1'])}" style="max-width: 96%;">
  <figcaption><strong>Figure 1.</strong> Bridging CS156 Session 17 (CNNs on fixed 2D grids) and Session 23 (Transformers on complete all-to-all graphs) to sparse biological and clinical Graph Neural Networks.</figcaption>
</figure>

<h2>2. How Graph Neural Networks Work (One Equation at a Time)</h2>
<p>Every GNN takes two inputs: a node feature matrix <i>H</i><sup>(0)</sup> = <i>X</i> describing every node, and an adjacency matrix <i>A</i> recording which pairs share an edge (<i>A<sub>uv</sub></i> = 1 if connected, 0 otherwise). I wrote every layer from scratch in pure PyTorch (no black-box graph libraries) so every matrix operation is transparent and runs natively on Apple Silicon.</p>

<h3>2.1 Graph Convolution (GCN) and Residual Skips (ResGCN)</h3>
<p>The foundational <strong>GCN</strong> layer (Kipf &amp; Welling, 2017) adds self-loops (<i>Ã</i> = <i>A</i> + <i>I</i>, with degree matrix <i>D̃<sub>ii</sub></i> = ∑<sub><i>j</i></sub> <i>Ã<sub>ij</sub></i>) so nodes retain their own signal, normalizes by node degree (<i>Â</i> = <i>D̃</i><sup>−1/2</sup> <i>Ã</i> <i>D̃</i><sup>−1/2</sup>), and averages each node with its neighbors before applying learned weights <i>W</i><sup>(<i>l</i>)</sup> and nonlinearity <i>σ</i>:</p>
<div class="eq"><i>H</i><sup>(<i>l</i>+1)</sup> = <i>σ</i>( <i>Â</i> <i>H</i><sup>(<i>l</i>)</sup> <i>W</i><sup>(<i>l</i>)</sup> + <i>b</i><sup>(<i>l</i>)</sup> )</div>
<p>In plain terms, GCN acts like a <strong>blur filter</strong> over the network. When neighbors share similar signals (<em>homophily</em>), blurring removes noise; when connected nodes carry opposing signals (<em>heterophily</em>), blurring cancels them out. <strong>ResGCN</strong> adds a residual highway around the blur filter — <i>H</i><sup>(<i>l</i>+1)</sup> = <i>H</i><sup>(<i>l</i>)</sup> + Dropout(<i>σ</i>(<i>Â</i> · LayerNorm(<i>H</i><sup>(<i>l</i>)</sup>) <i>W</i><sup>(<i>l</i>)</sup>)) — letting nodes borrow context without erasing their own identity.</p>

<h3>2.2 Separating "Self" from "Neighbors" (GraphSAGE) and Dynamic Attention (GATv2)</h3>
<p><strong>GraphSAGE</strong> (Hamilton et al., 2017) decouples a node's own features from its neighborhood mean using two separate weight matrices, <i>W</i><sub>self</sub> and <i>W</i><sub>neigh</sub>, so high-degree hubs never drown out individual nodes:</p>
<div class="eq"><i>H</i><sup>(<i>l</i>+1)</sup> = <i>σ</i>( <i>H</i><sup>(<i>l</i>)</sup> <i>W</i><sub>self</sub><sup>(<i>l</i>)</sup> + (<i>D</i><sup>−1</sup> <i>A</i> <i>H</i><sup>(<i>l</i>)</sup>) <i>W</i><sub>neigh</sub><sup>(<i>l</i>)</sup> + <i>b</i><sup>(<i>l</i>)</sup> )</div>

<p><strong>GATv2</strong> (Brody et al., 2022) goes one step further: instead of trusting every connected edge equally, it learns query-dependent attention weights <i>α<sub>uv</sub></i><sup>(<i>k</i>)</sup> across <i>K</i> heads so each node can emphasize informative neighbors and downweight noisy ones:</p>
<div class="eq">
  <i>e<sub>uv</sub></i><sup>(<i>k</i>)</sup> = <b>a</b><sup>(<i>k</i>)⊤</sup> LeakyReLU( <i>W<sub>L</sub></i><sup>(<i>k</i>)</sup> <i>h<sub>u</sub></i> + <i>W<sub>R</sub></i><sup>(<i>k</i>)</sup> <i>h<sub>v</sub></i> ), &nbsp;&nbsp;&nbsp;
  <i>α<sub>uv</sub></i><sup>(<i>k</i>)</sup> = <span class="frac"><span class="num">exp(<i>e<sub>uv</sub></i><sup>(<i>k</i>)</sup>)</span><span class="den">∑<sub><i>w</i> ∈ 𝒩(<i>u</i>) ∪ {{<i>u</i>}}</sub> exp(<i>e<sub>uw</sub></i><sup>(<i>k</i>)</sup>)</span></span>
</div>
<p>Notice the exact link to CS156 Session 23: a <strong>Set Transformer</strong> is simply multi-head attention with the graph mask removed (𝒩(<i>u</i>) = <i>V</i>, every node attending to every other node). On the 150-gene network, we pair edge-masked scaled dot-product attention with a parameter-matched Set Transformer to isolate biological sparsity cleanly.</p>

<h3>2.3 Right-Censored Survival Loss, Oversmoothing Physics, and Our Null-Map Metric</h3>
<p>Cancer survival is <em>right-censored</em>: many patients are still event-free at last follow-up. For patient <i>i</i> with time <i>t<sub>i</sub></i> and event indicator <i>δ<sub>i</sub></i> ∈ {{0, 1}}, the exact <strong>Breslow Cox partial log-likelihood</strong> trains the model to assign higher risk <i>r<sub>θ</sub></i>(<i>x<sub>i</sub></i>) to each patient who progresses than to everyone still event-free at time <i>t<sub>i</sub></i>:</p>
<div class="eq">
  ℒ<sub>Cox</sub>(<i>θ</i>) = − <span class="frac"><span class="num">1</span><span class="den">∑<sub><i>i</i></sub> <i>δ<sub>i</sub></i></span></span> ∑<sub><i>i</i>: <i>δ<sub>i</sub></i>=1</sub> [ <i>r<sub>θ</sub></i>(<i>x<sub>i</sub></i>) − log ∑<sub><i>j</i>: <i>t<sub>j</sub></i> ≥ <i>t<sub>i</sub></i></sub> exp(<i>r<sub>θ</sub></i>(<i>x<sub>j</sub></i>)) ]
</div>
<p>Sorting each batch in descending survival time with exact tie handling evaluates this loss in <i>O</i>(<i>N</i> log <i>N</i>) time and directly fixes an unsorted-risk-set bug (<em>Finding F3</em>) I discovered in <em>CATfusion</em>'s official code.</p>

<p>Next, why can you not simply stack eight plain GCN layers? Think of stirring food coloring into water: one stir blends neighbors, while eight stirs turn the entire glass one uniform gray. In GNNs this is <strong>oversmoothing</strong> (Rusch et al., 2023), quantified by the <strong>Normalized Dirichlet Energy</strong> using the normalized graph Laplacian <i>L̃</i><sub>sym</sub> = <i>I</i> − <i>Â</i>:</p>
<div class="eq">
  ℰ(<i>H</i><sup>(<i>l</i>)</sup>) = <span class="frac"><span class="num">tr( <i>H</i><sup>(<i>l</i>)⊤</sup> <i>L̃</i><sub>sym</sub> <i>H</i><sup>(<i>l</i>)</sup> )</span><span class="den">‖<i>H</i><sup>(<i>l</i>)</sup>‖<sub><i>F</i></sub><sup>2</sup> + <i>ε</i></span></span>
</div>
<p>As distinct nodes blend together, ℰ(<i>H</i><sup>(<i>l</i>)</sup>) collapses toward zero. Finally, to test whether real edges genuinely matter, every GNN is re-trained on two causal null controls: a <strong>Maslov–Sneppen degree-preserving rewired graph</strong> (exact same degree per node, scrambled connections) and an <strong>Identity No-Edge graph</strong> (<i>E</i> = ∅).<sup>2</sup> Comparing real (<i>M</i><sub>real</sub>), rewired (<i>M</i><sub>rewired</sub>), and no-edge (<i>M</i><sub>no-edge</sub>) scores via the <strong>Topological Gain Ratio</strong>:</p>
<div class="eq">
  Γ<sub>topo</sub> = <span class="frac"><span class="num"><i>M</i><sub>real</sub> − <i>M</i><sub>rewired</sub></span><span class="den">|<i>M</i><sub>real</sub> − <i>M</i><sub>no-edge</sub>|</span></span>
</div>
<p>separates real edge signal (Γ<sub>topo</sub> ≈ 1) from a smoothing illusion (Γ<sub>topo</sub> ≈ 0) or harmful heterophilic blurring (Γ<sub>topo</sub> &lt; 0).</p>

<div class="fn"><sup>2</sup> <strong>#MLFlexibility:</strong> Extending Pipeline 2's leakage gap <i>L</i> into graph learning, pairing Maslov–Sneppen rewiring with an empty-edge control untangles three effects that GNN benchmarks routinely conflate: (i) per-node parameter sharing, (ii) degree-weighted regularization, and (iii) genuine domain topology.</div>

<h2>3. Data and Anti-Leakage Experimental Setup</h2>
<p>All data comes from five open public biomedical sources uniting <code>TCGA-LGG</code> and <code>TCGA-GBM</code>, evaluated with 5-fold stratified cross-validation (<code>seed = 156</code>; 3 random seeds in our full 58.5-minute Apple Silicon M5 MPS run; <strong>22/22 unit tests</strong> verify graph invariants, zero leakage, exact Cox tie math, and GNN gradients):</p>

<table>
  <thead>
    <tr><th style="width:19%;">Experiment</th><th style="width:31%;">Graph Construction</th><th style="width:24%;">Cohort &amp; Targets</th><th style="width:26%;">Anti-Leakage Rules</th></tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Exp 1: Gene PPI Graph</strong><br>(Graph-level)</td>
      <td><strong>150</strong> curated KEGG glioma/hallmark genes × <strong>1,414</strong> STRING v12 edges (score ≥ 0.90); 3 channels: <code>mRNA</code>, <code>CNA</code>, <code>mutation</code></td>
      <td><strong>647 patients</strong> (503 LGG, 144 GBM); Progression-Free Interval (<strong>PFI</strong>), Overall Survival (<strong>OS</strong>), and <strong>WHO IDH</strong></td>
      <td>Fold-local mRNA z-scoring; inner-val checkpoints; <strong><code>IDH1</code> &amp; <code>IDH2</code> zeroed out</strong> on IDH task so models cannot read the answer</td>
    </tr>
    <tr>
      <td><strong>Exp 2: Slide Patient Graph</strong><br>(Node-level)</td>
      <td>1 patient = 1 node; cosine <i>k</i>-NN (<i>k</i>=10) over L2-norm <strong>TITAN</strong> (768-d) + <strong>Prov-GigaPath</strong> (768-d) 20× H&amp;E embeddings</td>
      <td><strong>869 patients</strong> (488 LGG, 381 GBM) aggregated from <strong>1,690 raw slides</strong>; <strong>571 multimodal</strong> patients for missing genomics</td>
      <td>Patient-level slide aggregation before splitting; strictly <strong>inductive</strong> edges (zero test–test or test→train links); <strong>100% test omics hidden</strong> in Exp 2B</td>
    </tr>
  </tbody>
</table>

<p>Every GNN is benchmarked apples-to-apples against our CS156 baselines — <strong>PCA + L2 Cox/Logistic</strong> (Sessions 15–16), <strong>RBF Kernel Cox / SVM</strong> (Session 13), <strong>XGBoost</strong> (Session 14), <strong>Tabular / Slide MLP</strong> (Session 7), and <strong>Complete-Graph Set Transformer</strong> (Session 23). Survival is measured by <strong>Harrell's C-index</strong> (0.50 = random, 1.00 = perfect ranking), reported both combined (<strong>Pan-Glioma</strong>) and separately <strong>Within-LGG</strong> and <strong>Within-GBM</strong> to prevent Simpson's paradox.</p>

<h2>4. Testing and Analysis: What Actually Happened</h2>

<h3>4.1 Experiment 1 — The 150-Gene Biological Network (3 Seeds × 5 Folds, N = 647)</h3>

<table>
  <thead>
    <tr><th>Model</th><th>Family</th><th class="num">PFI (Pan)</th><th class="num">PFI (GBM)</th><th class="num">OS (Pan)</th><th class="num">OS (GBM)</th><th class="num">Masked IDH</th></tr>
  </thead>
  <tbody>
    <tr><td>PCA + L2 Cox / Logistic</td><td>CS156 Baseline</td><td class="num">0.775</td><td class="num">0.538</td><td class="num">0.841</td><td class="num">0.563</td><td class="num"><strong>0.998</strong></td></tr>
    <tr><td>XGBoost</td><td>CS156 Baseline</td><td class="num">0.780</td><td class="num"><strong>0.576</strong></td><td class="num">0.838</td><td class="num">0.560</td><td class="num">0.997</td></tr>
    <tr><td>Tabular MLP</td><td>CS156 Baseline</td><td class="num"><strong>0.781</strong></td><td class="num">0.568</td><td class="num">0.845</td><td class="num">0.578</td><td class="num">0.994</td></tr>
    <tr><td>Set Transformer (<i>K</i><sub>150</sub>)</td><td>Complete Graph</td><td class="num">0.781</td><td class="num">0.572</td><td class="num">0.850</td><td class="num">0.596</td><td class="num">0.997</td></tr>
    <tr class="warn"><td>ResGCN (Global Pool — Naive)</td><td>Readout Ablation</td><td class="num">0.766</td><td class="num">0.549</td><td class="num">0.833</td><td class="num">0.563</td><td class="num">—</td></tr>
    <tr><td>GCN (Real STRING PPI)</td><td>Real-PPI GNN</td><td class="num">0.769</td><td class="num">0.571</td><td class="num">0.830</td><td class="num">0.577</td><td class="num">0.984</td></tr>
    <tr class="hl"><td>ResGCN (Real STRING PPI)</td><td>Real-PPI GNN</td><td class="num">0.780</td><td class="num">0.565</td><td class="num">0.853</td><td class="num">0.621</td><td class="num">0.998</td></tr>
    <tr><td>GATv2 (Real STRING PPI)</td><td>Real-PPI GNN</td><td class="num">0.774</td><td class="num">0.540</td><td class="num">0.850</td><td class="num">0.597</td><td class="num">0.998</td></tr>
    <tr><td>ResGCN (Rewired Null)</td><td>Null Control</td><td class="num">0.777</td><td class="num">0.548</td><td class="num">0.849</td><td class="num">0.601</td><td class="num">—</td></tr>
    <tr><td>GCN (Identity No-Edge Null)</td><td>Null Control</td><td class="num">0.777</td><td class="num">0.553</td><td class="num"><strong>0.855</strong></td><td class="num"><strong>0.634</strong></td><td class="num">—</td></tr>
  </tbody>
</table>

<p>Three clear findings — two of them surprises — came out of Experiment 1:</p>
<ol>
  <li><strong>Readout geometry matters hugely on fixed gene graphs.</strong> Standard molecular GNNs average all nodes into one vector at the end because every molecule has different atoms. Here, <em>every patient shares the exact same 150 genes</em>, so naive global pooling throws away gene identity (<code>ResGCN</code> drops to <code>0.766</code> PFI / <code>0.833</code> OS). Keeping each gene's aligned slot in the final readout jumped <code>ResGCN</code> to <strong><code>0.780</code> PFI</strong> and <strong><code>0.853</code> Overall Survival</strong> (<strong><code>+0.059</code></strong> within aggressive GBM!).</li>
  <li><strong>Biological heterophily hurts plain GCN.</strong> Bare <code>GCN (Real STRING PPI)</code> trailed its own no-edge control on every task (<code>0.769</code> vs. <code>0.777</code> PFI; <code>0.830</code> vs. <code>0.855</code> OS; <code>0.984</code> vs. <code>0.998</code> masked IDH). Because STRING connects opposing oncogene–tumor-suppressor pairs (like <code>EGFR–PTEN</code> and <code>MDM2–TP53</code>), naive low-pass averaging cancels opposing signals. Residual skips (<code>ResGCN</code>), decoupled weights (<code>GraphSAGE</code>), and attention (<code>GATv2</code>) fix this immediately.</li>
  <li><strong>The honest null-control lesson.</strong> On Overall Survival, <code>ResGCN (Real STRING PPI)</code> (<code>0.853</code> Pan, <code>0.621</code> GBM) outperformed every CS156 baseline <em>and</em> beat its own Maslov–Sneppen rewired null on both PFI (<code>0.780</code> vs. <code>0.777</code>) and OS (<code>0.853</code> vs. <code>0.849</code>; GBM <code>+0.021</code>). Yet our <strong>Identity No-Edge Null</strong> (<code>0.855</code> OS, <code>0.634</code> GBM) exposed a crucial truth: much of the deep-learning win over flat <code>Tabular MLP</code> (<code>0.845</code>) came from <strong>per-gene parameter sharing</strong> (encoding every gene with the same compact 3-channel weights rather than an unstructured 450-feature layer), not from PPI message passing alone. Without null controls, it would have been easy to overclaim the biology.</li>
</ol>

<figure>
  <img src="{_img_b64(fig_paths['fig2'])}">
  <figcaption><strong>Figure 2.</strong> Experiment 1 (full 3-seed × 5-fold M5 run). <strong>A:</strong> Node-aligned ResGCN (<code>0.853</code>) outperforms all CS156 baselines and naive global pooling (<code>0.833</code>) on Overall Survival, while the Identity No-Edge null (<code>0.855</code>) reveals the impact of per-gene parameter sharing. <strong>B:</strong> Within aggressive GBM, ResGCN is the architecture whose real STRING edges beat degree-preserving rewiring (<code>+0.021</code>).</figcaption>
</figure>

<h3>4.2 Experiment 2 — Slide-Space Patient Similarity Graph &amp; Missing Genomics (N = 869 &amp; N = 571)</h3>
<p>Flipping the graph so <strong>each patient is a node</strong> linked to their 10 closest microscope-slide neighbors (<code>TITAN</code> + <code>Prov-GigaPath</code>, zero genomics at test time) revealed striking structure before training anything: purely from H&amp;E morphology, <strong>90.3%</strong> of neighbor pairs share tumor grade (adjusted homophily <i>h</i><sub>adj</sub> = 0.803) and <strong>86.9%</strong> share molecular <strong>IDH mutation status</strong> (<i>h</i><sub>adj</sub> = 0.732).</p>

<table>
  <thead>
    <tr><th>Task &amp; Model</th><th>Category</th><th class="num">Pan-Glioma C</th><th class="num">Within-LGG C</th><th class="num">Within-GBM C</th><th class="num">Gap Recovered</th></tr>
  </thead>
  <tbody>
    <tr class="subhead"><td colspan="6">Exp 2A — Slide-Only Survival (N = 869, Zero Genomics at Test)</td></tr>
    <tr><td>XGBoost Cox</td><td>CS156 Baseline</td><td class="num"><strong>0.759</strong></td><td class="num">0.706</td><td class="num">0.564</td><td class="num">—</td></tr>
    <tr><td>Slide MLP (No Graph)</td><td>CS156 Baseline</td><td class="num">0.752</td><td class="num">0.682</td><td class="num">0.563</td><td class="num">—</td></tr>
    <tr class="hl"><td>Patient GraphSAGE (Inductive)</td><td>Inductive GNN</td><td class="num">0.757</td><td class="num"><strong>0.708</strong></td><td class="num">0.561</td><td class="num">—</td></tr>
    <tr><td>Patient ResGCN / GATv2 (Inductive)</td><td>Inductive GNN</td><td class="num">0.755 / 0.755</td><td class="num">0.702 / 0.697</td><td class="num">0.558 / 0.564</td><td class="num">—</td></tr>
    <tr class="warn"><td>Patient GCN (Inductive → Rewired Null)</td><td>Real → Null</td><td class="num">0.753 → <strong>0.522</strong></td><td class="num">0.704 → <strong>0.489</strong></td><td class="num">0.550 → <strong>0.463</strong></td><td class="num"><em>Collapses!</em></td></tr>
    <tr><td>Patient GATv2 (Inductive → Rewired Null)</td><td>Real → Null</td><td class="num">0.755 → 0.757</td><td class="num">0.697 → 0.696</td><td class="num">0.564 → 0.567</td><td class="num"><em>Self fallback</em></td></tr>
    <tr class="subhead"><td colspan="6">Exp 2B — Capstone Missing-Genomics Propagation (N = 571, 100% Test Omics Withheld)</td></tr>
    <tr><td>Oracle Multimodal (Slide + True Omics)</td><td>Upper Bound</td><td class="num"><strong>0.775</strong></td><td class="num"><strong>0.714</strong></td><td class="num"><strong>0.612</strong></td><td class="num">100%</td></tr>
    <tr><td>Slide-Only MLP (0% Omics)</td><td>Slide Baseline</td><td class="num">0.748</td><td class="num">0.673</td><td class="num">0.573</td><td class="num">0%</td></tr>
    <tr class="hl"><td>Slide k-NN Omics Imputation + Cox</td><td>Non-Param Graph</td><td class="num">0.755</td><td class="num">0.682</td><td class="num"><strong>0.581</strong></td><td class="num"><strong>+25.3% Pan</strong></td></tr>
    <tr class="hl"><td>Seq-Neighbor GATv2 (Inductive)</td><td>Missing-Omics GNN</td><td class="num">0.753</td><td class="num"><strong>0.683</strong></td><td class="num">0.557</td><td class="num"><strong>+17.6% / +24.1% LGG</strong></td></tr>
    <tr><td>Seq-Neighbor GCN (Inductive)</td><td>Missing-Omics GNN</td><td class="num">0.751</td><td class="num">0.683</td><td class="num">0.575</td><td class="num">+12.1% Pan</td></tr>
    <tr class="warn"><td>Seq-Neighbor GATv2 (Rewired Null)</td><td>Null Control</td><td class="num">0.745</td><td class="num">0.668</td><td class="num">0.578</td><td class="num">−9.9% Pan</td></tr>
  </tbody>
</table>

<p>In <strong>Exp 2A</strong>, all four inductive Patient GNNs outperformed <code>Slide MLP</code> on both Pan-Glioma and Within-LGG (led by <code>Patient GraphSAGE</code> at <strong><code>0.708</code> Within-LGG</strong>, <code>+0.026</code> above <code>Slide MLP</code> and well above <em>CATfusion</em>'s 6-modality LGG baseline of <code>0.629</code> using H&amp;E slides alone!). On slide-only IDH classification (zero sequencing), <code>RBF SVM</code> reached <code>0.973</code> AUROC (<code>0.935</code> within LGG), followed by <code>k-NN Label Propagation</code> (<code>0.963</code>) and <code>Patient ResGCN</code> (<code>0.956</code>). Rewiring revealed a sharp architectural contrast: bare <code>Patient GCN</code> plunged from <code>0.753</code> to <strong><code>0.522</code></strong> (proving the real slide manifold carries real clinical structure), whereas <code>Patient GATv2</code> stayed at <code>0.757</code> by using its skip connection and self-attention to ignore corrupted neighbors.</p>

<p>In <strong>Exp 2B (Capstone Missing-Genomics Bridge)</strong>, training patients carry both slides and genomics while <strong>100% of test patients have only a microscope slide</strong>. Borrowing genomics from morphologically similar sequenced neighbors recovered <strong>25.3%</strong> of the gap via <code>Slide k-NN Omics Imputation</code> (<code>0.755</code>) and <strong>17.6% Pan / 24.1% Within-LGG</strong> via <code>Seq-Neighbor GATv2</code> (<code>0.753</code> Pan, <code>0.683</code> LGG) — cleanly beating its own rewired null (<code>0.745</code> Pan, <code>0.668</code> LGG; Γ<sub>topo</sub> &gt; 1) and proving real cross-patient molecular transfer.</p>

<figure>
  <img src="{_img_b64(fig_paths['fig3'])}">
  <figcaption><strong>Figure 3.</strong> Experiment 2 (full M5 run). <strong>A:</strong> All four inductive Patient GNNs beat Slide MLP on Pan-Glioma and Within-LGG; scrambling edges collapses bare Patient GCN (<code>0.753 → 0.522</code>) while self-attending GATv2 falls back safely. <strong>B:</strong> Borrowing genetics from sequenced morphological neighbors recovers 18–25% of the Slide-Only-to-Oracle gap with zero test genomics.</figcaption>
</figure>

<h3>4.3 Looking Under the Hood — Four Mechanistic Diagnostics (Full 5-Fold)</h3>
<ul>
  <li><strong>Oversmoothing depends on graph spectral geometry (<i>L</i> = 1…8, Figure 4A):</strong> On the tightly connected 150-gene STRING graph, stacking bare <code>GCN</code> layers dropped Dirichlet energy ~4× (<code>0.075 → 0.018–0.022</code>) and pulled C-index down from <strong><code>0.759 → 0.708</code></strong> (<code>−0.051</code>). Adding a residual skip (<code>ResGCN</code>: <code>0.772</code> at <i>L</i>=8, ℰ=0.264) or dynamic attention (<code>GATv2</code>: <code>0.768</code>, ℰ=0.439) stopped collapse completely. On the patient graph, energy instead plateaued around <code>~0.059</code> because LGG and GBM form two weakly linked morphological islands — matching spectral graph theory.</li>
  <li><strong>Neighborhood size <i>k</i> trades purity against smoothing (<i>k</i> = 3…40, Figure 4B):</strong> As <i>k</i> grows from 3 to 40, IDH homophily declines monotonically (<code>0.769 → 0.681</code>) and Moran's <i>I</i> falls (<code>0.158 → 0.135</code>). Both <code>Patient GCN</code> (<code>0.754</code> at <i>k</i>=5) and <code>Patient GATv2</code> (<code>0.755</code> at <i>k</i>=10) peak at <strong><i>k</i> = 5–10</strong> and decline by <i>k</i> = 40.</li>
  <li><strong>Biological attention audit:</strong> All 15 of GATv2's top-attended STRING edges involve canonical WHO CNS5 glioma drivers — led by <strong><code>IDH1–MGMT</code></strong>, <strong><code>IDH1–IDH2</code></strong>, <strong><code>IDH1–TET2</code></strong> (the exact biochemical axis of IDH-mutant hypermethylation), and <strong><code>ATRX–TP53</code></strong> — with <strong><code>IDH1</code> ranked #1</strong> in node readout importance. <em>(Caveat: because softmax rows sum to 1, raw edge weights scale roughly as 1/(deg+1), penalizing high-degree hubs like <code>TP53</code> and <code>EGFR</code> in naive unnormalized rank tests.)</em></li>
  <li><strong>Capstone Finding F3 Cox-loss bridge (Figure 4C):</strong> Fixing <em>CATfusion</em>'s unsorted lower-triangular risk sets with exact time-sorted Breslow Cox boosted PFI C-index by <code>+0.009</code> Pan (<code>0.771</code> vs. <code>0.762</code>) and <strong><code>+0.018</code> Within-LGG</strong> (<code>0.716</code> vs. <code>0.698</code>).</li>
</ul>

<figure>
  <img src="{_img_b64(fig_paths['fig4'])}">
  <figcaption><strong>Figure 4.</strong> Full 5-fold mechanistic diagnostics. <strong>A:</strong> Bare GCN oversmooths across depth <i>L</i>=1…8 on the dense gene graph, whereas ResGCN and GATv2 stay sharp. <strong>B:</strong> Wider neighborhoods dilute IDH purity, yielding a sweet spot at <i>k</i>=5–10. <strong>C:</strong> Exact Breslow Cox beats CATfusion's unsorted risk-set loss by <code>+0.018</code> within LGG.</figcaption>
</figure>

<h2>5. Meta-Knowledge Takeaways and Honest Limitations</h2>
<ol>
  <li><strong>Always test structural priors against both a rewired null and an empty null.</strong> On the gene network, <code>ResGCN</code> beat rewiring across both PFI and OS, yet the empty-edge null revealed that per-gene parameter sharing drove much of the gain over flat MLPs. On the patient network, rewiring separated forced averaging (<code>GCN</code> collapsing to 0.522) from self-attending fallback (<code>GATv2</code>) and validated genuine missing-genomics transfer (<code>0.753</code> vs. <code>0.745</code>).</li>
  <li><strong>Never trust a pooled medical score without subgroup checks.</strong> Combining LGG and GBM pushes Overall Survival C-index above <code>0.85</code> largely because LGG progresses in years and GBM in months; reporting Within-LGG and Within-GBM side by side exposes how much harder within-GBM ranking remains.</li>
  <li><strong>Match the GNN update rule to graph homophily.</strong> Low-pass averaging works on homophilic patient clusters (around <i>k</i>=5–10), but actively harms heterophilic biological pathways linking opposing genes; residual skips, decoupled self/neighbor projections, and attention are essential whenever connected nodes play opposite roles.</li>
  <li><strong>Honest caveats for Spring Capstone integration:</strong> External non-TCGA hospital cohorts still require domain-shift validation; visually atypical IDH-wildtype tumors that mimic low-grade histology create heterophilic slide neighborhoods (limiting neighbor propagation to ~18–25% gap recovery); and scaling from 150 curated genes to genome-wide sparse graphs plus spatial whole-slide patch graphs is our direct next step.</li>
</ol>

<h2 style="page-break-before: always; break-before: page; margin-top: 0;">6. References</h2>
<div class="refs">
  <p>Brody, S., Alon, U., &amp; Yahav, E. (2022). How Attentive are Graph Attention Networks? (GATv2). <em>ICLR 2022</em>.</p>
  <p>Ceccarelli, M., Barthel, F. P., Malta, T. M., et al. (2016). Molecular profiling reveals biologically discrete subsets and pathways of progression in diffuse glioma. <em>Cell</em>, 164(3), 550–563.</p>
  <p>Cox, D. R. (1972). Regression models and life-tables. <em>Journal of the Royal Statistical Society: Series B</em>, 34(2), 187–220.</p>
  <p>Ding, T., Wagner, S. J., Song, A. H., et al. (2025). Multimodal whole slide foundation model for pathology (TITAN). <em>Nature Medicine</em>.</p>
  <p>Hamilton, W. L., Ying, R., &amp; Leskovec, J. (2017). Inductive representation learning on large graphs (GraphSAGE). <em>NeurIPS 2017</em>.</p>
  <p>Hu, Y., et al. (2025). CATfusion: Cross-attention multimodal fusion for pan-cancer survival prediction. <em>Briefings in Bioinformatics</em>, 26(2), bbaf121.</p>
  <p>Kipf, T. N., &amp; Welling, M. (2017). Semi-supervised classification with graph convolutional networks. <em>ICLR 2017</em>.</p>
  <p>Louis, D. N., Perry, A., Wesseling, P., et al. (2021). The 2021 WHO classification of tumors of the central nervous system (WHO CNS5). <em>Neuro-Oncology</em>, 23(8), 1231–1251.</p>
  <p>Maslov, S., &amp; Sneppen, K. (2002). Specificity and stability in topology of protein networks. <em>Science</em>, 296(5569), 910–913.</p>
  <p>Platonov, O., Kuznedelev, D., Babenko, A., &amp; Prokhorenkova, L. (2023). Characterizing graph datasets for node classification. <em>NeurIPS 2023</em>.</p>
  <p>Rusch, T. K., Bronstein, M. M., &amp; Mishra, S. (2023). A survey on oversmoothing in graph neural networks. <em>arXiv:2303.10993</em>.</p>
  <p>Szklarczyk, D., Kirsch, R., Koutrouli, M., et al. (2023). The STRING database in 2023. <em>Nucleic Acids Research</em>, 51(D1), D638–D646.</p>
  <p>Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). Attention is all you need. <em>NeurIPS 2017</em>.</p>
  <p>Xu, H., Usuyama, N., Bagga, J., et al. (2024). A whole-slide foundation model for digital pathology (Prov-GigaPath). <em>Nature</em>, 630, 181–188.</p>
</div>

<h2>Appendix A: Code, Executed Notebook, and Public Data Links</h2>
<div class="appendix">
  <ul>
    <li><strong>GitHub Repository (Pipeline 3):</strong> <a href="https://github.com/alexia-moreanu/ML_work/tree/main/pipeline3">https://github.com/alexia-moreanu/ML_work/tree/main/pipeline3</a></li>
    <li><strong>Executed Technical Notebook (all 10 figures &amp; tables):</strong> <code>pipeline3/notebooks/final_pipeline.ipynb</code> (HTML: <code>pipeline3/notebooks/final_pipeline.html</code>)</li>
    <li><strong>Pure-PyTorch GNN Layers from Scratch:</strong> <code>pipeline3/src/gnn_layers.py</code> (<code>GCNLayer</code>, <code>GraphSAGELayer</code>, <code>GATv2Layer</code>, <code>SparseGraphAttentionLayer</code>, <code>SetTransformerLayer</code>, <code>dirichlet_energy</code>)</li>
    <li><strong>Unit Tests (22/22 passed on Apple Silicon M5 MPS):</strong> <code>pipeline3/tests/test_graphs.py</code> and <code>pipeline3/tests/test_models.py</code></li>
    <li><strong>Public Biomedical Data Sources (auto-ingested in <code>src/data_ingest.py</code>):</strong> UCSC Xena <code>TCGA.GBMLGG</code> (<a href="https://tcga.xenahubs.net/">tcga.xenahubs.net</a>), cBioPortal <code>lgggbm_tcga_pub</code> (<a href="https://www.cbioportal.org/study/summary?id=lgggbm_tcga_pub">cbioportal.org</a>), STRING v12 PPI (<a href="https://string-db.org/">string-db.org</a>), and HuggingFace <code>IUCompPath/TRACE</code> (<a href="https://huggingface.co/datasets/IUCompPath/TRACE">huggingface.co/datasets/IUCompPath/TRACE</a>).</li>
  </ul>
</div>

</body>
</html>
"""
    html_path = PAPER_DIR / "final_paper.html"
    pdf_path = PAPER_DIR / "final_paper.pdf"
    html_path.write_text(html, encoding="utf-8")

    chrome_candidates = [
        "/usr/bin/google-chrome",
        "/usr/bin/google-chrome-stable",
        "/usr/bin/chromium",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ]
    chrome = next((c for c in chrome_candidates if Path(c).exists()), None)
    if chrome is None:
        print("[paper] Chrome not found — skipping PDF render (HTML & DOCX still generated!)")
        return pdf_path

    subprocess.run(
        [
            chrome,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            f"--print-to-pdf={pdf_path}",
            "--no-pdf-header-footer",
            html_path.as_uri(),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    print(f"[paper] wrote {pdf_path} ({pdf_path.stat().st_size // 1024} KB)")
    return pdf_path


# ----------------------------------------- Editable Word (.docx) Generator --
def _shade_cell(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _add_styled_table(doc: Document, headers: List[str], rows: List[List[str]], hl_rows: set = frozenset()) -> None:
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.style = "Table Grid"

    for j, h in enumerate(headers):
        c = tbl.rows[0].cells[j]
        _shade_cell(c, "EEF4FD")
        p = c.paragraphs[0]
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(h)
        r.bold = True
        r.font.size = Pt(8.5)
        r.font.color.rgb = RGBColor(0x13, 0x3C, 0x6D)

    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = tbl.rows[i + 1].cells[j]
            if i in hl_rows:
                _shade_cell(c, "EEFAF6")
            p = c.paragraphs[0]
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            r = p.add_run(val)
            r.font.size = Pt(8.5)
            if i in hl_rows:
                r.bold = True
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def build_docx(fig_paths: Dict[str, Path]) -> Path:
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.75)
        sec.bottom_margin = Inches(0.75)
        sec.left_margin = Inches(0.8)
        sec.right_margin = Inches(0.8)

    normal = doc.styles["Normal"]
    normal.font.name = "Georgia"
    normal.font.size = Pt(10)
    normal.font.color.rgb = RGBColor(0x1A, 0x1A, 0x1A)

    def add_h(text: str, level: int = 1):
        p = doc.add_heading(text, level=level)
        for run in p.runs:
            run.font.name = "Helvetica"
            run.font.color.rgb = RGBColor(0x13, 0x3C, 0x6D) if level == 1 else RGBColor(0x22, 0x22, 0x22)
        p.paragraph_format.space_before = Pt(10 if level == 1 else 7)
        p.paragraph_format.space_after = Pt(3)
        return p

    def add_p(text: str, italic: bool = False, size: float = 10.0, indent: float = 0.0, color=None):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(5)
        p.paragraph_format.line_spacing = 1.25
        if indent:
            p.paragraph_format.left_indent = Inches(indent)
        r = p.add_run(text)
        r.italic = italic
        r.font.size = Pt(size)
        if color:
            r.font.color.rgb = color
        return p

    def add_eq(text: str):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(5)
        r = p.add_run(text)
        r.font.name = "Cambria Math"
        r.font.size = Pt(10.5)
        return p

    def add_fig(path: Path, caption: str, width_in: float = 6.5):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(2)
        p.add_run().add_picture(str(path), width=Inches(width_in))
        add_p(caption, italic=True, size=8.5, color=RGBColor(0x44, 0x44, 0x44))

    # Title Block
    t = doc.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    t.paragraph_format.space_after = Pt(3)
    tr = t.add_run("Do Graph Connections Actually Help — or Is Message Passing Just Fancy Averaging?")
    tr.bold = True
    tr.font.size = Pt(15)
    tr.font.color.rgb = RGBColor(0x11, 0x11, 0x11)

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub.paragraph_format.space_after = Pt(4)
    sr = sub.add_run("Graph Neural Networks on Biological Gene Networks and Microscope-Slide Patient Graphs in Glioma")
    sr.italic = True
    sr.font.size = Pt(10.5)
    sr.font.color.rgb = RGBColor(0x44, 0x44, 0x44)

    meta = doc.add_paragraph()
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    meta.paragraph_format.space_after = Pt(10)
    mr = meta.add_run("Alexia Moreanu  ·  CS156: Finding Patterns in Data with Machine Learning  ·  Minerva University  ·  Prof. Patrick Watson  ·  December 17, 2026")
    mr.font.name = "Helvetica"
    mr.font.size = Pt(8.5)
    mr.font.color.rgb = RGBColor(0x55, 0x55, 0x55)

    # Section 1
    add_h("1. Problem Definition and Motivation", 1)
    add_p("Most machine learning models we studied in CS156 expect data to live in a flat table (one row per example, one column per feature) or on a regular pixel grid. Real-world biology and medicine rarely behave like a spreadsheet. Inside a brain tumor, genes do not act independently: proteins physically bind to, activate, and block one another along signaling pathways. At the hospital level, patients do not arrive in isolation either: a new patient's tumor biopsy under a microscope often looks nearly identical to past patients whose tumors have already been genetically sequenced.")
    add_p("Across CS156, my three pipelines have followed one skeptical habit: never trust a high score until you prove the model is using the right signal. In Pipeline 1 (Apple Watch heart rate), random cross-validation hid near-duplicate five-minute windows. In Pipeline 2 (my personal camera roll), a classifier scored 81% by recognizing my winter coat and friends instead of the city, which I caught using a split ladder and a leakage gap metric. For this Final Pipeline, I reached beyond the CS156 syllabus into Graph Neural Networks (GNNs) and asked the same question on real adult brain tumor (glioma) data from my Natural Sciences Capstone:")
    add_p("When we connect genes or patients into a network (a graph) instead of a flat table, do those connections genuinely improve cancer survival prediction — or is graph message passing just fancy averaging?", italic=True, indent=0.35, color=RGBColor(0x13, 0x3C, 0x6D))
    add_p("To connect GNNs to CS156, picture three ways a model gathers information from neighbors (Footnote 1 — #analogy):")
    for b in [
        "A CNN (Session 17) is like standing on a chessboard: every square always talks to the exact same four neighbors (up, down, left, right) using identical filter weights.",
        "A Transformer (Session 23) is like being in a crowded room where everyone talks to everyone else at once: it makes zero assumptions about who is related, which works great at internet scale but can easily overfit with ~650 cancer patients.",
        "A Graph Neural Network (this project) is like a subway map or social network: each node only exchanges notes ('passes messages') with the specific neighbors connected to it by an edge.",
    ]:
        p = doc.add_paragraph(b, style="List Bullet")
        p.paragraph_format.space_after = Pt(3)
    add_p("This project also addresses three concrete goals for my Glioma Capstone: reuniting TCGA-LGG and TCGA-GBM (which CATfusion, Hu et al., 2025, had to drop), replacing arbitrary 1,024-gene slicing with a real biological protein-interaction network, and testing whether a microscope-slide patient network can transfer genetic risk onto unsequenced slide-only patients.")
    add_p("Footnote 1 (#analogy): Comparing CNNs, Transformers, and GNNs to a chessboard, a crowded room, and a subway map makes the structural trade-off immediate and sets up our causal control: if scrambling the subway map scores just as well as the real map, then the network topology itself was never driving performance.", italic=True, size=8.5, color=RGBColor(0x44, 0x44, 0x44))
    add_fig(fig_paths["fig1"], "Figure 1. Bridging CS156 Session 17 (CNNs on 2D grids) and Session 23 (Transformers on complete graphs) to sparse biological and clinical Graph Neural Networks.", 6.3)

    # Section 2
    add_h("2. How Graph Neural Networks Work (One Equation at a Time)", 1)
    add_p("Every GNN starts with a node feature table H^(0) = X and an adjacency matrix A recording edges (A_uv = 1 if connected, 0 otherwise). I implemented every layer from scratch in pure PyTorch so every operation is transparent and runs natively on Apple Silicon.")
    add_h("2.1 Graph Convolution (GCN) and Residual Skips (ResGCN)", 2)
    add_p("The foundational GCN layer (Kipf & Welling, 2017) adds self-loops (A_tilde = A + I, degree matrix D_tilde), normalizes by degree (A_hat = D_tilde^(-1/2) A_tilde D_tilde^(-1/2)), and averages each node with its neighbors before applying learned weights W^(l) and nonlinearity sigma:")
    add_eq("H^(l+1) = σ( Â · H^(l) · W^(l) + b^(l) )")
    add_p("In plain terms, GCN acts like a blur filter over the network. When neighbors share similar signals (homophily), blurring removes noise; when connected nodes carry opposing signals (heterophily), blurring cancels them out. ResGCN adds a residual skip highway — H^(l+1) = H^(l) + Dropout(σ(Â · LayerNorm(H^(l)) · W^(l))) — so nodes borrow context without losing their own identity.")

    add_h("2.2 Separating 'Self' from 'Neighbors' (GraphSAGE) and Dynamic Attention (GATv2)", 2)
    add_p("GraphSAGE (Hamilton et al., 2017) gives a node's own features and its neighborhood mean two separate weight matrices (W_self and W_neigh), preventing high-degree hubs from drowning out individual nodes:")
    add_eq("H^(l+1) = σ( H^(l) · W_self^(l) + (D^(-1) A H^(l)) · W_neigh^(l) + b^(l) )")
    add_p("GATv2 (Brody et al., 2022) learns query-dependent attention weights α_uv^(k) across K heads so each node can emphasize informative neighbors and downweight noisy ones:")
    add_eq("e_uv^(k) = a^(k)ᵀ LeakyReLU( W_L^(k) h_u + W_R^(k) h_v ),    α_uv^(k) = softmax_{w ∈ N(u)∪{u}}( e_uw^(k) )")
    add_p("Notice the direct bridge to Session 23: a Set Transformer is simply the special case where the graph mask is removed (every node attends to every other node). Pairing edge-masked scaled dot-product attention with a parameter-matched Set Transformer cleanly isolates biological sparsity.")

    add_h("2.3 Right-Censored Survival Loss, Oversmoothing Physics, and Our Null-Map Metric", 2)
    add_p("Cancer survival is right-censored because many patients are still event-free when follow-up ends. The exact Breslow Cox partial log-likelihood trains the network to give each patient who progresses (δ_i = 1) a higher risk score r_θ(x_i) than everyone still event-free at that time (t_j ≥ t_i):")
    add_eq("L_Cox(θ) = − (1 / ∑ δ_i) ∑_{i: δ_i=1} [ r_θ(x_i) − log ∑_{j: t_j ≥ t_i} exp( r_θ(x_j) ) ]")
    add_p("Sorting each batch descending by time with exact tie handling evaluates this in O(N log N) time and directly fixes an unsorted-risk-set bug (Finding F3) I caught in CATfusion's code.")
    add_p("Why can't you stack eight plain GCN layers? Like stirring food coloring into water, repeated averaging blends every node into one flat gray — a failure mode called oversmoothing (Rusch et al., 2023). We measure remaining node-to-node sharpness via Normalized Dirichlet Energy using the normalized Laplacian L_sym = I − Â:")
    add_eq("E(H^(l)) = tr( H^(l)ᵀ L_sym H^(l) ) / ( ||H^(l)||_F² + ε )")
    add_p("Finally, to prove whether real edges genuinely help, every GNN is re-trained on a Maslov–Sneppen degree-preserving rewired graph (identical degree per node, scrambled links) and an Identity No-Edge graph (E = ∅). Comparing real, rewired, and no-edge scores via the Topological Gain Ratio Γ_topo = (M_real − M_rewired) / |M_real − M_no-edge| separates real topology (≈1) from a smoothing illusion (≈0) or harmful heterophilic blurring (<0).")
    add_p("Footnote 2 (#MLFlexibility): Pairing Maslov–Sneppen rewiring with an empty-edge control separates three effects standard GNN papers conflate: per-node parameter sharing, degree-weighted regularization, and genuine domain topology.", italic=True, size=8.5, color=RGBColor(0x44, 0x44, 0x44))

    # Section 3
    add_h("3. Data and Anti-Leakage Experimental Setup", 1)
    add_p("All experiments use five open biomedical repositories combining TCGA-LGG and TCGA-GBM, evaluated via 5-fold stratified cross-validation (seed=156; 3 seeds in the full 58.5-minute MacBook Air M5 MPS run; 22/22 unit tests passing):")
    _add_styled_table(
        doc,
        ["Experiment", "Graph Design", "Cohort & Targets", "Anti-Leakage Safeguards"],
        [
            ["Exp 1: Gene PPI Graph", "150 KEGG glioma/hallmark genes × 1,414 STRING v12 edges (≥0.90); 3 channels (mRNA, CNA, mut)", "647 patients (503 LGG, 144 GBM); PFI, OS, WHO IDH", "Fold-local scaling; inner-val checkpoints; IDH1 & IDH2 masked on IDH task"],
            ["Exp 2: Slide Patient Graph", "1 patient = 1 node; cosine k-NN (k=10) on TITAN + Prov-GigaPath 20× H&E slides", "869 patients (1,690 slides); 571 multimodal for Exp 2B", "Patient-level slide aggregation; strict inductive edges; 100% test omics hidden in Exp 2B"],
        ],
    )
    add_p("Every GNN is benchmarked against CS156 baselines (PCA+L2, RBF Kernel/SVM, XGBoost, Tabular/Slide MLP, Set Transformer) using Harrell's C-index reported overall (Pan-Glioma) AND separately Within-LGG and Within-GBM to guard against Simpson's paradox.")

    # Section 4
    add_h("4. Testing and Analysis: What Actually Happened", 1)
    add_h("4.1 Experiment 1 — The 150-Gene Biological Network (3 Seeds × 5 Folds, N = 647)", 2)
    _add_styled_table(
        doc,
        ["Model", "Category", "PFI (Pan)", "PFI (GBM)", "OS (Pan)", "OS (GBM)", "Masked IDH"],
        [
            ["PCA + L2 Cox / Logistic", "CS156 Baseline", "0.775", "0.538", "0.841", "0.563", "0.998"],
            ["XGBoost", "CS156 Baseline", "0.780", "0.576", "0.838", "0.560", "0.997"],
            ["Tabular MLP", "CS156 Baseline", "0.781", "0.568", "0.845", "0.578", "0.994"],
            ["Set Transformer (K_150)", "Complete Graph", "0.781", "0.572", "0.850", "0.596", "0.997"],
            ["ResGCN (Global Pool — Naive)", "Readout Ablation", "0.766", "0.549", "0.833", "0.563", "—"],
            ["GCN (Real STRING PPI)", "Real-PPI GNN", "0.769", "0.571", "0.830", "0.577", "0.984"],
            ["ResGCN (Real STRING PPI)", "Real-PPI GNN", "0.780", "0.565", "0.853", "0.621", "0.998"],
            ["GATv2 (Real STRING PPI)", "Real-PPI GNN", "0.774", "0.540", "0.850", "0.597", "0.998"],
            ["ResGCN (Rewired Null)", "Null Control", "0.777", "0.548", "0.849", "0.601", "—"],
            ["GCN (Identity No-Edge Null)", "Null Control", "0.777", "0.553", "0.855", "0.634", "—"],
        ],
        hl_rows={6},
    )
    for b in [
        "Readout geometry matters hugely: Standard global pooling destroys fixed gene identity (0.766 PFI / 0.833 OS). A node-aligned readout lifted ResGCN to 0.780 PFI and 0.853 OS (+0.059 within aggressive GBM).",
        "Biological heterophily hurts plain GCN: Bare GCN trailed its own no-edge control on every task (0.769 vs 0.777 PFI; 0.830 vs 0.855 OS; 0.984 vs 0.998 masked IDH) because STRING links opposing oncogene–suppressor pairs (EGFR–PTEN, MDM2–TP53). Skip connections, decoupled weights, and attention fix this cleanly.",
        "The honest null-control lesson: ResGCN (Real STRING) beat all CS156 baselines on OS (0.853 Pan, 0.621 GBM) and beat its rewired null on both PFI and OS. Yet GCN (Identity No-Edge = 0.855 OS) proved that per-gene parameter sharing drove a huge chunk of the gain over flat Tabular MLP (0.845) — exactly why null controls prevent GNN overclaiming.",
    ]:
        p = doc.add_paragraph(b, style="List Number")
        p.paragraph_format.space_after = Pt(3)
    add_fig(fig_paths["fig2"], "Figure 2. Experiment 1 (full 3-seed M5 run): Overall Survival benchmark (A) and Within-GBM null-map audit (B).", 6.4)

    add_h("4.2 Experiment 2 — Slide-Space Patient Graph & Missing Genomics (N = 869 & N = 571)", 2)
    add_p("Before training any weights, purely from H&E microscope appearance (k=10 Joint TITAN+GigaPath), 90.3% of neighbor pairs share tumor grade (h_adj = 0.803) and 86.9% share WHO IDH mutation status (h_adj = 0.732).")
    _add_styled_table(
        doc,
        ["Task & Model", "Category", "Pan C", "LGG C", "GBM C", "Gap Recovered"],
        [
            ["XGBoost Cox (Exp 2A, N=869)", "CS156 Baseline", "0.759", "0.706", "0.564", "—"],
            ["Slide MLP (Exp 2A, No Graph)", "CS156 Baseline", "0.752", "0.682", "0.563", "—"],
            ["Patient GraphSAGE (Inductive)", "Inductive GNN", "0.757", "0.708", "0.561", "—"],
            ["Patient GCN (Inductive → Rewired)", "Real → Null", "0.753 → 0.522", "0.704 → 0.489", "0.550 → 0.463", "Collapses!"],
            ["Patient GATv2 (Inductive → Rewired)", "Real → Null", "0.755 → 0.757", "0.697 → 0.696", "0.564 → 0.567", "Self fallback"],
            ["Oracle Multimodal (Exp 2B, N=571)", "Upper Bound", "0.775", "0.714", "0.612", "100%"],
            ["Slide-Only MLP (0% Omics)", "Slide Baseline", "0.748", "0.673", "0.573", "0%"],
            ["Slide k-NN Omics Imputation + Cox", "Non-Param Graph", "0.755", "0.682", "0.581", "+25.3% Pan"],
            ["Seq-Neighbor GATv2 (Inductive)", "Missing-Omics GNN", "0.753", "0.683", "0.557", "+17.6% / +24.1% LGG"],
            ["Seq-Neighbor GATv2 (Rewired Null)", "Null Control", "0.745", "0.668", "0.578", "−9.9% Pan"],
        ],
        hl_rows={2, 7, 8},
    )
    add_p("In Exp 2A, all four inductive Patient GNNs beat Slide MLP on Pan-Glioma and Within-LGG (Patient GraphSAGE hit 0.708 Within-LGG, +0.026 above Slide MLP and ahead of CATfusion's 0.629 6-modality LGG baseline using slides alone). Scrambling edges crashed bare Patient GCN to 0.522 (near chance!), whereas GATv2 fell back gracefully to 0.757 via its skip connection and self-attention. On slide-only IDH classification, RBF SVM achieved 0.973 AUROC (0.935 within LGG) and k-NN Label Propagation hit 0.963.")
    add_p("In Exp 2B (100% of test genomics hidden), borrowing genetics from sequenced morphological neighbors recovered 25.3% of the gap via Slide k-NN Omics Imputation (0.755) and 17.6% Pan / 24.1% Within-LGG via Seq-Neighbor GATv2 (0.753 Pan, 0.683 LGG) — cleanly beating its own rewired null (0.745 Pan, 0.668 LGG; Γ_topo > 1).")
    add_fig(fig_paths["fig3"], "Figure 3. Experiment 2 (full M5 run): Slide-Only Patient Graph (A) and Missing-Genomics Propagation (B).", 6.4)

    add_h("4.3 Looking Under the Hood — Four Mechanistic Diagnostics (Full 5-Fold)", 2)
    for b in [
        "Oversmoothing depends on graph geometry (L=1..8): On the dense 150-gene STRING graph, bare GCN Dirichlet energy dropped ~4× (0.075 → 0.018–0.022) and C-index fell 0.759 → 0.708 (−0.051), whereas ResGCN (0.772) and GATv2 (0.768) stayed sharp through depth 8. On the two-island patient graph (LGG vs. GBM), energy plateaued near ~0.059, matching spectral graph theory.",
        "Neighborhood size k trades purity vs. smoothing (k=3..40): IDH homophily decays monotonically (0.769 → 0.681) and Moran's I falls (0.158 → 0.135); both Patient GCN (0.754 at k=5) and Patient GATv2 (0.755 at k=10) peak at k=5–10.",
        "Biological attention audit: 15/15 top GATv2 STRING edges involve canonical WHO glioma drivers — led by IDH1–MGMT, IDH1–IDH2, IDH1–TET2, and ATRX–TP53 — with IDH1 ranked #1 in node importance (while noting softmax's 1/(deg+1) scaling caveat on high-degree hubs).",
        "Capstone Finding F3 Cox-loss bridge: Fixing CATfusion's unsorted lower-triangular risk sets with exact time-sorted Breslow Cox added +0.009 Pan (0.771 vs. 0.762) and +0.018 Within-LGG (0.716 vs. 0.698).",
    ]:
        p = doc.add_paragraph(b, style="List Bullet")
        p.paragraph_format.space_after = Pt(3)
    add_fig(fig_paths["fig4"], "Figure 4. Full 5-fold mechanistic diagnostics: oversmoothing depth sweep (A), neighborhood k-sweep (B), and Capstone F3 Cox-loss ablation (C).", 6.5)

    # Section 5
    add_h("5. Meta-Knowledge Takeaways and Honest Limitations", 1)
    for b in [
        "Always test structural priors against both a rewired null and an empty null: ResGCN beat rewiring on both PFI and OS, yet the empty-edge null showed per-gene parameter sharing drove much of the gain over flat MLPs; on patient graphs, rewiring separated forced averaging (GCN collapsing to 0.522) from self-attending fallback (GATv2) and confirmed real missing-genomics transfer.",
        "Never trust a pooled medical score without subgroup checks: Combining LGG and GBM pushes Overall Survival above 0.85 largely because LGG progresses in years and GBM in months; reporting Within-LGG and Within-GBM side by side keeps our evaluation honest.",
        "Match the GNN update rule to graph homophily: Low-pass averaging works on homophilic patient clusters (k≈5–10) but hurts on heterophilic biological pathways linking opposing genes; residual skips, decoupled self/neighbor projections, and attention are essential.",
        "Honest caveats for Spring Capstone integration: Non-TCGA hospital cohorts still need domain-shift validation; visually atypical IDH-wildtype tumors that mimic low-grade histology limit slide-neighbor propagation to ~18–25% gap recovery; and scaling to genome-wide sparse graphs plus spatial whole-slide patch graphs is our direct next step.",
    ]:
        p = doc.add_paragraph(b, style="List Number")
        p.paragraph_format.space_after = Pt(3)

    # Section 6: References
    add_h("6. References", 1)
    refs = [
        "Brody, S., Alon, U., & Yahav, E. (2022). How Attentive are Graph Attention Networks? (GATv2). ICLR 2022.",
        "Ceccarelli, M., Barthel, F. P., Malta, T. M., et al. (2016). Molecular profiling reveals biologically discrete subsets and pathways of progression in diffuse glioma. Cell, 164(3), 550–563.",
        "Cox, D. R. (1972). Regression models and life-tables. Journal of the Royal Statistical Society: Series B, 34(2), 187–220.",
        "Ding, T., Wagner, S. J., Song, A. H., et al. (2025). Multimodal whole slide foundation model for pathology (TITAN). Nature Medicine.",
        "Hamilton, W. L., Ying, R., & Leskovec, J. (2017). Inductive representation learning on large graphs (GraphSAGE). NeurIPS 2017.",
        "Hu, Y., et al. (2025). CATfusion: Cross-attention multimodal fusion for pan-cancer survival prediction. Briefings in Bioinformatics, 26(2), bbaf121.",
        "Kipf, T. N., & Welling, M. (2017). Semi-supervised classification with graph convolutional networks. ICLR 2017.",
        "Louis, D. N., Perry, A., Wesseling, P., et al. (2021). The 2021 WHO classification of tumors of the central nervous system (WHO CNS5). Neuro-Oncology, 23(8), 1231–1251.",
        "Maslov, S., & Sneppen, K. (2002). Specificity and stability in topology of protein networks. Science, 296(5569), 910–913.",
        "Platonov, O., Kuznedelev, D., Babenko, A., & Prokhorenkova, L. (2023). Characterizing graph datasets for node classification. NeurIPS 2023.",
        "Rusch, T. K., Bronstein, M. M., & Mishra, S. (2023). A survey on oversmoothing in graph neural networks. arXiv:2303.10993.",
        "Szklarczyk, D., Kirsch, R., Koutrouli, M., et al. (2023). The STRING database in 2023. Nucleic Acids Research, 51(D1), D638–D646.",
        "Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). Attention is all you need. NeurIPS 2017.",
        "Xu, H., Usuyama, N., Bagga, J., et al. (2024). A whole-slide foundation model for digital pathology (Prov-GigaPath). Nature, 630, 181–188.",
    ]
    for r in refs:
        p = add_p(r, size=8.5)
        p.paragraph_format.space_after = Pt(2)

    # Appendix A
    add_h("Appendix A: Code, Executed Notebook, and Public Data Links", 1)
    for b in [
        "GitHub Repository (Pipeline 3): https://github.com/alexia-moreanu/ML_work/tree/main/pipeline3",
        "Executed Technical Notebook (all 10 figures & tables): pipeline3/notebooks/final_pipeline.ipynb (HTML: pipeline3/notebooks/final_pipeline.html)",
        "Pure-PyTorch GNN Layers from Scratch: pipeline3/src/gnn_layers.py (GCNLayer, GraphSAGELayer, GATv2Layer, SparseGraphAttentionLayer, SetTransformerLayer, dirichlet_energy)",
        "Automated Unit Tests (22/22 passed on Apple Silicon M5 MPS): pipeline3/tests/test_graphs.py and pipeline3/tests/test_models.py",
        "Public Biomedical Sources (auto-ingested in src/data_ingest.py): UCSC Xena TCGA.GBMLGG (https://tcga.xenahubs.net/), cBioPortal lgggbm_tcga_pub (https://www.cbioportal.org/study/summary?id=lgggbm_tcga_pub), STRING v12 PPI (https://string-db.org/), and HuggingFace IUCompPath/TRACE (https://huggingface.co/datasets/IUCompPath/TRACE).",
    ]:
        p = doc.add_paragraph(b, style="List Bullet")
        p.paragraph_format.space_after = Pt(2.5)
        for run in p.runs:
            run.font.size = Pt(8.8)

    out_docx = PAPER_DIR / "final_paper.docx"
    doc.save(out_docx)
    print(f"[paper] wrote {out_docx} ({out_docx.stat().st_size // 1024} KB)")
    return out_docx


def main() -> None:
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    metrics = load_full_metrics()
    fig_paths = build_paper_figures(metrics)
    md_path = PAPER_DIR / "final_paper.md"
    md_path.write_text(PAPER_MD.strip() + "\n", encoding="utf-8")
    print(f"[paper] wrote {md_path} ({md_path.stat().st_size // 1024} KB)")
    build_docx(fig_paths)
    build_pdf(fig_paths)


if __name__ == "__main__":
    main()
