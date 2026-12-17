"""Publication-grade figures for Pipeline 3 (CVD-safe palette matching pipeline2).

Every figure is saved cleanly to ``figures/`` and regenerated deterministically from
cached experiment JSON + OOF arrays via ``src/make_figures.py``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

from config import FIGURES_DIR, PROC_DIR

# CVD-safe palette matching pipeline2/src/figures.py
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6c5ce7"
RED, GRAY = "#d63031", "#8c8c8c"
INK, MUTED, GRID = "#191919", "#5c5c5c", "#e6e6e6"

ARCH_COLORS = {
    "gcn": BLUE,
    "resgcn": AQUA,
    "sage": ORANGE,
    "gatv2": VIOLET,
    "set_transformer": GRAY,
}
ARCH_LABELS = {
    "gcn": "Vanilla GCN",
    "resgcn": "ResGCN (+Skip)",
    "sage": "GraphSAGE",
    "gatv2": "GATv2 (Dynamic Attn)",
    "set_transformer": "Set Transformer (K_N)",
}

plt.rcParams.update({
    "figure.dpi": 140,
    "savefig.dpi": 140,
    "savefig.bbox": "tight",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "lines.linewidth": 2.0,
})


def _save(fig, out: Path, name: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    fig.savefig(path)
    plt.close(fig)
    return path


# ------------------------------------------------ Fig 1: Pipeline Diagram --
def fig01_pipeline_diagram(ingest_summary: Dict, out: Path = FIGURES_DIR) -> Path:
    pw = ingest_summary["pathway_cohort"]
    sl = ingest_summary["patient_slide_cohort"]

    left_boxes = [
        ("Public Multi-Source Biomedical Data", f"TCGA-LGG + TCGA-GBM (brings back GBM!)\nUCSC Xena + cBioPortal WHO CNS5 + TRACE"),
        ("Strict Patient-Level Hygiene", f"12-char barcode align · primary -01 tumors\n{sl['total_raw_slides_aggregated']:,} slides -> {sl['n_patients']} patients (zero slide leak)"),
        ("Graph 1: Glioma Biological PPI Graph", f"KEGG pathways + STRING v12 (score >= 0.90)\n{pw['n_genes']} genes · {pw['n_edges']:,} PPI edges · 3 omics channels"),
        ("Graph 2: Slide-Space Patient Graph", f"TITAN + Prov-GigaPath (20x, L2-norm)\nStrict inductive k-NN (zero test-test edges)"),
        ("Fold-Safe Zero-Leakage Splits", "5-fold Stratified CV (seed=156) · train-only\nz-score/PCA · IDH1/2 masked for IDH task"),
    ]
    right_boxes = [
        ("CS156 In-Class Baselines", "PCA+L2 Cox · RBF Kernel/SVM · XGBoost\nTabular MLP · Complete-Graph Set Transformer"),
        ("Beyond-CS156 Pure-PyTorch GNNs", "GCN · ResGCN · GraphSAGE · GATv2\nExact time-sorted Breslow Cox + balanced BCE"),
        ("Causal Topology Null Controls", "Maslov-Sneppen degree-preserving rewired\nErdos-Renyi random · Identity (no-edge) -> Gamma_topo"),
        ("Capstone Missing-Genomics Bridge", "Sequenced-neighbor genomic propagation\n100% genomics withheld at test -> Gap Recovered"),
        ("Mechanistic GNN Diagnostics", "Oversmoothing E(H^L) vs depth L=1..8 · k-sweep\nhomophily & Moran's I · GATv2 driver attention"),
    ]

    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    ax.set_xlim(0, 18)
    ax.set_ylim(0.5, 11.6)
    ax.axis("off")
    ax.grid(False)

    def draw_stack(items, x0, fill, edge_c, header):
        ax.text(x0 + 4.0, 11.15, header, ha="center", fontsize=10, fontweight="bold", color=INK)
        for i, (title, sub) in enumerate(items):
            y = 9.1 - i * 1.95
            ax.add_patch(FancyBboxPatch(
                (x0, y), 8.0, 1.45, boxstyle="round,pad=0.08", fc=fill, ec=edge_c, lw=0.9
            ))
            ax.text(x0 + 4.0, y + 1.03, title, ha="center", va="center", fontsize=8.6, fontweight="bold")
            ax.text(x0 + 4.0, y + 0.44, sub, ha="center", va="center", fontsize=7.3, color=MUTED)
            if i < len(items) - 1:
                ax.add_patch(FancyArrowPatch(
                    (x0 + 4.0, y), (x0 + 4.0, y - 0.50),
                    arrowstyle="-|>", mutation_scale=10, color=MUTED, lw=1.0
                ))

    draw_stack(left_boxes, 0.3, "#eef4fd", BLUE, "Stage 1 — Data & Graph Engineering")
    draw_stack(right_boxes, 9.7, "#eefaf6", AQUA, "Stage 2 — Geometric DL, Controls & Diagnostics")
    return _save(fig, out, "fig01_pipeline_diagram.png")


# -------------------------------- Fig 2: Pedagogical Geometry Concept Diagram --
def fig02_gnn_geometry_concept(out: Path = FIGURES_DIR) -> Path:
    """Visual bridge from CS156 Session 17 (CNN grids) & Session 23 (Transformers) to GNNs."""
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.3))

    # Panel A: Regular 2D Grid (CNN, Session 17)
    ax = axes[0]
    ax.set_title("CS156 Session 17: CNN\nRegular 2D Grid (Fixed 4-Neighbors)", fontsize=9, fontweight="bold")
    pts = [(x, y) for x in range(3) for y in range(3)]
    for x, y in pts:
        if x + 1 < 3:
            ax.plot([x, x + 1], [y, y], color="#b5c9e8", lw=1.5, zorder=1)
        if y + 1 < 3:
            ax.plot([x, x], [y, y + 1], color="#b5c9e8", lw=1.5, zorder=1)
    for x, y in pts:
        c = BLUE if (x, y) == (1, 1) else ("#74b9ff" if abs(x - 1) + abs(y - 1) == 1 else "#dce8f8")
        ax.add_patch(Circle((x, y), 0.18, fc=c, ec=INK, lw=0.9, zorder=3))
    ax.text(1.0, -0.58, "Shared filter weights across\nidentical spatial offsets", ha="center", fontsize=7.6, color=MUTED)
    ax.set_xlim(-0.6, 2.6); ax.set_ylim(-0.9, 2.5); ax.axis("off"); ax.grid(False)

    # Panel B: Complete Graph (Transformer, Session 23)
    ax = axes[1]
    ax.set_title("CS156 Session 23: Transformer\nComplete Graph K_N (All-to-All)", fontsize=9, fontweight="bold")
    ang = np.linspace(0, 2 * np.pi, 7, endpoint=False)
    coords = np.stack([np.cos(ang), np.sin(ang)], axis=1)
    for i in range(7):
        for j in range(i + 1, 7):
            ax.plot([coords[i, 0], coords[j, 0]], [coords[i, 1], coords[j, 1]], color="#f7c8ae", lw=0.9, alpha=0.8, zorder=1)
    for i, (x, y) in enumerate(coords):
        ax.add_patch(Circle((x, y), 0.16, fc=ORANGE if i == 0 else "#fde1d2", ec=INK, lw=0.9, zorder=3))
    ax.text(0.0, -1.48, "O(N^2) dense attention;\nignores biological/clinical sparsity", ha="center", fontsize=7.6, color=MUTED)
    ax.set_xlim(-1.4, 1.4); ax.set_ylim(-1.75, 1.35); ax.axis("off"); ax.grid(False)

    # Panel C: Sparse Biological / Patient Graph (Pipeline 3: GNN / GATv2)
    ax = axes[2]
    ax.set_title("Pipeline 3: GNN / GATv2\nSparse Non-Euclidean Topology", fontsize=9, fontweight="bold")
    nodes = [
        ("EGFR", -0.8, 0.7, VIOLET), ("PIK3CA", 0.1, 0.85, "#c9c2f8"),
        ("PTEN", 0.9, 0.45, "#c9c2f8"), ("TP53", -0.7, -0.4, AQUA),
        ("IDH1", 0.2, -0.1, VIOLET), ("ATRX", 0.95, -0.55, "#b2ece0"),
        ("VEGFA", -0.05, -0.9, "#b2ece0"),
    ]
    edges = [(0, 1, 2.8), (1, 2, 2.2), (0, 4, 1.4), (3, 4, 2.6), (4, 5, 2.5), (3, 6, 1.3), (2, 4, 1.1)]
    for i, j, lw in edges:
        ax.plot([nodes[i][1], nodes[j][1]], [nodes[i][2], nodes[j][2]], color=VIOLET, lw=lw, alpha=0.75, zorder=1)
    for name, x, y, col in nodes:
        ax.add_patch(Circle((x, y), 0.21, fc=col, ec=INK, lw=0.9, zorder=3))
        ax.text(x, y, name, ha="center", va="center", fontsize=6.4, fontweight="bold",
                color="white" if col in (VIOLET, AQUA) else INK, zorder=4)
    ax.text(0.05, -1.48, "Message passing restricted to real edges;\nedge widths = learned GATv2 attention", ha="center", fontsize=7.6, color=MUTED)
    ax.set_xlim(-1.35, 1.4); ax.set_ylim(-1.75, 1.35); ax.axis("off"); ax.grid(False)

    fig.tight_layout()
    return _save(fig, out, "fig02_gnn_geometry_concept.png")


# ----------------------------------------- Fig 3: Experiment 1 Benchmark --
def fig03_pathway_benchmark(exp1: Dict, out: Path = FIGURES_DIR) -> Path:
    models = exp1["survival"]["PFI"]["models"]
    order = [
        "PCA + L2 Cox (CS156)",
        "RBF Kernel Cox (CS156)",
        "XGBoost Cox (CS156)",
        "Tabular MLP (CS156)",
        "Set Transformer (Complete Graph)",
        "ResGCN (Global Pool — Naive Readout)",
        "GCN (Real STRING PPI)",
        "ResGCN (Real STRING PPI)",
        "GraphSAGE (Real STRING PPI)",
        "GATv2 (Real STRING PPI)",
        "ResGCN (Rewired Degree-Preserving Null)",
        "GATv2 (Rewired Degree-Preserving Null)",
        "ResGCN (Identity No-Edge Null)",
    ]
    order = [m for m in order if m in models]

    y_pos = np.arange(len(order))
    c_pan = [models[m]["c_pan"] for m in order]
    ci_lo = [models[m]["c_pan"] - models[m]["c_pan_ci_lo"] for m in order]
    ci_hi = [models[m]["c_pan_ci_hi"] - models[m]["c_pan"] for m in order]
    c_lgg = [models[m]["c_lgg"] for m in order]
    c_gbm = [models[m]["c_gbm"] for m in order]

    def _bar_col(name):
        if "Null" in name:
            return GRAY
        if "Naive Readout" in name:
            return RED
        if "Real STRING" in name:
            return VIOLET
        if "Set Transformer" in name:
            return ORANGE
        return BLUE

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.3), sharey=True, gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Left: Pan-Glioma C-index with 95% bootstrap CI
    ax = axes[0]
    cols = [_bar_col(m) for m in order]
    ax.barh(y_pos, c_pan, color=cols, alpha=0.88, height=0.68)
    ax.errorbar(c_pan, y_pos, xerr=[ci_lo, ci_hi], fmt="none", ecolor=INK, elinewidth=1.0, capsize=2.5)
    for y, v, hi in zip(y_pos, c_pan, ci_hi):
        ax.text(v + hi + 0.006, y, f"{v:.3f}", va="center", fontsize=7.6, color=INK)
    ax.axvline(0.5, ls="--", color=MUTED, lw=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(order, fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlim(0.48, max(v + h for v, h in zip(c_pan, ci_hi)) + 0.06)
    ax.set_xlabel("Out-of-Fold Harrell C-index (PFI, 95% Bootstrap CI)")
    ax.set_title("Pan-Glioma (LGG + GBM Combined, N=" + str(exp1["n_patients"]) + ")", fontweight="bold")

    # Right: Within-LGG vs Within-GBM (Anti-Simpson's Paradox breakdown!)
    ax = axes[1]
    ax.scatter(c_lgg, y_pos - 0.14, color=AQUA, s=46, label="Within TCGA-LGG", zorder=4)
    ax.scatter(c_gbm, y_pos + 0.14, color=ORANGE, marker="D", s=38, label="Within TCGA-GBM", zorder=4)
    for y, vl, vg in zip(y_pos, c_lgg, c_gbm):
        ax.plot([vg, vl], [y + 0.14, y - 0.14], color="#cccccc", lw=0.9, zorder=2)
    ax.axvline(0.5, ls="--", color=MUTED, lw=0.9, label="Chance (0.50)")
    ax.set_xlim(0.40, max(max(c_lgg), max(c_gbm)) + 0.06)
    ax.set_xlabel("Within-Cohort C-index (Simpson's Paradox Audit)")
    ax.set_title("Within-Grade Ranking: LGG vs. GBM", fontweight="bold")
    ax.legend(loc="lower left", fontsize=8)

    fig.suptitle("Experiment 1 — Glioma Biological Pathway Graph (STRING v12) vs. CS156 Baselines & Null Controls",
                 fontsize=10.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    return _save(fig, out, "fig03_pathway_benchmark.png")


# -------------------------------- Fig 4: Causal Null Control & Gamma_topo --
def fig04_topological_gain(exp1: Dict, exp2: Dict, out: Path = FIGURES_DIR) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3))

    m1 = exp1["survival"]["PFI"]["models"]
    g1 = exp1["survival"]["PFI"]["gamma_topo"]
    fams = [f for f in ["GCN", "ResGCN", "GATv2", "GraphSAGE"] if f in g1]
    x = np.arange(len(fams))
    w = 0.25

    # Panel A: Pathway Graph — Pan-Glioma (reveals the global-grade smoothing illusion)
    ax = axes[0]
    v_real = [m1[f"{f} (Real STRING PPI)"]["c_pan"] for f in fams]
    v_rw = [m1[f"{f} (Rewired Degree-Preserving Null)"]["c_pan"] for f in fams]
    v_ne = [m1[f"{f} (Identity No-Edge Null)"]["c_pan"] for f in fams]
    ax.bar(x - w, v_real, w, color=VIOLET, label="Real STRING PPI")
    ax.bar(x, v_rw, w, color=ORANGE, label="Rewired Null (same deg)")
    ax.bar(x + w, v_ne, w, color=GRAY, label="Identity Null (E = ∅)")
    for i, f in enumerate(fams):
        delta = v_real[i] - v_rw[i]
        ax.text(i, max(v_real[i], v_rw[i], v_ne[i]) + 0.004, f"Δ={delta:+.3f}",
                ha="center", va="bottom", fontsize=7.4, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(["GCN", "ResGCN", "GATv2", "SAGE"], fontsize=8.2)
    ax.set_ylim(max(0.5, min(v_real + v_rw + v_ne) - 0.035), max(v_real + v_rw + v_ne) + 0.035)
    ax.set_ylabel("Pan-Glioma PFI C-index")
    ax.set_title("Pathway Graph (Pan-Glioma PFI)\nReal vs. Null Topology", fontweight="bold", fontsize=9.2)
    ax.legend(fontsize=7.6, loc="upper center", bbox_to_anchor=(1.12, -0.15), ncol=3)

    # Panel B: Pathway Graph — Within-GBM (or OS Within-GBM if available; fully data-driven!)
    ax = axes[1]
    use_os = "OS" in exp1["survival"]
    m1_b = exp1["survival"]["OS"]["models"] if use_os else m1
    ep_lbl = "OS" if use_os else "PFI"
    g_real = [m1_b[f"{f} (Real STRING PPI)"]["c_gbm"] for f in fams]
    g_rw = [m1_b[f"{f} (Rewired Degree-Preserving Null)"]["c_gbm"] for f in fams]
    g_ne = [m1_b[f"{f} (Identity No-Edge Null)"]["c_gbm"] for f in fams]
    ax.bar(x - w, g_real, w, color=VIOLET, label="Real STRING PPI")
    ax.bar(x, g_rw, w, color=ORANGE, label="Rewired Null (same deg)")
    ax.bar(x + w, g_ne, w, color=GRAY, label="Identity Null (E = ∅)")
    for i, f in enumerate(fams):
        delta = g_real[i] - g_rw[i]
        ax.text(i, max(g_real[i], g_rw[i], g_ne[i]) + 0.005, f"Δ={delta:+.3f}",
                ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=AQUA if delta > 0 else RED)
    ax.axhline(0.5, ls="--", color=MUTED, lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(["GCN", "ResGCN", "GATv2", "SAGE"], fontsize=8.2)
    ax.set_ylim(min(g_real + g_rw + g_ne) - 0.03, max(g_real + g_rw + g_ne) + 0.045)
    ax.set_ylabel(f"Within-GBM {ep_lbl} C-index")
    ax.set_title(f"Pathway Graph (Within-GBM {ep_lbl})\nReal vs. Null Topology", fontweight="bold", fontsize=9.2)

    # Panel C: Slide-Space Patient Graph (Forced-Aggregation GCN Collapse vs GATv2 Fallback & Missing-Omics)
    ax = axes[2]
    m2 = exp2["slide_only_pfi"]["models"]
    tasks = [
        ("Slide PFI\nGCN",
         m2["Patient GCN (Inductive)"]["c_pan"],
         m2["Patient GCN (Rewired Null)"]["c_pan"],
         m2["Slide MLP (CS156, No Graph)"]["c_pan"]),
        ("Slide PFI\nGATv2",
         m2["Patient GATv2 (Inductive)"]["c_pan"],
         m2["Patient GATv2 (Rewired Null)"]["c_pan"],
         m2["Slide MLP (CS156, No Graph)"]["c_pan"]),
        ("Missing-Omics\nPan (GATv2)",
         exp2["missing_genomics_propagation"]["models"]["Seq-Neighbor Propagated GATv2 (Inductive)"]["c_pan"],
         exp2["missing_genomics_propagation"]["models"]["Seq-Neighbor Propagated GATv2 (Rewired Null)"]["c_pan"],
         exp2["missing_genomics_propagation"]["models"]["Slide-Only MLP (0% Omics)"]["c_pan"]),
    ]
    x2 = np.arange(len(tasks))
    ax.bar(x2 - w, [t[1] for t in tasks], w, color=AQUA, label="Real Slide k-NN")
    ax.bar(x2, [t[2] for t in tasks], w, color=ORANGE, label="Rewired Null")
    ax.bar(x2 + w, [t[3] for t in tasks], w, color=GRAY, label="No-Graph MLP")
    for i, (_, vr, vrw, vng) in enumerate(tasks):
        ax.text(i, max(vr, vrw, vng) + 0.010, f"Δ={vr - vrw:+.3f}", ha="center", va="bottom",
                fontsize=7.5, fontweight="bold" if (vr - vrw) > 0.005 else "normal",
                color=AQUA if (vr - vrw) > 0.005 else INK)
    ax.axhline(0.5, ls="--", color=MUTED, lw=0.8)
    ax.set_xticks(x2); ax.set_xticklabels([t[0] for t in tasks], fontsize=8.0)
    all_v2 = [v for t in tasks for v in t[1:]]
    ax.set_ylim(min(0.46, min(all_v2) - 0.04), max(all_v2) + 0.075)
    ax.set_ylabel("Out-of-Fold PFI C-index")
    ax.set_title("Slide Patient Graph: Forced GCN Collapse\nvs. GATv2 Fallback & Missing-Omics", fontweight="bold", fontsize=9.2)
    ax.legend(fontsize=7.4, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)

    fig.suptitle("Causal Topology Audit — Separating Real Edge Signal from Generic Smoothing", fontweight="bold", y=1.01)
    fig.subplots_adjust(wspace=0.28, bottom=0.20, top=0.84)
    return _save(fig, out, "fig04_topological_gain.png")


# ----------------------------------------- Fig 5: Learning Curves --
def fig05_learning_curves(exp1: Dict, out: Path = FIGURES_DIR) -> Path:
    lcs = exp1.get("learning_curves", {})
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))
    palette = {
        "GCN (Real STRING PPI)": BLUE,
        "ResGCN (Real STRING PPI)": AQUA,
        "GraphSAGE (Real STRING PPI)": ORANGE,
        "GATv2 (Real STRING PPI)": VIOLET,
        "Set Transformer (Complete Graph)": GRAY,
    }
    for name, hist in lcs.items():
        if not hist:
            continue
        df = pd.DataFrame(hist)
        col = palette.get(name, INK)
        short = name.replace(" (Real STRING PPI)", "").replace(" (Complete Graph)", " (K_N)")
        axes[0].plot(df["epoch"], df["train_loss"], ls="--", color=col, alpha=0.55, lw=1.3)
        axes[0].plot(df["epoch"], df["val_loss"], color=col, lw=2.0, label=short)
        axes[1].plot(df["epoch"], df["val_metric"], color=col, lw=2.0, label=short)

    axes[0].set_title("Cox Partial Log-Likelihood (Solid = Val, Dashed = Train)", fontweight="bold")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Exact Breslow Cox Loss")
    axes[0].legend(fontsize=7.6)

    axes[1].set_title("Inner-Validation C-index Trajectory (5-Fold Mean)", fontweight="bold")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Inner-Val C-index")
    axes[1].legend(fontsize=7.6, loc="lower right")

    fig.suptitle("Model Learning Dynamics on the Glioma Pathway Graph (Zero Test-Fold Peeking)", fontweight="bold", y=1.01)
    fig.tight_layout()
    return _save(fig, out, "fig05_learning_curves.png")


# -------------------------------- Fig 6: Oversmoothing & Dirichlet Energy --
def fig06_oversmoothing_dirichlet(diag: Dict, out: Path = FIGURES_DIR) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.4), sharex=True)
    for col_idx, (key, title_prefix) in enumerate([
        ("pathway", "Biological Pathway Graph (STRING PPI)"),
        ("patient", "Slide-Space Patient Similarity Graph"),
    ]):
        df = pd.DataFrame(diag["oversmoothing"][key])
        ax_e = axes[0, col_idx]
        ax_c = axes[1, col_idx]
        for arch in ["gcn", "resgcn", "sage", "gatv2"]:
            sub = df[df["arch"] == arch].sort_values("depth")
            if sub.empty:
                continue
            c = ARCH_COLORS[arch]
            lbl = ARCH_LABELS[arch]
            ax_e.plot(sub["depth"], sub["dirichlet_energy"], marker="o", color=c, label=lbl)
            ax_c.plot(sub["depth"], sub["c_index_mean"], marker="o", color=c, label=lbl)
            ax_c.fill_between(
                sub["depth"],
                sub["c_index_mean"] - sub["c_index_sd"],
                sub["c_index_mean"] + sub["c_index_sd"],
                color=c, alpha=0.12,
            )
        ax_e.set_title(f"{title_prefix}\nNormalized Dirichlet Energy E(H^(L))", fontweight="bold")
        ax_e.set_ylabel("Dirichlet Energy E(H^(L))")
        ax_e.set_yscale("log")
        if col_idx == 0:
            ax_e.legend(fontsize=7.6, loc="lower left")

        ax_c.set_title("Held-Out PFI C-index vs. Message-Passing Depth L", fontweight="bold")
        ax_c.set_xlabel("Number of GNN Layers (L)")
        ax_c.set_ylabel("Held-Out PFI C-index")
        ax_c.set_xticks(sorted(df["depth"].unique()))

    fig.suptitle("Oversmoothing Physics — Vanilla GCN Energy Collapse vs. Residual & GraphSAGE Preservation",
                 fontsize=10.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    return _save(fig, out, "fig06_oversmoothing_dirichlet.png")


# ----------------------- Fig 7: Patient Slide Graph & Missing Genomics --
def fig07_patient_slide_graph(exp2: Dict, out: Path = FIGURES_DIR) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.9))

    # Left: Slide-Only PFI (N=869)
    m_pfi = exp2["slide_only_pfi"]["models"]
    order_a = [
        "PCA + L2 Cox (CS156)",
        "RBF Kernel Cox (CS156)",
        "XGBoost Cox (CS156)",
        "Slide MLP (CS156, No Graph)",
        "k-NN Risk Propagation (Non-Parametric)",
        "Patient GCN (Inductive)",
        "Patient ResGCN (Inductive)",
        "Patient GraphSAGE (Inductive)",
        "Patient GATv2 (Inductive)",
        "Patient GATv2 (Transductive)",
        "Patient GATv2 (Rewired Null)",
        "Patient GCN (Rewired Null)",
    ]
    order_a = [k for k in order_a if k in m_pfi]
    yp = np.arange(len(order_a))
    vals = [m_pfi[k]["c_pan"] for k in order_a]
    vals_lgg = [m_pfi[k]["c_lgg"] for k in order_a]
    cols = [RED if "GCN (Rewired" in k else (GRAY if "Null" in k else (ORANGE if "Transductive" in k else (AQUA if "Patient" in k else BLUE))) for k in order_a]
    ax = axes[0]
    ax.barh(yp, vals, color=cols, alpha=0.86, height=0.68, label="Pan-Glioma")
    ax.scatter(vals_lgg, yp, color="#ffffff", edgecolor=INK, s=34, zorder=5, label="Within-LGG")
    for y, v in zip(yp, vals):
        ax.text(v + 0.005, y, f"{v:.3f}", va="center", fontsize=7.4)
    ax.axvline(0.5, ls="--", color=MUTED, lw=0.8)
    ax.set_yticks(yp); ax.set_yticklabels(order_a, fontsize=7.7); ax.invert_yaxis()
    ax.set_xlim(0.45, max(vals) + 0.065)
    ax.set_xlabel("Out-of-Fold PFI C-index (Slide-Only, N=869)")
    ax.set_title("Exp 2A — Slide-Only Patient Graph (Inductive vs. Transductive)", fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=7.8)

    # Right: Missing-Genomics Sequenced-Neighbor Propagation (N=571)
    m_mm = exp2["missing_genomics_propagation"]["models"]
    oracle_k = "Oracle Multimodal (Slide + True Omics)"
    rest_b = sorted([k for k in m_mm if k != oracle_k], key=lambda k: m_mm[k]["c_pan"], reverse=True)
    order_b = ([oracle_k] if oracle_k in m_mm else []) + rest_b
    best_gnn_mm = max(
        [k for k in m_mm if m_mm[k].get("category") == "Missing-Genomics GNN"],
        key=lambda k: m_mm[k]["c_pan"],
        default="",
    )
    yb = np.arange(len(order_b))
    v_pan = [m_mm[k]["c_pan"] for k in order_b]
    v_lgg = [m_mm[k]["c_lgg"] for k in order_b]
    cols_b = [
        INK if "Oracle" in k else (
            GRAY if "Null" in k else (
                BLUE if "MLP" in k else (AQUA if k == best_gnn_mm else VIOLET)
            )
        )
        for k in order_b
    ]
    ax = axes[1]
    ax.barh(yb, v_pan, color=cols_b, alpha=0.88, height=0.62, label="Pan-Glioma")
    ax.scatter(v_lgg, yb, color="#ffffff", edgecolor=INK, s=36, zorder=5, label="Within-LGG")
    for y, vp in zip(yb, v_pan):
        ax.text(vp + 0.004, y, f"{vp:.3f}", va="center", fontsize=7.5)
    ax.set_yticks(yb); ax.set_yticklabels([s.replace("Seq-Neighbor Propagated ", "Seq-Nbr ") for s in order_b], fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlim(min(min(v_pan), min(v_lgg)) - 0.04, max(v_pan) + 0.045)
    ax.set_xlabel("Out-of-Fold PFI C-index (100% Test Genomics Withheld)")
    ax.set_title("Exp 2B — Missing-Genomics Propagation (Capstone Bridge)", fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=7.8)

    fig.suptitle("Experiment 2 — Slide-Space Patient Similarity Graphs Across TCGA-LGG + TCGA-GBM", fontweight="bold", y=1.01)
    fig.tight_layout()
    return _save(fig, out, "fig07_patient_slide_graph.png")


# -------------------------- Fig 8: k-Sweep Homophily & Representation Ablation --
def fig08_k_homophily_sweep(diag: Dict, exp2: Dict, out: Path = FIGURES_DIR) -> Path:
    df_k = pd.DataFrame(diag["k_sweep"])
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.9))

    # Left: Homophily & Moran's I + GNN C-index vs k
    ax = axes[0]
    ax.plot(df_k["k"], df_k["idh_homophily_adj"], marker="o", color=VIOLET, label="IDH Adjusted Homophily h_adj")
    ax.plot(df_k["k"], df_k["cohort_homophily_adj"], marker="s", color=AQUA, label="Cohort (LGG/GBM) h_adj")
    ax.plot(df_k["k"], df_k["log_pfi_morans_i"], marker="^", color=ORANGE, label="log(PFI) Moran's I")
    ax.set_xlabel("Number of Slide-Space Neighbors (k)")
    ax.set_ylabel("Graph Homophily / Spatial Autocorrelation")
    ax.set_title("Slide-Space Neighborhood Signal vs. k", fontweight="bold")
    ax.legend(fontsize=7.6, loc="center right")

    ax2 = axes[1]
    ax2.plot(df_k["k"], df_k["gatv2_c_index"], marker="o", color=VIOLET, label="Inductive GATv2 (PFI C-index)")
    ax2.plot(df_k["k"], df_k["gcn_c_index"], marker="s", color=BLUE, label="Inductive GCN (PFI C-index)")
    ax2.set_xlabel("Number of Slide-Space Neighbors (k)")
    ax2.set_ylabel("Held-Out Pan-Glioma PFI C-index")
    ax2.set_title("Patient-Graph Performance vs. Neighborhood Size k", fontweight="bold")
    ax2.legend(fontsize=7.8, loc="lower left")

    fig.suptitle("How Neighborhood Density k Controls Homophily vs. Oversmoothing on H&E Slide Graphs",
                 fontweight="bold", y=1.01)
    fig.tight_layout()
    return _save(fig, out, "fig08_k_homophily_sweep.png")


# ----------------------------- Fig 9: Biological Pathway GATv2 Attention --
def fig09_pathway_attention_bio(diag: Dict, out: Path = FIGURES_DIR) -> Path:
    audit = diag.get("pathway_attention_audit", {})
    if "top_20_edges" not in audit:
        return out / "fig09_pathway_attention_bio.png"

    top_e = audit["top_20_edges"][:15]
    top_g = audit["top_20_genes"][:15]

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8))

    # Left: Top-15 attended STRING PPI edges
    ax = axes[0]
    labels_e = [f"{r['gene_a']} – {r['gene_b']}" for r in top_e]
    vals_e = [r["attention"] for r in top_e]
    cols_e = [VIOLET if r["both_drivers"] else (AQUA if r["any_driver"] else GRAY) for r in top_e]
    yp = np.arange(len(labels_e))
    ax.barh(yp, vals_e, color=cols_e, height=0.68)
    ax.set_yticks(yp); ax.set_yticklabels(labels_e, fontsize=8); ax.invert_yaxis()
    ax.set_xlabel("Mean GATv2 Edge Attention Weight")
    n_drv_e = sum(1 for r in top_e if r["any_driver"])
    ax.set_title(f"Top-15 Attended STRING PPI Edges\n({n_drv_e}/15 Involve Canonical WHO Drivers)", fontweight="bold")
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(fc=VIOLET, label="Both WHO Drivers"),
        Patch(fc=AQUA, label="One WHO Driver"),
        Patch(fc=GRAY, label="Pathway Background"),
    ], fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)

    # Right: Top-15 readout-gated genes
    ax = axes[1]
    labels_g = [r["gene"] for r in top_g]
    vals_g = [r["weight"] for r in top_g]
    cols_g = [ORANGE if r["is_driver"] else BLUE for r in top_g]
    yg = np.arange(len(labels_g))
    ax.barh(yg, vals_g, color=cols_g, height=0.68)
    ax.set_yticks(yg); ax.set_yticklabels(labels_g, fontsize=8); ax.invert_yaxis()
    ax.set_xlabel("Mean Attention-Readout Node Importance")
    n_drv_g = sum(1 for r in top_g if r["is_driver"])
    ax.set_title(f"Top-15 Prognostic Readout Genes\n(#1 = {labels_g[0]}, {n_drv_g}/15 WHO Drivers)", fontweight="bold")
    ax.legend(handles=[
        Patch(fc=ORANGE, label="WHO CNS5 Glioma Driver"),
        Patch(fc=BLUE, label="KEGG Pathway Gene"),
    ], fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)

    fig.suptitle("Biological Interpretability — What Edges & Genes Does GATv2 Actually Attend To?",
                 fontweight="bold", y=1.01)
    fig.tight_layout()
    return _save(fig, out, "fig09_pathway_attention_bio.png")


# ---------------------- Fig 10: Kaplan-Meier Curves + Cox F3 Bug Ablation --
def fig10_kaplan_meier_and_cox_f3(
    oof_exp1: Dict[str, np.ndarray],
    oof_exp2: Dict[str, np.ndarray],
    diag: Dict,
    out: Path = FIGURES_DIR,
) -> Path:
    clin_pw = pd.read_csv(PROC_DIR / "pathway_clinical.csv")
    clin_sl = pd.read_csv(PROC_DIR / "patient_slide_clinical.csv")

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.8))

    # Panel 1: Pan-Glioma Pathway GATv2 KM (PFI)
    def _plot_km(ax, risk, time_d, event, title):
        med = np.nanmedian(risk)
        hi = risk >= med
        kmf = KaplanMeierFitter()
        kmf.fit(time_d[~hi] / 365.25, event[~hi], label=f"Low Risk (n={(~hi).sum()})")
        kmf.plot_survival_function(ax=ax, ci_show=True, color=AQUA)
        kmf.fit(time_d[hi] / 365.25, event[hi], label=f"High Risk (n={hi.sum()})")
        kmf.plot_survival_function(ax=ax, ci_show=True, color=ORANGE)
        from lifelines.statistics import logrank_test
        p = logrank_test(time_d[hi], time_d[~hi], event[hi], event[~hi]).p_value
        ax.set_title(f"{title}\nLog-rank p = {p:.2e}", fontweight="bold", fontsize=9)
        ax.set_xlabel("Progression-Free Time (Years)")
        ax.set_ylabel("Progression-Free Survival")
        ax.set_ylim(-0.02, 1.05)
        ax.legend(fontsize=7.5, loc="upper right")

    r_pw = oof_exp1["surv_PFI__gatv2_real"]
    _plot_km(axes[0], r_pw, clin_pw["PFI.time"].to_numpy(), clin_pw["PFI"].to_numpy(),
             "Pathway GATv2 (Pan-Glioma)")

    # Panel 2: Within-LGG Slide-Only Patient GATv2 KM (zero genomics!)
    r_sl = oof_exp2["pat_pfi__gatv2_inductive"]
    lgg_m = (clin_sl["cohort"] == "TCGA-LGG").to_numpy()
    _plot_km(axes[1], r_sl[lgg_m], clin_sl.loc[lgg_m, "PFI.time"].to_numpy(), clin_sl.loc[lgg_m, "PFI"].to_numpy(),
             "Slide-Only Patient GATv2 (Within LGG)")

    # Panel 3: Exact Breslow Cox vs Unsorted CoxLoss2 (CATfusion Finding F3)
    ax = axes[2]
    f3 = diag["cox_f3_ablation"]
    cats = ["Pan-Glioma", "Within-LGG", "Within-GBM"]
    exact_v = [f3["exact_breslow_cox"]["c_pan"], f3["exact_breslow_cox"]["c_lgg"], f3["exact_breslow_cox"]["c_gbm"]]
    buggy_v = [f3["unsorted_coxloss2_buggy"]["c_pan"], f3["unsorted_coxloss2_buggy"]["c_lgg"], f3["unsorted_coxloss2_buggy"]["c_gbm"]]
    x = np.arange(len(cats))
    w = 0.32
    ax.bar(x - w / 2, exact_v, w, color=BLUE, label="Exact Breslow Cox")
    ax.bar(x + w / 2, buggy_v, w, color=RED, label="Unsorted CoxLoss2 (F3 Bug)")
    for i, (ve, vb) in enumerate(zip(exact_v, buggy_v)):
        ax.text(i - w / 2, ve + 0.008, f"{ve:.3f}", ha="center", fontsize=7.3)
        ax.text(i + w / 2, vb + 0.008, f"{vb:.3f}", ha="center", fontsize=7.3)
    ax.axhline(0.5, ls="--", color=MUTED, lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=8)
    ax.set_ylim(0.45, max(exact_v + buggy_v) + 0.08)
    ax.set_ylabel("Out-of-Fold PFI C-index")
    ax.set_title("Capstone F3 Bridge: Exact vs.\nUnsorted Risk-Set Cox Loss", fontweight="bold", fontsize=9)
    ax.legend(fontsize=7.3, loc="upper right")

    fig.tight_layout()
    return _save(fig, out, "fig10_kaplan_meier_and_cox_f3.png")
