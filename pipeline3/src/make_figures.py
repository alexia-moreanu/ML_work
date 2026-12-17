"""Regenerate all figures in ``figures/`` from cached Pipeline 3 experiment outputs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from config import CACHE_DIR, FIGURES_DIR, PROC_DIR, RESULTS_DIR
from figures import (
    fig01_pipeline_diagram,
    fig02_gnn_geometry_concept,
    fig03_pathway_benchmark,
    fig04_topological_gain,
    fig05_learning_curves,
    fig06_oversmoothing_dirichlet,
    fig07_patient_slide_graph,
    fig08_k_homophily_sweep,
    fig09_pathway_attention_bio,
    fig10_kaplan_meier_and_cox_f3,
)


def _pick_mode(preferred: str = "auto") -> str:
    if preferred != "auto":
        return preferred
    if (RESULTS_DIR / "exp1_pathway_full.json").exists():
        return "full"
    return "quick"


def make_all_figures(mode: str = "auto", out: Path = FIGURES_DIR) -> None:
    m = _pick_mode(mode)
    print(f"[figures] generating all 10 figures from mode='{m}' results -> {out}")
    ingest = json.loads((PROC_DIR / "ingest_summary.json").read_text())
    exp1 = json.loads((RESULTS_DIR / f"exp1_pathway_{m}.json").read_text())
    exp2 = json.loads((RESULTS_DIR / f"exp2_patient_{m}.json").read_text())
    diag = json.loads((RESULTS_DIR / f"diagnostics_{m}.json").read_text())
    oof1 = dict(np.load(CACHE_DIR / f"exp1_pathway_{m}_oof.npz"))
    oof2 = dict(np.load(CACHE_DIR / f"exp2_patient_{m}_oof.npz"))

    paths = [
        fig01_pipeline_diagram(ingest, out),
        fig02_gnn_geometry_concept(out),
        fig03_pathway_benchmark(exp1, out),
        fig04_topological_gain(exp1, exp2, out),
        fig05_learning_curves(exp1, out),
        fig06_oversmoothing_dirichlet(diag, out),
        fig07_patient_slide_graph(exp2, out),
        fig08_k_homophily_sweep(diag, exp2, out),
        fig09_pathway_attention_bio(diag, out),
        fig10_kaplan_meier_and_cox_f3(oof1, oof2, diag, out),
    ]
    for p in paths:
        print(f"  saved {p.name}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["auto", "quick", "full"], default="auto")
    args = ap.parse_args()
    make_all_figures(mode=args.mode)
