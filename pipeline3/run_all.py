"""Turnkey resumable runner for Pipeline 3 (local MacBook Air M5 overnight run or quick verification).

Usage:
    # Fast verification (~4-6 min on CPU / ~2 min on Mac Air M5):
    python run_all.py --mode quick --device auto

    # Full overnight multi-seed run (3 seeds x 5 folds x PFI + OS + full depth/k sweeps):
    python run_all.py --mode full --device auto

Every stage caches its outputs cleanly so the script is 100% resumable if interrupted.
Pass ``--force`` to recompute from scratch.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from config import get_device  # noqa: E402
from data_ingest import build_all_datasets  # noqa: E402
from diagnostics import run_all_diagnostics  # noqa: E402
from exp_pathway import run_pathway_experiments  # noqa: E402
from exp_patient import run_patient_graph_experiments  # noqa: E402
from make_figures import make_all_figures  # noqa: E402


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["quick", "full"], default="full",
                    help="'quick' = 1 seed (fast verify); 'full' = 3 seeds + PFI & OS + full 5-fold sweeps (overnight)")
    ap.add_argument("--device", choices=["auto", "mps", "cpu", "cuda"], default="auto",
                    help="Compute device ('auto' uses Apple Silicon MPS on M5 if available, else CPU)")
    ap.add_argument("--force", action="store_true", help="Recompute all stages ignoring cached JSONs")
    ap.add_argument("--skip-notebook", action="store_true", help="Skip notebook assembly & execution")
    args = ap.parse_args()

    t_start = time.time()
    dev = get_device(args.device)
    print("=" * 72)
    print(f"CS156 Pipeline 3 — Geometric Deep Learning on Glioma Graphs")
    print(f"Mode: {args.mode} | Device: {dev} | Force: {args.force}")
    print("=" * 72)

    print("\n[Stage 1/6] Ingesting TCGA-LGG + TCGA-GBM multi-omics, STRING v12 PPI, and TRACE slides...")
    build_all_datasets(force=False)

    print("\n[Stage 2/6] Running Experiment 1: Biological Pathway Graph GNNs vs. Baselines & Null Controls...")
    run_pathway_experiments(mode=args.mode, device_pref=args.device, force=args.force)

    print("\n[Stage 3/6] Running Experiment 2: Slide-Space Patient Similarity Graphs & Missing-Genomics Propagation...")
    run_patient_graph_experiments(mode=args.mode, device_pref=args.device, force=args.force)

    print("\n[Stage 4/6] Running Deep Geometric DL Diagnostics (Oversmoothing, Homophily k-Sweep, Bio Attention, Cox F3)...")
    run_all_diagnostics(mode=args.mode, device_pref=args.device, force=args.force)

    print("\n[Stage 5/6] Regenerating all 10 publication figures...")
    make_all_figures(mode=args.mode)

    if not args.skip_notebook:
        print("\n[Stage 6/6] Assembling and executing notebooks/final_pipeline.ipynb with all outputs intact...")
        subprocess.run([sys.executable, str(ROOT / "build_notebook.py"), "--mode", args.mode, "--execute"], check=True)

    mins = (time.time() - t_start) / 60.0
    print("\n" + "=" * 72)
    print(f"ALL STAGES COMPLETE in {mins:.1f} minutes! Outputs ready in results/, figures/, notebooks/.")
    print("=" * 72)


if __name__ == "__main__":
    main()
