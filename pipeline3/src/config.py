"""Central configuration, paths, biological gene sets, and Apple Silicon M5 / CPU device selection."""

from __future__ import annotations

import os
import random
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch

# ------------------------------------------------------------------ Reproducibility --
SEED = 156  # CS156 course convention across pipeline1, pipeline2, and pipeline3
MULTI_SEEDS_FULL = [156, 157, 158]
MULTI_SEEDS_QUICK = [156]
N_FOLDS = 5

# ---------------------------------------------------------------------------- Paths --
ROOT = Path(__file__).resolve().parent.parent
DATA_PRIVATE = ROOT / "data_private"
RAW_DIR = DATA_PRIVATE / "raw"
PROC_DIR = DATA_PRIVATE / "processed"
CACHE_DIR = DATA_PRIVATE / "cache"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
NOTEBOOKS_DIR = ROOT / "notebooks"

for _d in (RAW_DIR, PROC_DIR, CACHE_DIR, RESULTS_DIR, FIGURES_DIR, NOTEBOOKS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# -------------------------------------------------------------------- Public Sources --
XENA_URLS = {
    "rna_seq": "https://tcga.xenahubs.net/download/TCGA.GBMLGG.sampleMap/HiSeqV2.gz",
    "cna": "https://tcga.xenahubs.net/download/TCGA.GBMLGG.sampleMap/Gistic2_CopyNumber_Gistic2_all_thresholded.by_genes.gz",
    "mut_lgg": "https://tcga.xenahubs.net/download/mc3_gene_level/LGG_mc3_gene_level.txt.gz",
    "mut_gbm": "https://tcga.xenahubs.net/download/mc3_gene_level/GBM_mc3_gene_level.txt.gz",
    "surv_lgg": "https://tcga.xenahubs.net/download/survival/LGG_survival.txt",
    "surv_gbm": "https://tcga.xenahubs.net/download/survival/GBM_survival.txt",
}

CBIOPORTAL_STUDY = "lgggbm_tcga_pub"
CBIOPORTAL_BASE = "https://www.cbioportal.org/api"

TRACE_URLS = {
    "LGG_titan": "https://huggingface.co/datasets/IUCompPath/TRACE/resolve/main/data/TCGA-LGG/titan/20x/part-00000.parquet",
    "GBM_titan": "https://huggingface.co/datasets/IUCompPath/TRACE/resolve/main/data/TCGA-GBM/titan/20x/part-00000.parquet",
    "LGG_gigapath": "https://huggingface.co/datasets/IUCompPath/TRACE/resolve/main/data/TCGA-LGG/gigapath_slide/20x/part-00000.parquet",
    "GBM_gigapath": "https://huggingface.co/datasets/IUCompPath/TRACE/resolve/main/data/TCGA-GBM/gigapath_slide/20x/part-00000.parquet",
}

# KEGG human pathways capturing glioma initiation, progression, hypoxia/angiogenesis, and immune evasion
KEGG_PATHWAYS = {
    "hsa05214": "Glioma",
    "hsa04115": "p53 signaling",
    "hsa04110": "Cell cycle",
    "hsa04066": "HIF-1 hypoxia & angiogenesis",
}

# Canonical WHO CNS5 glioma drivers + metabolic/epigenetic + immune-cold brain niche genes
CORE_GLIOMA_DRIVERS = [
    "IDH1", "IDH2", "ATRX", "CIC", "FUBP1", "TERT", "MGMT", "TP53", "PTEN",
    "EGFR", "PDGFRA", "PIK3CA", "PIK3R1", "NF1", "RB1", "CDKN2A", "CDKN2B",
    "CDK4", "CDK6", "MDM2", "MDM4", "BRAF", "NOTCH1", "H3F3A", "MET",
    "FGFR1", "FGFR3", "VEGFA", "KDR", "FLT1", "HIF1A", "EPAS1", "MTOR",
    "AKT1", "AKT2", "AKT3", "KRAS", "NRAS", "HRAS", "RAF1", "MAP2K1",
    "MAPK1", "MAPK3", "STAT3", "MYC", "MYCN", "SOX2", "OLIG2", "GFAP",
    "CD274", "PDCD1", "CTLA4", "CSF1R", "TREM2", "TGFB1", "IL10", "CCL2",
    "TET2", "DNMT3A", "EZH2", "MSH2", "MSH6", "MLH1", "PMS2", "BRCA1", "BRCA2",
]

STRING_API_URL = "https://string-db.org/api/tsv/network"
STRING_MIN_SCORE = 900  # Official STRING v12 "highest confidence" threshold (>= 0.900)
MAX_PATHWAY_GENES = 150  # Focused glioma signaling core (all WHO drivers + top STRING hubs)


def set_seed(seed: int = SEED) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch (CPU & MPS)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device(preference: str = "auto") -> torch.device:
    """Select compute device cleanly across macOS Apple Silicon (M5 MPS), CUDA, and CPU.

    All custom GNN layers in ``gnn_layers.py`` avoid unsupported sparse COO ops so they
    execute natively on Apple Silicon MPS as well as Linux/macOS CPU.
    """
    import platform
    pref = preference.lower()
    if pref == "cpu":
        dev = torch.device("cpu")
    elif pref == "mps":
        if torch.backends.mps.is_available():
            dev = torch.device("mps")
        else:
            raise RuntimeError("Requested --device mps, but PyTorch MPS is not available.")
    elif pref == "cuda":
        if torch.cuda.is_available():
            dev = torch.device("cuda")
        else:
            raise RuntimeError("Requested --device cuda, but CUDA is not available.")
    else:
        if torch.cuda.is_available():
            dev = torch.device("cuda")
        elif torch.backends.mps.is_available():
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")

    # On small-core Linux CPUs, capping OpenMP threads at 2 avoids 4x barrier contention on small matmuls
    if dev.type == "cpu" and platform.system() == "Linux" and (os.cpu_count() or 4) <= 4:
        torch.set_num_threads(2)
    return dev
