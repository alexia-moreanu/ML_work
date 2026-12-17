# Does Graph Topology Actually Help — or Is Message Passing Just Fancy Smoothing?

**CS156 Final Pipeline (`pipeline3/`) · Alexia Moreanu · December 2026**

Testing Geometric Deep Learning (**GCN**, **ResGCN**, **GraphSAGE**, **GATv2**) on two real pan-glioma (**TCGA-LGG + TCGA-GBM**) graphs — a **150-gene highest-confidence STRING v12 Biological Pathway Graph** (score ≥ 0.90) and an **869-patient H&E Slide-Space Similarity Graph** (TITAN + Prov-GigaPath) — against six CS156 baselines and three causal null-graph controls (**Maslov–Sneppen degree-preserving rewiring**, **Erdős–Rényi random**, and **identity/no-edge**).

---

## Why This Project Exists (CS156 + Capstone Bridge)

Across CS156, this repository has followed one investigative thread:
- **Pipeline 1 (`pipeline1/`):** *When is a cross-validation split lying?* (temporal leakage in Apple Watch windows)
- **Pipeline 2 (`pipeline2/`):** *When is a model taking a shortcut?* (4-rung split ladder + leakage gap $L$ + MAP prior anchoring)
- **Pipeline 3 (`pipeline3/`):** *When you replace a table or complete-graph Transformer with a Graph Neural Network, do the real edges actually carry signal — or is message passing just implicit smoothing?*

Directly aids my **Glioma Capstone** in three concrete ways:
1. **Brings back TCGA-GBM** (excluded by CATfusion because miRNA-seq is absent), evaluating **Pan-Glioma**, **Within-LGG**, and **Within-GBM** C-indices separately to guard against Simpson's paradox.
2. **Replaces arbitrary 1,024-gene TabAE slicing** with a real **KEGG + STRING v12 biological protein–protein interaction (PPI) graph** carrying 3 multi-omic channels per gene (`mRNA`, `GISTIC2 CNA`, `MC3 somatic mutation`).
3. **Attacks the missing-genomics clinical bottleneck** via an **inductive H&E Slide-Space Patient Similarity Graph** (`TITAN` + `Prov-GigaPath`), testing whether **Sequenced-Neighbor Genomic Propagation** transfers molecular prognostic signal onto 100%-unsequenced slide-only test patients.

---

## Setup & Overnight Run on Apple Silicon (MacBook Air M5, 2026)

Every GNN layer in [`src/gnn_layers.py`](src/gnn_layers.py) is written in **pure, vectorized PyTorch** with zero `torch-geometric` / `torch-scatter` / `torch-sparse` C++ wheel dependencies, so installation on macOS Apple Silicon (M5) is clean and native MPS acceleration works out of the box.

### 1. Create the virtual environment & install packages

```bash
cd ML_work/pipeline3
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Verify PyTorch sees Apple Silicon MPS (optional — CPU also works cleanly):

```bash
python -c "import torch; print('PyTorch:', torch.__version__, '| MPS available:', torch.backends.mps.is_available())"
```

### 2. Run unit tests (verifies graph invariants, zero test leakage, Cox loss & GNN layers)

```bash
pytest -q tests
```

### 3. Run overnight (full multi-seed, PFI + OS, full depth/k sweeps, figures & executed notebook)

Use macOS `caffeinate -dimsu` so your MacBook Air M5 stays awake while closed/plugged in, and tee logs so you can inspect progress in the morning:

```bash
caffeinate -dimsu python run_all.py --mode full --device auto 2>&1 | tee run_overnight.log
```

> **Tip on `--device`:** `--device auto` automatically selects Apple Silicon `mps` on your M5 (or `cpu` if unavailable). If you want bitwise-identical CPU determinism or notice any thermal throttling overnight, pass `--device cpu` — on an M5, the full multi-seed run still completes comfortably overnight (~20–45 min on MPS, ~45–90 min on M5 CPU). Every stage caches its outputs into `results/` and `data_private/cache/`, so re-running the exact same command resumes seamlessly without losing completed work.

### Quick verification mode (~3–6 min)

```bash
python run_all.py --mode quick --device auto
```

---

## Repository Structure

| Path | Role |
|:--|:--|
| `run_all.py` | Master resumable runner (`--mode quick\|full`, `--device auto\|mps\|cpu`) |
| `src/config.py` | Seeds (`random_state=156`), KEGG pathways, WHO glioma drivers, M5 MPS/CPU device helper |
| `src/data_ingest.py` | Downloads & caches UCSC Xena (`HiSeqV2`, `GISTIC2 CNA`, `MC3` mutations, `TCGA-CDR` survival), cBioPortal `lgggbm_tcga_pub` WHO CNS5 labels, KEGG+STRING v12 PPI, and HuggingFace `IUCompPath/TRACE` (`TITAN` + `Prov-GigaPath` 20x slides) |
| `src/build_graphs.py` | $\hat{A}$ (GCN), $D^{-1}A$ (GraphSAGE), $\tilde{L}_{\text{sym}}$, Maslov–Sneppen rewired / ER / no-edge nulls, strict inductive vs. transductive patient $k$-NN graphs, adjusted homophily $h_{\text{adj}}$, and Moran's $I$ |
| `src/survival.py` | Exact time-sorted Breslow Cox loss (contrasted with CATfusion F3 bug), within-cohort C-index, paired bootstrap CIs, novel Topological Gain Ratio $\Gamma_{\text{topo}}$, and Gap Recovered |
| `src/gnn_layers.py` | Pure-PyTorch MPS-safe `GCNLayer`, `GraphSAGELayer`, `GATv2Layer` + `SparseGraphAttentionLayer` (with extractable attention), `SetTransformerLayer`, `PathwayGNN`, `PatientGraphGNN`, and exact spectral `dirichlet_energy` |
| `src/baselines.py` | CS156 baselines: PCA + L2 Cox/LogReg, RBF Kernel Cox / SVM, XGBoost Cox/LogReg, Tabular/Slide MLP, $k$-NN Label/Risk Propagation |
| `src/exp_pathway.py` | Experiment 1: Graph-level GNNs on the 150-gene STRING v12 PPI pathway graph + causal null controls + masked-IDH molecular prediction |
| `src/exp_patient.py` | Experiment 2: Node-level slide-space patient similarity graphs (inductive vs. transductive) + Sequenced-Neighbor Missing-Genomics Propagation |
| `src/diagnostics.py` | Oversmoothing depth sweep ($L=1\dots 8$, Dirichlet energy), $k$-NN homophily/Moran's $I$ sweep, GATv2 biological driver attention audit, Cox F3 ablation |
| `src/figures.py`, `src/make_figures.py` | Regenerates all 10 publication figures in `figures/` |
| `build_notebook.py` | Assembles and executes `notebooks/final_pipeline.ipynb` with all tables, equations, and figures intact |
| `tests/test_graphs.py`, `tests/test_models.py` | 20 unit tests checking degree-preserving rewiring, inductive zero-leakage, Dirichlet energy fixed point, Cox invariance, sign-safe $\Gamma_{\text{topo}}$, and GNN gradients |

---

## Data Hygiene & Privacy

All downloaded TCGA omics, slide embeddings, and caches are stored under `data_private/` (git-ignored). Only source code, unit tests, compact summary JSONs in `results/`, generated figures in `figures/`, and the executed report notebook in `notebooks/` are committed.
