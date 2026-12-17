# ML_work

My work for **CS156: Finding Patterns in Data with Machine Learning** (Minerva University).

## First Pipeline: Can my Apple Watch tell me when to slow down?

[`pipeline1/`](pipeline1/) is a personal machine learning pipeline that turns Apple Watch data and a labelled calendar into a morning readiness score, a read on when my body was under load that movement can't explain, and a plan for the weekend.

- **Write-up and results:** [`pipeline1/notebooks/first_pipeline.ipynb`](pipeline1/notebooks/first_pipeline.ipynb)
- **Use it with your own watch data:** [`pipeline1/README.md`](pipeline1/README.md)

My own health data stays on my laptop and is not in this repository. The `pipeline1/demo_data/` folder is synthetic, so anyone can try the code without a watch.

## Second Pipeline: Does my camera roll know *where* I was, or *when* I was there?

[`pipeline2/`](pipeline2/) diagnoses confounder shortcuts across 3,831 personal photos from eight cities using a four-rung split ladder, a novel leakage gap metric ($L$), and a Bayesian MAP prior-anchored CLIP + SigLIP model.

- **Write-up and results:** [`pipeline2/notebooks/second_pipeline.ipynb`](pipeline2/notebooks/second_pipeline.ipynb)
- **Pipeline overview:** [`pipeline2/README.md`](pipeline2/README.md)

## Final Pipeline: Does graph topology actually help — or is message passing just fancy smoothing?

[`pipeline3/`](pipeline3/) tests Geometric Deep Learning (**GCN**, **ResGCN**, **GraphSAGE**, **GATv2**) on two real pan-glioma (**TCGA-LGG + TCGA-GBM**) graphs — a 150-gene highest-confidence STRING v12 biological pathway graph and an 869-patient H&E whole-slide similarity graph (TITAN + Prov-GigaPath) — benchmarked against CS156 baselines, Maslov–Sneppen rewired null controls ($\Gamma_{\text{topo}}$), spectral Dirichlet-energy oversmoothing diagnostics, and missing-genomics neighbor propagation.

- **Write-up and results:** [`pipeline3/notebooks/final_pipeline.ipynb`](pipeline3/notebooks/final_pipeline.ipynb)
- **Setup & overnight Apple Silicon M5 instructions:** [`pipeline3/README.md`](pipeline3/README.md)

