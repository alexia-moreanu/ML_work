# Do Graph Connections Actually Help — or Is Message Passing Just Fancy Averaging?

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
