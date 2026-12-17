"""Graph operators, null graph controls, patient k-NN graph builders, and topology diagnostics.

Implements:
1. Symmetric normalized adjacency ``A_hat = D_tilde^{-1/2} (A + I) D_tilde^{-1/2}`` (Kipf & Welling)
   and symmetric normalized Laplacian ``L_sym = I - A_hat`` (for exact Dirichlet energy).
2. Row-normalized neighbor operator ``D^{-1} A`` (for GraphSAGE inductive aggregation).
3. Three rigorous null graph controls:
   - Degree-preserving Maslov-Sneppen rewired graph (same degree sequence, destroyed biology)
   - Erdős–Rényi random graph (same |V| and |E|)
   - Identity / no-edge graph (A = 0, collapses GNN to per-node MLP)
4. Strict anti-leakage slide-space patient k-NN graphs:
   - Inductive mode: test nodes connect ONLY to training nodes (zero test-test edges)
   - Transductive mode: symmetric k-NN across the unlabeled cohort (for direct contrast)
5. Structural graph diagnostics:
   - Edge homophily ``h_edge`` and class-imbalance adjusted homophily ``h_adj`` (Platonov et al., 2023)
   - Continuous Moran's I spatial autocorrelation for survival risk / time
"""

from __future__ import annotations

from typing import Dict, Tuple

import networkx as nx
import numpy as np


# --------------------------------------------------------------- Graph operators --
def normalize_adj_gcn(A: np.ndarray, add_self_loops: bool = True) -> np.ndarray:
    """Symmetric normalized adjacency: D_tilde^{-1/2} (A + I) D_tilde^{-1/2}."""
    A = np.asarray(A, dtype=np.float32)
    N = A.shape[0]
    A_tilde = A.copy()
    if add_self_loops:
        np.fill_diagonal(A_tilde, 0.0)
        A_tilde = A_tilde + np.eye(N, dtype=np.float32)
    deg = A_tilde.sum(axis=1)
    d_inv_sqrt = np.where(deg > 0, np.power(np.maximum(deg, 1e-12), -0.5), 0.0).astype(np.float32)
    return (d_inv_sqrt[:, None] * A_tilde) * d_inv_sqrt[None, :]


def normalize_adj_sage(A: np.ndarray) -> np.ndarray:
    """Row-normalized neighbor aggregation operator D^{-1} A (excludes self-loop; handled explicitly)."""
    A = np.asarray(A, dtype=np.float32).copy()
    np.fill_diagonal(A, 0.0)
    deg = A.sum(axis=1, keepdims=True)
    return np.where(deg > 0, A / np.maximum(deg, 1e-12), 0.0).astype(np.float32)


def normalized_laplacian(A: np.ndarray, add_self_loops: bool = True) -> np.ndarray:
    """Symmetric normalized graph Laplacian L_sym = I - D_tilde^{-1/2} A_tilde D_tilde^{-1/2}."""
    A_hat = normalize_adj_gcn(A, add_self_loops=add_self_loops)
    return (np.eye(A.shape[0], dtype=np.float32) - A_hat).astype(np.float32)


def add_self_loops_mask(A: np.ndarray) -> np.ndarray:
    """Binary (N, N) adjacency mask including self-loops, used for exact masked GATv2 softmax."""
    mask = (np.asarray(A, dtype=np.float32) > 0).astype(np.float32)
    np.fill_diagonal(mask, 1.0)
    return mask


# ----------------------------------------------------------- Null graph controls --
def degree_preserving_rewire(A: np.ndarray, seed: int = 156, nswap_factor: int = 12) -> np.ndarray:
    """Maslov-Sneppen degree-preserving double-edge swap null graph.

    Preserves the *exact* degree of every node while destroying biological pathway identity.
    """
    A_bin = (np.asarray(A) > 0).astype(np.float32)
    np.fill_diagonal(A_bin, 0.0)
    G = nx.from_numpy_array(A_bin)
    m = G.number_of_edges()
    if m >= 2:
        nswap = max(m * nswap_factor, 100)
        nx.double_edge_swap(G, nswap=nswap, max_tries=nswap * 20, seed=seed)
    A_out = nx.to_numpy_array(G, nodelist=range(A_bin.shape[0]), dtype=np.float32)
    np.fill_diagonal(A_out, 0.0)
    return A_out


def erdos_renyi_null(A: np.ndarray, seed: int = 156) -> np.ndarray:
    """Erdős–Rényi random simple undirected graph matching exact |V| and |E|."""
    A_bin = (np.asarray(A) > 0).astype(np.float32)
    np.fill_diagonal(A_bin, 0.0)
    N = A_bin.shape[0]
    m = int(A_bin.sum() // 2)
    G = nx.gnm_random_graph(N, m, seed=seed)
    A_out = nx.to_numpy_array(G, nodelist=range(N), dtype=np.float32)
    np.fill_diagonal(A_out, 0.0)
    return A_out


def no_edge_null(A: np.ndarray) -> np.ndarray:
    """Identity / zero-edge null graph (A = 0): GNN collapses to per-node MLP."""
    return np.zeros_like(A, dtype=np.float32)


def make_graph_variants(A_real: np.ndarray, seed: int = 156) -> Dict[str, np.ndarray]:
    """Return real graph plus all three null graph controls for causal topology verification."""
    return {
        "real": (np.asarray(A_real, dtype=np.float32) > 0).astype(np.float32),
        "rewired": degree_preserving_rewire(A_real, seed=seed),
        "random_er": erdos_renyi_null(A_real, seed=seed),
        "no_edge": no_edge_null(A_real),
    }


# ---------------------------------------------- Slide-space patient k-NN graphs --
def _l2_normalize(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(norms, 1e-12)


def build_patient_knn_inductive(
    X_all: np.ndarray,
    train_idx: np.ndarray,
    eval_idx: np.ndarray,
    k: int = 10,
    weighted: bool = True,
) -> np.ndarray:
    """Clinically honest *inductive* patient similarity graph with ZERO test-to-test leakage.

    - Training patients connect symmetrically via cosine k-NN strictly within ``train_idx``.
    - Each evaluation patient (validation or test) connects ONLY as a directed receiver from its
      top-k nearest *training* patients (never receiving messages from other test nodes, and never
      perturbing training-node neighborhoods or degree normalization!).
    Returns an (N, N) row-receiver adjacency matrix A where A[i, j] > 0 means node i receives from j.
    """
    N = X_all.shape[0]
    Xn = _l2_normalize(np.asarray(X_all, dtype=np.float32))
    train_idx = np.asarray(train_idx, dtype=int)
    eval_idx = np.asarray(eval_idx, dtype=int)

    A = np.zeros((N, N), dtype=np.float32)
    k_eff = min(k, len(train_idx) - 1)

    # 1. Symmetric k-NN strictly inside training nodes
    X_tr = Xn[train_idx]
    sim_tr = X_tr @ X_tr.T
    np.fill_diagonal(sim_tr, -np.inf)
    nn_tr = np.argpartition(-sim_tr, kth=k_eff - 1, axis=1)[:, :k_eff]
    for loc_i, nbrs in enumerate(nn_tr):
        u = train_idx[loc_i]
        for loc_j in nbrs:
            v = train_idx[loc_j]
            w = float(max(sim_tr[loc_i, loc_j], 1e-4)) if weighted else 1.0
            A[u, v] = max(A[u, v], w)
            A[v, u] = max(A[v, u], w)

    # 2. Directed train -> eval edges ONLY (zero eval -> train and zero eval <-> eval leakage!)
    if len(eval_idx) > 0:
        X_ev = Xn[eval_idx]
        sim_ev = X_ev @ X_tr.T  # (n_eval, n_train)
        k_ev = min(k, len(train_idx))
        nn_ev = np.argpartition(-sim_ev, kth=k_ev - 1, axis=1)[:, :k_ev]
        for loc_i, nbrs in enumerate(nn_ev):
            u = eval_idx[loc_i]
            for loc_j in nbrs:
                v = train_idx[loc_j]
                w = float(max(sim_ev[loc_i, loc_j], 1e-4)) if weighted else 1.0
                A[u, v] = w  # u (eval) aggregates from v (train); training node v is untouched!

    return A


def build_patient_knn_transductive(
    X_all: np.ndarray,
    k: int = 10,
    weighted: bool = True,
) -> np.ndarray:
    """Standard *transductive* symmetric cosine k-NN graph over all cohort nodes (unlabeled features)."""
    N = X_all.shape[0]
    Xn = _l2_normalize(np.asarray(X_all, dtype=np.float32))
    sim = Xn @ Xn.T
    np.fill_diagonal(sim, -np.inf)
    k_eff = min(k, N - 1)
    nn = np.argpartition(-sim, kth=k_eff - 1, axis=1)[:, :k_eff]
    A = np.zeros((N, N), dtype=np.float32)
    for i, nbrs in enumerate(nn):
        for j in nbrs:
            w = float(max(sim[i, j], 1e-4)) if weighted else 1.0
            A[i, j] = max(A[i, j], w)
            A[j, i] = max(A[j, i], w)
    return A


def normalize_directed_inductive_gcn(A: np.ndarray) -> np.ndarray:
    """Row-normalized (for directed eval nodes) / symmetric-normalized (for undirected train) operator.

    For undirected symmetric subgraphs, reduces to exact symmetric normalization; for directed
    train -> eval edges (where out-degree of eval nodes is 0), uses D_in^{-1} (A + I) so every
    node's incoming weights remain well-scaled with zero NaN/Inf.
    """
    A_tilde = np.asarray(A, dtype=np.float32).copy()
    np.fill_diagonal(A_tilde, 0.0)
    A_tilde = A_tilde + np.eye(A_tilde.shape[0], dtype=np.float32)
    if np.allclose(A_tilde, A_tilde.T, atol=1e-6):
        return normalize_adj_gcn(A, add_self_loops=True)
    deg_in = A_tilde.sum(axis=1, keepdims=True)
    return (A_tilde / np.maximum(deg_in, 1e-12)).astype(np.float32)


def rewire_patient_graph_inductive(
    A_inductive: np.ndarray,
    train_idx: np.ndarray,
    eval_idx: np.ndarray,
    seed: int = 156,
) -> np.ndarray:
    """Inductive-safe null control for patient graphs:
    - Degree-preserving rewire inside ``train_idx``
    - Random training neighbors (preserving in-degree k) for each node in ``eval_idx``
    """
    rng = np.random.default_rng(seed)
    N = A_inductive.shape[0]
    train_idx = np.asarray(train_idx, dtype=int)
    eval_idx = np.asarray(eval_idx, dtype=int)
    A_null = np.zeros((N, N), dtype=np.float32)

    # Rewire training subgraph preserving degrees
    A_tr = A_inductive[np.ix_(train_idx, train_idx)]
    A_tr_rw = degree_preserving_rewire(A_tr, seed=seed)
    A_null[np.ix_(train_idx, train_idx)] = A_tr_rw

    # Randomize each eval node's k incoming training neighbors (same in-degree, zero morphology signal)
    for u in eval_idx:
        k_u = int((A_inductive[u, train_idx] > 0).sum())
        if k_u > 0:
            chosen = rng.choice(train_idx, size=min(k_u, len(train_idx)), replace=False)
            A_null[u, chosen] = 1.0
    return A_null


# ----------------------------------------------------------- Topology diagnostics --
def edge_homophily(A: np.ndarray, labels: np.ndarray) -> Tuple[float, float]:
    """Compute standard edge homophily h_edge and class-imbalance adjusted homophily h_adj.

    Adjusted homophily (Platonov et al., NeurIPS 2023):
        h_adj = (h_edge - sum_c p_c^2) / (1 - sum_c p_c^2)
    where p_c is the degree-weighted fraction of class c. h_adj = 0 for random edges,
    h_adj > 0 for homophilic neighborhoods, h_adj < 0 for heterophilic neighborhoods.
    """
    valid = ~np.isnan(labels)
    idx = np.where(valid)[0]
    A_sub = (np.asarray(A)[np.ix_(idx, idx)] > 0).astype(np.float64)
    np.fill_diagonal(A_sub, 0.0)
    y = labels[idx].astype(int)

    src, dst = np.where(A_sub > 0)
    if len(src) == 0:
        return float("nan"), float("nan")

    h_edge = float(np.mean(y[src] == y[dst]))
    deg = A_sub.sum(axis=1)
    total_deg = deg.sum()
    classes = np.unique(y)
    p_bar = np.array([deg[y == c].sum() / total_deg for c in classes])
    baseline = float(np.sum(p_bar ** 2))
    h_adj = (h_edge - baseline) / (1.0 - baseline) if baseline < 1.0 else 0.0
    return h_edge, h_adj


def morans_i(A: np.ndarray, values: np.ndarray) -> float:
    """Compute Moran's I spatial autocorrelation for a continuous target (e.g., log survival time)."""
    valid = ~np.isnan(values)
    idx = np.where(valid)[0]
    W = np.asarray(A, dtype=np.float64)[np.ix_(idx, idx)].copy()
    np.fill_diagonal(W, 0.0)
    z = values[idx].astype(np.float64)
    z = z - z.mean()
    denom = float(np.sum(z ** 2))
    W_sum = float(W.sum())
    if denom <= 1e-12 or W_sum <= 1e-12:
        return 0.0
    num = float(z @ W @ z)
    return float((len(z) / W_sum) * (num / denom))
