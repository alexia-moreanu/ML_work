"""Unit tests for graph operators, Maslov-Sneppen rewiring, inductive anti-leakage, and Cox loss."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from build_graphs import (
    build_patient_knn_inductive,
    degree_preserving_rewire,
    edge_homophily,
    erdos_renyi_null,
    morans_i,
    normalize_adj_gcn,
    normalized_laplacian,
    rewire_patient_graph_inductive,
)
from exp_pathway import normalize_fold_omics
from gnn_layers import dirichlet_energy
from survival import cox_ph_loss, cox_ph_loss_unsorted_buggy, gap_recovered, topological_gain_ratio


def _make_sample_graph(n: int = 30, seed: int = 156) -> np.ndarray:
    rng = np.random.default_rng(seed)
    M = (rng.random((n, n)) < 0.2).astype(np.float32)
    A = np.triu(M, k=1)
    return A + A.T


def test_degree_preserving_rewire_exact_degrees():
    A = _make_sample_graph(40)
    A_rw = degree_preserving_rewire(A, seed=156)
    assert np.allclose(A_rw, A_rw.T), "Rewired graph must remain symmetric"
    assert np.allclose(np.diag(A_rw), 0.0), "Rewired graph must have no self-loops"
    assert np.array_equal(A.sum(axis=1), A_rw.sum(axis=1)), "Exact node degree sequence must be preserved"
    assert not np.array_equal(A, A_rw), "Edges must actually be rewired"


def test_erdos_renyi_matches_edge_count():
    A = _make_sample_graph(35)
    A_er = erdos_renyi_null(A, seed=156)
    assert A_er.shape == A.shape
    assert np.isclose(A_er.sum(), A.sum()), "ER null must match exact undirected edge count"


def test_inductive_patient_graph_zero_test_leakage():
    rng = np.random.default_rng(156)
    X = rng.normal(size=(50, 16)).astype(np.float32)
    train_idx = np.arange(0, 38)
    eval_idx = np.arange(38, 50)
    A = build_patient_knn_inductive(X, train_idx, eval_idx, k=5)

    # Zero eval -> eval edges (no test-to-test leakage)
    assert A[np.ix_(eval_idx, eval_idx)].sum() == 0.0
    # Zero eval -> train edges (test nodes must never alter training node aggregations)
    assert A[np.ix_(train_idx, eval_idx)].sum() == 0.0
    # Every eval node receives from exactly k=5 training neighbors
    in_deg_eval = (A[np.ix_(eval_idx, train_idx)] > 0).sum(axis=1)
    assert np.all(in_deg_eval == 5)

    # Rewired inductive null preserves zero leakage and in-degree k
    A_rw = rewire_patient_graph_inductive(A, train_idx, eval_idx, seed=156)
    assert A_rw[np.ix_(eval_idx, eval_idx)].sum() == 0.0
    assert A_rw[np.ix_(train_idx, eval_idx)].sum() == 0.0
    assert np.all((A_rw[np.ix_(eval_idx, train_idx)] > 0).sum(axis=1) == 5)


def test_dirichlet_energy_zero_on_stationary_oversmoothed_vector():
    A = _make_sample_graph(25)
    A_tilde = A + np.eye(25, dtype=np.float32)
    deg = A_tilde.sum(axis=1)
    # Stationary eigenvector of A_hat = D_tilde^{-1/2} A_tilde D_tilde^{-1/2} is D_tilde^{1/2} 1
    h_stat = torch.tensor(np.sqrt(deg)[:, None], dtype=torch.float32)
    L_sym = torch.tensor(normalized_laplacian(A, add_self_loops=True), dtype=torch.float32)
    e_stat = dirichlet_energy(h_stat, L_sym)
    assert e_stat < 1e-5, f"Dirichlet energy at oversmoothed fixed point must be ~0, got {e_stat}"

    # Random orthogonal signal has strictly positive Dirichlet energy
    rng = np.random.default_rng(156)
    h_rand = torch.tensor(rng.normal(size=(25, 8)), dtype=torch.float32)
    e_rand = dirichlet_energy(h_rand, L_sym)
    assert e_rand > 0.2

    # Repeated GCN smoothing strictly decreases Dirichlet energy
    A_hat = torch.tensor(normalize_adj_gcn(A), dtype=torch.float32)
    h_smooth = A_hat @ A_hat @ A_hat @ h_rand
    assert dirichlet_energy(h_smooth, L_sym) < e_rand


def test_cox_loss_permutation_invariant_unlike_unsorted_f3_bug():
    rng = np.random.default_rng(156)
    risk = torch.tensor(rng.normal(size=40), dtype=torch.float32)
    # Include deliberate tied survival times to verify exact Breslow tie handling!
    time_np = rng.uniform(10, 1000, size=40)
    time_np[1] = time_np[0]
    time_np[2] = time_np[0]
    time_np[10] = time_np[9]
    time = torch.tensor(time_np, dtype=torch.float32)
    event = torch.tensor((rng.random(40) < 0.6).astype(np.float32))
    event[0] = 1.0
    event[1] = 1.0

    # Textbook O(N^2) Breslow reference
    at_risk = time.unsqueeze(0) >= time.unsqueeze(1)
    r_mat = risk.unsqueeze(0).expand_as(at_risk)
    lrs_ref = torch.logsumexp(torch.where(at_risk, r_mat, torch.full_like(r_mat, -1e9)), dim=1)
    ref_loss = (-((risk - lrs_ref) * event).sum() / event.sum() + 1e-4 * risk.pow(2).mean()).item()

    perm = torch.tensor(rng.permutation(40), dtype=torch.long)
    loss_exact_1 = cox_ph_loss(risk, time, event).item()
    loss_exact_2 = cox_ph_loss(risk[perm], time[perm], event[perm]).item()
    assert abs(loss_exact_1 - ref_loss) < 1e-5, f"O(N log N) Breslow mismatch vs textbook: {loss_exact_1} vs {ref_loss}"
    assert abs(loss_exact_1 - loss_exact_2) < 1e-5, "Exact Breslow Cox loss must be batch-order invariant"

    # Unsorted CATfusion F3 buggy Cox loss changes dramatically when shuffled!
    loss_bug_1 = cox_ph_loss_unsorted_buggy(risk, time, event).item()
    loss_bug_2 = cox_ph_loss_unsorted_buggy(risk[perm], time[perm], event[perm]).item()
    assert abs(loss_bug_1 - loss_bug_2) > 1e-2, "Unsorted tril CoxLoss2 is expected to depend on shuffle order"


def test_homophily_and_morans_i_and_novel_metrics():
    # Two disconnected pure cliques -> h_edge = 1.0, h_adj = 1.0, Moran's I > 0.8
    A = np.zeros((20, 20), dtype=np.float32)
    A[:10, :10] = 1.0
    A[10:, 10:] = 1.0
    np.fill_diagonal(A, 0.0)
    y = np.array([0] * 10 + [1] * 10, dtype=float)
    h_e, h_a = edge_homophily(A, y)
    assert abs(h_e - 1.0) < 1e-6 and abs(h_a - 1.0) < 1e-6
    assert morans_i(A, y) > 0.9

    # Topological Gain Ratio Gamma_topo identities (including sign-safe double-negative case!)
    assert abs(topological_gain_ratio(0.80, 0.70, 0.70) - 1.0) < 1e-6  # 100% genuine topology
    assert abs(topological_gain_ratio(0.80, 0.80, 0.70) - 0.0) < 1e-6  # pure smoothing illusion
    assert topological_gain_ratio(0.75, 0.80, 0.70) < 0.0              # real edges hurt vs rewiring
    assert topological_gain_ratio(0.746, 0.755, 0.763) < 0.0           # double-negative stays negative!
    assert abs(gap_recovered(0.75, 0.70, 0.80) - 0.5) < 1e-6


def test_idh_target_leakage_mask():
    X_tr = np.ones((10, 4, 3), dtype=np.float32)
    X_te = np.ones((5, 4, 3), dtype=np.float32)
    genes = np.array(["EGFR", "IDH1", "IDH2", "TP53"])
    Xtr_n, Xte_n = normalize_fold_omics(X_tr, X_te, genes=genes, mask_idh=True)
    assert np.all(Xtr_n[:, 1, :] == 0.0) and np.all(Xtr_n[:, 2, :] == 0.0)
    assert np.all(Xte_n[:, 1, :] == 0.0) and np.all(Xte_n[:, 2, :] == 0.0)
    assert np.all(Xtr_n[:, 0, 2] == 1.0)
