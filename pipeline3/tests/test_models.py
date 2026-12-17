"""Unit tests for pure-PyTorch GNN layers (GCN, ResGCN, GraphSAGE, GATv2, Set Transformer)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from build_graphs import add_self_loops_mask, normalize_adj_gcn, normalize_adj_sage, normalized_laplacian
from gnn_layers import GATv2Layer, PathwayGNN, PatientGraphGNN, SparseGraphAttentionLayer


def _graph_ops(n: int = 20):
    rng = np.random.default_rng(156)
    M = (rng.random((n, n)) < 0.25).astype(np.float32)
    A = np.triu(M, 1)
    A = A + A.T
    mask = add_self_loops_mask(A)
    dst, src = np.where(mask > 0)
    return (
        torch.tensor(normalize_adj_gcn(A)),
        torch.tensor(normalize_adj_sage(A)),
        torch.tensor(normalized_laplacian(A)),
        torch.tensor(dst, dtype=torch.long),
        torch.tensor(src, dtype=torch.long),
        mask,
    )


@pytest.mark.parametrize("arch", ["gcn", "resgcn", "sage", "gatv2", "set_transformer", "node_mlp"])
def test_pathway_gnn_forward_backward(arch):
    A_hat, A_mean, L_sym, dst, src, _ = _graph_ops(20)
    model = PathwayGNN(arch=arch, in_channels=3, hidden_dim=16, num_layers=2, num_heads=4, num_nodes=20)
    X = torch.randn(6, 20, 3)
    out, energies, attn, node_w = model(X, A_hat, A_mean, dst, src, L_sym=L_sym, return_diagnostics=True)
    assert out.shape == (6,)
    assert len(energies) == 3  # input + 2 layers
    assert node_w is not None and torch.allclose(node_w.sum(dim=-1), torch.ones(6), atol=1e-5)
    loss = out.pow(2).mean()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0 and all(torch.isfinite(g).all() for g in grads)


@pytest.mark.parametrize("arch", ["gcn", "resgcn", "sage", "gatv2", "mlp"])
def test_patient_gnn_forward_backward(arch):
    A_hat, A_mean, L_sym, dst, src, _ = _graph_ops(24)
    model = PatientGraphGNN(arch=arch, in_dim=32, hidden_dim=16, num_layers=2, num_heads=4)
    X = torch.randn(24, 32)
    out, energies, attn = model(X, A_hat, A_mean, dst, src, L_sym=L_sym, return_diagnostics=True)
    assert out.shape == (24,)
    assert len(energies) == 3
    loss = out.pow(2).mean()
    loss.backward()


def test_gatv2_attention_row_stochastic_and_respects_graph_mask():
    A_hat, A_mean, L_sym, dst, src, mask = _graph_ops(18)
    layer = GATv2Layer(12, 16, num_heads=4, attn_dropout=0.0)
    layer.eval()
    H = torch.randn(4, 18, 12)
    out, attn = layer(H, dst, src, return_attn=True)
    assert out.shape == (4, 18, 16)
    assert attn is not None and attn.shape == (4, 18, 18)
    # Row-stochastic (each node's incoming attention sums to 1)
    assert torch.allclose(attn.sum(dim=-1), torch.ones(4, 18), atol=1e-5)
    # Zero attention on non-edges
    non_edges = torch.tensor(mask == 0)
    assert attn[:, non_edges].max().item() < 1e-6


def test_sparse_graph_attention_mask_compliance():
    _, _, _, _, _, mask = _graph_ops(18)
    mask_t = torch.tensor(mask > 0, dtype=torch.bool)
    attn_bias = torch.where(mask_t, 0.0, float("-inf")).view(1, 1, 18, 18)
    layer = SparseGraphAttentionLayer(16, num_heads=4, attn_dropout=0.0)
    layer.eval()
    H = torch.randn(3, 18, 16)
    out, attn = layer(H, attn_bias, return_attn=True)
    assert out.shape == (3, 18, 16)
    assert attn is not None and attn.shape == (3, 18, 18)
    assert torch.allclose(attn.sum(dim=-1), torch.ones(3, 18), atol=1e-5)
    non_edges = torch.tensor(mask == 0)
    assert attn[:, non_edges].max().item() < 1e-6
