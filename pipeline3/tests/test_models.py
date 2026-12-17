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


def test_xgboost_subprocess_isolation_cox_and_binary():
    """Verify isolated XGBoost worker runs cleanly after torch is imported (macOS ARM64 SIGSEGV guard)."""
    from baselines import _run_xgb_subprocess, fit_predict_xgboost_cox

    rng = np.random.default_rng(156)
    X_tr = rng.normal(size=(60, 12)).astype(np.float32)
    X_te = rng.normal(size=(15, 12)).astype(np.float32)
    t_tr = rng.uniform(30, 1200, size=60).astype(np.float32)
    e_tr = (rng.random(60) < 0.65).astype(np.float32)
    strata_tr = e_tr.astype(np.int64)
    y_tr = (X_tr[:, 0] > 0).astype(np.int64)

    pred_cox = fit_predict_xgboost_cox(X_tr, t_tr, e_tr, X_te, strata_tr, seed=156, use_subprocess=True)
    assert pred_cox.shape == (15,) and np.all(np.isfinite(pred_cox))

    pred_bin = _run_xgb_subprocess("binary", {"X_tr": X_tr, "y_tr": y_tr, "X_te": X_te, "seed": np.int64(156)})
    assert pred_bin.shape == (15,) and np.all((pred_bin >= 0.0) & (pred_bin <= 1.0))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple Silicon MPS not available")
def test_mps_gnn_and_cox_smoke():
    """Verify PathwayGNN, PatientGraphGNN, and Breslow cox_ph_loss run cleanly on Apple Silicon MPS."""
    from survival import cox_ph_loss

    dev = torch.device("mps")
    A_hat, A_mean, L_sym, dst, src, mask = _graph_ops(20)
    A_hat, A_mean, L_sym = A_hat.to(dev), A_mean.to(dev), L_sym.to(dev)
    dst, src = dst.to(dev), src.to(dev)
    attn_bias = torch.where(torch.tensor(mask > 0, dtype=torch.bool, device=dev), 0.0, float("-inf")).view(1, 1, 20, 20)

    pw = PathwayGNN("gatv2", in_channels=3, hidden_dim=16, num_layers=2, num_heads=2, num_nodes=20).to(dev)
    X_pw = torch.randn(8, 20, 3, device=dev)
    t = torch.tensor([100.0, 200.0, 200.0, 50.0, 400.0, 300.0, 150.0, 80.0], device=dev)
    e = torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0], device=dev)
    out, _, _, _ = pw(X_pw, A_hat, A_mean, dst, src, L_sym=L_sym, attn_bias=attn_bias, return_diagnostics=True)
    loss = cox_ph_loss(out, t, e)
    loss.backward()
    assert torch.isfinite(loss)

    pat = PatientGraphGNN("gatv2", in_dim=16, hidden_dim=16, num_layers=2, num_heads=2).to(dev)
    X_pat = torch.randn(20, 16, device=dev)
    out2, _, _ = pat(X_pat, A_hat, A_mean, dst, src, L_sym=L_sym, return_diagnostics=True)
    t2 = torch.arange(1, 21, dtype=torch.float32, device=dev) * 10.0
    e2 = (torch.arange(20, device=dev) % 2 == 0).float()
    loss2 = cox_ph_loss(out2, t2, e2)
    loss2.backward()
    assert torch.isfinite(loss2)
