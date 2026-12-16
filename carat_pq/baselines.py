"""Competing cross-model & quantized vector database migration baselines."""

from __future__ import annotations

import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .faiss_pq_index import CompressedPQSnapshot, build_faiss_ivfpq_snapshot


def fit_rectangular_procrustes_q2l(z0_cal: np.ndarray, z1_cal: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rectangular Orthogonal Procrustes (Maystre et al., ICLR 2026) mapping q^{(1)} -> R^{d0}."""
    z0 = np.asarray(z0_cal, dtype=np.float64)
    z1 = np.asarray(z1_cal, dtype=np.float64)
    m0 = z0.mean(axis=0)
    m1 = z1.mean(axis=0)
    C_01 = (z0 - m0).T @ (z1 - m1)  # (d0, d1)
    U, _, Vt = np.linalg.svd(C_01, full_matrices=False)
    Q_01 = (U @ Vt).astype(np.float32)  # (d0, d1), rows orthonormal when d1 >= d0
    return Q_01, m1.astype(np.float32), m0.astype(np.float32)


def apply_procrustes_q2l(q1: np.ndarray, params: Tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    Q_01, m1, m0 = params
    q_mapped = (q1.astype(np.float32) - m1[None, :]) @ Q_01.T + m0[None, :]
    norms = np.linalg.norm(q_mapped, axis=1, keepdims=True)
    return (q_mapped / np.maximum(norms, 1e-8)).astype(np.float32)


def fit_ridge_linear_q2l(z0_cal: np.ndarray, z1_cal: np.ndarray, ridge: float = 1e-2) -> Tuple[np.ndarray, np.ndarray]:
    r"""Optimal MMSE Ridge Linear Query-to-Legacy projection q^{(1)} -> \hat{q}^{(0)} \in S^{d0-1}."""
    z0 = np.asarray(z0_cal, dtype=np.float64)
    z1 = np.asarray(z1_cal, dtype=np.float64)
    m0 = z0.mean(axis=0)
    m1 = z1.mean(axis=0)
    Z0c = z0 - m0
    Z1c = z1 - m1
    n, d1 = Z1c.shape
    Sigma_11 = (Z1c.T @ Z1c) / max(n, 1)
    tr = float(np.trace(Sigma_11)) / max(d1, 1)
    A_T = np.linalg.solve(Sigma_11 + (ridge * max(tr, 1e-6)) * np.eye(d1), (Z1c.T @ Z0c) / max(n, 1))  # (d1, d0)
    b = m0 - m1 @ A_T
    return A_T.astype(np.float32), b.astype(np.float32)


def apply_linear_map(x: np.ndarray, params: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    A_T, b = params
    out = x.astype(np.float32) @ A_T + b[None, :]
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return (out / np.maximum(norms, 1e-8)).astype(np.float32)


class _CrossDimMLP(nn.Module):
    """2-layer LayerNorm + SiLU + Dropout + linear residual adapter (Vejendla, EMNLP 2025 extended to d_in != d_out)."""

    def __init__(self, d_in: int, d_out: int, hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.base_proj = nn.Linear(d_in, d_out)
        self.net = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, d_out),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.base_proj(x) + self.net(x), p=2, dim=-1, eps=1e-8)


def fit_drift_adapter_mlp(
    z_src_cal: np.ndarray,
    z_tgt_cal: np.ndarray,
    hidden: int = 256,
    dropout: float = 0.1,
    epochs: int = 60,
    batch_size: int = 256,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    val_ratio: float = 0.10,
    patience: int = 8,
    seed: int = 42,
    device: str = "cuda",
) -> nn.Module:
    """Train Drift-Adapter MLP (z_src -> z_tgt) following Vejendla (EMNLP 2025) regularization & validation early stopping."""
    torch.manual_seed(seed)
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    x_np = np.ascontiguousarray(z_src_cal, dtype=np.float32)
    y_np = np.ascontiguousarray(z_tgt_cal, dtype=np.float32)
    y_norms = np.linalg.norm(y_np, axis=1, keepdims=True)
    y_np = (y_np / np.maximum(y_norms, 1e-8)).astype(np.float32)

    n = x_np.shape[0]
    rng_np = np.random.default_rng(seed)
    perm_all = rng_np.permutation(n)
    if n >= 40 and val_ratio > 0.0:
        n_val = max(8, int(round(n * val_ratio)))
        val_idx = perm_all[:n_val]
        tr_idx = perm_all[n_val:]
    else:
        tr_idx = perm_all
        val_idx = perm_all

    x_tr = torch.from_numpy(np.ascontiguousarray(x_np[tr_idx])).to(dev)
    y_tr = torch.from_numpy(np.ascontiguousarray(y_np[tr_idx])).to(dev)
    x_val = torch.from_numpy(np.ascontiguousarray(x_np[val_idx])).to(dev)
    y_val = torch.from_numpy(np.ascontiguousarray(y_np[val_idx])).to(dev)

    model = _CrossDimMLP(x_np.shape[1], y_np.shape[1], hidden=hidden, dropout=dropout).to(dev)
    # Leak-free warm-start of base_proj using ONLY the training split
    A_T, b = fit_ridge_linear_q2l(y_np[tr_idx], x_np[tr_idx], ridge=1e-2)
    with torch.no_grad():
        model.base_proj.weight.copy_(torch.from_numpy(A_T.T).to(dev))
        model.base_proj.bias.copy_(torch.from_numpy(b).to(dev))

    def _eval_loss(xt: torch.Tensor, yt: torch.Tensor) -> float:
        model.eval()
        with torch.no_grad():
            pr = model(xt)
            val_l = (1.0 - (pr * yt).sum(dim=-1)).mean() + 0.5 * F.mse_loss(pr, yt)
            return float(val_l.item())

    best_val_loss = _eval_loss(x_val, y_val)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    bad_epochs = 0

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    n_tr = x_tr.shape[0]
    gen_tr = torch.Generator(device=dev)
    gen_tr.manual_seed(seed)

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, generator=gen_tr, device=dev)
        for st in range(0, n_tr, batch_size):
            idx = perm[st : st + batch_size]
            pred = model(x_tr[idx])
            loss = (1.0 - (pred * y_tr[idx]).sum(dim=-1)).mean() + 0.5 * F.mse_loss(pred, y_tr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

        cur_val = _eval_loss(x_val, y_val)
        if cur_val < best_val_loss - 1e-6:
            best_val_loss = cur_val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if patience > 0 and bad_epochs >= patience:
                break

    model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    model.eval()
    return model


@torch.no_grad()
def apply_mlp_adapter(x: np.ndarray, model: nn.Module, batch_size: int = 2048) -> np.ndarray:
    model.eval()
    dev = next(model.parameters()).device
    x_np = np.ascontiguousarray(x, dtype=np.float32)
    outs = []
    for st in range(0, x_np.shape[0], batch_size):
        xb = torch.from_numpy(x_np[st : st + batch_size]).to(dev)
        outs.append(model(xb).cpu().numpy())
    return np.concatenate(outs, axis=0)


def run_dmr_rebuild_baseline(
    snapshot0: CompressedPQSnapshot,
    z0_cal: np.ndarray,
    z1_cal: np.ndarray,
    nlist: int,
    M_new: int,
    use_opq: bool = True,
    seed: int = 42,
    device: str = "cuda",
) -> Tuple[CompressedPQSnapshot, Dict[str, float]]:
    """DMR (Dequantize-Map-Requantize): decompress all N codes -> regularized MLP lift to R^{d1} -> rebuild new PQ index."""
    t0 = time.perf_counter()
    _, _, z0_hat_cal = snapshot0.quantize_external_vectors(z0_cal)
    fwd_mlp = fit_drift_adapter_mlp(z0_hat_cal, z1_cal, seed=seed, device=device)
    t_fit = time.perf_counter() - t0

    t1 = time.perf_counter()
    g0_dequant = snapshot0.reconstruct_all_from_codes()
    g1_mapped = apply_mlp_adapter(g0_dequant, fwd_mlp)
    t_map = time.perf_counter() - t1

    new_snap = build_faiss_ivfpq_snapshot(
        g1_mapped, nlist=nlist, M=M_new, nbits=8, use_opq=use_opq, seed=seed
    )
    stats = {
        "dmr_fit_seconds": t_fit,
        "dmr_dequant_map_seconds": t_map,
        "dmr_index_rebuild_seconds": new_snap.build_seconds,
        "dmr_total_downtime_seconds": time.perf_counter() - t0,
        "index_bytes_written": float(new_snap.compressed_code_bytes),
    }
    return new_snap, stats
