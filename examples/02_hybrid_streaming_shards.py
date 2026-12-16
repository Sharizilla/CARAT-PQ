"""Example 02: Zero-Dual-Write Hybrid Streaming Ingestion via Spearman-Gumbel Shard Fusion.

Demonstrates querying simultaneously across:
  1. A frozen legacy R^{d0} IVF-OPQ shard (upgraded in-place by CARAT-PQ, 0 B rewritten), and
  2. A newly ingested native R^{d1} IVF-OPQ shard,
using closed-form parameter-free Spearman-Gumbel score calibration (Proposition 1).

Run:
    python examples/02_hybrid_streaming_shards.py
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carat_pq import (
    CARATPQConfig,
    CARATPQTransport,
    build_faiss_ivfpq_snapshot,
    compute_spearman_gumbel_fusion_weights,
    evaluate_retrieval,
    fuse_hybrid_shard_scores,
)


def main() -> None:
    rng = np.random.default_rng(2026)
    n_total_big, n_cal, n_q = 20_000, 1_000, 128
    d0, d1 = 128, 256
    n_topics = 300

    q_labels = rng.integers(0, n_topics, size=n_q)

    protos = rng.standard_normal((n_topics, d0)).astype(np.float32)
    protos /= np.linalg.norm(protos, axis=1, keepdims=True)

    w_lift = rng.standard_normal((d1, d0)).astype(np.float32) / np.sqrt(d0)
    extra_signal = rng.standard_normal((n_topics, d1)).astype(np.float32) * 0.14

    q0_lat = protos[q_labels] + 0.20 * rng.standard_normal((n_q, d0)).astype(np.float32)
    q0_lat /= np.linalg.norm(q0_lat, axis=1, keepdims=True)
    q1 = np.tanh(q0_lat @ w_lift.T) + extra_signal[q_labels]
    q1 /= np.linalg.norm(q1, axis=1, keepdims=True)

    # Split corpus into 60% frozen legacy shard (only d0 PQ codes exist) + 40% new native d1 shard
    labels = rng.integers(0, n_topics, size=n_total_big)
    g0_all = protos[labels] + 0.24 * rng.standard_normal((n_total_big, d0)).astype(np.float32)
    g0_all /= np.linalg.norm(g0_all, axis=1, keepdims=True)
    g1_all = np.tanh(g0_all @ w_lift.T) + extra_signal[labels]
    g1_all /= np.linalg.norm(g1_all, axis=1, keepdims=True)

    n_old = int(0.60 * n_total_big)
    n_new = n_total_big - n_old
    cal_idx = rng.choice(n_old, size=n_cal, replace=False)

    snap_old = build_faiss_ivfpq_snapshot(g0_all[:n_old], nlist=32, M=16, nbits=8, use_opq=True, backend="auto")
    snap_new = build_faiss_ivfpq_snapshot(g1_all[n_old:], nlist=32, M=32, nbits=8, use_opq=True, backend="auto")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    carat = CARATPQTransport(CARATPQConfig(norm_lut_dtype="fp16"), device=device).fit(
        snap_old, g0_all[cal_idx], g1_all[cal_idx]
    )

    # Parameter-free Spearman-Gumbel SNR & extreme-value calibration on the unlabeled calibration set
    weights = compute_spearman_gumbel_fusion_weights(
        snap_old, carat, snap_new, g0_all[cal_idx], g1_all[cal_idx], n_total_docs=n_total_big
    )

    sc_old, id_old, _ = carat.search_cpu(q1, topk=100, nprobe=8)
    new_cos_engine = CARATPQTransport.from_legacy_identity_gpu(snap_new, device=device, use_norm_lut=True)
    sc_new, id_new_local, _ = new_cos_engine.search_cpu(q1, topk=100, nprobe=8)
    id_new_global = np.where(id_new_local >= 0, id_new_local + n_old, -1)

    sc_fused, id_fused = fuse_hybrid_shard_scores(
        sc_old,
        id_old,
        n_old,
        sc_new,
        id_new_global,
        n_new,
        beta_snr_star=weights["beta_snr_star"],
        tau_ev_star=weights["tau_ev_star"],
        topk=100,
    )
    res_hybrid = evaluate_retrieval(id_fused, query_labels=q_labels, gallery_labels=labels)

    print(
        f"[Hybrid Fusion OK] Legacy Shard={n_old:,} ({d0}-D PQ) + Native Shard={n_new:,} ({d1}-D PQ)"
    )
    print(
        f"  Closed-Form Weights: rho_old={weights['rho_old']:.4f}, rho_new={weights['rho_new']:.4f}, "
        f"beta_SNR*={weights['beta_snr_star']:.4f}, tau_EV*={weights['tau_ev_star']:.4f}"
    )
    print(f"  Unified Hybrid Retrieval: R@1={res_hybrid['R@1']:.2f}%, mAP@100={res_hybrid['mAP@100']:.2f}%")


if __name__ == "__main__":
    main()
