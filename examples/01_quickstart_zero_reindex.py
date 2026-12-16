"""Example 01: Minimal End-to-End Zero-Reindex Upgrade of a Frozen FAISS IVF-OPQ Index.

Run without any external dataset downloads:
    python examples/01_quickstart_zero_reindex.py
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile

import faiss
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carat_pq import (
    CARATPQConfig,
    CARATPQTransport,
    build_faiss_ivfpq_snapshot,
    evaluate_retrieval,
    load_faiss_ivfpq_snapshot,
)


def main() -> None:
    rng = np.random.default_rng(42)
    n_docs, n_cal, n_queries = 10_240, 1_024, 128
    d0, d1 = 128, 256  # e.g., upgrading a frozen d0=128 index to a d1=256 encoder

    # 1. Simulate semantic manifold with Legacy (d0) and Target (d1) encoders
    n_topics = 250
    doc_labels = rng.integers(0, n_topics, size=n_docs)
    q_labels = rng.integers(0, n_topics, size=n_queries)

    topic_centers = rng.standard_normal((n_topics, d0)).astype(np.float32)
    topic_centers /= np.linalg.norm(topic_centers, axis=1, keepdims=True)

    g0_legacy = topic_centers[doc_labels] + 0.14 * rng.standard_normal((n_docs, d0)).astype(np.float32)
    g0_legacy /= np.linalg.norm(g0_legacy, axis=1, keepdims=True)

    w_lift = rng.standard_normal((d1, d0)).astype(np.float32) / np.sqrt(d0)
    cone_shift = rng.standard_normal((1, d1)).astype(np.float32) * 0.08
    g1_target = np.tanh(g0_legacy @ w_lift.T) + cone_shift
    g1_target /= np.linalg.norm(g1_target, axis=1, keepdims=True)

    q0_latent = topic_centers[q_labels] + 0.14 * rng.standard_normal((n_queries, d0)).astype(np.float32)
    q0_latent /= np.linalg.norm(q0_latent, axis=1, keepdims=True)
    q1_native = np.tanh(q0_latent @ w_lift.T) + cone_shift
    q1_native /= np.linalg.norm(q1_native, axis=1, keepdims=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        faiss_path = tmp / "legacy_ivf32_opq16.faiss"
        op_path = tmp / "carat_operator_fp16.safetensors"

        # 2. Build & persist frozen legacy FAISS IVF-OPQ index (raw gallery vectors can then be purged)
        built = build_faiss_ivfpq_snapshot(
            g0_legacy, nlist=32, M=16, nbits=8, use_opq=True, seed=42, backend="auto"
        )
        faiss.write_index(built.faiss_index, str(faiss_path))

        # 3. Load any existing .faiss IVF-PQ/OPQ index directly from disk (auto-detects OPQ, d0, nlist, M)
        snap_legacy = load_faiss_ivfpq_snapshot(faiss_path)

        # 4. Closed-form zero-reindex calibration using unlabeled pairs (writes 0 bytes to PQ codes)
        cal_idx = rng.choice(n_docs, size=n_cal, replace=False)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        carat = CARATPQTransport(CARATPQConfig(norm_lut_dtype="fp16"), device=device).fit(
            snap_legacy, g0_legacy[cal_idx], g1_target[cal_idx]
        )

        # 5. Persist and reload calibrated operator via verifiable .safetensors
        carat.save_safetensors(op_path, extra_metadata={"example": "01_quickstart"})
        carat_reloaded = CARATPQTransport.from_safetensors(op_path, snapshot=snap_legacy, device=device)

        # 6. Online single-table search on CPU (C++17 OpenMP/F16C) and GPU (if available)
        scores_cpu, ids_cpu, stats_cpu = carat_reloaded.search_cpu(q1_native, topk=100, nprobe=8)
        res_cpu = evaluate_retrieval(ids_cpu, query_labels=q_labels, gallery_labels=doc_labels)
        prof = carat_reloaded.profile_cpu_breakdown(q1_native, topk=100, nprobe=8)

        print(f"[Quickstart OK] Frozen Index: {snap_legacy.ntotal:,} items (d0={d0} -> d1={d1}, use_opq={snap_legacy.use_opq})")
        print(
            f"  Fit Time: {carat.fit_stats['fit_seconds']:.4f} s | "
            f"Index Bytes Written: {int(carat.fit_stats['index_bytes_written'])} B | "
            f"FP16 Metadata: {carat.fit_stats['metadata_mb_active']:.3f} MiB"
        )
        print(
            f"  CPU Search (C++17 OpenMP/F16C): R@1={res_cpu['R@1']:.2f}%, "
            f"mAP@100={res_cpu['mAP@100']:.2f}%, QPS={stats_cpu['qps']:,.1f}"
        )
        print(
            f"  Stage Profile (µs/query): route={prof['route_us_per_query']:.2f}, "
            f"single_table={prof['table_us_per_query']:.2f}, scan={prof['scan_us_per_query']:.2f}"
        )

        if torch.cuda.is_available():
            scores_gpu, ids_gpu, stats_gpu = carat_reloaded.search(q1_native, topk=100, nprobe=8)
            max_diff = float(np.max(np.abs(scores_gpu - scores_cpu)))
            print(f"  GPU Search (PyTorch CUDA CSR): QPS={stats_gpu['qps']:,.1f} | max|GPU-CPU score|={max_diff:.2e}")


if __name__ == "__main__":
    main()
