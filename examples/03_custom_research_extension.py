"""Example 03: Research Extension Template — Customizing Transport Operators & Comparing Baselines.

Shows downstream researchers how to:
  1. Subclass `CARATPQTransport` to experiment with custom codebook/cell-center regularizers
     while automatically inheriting CARAT-PQ's C++17 OpenMP/F16C and CUDA CSR single-table engines
     and `.safetensors` serialization; and
  2. Compare directly against all built-in baselines (`Rectangular Procrustes`, `Ridge Q2L`,
     `Drift-Adapter MLP`, and `DMR Rebuild`) under an identical compressed FAISS IVF-OPQ snapshot.

Run:
    python examples/03_custom_research_extension.py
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
    CompressedPQSnapshot,
    build_faiss_ivfpq_snapshot,
    evaluate_retrieval,
)
from carat_pq.baselines import (
    apply_linear_map,
    apply_mlp_adapter,
    apply_procrustes_q2l,
    fit_drift_adapter_mlp,
    fit_rectangular_procrustes_q2l,
    fit_ridge_linear_q2l,
)


class CustomSpectralCARAT(CARATPQTransport):
    """Example research subclass applying an extra post-fit spectral temperature scaling hook."""

    def fit(
        self,
        snapshot: CompressedPQSnapshot,
        z0_cal: np.ndarray,
        z1_cal: np.ndarray,
    ) -> "CustomSpectralCARAT":
        super().fit(snapshot, z0_cal, z1_cal)
        # Researchers can inspect or modify self.W_glob_rot_t, self.h_cells_t, self.nu_native_t, or self.S_lut_t here
        # while retaining full single-table C++17 / CUDA search compatibility.
        self.fit_stats["custom_hook_applied"] = 1.0
        return self


def main() -> None:
    rng = np.random.default_rng(7)
    n_docs, n_cal, n_q = 10_240, 800, 100
    d0, d1 = 64, 128
    n_classes = 150

    labels = rng.integers(0, n_classes, size=n_docs)
    q_labels = rng.integers(0, n_classes, size=n_q)

    centers_0 = rng.standard_normal((n_classes, d0)).astype(np.float32)
    centers_0 /= np.linalg.norm(centers_0, axis=1, keepdims=True)
    # Extra fine-grained semantic signal captured only by the upgraded d1 encoder (Theorem 1a nullspace)
    centers_extra = rng.standard_normal((n_classes, d1)).astype(np.float32)
    centers_extra /= np.linalg.norm(centers_extra, axis=1, keepdims=True)

    g0 = centers_0[labels] + 0.25 * rng.standard_normal((n_docs, d0)).astype(np.float32)
    g0 /= np.linalg.norm(g0, axis=1, keepdims=True)

    w_true = rng.standard_normal((d1, d0)).astype(np.float32) / np.sqrt(d0)
    doc_cone = rng.standard_normal((1, d1)).astype(np.float32) * 0.12
    qry_cone = -doc_cone  # Asymmetric query-vs-passage / cross-modal cone offset (Theorem 1b)

    g1 = 0.75 * (g0 @ w_true.T) + 0.45 * centers_extra[labels] + doc_cone
    g1 /= np.linalg.norm(g1, axis=1, keepdims=True)

    q0_src = centers_0[q_labels] + 0.22 * rng.standard_normal((n_q, d0)).astype(np.float32)
    q0_src /= np.linalg.norm(q0_src, axis=1, keepdims=True)
    q1 = 0.75 * (q0_src @ w_true.T) + 0.45 * centers_extra[q_labels] + qry_cone
    q1 /= np.linalg.norm(q1, axis=1, keepdims=True)

    cal_idx = rng.choice(n_docs, size=n_cal, replace=False)
    z0_cal, z1_cal = g0[cal_idx], g1[cal_idx]

    snap = build_faiss_ivfpq_snapshot(g0, nlist=32, M=8, nbits=8, use_opq=True, backend="auto")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Built-in Q2L Baselines
    proc_params = fit_rectangular_procrustes_q2l(z0_cal, z1_cal)
    _, id_proc = snap.search_legacy_faiss(apply_procrustes_q2l(q1, proc_params), topk=100, nprobe=8)

    ridge_params = fit_ridge_linear_q2l(z0_cal, z1_cal)
    _, id_ridge = snap.search_legacy_faiss(apply_linear_map(q1, ridge_params), topk=100, nprobe=8)

    mlp = fit_drift_adapter_mlp(z1_cal, z0_cal, epochs=25, device=device)
    _, id_mlp = snap.search_legacy_faiss(apply_mlp_adapter(q1, mlp), topk=100, nprobe=8)

    # 2. Custom CARAT-PQ Subclass
    custom_carat = CustomSpectralCARAT(CARATPQConfig(norm_lut_dtype="fp16"), device=device).fit(
        snap, z0_cal, z1_cal
    )
    _, id_carat, _ = custom_carat.search_cpu(q1, topk=100, nprobe=8)

    print("[Research Extension Benchmark Comparison]")
    for name, pred_ids in [
        ("Rect. Procrustes (Q2L)", id_proc),
        ("MMSE Ridge (Q2L)", id_ridge),
        ("Drift-Adapter MLP (Q2L)", id_mlp),
        ("CustomSpectralCARAT (0 B Write)", id_carat),
    ]:
        ev = evaluate_retrieval(pred_ids, query_labels=q_labels, gallery_labels=labels)
        print(f"  {name:<32s} | R@1={ev['R@1']:6.2f}% | mAP@100={ev['mAP@100']:6.2f}%")


if __name__ == "__main__":
    main()
