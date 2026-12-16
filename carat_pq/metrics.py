"""Standard retrieval metrics (Recall@K, mAP, mAP@K) supporting multi-label & class labels."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Set

import numpy as np


def evaluate_retrieval(
    retrieved_ids: np.ndarray,
    query_labels: Optional[np.ndarray] = None,
    gallery_labels: Optional[np.ndarray] = None,
    gt_positives: Optional[Sequence[Set[int]]] = None,
    map_k: int = 100,
) -> Dict[str, float]:
    """Compute binary hit rates ``R@{1, 5, 10, 50, 100}``, ``NDCG@10``, and ``mAP@map_k`` (in ``[0, 100]``).

    Either provide ``(query_labels, gallery_labels)`` for class-level retrieval,
    or ``gt_positives`` (a sequence of positive gallery-index sets per query) for
    instance, text-RAG, or cross-modal retrieval. Queries with zero positives are skipped.

    Returned dictionary keys:
    - ``"R@1"``, ``"R@5"``, ``"R@10"``, ``"R@50"``, ``"R@100"``: binary hit rate (``Hit@K`` in ``%``, i.e. fraction of
      queries with at least one relevant item in Top-``K``; identical to standard ``Recall@1`` at ``K=1`` and on
      single-positive benchmarks, and reported as ``Hit@100`` on multi-positive ``BEIR`` corpora).
    - ``"NDCG@10"``: binary normalized discounted cumulative gain at rank 10 (in ``%``).
    - ``"mAP@{min(map_k, topk)}"``: truncated mean average precision normalized by ``min(|G_q^+|, map_k)`` (in ``%``).
    - ``"num_queries"``: number of evaluated queries with non-empty ground-truth positive sets.
    """
    nq, topk = retrieved_ids.shape
    k_eval = min(map_k, topk)

    if gt_positives is None:
        assert query_labels is not None and gallery_labels is not None
        gal_lbl = np.asarray(gallery_labels)
        qry_lbl = np.asarray(query_labels)
        # Precompute total positives per class in the entire gallery for true mAP@K normalization
        unique_cls, cls_counts = np.unique(gal_lbl, return_counts=True)
        total_pos_map = dict(zip(unique_cls.tolist(), cls_counts.tolist()))
    else:
        total_pos_map = {}

    r1 = 0
    r5 = 0
    r10 = 0
    r50 = 0
    r100 = 0
    ap_sum = 0.0
    ndcg10_sum = 0.0
    valid_q = 0
    inv_log2 = 1.0 / np.log2(np.arange(2, 12, dtype=np.float64))  # discounts for ranks 1..10

    for i in range(nq):
        row = retrieved_ids[i]
        if gt_positives is not None:
            pos_set = gt_positives[i]
            if not pos_set:
                continue
            n_total_pos = len(pos_set)
            hits = np.fromiter((int(idx) in pos_set for idx in row[:k_eval]), dtype=np.int32, count=k_eval)
            # Check full topk for R@100 if topk > k_eval
            if topk > k_eval:
                hits_full = np.fromiter((int(idx) in pos_set for idx in row), dtype=np.int32, count=topk)
            else:
                hits_full = hits
        else:
            ql = int(qry_lbl[i])
            n_total_pos = total_pos_map.get(ql, 0)
            if n_total_pos == 0:
                continue
            valid = row >= 0
            matched = np.zeros(topk, dtype=np.int32)
            matched[valid] = (gal_lbl[row[valid]] == ql).astype(np.int32)
            hits_full = matched
            hits = matched[:k_eval]

        valid_q += 1
        if hits_full[:1].any():
            r1 += 1
        if hits_full[: min(5, topk)].any():
            r5 += 1
        if hits_full[: min(10, topk)].any():
            r10 += 1
            k10 = min(10, topk)
            dcg = float(np.sum(hits_full[:k10] * inv_log2[:k10]))
            idcg = float(np.sum(inv_log2[: min(n_total_pos, k10)]))
            ndcg10_sum += dcg / max(idcg, 1e-12)
        if hits_full[: min(50, topk)].any():
            r50 += 1
        if hits_full[: min(100, topk)].any():
            r100 += 1

        if hits.any():
            cum_hits = np.cumsum(hits, dtype=np.float64)
            ranks = np.arange(1, k_eval + 1, dtype=np.float64)
            prec_at_hits = (cum_hits / ranks) * hits
            denom = float(min(n_total_pos, k_eval))
            ap_sum += float(prec_at_hits.sum()) / denom

    denom_q = float(max(valid_q, 1))
    return {
        "R@1": 100.0 * r1 / denom_q,
        "R@5": 100.0 * r5 / denom_q,
        "R@10": 100.0 * r10 / denom_q,
        "R@50": 100.0 * r50 / denom_q,
        "R@100": 100.0 * r100 / denom_q,
        "NDCG@10": 100.0 * ndcg10_sum / denom_q,
        f"mAP@{k_eval}": 100.0 * ap_sum / denom_q,
        "num_queries": float(valid_q),
    }
