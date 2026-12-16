"""Backward-compatible re-export shim for `carat_pq.faiss_pq_index`."""

from carat_pq.faiss_pq_index import (  # noqa: F401
    CompressedPQSnapshot,
    _build_faiss_ivfpq_gpu_pytorch,
    _extract_snapshot_from_faiss_index,
    build_faiss_ivfpq_snapshot,
    load_faiss_ivfpq_snapshot,
)
