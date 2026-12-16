"""CARAT-PQ: Codebook-Adjoint Regularized Asymmetric Transport for PQ Vector Databases."""

from .carat_transport import (
    CARATPQConfig,
    CARATPQTransport,
    compute_spearman_gumbel_fusion_weights,
    fuse_hybrid_shard_scores,
)
from .faiss_pq_index import (
    CompressedPQSnapshot,
    build_faiss_ivfpq_snapshot,
    load_faiss_ivfpq_snapshot,
)
from .metrics import evaluate_retrieval
from .progress import (
    AdaptiveProgress,
    MetricsLogger,
    add_progress_args,
    collect_run_metadata,
    configure_cpu_threads,
    ensure_cached_beir_features,
    ensure_cached_visual_features,
    gpu_peak_mem_mb,
    print_stage,
    reset_gpu_peak_mem,
    seed_everything,
    worker_init_fn,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "AdaptiveProgress",
    "CARATPQConfig",
    "CARATPQTransport",
    "CompressedPQSnapshot",
    "MetricsLogger",
    "add_progress_args",
    "build_faiss_ivfpq_snapshot",
    "collect_run_metadata",
    "compute_spearman_gumbel_fusion_weights",
    "configure_cpu_threads",
    "ensure_cached_beir_features",
    "ensure_cached_visual_features",
    "evaluate_retrieval",
    "fuse_hybrid_shard_scores",
    "gpu_peak_mem_mb",
    "load_faiss_ivfpq_snapshot",
    "print_stage",
    "reset_gpu_peak_mem",
    "seed_everything",
    "worker_init_fn",
]
