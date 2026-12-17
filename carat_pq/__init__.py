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
from .hub import (
    DEFAULT_HF_REPO_ID,
    download_hub_operator,
    evaluate_hub_suite,
    fetch_hub_manifest,
    list_hub_eval_suites,
    list_hub_operators,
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
from .viz import (
    format_hub_eval_progress_line,
    plot_demo_manifold_and_latency,
    plot_hub_eval_parity,
    render_hub_eval_scorecard,
)

__version__ = "1.0.2"

__all__ = [
    "__version__",
    "AdaptiveProgress",
    "CARATPQConfig",
    "CARATPQTransport",
    "CompressedPQSnapshot",
    "DEFAULT_HF_REPO_ID",
    "MetricsLogger",
    "add_progress_args",
    "build_faiss_ivfpq_snapshot",
    "collect_run_metadata",
    "compute_spearman_gumbel_fusion_weights",
    "configure_cpu_threads",
    "download_hub_operator",
    "ensure_cached_beir_features",
    "ensure_cached_visual_features",
    "evaluate_hub_suite",
    "evaluate_retrieval",
    "fetch_hub_manifest",
    "format_hub_eval_progress_line",
    "fuse_hybrid_shard_scores",
    "gpu_peak_mem_mb",
    "list_hub_eval_suites",
    "list_hub_operators",
    "load_faiss_ivfpq_snapshot",
    "plot_demo_manifold_and_latency",
    "plot_hub_eval_parity",
    "print_stage",
    "render_hub_eval_scorecard",
    "reset_gpu_peak_mem",
    "seed_everything",
    "worker_init_fn",
]
