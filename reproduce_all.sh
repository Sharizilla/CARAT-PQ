#!/usr/bin/env bash
# Unified Verification & Reproduction Driver for CARAT-PQ
# Usage:
#   ./reproduce_all.sh --quick      # (Default) ~25s verification: env check, unit tests, CLI demo, 3 examples & --strict audit
#   ./reproduce_all.sh --plots      # ~3s visualization: render all 7 paper figures (300-DPI PNG + vector PDF) into outputs/figures/
#   ./reproduce_all.sh --theorems   # Numerical tightness verification of Theorems 1-3 & Proposition 1 (auto-extracts cache if empty)
#   ./reproduce_all.sh --full       # Full end-to-end IEEE TKDE paper benchmark reproduction + figure export pipeline

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python}"
MODE="${1:---quick}"

case "${MODE}" in
  --quick)
    echo "=== [1/5] Environment & C++17 OpenMP/F16C Kernel Preflight ==="
    "${PYTHON_BIN}" scripts/check_env.py

    echo "=== [2/5] Running Unit Test Suite ==="
    "${PYTHON_BIN}" -m unittest discover -s tests -v

    echo "=== [3/5] Running CARAT-PQ CLI Self-Contained Demo ==="
    "${PYTHON_BIN}" -m carat_pq.cli demo

    echo "=== [4/5] Running Ready-to-Use SDK & Research Extension Examples ==="
    "${PYTHON_BIN}" examples/01_quickstart_zero_reindex.py
    "${PYTHON_BIN}" examples/02_hybrid_streaming_shards.py
    "${PYTHON_BIN}" examples/03_custom_research_extension.py

    echo "=== [5/5] Running Pure-Stdlib Zero-Dependency Strict JSON & Hygiene Auditor ==="
    "${PYTHON_BIN}" -I scripts/audit_paper_numbers.py --strict
    echo "=== [PASS] CARAT-PQ Quick Verification Completed Cleanly ==="
    ;;

  --plots)
    echo "=== Rendering All 7 Publication Figures (300-DPI PNG + Vector PDF) into outputs/figures/ ==="
    "${PYTHON_BIN}" -u scripts/generate_paper_assets.py --fig-dir outputs/figures --export-png --skip-tables --skip-assets-mirror
    ;;

  --theorems)
    echo "=== Running Formal Theorem & Proposition Tightness Witnesses ==="
    "${PYTHON_BIN}" -u scripts/verify_theorems.py
    ;;

  --full)
    echo "=== [Stage 1/9] Environment Preflight ==="
    "${PYTHON_BIN}" scripts/check_env.py

    echo "=== [Stage 2/9] Ensuring Visual Datasets & Frozen Foundation Backbones (Auto-Downloads if Missing) ==="
    "${PYTHON_BIN}" -u scripts/download_vision_assets.py

    echo "=== [Stage 3/9] Extracting Frozen Visual/Multimodal Backbone Features ==="
    "${PYTHON_BIN}" -u benchmarks/extract_vision_features.py

    echo "=== [Stage 4/9] Visual, Open-Set SOP 80k, Zero-Shot MSCOCO T2I & 1M Routing Sweeps ==="
    "${PYTHON_BIN}" -u benchmarks/run_vision_and_crossmodal.py

    echo "=== [Stage 5/9] 1M Dual-Track Apples-to-Apples CPU & GPU Benchmark ==="
    "${PYTHON_BIN}" -u benchmarks/run_1m_dual_track.py

    echo "=== [Stage 6/9] BEIR Text RAG Upgrades & Zero-Constant Hybrid Streaming Ingestion ==="
    "${PYTHON_BIN}" -u benchmarks/run_beir_rag_and_hybrid.py

    echo "=== [Stage 7/9] Automated Numerical Witnesses for Theorems 1-3 & Proposition 1 ==="
    "${PYTHON_BIN}" -u scripts/verify_theorems.py

    echo "=== [Stage 8/9] 10M Production IVF4096-OPQ64 Benchmark, Granularity & 5-Seed Paired t-Tests ==="
    "${PYTHON_BIN}" -u benchmarks/run_10m_production_and_stats.py

    echo "=== [Stage 9/9] Specialized BEIR, 1M Real Wikipedia (NQ-1M), Hardware FP16, Plateaus, OOD & HF Export ==="
    "${PYTHON_BIN}" -u benchmarks/run_nq1m_fp16_ood_plateaus.py
    "${PYTHON_BIN}" -u scripts/export_hf_operators.py
    "${PYTHON_BIN}" -u scripts/export_hf_eval_bundles.py
    "${PYTHON_BIN}" -u scripts/generate_paper_assets.py --fig-dir outputs/figures --export-png --skip-tables --skip-assets-mirror
    "${PYTHON_BIN}" -I scripts/audit_paper_numbers.py --strict
    echo "=== [PASS] Full CARAT-PQ Paper Benchmark Reproduction & Figure Export Completed ==="
    ;;

  *)
    echo "Usage: $0 [--quick | --plots | --theorems | --full]"
    exit 1
    ;;
esac
