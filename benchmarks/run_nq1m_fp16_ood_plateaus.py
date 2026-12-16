r"""Specialized BEIR Domains, 1M Real Wikipedia RAG (NQ-1M), Hardware FP16 Parity, OOD Calibration & Sensitivity Plateaus:
1. Specialized BEIR Domain Diversity: Biomedical NFCorpus & Scientific Claim SciFact (384D -> 1024D).
2. 1,000,000-Passage (1M) 100%-Real Natural Text RAG Dual-Track Benchmark on BEIR Natural Questions (NQ-1M, 0 synthetic vectors).
3. Continuous 4-Hyperparameter Sensitivity Plateau Sweeps (\lambda_pq, \lambda_G, \alpha, \gamma_0) on SOP 80k & BEIR FiQA.
4. Cross-Domain / Out-of-Distribution (OOD) Unlabeled Calibration Stress Tests (Text RAG, Open-Set Vision, Zero-Shot T2I).
5. Hardware FP16 Static Norm LUT Zero-Loss Parity & Offline/Online Microsecond Stage Latency Breakdown (57k -> 1M -> 10M).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile
from typing import Any, Dict, List, Set, Tuple

import faiss
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from carat_pq import (
    CARATPQConfig,
    CARATPQTransport,
    add_progress_args,
    build_faiss_ivfpq_snapshot,
    collect_run_metadata,
    configure_cpu_threads,
    ensure_cached_beir_features,
    ensure_cached_visual_features,
    evaluate_retrieval,
    print_stage,
    reset_gpu_peak_mem,
    seed_everything,
)
from carat_pq.baselines import (
    apply_linear_map,
    apply_mlp_adapter,
    apply_procrustes_q2l,
    fit_drift_adapter_mlp,
    fit_rectangular_procrustes_q2l,
    fit_ridge_linear_q2l,
    run_dmr_rebuild_baseline,
)
from carat_pq.faiss_pq_index import _extract_snapshot_from_faiss_index
from benchmarks.run_beir_rag_and_hybrid import (
    BEIR_ROOT,
    CACHE_ROOT as BEIR_CACHE_ROOT,
    IDX_CACHE_ROOT,
    OUT_ROOT,
    encode_text_list_sorted,
    get_or_extract_beir_embeddings,
    load_beir_corpus_and_test_queries,
    run_beir_upgrade_suite,
)

CACHE_ALL = Path(os.environ.get("CARAT_CACHE_ROOT", str(ROOT / "cache")))
ACTIVE_CONFIG_PATH: Path | None = None


def _build_cfg(**overrides: Any) -> CARATPQConfig:
    return CARATPQConfig.from_yaml(ACTIVE_CONFIG_PATH, **overrides)


def ensure_beir_zip_fast(ds_name: str) -> Path:
    """Download BEIR dataset zip with curl resume & proxy support if not already unpacked."""
    BEIR_ROOT.mkdir(parents=True, exist_ok=True)
    ds_dir = BEIR_ROOT / ds_name
    if (ds_dir / "corpus.jsonl").exists() and (ds_dir / "queries.jsonl").exists():
        return ds_dir

    url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{ds_name}.zip"
    zip_path = BEIR_ROOT / f"{ds_name}.zip"
    if not zip_path.exists():
        print(f"[BEIR Download] Fetching {url} -> {zip_path} ...")
        subprocess.run(
            ["curl", "-fL", "--retry", "3", "-o", str(zip_path), url],
            check=True,
            env=os.environ.copy(),
        )
    print(f"[BEIR Unpack] Extracting {zip_path} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(BEIR_ROOT)
    return ds_dir


def compute_gini(counts: np.ndarray) -> float:
    x = np.sort(np.asarray(counts, dtype=np.float64))
    n = x.size
    if n == 0 or np.sum(x) <= 0:
        return 0.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((np.sum((2.0 * idx - n - 1.0) * x)) / (n * np.sum(x)))


# ==============================================================================
# PART 1: Specialized BEIR Domain Diversity (Biomedical NFCorpus & Claim SciFact)
# ==============================================================================
def run_part1_specialized_beir() -> Dict[str, Any]:
    print("\n================ PART 1: SPECIALIZED BEIR DOMAINS (NFCORPUS & SCIFACT) ================")
    out: Dict[str, Any] = {}
    specs = [
        ("nfcorpus", 2000, 64),
        ("scifact", 3000, 64),
    ]
    for ds_name, max_cal, nlist in specs:
        ensure_beir_zip_fast(ds_name)
        bundles, gt_pos, cal_full = get_or_extract_beir_embeddings(
            ds_name, ["minilm_l6_384", "bge_large_1024", "e5_large_1024"]
        )
        cal_idx = cal_full[: min(max_cal, cal_full.size)]
        for tgt in ["bge_large_1024", "e5_large_1024"]:
            key = f"{ds_name}_minilm_l6_384_to_{tgt}"
            out[key] = run_beir_upgrade_suite(
                ds_name,
                "minilm_l6_384",
                tgt,
                bundles["minilm_l6_384"],
                bundles[tgt],
                gt_pos,
                cal_idx,
                nlist=nlist,
                M_old=48,
                M_new=64,
                nprobe=16,
            )
    return out


# ==============================================================================
# PART 2: 1,000,000-Passage (1M) 100%-Real Natural Text RAG Benchmark (BEIR NQ-1M)
# ==============================================================================
def prepare_or_load_nq_1m(n_target: int = 1_000_000) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Set[int]], np.ndarray, Dict[str, float]]:
    """Construct or load 1,000,000 real Wikipedia passages + 3,452 Google Search test queries from BEIR NQ."""
    nq_cache = BEIR_CACHE_ROOT / "nq_1m"
    nq_cache.mkdir(parents=True, exist_ok=True)
    meta_p = nq_cache / "meta_and_queries.npz"
    c0_p = nq_cache / "minilm_l6_384_corpus.npy"
    c1_p = nq_cache / "bge_large_1024_corpus.npy"
    timing_p = nq_cache / "encode_timings.json"

    if meta_p.exists() and c0_p.exists() and c1_p.exists() and timing_p.exists():
        print("[NQ-1M] Loading cached 1,000,000 real Wikipedia embeddings from disk...")
        m = np.load(meta_p, allow_pickle=True)
        g0 = np.load(c0_p)
        g1 = np.load(c1_p)
        q0 = m["q0"]
        q1 = m["q1"]
        cal_indices = m["cal_indices"]
        gt_list = [set(int(x) for x in arr) for arr in m["gt_positives"]]
        enc_t = json.loads(timing_p.read_text(encoding="utf-8"))
        return g0, q0, g1, q1, gt_list, cal_indices, enc_t

    ds_dir = ensure_beir_zip_fast("nq")

    # 1. Read test queries & qrels first to identify all ground-truth positive doc IDs
    raw_queries: Dict[str, str] = {}
    with open(ds_dir / "queries.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            raw_queries[str(obj["_id"])] = (obj.get("text") or "").strip()

    qrels_doc_ids: Dict[str, Set[str]] = {}
    pos_doc_id_set: Set[str] = set()
    with open(ds_dir / "qrels" / "test.tsv", "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader, None)
        for row in reader:
            if len(row) < 3:
                continue
            qid, cid, sc_s = str(row[0]), str(row[1]), row[2]
            try:
                sc = float(sc_s)
            except ValueError:
                continue
            if sc > 0 and qid in raw_queries:
                qrels_doc_ids.setdefault(qid, set()).add(cid)
                pos_doc_id_set.add(cid)

    # Count total corpus lines for deterministic uniform stride over 2.68M real Wikipedia passages
    total_lines = 0
    with open(ds_dir / "corpus.jsonl", "r", encoding="utf-8") as f:
        for _ in f:
            total_lines += 1
    need_non_pos = n_target - len(pos_doc_id_set)
    total_non_pos = total_lines - len(pos_doc_id_set)
    print(f"[NQ-1M] Total NQ Wikipedia passages={total_lines:,}, GT positive passages={len(pos_doc_id_set):,}, selecting {n_target:,} 100% real passages...")

    doc_id_to_idx: Dict[str, int] = {}
    corpus_texts: List[str] = []
    pos_indices: List[int] = []
    seen_non_pos = 0
    kept_non_pos = 0

    with open(ds_dir / "corpus.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            did = str(obj["_id"])
            is_pos = did in pos_doc_id_set
            keep = False
            if is_pos:
                keep = True
            else:
                # Deterministic Bresenham uniform selection across all 2.68M real Wikipedia passages
                if kept_non_pos < need_non_pos:
                    target_by_now = int(((seen_non_pos + 1) * need_non_pos) // total_non_pos)
                    if target_by_now > kept_non_pos:
                        keep = True
                        kept_non_pos += 1
                seen_non_pos += 1

            if keep:
                title = (obj.get("title") or "").strip()
                text = (obj.get("text") or "").strip()
                full_txt = f"{title}. {text}".strip(". ").strip() if title else text
                idx_now = len(corpus_texts)
                doc_id_to_idx[did] = idx_now
                corpus_texts.append(full_txt if full_txt else " ")
                if is_pos:
                    pos_indices.append(idx_now)

    assert len(corpus_texts) == n_target, f"Expected {n_target} passages, got {len(corpus_texts)}"

    sorted_qids = [qid for qid in sorted(qrels_doc_ids.keys()) if any(cid in doc_id_to_idx for cid in qrels_doc_ids[qid])]
    query_texts = [raw_queries[qid] for qid in sorted_qids]
    gt_positives = [{doc_id_to_idx[cid] for cid in qrels_doc_ids[qid] if cid in doc_id_to_idx} for qid in sorted_qids]

    # Leak-free unlabeled calibration set: 10,000 passages strictly from non-positive Wikipedia passages
    non_pos_mask = np.ones(n_target, dtype=bool)
    non_pos_mask[np.asarray(pos_indices, dtype=np.int64)] = False
    cand_cal = np.where(non_pos_mask)[0]
    rng_c = np.random.default_rng(2026)
    cal_indices = np.sort(rng_c.choice(cand_cal, size=10_000, replace=False))

    # Encode 1,000,000 real passages with MiniLM-L6-384 and BGE-large-1024 (measuring exact GPU re-encoding wall-clock time)
    print(f"[NQ-1M] Encoding 1,000,000 real Wikipedia passages + {len(query_texts)} Google queries with MiniLM-L6-384...")
    t0 = time.perf_counter()
    g0 = encode_text_list_sorted("minilm_l6_384", corpus_texts, is_query=False, max_length=128, batch_size=1024)
    sec_g0 = time.perf_counter() - t0
    q0 = encode_text_list_sorted("minilm_l6_384", query_texts, is_query=True, max_length=128, batch_size=1024)
    print(f"[NQ-1M] MiniLM-L6-384 1M real passages encoded in {sec_g0:.2f}s ({n_target/sec_g0:,.0f} docs/s)")

    print(f"[NQ-1M] Encoding 1,000,000 real Wikipedia passages + {len(query_texts)} Google queries with BGE-large-1024...")
    t1 = time.perf_counter()
    g1 = encode_text_list_sorted("bge_large_1024", corpus_texts, is_query=False, max_length=128, batch_size=512)
    sec_g1 = time.perf_counter() - t1
    q1 = encode_text_list_sorted("bge_large_1024", query_texts, is_query=True, max_length=128, batch_size=512)
    print(f"[NQ-1M] BGE-large-1024 1M real passages encoded in {sec_g1:.2f}s ({n_target/sec_g1:,.0f} docs/s)")

    del corpus_texts
    np.save(c0_p, g0)
    np.save(c1_p, g1)
    gt_arr = np.array([np.array(sorted(list(s)), dtype=np.int32) for s in gt_positives], dtype=object)
    np.savez(meta_p, q0=q0, q1=q1, cal_indices=cal_indices, gt_positives=gt_arr)
    enc_t = {
        "minilm_384_1m_encode_seconds": float(sec_g0),
        "bge_large_1024_1m_reencode_seconds": float(sec_g1),
        "bge_large_cal_10k_encode_seconds": float(sec_g1 * (10_000.0 / n_target)),
    }
    timing_p.write_text(json.dumps(enc_t, indent=2))
    return g0, q0, g1, q1, gt_positives, cal_indices, enc_t


def get_or_extract_nq1m_e5_cal_and_queries(cal_indices: np.ndarray, n_target: int = 1_000_000) -> Tuple[np.ndarray, np.ndarray]:
    """Extract E5-large-1024 on the exact 10,000 leak-free NQ-1M calibration passages + 3,452 Google queries (~12s)."""
    nq_cache = BEIR_CACHE_ROOT / "nq_1m"
    e5_p = nq_cache / "e5_large_1024_cal_and_queries.npz"
    if e5_p.exists():
        d = np.load(e5_p)
        return d["z1_cal"], d["q1"]

    ds_dir = ensure_beir_zip_fast("nq")
    raw_queries: Dict[str, str] = {}
    with open(ds_dir / "queries.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            raw_queries[str(obj["_id"])] = (obj.get("text") or "").strip()

    qrels_doc_ids: Dict[str, Set[str]] = {}
    pos_doc_id_set: Set[str] = set()
    with open(ds_dir / "qrels" / "test.tsv", "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader, None)
        for row in reader:
            if len(row) < 3:
                continue
            qid, cid, sc_s = str(row[0]), str(row[1]), row[2]
            try:
                sc = float(sc_s)
            except ValueError:
                continue
            if sc > 0 and qid in raw_queries:
                qrels_doc_ids.setdefault(qid, set()).add(cid)
                pos_doc_id_set.add(cid)

    total_lines = 0
    with open(ds_dir / "corpus.jsonl", "r", encoding="utf-8") as f:
        for _ in f:
            total_lines += 1
    need_non_pos = n_target - len(pos_doc_id_set)
    total_non_pos = total_lines - len(pos_doc_id_set)

    cal_set = set(int(x) for x in cal_indices.tolist())
    cal_texts_map: Dict[int, str] = {}
    kept_doc_ids: Set[str] = set()
    seen_non_pos = 0
    kept_non_pos = 0
    cur_idx = 0

    with open(ds_dir / "corpus.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            did = str(obj["_id"])
            is_pos = did in pos_doc_id_set
            keep = False
            if is_pos:
                keep = True
            else:
                if kept_non_pos < need_non_pos:
                    target_by_now = int(((seen_non_pos + 1) * need_non_pos) // total_non_pos)
                    if target_by_now > kept_non_pos:
                        keep = True
                        kept_non_pos += 1
                seen_non_pos += 1
            if keep:
                kept_doc_ids.add(did)
                if cur_idx in cal_set:
                    title = (obj.get("title") or "").strip()
                    text = (obj.get("text") or "").strip()
                    full_txt = f"{title}. {text}".strip(". ").strip() if title else text
                    cal_texts_map[cur_idx] = full_txt if full_txt else " "
                cur_idx += 1

    cal_texts = [cal_texts_map[int(i)] for i in cal_indices.tolist()]
    sorted_qids = [qid for qid in sorted(qrels_doc_ids.keys()) if any(cid in kept_doc_ids for cid in qrels_doc_ids[qid])]
    query_texts = [raw_queries[qid] for qid in sorted_qids]

    print(f"[NQ-1M E5-large] Encoding {len(cal_texts)} cal passages + {len(query_texts)} Google queries with E5-large-1024...")
    z1_e5 = encode_text_list_sorted("e5_large_1024", cal_texts, is_query=False, max_length=128, batch_size=512)
    q1_e5 = encode_text_list_sorted("e5_large_1024", query_texts, is_query=True, max_length=128, batch_size=512)
    np.savez(e5_p, z1_cal=z1_e5, q1=q1_e5)
    return z1_e5, q1_e5


def _median_qps_run(fn, n_queries: int, repeats: int = 3) -> Tuple[np.ndarray, float, float]:
    secs = []
    last_ids = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        last_ids = fn()
        secs.append(time.perf_counter() - t0)
    med_s = float(np.median(secs))
    assert last_ids is not None
    return last_ids, float(n_queries / max(med_s, 1e-12)), float((med_s / max(n_queries, 1)) * 1e6)


def run_part2_1m_real_text_benchmark() -> Dict[str, Any]:
    print("\n================ PART 2: 1,000,000-PASSAGE (1M) 100%-REAL WIKIPEDIA RAG BENCHMARK (NQ-1M) ================")
    n_threads = int(os.environ.get("CARAT_OMP_THREADS", "20") or "20")
    g0, q0, g1, q1, gt_pos, cal_idx, enc_t = prepare_or_load_nq_1m(1_000_000)
    z0_cal = g0[cal_idx]
    z1_cal = g1[cal_idx]
    nq = q1.shape[0]
    eval_kw = dict(gt_positives=gt_pos, map_k=100)

    snap0 = build_faiss_ivfpq_snapshot(
        g0, nlist=1024, M=48, nbits=8, use_opq=True, backend="gpu",
        cache_path=IDX_CACHE_ROOT / "beir_nq1m_minilm_384_ivf1024_opq48.faiss",
    )
    ora_cache_p = IDX_CACHE_ROOT / "beir_nq1m_bgelarge_1024_ivf1024_opq64.faiss"
    snap1_ora = build_faiss_ivfpq_snapshot(
        g1, nlist=1024, M=64, nbits=8, use_opq=True, backend="gpu",
        cache_path=ora_cache_p,
    )
    # Measure genuine cold GPU OPQ + IVF1024-OPQ64 index build time on 1,000,000 1024-D vectors (never conflate with 0.16s disk cache read)
    if snap1_ora.build_seconds > 2.0:
        ora_gpu_index_build_s = float(snap1_ora.build_seconds)
    else:
        print("[NQ-1M] Measuring genuine cold GPU IVF1024-OPQ64 index build time on 1,000,000 1024-D passages...")
        t_cold = time.perf_counter()
        _ = build_faiss_ivfpq_snapshot(
            g1, nlist=1024, M=64, nbits=8, use_opq=True, backend="gpu", cache_path=None
        )
        ora_gpu_index_build_s = float(time.perf_counter() - t_cold)
        print(f"[NQ-1M] Cold GPU IVF1024-OPQ64 build time: {ora_gpu_index_build_s:.2f}s")

    # Free 3.81 GiB + 1.43 GiB raw FP32 corpus matrices immediately after index snapshot creation
    del g0, g1
    torch.cuda.empty_cache()

    cluster_sizes = np.array([int(ids.size) for ids in snap0.invlist_ids], dtype=np.int64)
    skew_stats = {
        "n_clusters": 1024,
        "mean_cluster_size": float(np.mean(cluster_sizes)),
        "min_cluster_size": int(np.min(cluster_sizes)),
        "median_cluster_size": float(np.median(cluster_sizes)),
        "p99_cluster_size": float(np.percentile(cluster_sizes, 99)),
        "max_cluster_size": int(np.max(cluster_sizes)),
        "max_to_mean_skew_ratio": float(np.max(cluster_sizes) / np.mean(cluster_sizes)),
        "cluster_size_gini": compute_gini(cluster_sizes),
    }
    print(
        f"[NQ-1M Cluster Skew] min={skew_stats['min_cluster_size']}, median={skew_stats['median_cluster_size']:.0f}, "
        f"p99={skew_stats['p99_cluster_size']:.0f}, max={skew_stats['max_cluster_size']} "
        f"({skew_stats['max_to_mean_skew_ratio']:.2f}x mean, Gini={skew_stats['cluster_size_gini']:.3f})"
    )

    # Exact Stiefel-identity cosine PQ evaluators + quantized calibration parity
    cos0 = CARATPQTransport.from_legacy_identity_gpu(snap0, use_norm_lut=True, device="cuda")
    cos_ora = CARATPQTransport.from_legacy_identity_gpu(snap1_ora, use_norm_lut=True, device="cuda")
    _, _, z0_hat_cal = snap0.quantize_external_vectors(z0_cal)

    proc_p = fit_rectangular_procrustes_q2l(z0_hat_cal, z1_cal)
    q1_proc = apply_procrustes_q2l(q1, proc_p)

    ridge_p = fit_ridge_linear_q2l(z0_hat_cal, z1_cal, ridge=1e-2)
    q1_ridge = apply_linear_map(q1, ridge_p)

    mlp_q2l = fit_drift_adapter_mlp(z1_cal, z0_hat_cal, device="cuda")
    q1_mlp = apply_mlp_adapter(q1, mlp_q2l)

    snap_dmr, dmr_stats = run_dmr_rebuild_baseline(
        snap0, z0_cal, z1_cal, nlist=1024, M_new=64, use_opq=True, device="cuda"
    )
    cos_dmr = CARATPQTransport.from_legacy_identity_gpu(snap_dmr, use_norm_lut=True, device="cuda")

    carat_fp32 = CARATPQTransport(_build_cfg(norm_lut_dtype="fp32"), device="cuda").fit(snap0, z0_cal, z1_cal)
    carat_fp16 = CARATPQTransport(_build_cfg(norm_lut_dtype="fp16"), device="cuda").fit(snap0, z0_cal, z1_cal)

    # Warmup BGE-large kernels
    snap0.search_legacy_faiss(q1_proc[:128], topk=100, nprobe=16)
    cos0.search_cpu(q1_proc[:128], topk=100, nprobe=16, num_threads=n_threads)
    carat_fp32.search_cpu(q1[:128], topk=100, nprobe=16, num_threads=n_threads)
    carat_fp16.search_cpu(q1[:128], topk=100, nprobe=16, num_threads=n_threads)
    carat_fp32.search(q1[:128], topk=100, nprobe=16)

    sweeps: Dict[str, Any] = {}
    for nprobe in [8, 16, 32, 64]:
        _, id_leg, _ = cos0.search(q0, topk=100, nprobe=nprobe)
        r_leg = evaluate_retrieval(id_leg, **eval_kw)

        _, id_ora, _ = cos_ora.search(q1, topk=100, nprobe=nprobe)
        r_ora = evaluate_retrieval(id_ora, **eval_kw)

        id_pr_l2, qps_pr_l2, us_pr_l2 = _median_qps_run(
            lambda: snap0.search_legacy_faiss(q1_proc, topk=100, nprobe=nprobe)[1], nq, repeats=3
        )
        r_pr_l2 = evaluate_retrieval(id_pr_l2, **eval_kw)

        id_pr_cos, qps_pr_cos, us_pr_cos = _median_qps_run(
            lambda: cos0.search_cpu(q1_proc, topk=100, nprobe=nprobe, num_threads=n_threads)[1], nq, repeats=3
        )
        r_pr = evaluate_retrieval(id_pr_cos, **eval_kw)
        r_pr["NDCG@10_l2"] = r_pr_l2["NDCG@10"]
        r_pr["cpu_qps"] = qps_pr_l2
        r_pr["cpu_qps_faiss_l2"] = qps_pr_l2
        r_pr["cpu_qps_cosine_openmp"] = qps_pr_cos
        r_pr["cpu_us_per_query"] = us_pr_l2
        r_pr["cpu_us_per_query_cosine"] = us_pr_cos

        _, id_ri, _ = cos0.search(q1_ridge, topk=100, nprobe=nprobe)
        r_ri = evaluate_retrieval(id_ri, **eval_kw)

        _, id_ml, _ = cos0.search(q1_mlp, topk=100, nprobe=nprobe)
        r_ml = evaluate_retrieval(id_ml, **eval_kw)

        _, id_dm, _ = cos_dmr.search(q1, topk=100, nprobe=nprobe)
        r_dm = evaluate_retrieval(id_dm, **eval_kw)

        id_c32_cpu, qps_c32_cpu, us_c32_cpu = _median_qps_run(
            lambda: carat_fp32.search_cpu(q1, topk=100, nprobe=nprobe, num_threads=n_threads)[1], nq, repeats=3
        )
        r_c32_cpu = evaluate_retrieval(id_c32_cpu, **eval_kw)
        r_c32_cpu["cpu_qps"] = qps_c32_cpu
        r_c32_cpu["cpu_us_per_query"] = us_c32_cpu

        id_c16_cpu, qps_c16_cpu, us_c16_cpu = _median_qps_run(
            lambda: carat_fp16.search_cpu(q1, topk=100, nprobe=nprobe, num_threads=n_threads)[1], nq, repeats=3
        )
        r_c16_cpu = evaluate_retrieval(id_c16_cpu, **eval_kw)
        r_c16_cpu["cpu_qps"] = qps_c16_cpu
        r_c16_cpu["cpu_us_per_query"] = us_c16_cpu

        id_c32_gpu, qps_c32_gpu, us_c32_gpu = _median_qps_run(
            lambda: carat_fp32.search(q1, topk=100, nprobe=nprobe)[1], nq, repeats=3
        )
        r_c32_gpu = evaluate_retrieval(id_c32_gpu, **eval_kw)
        r_c32_gpu["gpu_qps"] = qps_c32_gpu
        r_c32_gpu["gpu_us_per_query"] = us_c32_gpu

        id_c16_gpu, qps_c16_gpu, us_c16_gpu = _median_qps_run(
            lambda: carat_fp16.search(q1, topk=100, nprobe=nprobe)[1], nq, repeats=3
        )
        r_c16_gpu = evaluate_retrieval(id_c16_gpu, **eval_kw)
        r_c16_gpu["gpu_qps"] = qps_c16_gpu
        r_c16_gpu["gpu_us_per_query"] = us_c16_gpu

        sweeps[str(nprobe)] = {
            "Legacy_384D_PQ": r_leg,
            "Full_Reindex_1024D_Oracle": r_ora,
            "Query_Rect_Procrustes": r_pr,
            "Query_Ridge_Linear": r_ri,
            "Drift_Adapter_MLP": r_ml,
            "DMR_Rebuild": r_dm,
            "CARAT_PQ_CPU_FP32": r_c32_cpu,
            "CARAT_PQ_CPU_FP16": r_c16_cpu,
            "CARAT_PQ_GPU_FP32": r_c32_gpu,
            "CARAT_PQ_GPU_FP16": r_c16_gpu,
        }
        print(
            f"  [NQ-1M BGE nprobe={nprobe:2d}] Legacy={r_leg['NDCG@10']:5.2f}% | Oracle={r_ora['NDCG@10']:5.2f}% | "
            f"Proc={r_pr['NDCG@10']:5.2f}% (FAISS={r_pr['cpu_qps_faiss_l2']:5.0f} / Cos={r_pr['cpu_qps_cosine_openmp']:5.0f} QPS) | "
            f"Ridge={r_ri['NDCG@10']:5.2f}% | Drift={r_ml['NDCG@10']:5.2f}% | DMR={r_dm['NDCG@10']:5.2f}% | "
            f"CARAT-FP32={r_c32_cpu['NDCG@10']:5.2f}% (Hit@100={r_c32_cpu['R@100']:5.2f}%, {r_c32_cpu['cpu_qps']:5.0f} CPU / {r_c32_gpu['gpu_qps']:5.0f} GPU QPS) | "
            f"CARAT-FP16={r_c16_cpu['NDCG@10']:5.2f}% ({r_c16_cpu['cpu_qps']:5.0f} CPU QPS)"
        )

    del cos_ora, cos_dmr
    cpu_breakdown_16 = carat_fp32.profile_cpu_breakdown(q1, topk=100, nprobe=16, num_threads=n_threads)

    # Evaluate asymmetric-prefix E5-large-1024 upgrade on the same frozen 1,000,000-passage NQ-1M index
    z1_e5, q1_e5 = get_or_extract_nq1m_e5_cal_and_queries(cal_idx, 1_000_000)
    pr_e5 = fit_rectangular_procrustes_q2l(z0_hat_cal, z1_e5)
    q_pr_e5 = apply_procrustes_q2l(q1_e5, pr_e5)
    ri_e5 = fit_ridge_linear_q2l(z0_hat_cal, z1_e5, ridge=1e-2)
    q_ri_e5 = apply_linear_map(q1_e5, ri_e5)
    ml_e5 = fit_drift_adapter_mlp(z1_e5, z0_hat_cal, device="cuda")
    q_ml_e5 = apply_mlp_adapter(q1_e5, ml_e5)
    snap_dmr_e5, dmr_e5_stats = run_dmr_rebuild_baseline(
        snap0, z0_cal, z1_e5, nlist=1024, M_new=64, use_opq=True, device="cuda"
    )
    cos_dmr_e5 = CARATPQTransport.from_legacy_identity_gpu(snap_dmr_e5, use_norm_lut=True, device="cuda")
    ca_e5_32 = CARATPQTransport(_build_cfg(norm_lut_dtype="fp32"), device="cuda").fit(snap0, z0_cal, z1_e5)
    ca_e5_16 = CARATPQTransport(_build_cfg(norm_lut_dtype="fp16"), device="cuda").fit(snap0, z0_cal, z1_e5)

    # Explicit warmup for E5-large sweeps (eliminating cold-start anomaly at nprobe=8)
    snap0.search_legacy_faiss(q_pr_e5[:128], topk=100, nprobe=16)
    cos0.search_cpu(q_pr_e5[:128], topk=100, nprobe=16, num_threads=n_threads)
    ca_e5_32.search_cpu(q1_e5[:128], topk=100, nprobe=16, num_threads=n_threads)
    ca_e5_16.search_cpu(q1_e5[:128], topk=100, nprobe=16, num_threads=n_threads)
    ca_e5_32.search(q1_e5[:128], topk=100, nprobe=16)

    sweeps_e5: Dict[str, Any] = {}
    for nprobe in [8, 16, 32, 64]:
        id_pe_l2, qps_pe_l2, us_pe_l2 = _median_qps_run(
            lambda: snap0.search_legacy_faiss(q_pr_e5, topk=100, nprobe=nprobe)[1], nq, repeats=3
        )
        r_pe_l2 = evaluate_retrieval(id_pe_l2, **eval_kw)

        id_pe_cos, qps_pe_cos, us_pe_cos = _median_qps_run(
            lambda: cos0.search_cpu(q_pr_e5, topk=100, nprobe=nprobe, num_threads=n_threads)[1], nq, repeats=3
        )
        r_pe = evaluate_retrieval(id_pe_cos, **eval_kw)
        r_pe["NDCG@10_l2"] = r_pe_l2["NDCG@10"]
        r_pe["cpu_qps"] = qps_pe_l2
        r_pe["cpu_qps_faiss_l2"] = qps_pe_l2
        r_pe["cpu_qps_cosine_openmp"] = qps_pe_cos
        r_pe["cpu_us_per_query"] = us_pe_l2
        r_pe["cpu_us_per_query_cosine"] = us_pe_cos

        r_re = evaluate_retrieval(cos0.search(q_ri_e5, topk=100, nprobe=nprobe)[1], **eval_kw)
        r_me = evaluate_retrieval(cos0.search(q_ml_e5, topk=100, nprobe=nprobe)[1], **eval_kw)
        r_de = evaluate_retrieval(cos_dmr_e5.search(q1_e5, topk=100, nprobe=nprobe)[1], **eval_kw)

        id_ce32, qps_ce32, us_ce32 = _median_qps_run(
            lambda: ca_e5_32.search_cpu(q1_e5, topk=100, nprobe=nprobe, num_threads=n_threads)[1], nq, repeats=3
        )
        r_ce32 = evaluate_retrieval(id_ce32, **eval_kw)
        r_ce32["cpu_qps"] = qps_ce32
        r_ce32["cpu_us_per_query"] = us_ce32

        id_ce16, qps_ce16, us_ce16 = _median_qps_run(
            lambda: ca_e5_16.search_cpu(q1_e5, topk=100, nprobe=nprobe, num_threads=n_threads)[1], nq, repeats=3
        )
        r_ce16 = evaluate_retrieval(id_ce16, **eval_kw)
        r_ce16["cpu_qps"] = qps_ce16
        r_ce16["cpu_us_per_query"] = us_ce16

        id_ceg, qps_ceg, us_ceg = _median_qps_run(
            lambda: ca_e5_32.search(q1_e5, topk=100, nprobe=nprobe)[1], nq, repeats=3
        )
        r_ceg = evaluate_retrieval(id_ceg, **eval_kw)
        r_ceg["gpu_qps"] = qps_ceg
        r_ceg["gpu_us_per_query"] = us_ceg

        sweeps_e5[str(nprobe)] = {
            "Query_Rect_Procrustes": r_pe,
            "Query_Ridge_Linear": r_re,
            "Drift_Adapter_MLP": r_me,
            "DMR_Rebuild": r_de,
            "CARAT_PQ_CPU_FP32": r_ce32,
            "CARAT_PQ_CPU_FP16": r_ce16,
            "CARAT_PQ_GPU_FP32": r_ceg,
        }
        print(
            f"  [NQ-1M E5-large nprobe={nprobe:2d}] Proc={r_pe['NDCG@10']:5.2f}% (FAISS={r_pe['cpu_qps_faiss_l2']:5.0f} / Cos={r_pe['cpu_qps_cosine_openmp']:5.0f} QPS) | "
            f"Ridge={r_re['NDCG@10']:5.2f}% | Drift={r_me['NDCG@10']:5.2f}% | DMR={r_de['NDCG@10']:5.2f}% | "
            f"CARAT-FP32={r_ce32['NDCG@10']:5.2f}% (Hit@100={r_ce32['R@100']:5.2f}%, {r_ce32['cpu_qps']:5.0f} CPU / {r_ceg['gpu_qps']:5.0f} GPU QPS) | "
            f"CARAT-FP16={r_ce16['NDCG@10']:5.2f}% ({r_ce16['cpu_qps']:5.0f} CPU QPS)"
        )

    del cos0, cos_dmr_e5
    cal_10k_enc_s = float(enc_t["bge_large_cal_10k_encode_seconds"])
    ora_total_s = float(enc_t["bge_large_1024_1m_reencode_seconds"] + ora_gpu_index_build_s)
    bge_fit_s = float(carat_fp32.fit_stats["fit_seconds"])
    e5_fit_s = float(ca_e5_32.fit_stats["fit_seconds"])
    bge_e2e_s = cal_10k_enc_s + bge_fit_s
    e5_e2e_s = cal_10k_enc_s + e5_fit_s

    return {
        "meta": {
            "dataset": "BEIR_NaturalQuestions_1M_Real",
            "n_corpus_real_passages": 1_000_000,
            "synthetic_distractors": 0,
            "n_queries": int(nq),
            "n_cal": int(z0_cal.shape[0]),
            "d0": 384,
            "d1": 1024,
            "nlist": 1024,
            "M_old": 48,
            "omp_num_threads": n_threads,
            "query_batch_size": int(nq),
            "legacy_pq_codes_mb": float(snap0.compressed_code_bytes / (1024.0 ** 2)),
            "raw_384d_fp32_gb": float((1_000_000 * 384 * 4) / (1024.0 ** 3)),
            "raw_1024d_fp32_gb": float((1_000_000 * 1024 * 4) / (1024.0 ** 3)),
            "encode_timings": enc_t,
            "oracle_gpu_opq_build_seconds": ora_gpu_index_build_s,
            "oracle_total_migration_seconds": ora_total_s,
            "dmr_rebuild_seconds": float(dmr_stats["dmr_total_downtime_seconds"]),
            "dmr_end_to_end_migration_seconds": float(cal_10k_enc_s + dmr_stats["dmr_total_downtime_seconds"]),
            "dmr_e5_rebuild_seconds": float(dmr_e5_stats["dmr_total_downtime_seconds"]),
            "carat_bge_end_to_end_migration_seconds": bge_e2e_s,
            "carat_bge_end_to_end_speedup_vs_oracle": float(ora_total_s / bge_e2e_s),
            "carat_bge_solver_only_speedup_vs_oracle": float(ora_total_s / bge_fit_s),
            "carat_e5_end_to_end_migration_seconds": e5_e2e_s,
            "carat_e5_end_to_end_speedup_vs_oracle": float(ora_total_s / e5_e2e_s),
            "carat_fit_stats_fp32": carat_fp32.fit_stats,
            "carat_fit_stats_fp16": carat_fp16.fit_stats,
            "carat_e5_fit_stats_fp32": ca_e5_32.fit_stats,
            "natural_voronoi_cluster_skew": skew_stats,
            "cpu_stage_breakdown_nprobe16": cpu_breakdown_16,
        },
        "nprobe_sweeps_bge_large": sweeps,
        "nprobe_sweeps_e5_large": sweeps_e5,
    }


# ==============================================================================
# PART 3: Continuous 4-Hyperparameter Sensitivity Plateau Sweeps
# ==============================================================================
def run_part3_hyperparam_sensitivity() -> Dict[str, Any]:
    print("\n================ PART 3: CONTINUOUS HYPERPARAMETER SENSITIVITY PLATEAU SWEEPS ================")
    sop_meta = np.load(CACHE_ALL / "sop" / "metadata.npz")
    sop_b16 = np.load(CACHE_ALL / "sop" / "clip_b16.npz")
    sop_sig = np.load(CACHE_ALL / "sop" / "siglip2_b16.npz")
    tgal_mask = sop_meta["test_mask_gal"]
    tqry_idx = np.where(sop_meta["test_mask_qry"])[0][:5000]
    cal_pool = np.where(sop_meta["cal_mask_gal"])[0]
    rng = np.random.default_rng(42)
    cal_10k = rng.choice(cal_pool, size=10000, replace=False)

    snap_sop = build_faiss_ivfpq_snapshot(
        sop_b16["gallery_all"][tgal_mask], nlist=512, M=64, nbits=8, use_opq=True, backend="gpu",
        cache_path=IDX_CACHE_ROOT / "sop80k_clipb16_ivf512_opq64.faiss",
    )
    z0_sop, z1_sop = sop_b16["gallery_all"][cal_10k], sop_sig["gallery_all"][cal_10k]
    q1_sop = sop_sig["query_all"][tqry_idx]
    ekw_sop = dict(query_labels=sop_meta["qry_cls"][tqry_idx], gallery_labels=sop_meta["gal_cls"][tgal_mask], map_k=100)

    _, _, gt_fiqa, cal_fiqa = load_beir_corpus_and_test_queries("fiqa")
    bm_fiqa = np.load(BEIR_CACHE_ROOT / "fiqa" / "minilm_l6_384.npz")
    bl_fiqa = np.load(BEIR_CACHE_ROOT / "fiqa" / "bge_large_1024.npz")
    snap_fiqa = build_faiss_ivfpq_snapshot(
        bm_fiqa["corpus"], nlist=128, M=48, nbits=8, use_opq=True, backend="gpu",
        cache_path=IDX_CACHE_ROOT / "beir_fiqa_minilm_l6_384_ivf128_opq48.faiss",
    )
    z0_fq, z1_fq = bm_fiqa["corpus"][cal_fiqa], bl_fiqa["corpus"][cal_fiqa]
    q1_fq = bl_fiqa["query"]
    ekw_fq = dict(gt_positives=gt_fiqa, map_k=100)

    # Compute fixed symmetric Cosine Procrustes baselines for reference lines
    cos_sop_hp = CARATPQTransport.from_legacy_identity_gpu(snap_sop, use_norm_lut=True, device="cuda")
    cos_fq_hp = CARATPQTransport.from_legacy_identity_gpu(snap_fiqa, use_norm_lut=True, device="cuda")
    _, _, z0_sop_hat = snap_sop.quantize_external_vectors(z0_sop)
    _, _, z0_fq_hat = snap_fiqa.quantize_external_vectors(z0_fq)
    pr_sop = evaluate_retrieval(
        cos_sop_hp.search(apply_procrustes_q2l(q1_sop, fit_rectangular_procrustes_q2l(z0_sop_hat, z1_sop)), 100, 16)[1],
        **ekw_sop,
    )["mAP@100"]
    pr_fq = evaluate_retrieval(
        cos_fq_hp.search(apply_procrustes_q2l(q1_fq, fit_rectangular_procrustes_q2l(z0_fq_hat, z1_fq)), 100, 16)[1],
        **ekw_fq,
    )["NDCG@10"]
    del cos_sop_hp, cos_fq_hp

    grids = {
        "lambda_pq": [0.0, 0.10, 0.25, 0.50, 1.00, 2.00],
        "bias_laplacian": [0.0, 2.0, 6.0, 12.0, 24.0, 48.0],
        "cov_shrinkage": [0.05, 0.15, 0.25, 0.35, 0.50, 0.70],
        "polar_gamma": [0.0, 0.15, 0.25, 0.35, 0.50, 0.75],
    }
    res: Dict[str, Any] = {
        "baselines": {"SOP_Procrustes_mAP100": pr_sop, "FiQA_Procrustes_NDCG10": pr_fq},
        "sweeps": {},
    }
    for pname, vals in grids.items():
        res["sweeps"][pname] = []
        for v in vals:
            kw = {pname: float(v)}
            ca_s = CARATPQTransport(_build_cfg(**kw), device="cuda").fit(snap_sop, z0_sop, z1_sop)
            m_s = evaluate_retrieval(ca_s.search(q1_sop, 100, 16)[1], **ekw_sop)
            ca_f = CARATPQTransport(_build_cfg(**kw), device="cuda").fit(snap_fiqa, z0_fq, z1_fq)
            m_f = evaluate_retrieval(ca_f.search(q1_fq, 100, 16)[1], **ekw_fq)
            entry = {
                "value": float(v),
                "SOP_mAP100": m_s["mAP@100"],
                "SOP_R1": m_s["R@1"],
                "FiQA_NDCG10": m_f["NDCG@10"],
                "FiQA_R100": m_f["R@100"],
            }
            res["sweeps"][pname].append(entry)
            print(f"  [{pname}={v:5.2f}] SOP mAP@100={m_s['mAP@100']:5.2f}% (R@1={m_s['R@1']:5.2f}%) | FiQA NDCG@10={m_f['NDCG@10']:5.2f}% (R@100={m_f['R@100']:5.2f}%)")
    return res


# ==============================================================================
# PART 4: Cross-Domain / Out-of-Distribution (OOD) Unlabeled Calibration Stress Test
# ==============================================================================
def _eval_cal_pair(snap0, z0_c, z1_c, q1, eval_kw, nprobe: int = 16) -> Dict[str, Any]:
    cos_ood = CARATPQTransport.from_legacy_identity_gpu(snap0, use_norm_lut=True, device="cuda")
    _, _, z0_c_hat = snap0.quantize_external_vectors(z0_c)
    pr = fit_rectangular_procrustes_q2l(z0_c_hat, z1_c)
    ri = fit_ridge_linear_q2l(z0_c_hat, z1_c, ridge=1e-2)
    ml = fit_drift_adapter_mlp(z1_c, z0_c_hat, device="cuda")
    ca = CARATPQTransport(_build_cfg(), device="cuda").fit(snap0, z0_c, z1_c)
    res_d = {
        "Rect_Procrustes": evaluate_retrieval(cos_ood.search(apply_procrustes_q2l(q1, pr), 100, nprobe)[1], **eval_kw),
        "Query_Ridge": evaluate_retrieval(cos_ood.search(apply_linear_map(q1, ri), 100, nprobe)[1], **eval_kw),
        "Drift_Adapter_MLP": evaluate_retrieval(cos_ood.search(apply_mlp_adapter(q1, ml), 100, nprobe)[1], **eval_kw),
        "CARAT_PQ": evaluate_retrieval(ca.search(q1, 100, nprobe)[1], **eval_kw),
    }
    del cos_ood
    return res_d


def run_part4_ood_calibration() -> Dict[str, Any]:
    print("\n================ PART 4: CROSS-DOMAIN / OOD UNLABELED CALIBRATION STRESS TEST ================")
    out: Dict[str, Any] = {}

    # Load Text caches: FiQA target index, calibrated on SCIDOCS (scientific) or Quora (short questions)
    _, _, gt_fiqa, cal_fiqa = load_beir_corpus_and_test_queries("fiqa")
    bm_fq = np.load(BEIR_CACHE_ROOT / "fiqa" / "minilm_l6_384.npz")
    bl_fq = np.load(BEIR_CACHE_ROOT / "fiqa" / "bge_large_1024.npz")
    be_fq = np.load(BEIR_CACHE_ROOT / "fiqa" / "e5_large_1024.npz")
    snap_fq = build_faiss_ivfpq_snapshot(
        bm_fq["corpus"], nlist=128, M=48, nbits=8, use_opq=True, backend="gpu",
        cache_path=IDX_CACHE_ROOT / "beir_fiqa_minilm_l6_384_ivf128_opq48.faiss",
    )
    ekw_fq = dict(gt_positives=gt_fiqa, map_k=100)

    _, _, _, cal_sci = load_beir_corpus_and_test_queries("scidocs")
    bm_sci = np.load(BEIR_CACHE_ROOT / "scidocs" / "minilm_l6_384.npz")
    bl_sci = np.load(BEIR_CACHE_ROOT / "scidocs" / "bge_large_1024.npz")
    be_sci_bundles, _, _ = get_or_extract_beir_embeddings("scidocs", ["e5_large_1024"])
    be_sci = be_sci_bundles["e5_large_1024"]

    _, _, _, cal_quo = load_beir_corpus_and_test_queries("quora")
    bm_quo = np.load(BEIR_CACHE_ROOT / "quora" / "minilm_l6_384.npz")
    bl_quo = np.load(BEIR_CACHE_ROOT / "quora" / "bge_large_1024.npz")

    # 1. FiQA (MiniLM -> BGE-large): In-Domain vs OOD SCIDOCS vs OOD Quora
    out["FiQA_BGELarge_InDomain"] = _eval_cal_pair(snap_fq, bm_fq["corpus"][cal_fiqa], bl_fq["corpus"][cal_fiqa], bl_fq["query"], ekw_fq)
    out["FiQA_BGELarge_OOD_from_SCIDOCS"] = _eval_cal_pair(snap_fq, bm_sci["corpus"][cal_sci[:5000]], bl_sci["corpus"][cal_sci[:5000]], bl_fq["query"], ekw_fq)
    out["FiQA_BGELarge_OOD_from_Quora"] = _eval_cal_pair(snap_fq, bm_quo["corpus"][cal_quo[:5000]], bl_quo["corpus"][cal_quo[:5000]], bl_fq["query"], ekw_fq)

    # 2. FiQA (MiniLM -> E5-large asymmetric prefix): In-Domain vs OOD SCIDOCS
    out["FiQA_E5Large_InDomain"] = _eval_cal_pair(snap_fq, bm_fq["corpus"][cal_fiqa], be_fq["corpus"][cal_fiqa], be_fq["query"], ekw_fq)
    out["FiQA_E5Large_OOD_from_SCIDOCS"] = _eval_cal_pair(snap_fq, bm_sci["corpus"][cal_sci[:5000]], be_sci["corpus"][cal_sci[:5000]], be_fq["query"], ekw_fq)

    # 3. SOP 80k E-Commerce Open-Set calibrated strictly on DomainNet Art/Sketch/Clipart (2,180 images)
    dn_b16 = np.load(CACHE_ALL / "domainnet" / "clip_b16.npz")
    dn_sig = np.load(CACHE_ALL / "domainnet" / "siglip2_b16.npz")
    sop_meta = np.load(CACHE_ALL / "sop" / "metadata.npz")
    sop_b16 = np.load(CACHE_ALL / "sop" / "clip_b16.npz")
    sop_sig = np.load(CACHE_ALL / "sop" / "siglip2_b16.npz")
    tgal_mask = sop_meta["test_mask_gal"]
    tqry_idx = np.where(sop_meta["test_mask_qry"])[0][:5000]
    cal_sop = np.random.default_rng(42).choice(np.where(sop_meta["cal_mask_gal"])[0], size=10000, replace=False)
    snap_sop = build_faiss_ivfpq_snapshot(
        sop_b16["gallery_all"][tgal_mask], nlist=512, M=64, nbits=8, use_opq=True, backend="gpu",
        cache_path=IDX_CACHE_ROOT / "sop80k_clipb16_ivf512_opq64.faiss",
    )
    ekw_sop = dict(query_labels=sop_meta["qry_cls"][tqry_idx], gallery_labels=sop_meta["gal_cls"][tgal_mask], map_k=100)
    out["SOP80k_SigLIP2_InDomain"] = _eval_cal_pair(snap_sop, sop_b16["gallery_all"][cal_sop], sop_sig["gallery_all"][cal_sop], sop_sig["query_all"][tqry_idx], ekw_sop)
    out["SOP80k_SigLIP2_OOD_from_DomainNet"] = _eval_cal_pair(snap_sop, dn_b16["cal"], dn_sig["cal"], sop_sig["query_all"][tqry_idx], ekw_sop)

    # 4. MSCOCO 23.1k Zero-Shot Cross-Modal T2I calibrated strictly on SOP isolated product photos (zero scenes, zero text)
    coco_meta = np.load(CACHE_ALL / "mscoco5k" / "metadata.npz")
    coco_b16 = np.load(CACHE_ALL / "mscoco5k" / "clip_b16.npz")
    coco_sig = np.load(CACHE_ALL / "mscoco5k" / "siglip2_b16.npz")
    g0_t2i = np.concatenate([coco_b16["gal_img"], dn_b16["gallery"]], axis=0)
    snap_t2i = build_faiss_ivfpq_snapshot(
        g0_t2i, nlist=128, M=64, nbits=8, use_opq=True, backend="gpu",
        cache_path=IDX_CACHE_ROOT / "mscoco23k_clipb16_ivf128_opq64.faiss",
    )
    z0_t2i_in = np.concatenate([coco_b16["cal_img"], dn_b16["cal"]], axis=0)
    z1_t2i_in = np.concatenate([coco_sig["cal_img"], dn_sig["cal"]], axis=0)
    gt_t2i = [{int(gid)} for gid in coco_meta["caption_to_gal_id"]]
    ekw_t2i = dict(gt_positives=gt_t2i, map_k=100)
    out["MSCOCO_T2I_InDomain"] = _eval_cal_pair(snap_t2i, z0_t2i_in, z1_t2i_in, coco_sig["qry_txt"], ekw_t2i)
    out["MSCOCO_T2I_OOD_from_SOP_Products"] = _eval_cal_pair(snap_t2i, sop_b16["gallery_all"][cal_sop[:5000]], sop_sig["gallery_all"][cal_sop[:5000]], coco_sig["qry_txt"], ekw_t2i)

    for k, v in out.items():
        metric_k = "NDCG@10" if "FiQA" in k else "mAP@100"
        print(
            f"  [{k:36s}] ({metric_k}) Proc={v['Rect_Procrustes'][metric_k]:5.2f}% | "
            f"Ridge={v['Query_Ridge'][metric_k]:5.2f}% | Drift={v['Drift_Adapter_MLP'][metric_k]:5.2f}% | "
            f"CARAT-PQ={v['CARAT_PQ'][metric_k]:5.2f}%"
        )
    return out


# ==============================================================================
# PART 5: 10M Hardware FP16 Static Norm LUT Parity & Offline/Online Breakdown
# ==============================================================================
def run_part5_10m_fp16_and_profiling() -> Dict[str, Any]:
    print("\n================ PART 5: 10M HARDWARE FP16 NORM LUT PARITY & MICROSECOND PROFILING ================")
    n_threads = int(os.environ.get("CARAT_OMP_THREADS", "20") or "20")
    dn_meta = np.load(CACHE_ALL / "domainnet" / "metadata.npz")
    dn_b16 = np.load(CACHE_ALL / "domainnet" / "clip_b16.npz")
    dn_sig = np.load(CACHE_ALL / "domainnet" / "siglip2_b16.npz")
    sop_meta = np.load(CACHE_ALL / "sop" / "metadata.npz")
    sop_b16 = np.load(CACHE_ALL / "sop" / "clip_b16.npz")
    sop_sig = np.load(CACHE_ALL / "sop" / "siglip2_b16.npz")
    coco_b16 = np.load(CACHE_ALL / "mscoco5k" / "clip_b16.npz")
    coco_sig = np.load(CACHE_ALL / "mscoco5k" / "siglip2_b16.npz")

    from benchmarks.run_10m_production_and_stats import build_or_load_10m_streaming_snapshot

    tgal_mask = sop_meta["test_mask_gal"]
    real_base = np.concatenate([coco_b16["gal_img"], dn_b16["gallery"], sop_b16["gallery_all"][tgal_mask]], axis=0)
    snap_10m = build_or_load_10m_streaming_snapshot(real_base, n_target=10_000_000, nlist=4096, M=64)
    del real_base

    n_target = 10_000_000
    n_coco_g = coco_b16["gal_img"].shape[0]
    n_dn_g = dn_b16["gallery"].shape[0]
    gal_labels_10m = np.full((n_target,), -1, dtype=np.int32)
    gal_labels_10m[n_coco_g : n_coco_g + n_dn_g] = dn_meta["gallery_labels"]
    eval_dn = dict(query_labels=dn_meta["query_labels"], gallery_labels=gal_labels_10m, map_k=100)

    rng = np.random.default_rng(2026)
    cal_sop_idx = rng.choice(np.where(sop_meta["cal_mask_gal"])[0], size=4000, replace=False)
    z0_cal = np.concatenate([coco_b16["cal_img"], dn_b16["cal"], sop_b16["gallery_all"][cal_sop_idx]], axis=0)
    z1_cal = np.concatenate([coco_sig["cal_img"], dn_sig["cal"], sop_sig["gallery_all"][cal_sop_idx]], axis=0)
    q1_vis = dn_sig["query"]
    nq_v = q1_vis.shape[0]

    tr32 = CARATPQTransport(_build_cfg(norm_lut_dtype="fp32"), device="cuda").fit(snap_10m, z0_cal, z1_cal)
    tr16 = CARATPQTransport(_build_cfg(norm_lut_dtype="fp16"), device="cuda").fit(snap_10m, z0_cal, z1_cal)

    # Warmup
    tr32.search_cpu(q1_vis[:64], 100, 8, num_threads=n_threads)
    tr16.search_cpu(q1_vis[:64], 100, 8, num_threads=n_threads)
    tr32.search(q1_vis[:64], 100, 8)
    tr16.search(q1_vis[:64], 100, 8)

    id32_cpu, qps32_cpu, _ = _median_qps_run(
        lambda: tr32.search_cpu(q1_vis, 100, 8, num_threads=n_threads)[1], nq_v, repeats=5
    )
    id16_cpu, qps16_cpu, _ = _median_qps_run(
        lambda: tr16.search_cpu(q1_vis, 100, 8, num_threads=n_threads)[1], nq_v, repeats=5
    )
    id32_gpu, qps32_gpu, _ = _median_qps_run(
        lambda: tr32.search(q1_vis, 100, 8)[1], nq_v, repeats=5
    )
    id16_gpu, qps16_gpu, _ = _median_qps_run(
        lambda: tr16.search(q1_vis, 100, 8)[1], nq_v, repeats=5
    )

    r32_cpu = evaluate_retrieval(id32_cpu, **eval_dn)
    r16_cpu = evaluate_retrieval(id16_cpu, **eval_dn)
    r32_gpu = evaluate_retrieval(id32_gpu, **eval_dn)
    r16_gpu = evaluate_retrieval(id16_gpu, **eval_dn)

    cpu_prof_nprobe = {}
    for np_k in [8, 16, 32]:
        cpu_prof_nprobe[str(np_k)] = tr32.profile_cpu_breakdown(q1_vis, topk=100, nprobe=np_k, num_threads=n_threads)

    res = {
        "10m_fp32_vs_fp16_nprobe8": {
            "fp32_metadata_mb": tr32.fit_stats["metadata_mb_active"],
            "fp16_metadata_mb": tr16.fit_stats["metadata_mb_active"],
            "memory_reduction_pct": float(100.0 * (1.0 - tr16.fit_stats["metadata_mb_active"] / tr32.fit_stats["metadata_mb_active"])),
            "fp32_cpu_mAP100": r32_cpu["mAP@100"],
            "fp16_cpu_mAP100": r16_cpu["mAP@100"],
            "abs_mAP_diff_cpu": abs(r32_cpu["mAP@100"] - r16_cpu["mAP@100"]),
            "fp32_cpu_qps": qps32_cpu,
            "fp16_cpu_qps": qps16_cpu,
            "fp32_gpu_mAP100": r32_gpu["mAP@100"],
            "fp16_gpu_mAP100": r16_gpu["mAP@100"],
            "fp32_gpu_qps": qps32_gpu,
            "fp16_gpu_qps": qps16_gpu,
        },
        "10m_offline_calibration_breakdown": {
            "total_fit_seconds": tr32.fit_stats["fit_seconds"],
            "stage1_polar_svd_seconds": tr32.fit_stats["stage1_polar_seconds"],
            "stage2_voronoi_laplacian_seconds": tr32.fit_stats["stage2_laplacian_seconds"],
            "stage3_shared_norm_lut_seconds": tr32.fit_stats["stage3_norm_lut_seconds"],
        },
        "10m_online_cpu_stage_breakdown": cpu_prof_nprobe,
    }
    print(
        f"  [10M FP32 vs FP16] RAM: {tr32.fit_stats['metadata_mb_active']:.1f} MiB -> {tr16.fit_stats['metadata_mb_active']:.1f} MiB | "
        f"mAP: {r32_cpu['mAP@100']:.4f}% vs {r16_cpu['mAP@100']:.4f}% (|diff|={abs(r32_cpu['mAP@100']-r16_cpu['mAP@100']):.4f}%) | "
        f"CPU QPS: {qps32_cpu:.0f} -> {qps16_cpu:.0f} | GPU QPS: {qps32_gpu:.0f} -> {qps16_gpu:.0f}"
    )
    for k, prf in cpu_prof_nprobe.items():
        print(
            f"  [10M CPU Profile nprobe={k:2s}] Total={prf['total_us_per_query']:6.1f} us | "
            f"Route={prf['route_us_per_query']:5.1f} us ({prf['route_pct']:4.1f}%) | "
            f"1-Table={prf['table_us_per_query']:5.1f} us ({prf['table_pct']:4.1f}%) | "
            f"Scan={prf['scan_us_per_query']:6.1f} us ({prf['scan_pct']:4.1f}%)"
        )
    return res


def _assert_all_finite(obj: Any, path: str = "root") -> None:
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        assert np.isfinite(obj), f"Non-finite value at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{i}]")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run specialized BEIR (NFCorpus/SciFact), 1M real Wikipedia (NQ-1M), FP16 norm LUT parity, OOD calibration, and 24-point plateau sweeps (Tables 2, 6, S-V & Figs. 4, S-3)."
    )
    parser.add_argument(
        "--parts",
        nargs="+",
        default=["beir_spec", "nq1m", "plateaus", "ood", "fp16"],
        choices=["beir_spec", "nq1m", "plateaus", "ood", "fp16"],
        help="Sub-evaluations to execute (default: all five parts).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=OUT_ROOT / "nq1m_fp16_ood_plateaus.json",
        help="Output JSON path.",
    )
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic random seed.")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional YAML hyperparameter preset file (e.g., configs/default.yaml).",
    )
    add_progress_args(parser)
    args = parser.parse_args()
    global ACTIVE_CONFIG_PATH
    if args.config is not None:
        CARATPQConfig.from_yaml(args.config)
        ACTIVE_CONFIG_PATH = args.config
        import benchmarks.run_beir_rag_and_hybrid as _beir_mod

        _beir_mod.ACTIVE_CONFIG_PATH = args.config
    seed_everything(args.seed)
    configure_cpu_threads(20)

    t_all = time.perf_counter()
    out_p = args.out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    existing: Dict[str, Any] = json.loads(out_p.read_text(encoding="utf-8")) if out_p.exists() else {}

    payload: Dict[str, Any] = {
        "provenance": collect_run_metadata(seed=args.seed, cwd=ROOT),
    }
    for k_prev in [
        "specialized_beir_domains",
        "continuous_hyperparam_sensitivity",
        "cross_domain_ood_calibration",
        "fp16_and_latency_breakdown",
        "nq_1m_real_text_benchmark",
    ]:
        if k_prev in existing:
            payload[k_prev] = existing[k_prev]

    needed_vis_ds: List[str] = []
    if "ood" in args.parts or "fp16" in args.parts:
        needed_vis_ds = ["domainnet", "sop", "mscoco5k"]
    elif "plateaus" in args.parts:
        needed_vis_ds = ["sop"]
    if needed_vis_ds:
        ensure_cached_visual_features(
            CACHE_ALL,
            needed_vis_ds,
            ["clip_b16", "siglip2_b16"],
            ROOT,
            caller="run_nq1m_fp16_ood_plateaus",
            no_tqdm=args.no_tqdm,
            log_interval=args.log_interval,
        )

    total_stages = len(args.parts)
    stage_i = 0

    if "beir_spec" in args.parts:
        stage_i += 1
        print_stage(stage_i, total_stages, "Specialized BEIR Domains (NFCorpus & SciFact)")
        reset_gpu_peak_mem()
        payload["specialized_beir_domains"] = run_part1_specialized_beir()

    if "plateaus" in args.parts:
        stage_i += 1
        print_stage(stage_i, total_stages, "24-Point Continuous Hyperparameter Sensitivity Plateaus")
        ensure_cached_visual_features(
            CACHE_ALL, ["sop"], ["clip_b16", "siglip2_b16"], ROOT,
            caller="run_nq1m_fp16_ood_plateaus:plateaus", no_tqdm=args.no_tqdm, log_interval=args.log_interval,
        )
        ensure_cached_beir_features(
            CACHE_ALL, "fiqa", ["minilm_l6_384", "bge_large_1024"], ROOT,
            caller="run_nq1m_fp16_ood_plateaus:plateaus", no_tqdm=args.no_tqdm, log_interval=args.log_interval,
        )
        reset_gpu_peak_mem()
        payload["continuous_hyperparam_sensitivity"] = run_part3_hyperparam_sensitivity()

    if "ood" in args.parts:
        stage_i += 1
        print_stage(stage_i, total_stages, "Cross-Domain Out-of-Distribution (OOD) Calibration Stress Tests")
        ensure_cached_visual_features(
            CACHE_ALL, ["domainnet", "sop", "mscoco5k"], ["clip_b16", "siglip2_b16"], ROOT,
            caller="run_nq1m_fp16_ood_plateaus:ood", no_tqdm=args.no_tqdm, log_interval=args.log_interval,
        )
        for ds_b, mods_b in [
            ("fiqa", ["minilm_l6_384", "bge_large_1024", "e5_large_1024"]),
            ("scidocs", ["minilm_l6_384", "bge_large_1024", "e5_large_1024"]),
            ("quora", ["minilm_l6_384", "bge_large_1024"]),
        ]:
            ensure_cached_beir_features(
                CACHE_ALL, ds_b, mods_b, ROOT,
                caller="run_nq1m_fp16_ood_plateaus:ood", no_tqdm=args.no_tqdm, log_interval=args.log_interval,
            )
        reset_gpu_peak_mem()
        payload["cross_domain_ood_calibration"] = run_part4_ood_calibration()

    if "fp16" in args.parts:
        stage_i += 1
        print_stage(stage_i, total_stages, "Hardware FP16 Static Norm LUT Parity & Stage Latency Profiling")
        ensure_cached_visual_features(
            CACHE_ALL, ["domainnet", "sop", "mscoco5k"], ["clip_b16", "siglip2_b16"], ROOT,
            caller="run_nq1m_fp16_ood_plateaus:fp16", no_tqdm=args.no_tqdm, log_interval=args.log_interval,
        )
        reset_gpu_peak_mem()
        payload["fp16_and_latency_breakdown"] = run_part5_10m_fp16_and_profiling()

    if "nq1m" in args.parts:
        stage_i += 1
        print_stage(stage_i, total_stages, "1,000,000-Passage Real Wikipedia RAG (BEIR NQ-1M)")
        reset_gpu_peak_mem()
        payload["nq_1m_real_text_benchmark"] = run_part2_1m_real_text_benchmark()

    payload["total_wall_seconds"] = float(time.perf_counter() - t_all)
    _assert_all_finite({k: v for k, v in payload.items() if k != "provenance"})
    out_p.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\n[NQ-1M / FP16 / OOD / Plateaus] Saved verified results to {out_p} in {payload['total_wall_seconds']:.1f}s")


if __name__ == "__main__":
    main()
