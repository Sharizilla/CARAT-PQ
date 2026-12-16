"""1,000,000-vector (1M) Dual-Track Apples-to-Apples Benchmark (CPU vs. CPU & GPU vs. GPU)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, Tuple

import faiss
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from carat_pq import (
    CARATPQConfig,
    CARATPQTransport,
    add_progress_args,
    build_faiss_ivfpq_snapshot,
    collect_run_metadata,
    configure_cpu_threads,
    ensure_cached_visual_features,
    evaluate_retrieval,
    print_stage,
    reset_gpu_peak_mem,
    seed_everything,
)
from carat_pq.baselines import apply_procrustes_q2l, fit_rectangular_procrustes_q2l

CACHE_ROOT = Path(os.environ.get("CARAT_CACHE_ROOT", str(ROOT / "cache")))
OUT_ROOT = Path(os.environ.get("CARAT_OUT_ROOT", str(ROOT / "outputs")))


def _time_batch_median(run_fn: Callable[[], np.ndarray], n_queries: int, repeats: int = 5) -> Tuple[np.ndarray, Dict[str, float]]:
    secs = []
    last_ids = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        last_ids = run_fn()
        secs.append(time.perf_counter() - t0)
    med_s = float(np.median(secs))
    qps_arr = np.array([n_queries / max(s, 1e-12) for s in secs], dtype=np.float64)
    assert last_ids is not None
    return last_ids, {
        "amortized_us_per_query": (med_s / max(n_queries, 1)) * 1e6,
        "us_per_query": (med_s / max(n_queries, 1)) * 1e6,
        "qps": float(np.median(qps_arr)),
        "qps_std": float(np.std(qps_arr, ddof=1)) if repeats > 1 else 0.0,
        "query_batch_size": int(n_queries),
    }


def _measure_single_query_latency(run_1q: Callable[[np.ndarray], Any], queries: np.ndarray, n_samples: int = 200) -> Dict[str, float]:
    k = min(n_samples, queries.shape[0])
    warmup_k = min(16, k)
    for i in range(warmup_k):
        _ = run_1q(queries[i : i + 1])
    lat_us = []
    for i in range(k):
        q_one = queries[i : i + 1]
        t0 = time.perf_counter()
        _ = run_1q(q_one)
        lat_us.append((time.perf_counter() - t0) * 1e6)
    arr = np.array(lat_us, dtype=np.float64)
    return {
        "single_query_median_us": float(np.median(arr)),
        "single_query_p95_us": float(np.percentile(arr, 95)),
    }


def _measure_faiss_single_query_1t(
    snap: Any,
    q_proc: np.ndarray,
    q_raw: np.ndarray,
    proc_params: Any,
    topk: int,
    nprobe: int,
    restore_threads: int,
    n_samples: int = 150,
) -> Dict[str, float]:
    """Measure symmetric 1-thread (faiss.omp_set_num_threads(1)) B=1 latency (both index-only and w/ online Procrustes projection)."""
    try:
        faiss.omp_set_num_threads(1)
        idx_only = _measure_single_query_latency(
            lambda q_one: snap.search_legacy_faiss(q_one, topk=topk, nprobe=nprobe),
            q_proc,
            n_samples=n_samples,
        )
        e2e = _measure_single_query_latency(
            lambda q_one: snap.search_legacy_faiss(apply_procrustes_q2l(q_one, proc_params), topk=topk, nprobe=nprobe),
            q_raw,
            n_samples=n_samples,
        )
    finally:
        faiss.omp_set_num_threads(int(restore_threads))
    return {
        **idx_only,
        "single_query_e2e_median_us": e2e["single_query_median_us"],
        "single_query_e2e_p95_us": e2e["single_query_p95_us"],
        "single_query_omp_threads": 1,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run 1,000,000-vector IVF1024-OPQ64 CPU vs. CPU and GPU vs. GPU dual-track benchmark (Table S-II)."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=OUT_ROOT / "dual_track_1m_benchmark.json",
        help="Output JSON path.",
    )
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic random seed.")
    parser.add_argument(
        "--refresh-b1-only",
        action="store_true",
        help="Re-measure only symmetric 1T vs. 1T B=1 unbatched CPU latencies into existing JSON.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional YAML hyperparameter preset file (e.g., configs/default.yaml).",
    )
    add_progress_args(parser)
    args = parser.parse_args()
    base_cfg = CARATPQConfig.from_yaml(args.config, routing_mode="native")
    seed_everything(args.seed)
    n_threads = configure_cpu_threads(1 if args.refresh_b1_only else 20)
    reset_gpu_peak_mem()
    ensure_cached_visual_features(
        CACHE_ROOT,
        ["domainnet", "sop", "mscoco5k"],
        ["clip_b16", "siglip2_b16"],
        ROOT,
        caller="run_1m_dual_track",
        no_tqdm=args.no_tqdm,
        log_interval=args.log_interval,
    )

    print_stage(1, 2, f"Loading 1M IVF1024-OPQ64 Index & Calibrating CARAT-PQ (OMP_NUM_THREADS={n_threads})")
    dn_meta = np.load(CACHE_ROOT / "domainnet" / "metadata.npz")
    dn_b16 = np.load(CACHE_ROOT / "domainnet" / "clip_b16.npz")
    dn_sig = np.load(CACHE_ROOT / "domainnet" / "siglip2_b16.npz")
    sop_meta = np.load(CACHE_ROOT / "sop" / "metadata.npz")
    sop_b16 = np.load(CACHE_ROOT / "sop" / "clip_b16.npz")
    sop_sig = np.load(CACHE_ROOT / "sop" / "siglip2_b16.npz")
    coco_b16 = np.load(CACHE_ROOT / "mscoco5k" / "clip_b16.npz")
    coco_sig = np.load(CACHE_ROOT / "mscoco5k" / "siglip2_b16.npz")

    tgal_mask = sop_meta["test_mask_gal"]
    cal_mask = sop_meta["cal_mask_gal"]
    sop_gal_test = sop_b16["gallery_all"][tgal_mask]

    n_target = 1_000_000
    n_coco_g = coco_b16["gal_img"].shape[0]
    n_dn_g = dn_b16["gallery"].shape[0]
    gal_labels_1m = np.full((n_target,), -1, dtype=np.int32)
    gal_labels_1m[n_coco_g : n_coco_g + n_dn_g] = dn_meta["gallery_labels"]

    idx_cache_file = CACHE_ROOT / "indices" / "1m_clipb16_ivf1024_opq64.faiss"
    rng = np.random.default_rng(2026)

    if idx_cache_file.exists():
        print(f"Loading cached 1M FAISS IVF1024-OPQ64 index from {idx_cache_file}...")
        dummy_g = np.empty((n_target, 512), dtype=np.float32)
        snap_1m = build_faiss_ivfpq_snapshot(
            dummy_g, nlist=1024, M=64, nbits=8, use_opq=True, cache_path=idx_cache_file
        )
        del dummy_g
        gpu_build_sec = snap_1m.build_seconds
        print(f"Loaded 1M index from disk cache in {gpu_build_sec:.4f}s")
    else:
        real_base = np.concatenate([coco_b16["gal_img"], dn_b16["gallery"], sop_gal_test], axis=0)
        n_synth = n_target - real_base.shape[0]
        mean_r = real_base.mean(axis=0).astype(np.float64)
        cov_r = np.cov((real_base - mean_r).T) + 1e-5 * np.eye(512)
        L_chol = np.linalg.cholesky(cov_r).astype(np.float32)
        z_noise = rng.standard_normal((n_synth, 512), dtype=np.float32)
        synth_vecs = z_noise @ L_chol.T + mean_r.astype(np.float32)[None, :]
        synth_vecs /= np.linalg.norm(synth_vecs, axis=1, keepdims=True)
        g0_1m = np.concatenate([real_base, synth_vecs], axis=0)
        del synth_vecs, z_noise, real_base

        print("Building 1M IVF1024-OPQ64 index on RTX 3090 via PyTorch CUDA builder...")
        snap_1m = build_faiss_ivfpq_snapshot(
            g0_1m, nlist=1024, M=64, nbits=8, use_opq=True, backend="gpu", cache_path=idx_cache_file
        )
        gpu_build_sec = snap_1m.build_seconds
        del g0_1m
        print(f"Built & cached 1M IVF1024-OPQ64 on GPU in {gpu_build_sec:.2f}s")

    cal_sop_idx = rng.choice(np.where(cal_mask)[0], size=4000, replace=False)
    z0_cal = np.concatenate([coco_b16["cal_img"], dn_b16["cal"], sop_b16["gallery_all"][cal_sop_idx]], axis=0)
    z1_cal = np.concatenate([coco_sig["cal_img"], dn_sig["cal"], sop_sig["gallery_all"][cal_sop_idx]], axis=0)
    _, _, z0_hat_cal = snap_1m.quantize_external_vectors(z0_cal)

    carat = CARATPQTransport(base_cfg, device="cuda").fit(
        snap_1m, z0_cal, z1_cal
    )
    legacy_gpu = CARATPQTransport.from_legacy_identity_gpu(snap_1m, use_norm_lut=True, device="cuda")

    proc_params = fit_rectangular_procrustes_q2l(z0_hat_cal, z1_cal)
    q0 = dn_b16["query"]
    q1 = dn_sig["query"]
    q1_proc = apply_procrustes_q2l(q1, proc_params)
    nq = q1.shape[0]
    eval_dn = dict(query_labels=dn_meta["query_labels"], gallery_labels=gal_labels_1m, map_k=100)

    # Warmup GPU & CPU kernels
    carat.search(q1[:64], topk=100, nprobe=8)
    carat.search_cpu(q1[:64], topk=100, nprobe=8, num_threads=n_threads)
    legacy_gpu.search_cpu(q1_proc[:64], topk=100, nprobe=8, num_threads=n_threads)
    snap_1m.search_legacy_faiss(q0[:64], topk=100, nprobe=8)

    out: Dict[str, Any] = {
        "provenance": collect_run_metadata(seed=args.seed, cwd=ROOT),
        "meta": {
            "n_total": n_target,
            "n_cal": int(z0_cal.shape[0]),
            "nlist": 1024,
            "M": 64,
            "omp_num_threads": n_threads,
            "query_batch_size": int(nq),
            "timing_repeats": 5,
            "gpu_opq_1m_build_or_load_seconds": gpu_build_sec,
            "carat_fit_seconds": carat.fit_stats["fit_seconds"],
            "metadata_mb_fp32": carat.fit_stats["metadata_mb_fp32"],
        },
        "tracks": {},
    }

    if args.refresh_b1_only and args.out.exists():
        out = json.loads(args.out.read_text(encoding="utf-8"))
        out["provenance"] = collect_run_metadata(seed=args.seed, cwd=ROOT)
        print_stage(2, 2, f"Refreshing 1M IVF1024-OPQ64 Symmetric 1T vs. 1T B=1 Latencies (N_samples=150)")
        for nprobe in [4, 8, 16, 32, 64]:
            lat1_fcpu = _measure_faiss_single_query_1t(
                snap_1m, q1_proc, q1, proc_params, topk=100, nprobe=nprobe, restore_threads=n_threads, n_samples=150
            )
            lat1_ccpu = {
                **_measure_single_query_latency(
                    lambda q_one: carat.search_cpu(q_one, topk=100, nprobe=nprobe, num_threads=1), q1, n_samples=150
                ),
                "single_query_omp_threads": 1,
            }
            tr_np = out["tracks"][str(nprobe)]
            tr_np["cpu_faiss_procrustes_l2"].update(lat1_fcpu)
            tr_np["cpu_faiss_procrustes"].update(lat1_fcpu)
            tr_np["cpu_carat_openmp"].update(lat1_ccpu)
            print(
                f"nprobe={nprobe:2d} | 1T B=1 Median: faiss-cpu={lat1_fcpu['single_query_median_us']:.1f} us "
                f"(w/ Proj={lat1_fcpu['single_query_e2e_median_us']:.1f} us) vs CARAT-PQ={lat1_ccpu['single_query_median_us']:.1f} us"
            )
        args.out.write_text(json.dumps(out, indent=2) + "\n")
        print(f"\nRefreshed 1T B=1 latencies in {args.out}")
        return

    print_stage(2, 2, f"Running 1M IVF1024-OPQ64 Dual-Track Sweep (N_q={nq}, 5-Run Median + Batch=1 Latency)")
    for nprobe in [4, 8, 16, 32, 64]:
        # Track 1A: Native faiss-cpu C++ (20 threads, precomputed L2 table active <= 64 MiB)
        id_fcpu_l2, t_fcpu_l2 = _time_batch_median(
            lambda: snap_1m.search_legacy_faiss(q1_proc, topk=100, nprobe=nprobe)[1], nq, repeats=5
        )
        res_fcpu_l2 = evaluate_retrieval(id_fcpu_l2, **eval_dn)
        lat1_fcpu = _measure_faiss_single_query_1t(
            snap_1m, q1_proc, q1, proc_params, topk=100, nprobe=nprobe, restore_threads=n_threads, n_samples=150
        )

        # Track 1A-Cos: Procrustes under symmetric Cosine Norm-LUT on identical C++17 OpenMP engine
        id_pcos, t_pcos = _time_batch_median(
            lambda: legacy_gpu.search_cpu(q1_proc, topk=100, nprobe=nprobe, num_threads=n_threads)[1], nq, repeats=5
        )
        res_pcos = evaluate_retrieval(id_pcos, **eval_dn)

        # Track 1B: CARAT-PQ C++17 AVX2+OpenMP CPU (20 threads) 512->768
        id_ccpu, t_ccpu = _time_batch_median(
            lambda: carat.search_cpu(q1, topk=100, nprobe=nprobe, num_threads=n_threads)[1], nq, repeats=5
        )
        res_ccpu = evaluate_retrieval(id_ccpu, **eval_dn)
        lat1_ccpu = {
            **_measure_single_query_latency(
                lambda q_one: carat.search_cpu(q_one, topk=100, nprobe=nprobe, num_threads=1), q1, n_samples=150
            ),
            "single_query_omp_threads": 1,
        }

        # Track 2A: Legacy Identity GPU CSR ADC (512->512, cosine norm LUT) on CUDA
        id_lgpu, t_lgpu = _time_batch_median(
            lambda: legacy_gpu.search(q0, topk=100, nprobe=nprobe)[1], nq, repeats=5
        )
        res_lgpu = evaluate_retrieval(id_lgpu, **eval_dn)

        # Track 2B: CARAT-PQ GPU CSR ADC (512->768) on CUDA
        id_cgpu, t_cgpu = _time_batch_median(
            lambda: carat.search(q1, topk=100, nprobe=nprobe)[1], nq, repeats=5
        )
        res_cgpu = evaluate_retrieval(id_cgpu, **eval_dn)

        map_diff = abs(res_ccpu["mAP@100"] - res_cgpu["mAP@100"])
        out["tracks"][str(nprobe)] = {
            "cpu_faiss_procrustes_l2": {
                "mAP@100": res_fcpu_l2["mAP@100"],
                "R@1": res_fcpu_l2["R@1"],
                **t_fcpu_l2,
                **lat1_fcpu,
            },
            "cpu_cosine_procrustes": {
                "mAP@100": res_pcos["mAP@100"],
                "R@1": res_pcos["R@1"],
                **t_pcos,
            },
            "cpu_faiss_procrustes": {
                "mAP@100": res_pcos["mAP@100"],
                "mAP@100_l2": res_fcpu_l2["mAP@100"],
                "R@1": res_pcos["R@1"],
                **t_fcpu_l2,
                **lat1_fcpu,
            },
            "cpu_carat_openmp": {
                "mAP@100": res_ccpu["mAP@100"],
                "R@1": res_ccpu["R@1"],
                **t_ccpu,
                **lat1_ccpu,
            },
            "gpu_legacy_512": {
                "mAP@100": res_lgpu["mAP@100"],
                "R@1": res_lgpu["R@1"],
                **t_lgpu,
            },
            "gpu_carat_cuda": {
                "mAP@100": res_cgpu["mAP@100"],
                "R@1": res_cgpu["R@1"],
                **t_cgpu,
            },
            "cpu_vs_gpu_map_abs_diff": map_diff,
        }
        print(
            f"nprobe={nprobe:2d} | "
            f"[CPU] Proc(Cos/L2): {res_pcos['mAP@100']:5.2f}%/{res_fcpu_l2['mAP@100']:5.2f}% ({t_fcpu_l2['qps']:6.0f} L2 QPS, 1q={lat1_fcpu['single_query_median_us']:.0f}us) vs "
            f"CARAT-CPU: {res_ccpu['mAP@100']:5.2f}% ({t_ccpu['qps']:6.0f} QPS, 1q={lat1_ccpu['single_query_median_us']:.0f}us) | "
            f"[GPU] Legacy: {res_lgpu['mAP@100']:5.2f}% ({t_lgpu['qps']:6.0f} QPS) vs "
            f"CARAT-GPU: {res_cgpu['mAP@100']:5.2f}% ({t_cgpu['qps']:6.0f} QPS) | diff={map_diff:.4f}%"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved dual-track benchmark to {args.out}")


if __name__ == "__main__":
    main()
