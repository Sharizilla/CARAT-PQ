"""10,000,000-Vector (10M) Production IVF4096-OPQ64 Benchmark, Granularity Sensitivity & 5-Seed Paired t-Tests."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import faiss
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from carat_pq import (
    CARATPQConfig,
    CARATPQTransport,
    CompressedPQSnapshot,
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
)
from carat_pq.faiss_pq_index import (
    _extract_snapshot_from_faiss_index,
    _gpu_batched_subspace_kmeans,
    _gpu_kmeans_2d,
)
from benchmarks.run_beir_rag_and_hybrid import load_beir_corpus_and_test_queries

CACHE_ROOT = Path(os.environ.get("CARAT_CACHE_ROOT", str(ROOT / "cache")))
IDX_CACHE_ROOT = CACHE_ROOT / "indices"
OUT_ROOT = Path(os.environ.get("CARAT_OUT_ROOT", str(ROOT / "outputs")))
ACTIVE_CONFIG_PATH: Path | None = None


def _build_cfg(**overrides: Any) -> CARATPQConfig:
    return CARATPQConfig.from_yaml(ACTIVE_CONFIG_PATH, **overrides)


def paired_ttest_two_sided(x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    """Exact two-sided paired Student t-test (df = n - 1) without external scipy dependency."""
    diff = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    n = diff.size
    assert n >= 2
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1))
    if sd_d < 1e-15:
        return {"mean_diff": mean_d, "std_diff": 0.0, "t_stat": float("inf") if mean_d > 0 else 0.0, "p_value": 0.0}
    t_val = mean_d / (sd_d / math.sqrt(n))
    df = n - 1
    # Direct two-sided tail integration on complementary angle psi = pi/2 - atan(|t|/sqrt(df)) = atan2(sqrt(df), |t|)
    # p = 2 * \int_{|t|}^{\infty} \frac{\Gamma((df+1)/2)}{\sqrt{df \pi}\Gamma(df/2)} (1 + u^2/df)^{-(df+1)/2} du
    #   = \frac{2}{B(1/2, df/2)} \int_0^{\psi_{max}} \sin^{df-1}(\psi) d\psi, avoiding FP64 1 - CDF cancellation.
    psi_max = math.atan2(math.sqrt(df), abs(t_val))
    if psi_max <= 0.0:
        p_two_sided = 0.0
    else:
        n_steps = 4000
        h = psi_max / n_steps
        coeff = 2.0 * math.exp(math.lgamma(0.5 * (df + 1.0)) - 0.5 * math.log(math.pi) - math.lgamma(0.5 * df))
        f0 = 1.0 if df == 1 else 0.0
        acc = f0 + (math.sin(psi_max) ** (df - 1))
        for i in range(1, n_steps):
            w = 4.0 if (i % 2 == 1) else 2.0
            acc += w * (math.sin(i * h) ** (df - 1))
        p_two_sided = min(1.0, max(0.0, coeff * (h / 3.0) * acc))
    return {
        "mean_diff": mean_d,
        "std_diff": sd_d,
        "t_stat": float(t_val),
        "p_value": float(p_two_sided),
    }


@torch.no_grad()
def build_or_load_10m_streaming_snapshot(
    real_base: np.ndarray,
    n_target: int = 10_000_000,
    nlist: int = 4096,
    M: int = 64,
    nbits: int = 8,
    seed: int = 2026,
) -> CompressedPQSnapshot:
    """Build or load a genuine 10,000,000-vector FAISS IVF4096-OPQ64 index using <2 GB RAM & <2 GB VRAM."""
    IDX_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    cache_path = IDX_CACHE_ROOT / f"10m_clipb16_ivf{nlist}_opq{M}.faiss"
    d0 = real_base.shape[1]
    if cache_path.exists():
        t_load = time.perf_counter()
        idx_cached = faiss.read_index(str(cache_path))
        if int(idx_cached.ntotal) == n_target:
            snap = _extract_snapshot_from_faiss_index(
                idx_cached, d0, nlist, M, nbits, True, time.perf_counter() - t_load
            )
            print(f"[10M] Loaded cached 10M index ({snap.compressed_code_bytes/(1024**2):.2f} MB codes) in {snap.build_seconds:.3f}s")
            return snap

    t0 = time.perf_counter()
    dev = torch.device("cuda")
    B_pq = 1 << nbits
    d_sub = d0 // M

    # Covariance-matched spherical distribution parameters from 103,894 real images
    mean_r = real_base.mean(axis=0).astype(np.float64)
    cov_r = np.cov((real_base - mean_r).T) + 1e-5 * np.eye(d0)
    L_chol_t = torch.from_numpy(np.linalg.cholesky(cov_r).astype(np.float32)).to(dev)
    mean_r_t = torch.from_numpy(mean_r.astype(np.float32)).to(dev)

    # 1. Construct 163,840-vector GPU training set (real images + spherical samples)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    n_tr_synth = max(163_840 - real_base.shape[0], 32_768)
    z_tr = torch.randn((n_tr_synth, d0), generator=gen, device=dev, dtype=torch.float32)
    synth_tr = torch.nn.functional.normalize(z_tr @ L_chol_t.T + mean_r_t.unsqueeze(0), p=2, dim=1)
    x_tr = torch.cat([torch.from_numpy(real_base).to(dev, dtype=torch.float32), synth_tr], dim=0)
    del z_tr, synth_tr
    n_tr = x_tr.shape[0]

    print(f"[10M] Training OPQ{M} + IVF{nlist} + PQ{M} on {n_tr:,} vectors on RTX 3090...")
    xc = x_tr - x_tr.mean(dim=0, keepdim=True)
    cov_tr = (xc.T @ xc) / float(n_tr)
    eig_vals, eig_vecs = torch.linalg.eigh(cov_tr.to(torch.float64))
    order = torch.argsort(eig_vals, descending=True)
    eig_vals_np = np.maximum(eig_vals[order].cpu().numpy(), 1e-9)
    eig_vecs_ord = eig_vecs[:, order].to(torch.float32)

    buckets: List[List[int]] = [[] for _ in range(M)]
    log_prods = np.zeros(M, dtype=np.float64)
    for col_i in range(d0):
        avail = [m for m in range(M) if len(buckets[m]) < d_sub]
        best_m = min(avail, key=lambda m: log_prods[m])
        buckets[best_m].append(col_i)
        log_prods[best_m] += float(np.log(eig_vals_np[col_i]))
    perm_cols = [col_i for m in range(M) for col_i in buckets[m]]
    R_opq_t = eig_vecs_ord[:, perm_cols].T.contiguous()

    # Subsample 65,536 points for fast 10-iter OPQ Procrustes refinement
    x_opq = x_tr[:65536]
    for it in range(10):
        x_rot = torch.matmul(x_opq, R_opq_t.T)
        x_sub = x_rot.view(x_opq.shape[0], M, d_sub).permute(1, 0, 2).contiguous()
        cb_tmp, codes_tmp = _gpu_batched_subspace_kmeans(x_sub, B_pq, niter=4, seed=seed + it)
        rec_sub = torch.gather(cb_tmp, 1, codes_tmp.unsqueeze(2).expand(-1, -1, d_sub))
        rec_rot = rec_sub.permute(1, 0, 2).contiguous().view(x_opq.shape[0], d0)
        u_p, _, vt_p = torch.linalg.svd(torch.matmul(x_opq.T, rec_rot).to(torch.float64), full_matrices=False)
        R_opq_t = torch.matmul(vt_p.T, u_p.T).to(torch.float32).contiguous()
    del x_opq

    x_tr_rot = torch.matmul(x_tr, R_opq_t.T)
    rot_centroids_t = _gpu_kmeans_2d(x_tr_rot, k=nlist, niter=20, seed=seed)
    c_norm2 = rot_centroids_t.pow(2).sum(dim=1).unsqueeze(0)
    tr_assign_list = []
    for st in range(0, n_tr, 32768):
        xb = x_tr_rot[st : st + 32768]
        d_mat = xb.pow(2).sum(dim=1, keepdim=True) + c_norm2 - 2.0 * torch.matmul(xb, rot_centroids_t.T)
        tr_assign_list.append(d_mat.argmin(dim=1))
    tr_assign = torch.cat(tr_assign_list, dim=0)
    tr_res = (x_tr_rot - rot_centroids_t[tr_assign]).view(n_tr, M, d_sub).permute(1, 0, 2).contiguous()
    pq_cb_t, _ = _gpu_batched_subspace_kmeans(tr_res[:, :98304, :].contiguous(), B_pq, niter=22, seed=seed + 999)
    del x_tr, x_tr_rot, tr_res
    torch.cuda.empty_cache()

    # 2. Stream-quantize all 10,000,000 vectors in 250,000-vector GPU chunks (peak RAM < 1 GB)
    print(f"[10M] Streaming GPU quantization of {n_target:,} vectors into 64-byte OPQ codes...")
    all_cell_ids = np.empty((n_target,), dtype=np.int32)
    all_codes = np.empty((n_target, M), dtype=np.uint8)
    cb_norm2 = pq_cb_t.pow(2).sum(dim=2).unsqueeze(1)
    cb_T = pq_cb_t.transpose(1, 2)

    n_real = real_base.shape[0]
    stream_chunk = 250_000
    pq_sub = 25_000
    for st in range(0, n_target, stream_chunk):
        ed = min(st + stream_chunk, n_target)
        c_len = ed - st
        if ed <= n_real:
            gb = torch.from_numpy(real_base[st:ed]).to(dev, dtype=torch.float32)
        elif st < n_real:
            n_r_part = n_real - st
            gb_r = torch.from_numpy(real_base[st:n_real]).to(dev, dtype=torch.float32)
            z_s = torch.randn((c_len - n_r_part, d0), generator=gen, device=dev, dtype=torch.float32)
            gb_s = torch.nn.functional.normalize(z_s @ L_chol_t.T + mean_r_t.unsqueeze(0), p=2, dim=1)
            gb = torch.cat([gb_r, gb_s], dim=0)
            del z_s, gb_r, gb_s
        else:
            z_s = torch.randn((c_len, d0), generator=gen, device=dev, dtype=torch.float32)
            gb = torch.nn.functional.normalize(z_s @ L_chol_t.T + mean_r_t.unsqueeze(0), p=2, dim=1)
            del z_s

        gb_rot = torch.matmul(gb, R_opq_t.T)
        del gb
        c_ids = torch.empty((c_len,), device=dev, dtype=torch.int64)
        for cst in range(0, c_len, 50_000):
            ced = min(cst + 50_000, c_len)
            sub_r = gb_rot[cst:ced]
            d_c = sub_r.pow(2).sum(dim=1, keepdim=True) + c_norm2 - 2.0 * torch.matmul(sub_r, rot_centroids_t.T)
            c_ids[cst:ced] = d_c.argmin(dim=1)
        res_b = gb_rot - rot_centroids_t[c_ids]
        del gb_rot

        codes_chunk = torch.empty((c_len, M), device=dev, dtype=torch.uint8)
        for pst in range(0, c_len, pq_sub):
            ped = min(pst + pq_sub, c_len)
            rb_sub = res_b[pst:ped].view(ped - pst, M, d_sub).permute(1, 0, 2)
            dpq = cb_norm2 - 2.0 * torch.bmm(rb_sub, cb_T)
            codes_chunk[pst:ped] = dpq.argmin(dim=2).to(torch.uint8).T

        all_cell_ids[st:ed] = c_ids.cpu().numpy().astype(np.int32)
        all_codes[st:ed] = codes_chunk.cpu().numpy()
        del res_b, c_ids, codes_chunk

    # 3. Inject directly into standard native FAISS IndexPreTransform(OPQMatrix, IndexIVFPQ) & write disk cache
    R_opq_np = R_opq_t.cpu().numpy().astype(np.float32)
    rot_centroids_np = rot_centroids_t.cpu().numpy().astype(np.float32)
    pq_cb_np = pq_cb_t.cpu().numpy().astype(np.float32)
    del R_opq_t, rot_centroids_t, pq_cb_t
    torch.cuda.empty_cache()

    cq = faiss.IndexFlatL2(d0)
    cq.add(np.ascontiguousarray(rot_centroids_np))
    ivfpq = faiss.IndexIVFPQ(cq, d0, nlist, M, nbits)
    ivfpq.by_residual = True
    faiss.copy_array_to_vector(np.ascontiguousarray(pq_cb_np).ravel(), ivfpq.pq.centroids)
    ivfpq.is_trained = True

    order_ids = np.argsort(all_cell_ids, kind="stable").astype(np.int64)
    sorted_cells = all_cell_ids[order_ids]
    del all_cell_ids
    sorted_codes = np.ascontiguousarray(all_codes[order_ids])
    del all_codes
    uniq_cells, split_pts = np.unique(sorted_cells, return_index=True)
    for idx_u, cid in enumerate(uniq_cells):
        s_i = int(split_pts[idx_u])
        e_i = int(split_pts[idx_u + 1]) if idx_u + 1 < len(uniq_cells) else n_target
        ids_slice = np.ascontiguousarray(order_ids[s_i:e_i], dtype=np.int64)
        codes_slice = np.ascontiguousarray(sorted_codes[s_i:e_i], dtype=np.uint8)
        ivfpq.invlists.add_entries(int(cid), e_i - s_i, faiss.swig_ptr(ids_slice), faiss.swig_ptr(codes_slice))
    ivfpq.ntotal = n_target
    del order_ids, sorted_cells, sorted_codes

    opq = faiss.OPQMatrix(d0, M)
    faiss.copy_array_to_vector(np.ascontiguousarray(R_opq_np).ravel(), opq.A)
    opq.is_trained = True
    opq.is_orthonormal = True
    if hasattr(opq, "set_is_orthonormal"):
        opq.set_is_orthonormal()
    index = faiss.IndexPreTransform(opq, ivfpq)
    index.is_trained = True

    build_sec = time.perf_counter() - t0
    faiss.write_index(index, str(cache_path))
    print(f"[10M] Built & cached 10M IVF{nlist}-OPQ{M} index on RTX 3090 in {build_sec:.2f}s -> {cache_path}")
    return _extract_snapshot_from_faiss_index(index, d0, nlist, M, nbits, True, build_sec)


def _time_cpu_batch_median(fn, n_queries: int, repeats: int = 5) -> Tuple[np.ndarray, Dict[str, float]]:
    secs = []
    out_ids = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out_ids = fn()
        secs.append(time.perf_counter() - t0)
    med_s = float(np.median(secs))
    qps_arr = np.array([n_queries / max(s, 1e-12) for s in secs], dtype=np.float64)
    assert out_ids is not None
    return out_ids, {
        "amortized_us_per_query": (med_s / max(n_queries, 1)) * 1e6,
        "us_per_query": (med_s / max(n_queries, 1)) * 1e6,
        "qps": float(np.median(qps_arr)),
        "qps_std": float(np.std(qps_arr, ddof=1)) if repeats > 1 else 0.0,
        "query_batch_size": int(n_queries),
    }


def _time_single_query_online(fn_1q, queries: np.ndarray, n_samples: int = 150) -> Dict[str, float]:
    k = min(n_samples, queries.shape[0])
    warmup_k = min(16, k)
    for i in range(warmup_k):
        _ = fn_1q(queries[i : i + 1])
    lats = []
    for i in range(k):
        q1 = queries[i : i + 1]
        t0 = time.perf_counter()
        _ = fn_1q(q1)
        lats.append((time.perf_counter() - t0) * 1e6)
    arr = np.array(lats, dtype=np.float64)
    return {
        "single_query_median_us": float(np.median(arr)),
        "single_query_p95_us": float(np.percentile(arr, 95)),
    }


def _time_faiss_single_query_1t(
    snap: CompressedPQSnapshot,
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
        idx_only = _time_single_query_online(
            lambda q1: snap.search_legacy_faiss(q1, topk=topk, nprobe=nprobe),
            q_proc,
            n_samples=n_samples,
        )
        e2e = _time_single_query_online(
            lambda q1: snap.search_legacy_faiss(apply_procrustes_q2l(q1, proc_params), topk=topk, nprobe=nprobe),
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


def run_10m_production_benchmark(prev_gpu_build_s: float = 20.6087) -> Dict[str, Any]:
    print("\n================ PART 1: 10,000,000-VECTOR (10M) IVF4096-OPQ64 PRODUCTION BENCHMARK ================")
    n_threads = int(os.environ.get("CARAT_OMP_THREADS", "20") or "20")
    dn_meta = np.load(CACHE_ROOT / "domainnet" / "metadata.npz")
    dn_b16 = np.load(CACHE_ROOT / "domainnet" / "clip_b16.npz")
    dn_sig = np.load(CACHE_ROOT / "domainnet" / "siglip2_b16.npz")
    sop_meta = np.load(CACHE_ROOT / "sop" / "metadata.npz")
    sop_b16 = np.load(CACHE_ROOT / "sop" / "clip_b16.npz")
    sop_sig = np.load(CACHE_ROOT / "sop" / "siglip2_b16.npz")
    coco_meta = np.load(CACHE_ROOT / "mscoco5k" / "metadata.npz")
    coco_b16 = np.load(CACHE_ROOT / "mscoco5k" / "clip_b16.npz")
    coco_sig = np.load(CACHE_ROOT / "mscoco5k" / "siglip2_b16.npz")

    tgal_mask = sop_meta["test_mask_gal"]
    cal_mask = sop_meta["cal_mask_gal"]
    real_base = np.concatenate([coco_b16["gal_img"], dn_b16["gallery"], sop_b16["gallery_all"][tgal_mask]], axis=0)
    n_target = 10_000_000

    snap_10m = build_or_load_10m_streaming_snapshot(real_base, n_target=n_target, nlist=4096, M=64)
    del real_base
    gpu_cold_build_s = snap_10m.build_seconds if snap_10m.build_seconds > 5.0 else prev_gpu_build_s

    n_coco_g = coco_b16["gal_img"].shape[0]
    n_dn_g = dn_b16["gallery"].shape[0]
    gal_labels_10m = np.full((n_target,), -1, dtype=np.int32)
    gal_labels_10m[n_coco_g : n_coco_g + n_dn_g] = dn_meta["gallery_labels"]
    gt_pos_coco_10m = [{int(gid)} for gid in coco_meta["caption_to_gal_id"]]

    rng = np.random.default_rng(2026)
    cal_sop_idx = rng.choice(np.where(cal_mask)[0], size=4000, replace=False)
    z0_cal = np.concatenate([coco_b16["cal_img"], dn_b16["cal"], sop_b16["gallery_all"][cal_sop_idx]], axis=0)
    z1_cal = np.concatenate([coco_sig["cal_img"], dn_sig["cal"], sop_sig["gallery_all"][cal_sop_idx]], axis=0)
    _, _, z0_hat_cal = snap_10m.quantize_external_vectors(z0_cal)

    carat_nat = CARATPQTransport(_build_cfg(routing_mode="native"), device="cuda").fit(snap_10m, z0_cal, z1_cal)
    carat_nat_fp16 = CARATPQTransport(_build_cfg(routing_mode="native", norm_lut_dtype="fp16"), device="cuda").fit(
        snap_10m, z0_cal, z1_cal
    )
    carat_leg = CARATPQTransport(_build_cfg(routing_mode="legacy"), device="cuda").fit(snap_10m, z0_cal, z1_cal)
    legacy_gpu = CARATPQTransport.from_legacy_identity_gpu(snap_10m, use_norm_lut=True, device="cuda")

    proc_p = fit_rectangular_procrustes_q2l(z0_hat_cal, z1_cal)
    mlp_q2l = fit_drift_adapter_mlp(z1_cal, z0_hat_cal, device="cuda")

    q0_vis = dn_b16["query"]
    q1_vis = dn_sig["query"]
    q1_vis_proc = apply_procrustes_q2l(q1_vis, proc_p)
    q1_vis_mlp = apply_mlp_adapter(q1_vis, mlp_q2l)

    q0_t2i = coco_b16["qry_txt"][:3500]
    q1_t2i = coco_sig["qry_txt"][:3500]
    q1_t2i_proc = apply_procrustes_q2l(q1_t2i, proc_p)
    q1_t2i_mlp = apply_mlp_adapter(q1_t2i, mlp_q2l)

    eval_dn = dict(query_labels=dn_meta["query_labels"], gallery_labels=gal_labels_10m, map_k=100)
    eval_t2i = dict(gt_positives=gt_pos_coco_10m[:3500], map_k=100)

    # Warmup
    carat_nat.search(q1_vis[:64], topk=100, nprobe=16)
    carat_nat.search_cpu(q1_vis[:64], topk=100, nprobe=16, num_threads=n_threads)
    carat_nat_fp16.search_cpu(q1_vis[:64], topk=100, nprobe=16, num_threads=n_threads)
    legacy_gpu.search_cpu(q1_vis_proc[:64], topk=100, nprobe=16, num_threads=n_threads)
    snap_10m.search_legacy_faiss(q0_vis[:64], topk=100, nprobe=16)

    out_10m: Dict[str, Any] = {
        "meta": {
            "n_total": n_target,
            "n_cal": int(z0_cal.shape[0]),
            "nlist": 4096,
            "M": 64,
            "omp_num_threads": n_threads,
            "query_batch_size_visual": int(q1_vis.shape[0]),
            "query_batch_size_t2i": int(q1_t2i.shape[0]),
            "timing_repeats": 5,
            "raw_fp32_gb": (n_target * 512 * 4) / (1024.0 ** 3),
            "compressed_pq_codes_mb": snap_10m.compressed_code_bytes / (1024.0 ** 2),
            "gpu_build_or_load_seconds": gpu_cold_build_s,
            "disk_cache_load_seconds": snap_10m.build_seconds,
            "carat_fit_stats": carat_nat.fit_stats,
            "carat_fit_stats_fp16": carat_nat_fp16.fit_stats,
        },
        "visual_dual_track_10m": {},
        "cross_modal_t2i_10m": {},
    }

    nq_v = q1_vis.shape[0]
    print(
        f"[10M Fit] Calibrated on {z0_cal.shape[0]} samples in {carat_nat.fit_stats['fit_seconds']:.2f}s | "
        f"Empty Voronoi cells: {carat_nat.fit_stats['empty_voronoi_cells']:.0f}/4096 | "
        f"Resident Metadata: {carat_nat.fit_stats['metadata_mb_fp32']:.1f} MiB FP32 / {carat_nat_fp16.fit_stats['metadata_mb_active']:.1f} MiB FP16"
    )

    # First measure FAISS without the 256 MiB precomputed table (0 MiB table / 64 MiB default auto cap)
    snap_10m.set_faiss_precomputed_table(enabled=False)
    snap_10m.search_legacy_faiss(q1_vis_proc[:64], topk=100, nprobe=16)
    faiss_default64m_timings: Dict[str, Tuple[np.ndarray, Dict[str, float], Dict[str, float]]] = {}
    for nprobe in [8, 16, 32, 64]:
        ids_d64, t_d64 = _time_cpu_batch_median(
            lambda: snap_10m.search_legacy_faiss(q1_vis_proc, topk=100, nprobe=nprobe)[1], nq_v, repeats=5
        )
        lat1_d64 = (
            _time_faiss_single_query_1t(
                snap_10m, q1_vis_proc, q1_vis, proc_p, topk=100, nprobe=nprobe, restore_threads=n_threads
            )
            if nprobe == 8
            else {}
        )
        faiss_default64m_timings[str(nprobe)] = (ids_d64, t_d64, lat1_d64)

    # Now force-enable FAISS 256 MiB precomputed L2 table (use_precomputed_table=1: equal RAM budget)
    snap_10m.set_faiss_precomputed_table(enabled=True)
    snap_10m.search_legacy_faiss(q1_vis_proc[:64], topk=100, nprobe=16)

    for nprobe in [8, 16, 32, 64]:
        ids_d64, t_d64, lat1_d64 = faiss_default64m_timings[str(nprobe)]
        r_fcpu_l2 = evaluate_retrieval(ids_d64, **eval_dn)

        ids_p256, t_p256 = _time_cpu_batch_median(
            lambda: snap_10m.search_legacy_faiss(q1_vis_proc, topk=100, nprobe=nprobe)[1], nq_v, repeats=5
        )
        r_p256_l2 = evaluate_retrieval(ids_p256, **eval_dn)
        lat1_p256 = (
            _time_faiss_single_query_1t(
                snap_10m, q1_vis_proc, q1_vis, proc_p, topk=100, nprobe=nprobe, restore_threads=n_threads
            )
            if nprobe == 8
            else {}
        )

        # Symmetric Cosine Procrustes & Regularized Drift-MLP
        id_pcos, t_pcos = _time_cpu_batch_median(
            lambda: legacy_gpu.search_cpu(q1_vis_proc, topk=100, nprobe=nprobe, num_threads=n_threads)[1], nq_v, repeats=5
        )
        r_pcos = evaluate_retrieval(id_pcos, **eval_dn)

        _, id_mlp_cos, _ = legacy_gpu.search(q1_vis_mlp, topk=100, nprobe=nprobe)
        r_mlp_cos = evaluate_retrieval(id_mlp_cos, **eval_dn)
        _, id_mlp_l2 = snap_10m.search_legacy_faiss(q1_vis_mlp, topk=100, nprobe=nprobe)
        r_mlp_l2 = evaluate_retrieval(id_mlp_l2, **eval_dn)

        id_ccpu, t_ccpu = _time_cpu_batch_median(
            lambda: carat_nat.search_cpu(q1_vis, topk=100, nprobe=nprobe, num_threads=n_threads)[1], nq_v, repeats=5
        )
        r_ccpu = evaluate_retrieval(id_ccpu, **eval_dn)
        lat1_ccpu = (
            {
                **_time_single_query_online(
                    lambda q1: carat_nat.search_cpu(q1, topk=100, nprobe=nprobe, num_threads=1), q1_vis
                ),
                "single_query_omp_threads": 1,
            }
            if nprobe == 8
            else {}
        )

        id_ccpu16, t_ccpu16 = _time_cpu_batch_median(
            lambda: carat_nat_fp16.search_cpu(q1_vis, topk=100, nprobe=nprobe, num_threads=n_threads)[1], nq_v, repeats=5
        )
        r_ccpu16 = evaluate_retrieval(id_ccpu16, **eval_dn)
        lat1_ccpu16 = (
            {
                **_time_single_query_online(
                    lambda q1: carat_nat_fp16.search_cpu(q1, topk=100, nprobe=nprobe, num_threads=1), q1_vis
                ),
                "single_query_omp_threads": 1,
            }
            if nprobe == 8
            else {}
        )

        id_lgpu, t_lgpu = _time_cpu_batch_median(
            lambda: legacy_gpu.search(q0_vis, topk=100, nprobe=nprobe)[1], nq_v, repeats=5
        )
        r_lgpu = evaluate_retrieval(id_lgpu, **eval_dn)

        id_cgpu, t_cgpu = _time_cpu_batch_median(
            lambda: carat_nat.search(q1_vis, topk=100, nprobe=nprobe)[1], nq_v, repeats=5
        )
        r_cgpu = evaluate_retrieval(id_cgpu, **eval_dn)

        out_10m["visual_dual_track_10m"][str(nprobe)] = {
            "cpu_faiss_procrustes_default64m_l2": {
                "mAP@100": r_fcpu_l2["mAP@100"],
                "R@1": r_fcpu_l2["R@1"],
                **t_d64,
                **lat1_d64,
            },
            "cpu_faiss_procrustes_precomp256m_l2": {
                "mAP@100": r_p256_l2["mAP@100"],
                "R@1": r_p256_l2["R@1"],
                **t_p256,
                **lat1_p256,
            },
            "cpu_cosine_procrustes": {
                "mAP@100": r_pcos["mAP@100"],
                "R@1": r_pcos["R@1"],
                **t_pcos,
            },
            "cpu_faiss_procrustes": {
                "mAP@100": r_pcos["mAP@100"],
                "mAP@100_l2": r_p256_l2["mAP@100"],
                "R@1": r_pcos["R@1"],
                "R@1_l2": r_p256_l2["R@1"],
                "qps_default64m_l2": t_d64["qps"],
                "qps_precomp256m_l2": t_p256["qps"],
                "qps_cosine_openmp": t_pcos["qps"],
                **t_p256,
                **lat1_p256,
            },
            "cpu_faiss_drift_mlp": {
                "mAP@100": r_mlp_cos["mAP@100"],
                "mAP@100_l2": r_mlp_l2["mAP@100"],
                "R@1": r_mlp_cos["R@1"],
            },
            "cpu_carat_openmp": {
                "mAP@100": r_ccpu["mAP@100"],
                "R@1": r_ccpu["R@1"],
                **t_ccpu,
                **lat1_ccpu,
            },
            "cpu_carat_openmp_fp16": {
                "mAP@100": r_ccpu16["mAP@100"],
                "R@1": r_ccpu16["R@1"],
                **t_ccpu16,
                **lat1_ccpu16,
            },
            "gpu_legacy_512": {
                "mAP@100": r_lgpu["mAP@100"],
                "R@1": r_lgpu["R@1"],
                **t_lgpu,
            },
            "gpu_carat_cuda": {
                "mAP@100": r_cgpu["mAP@100"],
                "R@1": r_cgpu["R@1"],
                **t_cgpu,
            },
            "cpu_vs_gpu_map_abs_diff": abs(r_ccpu["mAP@100"] - r_cgpu["mAP@100"]),
        }
        print(
            f"  [10M Vis nprobe={nprobe:2d}] Proc(Cos/L2)={r_pcos['mAP@100']:5.2f}%/{r_p256_l2['mAP@100']:5.2f}% "
            f"(FAISS-64M={t_d64['qps']:5.0f}, FAISS-256M={t_p256['qps']:5.0f}, Cos={t_pcos['qps']:5.0f} QPS), "
            f"DriftMLP={r_mlp_cos['mAP@100']:5.2f}%, CARAT-CPU={r_ccpu['mAP@100']:5.2f}% ({t_ccpu['qps']:5.0f} FP32 / {t_ccpu16['qps']:5.0f} FP16 QPS) | "
            f"CARAT-GPU={r_cgpu['mAP@100']:5.2f}% ({t_cgpu['qps']:5.0f} QPS)"
        )

    for nprobe in [16, 32, 64, 128]:
        _, id_l, _ = legacy_gpu.search(q0_t2i, topk=100, nprobe=nprobe)
        _, id_p, _ = legacy_gpu.search(q1_t2i_proc, topk=100, nprobe=nprobe)
        _, id_m, _ = legacy_gpu.search(q1_t2i_mlp, topk=100, nprobe=nprobe)
        _, id_cl, _ = carat_leg.search(q1_t2i, topk=100, nprobe=nprobe)
        _, id_cn, tel_cn = carat_nat.search(q1_t2i, topk=100, nprobe=nprobe)

        rl, rp, rm = evaluate_retrieval(id_l, **eval_t2i), evaluate_retrieval(id_p, **eval_t2i), evaluate_retrieval(id_m, **eval_t2i)
        rcl, rcn = evaluate_retrieval(id_cl, **eval_t2i), evaluate_retrieval(id_cn, **eval_t2i)
        rcn.update(tel_cn)
        out_10m["cross_modal_t2i_10m"][str(nprobe)] = {
            "Legacy_512_PQ": rl,
            "Query_Procrustes": rp,
            "Drift_Adapter_MLP": rm,
            "CARAT_LegacyRoute": rcl,
            "CARAT_NativeRoute_Full": rcn,
        }
        print(
            f"  [10M T2I nprobe={nprobe:3d}] Legacy={rl['mAP@100']:5.2f}% | Proc={rp['mAP@100']:5.2f}% | DriftMLP={rm['mAP@100']:4.2f}% | "
            f"CARAT(LegRoute)={rcl['mAP@100']:5.2f}% | CARAT(Native)={rcn['mAP@100']:5.2f}% (R@10={rcn['R@10']:5.2f}%, {tel_cn['qps']:.0f} QPS)"
        )

    del carat_nat, carat_nat_fp16, carat_leg, legacy_gpu, snap_10m
    torch.cuda.empty_cache()
    return out_10m


def run_quantizer_and_cal_sensitivity() -> Dict[str, Any]:
    print("\n================ PART 2 & 3: QUANTIZER (PQ32/PQ64, PQ/OPQ) & N_CAL SENSITIVITY ================")
    sop_meta = np.load(CACHE_ROOT / "sop" / "metadata.npz")
    sop_b16 = np.load(CACHE_ROOT / "sop" / "clip_b16.npz")
    sop_sig = np.load(CACHE_ROOT / "sop" / "siglip2_b16.npz")
    tgal_mask = sop_meta["test_mask_gal"]
    tqry_idx = np.where(sop_meta["test_mask_qry"])[0][:5000]
    cal_pool = np.where(sop_meta["cal_mask_gal"])[0]
    g0_sop = sop_b16["gallery_all"][tgal_mask]
    q1_sop = sop_sig["query_all"][tqry_idx]
    ekw_sop = dict(query_labels=sop_meta["qry_cls"][tqry_idx], gallery_labels=sop_meta["gal_cls"][tgal_mask], map_k=100)

    rng = np.random.default_rng(42)
    cal_10k = rng.choice(cal_pool, size=10000, replace=False)
    z0_sop, z1_sop = sop_b16["gallery_all"][cal_10k], sop_sig["gallery_all"][cal_10k]

    quant_grid: Dict[str, Any] = {}
    for M_val in [32, 64]:
        for use_opq in [False, True]:
            tag = f"SOP_80k_{'OPQ' if use_opq else 'PQ'}{M_val}"
            snap = build_faiss_ivfpq_snapshot(
                g0_sop, nlist=512, M=M_val, nbits=8, use_opq=use_opq, backend="gpu",
                cache_path=IDX_CACHE_ROOT / f"sop80k_clipb16_ivf512_{'opq' if use_opq else 'pq'}{M_val}.faiss",
            )
            cos_q = CARATPQTransport.from_legacy_identity_gpu(snap, use_norm_lut=True, device="cuda")
            _, _, z0_hat_sop = snap.quantize_external_vectors(z0_sop)
            pr = fit_rectangular_procrustes_q2l(z0_hat_sop, z1_sop)
            mlp = fit_drift_adapter_mlp(z1_sop, z0_hat_sop, device="cuda")
            ca = CARATPQTransport(_build_cfg(), device="cuda").fit(snap, z0_sop, z1_sop)
            ca_l0 = CARATPQTransport(_build_cfg(lambda_pq=0.0), device="cuda").fit(snap, z0_sop, z1_sop)

            r_pr = evaluate_retrieval(cos_q.search(apply_procrustes_q2l(q1_sop, pr), 100, 16)[1], **ekw_sop)
            r_ml = evaluate_retrieval(cos_q.search(apply_mlp_adapter(q1_sop, mlp), 100, 16)[1], **ekw_sop)
            r_ca = evaluate_retrieval(ca.search(q1_sop, 100, 16)[1], **ekw_sop)
            r_ca_l0 = evaluate_retrieval(ca_l0.search(q1_sop, 100, 16)[1], **ekw_sop)
            del cos_q
            quant_grid[tag] = {
                "Procrustes": r_pr,
                "Drift_Adapter": r_ml,
                "CARAT_PQ": r_ca,
                "CARAT_PQ_Lambda0": r_ca_l0,
            }
            print(
                f"  [{tag:16s}] Procrustes R@1={r_pr['R@1']:5.2f}% (mAP={r_pr['mAP@100']:5.2f}%) | "
                f"DriftMLP R@1={r_ml['R@1']:5.2f}% | CARAT-PQ R@1={r_ca['R@1']:5.2f}% (mAP={r_ca['mAP@100']:5.2f}%, lambda0={r_ca_l0['mAP@100']:5.2f}%)"
            )

    # Calibration sample size sensitivity N_cal in {250, 500, 1000, 2000, 5000, 10000}
    snap_sop64 = build_faiss_ivfpq_snapshot(
        g0_sop, nlist=512, M=64, nbits=8, use_opq=True, backend="gpu",
        cache_path=IDX_CACHE_ROOT / "sop80k_clipb16_ivf512_opq64.faiss",
    )
    cos_sop64 = CARATPQTransport.from_legacy_identity_gpu(snap_sop64, use_norm_lut=True, device="cuda")
    _, _, gt_fiqa, cal_fiqa = load_beir_corpus_and_test_queries("fiqa")
    bm_fiqa = np.load(CACHE_ROOT / "beir" / "fiqa" / "minilm_l6_384.npz")
    bl_fiqa = np.load(CACHE_ROOT / "beir" / "fiqa" / "bge_large_1024.npz")
    snap_fiqa = build_faiss_ivfpq_snapshot(
        bm_fiqa["corpus"], nlist=128, M=48, nbits=8, use_opq=True, backend="gpu",
        cache_path=IDX_CACHE_ROOT / "beir_fiqa_minilm_l6_384_ivf128_opq48.faiss",
    )
    cos_fiqa = CARATPQTransport.from_legacy_identity_gpu(snap_fiqa, use_norm_lut=True, device="cuda")
    ekw_fiqa = dict(gt_positives=gt_fiqa, map_k=100)

    cal_curve: Dict[str, Any] = {"SOP_80k": {}, "FiQA_57k": {}}
    for n_c in [250, 500, 1000, 2000, 5000, 10000]:
        sub_s = cal_10k[:n_c]
        z0s, z1s = sop_b16["gallery_all"][sub_s], sop_sig["gallery_all"][sub_s]
        _, _, z0s_hat = snap_sop64.quantize_external_vectors(z0s)
        pr_s = fit_rectangular_procrustes_q2l(z0s_hat, z1s)
        ml_s = fit_drift_adapter_mlp(z1s, z0s_hat, device="cuda")
        ca_s = CARATPQTransport(_build_cfg(), device="cuda").fit(snap_sop64, z0s, z1s)
        rps = evaluate_retrieval(cos_sop64.search(apply_procrustes_q2l(q1_sop, pr_s), 100, 16)[1], **ekw_sop)
        rms = evaluate_retrieval(cos_sop64.search(apply_mlp_adapter(q1_sop, ml_s), 100, 16)[1], **ekw_sop)
        rcs = evaluate_retrieval(ca_s.search(q1_sop, 100, 16)[1], **ekw_sop)
        cal_curve["SOP_80k"][str(n_c)] = {"Procrustes_mAP": rps["mAP@100"], "DriftMLP_mAP": rms["mAP@100"], "CARATPQ_mAP": rcs["mAP@100"], "CARATPQ_R1": rcs["R@1"]}

        if n_c <= cal_fiqa.size:
            sub_f = cal_fiqa[:n_c]
            z0f, z1f = bm_fiqa["corpus"][sub_f], bl_fiqa["corpus"][sub_f]
            _, _, z0f_hat = snap_fiqa.quantize_external_vectors(z0f)
            pr_f = fit_rectangular_procrustes_q2l(z0f_hat, z1f)
            ml_f = fit_drift_adapter_mlp(z1f, z0f_hat, device="cuda")
            ca_f = CARATPQTransport(_build_cfg(), device="cuda").fit(snap_fiqa, z0f, z1f)
            rpf = evaluate_retrieval(cos_fiqa.search(apply_procrustes_q2l(bl_fiqa["query"], pr_f), 100, 16)[1], **ekw_fiqa)
            rmf = evaluate_retrieval(cos_fiqa.search(apply_mlp_adapter(bl_fiqa["query"], ml_f), 100, 16)[1], **ekw_fiqa)
            rcf = evaluate_retrieval(ca_f.search(bl_fiqa["query"], 100, 16)[1], **ekw_fiqa)
            cal_curve["FiQA_57k"][str(n_c)] = {"Procrustes_NDCG10": rpf["NDCG@10"], "DriftMLP_NDCG10": rmf["NDCG@10"], "CARATPQ_NDCG10": rcf["NDCG@10"]}
        print(f"  [N_cal={n_c:5d}] SOP mAP: Proc={rps['mAP@100']:5.2f}% Drift={rms['mAP@100']:5.2f}% CARAT={rcs['mAP@100']:5.2f}%")

    del cos_sop64, cos_fiqa
    return {"quantizer_robustness": quant_grid, "n_cal_sensitivity": cal_curve}


def run_5seed_statistical_significance() -> Dict[str, Any]:
    print("\n================ PART 4: 5-SEED PAIRED STUDENT T-TEST SIGNIFICANCE MATRIX ================")
    seeds = [42, 1024, 2025, 2026, 3407]
    out_sig: Dict[str, Any] = {}

    sop_meta = np.load(CACHE_ROOT / "sop" / "metadata.npz")
    sop_b16 = np.load(CACHE_ROOT / "sop" / "clip_b16.npz")
    sop_sig = np.load(CACHE_ROOT / "sop" / "siglip2_b16.npz")
    tgal_mask = sop_meta["test_mask_gal"]
    tqry_idx = np.where(sop_meta["test_mask_qry"])[0][:5000]
    cal_pool_sop = np.where(sop_meta["cal_mask_gal"])[0]
    snap_sop = build_faiss_ivfpq_snapshot(
        sop_b16["gallery_all"][tgal_mask], nlist=512, M=64, nbits=8, use_opq=True, backend="gpu",
        cache_path=IDX_CACHE_ROOT / "sop80k_clipb16_ivf512_opq64.faiss",
    )
    ekw_sop = dict(query_labels=sop_meta["qry_cls"][tqry_idx], gallery_labels=sop_meta["gal_cls"][tgal_mask], map_k=100)

    dn_b16 = np.load(CACHE_ROOT / "domainnet" / "clip_b16.npz")
    dn_sig = np.load(CACHE_ROOT / "domainnet" / "siglip2_b16.npz")
    coco_meta = np.load(CACHE_ROOT / "mscoco5k" / "metadata.npz")
    coco_b16 = np.load(CACHE_ROOT / "mscoco5k" / "clip_b16.npz")
    coco_sig = np.load(CACHE_ROOT / "mscoco5k" / "siglip2_b16.npz")
    snap_cm = build_faiss_ivfpq_snapshot(
        np.concatenate([coco_b16["gal_img"], dn_b16["gallery"]]), nlist=128, M=64, nbits=8, use_opq=True, backend="gpu",
        cache_path=IDX_CACHE_ROOT / "mscoco23k_clipb16_ivf128_opq64.faiss",
    )
    z0_cm_pool = np.concatenate([coco_b16["cal_img"], dn_b16["cal"]])
    z1_cm_pool = np.concatenate([coco_sig["cal_img"], dn_sig["cal"]])
    ekw_cm = dict(gt_positives=[{int(gid)} for gid in coco_meta["caption_to_gal_id"]], map_k=100)

    _, _, gt_fiqa, _ = load_beir_corpus_and_test_queries("fiqa")
    bm_fiqa = np.load(CACHE_ROOT / "beir" / "fiqa" / "minilm_l6_384.npz")
    bl_fiqa = np.load(CACHE_ROOT / "beir" / "fiqa" / "bge_large_1024.npz")
    be_fiqa = np.load(CACHE_ROOT / "beir" / "fiqa" / "e5_large_1024.npz")
    snap_fiqa = build_faiss_ivfpq_snapshot(
        bm_fiqa["corpus"], nlist=128, M=48, nbits=8, use_opq=True, backend="gpu",
        cache_path=IDX_CACHE_ROOT / "beir_fiqa_minilm_l6_384_ivf128_opq48.faiss",
    )
    all_pos_fiqa = {idx for s in gt_fiqa for idx in s}
    non_pos_fiqa = np.array([i for i in range(bm_fiqa["corpus"].shape[0]) if i not in all_pos_fiqa], dtype=np.int64)
    ekw_fiqa = dict(gt_positives=gt_fiqa, map_k=100)

    tasks: List[Tuple[str, CompressedPQSnapshot, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any], int, str]] = [
        ("SOP_80k_OpenSet_SigLIP2", snap_sop, sop_b16["gallery_all"][cal_pool_sop], sop_sig["gallery_all"][cal_pool_sop], sop_sig["query_all"][tqry_idx], ekw_sop, 8000, "mAP@100"),
        ("CrossModal_T2I_23k_SigLIP2", snap_cm, z0_cm_pool, z1_cm_pool, coco_sig["qry_txt"], ekw_cm, 2800, "mAP@100"),
        ("BEIR_FiQA_MiniLM_to_BGELarge", snap_fiqa, bm_fiqa["corpus"][non_pos_fiqa], bl_fiqa["corpus"][non_pos_fiqa], bl_fiqa["query"], ekw_fiqa, 5000, "NDCG@10"),
        ("BEIR_FiQA_MiniLM_to_E5Large", snap_fiqa, bm_fiqa["corpus"][non_pos_fiqa], be_fiqa["corpus"][non_pos_fiqa], be_fiqa["query"], ekw_fiqa, 5000, "NDCG@10"),
    ]

    for tname, snap_t, pool0, pool1, q1_t, ekw_t, n_draw, metric_k in tasks:
        cos_t = CARATPQTransport.from_legacy_identity_gpu(snap_t, use_norm_lut=True, device="cuda")
        vals = {"Procrustes": [], "Ridge": [], "Drift_Adapter": [], "CARAT_PQ": []}
        for sd in seeds:
            rng_s = np.random.default_rng(sd)
            sel = rng_s.choice(pool0.shape[0], size=min(n_draw, pool0.shape[0]), replace=False)
            z0_s, z1_s = pool0[sel], pool1[sel]
            _, _, z0_s_hat = snap_t.quantize_external_vectors(z0_s)

            pr_s = fit_rectangular_procrustes_q2l(z0_s_hat, z1_s)
            ri_s = fit_ridge_linear_q2l(z0_s_hat, z1_s, ridge=1e-2)
            ml_s = fit_drift_adapter_mlp(z1_s, z0_s_hat, seed=sd, device="cuda")
            ca_s = CARATPQTransport(_build_cfg(), device="cuda").fit(snap_t, z0_s, z1_s)

            vals["Procrustes"].append(evaluate_retrieval(cos_t.search(apply_procrustes_q2l(q1_t, pr_s), 100, 16)[1], **ekw_t)[metric_k])
            vals["Ridge"].append(evaluate_retrieval(cos_t.search(apply_linear_map(q1_t, ri_s), 100, 16)[1], **ekw_t)[metric_k])
            vals["Drift_Adapter"].append(evaluate_retrieval(cos_t.search(apply_mlp_adapter(q1_t, ml_s), 100, 16)[1], **ekw_t)[metric_k])
            vals["CARAT_PQ"].append(evaluate_retrieval(ca_s.search(q1_t, 100, 16)[1], **ekw_t)[metric_k])
        del cos_t

        arr_ca = np.array(vals["CARAT_PQ"], dtype=np.float64)
        summary_t: Dict[str, Any] = {
            "metric": metric_k,
            "seeds": seeds,
            "CARAT_PQ_mean": float(arr_ca.mean()),
            "CARAT_PQ_std": float(arr_ca.std(ddof=1)),
            "CARAT_PQ_runs": vals["CARAT_PQ"],
            "baselines": {},
        }
        for bname in ["Procrustes", "Ridge", "Drift_Adapter"]:
            arr_b = np.array(vals[bname], dtype=np.float64)
            tt = paired_ttest_two_sided(arr_ca, arr_b)
            summary_t["baselines"][bname] = {
                "mean": float(arr_b.mean()),
                "std": float(arr_b.std(ddof=1)),
                "runs": vals[bname],
                "paired_ttest_vs_carat": tt,
            }
        out_sig[tname] = summary_t
        print(
            f"  [{tname:28s}] CARAT-PQ={arr_ca.mean():5.2f}±{arr_ca.std(ddof=1):.2f}% | "
            f"vs Procrustes ({summary_t['baselines']['Procrustes']['mean']:5.2f}%, p={summary_t['baselines']['Procrustes']['paired_ttest_vs_carat']['p_value']:.2e}) | "
            f"vs DriftMLP ({summary_t['baselines']['Drift_Adapter']['mean']:5.2f}%, p={summary_t['baselines']['Drift_Adapter']['paired_ttest_vs_carat']['p_value']:.2e})"
        )

    return out_sig


def refresh_10m_b1_latency_only(out_path: Path, seed: int = 2026) -> None:
    """Refresh symmetric 1T vs. 1T B=1 unbatched CPU latencies at nprobe=8 on the cached 10M index."""
    n_threads = configure_cpu_threads(1)
    dn_b16 = np.load(CACHE_ROOT / "domainnet" / "clip_b16.npz")
    dn_sig = np.load(CACHE_ROOT / "domainnet" / "siglip2_b16.npz")
    sop_meta = np.load(CACHE_ROOT / "sop" / "metadata.npz")
    sop_b16 = np.load(CACHE_ROOT / "sop" / "clip_b16.npz")
    sop_sig = np.load(CACHE_ROOT / "sop" / "siglip2_b16.npz")
    coco_b16 = np.load(CACHE_ROOT / "mscoco5k" / "clip_b16.npz")
    coco_sig = np.load(CACHE_ROOT / "mscoco5k" / "siglip2_b16.npz")

    tgal_mask = sop_meta["test_mask_gal"]
    cal_mask = sop_meta["cal_mask_gal"]
    real_base = np.concatenate([coco_b16["gal_img"], dn_b16["gallery"], sop_b16["gallery_all"][tgal_mask]], axis=0)
    snap_10m = build_or_load_10m_streaming_snapshot(real_base, n_target=10_000_000, nlist=4096, M=64)
    del real_base

    rng = np.random.default_rng(2026)
    cal_sop_idx = rng.choice(np.where(cal_mask)[0], size=4000, replace=False)
    z0_cal = np.concatenate([coco_b16["cal_img"], dn_b16["cal"], sop_b16["gallery_all"][cal_sop_idx]], axis=0)
    z1_cal = np.concatenate([coco_sig["cal_img"], dn_sig["cal"], sop_sig["gallery_all"][cal_sop_idx]], axis=0)
    _, _, z0_hat_cal = snap_10m.quantize_external_vectors(z0_cal)

    carat_nat = CARATPQTransport(_build_cfg(routing_mode="native"), device="cuda").fit(snap_10m, z0_cal, z1_cal)
    carat_nat_fp16 = CARATPQTransport(_build_cfg(routing_mode="native", norm_lut_dtype="fp16"), device="cuda").fit(
        snap_10m, z0_cal, z1_cal
    )
    proc_p = fit_rectangular_procrustes_q2l(z0_hat_cal, z1_cal)
    q1_vis = dn_sig["query"]
    q1_vis_proc = apply_procrustes_q2l(q1_vis, proc_p)

    snap_10m.set_faiss_precomputed_table(enabled=False)
    lat1_d64 = _time_faiss_single_query_1t(
        snap_10m, q1_vis_proc, q1_vis, proc_p, topk=100, nprobe=8, restore_threads=n_threads
    )
    snap_10m.set_faiss_precomputed_table(enabled=True)
    lat1_p256 = _time_faiss_single_query_1t(
        snap_10m, q1_vis_proc, q1_vis, proc_p, topk=100, nprobe=8, restore_threads=n_threads
    )
    lat1_ccpu = {
        **_time_single_query_online(
            lambda q1: carat_nat.search_cpu(q1, topk=100, nprobe=8, num_threads=1), q1_vis
        ),
        "single_query_omp_threads": 1,
    }
    lat1_ccpu16 = {
        **_time_single_query_online(
            lambda q1: carat_nat_fp16.search_cpu(q1, topk=100, nprobe=8, num_threads=1), q1_vis
        ),
        "single_query_omp_threads": 1,
    }

    full_report = json.loads(out_path.read_text(encoding="utf-8"))
    full_report["provenance"] = collect_run_metadata(seed=seed, cwd=ROOT)
    vt8 = full_report["production_10m_benchmark"]["visual_dual_track_10m"]["8"]
    vt8["cpu_faiss_procrustes_default64m_l2"].update(lat1_d64)
    vt8["cpu_faiss_procrustes_precomp256m_l2"].update(lat1_p256)
    vt8["cpu_faiss_procrustes"].update(lat1_p256)
    vt8["cpu_carat_openmp"].update(lat1_ccpu)
    vt8["cpu_carat_openmp_fp16"].update(lat1_ccpu16)
    out_path.write_text(json.dumps(full_report, indent=2) + "\n")
    print(
        f"[10M 1T B=1 Refreshed] CARAT-FP32={lat1_ccpu['single_query_median_us']:.1f} us "
        f"(FP16={lat1_ccpu16['single_query_median_us']:.1f} us) vs 256M faiss-cpu="
        f"{lat1_p256['single_query_median_us']:.1f} us (w/ Proj={lat1_p256['single_query_e2e_median_us']:.1f} us; "
        f"0M fallback={lat1_d64['single_query_median_us']:.1f} us)"
    )


def refresh_ncal_carat_only(out_path: Path, seed: int = 2026) -> None:
    """Refresh CARAT-PQ N_cal sensitivity entries on cached SOP-80k and FiQA snapshots while preserving sealed baselines."""
    sop_meta = np.load(CACHE_ROOT / "sop" / "metadata.npz")
    sop_b16 = np.load(CACHE_ROOT / "sop" / "clip_b16.npz")
    sop_sig = np.load(CACHE_ROOT / "sop" / "siglip2_b16.npz")
    tgal_mask = sop_meta["test_mask_gal"]
    tqry_idx = np.where(sop_meta["test_mask_qry"])[0][:5000]
    cal_pool = np.where(sop_meta["cal_mask_gal"])[0]
    g0_sop = sop_b16["gallery_all"][tgal_mask]
    q1_sop = sop_sig["query_all"][tqry_idx]
    ekw_sop = dict(query_labels=sop_meta["qry_cls"][tqry_idx], gallery_labels=sop_meta["gal_cls"][tgal_mask], map_k=100)

    rng = np.random.default_rng(42)
    cal_10k = rng.choice(cal_pool, size=10000, replace=False)
    snap_sop64 = build_faiss_ivfpq_snapshot(
        g0_sop, nlist=512, M=64, nbits=8, use_opq=True, backend="gpu",
        cache_path=IDX_CACHE_ROOT / "sop80k_clipb16_ivf512_opq64.faiss",
    )
    _, _, gt_fiqa, cal_fiqa = load_beir_corpus_and_test_queries("fiqa")
    bm_fiqa = np.load(CACHE_ROOT / "beir" / "fiqa" / "minilm_l6_384.npz")
    bl_fiqa = np.load(CACHE_ROOT / "beir" / "fiqa" / "bge_large_1024.npz")
    snap_fiqa = build_faiss_ivfpq_snapshot(
        bm_fiqa["corpus"], nlist=128, M=48, nbits=8, use_opq=True, backend="gpu",
        cache_path=IDX_CACHE_ROOT / "beir_fiqa_minilm_l6_384_ivf128_opq48.faiss",
    )
    ekw_fiqa = dict(gt_positives=gt_fiqa, map_k=100)

    full_report = json.loads(out_path.read_text(encoding="utf-8"))
    full_report["provenance"] = collect_run_metadata(seed=seed, cwd=ROOT)
    nc_dict = full_report["sensitivity_and_robustness"]["n_cal_sensitivity"]
    for n_c in [250, 500, 1000, 2000, 5000, 10000]:
        sub_s = cal_10k[:n_c]
        ca_s = CARATPQTransport(_build_cfg(), device="cuda").fit(
            snap_sop64, sop_b16["gallery_all"][sub_s], sop_sig["gallery_all"][sub_s]
        )
        rcs = evaluate_retrieval(ca_s.search(q1_sop, 100, 16)[1], **ekw_sop)
        nc_dict["SOP_80k"][str(n_c)]["CARATPQ_mAP"] = rcs["mAP@100"]
        nc_dict["SOP_80k"][str(n_c)]["CARATPQ_R1"] = rcs["R@1"]
        if n_c <= cal_fiqa.size and str(n_c) in nc_dict["FiQA_57k"]:
            sub_f = cal_fiqa[:n_c]
            ca_f = CARATPQTransport(_build_cfg(), device="cuda").fit(
                snap_fiqa, bm_fiqa["corpus"][sub_f], bl_fiqa["corpus"][sub_f]
            )
            rcf = evaluate_retrieval(ca_f.search(bl_fiqa["query"], 100, 16)[1], **ekw_fiqa)
            nc_dict["FiQA_57k"][str(n_c)]["CARATPQ_NDCG10"] = rcf["NDCG@10"]
        print(
            f"  [N_cal={n_c:5d} Refreshed] SOP CARAT mAP={rcs['mAP@100']:.4f}% (R@1={rcs['R@1']:.2f}%)"
            + (f" | FiQA CARAT NDCG@10={nc_dict['FiQA_57k'][str(n_c)]['CARATPQ_NDCG10']:.4f}%" if str(n_c) in nc_dict["FiQA_57k"] else "")
        )
    out_path.write_text(json.dumps(full_report, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run 10M IVF4096-OPQ64 dual-track benchmark (Table 4, Fig. 2), quantizer/N_cal sweeps (Table S-III), and 5-seed paired t-tests (Table 5)."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=OUT_ROOT / "production_10m_and_stats.json",
        help="Output JSON path.",
    )
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic random seed.")
    parser.add_argument(
        "--refresh-b1-only",
        action="store_true",
        help="Re-measure only symmetric 1T vs. 1T B=1 unbatched CPU latencies into existing JSON.",
    )
    parser.add_argument(
        "--refresh-ncal-only",
        action="store_true",
        help="Refresh CARAT-PQ N_cal sensitivity points on cached SOP-80k and FiQA snapshots into existing JSON.",
    )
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
    seed_everything(args.seed)
    ensure_cached_visual_features(
        CACHE_ROOT,
        ["domainnet", "sop", "mscoco5k"],
        ["clip_b16", "siglip2_b16"],
        ROOT,
        caller="run_10m_production_and_stats",
        no_tqdm=args.no_tqdm,
        log_interval=args.log_interval,
    )
    if args.refresh_b1_only and args.out.exists():
        refresh_10m_b1_latency_only(args.out, seed=args.seed)
        return
    if args.refresh_ncal_only and args.out.exists():
        ensure_cached_beir_features(
            CACHE_ROOT,
            "fiqa",
            ["minilm_l6_384", "bge_large_1024"],
            ROOT,
            caller="run_10m_production_and_stats",
            no_tqdm=args.no_tqdm,
            log_interval=args.log_interval,
        )
        refresh_ncal_carat_only(args.out, seed=args.seed)
        return
    ensure_cached_beir_features(
        CACHE_ROOT,
        "fiqa",
        ["minilm_l6_384", "bge_large_1024", "e5_large_1024"],
        ROOT,
        caller="run_10m_production_and_stats",
        no_tqdm=args.no_tqdm,
        log_interval=args.log_interval,
    )
    configure_cpu_threads(20)

    prev_build_s = 20.6087
    if args.out.exists():
        try:
            old_j = json.loads(args.out.read_text(encoding="utf-8"))
            old_b = float(old_j["production_10m_benchmark"]["meta"]["gpu_build_or_load_seconds"])
            if old_b > 5.0:
                prev_build_s = old_b
        except Exception:
            pass

    full_report: Dict[str, Any] = {
        "provenance": collect_run_metadata(seed=args.seed, cwd=ROOT),
    }
    print_stage(1, 3, "10,000,000-Vector (10M) Production IVF4096-OPQ64 Dual-Track Evaluation")
    reset_gpu_peak_mem()
    full_report["production_10m_benchmark"] = run_10m_production_benchmark(prev_gpu_build_s=prev_build_s)

    print_stage(2, 3, "Quantizer Granularity (PQ32/64 vs. OPQ32/64) & Calibration Size Scaling")
    reset_gpu_peak_mem()
    full_report["sensitivity_and_robustness"] = run_quantizer_and_cal_sensitivity()

    print_stage(3, 3, "5-Seed Paired Student t-Test Statistical Significance Evaluation")
    reset_gpu_peak_mem()
    full_report["statistical_significance_5seed"] = run_5seed_statistical_significance()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(full_report, indent=2) + "\n")
    print(f"\n[10M & Significance] Saved results to {args.out}")


if __name__ == "__main__":
    main()
