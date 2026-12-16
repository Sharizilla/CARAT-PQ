"""Visual, class-disjoint open-set, zero-shot cross-modal T2I, same-dimension, and 1M Voronoi routing benchmarks."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Set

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

CACHE_ROOT = Path(os.environ.get("CARAT_CACHE_ROOT", str(ROOT / "cache")))
IDX_CACHE_ROOT = CACHE_ROOT / "indices"
OUT_ROOT = Path(os.environ.get("CARAT_OUT_ROOT", str(ROOT / "outputs")))
ACTIVE_CONFIG_PATH: Path | None = None


def _build_cfg(**overrides: Any) -> CARATPQConfig:
    return CARATPQConfig.from_yaml(ACTIVE_CONFIG_PATH, **overrides)


def run_single_upgrade_suite(
    suite_name: str,
    g0: np.ndarray,
    g1_oracle: np.ndarray,
    z0_cal: np.ndarray,
    z1_cal: np.ndarray,
    q0: np.ndarray,
    q1: np.ndarray,
    nlist: int = 256,
    M_old: int = 64,
    M_new: int = 64,
    nprobe: int = 32,
    use_opq: bool = True,
    query_labels: np.ndarray | None = None,
    gallery_labels: np.ndarray | None = None,
    gt_positives: List[Set[int]] | None = None,
    run_ablations: bool = True,
    prebuilt_snap0: CompressedPQSnapshot | None = None,
    oracle_cache_path: Path | None = None,
) -> Dict[str, Any]:
    """Compare competing migration paradigms under symmetric cosine norm-LUT scoring + raw FAISS L2 reference."""
    print(f"\n==================== {suite_name} ====================")
    print(
        f"Gallery N={g0.shape[0]} ({g0.shape[1]}D -> {q1.shape[1]}D), "
        f"Cal N_cal={z0_cal.shape[0]}, Queries N_q={q1.shape[0]}, "
        f"Index={'OPQ' if use_opq else 'PQ'}-IVF{nlist}-PQ{M_old} (nprobe={nprobe})"
    )

    snap0 = (
        prebuilt_snap0
        if prebuilt_snap0 is not None
        else build_faiss_ivfpq_snapshot(
            g0, nlist=nlist, M=M_old, nbits=8, use_opq=use_opq, seed=42
        )
    )
    eval_kw = dict(
        query_labels=query_labels,
        gallery_labels=gallery_labels,
        gt_positives=gt_positives,
        map_k=100,
    )

    # Exact Stiefel-identity cosine PQ evaluator for legacy d0 index (zero cross-term error by Theorem 2b-i)
    cos_eval0 = CARATPQTransport.from_legacy_identity_gpu(snap0, use_norm_lut=True, device="cuda")
    # Quantized calibration parity: all migration baselines observe identical quantized legacy targets z0_hat_cal
    _, _, z0_hat_cal = snap0.quantize_external_vectors(z0_cal)

    results: Dict[str, Any] = {
        "meta": {
            "suite": suite_name,
            "d0": int(g0.shape[1]),
            "d1": int(q1.shape[1]),
            "n_gallery": int(g0.shape[0]),
            "n_cal": int(z0_cal.shape[0]),
            "n_queries": int(q1.shape[0]),
            "nlist": nlist,
            "M_old": M_old,
            "nprobe": nprobe,
            "use_opq": use_opq,
            "metric_protocol": "symmetric_cosine_norm_lut_primary_with_faiss_l2_reference",
            "legacy_index_code_mb": snap0.compressed_code_bytes / (1024.0 ** 2),
        },
        "methods": {},
        "methods_unnormalized_l2": {},
    }

    # Baseline 1: Legacy Source (d0 -> d0 PQ, symmetric cosine + raw FAISS L2)
    _, ids_leg_cos, _ = cos_eval0.search(q0, topk=100, nprobe=nprobe)
    results["methods"]["Legacy_Source_PQ"] = evaluate_retrieval(ids_leg_cos, **eval_kw)
    _, ids_leg_l2 = snap0.search_legacy_faiss(q0, topk=100, nprobe=nprobe)
    results["methods_unnormalized_l2"]["Legacy_Source_PQ"] = evaluate_retrieval(ids_leg_l2, **eval_kw)

    # Baseline 2: Full Re-Index Oracle (d1 -> d1 PQ, symmetric cosine + raw FAISS L2)
    snap1_ora = build_faiss_ivfpq_snapshot(
        g1_oracle, nlist=nlist, M=M_new, nbits=8, use_opq=use_opq, seed=42, cache_path=oracle_cache_path
    )
    cos_eval_ora = CARATPQTransport.from_legacy_identity_gpu(snap1_ora, use_norm_lut=True, device="cuda")
    _, ids_ora_cos, _ = cos_eval_ora.search(q1, topk=100, nprobe=nprobe)
    res_ora = evaluate_retrieval(ids_ora_cos, **eval_kw)
    res_ora["rebuild_index_seconds"] = snap1_ora.build_seconds
    results["methods"]["Full_Reindex_Oracle_PQ"] = res_ora
    _, ids_ora_l2 = snap1_ora.search_legacy_faiss(q1, topk=100, nprobe=nprobe)
    results["methods_unnormalized_l2"]["Full_Reindex_Oracle_PQ"] = evaluate_retrieval(ids_ora_l2, **eval_kw)
    del cos_eval_ora

    # Baseline 3: Rectangular Orthogonal Procrustes (Query d1 -> d0, ICLR'26, on z0_hat_cal + symmetric cosine)
    t0 = time.perf_counter()
    proc_params = fit_rectangular_procrustes_q2l(z0_hat_cal, z1_cal)
    q1_proc = apply_procrustes_q2l(q1, proc_params)
    fit_proc_s = time.perf_counter() - t0
    _, ids_proc_cos, _ = cos_eval0.search(q1_proc, topk=100, nprobe=nprobe)
    res_proc = evaluate_retrieval(ids_proc_cos, **eval_kw)
    res_proc["fit_seconds"] = fit_proc_s
    results["methods"]["Query_Rect_Procrustes"] = res_proc
    _, ids_proc_l2 = snap0.search_legacy_faiss(q1_proc, topk=100, nprobe=nprobe)
    results["methods_unnormalized_l2"]["Query_Rect_Procrustes"] = evaluate_retrieval(ids_proc_l2, **eval_kw)

    # Baseline 4: Optimal MMSE Ridge Linear Query Projection (Query d1 -> d0, on z0_hat_cal + symmetric cosine)
    t0 = time.perf_counter()
    ridge_params = fit_ridge_linear_q2l(z0_hat_cal, z1_cal, ridge=1e-2)
    q1_ridge = apply_linear_map(q1, ridge_params)
    fit_ridge_s = time.perf_counter() - t0
    _, ids_ridge_cos, _ = cos_eval0.search(q1_ridge, topk=100, nprobe=nprobe)
    res_ridge = evaluate_retrieval(ids_ridge_cos, **eval_kw)
    res_ridge["fit_seconds"] = fit_ridge_s
    results["methods"]["Query_Ridge_Linear"] = res_ridge
    _, ids_ridge_l2 = snap0.search_legacy_faiss(q1_ridge, topk=100, nprobe=nprobe)
    results["methods_unnormalized_l2"]["Query_Ridge_Linear"] = evaluate_retrieval(ids_ridge_l2, **eval_kw)

    # Baseline 5: Drift-Adapter MLP (EMNLP'25 regularized hidden=256, dropout=0.1, wd=1e-2 + val early stopping)
    t0 = time.perf_counter()
    mlp_q2l = fit_drift_adapter_mlp(z1_cal, z0_hat_cal, device="cuda")
    fit_mlp_s = time.perf_counter() - t0
    q1_mlp = apply_mlp_adapter(q1, mlp_q2l)
    _, ids_mlp_cos, _ = cos_eval0.search(q1_mlp, topk=100, nprobe=nprobe)
    res_mlp = evaluate_retrieval(ids_mlp_cos, **eval_kw)
    res_mlp["fit_seconds"] = fit_mlp_s
    results["methods"]["Drift_Adapter_MLP_Q2L"] = res_mlp
    _, ids_mlp_l2 = snap0.search_legacy_faiss(q1_mlp, topk=100, nprobe=nprobe)
    results["methods_unnormalized_l2"]["Drift_Adapter_MLP_Q2L"] = evaluate_retrieval(ids_mlp_l2, **eval_kw)

    # Baseline 6: DMR (Dequantize -> Regularized Forward MLP Lift -> Rebuild New PQ Index + symmetric cosine)
    snap_dmr, dmr_stats = run_dmr_rebuild_baseline(
        snap0, z0_cal, z1_cal, nlist=nlist, M_new=M_new, use_opq=use_opq, device="cuda"
    )
    cos_eval_dmr = CARATPQTransport.from_legacy_identity_gpu(snap_dmr, use_norm_lut=True, device="cuda")
    _, ids_dmr_cos, _ = cos_eval_dmr.search(q1, topk=100, nprobe=nprobe)
    res_dmr = evaluate_retrieval(ids_dmr_cos, **eval_kw)
    res_dmr.update(dmr_stats)
    results["methods"]["DMR_Dequant_Map_Requant"] = res_dmr
    _, ids_dmr_l2 = snap_dmr.search_legacy_faiss(q1, topk=100, nprobe=nprobe)
    results["methods_unnormalized_l2"]["DMR_Dequant_Map_Requant"] = evaluate_retrieval(ids_dmr_l2, **eval_kw)
    del cos_eval0, cos_eval_dmr
    torch.cuda.empty_cache()

    # Proposed: CARAT-PQ (Full: Stage 1 + Stage 2 Voronoi Graph Lifting + Stage 3 Native Route & Static Norm LUT)
    carat_full = CARATPQTransport(_build_cfg(), device="cuda").fit(snap0, z0_cal, z1_cal)
    _, ids_carat, tel_carat = carat_full.search(q1, topk=100, nprobe=nprobe)
    res_carat = evaluate_retrieval(ids_carat, **eval_kw)
    res_carat.update(carat_full.fit_stats)
    res_carat.update(tel_carat)
    results["methods"]["CARAT_PQ_Full"] = res_carat

    if run_ablations:
        ablations: Dict[str, CARATPQConfig] = {
            "Abl_1_Global_NoNorm_LegacyRoute": _build_cfg(
                lambda_pq=0.0,
                use_voronoi_bias=False,
                use_voronoi_lowrank=False,
                routing_mode="legacy",
                use_norm_lut=False,
            ),
            "Abl_2_Global_WithNorm_LegacyRoute": _build_cfg(
                lambda_pq=0.50,
                use_voronoi_bias=False,
                use_voronoi_lowrank=False,
                routing_mode="legacy",
                use_norm_lut=True,
            ),
            "Abl_3_Full_NoNormLUT": _build_cfg(
                use_norm_lut=False,
            ),
            "Abl_4_Full_LegacyRoute": _build_cfg(
                routing_mode="legacy",
            ),
            "Abl_5_Full_NoGraphLaplacian": _build_cfg(
                bias_laplacian=0.0,
            ),
            "Abl_6_PureStiefel_Gamma0": _build_cfg(
                polar_gamma=0.0,
            ),
            "Abl_7_WithLocalJacobian_Rank16": _build_cfg(
                use_voronoi_lowrank=True,
                local_rank=16,
            ),
            "Abl_8_NoPQNoisePenalty_Lambda0": _build_cfg(
                lambda_pq=0.0,
            ),
        }
        results["ablations"] = {}
        for ab_name, ab_cfg in ablations.items():
            tr_ab = CARATPQTransport(ab_cfg, device="cuda").fit(snap0, z0_cal, z1_cal)
            _, ids_ab, _ = tr_ab.search(q1, topk=100, nprobe=nprobe)
            results["ablations"][ab_name] = evaluate_retrieval(ids_ab, **eval_kw)

    for mname, mres in results["methods"].items():
        l2_str = ""
        if mname in results["methods_unnormalized_l2"]:
            l2_str = f" (FAISS-L2 mAP={results['methods_unnormalized_l2'][mname]['mAP@100']:5.2f}%)"
        print(
            f"  {mname:26s} | R@1={mres['R@1']:6.2f}% | R@10={mres['R@10']:6.2f}% | "
            f"mAP@100={mres['mAP@100']:6.2f}%{l2_str}"
        )
    if run_ablations:
        print("  --- Ablations ---")
        for ab_name, ab_res in results["ablations"].items():
            print(
                f"  {ab_name:36s} | R@1={ab_res['R@1']:6.2f}% | mAP@100={ab_res['mAP@100']:6.2f}%"
            )
    return results


def run_vision_and_crossmodal_suites(
    suites: List[str],
    out_file: Path,
    seed: int = 42,
) -> Dict[str, Any]:
    suite_out: Dict[str, Any] = {
        "provenance": collect_run_metadata(seed=seed, cwd=ROOT),
    }
    reset_gpu_peak_mem()
    IDX_CACHE_ROOT.mkdir(parents=True, exist_ok=True)

    dn_b16 = None
    if "domainnet" in suites or "mscoco_t2i" in suites:
        dn_b16 = np.load(CACHE_ROOT / "domainnet" / "clip_b16.npz")

    if "domainnet" in suites:
        dn_meta = np.load(CACHE_ROOT / "domainnet" / "metadata.npz")
        assert dn_b16 is not None
        snap0_dn = build_faiss_ivfpq_snapshot(
            dn_b16["gallery"],
            nlist=128,
            M=64,
            nbits=8,
            use_opq=True,
            seed=seed,
            cache_path=IDX_CACHE_ROOT / "dn_clipb16_opq64_ivf128.faiss",
        )
        for tgt_key, tgt_label in [
            ("siglip2_b16", "SigLIP2-B (768D)"),
            ("dinov2_b14", "DINOv2-B/14 (768D)"),
            ("clip_l14", "CLIP-L/14 (768D)"),
        ]:
            dn_tgt = np.load(CACHE_ROOT / "domainnet" / f"{tgt_key}.npz")
            suite_out[f"domainnet_clipb16_to_{tgt_key}"] = run_single_upgrade_suite(
                suite_name=f"DomainNet: CLIP-B/16 (512D) -> {tgt_label}",
                g0=dn_b16["gallery"],
                g1_oracle=dn_tgt["gallery"],
                z0_cal=dn_b16["cal"],
                z1_cal=dn_tgt["cal"],
                q0=dn_b16["query"],
                q1=dn_tgt["query"],
                nlist=128,
                M_old=64,
                M_new=64,
                nprobe=16,
                use_opq=True,
                query_labels=dn_meta["query_labels"],
                gallery_labels=dn_meta["gallery_labels"],
                run_ablations=(tgt_key == "siglip2_b16"),
                prebuilt_snap0=snap0_dn,
                oracle_cache_path=IDX_CACHE_ROOT / f"dn_{tgt_key}_opq64_ivf128.faiss",
            )

        # Same-dimension heterogeneous visual upgrade (d0 = d1 = 768): CLIP-L/14 (768D) -> DINOv2-B/14 (768D)
        dn_l14 = np.load(CACHE_ROOT / "domainnet" / "clip_l14.npz")
        dn_dino = np.load(CACHE_ROOT / "domainnet" / "dinov2_b14.npz")
        snap0_dn_l14 = build_faiss_ivfpq_snapshot(
            dn_l14["gallery"],
            nlist=128,
            M=64,
            nbits=8,
            use_opq=True,
            seed=seed,
            cache_path=IDX_CACHE_ROOT / "dn_clip_l14_opq64_ivf128.faiss",
        )
        suite_out["domainnet_clipl14_to_dinov2_b14"] = run_single_upgrade_suite(
            suite_name="DomainNet Same-Dim: CLIP-L/14 (768D) -> DINOv2-B/14 (768D)",
            g0=dn_l14["gallery"],
            g1_oracle=dn_dino["gallery"],
            z0_cal=dn_l14["cal"],
            z1_cal=dn_dino["cal"],
            q0=dn_l14["query"],
            q1=dn_dino["query"],
            nlist=128,
            M_old=64,
            M_new=64,
            nprobe=16,
            use_opq=True,
            query_labels=dn_meta["query_labels"],
            gallery_labels=dn_meta["gallery_labels"],
            run_ablations=False,
            prebuilt_snap0=snap0_dn_l14,
            oracle_cache_path=IDX_CACHE_ROOT / "dn_dinov2_b14_opq64_ivf128.faiss",
        )

    # 2. SOP Open-Set Class-Disjoint Product Upgrade (80,794 gallery, 10,000 disjoint-class cal, 5,000 unseen queries)
    if "sop" in suites:
        sop_meta = np.load(CACHE_ROOT / "sop" / "metadata.npz")
        cal_mask = sop_meta["cal_mask_gal"]
        tgal_mask = sop_meta["test_mask_gal"]
        tqry_mask = sop_meta["test_mask_qry"]

        sop_b16 = np.load(CACHE_ROOT / "sop" / "clip_b16.npz")
        rng = np.random.default_rng(seed)
        cal_indices = np.where(cal_mask)[0]
        sel_cal = rng.choice(cal_indices, size=min(10000, cal_indices.size), replace=False)
        tqry_indices = np.where(tqry_mask)[0][:5000]

        g0_sop = sop_b16["gallery_all"][tgal_mask]
        snap0_sop = build_faiss_ivfpq_snapshot(
            g0_sop,
            nlist=512,
            M=64,
            nbits=8,
            use_opq=True,
            seed=seed,
            cache_path=IDX_CACHE_ROOT / "sop80k_clipb16_ivf512_opq64.faiss",
        )
        for tgt_key, tgt_label in [
            ("siglip2_b16", "SigLIP2-B (768D)"),
            ("dinov2_b14", "DINOv2-B/14 (768D)"),
        ]:
            sop_tgt = np.load(CACHE_ROOT / "sop" / f"{tgt_key}.npz")
            suite_out[f"sop_80k_clipb16_to_{tgt_key}"] = run_single_upgrade_suite(
                suite_name=f"SOP Open-Set (80k Gal): CLIP-B/16 (512D) -> {tgt_label}",
                g0=g0_sop,
                g1_oracle=sop_tgt["gallery_all"][tgal_mask],
                z0_cal=sop_b16["gallery_all"][sel_cal],
                z1_cal=sop_tgt["gallery_all"][sel_cal],
                q0=sop_b16["query_all"][tqry_indices],
                q1=sop_tgt["query_all"][tqry_indices],
                nlist=512,
                M_old=64,
                M_new=64,
                nprobe=16,
                use_opq=True,
                query_labels=sop_meta["qry_cls"][tqry_indices],
                gallery_labels=sop_meta["gal_cls"][tgal_mask],
                run_ablations=(tgt_key == "siglip2_b16"),
                prebuilt_snap0=snap0_sop,
                oracle_cache_path=IDX_CACHE_ROOT / f"sop80k_{tgt_key}_ivf512_opq64.faiss",
            )

    # 3. Cross-Modal Zero-Shot Text-to-Image Upgrade on Image-Only Calibrated PQ Index
    if "mscoco_t2i" in suites:
        assert dn_b16 is not None
        coco_meta = np.load(CACHE_ROOT / "mscoco5k" / "metadata.npz")
        coco_b16 = np.load(CACHE_ROOT / "mscoco5k" / "clip_b16.npz")
        gt_pos = [{int(gid)} for gid in coco_meta["caption_to_gal_id"]]

        g0_cm = np.concatenate([coco_b16["gal_img"], dn_b16["gallery"]], axis=0)
        z0_cal_cm = np.concatenate([coco_b16["cal_img"], dn_b16["cal"]], axis=0)
        snap0_cm = build_faiss_ivfpq_snapshot(
            g0_cm,
            nlist=128,
            M=64,
            nbits=8,
            use_opq=True,
            seed=seed,
            cache_path=IDX_CACHE_ROOT / "mscoco23k_clipb16_ivf128_opq64.faiss",
        )

        for tgt_key, tgt_label in [
            ("siglip2_b16", "SigLIP2-B Text Query (768D)"),
            ("clip_l14", "CLIP-L/14 Text Query (768D)"),
        ]:
            coco_tgt = np.load(CACHE_ROOT / "mscoco5k" / f"{tgt_key}.npz")
            dn_tgt = np.load(CACHE_ROOT / "domainnet" / f"{tgt_key}.npz")
            g1_cm = np.concatenate([coco_tgt["gal_img"], dn_tgt["gallery"]], axis=0)
            z1_cal_cm = np.concatenate([coco_tgt["cal_img"], dn_tgt["cal"]], axis=0)

            suite_out[f"mscoco23k_t2i_clipb16_to_{tgt_key}"] = run_single_upgrade_suite(
                suite_name=f"Cross-Modal T2I (23.1k Image PQ, Image-Only Cal): CLIP-B/16 (512D) -> {tgt_label}",
                g0=g0_cm,
                g1_oracle=g1_cm,
                z0_cal=z0_cal_cm,
                z1_cal=z1_cal_cm,
                q0=coco_b16["qry_txt"],
                q1=coco_tgt["qry_txt"],
                nlist=128,
                M_old=64,
                M_new=64,
                nprobe=16,
                use_opq=True,
                gt_positives=gt_pos,
                run_ablations=(tgt_key == "siglip2_b16"),
                prebuilt_snap0=snap0_cm,
                oracle_cache_path=IDX_CACHE_ROOT / f"mscoco23k_{tgt_key}_ivf128_opq64.faiss",
            )

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(suite_out, indent=2) + "\n")
    print(f"\n[Vision & Cross-Modal] Saved results to {out_file}")
    return suite_out


def run_voronoi_routing_1m(out_file: Path, seed: int = 2026) -> Dict[str, Any]:
    """Coarse IVF Voronoi routing (nprobe sweep) & 1,000,000-vector compressed PQ scalability."""
    print("\n==================== 1M IVF1024-OPQ64 Routing & Latency Sweep ====================")
    reset_gpu_peak_mem()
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
    sop_gal_test = sop_b16["gallery_all"][tgal_mask]

    real_base = np.concatenate([coco_b16["gal_img"], dn_b16["gallery"], sop_gal_test], axis=0)
    n_target = 1_000_000
    n_synth = n_target - real_base.shape[0]

    idx_cache_1m = IDX_CACHE_ROOT / "1m_clipb16_ivf1024_opq64.faiss"
    if idx_cache_1m.exists():
        print(f"Loading cached 1,000,000-vector FAISS IVF1024-OPQ64 index from {idx_cache_1m}...")
        dummy_g = np.empty((n_target, 512), dtype=np.float32)
        snap_1m = build_faiss_ivfpq_snapshot(
            dummy_g, nlist=1024, M=64, nbits=8, use_opq=True, cache_path=idx_cache_1m
        )
        del dummy_g, real_base
    else:
        rng_synth = np.random.default_rng(seed)
        mean_r = real_base.mean(axis=0).astype(np.float64)
        cov_r = np.cov((real_base - mean_r).T) + 1e-5 * np.eye(512)
        L_chol = np.linalg.cholesky(cov_r).astype(np.float32)

        z_noise = rng_synth.standard_normal((n_synth, 512), dtype=np.float32)
        synth_vecs = z_noise @ L_chol.T + mean_r.astype(np.float32)[None, :]
        synth_vecs /= np.linalg.norm(synth_vecs, axis=1, keepdims=True)

        g0_1m = np.concatenate([real_base, synth_vecs], axis=0)
        del synth_vecs, z_noise, real_base
        print("Building 1,000,000-vector FAISS IVF1024-OPQ64 index on GPU...")
        snap_1m = build_faiss_ivfpq_snapshot(
            g0_1m, nlist=1024, M=64, nbits=8, use_opq=True, seed=42, cache_path=idx_cache_1m
        )
        del g0_1m

    n_coco_g = coco_b16["gal_img"].shape[0]
    n_dn_g = dn_b16["gallery"].shape[0]
    gal_labels_1m = np.full((n_target,), -1, dtype=np.int32)
    gal_labels_1m[n_coco_g : n_coco_g + n_dn_g] = dn_meta["gallery_labels"]
    gt_pos_coco_1m = [{int(gid)} for gid in coco_meta["caption_to_gal_id"]]

    rng = np.random.default_rng(seed)
    cal_sop_idx = rng.choice(np.where(cal_mask)[0], size=4000, replace=False)
    z0_cal_1m = np.concatenate([coco_b16["cal_img"], dn_b16["cal"], sop_b16["gallery_all"][cal_sop_idx]], axis=0)
    z1_cal_1m = np.concatenate([coco_sig["cal_img"], dn_sig["cal"], sop_sig["gallery_all"][cal_sop_idx]], axis=0)
    _, _, z0_hat_cal_1m = snap_1m.quantize_external_vectors(z0_cal_1m)

    cos_1m = CARATPQTransport.from_legacy_identity_gpu(snap_1m, use_norm_lut=True, device="cuda")
    carat_native = CARATPQTransport(
        _build_cfg(routing_mode="native"), device="cuda"
    ).fit(snap_1m, z0_cal_1m, z1_cal_1m)
    carat_legacy_route = CARATPQTransport(
        _build_cfg(routing_mode="legacy"), device="cuda"
    ).fit(snap_1m, z0_cal_1m, z1_cal_1m)
    carat_global_only = CARATPQTransport(
        _build_cfg(
            use_voronoi_bias=False,
            use_voronoi_lowrank=False,
            routing_mode="legacy",
        ),
        device="cuda",
    ).fit(snap_1m, z0_cal_1m, z1_cal_1m)

    mlp_q2l = fit_drift_adapter_mlp(z1_cal_1m, z0_hat_cal_1m, device="cuda")
    proc_params = fit_rectangular_procrustes_q2l(z0_hat_cal_1m, z1_cal_1m)

    q1_dn_mlp = apply_mlp_adapter(dn_sig["query"], mlp_q2l)
    q1_dn_proc = apply_procrustes_q2l(dn_sig["query"], proc_params)
    q1_coco_mlp = apply_mlp_adapter(coco_sig["qry_txt"][:3500], mlp_q2l)
    q1_coco_proc = apply_procrustes_q2l(coco_sig["qry_txt"][:3500], proc_params)

    eval_dn = dict(query_labels=dn_meta["query_labels"], gallery_labels=gal_labels_1m, map_k=100)
    eval_t2i = dict(gt_positives=gt_pos_coco_1m[:3500], map_k=100)

    sweep_results: Dict[str, Any] = {
        "provenance": collect_run_metadata(seed=seed, cwd=ROOT),
        "meta": {
            "n_total": n_target,
            "n_real_vectors": int(n_coco_g + n_dn_g + sop_gal_test.shape[0]),
            "n_cal": int(z0_cal_1m.shape[0]),
            "nlist": 1024,
            "M": 64,
            "compressed_pq_codes_mb": snap_1m.compressed_code_bytes / (1024.0 ** 2),
            "faiss_1m_build_seconds": snap_1m.build_seconds,
            "carat_fit_stats": carat_native.fit_stats,
        },
        "nprobe_sweep_visual_1m": {},
        "nprobe_sweep_t2i_1m": {},
    }

    print("  --- 1M Visual Retrieval (DomainNet Queries -> 1M IVF1024-OPQ64, Symmetric Cosine) ---")
    for nprobe in [4, 8, 16, 32, 64, 128]:
        row: Dict[str, Any] = {}
        _, ids_leg, _ = cos_1m.search(dn_b16["query"], topk=100, nprobe=nprobe)
        row["Legacy_512_PQ"] = evaluate_retrieval(ids_leg, **eval_dn)

        _, ids_pr, _ = cos_1m.search(q1_dn_proc, topk=100, nprobe=nprobe)
        row["Query_Procrustes"] = evaluate_retrieval(ids_pr, **eval_dn)

        _, ids_ml, _ = cos_1m.search(q1_dn_mlp, topk=100, nprobe=nprobe)
        row["Drift_Adapter_MLP"] = evaluate_retrieval(ids_ml, **eval_dn)

        _, ids_gl, _ = carat_global_only.search(dn_sig["query"], topk=100, nprobe=nprobe)
        row["Global_Lift_LegacyRoute"] = evaluate_retrieval(ids_gl, **eval_dn)

        _, ids_lr, _ = carat_legacy_route.search(dn_sig["query"], topk=100, nprobe=nprobe)
        row["CARAT_LegacyRoute"] = evaluate_retrieval(ids_lr, **eval_dn)

        _, ids_nat, tel_nat = carat_native.search(dn_sig["query"], topk=100, nprobe=nprobe)
        res_nat = evaluate_retrieval(ids_nat, **eval_dn)
        res_nat.update(tel_nat)
        row["CARAT_NativeRoute_Full"] = res_nat

        sweep_results["nprobe_sweep_visual_1m"][str(nprobe)] = row
        print(
            f"  [Vis 1M] nprobe={nprobe:3d} | Legacy={row['Legacy_512_PQ']['mAP@100']:5.2f}% | "
            f"Procrustes={row['Query_Procrustes']['mAP@100']:5.2f}% | "
            f"DriftMLP={row['Drift_Adapter_MLP']['mAP@100']:5.2f}% | "
            f"GlobLift={row['Global_Lift_LegacyRoute']['mAP@100']:5.2f}% | "
            f"CARAT(Leg)={row['CARAT_LegacyRoute']['mAP@100']:5.2f}% | "
            f"CARAT(Nat)={res_nat['mAP@100']:5.2f}% ({res_nat['us_per_query']:.1f} us/q, {res_nat['qps']:.0f} QPS)"
        )

    print("  --- 1M Cross-Modal T2I Retrieval (3,500 Text Queries -> 1M Image IVF1024-OPQ64, Symmetric Cosine) ---")
    for nprobe in [8, 16, 32, 64, 128]:
        row_t: Dict[str, Any] = {}
        _, ids_leg, _ = cos_1m.search(coco_b16["qry_txt"][:3500], topk=100, nprobe=nprobe)
        row_t["Legacy_512_PQ"] = evaluate_retrieval(ids_leg, **eval_t2i)

        _, ids_pr, _ = cos_1m.search(q1_coco_proc, topk=100, nprobe=nprobe)
        row_t["Query_Procrustes"] = evaluate_retrieval(ids_pr, **eval_t2i)

        _, ids_ml, _ = cos_1m.search(q1_coco_mlp, topk=100, nprobe=nprobe)
        row_t["Drift_Adapter_MLP"] = evaluate_retrieval(ids_ml, **eval_t2i)

        _, ids_lr, _ = carat_legacy_route.search(coco_sig["qry_txt"][:3500], topk=100, nprobe=nprobe)
        row_t["CARAT_LegacyRoute"] = evaluate_retrieval(ids_lr, **eval_t2i)

        _, ids_nat, tel_nat = carat_native.search(coco_sig["qry_txt"][:3500], topk=100, nprobe=nprobe)
        res_nat = evaluate_retrieval(ids_nat, **eval_t2i)
        res_nat.update(tel_nat)
        row_t["CARAT_NativeRoute_Full"] = res_nat

        sweep_results["nprobe_sweep_t2i_1m"][str(nprobe)] = row_t
        print(
            f"  [T2I 1M] nprobe={nprobe:3d} | Legacy={row_t['Legacy_512_PQ']['mAP@100']:5.2f}% | "
            f"Procrustes={row_t['Query_Procrustes']['mAP@100']:5.2f}% | "
            f"DriftMLP={row_t['Drift_Adapter_MLP']['mAP@100']:5.2f}% | "
            f"CARAT(LegRoute)={row_t['CARAT_LegacyRoute']['mAP@100']:5.2f}% | "
            f"CARAT(Native)={res_nat['mAP@100']:5.2f}% (R@10={res_nat['R@10']:5.2f}%)"
        )

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(sweep_results, indent=2) + "\n")
    print(f"\n[1M Routing] Saved sweep results to {out_file}")
    return sweep_results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run visual, open-set SOP, zero-shot MSCOCO T2I, same-dim, and 1M Voronoi routing benchmarks (Tables 3, 5 & Fig. S-2)."
    )
    parser.add_argument(
        "--suites",
        nargs="+",
        default=["domainnet", "sop", "mscoco_t2i", "routing_1m"],
        choices=["domainnet", "sop", "mscoco_t2i", "routing_1m"],
        help="Benchmark suites to execute (default: domainnet sop mscoco_t2i routing_1m).",
    )
    parser.add_argument(
        "--out-vision",
        type=Path,
        default=OUT_ROOT / "vision_and_crossmodal.json",
        help="Output JSON path for DomainNet/SOP/MSCOCO suites.",
    )
    parser.add_argument(
        "--out-routing",
        type=Path,
        default=OUT_ROOT / "voronoi_routing_1m.json",
        help="Output JSON path for 1M Voronoi routing sweeps.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic calibration seed.")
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
    configure_cpu_threads(20)

    vis_sub = [s for s in args.suites if s in ("domainnet", "sop", "mscoco_t2i")]
    run_1m = "routing_1m" in args.suites
    needed_vis: Dict[str, Set[str]] = {}
    if "domainnet" in args.suites:
        needed_vis.setdefault("domainnet", set()).update(["clip_b16", "siglip2_b16", "dinov2_b14", "clip_l14"])
    if "sop" in args.suites:
        needed_vis.setdefault("sop", set()).update(["clip_b16", "siglip2_b16", "dinov2_b14"])
    if "mscoco_t2i" in args.suites:
        needed_vis.setdefault("domainnet", set()).update(["clip_b16", "siglip2_b16", "clip_l14"])
        needed_vis.setdefault("mscoco5k", set()).update(["clip_b16", "siglip2_b16", "clip_l14"])
    if run_1m:
        for ds_k in ("domainnet", "sop", "mscoco5k"):
            needed_vis.setdefault(ds_k, set()).update(["clip_b16", "siglip2_b16"])
    for ds_k, mod_set in needed_vis.items():
        ensure_cached_visual_features(
            CACHE_ROOT,
            [ds_k],
            sorted(mod_set),
            ROOT,
            caller="run_vision_and_crossmodal",
            no_tqdm=args.no_tqdm,
            log_interval=args.log_interval,
        )
    n_stages = int(bool(vis_sub)) + int(run_1m)
    stage_i = 0
    if vis_sub:
        stage_i += 1
        print_stage(stage_i, n_stages, f"Visual & Cross-Modal Suites ({', '.join(vis_sub)})")
        run_vision_and_crossmodal_suites(vis_sub, out_file=args.out_vision, seed=args.seed)
    if run_1m:
        stage_i += 1
        print_stage(stage_i, n_stages, "1M IVF1024-OPQ64 Voronoi Routing & Latency Sweep")
        run_voronoi_routing_1m(out_file=args.out_routing, seed=2026)


if __name__ == "__main__":
    main()
