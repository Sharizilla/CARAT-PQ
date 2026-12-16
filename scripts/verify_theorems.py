"""Automated numerical witness & tightness audit for CARAT-PQ Theorems 1-3 and Proposition 1."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from carat_pq import (
    CARATPQConfig,
    CARATPQTransport,
    add_progress_args,
    build_faiss_ivfpq_snapshot,
    collect_run_metadata,
    compute_spearman_gumbel_fusion_weights,
    fuse_hybrid_shard_scores,
    print_stage,
    seed_everything,
)

CACHE_ROOT = Path(os.environ.get("CARAT_CACHE_ROOT", str(ROOT / "cache")))
OUT_ROOT = Path(os.environ.get("CARAT_OUT_ROOT", str(ROOT / "outputs")))


def ensure_theorem_prerequisite_embeddings(no_tqdm: bool = False, log_interval: int = 20) -> None:
    """Automatically extract required cached .npz embeddings on cold-start runs instead of crashing."""
    vis_needed = [
        CACHE_ROOT / "mscoco5k" / "clip_b16.npz",
        CACHE_ROOT / "mscoco5k" / "siglip2_b16.npz",
        CACHE_ROOT / "domainnet" / "clip_b16.npz",
        CACHE_ROOT / "domainnet" / "siglip2_b16.npz",
    ]
    if any(not p.exists() for p in vis_needed):
        data_root = Path(os.environ.get("CARAT_DATA_ROOT", str(Path.home() / "work" / "datasets" / "retrieval")))
        if not (data_root / "domainnet").exists() or not (data_root / "mscoco5k").exists():
            missing_str = ", ".join(str(p) for p in vis_needed if not p.exists())
            raise SystemExit(
                f"[verify_theorems] Missing cached visual features ({missing_str}) and raw datasets were not found at {data_root}.\n"
                "Set CARAT_DATA_ROOT / CARAT_MODEL_ROOT and run `python benchmarks/extract_vision_features.py --datasets domainnet mscoco5k --models clip_b16 siglip2_b16`."
            )
        cmd = [
            sys.executable,
            "-u",
            str(ROOT / "benchmarks" / "extract_vision_features.py"),
            "--datasets",
            "domainnet",
            "mscoco5k",
            "--models",
            "clip_b16",
            "siglip2_b16",
            "--log-interval",
            str(log_interval),
        ]
        if no_tqdm:
            cmd.append("--no-tqdm")
        print("[verify_theorems] Cold-start detected: extracting DomainNet & MSCOCO-5K visual embeddings...")
        subprocess.run(cmd, cwd=str(ROOT), check=True)

    fiqa_needed = [
        CACHE_ROOT / "beir" / "fiqa" / "minilm_l6_384.npz",
        CACHE_ROOT / "beir" / "fiqa" / "bge_large_1024.npz",
    ]
    if any(not p.exists() for p in fiqa_needed):
        print("[verify_theorems] Cold-start detected: extracting BEIR FiQA text embeddings...")
        from benchmarks.run_beir_rag_and_hybrid import get_or_extract_beir_embeddings

        get_or_extract_beir_embeddings(
            "fiqa",
            ["minilm_l6_384", "bge_large_1024"],
            no_tqdm=no_tqdm,
            log_interval=log_interval,
        )


def verify_theorem1_nullspace_cone_and_adc() -> Dict[str, Any]:
    """Verify Theorem 1(a) Ky Fan nullspace floor, 1(b) out-of-sample cone-drift vs Q2L, and 1(c) K_obs rank & O(1) ADC."""
    coco_b16 = np.load(CACHE_ROOT / "mscoco5k" / "clip_b16.npz")
    coco_sig = np.load(CACHE_ROOT / "mscoco5k" / "siglip2_b16.npz")
    dn_b16 = np.load(CACHE_ROOT / "domainnet" / "clip_b16.npz")
    dn_sig = np.load(CACHE_ROOT / "domainnet" / "siglip2_b16.npz")

    z0_cal = np.concatenate([coco_b16["cal_img"], dn_b16["cal"]], axis=0).astype(np.float64)
    z1_cal = np.concatenate([coco_sig["cal_img"], dn_sig["cal"]], axis=0).astype(np.float64)
    d0, d1 = z0_cal.shape[1], z1_cal.shape[1]

    # 1(a): Ky Fan tail-spectrum lower bound on real SigLIP2 768-D embeddings projected through any 512-D bottleneck
    z1_test = dn_sig["gallery"].astype(np.float64)
    z1_c = z1_test - z1_test.mean(axis=0, keepdims=True)
    cov_11 = (z1_c.T @ z1_c) / len(z1_c)
    eig_vals = np.sort(np.linalg.eigvalsh(cov_11))[::-1]
    ky_fan_lower_bound = float(np.sum(eig_vals[d0:]))
    total_var = float(np.sum(eig_vals))

    # Verify attainment by top-d0 principal projector Q_{1:d0} Q_{1:d0}^T and empirical Procrustes bound
    eig_all, Q_all = np.linalg.eigh(cov_11)
    Q_top = Q_all[:, np.argsort(eig_all)[::-1][:d0]]
    attained_pca_loss = float(np.mean(np.sum((z1_c - (z1_c @ Q_top) @ Q_top.T) ** 2, axis=1)))
    assert abs(attained_pca_loss - ky_fan_lower_bound) < 1e-10, "Ky Fan infimum attainment check failed"

    U_cal, _, Vt_cal = np.linalg.svd((z1_cal - z1_cal.mean(0)).T @ (z0_cal - z0_cal.mean(0)), full_matrices=False)
    A_proc = Vt_cal.T @ U_cal.T  # (d0, d1): exact Rectangular Procrustes Q_01 = V_{10} U_{10}^T
    P_opt = np.linalg.lstsq((z1_c @ A_proc.T), z1_c, rcond=None)[0].T  # optimal linear decoder (d1, d0)
    emp_proc_loss = float(np.mean(np.sum((z1_c - (z1_c @ A_proc.T) @ P_opt.T) ** 2, axis=1)))
    assert emp_proc_loss + 1e-10 >= ky_fan_lower_bound, "Violated Ky Fan nullspace lower bound"

    # 1(b): Modality cone-gap drift vector norm ||\delta_drift||_2 on genuinely held-out 23,100-image gallery
    mu1_img_cal = z1_cal.mean(axis=0)
    mu0_img_cal = z0_cal.mean(axis=0)
    g0_gal = np.concatenate([coco_b16["gal_img"], dn_b16["gallery"]], axis=0)
    g1_gal = np.concatenate([coco_sig["gal_img"], dn_sig["gallery"]], axis=0).astype(np.float64)
    mu1_gal_true = g1_gal.mean(axis=0)
    mu1_txt = coco_sig["qry_txt"].astype(np.float64).mean(axis=0)
    mu0_txt = coco_b16["qry_txt"].astype(np.float64).mean(axis=0)
    delta_gap_1 = mu1_txt - mu1_gal_true
    delta_0 = mu0_txt - g0_gal.astype(np.float64).mean(axis=0)

    Z1c = z1_cal - mu1_img_cal
    Z0c = z0_cal - mu0_img_cal
    S11 = (Z1c.T @ Z1c) / len(Z1c)
    A_ridge = np.linalg.solve(S11 + 1e-2 * (np.trace(S11) / d1) * np.eye(d1), (Z1c.T @ Z0c) / len(Z1c)).T
    drift_q2l = A_ridge @ (mu1_txt - mu1_img_cal) - (mu0_txt - mu0_img_cal)
    drift_q2l_norm = float(np.linalg.norm(drift_q2l))

    idx_cache = CACHE_ROOT / "indices"
    snap_cm = build_faiss_ivfpq_snapshot(
        g0_gal, nlist=128, M=64, nbits=8, use_opq=True, backend="gpu",
        cache_path=(idx_cache / "mscoco23k_clipb16_ivf128_opq64.faiss") if idx_cache.exists() else None,
    )
    carat_cm = CARATPQTransport(CARATPQConfig(), device="cuda").fit(
        snap_cm, z0_cal.astype(np.float32), z1_cal.astype(np.float32)
    )
    # Out-of-sample held-out gallery (23,100 unseen images) Stage 1+2 lifted mean vs true gallery target mean:
    g0_cm_rec = snap_cm.reconstruct_all_from_codes()
    cell_cm = np.zeros(snap_cm.ntotal, dtype=np.int64)
    for c in range(snap_cm.nlist):
        cell_cm[snap_cm.invlist_ids[c]] = c
    Wg_cm = carat_cm.W_glob_f32.cpu().numpy().astype(np.float64)
    bg_cm = carat_cm.b_glob_f32.cpu().numpy().astype(np.float64)
    hc_cm = carat_cm.h_cells_t.cpu().numpy().astype(np.float64)
    delta_orig_cm = g0_cm_rec.astype(np.float64) - snap_cm.orig_centroids[cell_cm].astype(np.float64)
    lifted_gal_stage12 = hc_cm[cell_cm] + delta_orig_cm @ Wg_cm.T
    oos_stage12_drift_norm = float(np.linalg.norm(lifted_gal_stage12.mean(axis=0) - mu1_gal_true))
    lifted_gal_unit = lifted_gal_stage12 / np.maximum(np.linalg.norm(lifted_gal_stage12, axis=1, keepdims=True), 1e-8)
    oos_stage123_cone_cosine = float(
        np.dot(lifted_gal_unit.mean(axis=0), mu1_gal_true)
        / (np.linalg.norm(lifted_gal_unit.mean(axis=0)) * np.linalg.norm(mu1_gal_true))
    )
    _, _, z0_hat_cal_cm = snap_cm.quantize_external_vectors(z0_cal.astype(np.float32))
    # Also verify Theorem 1(a)/(b) witnesses when Procrustes & Ridge are calibrated on quantized \hat{z}_j^{(0)}:
    mu0_hat_cal_cm = z0_hat_cal_cm.astype(np.float64).mean(axis=0)
    Z0_hat_c_cm = z0_hat_cal_cm.astype(np.float64) - mu0_hat_cal_cm
    U_qcal, _, Vt_qcal = np.linalg.svd(Z1c.T @ Z0_hat_c_cm, full_matrices=False)
    A_proc_quant = Vt_qcal.T @ U_qcal.T
    P_opt_quant = np.linalg.lstsq((z1_c @ A_proc_quant.T), z1_c, rcond=None)[0].T
    emp_proc_quant_loss = float(np.mean(np.sum((z1_c - (z1_c @ A_proc_quant.T) @ P_opt_quant.T) ** 2, axis=1)))
    assert emp_proc_quant_loss + 1e-10 >= ky_fan_lower_bound, "Quantized-cal Procrustes violated Ky Fan lower bound"
    A_ridge_quant = np.linalg.solve(
        S11 + 1e-2 * (np.trace(S11) / d1) * np.eye(d1),
        (Z1c.T @ Z0_hat_c_cm) / len(Z1c),
    ).T
    drift_q2l_quant_norm = float(
        np.linalg.norm(A_ridge_quant @ (mu1_txt - mu1_img_cal) - (mu0_txt - mu0_hat_cal_cm))
    )
    stage1_cal_identity_err = float(np.linalg.norm((z0_hat_cal_cm.astype(np.float64).mean(0) @ Wg_cm.T + bg_cm) - mu1_img_cal))
    assert stage1_cal_identity_err < 1e-6
    assert oos_stage12_drift_norm < 0.05, f"Out-of-sample gallery drift {oos_stage12_drift_norm} exceeded 0.05"
    assert drift_q2l_norm > 20.0 * oos_stage12_drift_norm, "Expected Q2L modality drift >> out-of-sample CARAT-PQ drift"
    assert drift_q2l_quant_norm > 20.0 * oos_stage12_drift_norm, (
        "Expected quantized-calibrated Q2L modality drift >> out-of-sample CARAT-PQ drift"
    )

    # 1(c): Observed non-empty cell manifold span bound min(max(0, K_obs - 1) + d0, d1) & exact single-table ADC
    snap_dn = build_faiss_ivfpq_snapshot(
        dn_b16["gallery"], nlist=128, M=64, nbits=8, use_opq=True, backend="gpu",
        cache_path=(idx_cache / "dn_clipb16_opq64_ivf128.faiss") if idx_cache.exists() else None,
    )
    carat_no_norm = CARATPQTransport(CARATPQConfig(use_norm_lut=False), device="cuda").fit(
        snap_dn, dn_b16["cal"].astype(np.float32), dn_sig["cal"].astype(np.float32)
    )
    Wg = carat_no_norm.W_glob_f32.cpu().numpy().astype(np.float64)
    hc_np = carat_no_norm.h_cells_t.cpu().numpy().astype(np.float64)
    combined_basis = np.vstack([hc_np - hc_np.mean(0), Wg.T])  # (Kc + d0, d1)
    lifted_rank = int(np.linalg.matrix_rank(combined_basis, tol=1e-6))
    k_obs = int(round(carat_no_norm.fit_stats["observed_voronoi_cells"]))
    theo_span_upper = int(min(max(0, k_obs - 1) + d0, d1))
    assert lifted_rank <= theo_span_upper, f"Lifted rank {lifted_rank} exceeded K_obs bound {theo_span_upper}"

    q_sample = dn_sig["query"][:16]
    sc_adc, id_adc, _ = carat_no_norm.search(q_sample, topk=5, nprobe=128)
    g0_rec = snap_dn.reconstruct_all_from_codes()
    cell_of = np.zeros(snap_dn.ntotal, dtype=np.int64)
    for c in range(snap_dn.nlist):
        cell_of[snap_dn.invlist_ids[c]] = c

    max_adc_err = 0.0
    q_u = q_sample / np.linalg.norm(q_sample, axis=1, keepdims=True)
    W_rot = carat_no_norm.W_glob_rot_t.cpu().numpy()
    hc_f32 = carat_no_norm.h_cells_t.cpu().numpy()
    for qi in range(16):
        gid = int(id_adc[qi, 0])
        c = int(cell_of[gid])
        delta_rot = (g0_rec[gid] @ snap_dn.R_opq.T) - snap_dn.rot_centroids[c]
        lifted_exact = hc_f32[c] + W_rot @ delta_rot
        err = abs(float(sc_adc[qi, 0]) - float(q_u[qi] @ lifted_exact))
        max_adc_err = max(max_adc_err, err)
    assert max_adc_err < 1e-5, f"Single-table ADC numerator error {max_adc_err} >= 1e-5"

    return {
        "ky_fan_nullspace_lower_bound": ky_fan_lower_bound,
        "ky_fan_attained_pca_loss": attained_pca_loss,
        "ky_fan_fraction_of_total_variance": ky_fan_lower_bound / total_var,
        "empirical_procrustes_projection_loss": emp_proc_loss,
        "empirical_procrustes_quantized_cal_loss": emp_proc_quant_loss,
        "ky_fan_inequality_verified": bool(emp_proc_loss >= ky_fan_lower_bound and emp_proc_quant_loss >= ky_fan_lower_bound),
        "modality_cone_gap_norm_siglip2": float(np.linalg.norm(delta_gap_1)),
        "q2l_cone_drift_norm": drift_q2l_norm,
        "q2l_cone_drift_quantized_cal_norm": drift_q2l_quant_norm,
        "carat_out_of_sample_gallery_drift_norm": oos_stage12_drift_norm,
        "carat_out_of_sample_cone_cosine": oos_stage123_cone_cosine,
        "carat_stage1_cal_identity_residual": stage1_cal_identity_err,
        "legacy_subspace_rank": d0,
        "observed_nonempty_voronoi_cells": k_obs,
        "theoretical_voronoi_span_upper_bound": theo_span_upper,
        "carat_voronoi_lifted_span_rank": lifted_rank,
        "single_table_adc_max_abs_error": max_adc_err,
    }


def verify_theorem2_bayes_scale_and_norm_lut_bounds() -> Dict[str, Any]:
    """Verify Theorem 2(a) Bayes trace scale optimality and 2(b) Stiefel zero-error, block-pinching & IEEE-754 FP16 bounds."""
    dn_b16 = np.load(CACHE_ROOT / "domainnet" / "clip_b16.npz")
    dn_sig = np.load(CACHE_ROOT / "domainnet" / "siglip2_b16.npz")
    idx_cache = CACHE_ROOT / "indices"
    snap = build_faiss_ivfpq_snapshot(
        dn_b16["gallery"], nlist=128, M=64, nbits=8, use_opq=True, backend="gpu",
        cache_path=(idx_cache / "dn_clipb16_opq64_ivf128.faiss") if idx_cache.exists() else None,
    )

    # 2(a): Verify eta_MMSE^* uniquely minimizes quadratic risk J(eta) across perturbed scales
    tr_mmse = CARATPQTransport(CARATPQConfig(adaptive_cone_isometry=False), device="cuda").fit(
        snap, dn_b16["cal"], dn_sig["cal"]
    )
    eta_opt = tr_mmse.fit_stats["eta_mmse_raw"]
    _, _, z0_hat = snap.quantize_external_vectors(dn_b16["cal"])
    z0_h = z0_hat.astype(np.float64)
    z0_r = dn_b16["cal"].astype(np.float64)
    z1_r = dn_sig["cal"].astype(np.float64)
    Z0c = z0_h - z0_h.mean(0)
    Z1c = z1_r - z1_r.mean(0)
    eps = z0_h - z0_r
    C10 = (Z1c.T @ Z0c) / len(Z0c)
    bcov = (Z0c.T @ Z0c + 0.50 * (eps.T @ eps)) / len(Z0c)
    W_shape = tr_mmse.W_glob_f32.cpu().numpy().astype(np.float64) / eta_opt

    def risk_j(eta_v: float) -> float:
        W = eta_v * W_shape
        return float(np.trace(Z1c.T @ Z1c) / len(Z1c) - 2.0 * np.sum(W * C10) + np.sum((W @ bcov) * W))

    j_opt = risk_j(eta_opt)
    for mult in [0.7, 0.9, 0.99, 1.01, 1.1, 1.3]:
        assert risk_j(eta_opt * mult) > j_opt, f"eta_MMSE^* failed quadratic optimality at mult={mult}"

    # 2(b)(i): Stiefel Exactness (gamma = 0 => E_cross == 0 to FP32 machine precision)
    tr_stiefel = CARATPQTransport(
        CARATPQConfig(polar_gamma=0.0, adaptive_cone_isometry=False), device="cuda"
    ).fit(snap, dn_b16["cal"], dn_sig["cal"])
    tr_mmse_fp16 = CARATPQTransport(
        CARATPQConfig(adaptive_cone_isometry=False, norm_lut_dtype="fp16"), device="cuda"
    ).fit(snap, dn_b16["cal"], dn_sig["cal"])

    def measure_norm_lut_errors(tr: CARATPQTransport, is_stiefel: bool, n_check: int = 2000) -> Dict[str, float]:
        S_np = tr.S_lut_t.cpu().numpy().astype(np.float64)
        W_rot = tr.W_glob_rot_t.cpu().numpy().astype(np.float64)
        hc = tr.h_cells_t.cpu().numpy().astype(np.float64)
        s_vals = np.linalg.svd(W_rot, compute_uv=False)
        s_max2, s_min2 = float(s_vals[0] ** 2), float(s_vals[-1] ** 2)

        abs_errs = []
        rel_errs = []
        bound_ratios = []
        checked = 0
        d_sub = snap.d_sub
        for c in range(snap.nlist):
            codes_c = snap.invlist_codes[c]
            for row_i in range(codes_c.shape[0]):
                code = codes_c[row_i]
                lut_norm2 = float(np.sum(S_np[c, np.arange(snap.M), code]))
                delta_rot = np.empty(snap.d0, dtype=np.float64)
                for m in range(snap.M):
                    delta_rot[m * d_sub : (m + 1) * d_sub] = snap.pq_codebooks[m, code[m]]
                exact_vec = hc[c] + W_rot @ delta_rot
                exact_norm2 = float(np.dot(exact_vec, exact_vec))
                err = abs(exact_norm2 - lut_norm2)
                delta_norm2 = float(np.dot(delta_rot, delta_rot))
                if is_stiefel:
                    assert err < 1e-5, f"Stiefel gamma=0 norm error {err} >= 1e-5"
                    bound_ratios.append(0.0)
                else:
                    # Exact unpadded Kantorovich / block-pinching denominator (zero +1e-5 slack)
                    exact_bound = (s_max2 - s_min2) * delta_norm2
                    assert err <= exact_bound + 1e-7, f"Violated Theorem 2(b) bound: {err} > {exact_bound}"
                    if exact_bound > 0.0:
                        bound_ratios.append(err / exact_bound)
                abs_errs.append(err)
                rel_errs.append(
                    abs(np.sqrt(max(exact_norm2, 1e-12)) - np.sqrt(max(lut_norm2, 1e-12)))
                    / np.sqrt(max(exact_norm2, 1e-12))
                )
                checked += 1
                if checked >= n_check:
                    break
            if checked >= n_check:
                break
        return {
            "max_abs_norm2_error": float(np.max(abs_errs)),
            "mean_rel_norm_error": float(np.mean(rel_errs)),
            "max_error_to_kantorovich_bound_ratio": float(np.max(bound_ratios)),
        }

    stiefel_err_stats = measure_norm_lut_errors(tr_stiefel, is_stiefel=True)
    general_err_stats = measure_norm_lut_errors(tr_mmse, is_stiefel=False)
    assert general_err_stats["max_error_to_kantorovich_bound_ratio"] <= 1.0

    # 2(b)(iii): Verify IEEE-754 FP16 (u = 2^{-11}) storage rounding bound |\hat{N}_{fp16}^2 - \hat{N}_{fp32}^2| <= 2^{-11} \sum_m |S_c[m,b]|
    S32 = tr_mmse.S_lut_t.cpu().numpy().astype(np.float64)
    S16 = tr_mmse_fp16.S_lut_t.cpu().numpy().astype(np.float64)
    u_fp16 = 2.0 ** (-11)
    fp16_diffs = []
    fp16_ratios = []
    checked_16 = 0
    for c in range(snap.nlist):
        codes_c = snap.invlist_codes[c]
        for row_i in range(codes_c.shape[0]):
            code = codes_c[row_i]
            vals32 = S32[c, np.arange(snap.M), code]
            vals16 = S16[c, np.arange(snap.M), code]
            diff16 = abs(float(np.sum(vals16)) - float(np.sum(vals32)))
            bound16 = u_fp16 * float(np.sum(np.abs(vals32)))
            assert diff16 <= bound16 + 1e-9, f"Violated IEEE-754 FP16 rounding bound: {diff16} > {bound16}"
            fp16_diffs.append(diff16)
            if bound16 > 0.0:
                fp16_ratios.append(diff16 / bound16)
            checked_16 += 1
            if checked_16 >= 2000:
                break
        if checked_16 >= 2000:
            break

    # Direct subnormal (0, 2^{-14}) witness for unconditional +M * 2^{-25} IEEE-754 binary16 rounding bound
    sub_vals64 = np.full(snap.M, 3.0 * (2.0 ** (-25)), dtype=np.float64)
    sub_vals16 = sub_vals64.astype(np.float16).astype(np.float64)
    sub_diff16 = abs(float(np.sum(sub_vals16)) - float(np.sum(sub_vals64)))
    sub_uncond_bound = u_fp16 * float(np.sum(np.abs(sub_vals64))) + float(snap.M) * (2.0 ** (-25))
    assert 0.99 < (sub_diff16 / sub_uncond_bound) <= 1.0, (
        f"Violated unconditional FP16 subnormal rounding bound: {sub_diff16} vs {sub_uncond_bound}"
    )

    return {
        "eta_mmse_star": eta_opt,
        "quadratic_risk_at_eta_star": j_opt,
        "quadratic_risk_strictly_minimal": True,
        "stiefel_gamma0_norm_lut_exactness": stiefel_err_stats,
        "tempered_gamma035_norm_lut_tightness": general_err_stats,
        "fp16_ieee754_rounding_bound": {
            "unit_roundoff_fp16": u_fp16,
            "max_abs_fp16_norm2_rounding_error": float(np.max(fp16_diffs)),
            "max_ratio_to_ieee754_bound": float(np.max(fp16_ratios)),
        },
    }


def verify_theorem3_voronoi_laplacian_empty_cells() -> Dict[str, Any]:
    """Verify Theorem 3 SPD eigenvalue bounds, empty-cell harmonic contraction, and antipodal degree stability."""
    dn_b16 = np.load(CACHE_ROOT / "domainnet" / "clip_b16.npz")
    dn_sig = np.load(CACHE_ROOT / "domainnet" / "siglip2_b16.npz")
    snap = build_faiss_ivfpq_snapshot(dn_b16["gallery"], nlist=256, M=64, nbits=8, use_opq=True, backend="gpu")
    z0_sparse = dn_b16["cal"][:90]
    z1_sparse = dn_sig["cal"][:90]

    cfg = CARATPQConfig()
    tr = CARATPQTransport(cfg, device="cuda").fit(snap, z0_sparse, z1_sparse)
    cell_cal, _, z0_hat = snap.quantize_external_vectors(z0_sparse)

    Kc = snap.nlist
    L_G = CARATPQTransport._build_voronoi_laplacian(snap.orig_centroids.astype(np.float64), cfg.knn_graph, cfg.graph_tau)
    counts = np.bincount(cell_cal, minlength=Kc).astype(np.float64)
    omega_iso = tr.fit_stats["omega_cone_isometry"]
    rho_b_eff = cfg.bias_prior / max(1.0 - omega_iso, 1e-3)
    H_bias = np.diag(counts + rho_b_eff) + cfg.bias_laplacian * L_G

    eigs_H = np.linalg.eigvalsh(H_bias)
    lam_min = float(eigs_H[0])
    lam_max = float(eigs_H[-1])
    theo_max = float(np.max(counts) + rho_b_eff + 2.0 * cfg.bias_laplacian)
    assert lam_min >= rho_b_eff - 1e-9, f"Violated Theorem 3 lower bound: {lam_min} < {rho_b_eff}"
    assert lam_max <= theo_max + 1e-9, f"Violated Theorem 3 upper bound: {lam_max} > {theo_max}"

    Wg = tr.W_glob_f32.cpu().numpy().astype(np.float64)
    z0_h64 = z0_hat.astype(np.float64)
    z1_s64 = z1_sparse.astype(np.float64)
    bg64 = z1_s64.mean(axis=0) - Wg @ z0_h64.mean(axis=0)
    R_sum = np.zeros((Kc, z1_sparse.shape[1]), dtype=np.float64)
    np.add.at(R_sum, cell_cal, z1_s64 - (z0_h64 @ Wg.T + bg64[None, :]))
    delta_B = np.linalg.solve(H_bias, R_sum)

    # Verify sparse rank upper bound rank(Delta B) <= max(0, K_obs - 1) in exact FP64 arithmetic
    k_obs_sparse = int(np.sum(counts > 0))
    rank_db = int(np.linalg.matrix_rank(delta_B, tol=1e-8))
    assert rank_db <= max(0, k_obs_sparse - 1), f"rank(Delta B)={rank_db} > K_obs-1={k_obs_sparse-1}"

    frob_db = float(np.linalg.norm(delta_B, ord="fro"))
    frob_bound = float(np.linalg.norm(R_sum, ord="fro") / rho_b_eff)
    assert frob_db <= frob_bound + 1e-9

    empty_cells = np.where(counts == 0)[0]
    Off_diag = np.eye(Kc) - L_G
    max_harmonic_err = 0.0
    for c in empty_cells:
        pred_c = (cfg.bias_laplacian / (rho_b_eff + cfg.bias_laplacian)) * (Off_diag[c] @ delta_B)
        max_harmonic_err = max(max_harmonic_err, float(np.linalg.norm(delta_B[c] - pred_c)))
    assert max_harmonic_err < 1e-11, f"Empty-cell harmonic identity residual {max_harmonic_err} >= 1e-11"

    # Verify antipodal extreme small-degree case (deg = exp(-32) ~ 1.27e-14)
    anti_c = np.array([[1.0, 0.0], [-1.0, 0.0]], dtype=np.float64)
    L_anti = CARATPQTransport._build_voronoi_laplacian(anti_c, knn=1, tau=16.0)
    H_anti = np.diag([5.0 + 10.0, 0.0 + 10.0]) + 12.0 * L_anti
    db_anti = np.linalg.solve(H_anti, np.array([[3.0, -2.0], [0.0, 0.0]], dtype=np.float64))
    anti_err = float(np.linalg.norm(db_anti[1] - (12.0 / (10.0 + 12.0)) * db_anti[0]))
    assert anti_err < 1e-14, f"Antipodal harmonic error {anti_err} >= 1e-14"

    return {
        "n_cells": Kc,
        "n_cal_samples": 90,
        "observed_cells_count": k_obs_sparse,
        "empty_cells_count": int(empty_cells.size),
        "empty_cells_fraction": float(empty_cells.size / Kc),
        "delta_B_rank": rank_db,
        "rho_b_effective_lower_bound": rho_b_eff,
        "empirical_lambda_min_H": lam_min,
        "empirical_lambda_max_H": lam_max,
        "theoretical_lambda_max_bound": theo_max,
        "delta_B_frobenius_norm": frob_db,
        "frobenius_upper_bound": frob_bound,
        "empty_cell_harmonic_identity_max_error": max_harmonic_err,
        "antipodal_extreme_degree_harmonic_error": anti_err,
    }


def verify_proposition1_complexity_and_spearman_gumbel() -> Dict[str, Any]:
    """Verify Proposition 1: exact O(1) resident operator footprint and scale-consistent Spearman-Gumbel fusion."""
    b0 = np.load(CACHE_ROOT / "beir" / "fiqa" / "minilm_l6_384.npz")
    b1 = np.load(CACHE_ROOT / "beir" / "fiqa" / "bge_large_1024.npz")
    snap_small = build_faiss_ivfpq_snapshot(b0["corpus"][:10000], nlist=64, M=48, nbits=8, use_opq=True, backend="gpu")
    snap_large = build_faiss_ivfpq_snapshot(b0["corpus"][:50000], nlist=64, M=48, nbits=8, use_opq=True, backend="gpu")

    tr_s = CARATPQTransport(CARATPQConfig(), device="cuda").fit(snap_small, b0["corpus"][:2000], b1["corpus"][:2000])
    tr_l = CARATPQTransport(CARATPQConfig(), device="cuda").fit(snap_large, b0["corpus"][:2000], b1["corpus"][:2000])
    assert abs(tr_s.fit_stats["metadata_mb_fp32"] - tr_l.fit_stats["metadata_mb_fp32"]) < 1e-9, "Metadata must be O(1) in N"

    # Verify exact resident parameter count formula: d1*d0 + 2*Kc*d1 + Kc*M*B_pq
    expected_floats = 1024 * 384 + 2 * 64 * 1024 + 64 * 48 * 256
    assert abs(tr_s.fit_stats["metadata_mb_fp32"] - (expected_floats * 4 / (1024.0 ** 2))) < 1e-9

    snap_new = build_faiss_ivfpq_snapshot(b1["corpus"][:25000], nlist=64, M=64, nbits=8, use_opq=True, backend="gpu")
    fw = compute_spearman_gumbel_fusion_weights(
        snap_large, tr_l, snap_new, b0["corpus"][:2000], b1["corpus"][:2000], n_total_docs=57638
    )
    assert 0.5 < fw["rho_old"] < fw["rho_new"] <= 1.0
    assert abs(fw["beta_snr_star"] - (fw["rho_new"] / fw["rho_old"])) < 1e-12

    # Verify scale-consistent cancellation on homogeneous unequal (20% vs 80%) Gaussian shards
    rng = np.random.default_rng(2026)
    n_tot = 40000
    n_a, n_b = 8000, 32000
    tau_hom = 1.0 / 2.91  # Phi^{-1}(1 - sqrt(11*100)/40000)
    raw_a = np.sort(rng.normal(loc=0.15, scale=0.07, size=(64, n_a)), axis=1)[:, ::-1][:, :100].astype(np.float32)
    raw_b = np.sort(rng.normal(loc=0.15, scale=0.07, size=(64, n_b)), axis=1)[:, ::-1][:, :100].astype(np.float32)
    id_a = np.tile(np.arange(100, dtype=np.int64), (64, 1))
    id_b = np.tile(np.arange(1000, 1100, dtype=np.int64), (64, 1))
    _, merged_ids = fuse_hybrid_shard_scores(raw_a, id_a, n_a, raw_b, id_b, n_b, beta_snr_star=1.0, tau_ev_star=tau_hom, topk=100)
    share_a = float(np.mean(merged_ids < 500))
    assert 0.14 <= share_a <= 0.26, f"Expected ~20% homogeneous shard share after scale-consistent fusion, got {share_a:.3f}"

    return {
        "metadata_mb_at_10k": tr_s.fit_stats["metadata_mb_fp32"],
        "metadata_mb_at_50k": tr_l.fit_stats["metadata_mb_fp32"],
        "exact_resident_floats_formula_verified": True,
        "scale_invariant_metadata_verified": True,
        "homogeneous_20_80_shard_top100_share": share_a,
        "closed_form_spearman_gumbel_fiqa": fw,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify CARAT-PQ Theorems 1-3 and Proposition 1 numerically on real embeddings (Table S-I, Fig. S-1)."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=OUT_ROOT / "theorem_verification.json",
        help="Output JSON path.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    add_progress_args(parser)
    args = parser.parse_args()
    seed_everything(args.seed)

    ensure_theorem_prerequisite_embeddings(no_tqdm=args.no_tqdm, log_interval=args.log_interval)

    print_stage(1, 4, "Verifying Theorem 1 (Ky Fan Nullspace Floor, Out-of-Sample Cone Drift & O(1)-Table ADC)")
    t1 = verify_theorem1_nullspace_cone_and_adc()
    print_stage(2, 4, "Verifying Theorem 2 (Bayes-MMSE Trace Gain, Block-Pinching & IEEE-754 FP16 Bounds)")
    t2 = verify_theorem2_bayes_scale_and_norm_lut_bounds()
    print_stage(3, 4, "Verifying Theorem 3 (Graph-Laplacian SPD Spectrum, Empty-Cell & Antipodal Stability)")
    t3 = verify_theorem3_voronoi_laplacian_empty_cells()
    print_stage(4, 4, "Verifying Proposition 1 (Exact Resident Metadata & Scale-Consistent Spearman-Gumbel Fusion)")
    p1 = verify_proposition1_complexity_and_spearman_gumbel()

    report = {
        "provenance": collect_run_metadata(seed=args.seed, cwd=ROOT),
        "status": "ALL_THEOREMS_VERIFIED_ZERO_VIOLATIONS",
        "Theorem_1": t1,
        "Theorem_2": t2,
        "Theorem_3": t3,
        "Proposition_1": p1,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"\n[Theorem Audit] Saved zero-violation theorem witness report to {args.out}")


if __name__ == "__main__":
    main()
