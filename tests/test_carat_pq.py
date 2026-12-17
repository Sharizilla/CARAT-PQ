"""Unit tests for CARAT-PQ core mathematical invariants, edge cases, and FAISS PQ equivalence."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from carat_pq import (
    CARATPQConfig,
    CARATPQTransport,
    build_faiss_ivfpq_snapshot,
    compute_spearman_gumbel_fusion_weights,
    fuse_hybrid_shard_scores,
    load_faiss_ivfpq_snapshot,
)


class TestCARATPQInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rng = np.random.default_rng(123)
        cls.g0 = rng.standard_normal((10500, 64)).astype(np.float32)
        cls.g0 /= np.linalg.norm(cls.g0, axis=1, keepdims=True)
        cls.snap = build_faiss_ivfpq_snapshot(cls.g0, nlist=32, M=8, nbits=8, use_opq=True, seed=123)

        W_true = rng.standard_normal((96, 64)).astype(np.float32) * 0.3
        cls.z0_cal = rng.standard_normal((1200, 64)).astype(np.float32)
        cls.z0_cal /= np.linalg.norm(cls.z0_cal, axis=1, keepdims=True)
        cls.z1_cal = np.tanh(cls.z0_cal @ W_true.T)
        cls.z1_cal /= np.linalg.norm(cls.z1_cal, axis=1, keepdims=True)
        cls.q1 = rng.standard_normal((16, 96)).astype(np.float32)
        cls.q1 /= np.linalg.norm(cls.q1, axis=1, keepdims=True)

    def test_faiss_opq_bilinear_reconstruction_exactness(self) -> None:
        import faiss

        faiss.downcast_index(self.snap.faiss_index.index).make_direct_map()
        rec_faiss = self.snap.faiss_index.reconstruct_n(0, 32)
        rec_snap = self.snap.reconstruct_all_from_codes()[:32]
        self.assertLess(float(np.max(np.abs(rec_faiss - rec_snap))), 1e-6)

        # Direct compressed-code decoding by document IDs (including unordered/duplicate IDs & z0_cal-free lambda_pq=0 fit)
        sample_ids = np.array([500, 17, 0, 17, 10499, 42], dtype=np.int64)
        cells_dec, codes_dec, z0_hat_dec = self.snap.decode_by_ids(sample_ids)
        all_rec = self.snap.reconstruct_all_from_codes()
        self.assertEqual(cells_dec.shape, (6,))
        self.assertEqual(codes_dec.shape, (6, self.snap.M))
        self.assertEqual(int(cells_dec[1]), int(cells_dec[3]))
        self.assertTrue(np.array_equal(codes_dec[1], codes_dec[3]))
        self.assertLess(float(np.max(np.abs(z0_hat_dec - all_rec[sample_ids]))), 1e-6)
        with self.assertRaises(ValueError):
            self.snap.decode_by_ids(np.array([0, 999999], dtype=np.int64))

        cal_ids = np.arange(300, dtype=np.int64)
        z1_sub = self.z1_cal[:300]
        tr_from_ids = CARATPQTransport(CARATPQConfig(lambda_pq=0.0), device="cpu").fit_from_codes(
            self.snap, cal_ids, z1_sub
        )
        tr_from_pre = CARATPQTransport(CARATPQConfig(lambda_pq=0.0), device="cpu").fit(
            self.snap, None, z1_sub, predecoded_cal=(self.snap.decode_by_ids(cal_ids)[0], self.snap.decode_by_ids(cal_ids)[2])
        )
        sc_ids, id_ids, _ = tr_from_ids.search_cpu(self.q1[:4], topk=10, nprobe=8)
        sc_pre, id_pre, _ = tr_from_pre.search_cpu(self.q1[:4], topk=10, nprobe=8)
        self.assertTrue(np.array_equal(id_ids, id_pre))
        self.assertLess(float(np.max(np.abs(sc_ids - sc_pre))), 1e-6)

    def test_bilinear_adc_exact_numerator_equivalence(self) -> None:
        cfg = CARATPQConfig(use_norm_lut=False, use_voronoi_lowrank=True, local_rank=8)
        tr = CARATPQTransport(cfg, device="cpu").fit(self.snap, self.z0_cal, self.z1_cal)
        self.assertLess(tr.fit_stats["stiefel_orthogonality_error"], 1e-12)
        self.assertEqual(tr.fit_stats["index_bytes_written"], 0.0)

        scores, ids, _ = tr.search(self.q1[:4], topk=5, nprobe=32)
        g0_rec = self.snap.reconstruct_all_from_codes()
        cell_of_item = np.zeros(self.snap.ntotal, dtype=np.int64)
        for c in range(self.snap.nlist):
            cell_of_item[self.snap.invlist_ids[c]] = c

        for qi in range(4):
            gid = int(ids[qi, 0])
            c = int(cell_of_item[gid])
            delta_rot = (g0_rec[gid] @ self.snap.R_opq.T) - self.snap.rot_centroids[c]
            Wc_rot = tr.W_glob_rot_t.numpy() + tr.U_cells_t[c].numpy() @ tr.V_rot_shared_t.numpy().T
            lifted = tr.h_cells_t[c].numpy() + Wc_rot @ delta_rot
            exact_ip = float(self.q1[qi] @ lifted)
            self.assertAlmostEqual(float(scores[qi, 0]), exact_ip, places=5)

    def test_sparse_empty_voronoi_cells_graph_smoothing_stability(self) -> None:
        # Calibrate with only 12 samples across 32 Voronoi cells (>20 empty cells, N_cal < d0/2)
        tr = CARATPQTransport(CARATPQConfig(use_voronoi_lowrank=True, local_rank=4), device="cpu").fit(
            self.snap, self.z0_cal[:12], self.z1_cal[:12]
        )
        self.assertGreater(tr.fit_stats["empty_voronoi_cells"], 15.0)
        # Verify rank-deficient calibration preserves zero singular values (rank(W_glob) <= N_cal)
        s_wg = np.linalg.svd(tr.W_glob_f32.numpy().astype(np.float64), compute_uv=False)
        self.assertLess(float(s_wg[12]), 1e-6)
        scores, ids, _ = tr.search(self.q1[:4], topk=5, nprobe=16)
        self.assertTrue(np.all(np.isfinite(scores)))
        self.assertTrue(np.all(ids >= 0))

    def test_single_table_fast_path_matches_general_path(self) -> None:
        cfg_fast = CARATPQConfig(use_voronoi_lowrank=False, local_rank=0, use_norm_lut=True)
        tr_fast = CARATPQTransport(cfg_fast, device="cpu").fit(self.snap, self.z0_cal, self.z1_cal)
        s_fast, id_fast, _ = tr_fast.search(self.q1[:4], topk=10, nprobe=32)

        # Force general multi-table execution path with zero local slopes (U_cells=0, r_rank=1)
        tr_gen = CARATPQTransport(cfg_fast, device="cpu").fit(self.snap, self.z0_cal, self.z1_cal)
        tr_gen.r_rank = 1
        tr_gen.U_cells_t = torch.zeros((tr_gen.Kc, tr_gen.d1, 1), dtype=torch.float32)
        tr_gen.V_rot_shared_t = torch.zeros((tr_gen.d0, 1), dtype=torch.float32)
        s_gen, id_gen, _ = tr_gen.search(self.q1[:4], topk=10, nprobe=32)

        self.assertTrue(np.array_equal(id_fast, id_gen))
        self.assertLess(float(np.max(np.abs(s_fast - s_gen))), 1e-5)

        # Also compare against explicit vector reconstruction + S_lut denominator over all items
        g0_rec = self.snap.reconstruct_all_from_codes()
        S_np = tr_fast.S_lut_t.numpy().astype(np.float64)
        W_rot = tr_fast.W_glob_rot_t.numpy().astype(np.float64)
        hc = tr_fast.h_cells_t.numpy().astype(np.float64)
        exact_scores = np.empty((4, self.snap.ntotal), dtype=np.float64)
        for c in range(self.snap.nlist):
            ids_c = self.snap.invlist_ids[c]
            codes_c = self.snap.invlist_codes[c]
            if ids_c.size == 0:
                continue
            delta_rot = (g0_rec[ids_c] @ self.snap.R_opq.T) - self.snap.rot_centroids[c][None, :]
            lifted_c = hc[c][None, :] + delta_rot.astype(np.float64) @ W_rot.T
            norm2_c = np.zeros(ids_c.size, dtype=np.float64)
            for m in range(self.snap.M):
                norm2_c += S_np[c, m, codes_c[:, m]]
            denom_c = np.sqrt(np.maximum(norm2_c, cfg_fast.norm_eps))
            exact_scores[:, ids_c] = (self.q1[:4].astype(np.float64) @ lifted_c.T) / denom_c[None, :]

        for qi in range(4):
            top_exact_ids = np.argsort(-exact_scores[qi])[:10]
            top_exact_sc = exact_scores[qi, top_exact_ids]
            self.assertTrue(np.array_equal(id_fast[qi], top_exact_ids))
            self.assertLess(float(np.max(np.abs(s_fast[qi] - top_exact_sc))), 1e-5)

    def test_cpu_cxx_openmp_matches_gpu_cuda_kernel(self) -> None:
        cfg = CARATPQConfig(use_voronoi_lowrank=False, local_rank=0, use_norm_lut=True)
        tr = CARATPQTransport(cfg, device="cuda").fit(self.snap, self.z0_cal, self.z1_cal)
        s_gpu, id_gpu, _ = tr.search(self.q1, topk=10, nprobe=16)
        s_cpu, id_cpu, _ = tr.search_cpu(self.q1, topk=10, nprobe=16, num_threads=4)
        self.assertLess(float(np.max(np.abs(s_gpu - s_cpu))), 1e-4)
        self.assertTrue(np.array_equal(id_gpu, id_cpu))

        # Non-default routing_mode in search_cpu must fall back cleanly without assertion crash
        tr_leg = CARATPQTransport(CARATPQConfig(routing_mode="legacy"), device="cpu").fit(
            self.snap, self.z0_cal, self.z1_cal
        )
        s_fb, id_fb, tel_fb = tr_leg.search_cpu(self.q1[:4], topk=5, nprobe=8)
        self.assertTrue(tel_fb["backend"].startswith("fallback_"))
        self.assertEqual(s_fb.shape, (4, 5))
        self.assertTrue(np.all(id_fb >= 0))

    def test_antipodal_voronoi_laplacian_and_parameter_preconditions(self) -> None:
        # Antipodal K_c=2 centroids with tau=16.0 yield positive degree exp(-32) ~ 1.27e-14
        anti = np.array([[1.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
        L_anti = CARATPQTransport._build_voronoi_laplacian(anti, knn=1, tau=16.0)
        expected_L = np.array([[1.0, -1.0], [-1.0, 1.0]], dtype=np.float64)
        self.assertLess(float(np.max(np.abs(L_anti - expected_L))), 1e-14)

        # Dimension reduction d1 < d0 and invalid/non-finite hyperparameters must raise ValueError cleanly
        with self.assertRaises(ValueError):
            CARATPQTransport(CARATPQConfig(), device="cpu").fit(self.snap, self.z0_cal, self.z0_cal[:, :32])
        for bad_cfg in [
            CARATPQConfig(bias_prior=0.0),
            CARATPQConfig(bias_laplacian=-1.0),
            CARATPQConfig(graph_tau=-1000.0),
            CARATPQConfig(graph_tau=-0.01),
            CARATPQConfig(graph_tau=float("nan")),
            CARATPQConfig(lambda_pq=-0.1),
            CARATPQConfig(cov_shrinkage=0.0),
            CARATPQConfig(cov_shrinkage=1.5),
            CARATPQConfig(norm_eps=0.0),
            CARATPQConfig(use_voronoi_lowrank=True, local_rank=4, slope_prior=0.0),
            CARATPQConfig(use_voronoi_lowrank=True, local_rank=4, slope_laplacian=-1.0),
        ]:
            with self.assertRaises(ValueError):
                CARATPQTransport(bad_cfg, device="cpu").fit(self.snap, self.z0_cal, self.z1_cal)
        # Pure compressed-code mode without z0_cal requires lambda_pq == 0.0
        with self.assertRaises(ValueError):
            CARATPQTransport(CARATPQConfig(lambda_pq=0.50), device="cpu").fit(
                self.snap, None, self.z1_cal[:64], cal_ids=np.arange(64, dtype=np.int64)
            )

    def test_same_dimension_upgrade_and_deterministic_tie_breaking(self) -> None:
        # Same-dimension d1 == d0 == 64 upgrade
        rng = np.random.default_rng(321)
        R_orth, _ = np.linalg.qr(rng.standard_normal((64, 64)))
        z1_same = (self.z0_cal @ R_orth.astype(np.float32).T)
        z1_same /= np.linalg.norm(z1_same, axis=1, keepdims=True)
        tr_same = CARATPQTransport(CARATPQConfig(), device="cpu").fit(self.snap, self.z0_cal, z1_same)
        self.assertEqual(tr_same.d0, tr_same.d1)
        self.assertEqual(tr_same.fit_stats["omega_cone_isometry"], 0.0)
        sc_s, id_s, _ = tr_same.search_cpu(z1_same[:4], topk=5, nprobe=8)
        self.assertEqual(sc_s.shape, (4, 5))
        self.assertTrue(np.all(np.isfinite(sc_s)))

        # Duplicate identical vectors must tie-break deterministically by ascending doc ID on BOTH C++ CPU & PyTorch CSR
        dup_g = np.tile(self.g0[0:1], (64, 1))
        snap_dup = build_faiss_ivfpq_snapshot(
            dup_g, nlist=1, M=8, nbits=8, use_opq=False, train_vecs=self.g0, seed=7, backend="cpu"
        )
        tr_dup_cpu = CARATPQTransport.from_legacy_identity_gpu(snap_dup, use_norm_lut=True, device="cpu")
        _, ids_dup_cxx, _ = tr_dup_cpu.search_cpu(dup_g[:2], topk=10, nprobe=1, num_threads=2)
        _, ids_dup_pt, _ = tr_dup_cpu.search(dup_g[:2], topk=10, nprobe=1)
        self.assertTrue(np.array_equal(ids_dup_cxx[0], np.arange(10, dtype=np.int64)))
        self.assertTrue(np.array_equal(ids_dup_pt[0], np.arange(10, dtype=np.int64)))
        if torch.cuda.is_available():
            tr_dup_gpu = CARATPQTransport.from_legacy_identity_gpu(snap_dup, use_norm_lut=True, device="cuda")
            _, ids_dup_cuda, _ = tr_dup_gpu.search(dup_g[:2], topk=10, nprobe=1)
            self.assertTrue(np.array_equal(ids_dup_cuda[0], np.arange(10, dtype=np.int64)))

        # Descending custom document IDs (1063..1000) must still return ascending [1000..1009]
        import faiss as _faiss
        from carat_pq.faiss_pq_index import load_faiss_ivfpq_snapshot
        quant = _faiss.IndexFlatL2(64)
        ivf_desc = _faiss.IndexIVFPQ(quant, 64, 1, 8, 8)
        ivf_desc.by_residual = True
        ivf_desc.train(self.g0)
        desc_ids = np.arange(1063, 999, -1, dtype=np.int64)
        ivf_desc.add_with_ids(dup_g, desc_ids)
        snap_desc = load_faiss_ivfpq_snapshot(ivf_desc)
        tr_desc = CARATPQTransport.from_legacy_identity_gpu(
            snap_desc, use_norm_lut=True, device="cuda" if torch.cuda.is_available() else "cpu"
        )
        _, ids_desc_cxx, _ = tr_desc.search_cpu(dup_g[:2], topk=10, nprobe=1, num_threads=2)
        _, ids_desc_pt, _ = tr_desc.search(dup_g[:2], topk=10, nprobe=1)
        expected_desc = np.arange(1000, 1010, dtype=np.int64)
        self.assertTrue(np.array_equal(ids_desc_cxx[0], expected_desc))
        self.assertTrue(np.array_equal(ids_desc_pt[0], expected_desc))

        # Multi-cell reverse ID assignment across 4 equidistant Voronoi centroids
        c4 = np.zeros((4, 64), dtype=np.float32)
        for c_i in range(4):
            c4[c_i, c_i] = 1.0
        q_equi = np.zeros((2, 64), dtype=np.float32)
        q_equi[:, :4] = 0.5
        quant4 = _faiss.IndexFlatL2(64)
        quant4.add(c4)
        ivf_multi = _faiss.IndexIVFPQ(quant4, 64, 4, 8, 8)
        ivf_multi.by_residual = True
        # Train zero-residual PQ codebook so every cell vector reconstructs to its exact unit centroid c4[c_i]
        ivf_multi.pq.train(np.zeros((10000, 64), dtype=np.float32))
        ivf_multi.is_trained = True
        multi_vecs = np.vstack([np.tile(c4[3 - g : 4 - g], (16, 1)) for g in range(4)])
        ivf_multi.add_with_ids(multi_vecs, np.arange(64, dtype=np.int64))
        snap_multi = load_faiss_ivfpq_snapshot(ivf_multi)
        tr_multi = CARATPQTransport.from_legacy_identity_gpu(
            snap_multi, use_norm_lut=True, device="cuda" if torch.cuda.is_available() else "cpu"
        )
        _, ids_m_cxx, _ = tr_multi.search_cpu(q_equi, topk=10, nprobe=4, num_threads=4)
        _, ids_m_pt, _ = tr_multi.search(q_equi, topk=10, nprobe=4)
        self.assertTrue(np.array_equal(ids_m_cxx[0], np.arange(10, dtype=np.int64)))
        self.assertTrue(np.array_equal(ids_m_pt[0], np.arange(10, dtype=np.int64)))

    def test_closed_form_adaptive_cone_isometry_transition(self) -> None:
        tr_iso_off = CARATPQTransport(CARATPQConfig(), device="cpu").fit(
            self.snap, self.z0_cal, self.z1_cal
        )
        rng = np.random.default_rng(777)
        cone_0 = np.zeros(64, dtype=np.float32)
        cone_0[0] = 1.2
        z0 = cone_0[None, :] + 0.12 * rng.standard_normal((2500, 64)).astype(np.float32)
        z0 /= np.linalg.norm(z0, axis=1, keepdims=True)
        snap_cone = build_faiss_ivfpq_snapshot(z0, nlist=16, M=8, nbits=8, use_opq=True, seed=77)
        U_iso = np.zeros((192, 64), dtype=np.float32)
        U_iso[:64, :64] = np.eye(64, dtype=np.float32)
        z1 = (z0 @ U_iso.T) + 0.03 * rng.standard_normal((2500, 192)).astype(np.float32)
        z1 /= np.linalg.norm(z1, axis=1, keepdims=True)

        tr = CARATPQTransport(CARATPQConfig(), device="cpu").fit(snap_cone, z0[:1200], z1[:1200])
        self.assertGreater(tr.fit_stats["omega_cone_isometry"], 0.25)
        self.assertGreater(
            tr.fit_stats["omega_cone_isometry"], 10.0 * tr_iso_off.fit_stats["omega_cone_isometry"]
        )
        self.assertLess(tr.fit_stats["gamma_effective"], CARATPQConfig().polar_gamma)
        self.assertGreater(tr.fit_stats["eta_star_scale"], tr.fit_stats["eta_mmse_raw"])

    def test_zero_magic_spearman_gumbel_hybrid_fusion(self) -> None:
        tr = CARATPQTransport(CARATPQConfig(), device="cpu").fit(self.snap, self.z0_cal, self.z1_cal)
        rng = np.random.default_rng(123)
        _ = rng.standard_normal((10500, 64))
        W_true = rng.standard_normal((96, 64)).astype(np.float32) * 0.3
        g1_native = np.tanh(self.g0[:4500] @ W_true.T)
        g1_native /= np.linalg.norm(g1_native, axis=1, keepdims=True)
        snap_new = build_faiss_ivfpq_snapshot(g1_native, nlist=16, M=16, nbits=8, use_opq=True, seed=99)

        weights = compute_spearman_gumbel_fusion_weights(
            self.snap, tr, snap_new, self.z0_cal, self.z1_cal, n_total_docs=15000
        )
        self.assertGreater(weights["rho_new"], weights["rho_old"])
        self.assertGreater(weights["beta_snr_star"], 1.0)
        self.assertAlmostEqual(weights["beta_snr_star"], weights["gamma_snr_star"])
        self.assertGreater(weights["tau_ev_star"], 0.15)
        self.assertLess(weights["tau_ev_star"], 0.55)

        # Pure compressed-code fusion weight estimation via cal_ids without z0_cal
        cal_ids_sub = np.arange(256, dtype=np.int64)
        _, _, z0_hat_sub = self.snap.decode_by_ids(cal_ids_sub)
        weights_code = compute_spearman_gumbel_fusion_weights(
            self.snap, tr, snap_new, None, self.z1_cal[:256], n_total_docs=15000, cal_ids=cal_ids_sub
        )
        self.assertGreater(weights_code["beta_snr_star"], 0.5)
        self.assertAlmostEqual(weights_code["tau_ev_star"], weights["tau_ev_star"], places=6)
        with self.assertRaises(ValueError):
            compute_spearman_gumbel_fusion_weights(self.snap, tr, snap_new, None, self.z1_cal[:16], n_total_docs=15000)

        # Non-asymptotic intermediate cold-start shard (16 <= N_new=20 <= topk=100) homogeneous noise unbiasedness
        rng_mc = np.random.default_rng(2026)
        n_mc_q = 64
        bg_old = -np.sort(-rng_mc.normal(0.0, 0.045, size=(n_mc_q, 5000)), axis=1)[:, :100].astype(np.float32)
        bg_old_id = np.tile(np.arange(100, dtype=np.int64), (n_mc_q, 1))
        bg_new = np.full((n_mc_q, 100), -1e9, dtype=np.float32)
        bg_new_id = np.full((n_mc_q, 100), -1, dtype=np.int64)
        bg_new[:, :20] = -np.sort(-rng_mc.normal(0.0, 0.045, size=(n_mc_q, 20)), axis=1).astype(np.float32)
        bg_new_id[:, :20] = np.tile(np.arange(10000, 10020, dtype=np.int64), (n_mc_q, 1))
        _, mc_ids = fuse_hybrid_shard_scores(
            bg_old, bg_old_id, 5000, bg_new, bg_new_id, 20, beta_snr_star=1.0, tau_ev_star=0.31, topk=100
        )
        mean_new_seats = float(np.mean(np.sum(mc_ids >= 10000, axis=1)))
        self.assertLess(mean_new_seats, 1.0)

        # Near-threshold shard (N_old=20000, N_new=100 vs N_new=101) must transition smoothly without tangent step inflation
        bg_o20k = -np.sort(-rng_mc.normal(0.15, 0.07, size=(n_mc_q, 20000)), axis=1)[:, :100].astype(np.float32)
        bg_o20k_id = np.tile(np.arange(100, dtype=np.int64), (n_mc_q, 1))
        bg_n100 = -np.sort(-rng_mc.normal(0.15, 0.07, size=(n_mc_q, 100)), axis=1).astype(np.float32)
        bg_n101 = -np.sort(-rng_mc.normal(0.15, 0.07, size=(n_mc_q, 101)), axis=1)[:, :100].astype(np.float32)
        bg_n_id100 = np.tile(np.arange(30000, 30100, dtype=np.int64), (n_mc_q, 1))
        _, ids_100 = fuse_hybrid_shard_scores(
            bg_o20k, bg_o20k_id, 20000, bg_n100, bg_n_id100, 100, beta_snr_star=1.0, tau_ev_star=0.33, topk=100
        )
        _, ids_101 = fuse_hybrid_shard_scores(
            bg_o20k, bg_o20k_id, 20000, bg_n101, bg_n_id100, 101, beta_snr_star=1.0, tau_ev_star=0.33, topk=100
        )
        seats_100 = float(np.mean(np.sum(ids_100 >= 30000, axis=1)))
        seats_101 = float(np.mean(np.sum(ids_101 >= 30000, axis=1)))
        self.assertLess(seats_101, 1.5)
        self.assertLess(abs(seats_101 - seats_100), 0.5)

        sc_o, id_o, _ = tr.search(self.q1[:4], topk=20, nprobe=8)
        sc_n = sc_o.copy()
        id_n = id_o + 20000
        f_sc, f_id = fuse_hybrid_shard_scores(
            sc_o, id_o, 10500, sc_n, id_n, 4500,
            beta_snr_star=weights["beta_snr_star"], tau_ev_star=weights["tau_ev_star"], topk=20, tail_start_idx=5
        )
        self.assertEqual(f_sc.shape, (4, 20))
        self.assertEqual(f_id.shape, (4, 20))
        self.assertTrue(np.all(np.isfinite(f_sc)))

        # Tiny cold-start streaming shard (1 <= N_new < topk=100) with (-1e9, -1) sentinel padding
        sc_old_full = np.tile(np.linspace(0.45, 0.12, 100, dtype=np.float32), (2, 1))
        id_old_full = np.tile(np.arange(100, dtype=np.int64), (2, 1))
        sc_new_pad = np.full((2, 100), -1e9, dtype=np.float32)
        id_new_pad = np.full((2, 100), -1, dtype=np.int64)
        # 20 valid docs in new shard: ID=10019 has highest cosine 0.92, ID=10000 has lowest -0.05
        sc_new_pad[:, :20] = np.linspace(0.92, -0.05, 20, dtype=np.float32)[None, :]
        id_new_pad[:, :20] = np.arange(10019, 9999, -1, dtype=np.int64)[None, :]

        f_sc_tiny, f_id_tiny = fuse_hybrid_shard_scores(
            sc_old_full, id_old_full, 10000,
            sc_new_pad, id_new_pad, 20,
            beta_snr_star=1.08, tau_ev_star=0.31, topk=100, tail_start_idx=10,
        )
        self.assertEqual(f_sc_tiny.shape, (2, 100))
        self.assertTrue(np.all(f_id_tiny >= 0))  # Zero (-1) sentinels may leak into Top-100
        self.assertEqual(int(f_id_tiny[0, 0]), 10019)  # Strong positive in tiny new shard ranks #1, not inverted
        new_ranks_in_top = [int(x) for x in f_id_tiny[0] if x >= 10000]
        self.assertEqual(new_ranks_in_top, sorted(new_ranks_in_top, reverse=True))

        # Total valid candidates across both shards < topk (e.g., 6 + 1 = 7 < 20)
        sc_o_sparse = np.full((1, 20), -1e9, dtype=np.float32)
        id_o_sparse = np.full((1, 20), -1, dtype=np.int64)
        sc_o_sparse[0, :6] = np.linspace(0.5, 0.1, 6, dtype=np.float32)
        id_o_sparse[0, :6] = np.arange(6, dtype=np.int64)
        sc_n_one = np.full((1, 20), -1e9, dtype=np.float32)
        id_n_one = np.full((1, 20), -1, dtype=np.int64)
        sc_n_one[0, 0] = 0.85
        id_n_one[0, 0] = 500
        f_sc_sp, f_id_sp = fuse_hybrid_shard_scores(
            sc_o_sparse, id_o_sparse, 6, sc_n_one, id_n_one, 1,
            beta_snr_star=1.05, tau_ev_star=0.25, topk=20, tail_start_idx=10,
        )
        self.assertEqual(int(f_id_sp[0, 0]), 500)
        self.assertTrue(np.all(f_id_sp[0, :7] >= 0))
        self.assertTrue(np.all(f_id_sp[0, 7:] == -1))
        self.assertTrue(np.all(np.isfinite(f_sc_sp)))

        # Single-item cold-start new shard (N_old=10000, N_new=1) and ultra-small shard (N_new=5 <= 15):
        # strong positive must rank #1 (no self-centering cancellation) while negative is excluded from Top-100
        sc_n1_pos = np.full((1, 100), -1e9, dtype=np.float32)
        id_n1_pos = np.full((1, 100), -1, dtype=np.int64)
        sc_n1_pos[0, 0] = 0.99
        id_n1_pos[0, 0] = 99999
        sc_n1_neg = sc_n1_pos.copy()
        sc_n1_neg[0, 0] = -0.50
        _, id_pos1 = fuse_hybrid_shard_scores(
            sc_old_full[:1], id_old_full[:1], 10000, sc_n1_pos, id_n1_pos, 1,
            beta_snr_star=1.08, tau_ev_star=0.31, topk=100, tail_start_idx=10,
        )
        _, id_neg1 = fuse_hybrid_shard_scores(
            sc_old_full[:1], id_old_full[:1], 10000, sc_n1_neg, id_n1_pos, 1,
            beta_snr_star=1.08, tau_ev_star=0.31, topk=100, tail_start_idx=10,
        )
        self.assertEqual(int(id_pos1[0, 0]), 99999)
        self.assertNotIn(99999, id_neg1[0].tolist())

        sc_n5 = np.full((1, 100), -1e9, dtype=np.float32)
        id_n5 = np.full((1, 100), -1, dtype=np.int64)
        sc_n5[0, :5] = np.array([0.93, 0.08, 0.02, -0.04, -0.10], dtype=np.float32)
        id_n5[0, :5] = np.array([50001, 50002, 50003, 50004, 50005], dtype=np.int64)
        _, id_pos5 = fuse_hybrid_shard_scores(
            sc_old_full[:1], id_old_full[:1], 10000, sc_n5, id_n5, 5,
            beta_snr_star=1.08, tau_ev_star=0.31, topk=100, tail_start_idx=10,
        )
        self.assertEqual(int(id_pos5[0, 0]), 50001)

    def test_fp16_norm_lut_hardware_parity_and_stage_profiler(self) -> None:
        tr32 = CARATPQTransport(CARATPQConfig(norm_lut_dtype="fp32"), device="cuda").fit(
            self.snap, self.z0_cal, self.z1_cal
        )
        tr16 = CARATPQTransport(CARATPQConfig(norm_lut_dtype="fp16"), device="cuda").fit(
            self.snap, self.z0_cal, self.z1_cal
        )
        self.assertLess(tr16.fit_stats["metadata_mb_active"], tr32.fit_stats["metadata_mb_active"] * 0.65)

        s32_gpu, id32_gpu, _ = tr32.search(self.q1, topk=10, nprobe=16)
        s16_gpu, id16_gpu, _ = tr16.search(self.q1, topk=10, nprobe=16)
        s16_cpu, id16_cpu, _ = tr16.search_cpu(self.q1, topk=10, nprobe=16)

        self.assertLess(float(np.max(np.abs(s32_gpu - s16_gpu))), 5e-4)
        self.assertLess(float(np.max(np.abs(s16_gpu - s16_cpu))), 5e-4)
        self.assertTrue(np.array_equal(id16_gpu[:, :5], id16_cpu[:, :5]))
        self.assertTrue(np.array_equal(id32_gpu[:, 0], id16_cpu[:, 0]))
        overlap = np.mean([len(set(a) & set(b)) / 5.0 for a, b in zip(id32_gpu[:, :5], id16_cpu[:, :5])])
        self.assertGreaterEqual(float(overlap), 0.95)

        prof = tr32.profile_cpu_breakdown(self.q1, topk=10, nprobe=16)
        self.assertAlmostEqual(
            prof["route_pct"] + prof["table_pct"] + prof["scan_pct"], 100.0, places=3
        )
        self.assertGreater(prof["total_us_per_query"], 0.0)

        # Theorem 2(b)(iii) subnormal IEEE-754 binary16 (+M * 2^-25) tight rounding bound witness
        sub64 = np.full(64, 3.0 * (2.0 ** (-25)), dtype=np.float64)
        sub16 = sub64.astype(np.float16).astype(np.float64)
        sub_err = abs(float(np.sum(sub16)) - float(np.sum(sub64)))
        sub_bound = (2.0 ** (-11)) * float(np.sum(np.abs(sub64))) + 64.0 * (2.0 ** (-25))
        self.assertGreater(sub_err / sub_bound, 0.99)
        self.assertLessEqual(sub_err, sub_bound)

    def test_safetensors_roundtrip_and_invariant_validation(self) -> None:
        from safetensors.torch import save_file

        tr_orig = CARATPQTransport(CARATPQConfig(norm_lut_dtype="fp16"), device="cpu").fit(
            self.snap, self.z0_cal, self.z1_cal
        )
        s_orig, id_orig, _ = tr_orig.search_cpu(self.q1, topk=10, nprobe=16)

        with tempfile.TemporaryDirectory() as tmpd:
            st_path = Path(tmpd) / "op_fp16.safetensors"
            tr_orig.save_safetensors(st_path, extra_metadata={"suite": "unit_test"})

            # 1. Pure snapshot-free operator verification + late snapshot binding
            tr_pure = CARATPQTransport.from_safetensors(st_path, snapshot=None, device="cpu")
            self.assertFalse(tr_pure.has_snapshot)
            with self.assertRaises(ValueError):
                tr_pure.search_cpu(self.q1, topk=5, nprobe=8)
            tr_pure.bind_snapshot(self.snap)
            s_pure, id_pure, _ = tr_pure.search_cpu(self.q1, topk=10, nprobe=16)
            self.assertLess(float(np.max(np.abs(s_orig - s_pure))), 1e-6)
            self.assertTrue(np.array_equal(id_orig, id_pure))

            # 2. Direct loading with snapshot
            tr_loaded = CARATPQTransport.from_safetensors(st_path, self.snap, device="cpu")
            s_load, id_load, _ = tr_loaded.search_cpu(self.q1, topk=10, nprobe=16)
            self.assertLess(float(np.max(np.abs(s_orig - s_load))), 1e-6)
            self.assertTrue(np.array_equal(id_orig, id_load))

            # 3. Corrupt unit-norm invariant on nu_native and confirm strict rejection
            bad_tensors, bad_meta = tr_orig.state_dict_tensors()
            bad_tensors["nu_native"] = bad_tensors["nu_native"] * 2.5
            bad_path = Path(tmpd) / "bad_op.safetensors"
            save_file(bad_tensors, str(bad_path), metadata=bad_meta)
            with self.assertRaises(ValueError):
                CARATPQTransport.from_safetensors(bad_path, self.snap, device="cpu")

            # 4. Corrupt OPQ spectral isometry between W_glob and W_glob_rot
            bad_w_t, bad_w_m = tr_orig.state_dict_tensors()
            bad_w_t["W_glob_rot"] = bad_w_t["W_glob_rot"] * 3.0
            bad_w_p = Path(tmpd) / "bad_wrot.safetensors"
            save_file(bad_w_t, str(bad_w_p), metadata=bad_w_m)
            with self.assertRaises(ValueError):
                CARATPQTransport.from_safetensors(bad_w_p, snapshot=None, device="cpu")

            # 5. Corrupt finite invariant and confirm strict rejection
            nan_tensors, nan_meta = tr_orig.state_dict_tensors()
            nan_tensors["W_glob_rot"] = nan_tensors["W_glob_rot"].clone()
            nan_tensors["W_glob_rot"][0, 0] = float("nan")
            nan_path = Path(tmpd) / "nan_op.safetensors"
            save_file(nan_tensors, str(nan_path), metadata=nan_meta)
            with self.assertRaises(ValueError):
                CARATPQTransport.from_safetensors(nan_path, self.snap, device="cpu")

            # 6. Missing S_lut when use_norm_lut=True or FP16 overflow (> 65,504) on override_norm_lut_dtype='fp16' must be rejected
            no_slut_tensors, no_slut_meta = tr_orig.state_dict_tensors()
            no_slut_tensors.pop("S_lut", None)
            no_slut_path = Path(tmpd) / "no_slut.safetensors"
            save_file(no_slut_tensors, str(no_slut_path), metadata=no_slut_meta)
            with self.assertRaises(ValueError):
                CARATPQTransport.from_safetensors(no_slut_path, self.snap, device="cpu")

            tr_big32 = CARATPQTransport(CARATPQConfig(norm_lut_dtype="fp32"), device="cpu").fit(
                self.snap, self.z0_cal[:64], self.z1_cal[:64] * 800.0
            )
            big32_path = Path(tmpd) / "big32_op.safetensors"
            tr_big32.save_safetensors(big32_path)
            with self.assertRaises(ValueError):
                CARATPQTransport.from_safetensors(big32_path, self.snap, device="cpu", override_norm_lut_dtype="fp16")

            # 7. topk <= 0 or nprobe <= 0 must raise ValueError cleanly across both C++ CPU and PyTorch search
            for bad_k, bad_np in [(0, 8), (-1, 8), (5, 0), (5, -2)]:
                with self.assertRaises(ValueError):
                    tr_loaded.search_cpu(self.q1, topk=bad_k, nprobe=bad_np)
                with self.assertRaises(ValueError):
                    tr_loaded.search(self.q1, topk=bad_k, nprobe=bad_np)

            # 8. Tiny non-zero queries (down to FP32 subnormals) must preserve cosine score scale & exact ranking
            q_tiny = (self.q1[:2].astype(np.float64) * 1e-20).astype(np.float32)
            s_unit_c, id_unit_c, _ = tr_loaded.search_cpu(self.q1[:2], topk=10, nprobe=16)
            s_tiny_c, id_tiny_c, _ = tr_loaded.search_cpu(q_tiny, topk=10, nprobe=16)
            s_tiny_p, id_tiny_p, _ = tr_loaded.search(q_tiny, topk=10, nprobe=16)
            self.assertTrue(np.array_equal(id_unit_c, id_tiny_c))
            self.assertTrue(np.array_equal(id_unit_c, id_tiny_p))
            self.assertLess(float(np.max(np.abs(s_unit_c - s_tiny_c))), 1e-4)
            self.assertLess(float(np.max(np.abs(s_unit_c - s_tiny_p))), 1e-4)

            q_sub = np.zeros((2, self.q1.shape[1]), dtype=np.float32)
            q_sub[0, 0] = np.float32(1.4012985e-45)  # IEEE-754 binary32 minimum positive subnormal 2^-149
            s_sub_c, id_sub_c, _ = tr_loaded.search_cpu(q_sub, topk=5, nprobe=8)
            s_sub_p, id_sub_p, _ = tr_loaded.search(q_sub, topk=5, nprobe=8)
            self.assertTrue(np.all(np.isfinite(s_sub_c)))
            self.assertTrue(np.all(np.isfinite(s_sub_p)))
            self.assertTrue(np.array_equal(id_sub_c, id_sub_p))
            self.assertGreater(float(np.max(np.abs(s_sub_c[0]))), 0.05)

            # 9. Large-magnitude finite FP32 queries (1e25, 1e35) must not square-overflow to zero, and NaN/Inf must raise ValueError
            for big_scale in (1e25, 1e35):
                q_huge = (self.q1[:2].astype(np.float64) * big_scale).astype(np.float32)
                s_huge_c, id_huge_c, _ = tr_loaded.search_cpu(q_huge, topk=10, nprobe=16)
                s_huge_p, id_huge_p, _ = tr_loaded.search(q_huge, topk=10, nprobe=16)
                self.assertTrue(np.array_equal(id_unit_c, id_huge_c))
                self.assertTrue(np.array_equal(id_unit_c, id_huge_p))
                self.assertLess(float(np.max(np.abs(s_unit_c - s_huge_c))), 1e-4)
                self.assertLess(float(np.max(np.abs(s_unit_c - s_huge_p))), 1e-4)

            for bad_val in (float("nan"), float("inf"), float("-inf")):
                q_bad = self.q1[:2].copy()
                q_bad[0, 0] = np.float32(bad_val)
                with self.assertRaises(ValueError):
                    tr_loaded.search_cpu(q_bad, topk=5, nprobe=8)
                with self.assertRaises(ValueError):
                    tr_loaded.search(q_bad, topk=5, nprobe=8)

    def test_builder_cal_size_and_cpu_kernel_boundary_contracts(self) -> None:
        from carat_pq.cpu_adc_kernel import run_cpu_single_table_search

        # 1. Single-sample calibration N_cal == 1 must raise ValueError, while N_cal == 2 round-trips cleanly via .safetensors
        with self.assertRaises(ValueError):
            CARATPQTransport(CARATPQConfig(), device="cpu").fit(self.snap, self.z0_cal[:1], self.z1_cal[:1])
        tr2 = CARATPQTransport(CARATPQConfig(), device="cpu").fit(self.snap, self.z0_cal[:2], self.z1_cal[:2])
        with tempfile.TemporaryDirectory() as tmpd:
            p2 = Path(tmpd) / "n2.safetensors"
            tr2.save_safetensors(p2)
            tr2_reload = CARATPQTransport.from_safetensors(p2, self.snap, device="cpu")
            s2, id2, _ = tr2_reload.search_cpu(self.q1[:2], topk=5, nprobe=8)
            self.assertTrue(np.all(np.isfinite(s2)))
            self.assertEqual(id2.shape, (2, 5))

        # 2. build_faiss_ivfpq_snapshot must raise ValueError (not AssertionError or RuntimeError) on N < 256, d0 % M != 0, nbits != 8
        backends = ["cpu", "gpu"] if torch.cuda.is_available() else ["cpu"]
        for bk in backends:
            with self.assertRaises(ValueError):
                build_faiss_ivfpq_snapshot(self.g0[:100], nlist=16, M=8, nbits=8, backend=bk)
            with self.assertRaises(ValueError):
                build_faiss_ivfpq_snapshot(self.g0[:300], nlist=8, M=7, nbits=8, backend=bk)
            with self.assertRaises(ValueError):
                build_faiss_ivfpq_snapshot(self.g0[:300], nlist=8, M=8, nbits=4, backend=bk)

        # 3. Low-level cpu_adc_kernel ctypes wrapper must reject malformed S_lut shapes and out-of-bounds CSR cell_offsets
        tr_ok = CARATPQTransport(CARATPQConfig(), device="cpu").fit(self.snap, self.z0_cal[:64], self.z1_cal[:64])
        with self.assertRaises(ValueError):
            run_cpu_single_table_search(
                self.q1[:2], tr_ok._cpu_nu_native, tr_ok._cpu_h_cells, tr_ok._cpu_W_glob_rot, tr_ok._cpu_pq_cb,
                np.zeros((2, 2, 2), dtype=np.float32), tr_ok.cell_offsets, tr_ok._cpu_flat_ids, tr_ok._cpu_flat_codes,
                nprobe=4, topk=5,
            )
        bad_ofs = tr_ok.cell_offsets.copy()
        bad_ofs[-1] = tr_ok._cpu_flat_ids.shape[0] + 10
        with self.assertRaises(ValueError):
            run_cpu_single_table_search(
                self.q1[:2], tr_ok._cpu_nu_native, tr_ok._cpu_h_cells, tr_ok._cpu_W_glob_rot, tr_ok._cpu_pq_cb,
                tr_ok._cpu_S_lut, bad_ofs, tr_ok._cpu_flat_ids, tr_ok._cpu_flat_codes,
                nprobe=4, topk=5,
            )

    def test_load_faiss_ivfpq_snapshot_and_legacy_core_shim(self) -> None:
        import faiss
        import carat_pq as canonical_pkg
        import core as legacy_core

        self.assertIs(legacy_core.CARATPQTransport, CARATPQTransport)
        self.assertIs(legacy_core.CARATPQConfig, CARATPQConfig)
        self.assertEqual(set(legacy_core.__all__), set(canonical_pkg.__all__))
        for sym in canonical_pkg.__all__:
            self.assertIs(getattr(legacy_core, sym), getattr(canonical_pkg, sym))

        with tempfile.TemporaryDirectory() as tmpd:
            # 1. Auto-detect IVF-OPQ (IndexPreTransform)
            opq_path = Path(tmpd) / "test_opq.faiss"
            faiss.write_index(self.snap.faiss_index, str(opq_path))
            snap_opq = load_faiss_ivfpq_snapshot(opq_path)
            self.assertTrue(snap_opq.use_opq)
            self.assertEqual((snap_opq.d0, snap_opq.nlist, snap_opq.M), (64, 32, 8))
            self.assertLess(
                float(np.max(np.abs(snap_opq.R_opq - self.snap.R_opq))), 1e-6
            )

            # 2. Auto-detect bare IndexIVFPQ (use_opq=False)
            snap_pq_orig = build_faiss_ivfpq_snapshot(
                self.g0, nlist=16, M=8, nbits=8, use_opq=False, seed=123, backend="cpu"
            )
            pq_path = Path(tmpd) / "test_bare_pq.faiss"
            faiss.write_index(snap_pq_orig.faiss_index, str(pq_path))
            snap_pq = load_faiss_ivfpq_snapshot(pq_path)
            self.assertFalse(snap_pq.use_opq)
            self.assertEqual((snap_pq.d0, snap_pq.nlist, snap_pq.M), (64, 16, 8))

            # 3. Non-residual, untrained, or non-METRIC_L2 IndexIVFPQ must be rejected cleanly with ValueError
            cq = faiss.IndexFlatL2(64)
            bad_ivf = faiss.IndexIVFPQ(cq, 64, 8, 8, 8)
            bad_ivf.by_residual = False
            bad_ivf.train(self.g0)
            bad_ivf.add(self.g0[:128])
            with self.assertRaises(ValueError):
                load_faiss_ivfpq_snapshot(bad_ivf)

            untrained_ivf = faiss.IndexIVFPQ(faiss.IndexFlatL2(64), 64, 8, 8, 8)
            with self.assertRaises(ValueError):
                load_faiss_ivfpq_snapshot(untrained_ivf)

            cq_ip = faiss.IndexFlatIP(64)
            ip_ivf = faiss.IndexIVFPQ(cq_ip, 64, 8, 8, 8, faiss.METRIC_INNER_PRODUCT)
            ip_ivf.by_residual = True
            ip_ivf.train(self.g0)
            ip_ivf.add(self.g0[:128])
            with self.assertRaises(ValueError):
                load_faiss_ivfpq_snapshot(ip_ivf)

            if hasattr(faiss, "METRIC_L1"):
                cq_l1 = faiss.IndexFlat(64, faiss.METRIC_L1)
                l1_ivf = faiss.IndexIVFPQ(cq_l1, 64, 8, 8, 8, faiss.METRIC_L1)
                l1_ivf.by_residual = True
                l1_ivf.train(self.g0)
                l1_ivf.add(self.g0[:128])
                with self.assertRaises(ValueError):
                    load_faiss_ivfpq_snapshot(l1_ivf)

            # 4. Precomputed L2 table toggle updates faiss.cvar.precomputed_table_max_bytes and use_precomputed_table
            snap_pq.set_faiss_precomputed_table(enabled=True, max_bytes=512 * 1024 * 1024)
            if hasattr(faiss, "cvar") and hasattr(faiss.cvar, "precomputed_table_max_bytes"):
                self.assertGreaterEqual(int(faiss.cvar.precomputed_table_max_bytes), 512 * 1024 * 1024)
            snap_pq.set_faiss_precomputed_table(enabled=False)
            self.assertEqual(int(faiss.downcast_index(snap_pq.faiss_index).use_precomputed_table), -1)

    def test_cli_info_calibrate_and_search(self) -> None:
        import faiss
        from carat_pq.cli import main as cli_main

        self.assertEqual(cli_main(["info"]), 0)
        with tempfile.TemporaryDirectory() as tmpd:
            tmp = Path(tmpd)
            idx_p = tmp / "legacy.faiss"
            z0_p = tmp / "z0.npy"
            z1_p = tmp / "z1.npy"
            q1_p = tmp / "q1.npy"
            op_p = tmp / "carat_op.safetensors"
            out_p = tmp / "search_out.npz"

            faiss.write_index(self.snap.faiss_index, str(idx_p))
            np.save(z0_p, self.z0_cal)
            np.save(z1_p, self.z1_cal)
            np.save(q1_p, self.q1)

            rc_cal = cli_main([
                "calibrate",
                "--faiss-index", str(idx_p),
                "--cal-old", str(z0_p),
                "--cal-new", str(z1_p),
                "--out", str(op_p),
                "--dtype", "fp16",
                "--device", "cpu",
            ])
            self.assertEqual(rc_cal, 0)
            self.assertTrue(op_p.exists())

            rc_srch = cli_main([
                "search",
                "--faiss-index", str(idx_p),
                "--operator", str(op_p),
                "--queries", str(q1_p),
                "--topk", "10",
                "--nprobe", "16",
                "--backend", "cpu",
                "--out", str(out_p),
            ])
            self.assertEqual(rc_srch, 0)
            res = np.load(out_p)
            self.assertEqual(res["scores"].shape, (self.q1.shape[0], 10))
            self.assertEqual(res["ids"].shape, (self.q1.shape[0], 10))

            # Pure compressed-code CLI mode (--cal-ids without --cal-old)
            ids_p = tmp / "cal_ids.npy"
            op_code_p = tmp / "carat_codeonly.safetensors"
            cal_ids_arr = np.arange(self.z1_cal.shape[0], dtype=np.int64)
            np.save(ids_p, cal_ids_arr)
            rc_code = cli_main([
                "calibrate",
                "--faiss-index", str(idx_p),
                "--cal-ids", str(ids_p),
                "--cal-new", str(z1_p),
                "--out", str(op_code_p),
                "--dtype", "fp32",
                "--device", "cpu",
            ])
            self.assertEqual(rc_code, 0)
            self.assertTrue(op_code_p.exists())
            tr_cli_code = CARATPQTransport.from_safetensors(op_code_p, self.snap, device="cpu")
            tr_mem_code = CARATPQTransport(CARATPQConfig(lambda_pq=0.0, norm_lut_dtype="fp32"), device="cpu").fit_from_codes(
                self.snap, cal_ids_arr, self.z1_cal
            )
            s_cc, i_cc, _ = tr_cli_code.search_cpu(self.q1[:4], topk=5, nprobe=8)
            s_mc, i_mc, _ = tr_mem_code.search_cpu(self.q1[:4], topk=5, nprobe=8)
            self.assertTrue(np.array_equal(i_cc, i_mc))
            self.assertLess(float(np.max(np.abs(s_cc - s_mc))), 1e-6)

            # CLI --config YAML preset loading & explicit CLI flag override
            cfg_y = tmp / "cli_preset.yaml"
            cfg_y.write_text("carat_pq_config:\n  lambda_pq: 0.20\n  polar_gamma: 0.10\n  norm_lut_dtype: fp32\n", encoding="utf-8")
            op_cfg_p = tmp / "carat_cfg.safetensors"
            rc_cfg = cli_main([
                "calibrate",
                "--faiss-index", str(idx_p),
                "--cal-old", str(z0_p),
                "--cal-new", str(z1_p),
                "--out", str(op_cfg_p),
                "--config", str(cfg_y),
                "--device", "cpu",
            ])
            self.assertEqual(rc_cfg, 0)
            tr_cli_cfg = CARATPQTransport.from_safetensors(op_cfg_p, self.snap, device="cpu")
            self.assertAlmostEqual(tr_cli_cfg.cfg.lambda_pq, 0.20)
            self.assertAlmostEqual(tr_cli_cfg.cfg.polar_gamma, 0.10)
            self.assertEqual(tr_cli_cfg.cfg.norm_lut_dtype, "fp32")

    def test_wheel_packaging_includes_cpp_and_pytyped(self) -> None:
        import tomllib

        cpp_file = ROOT / "carat_pq" / "_carat_cpu_adc.cpp"
        pytyped_file = ROOT / "carat_pq" / "py.typed"
        main_file = ROOT / "carat_pq" / "__main__.py"
        pyproject_txt = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertTrue(cpp_file.exists())
        self.assertTrue(pytyped_file.exists())
        self.assertTrue(main_file.exists())
        self.assertIn('carat_pq = ["*.cpp", "py.typed"]', pyproject_txt)
        self.assertIn('carat-pq = "carat_pq.cli:main"', pyproject_txt)
        parsed_toml = tomllib.loads(pyproject_txt)
        proj = parsed_toml["project"]
        self.assertEqual(proj["name"], "carat-pq")
        self.assertIsInstance(proj["dependencies"], list)
        self.assertTrue(all(isinstance(d, str) for d in proj["dependencies"]))
        self.assertTrue(all(isinstance(v, str) and v.startswith("https://") for v in proj["urls"].values()))

    def test_repo_hygiene_zero_local_path_or_secret_leaks(self) -> None:
        forbidden_patterns = [
            re.compile(r"/home/[A-Za-z0-9_.-]+/"),
            re.compile(r"/Users/[A-Za-z0-9_.-]+/"),
            re.compile(r"127\.0\.0\.1:\d+"),
            re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
            re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
            re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
        ]
        scan_dirs = [
            ROOT / "carat_pq",
            ROOT / "core",
            ROOT / "benchmarks",
            ROOT / "examples",
            ROOT / "scripts",
            ROOT / "tests",
            ROOT / "docs",
            ROOT / "configs",
            ROOT / "outputs",
            ROOT / ".github",
        ]
        exts = {".py", ".cpp", ".md", ".yml", ".yaml", ".toml", ".cff", ".sh", ".json"}
        for d in scan_dirs:
            if not d.exists():
                continue
            for fp in d.rglob("*"):
                if not fp.is_file() or fp.suffix not in exts:
                    continue
                txt = fp.read_text(encoding="utf-8", errors="ignore")
                for pat in forbidden_patterns:
                    m = pat.search(txt)
                    self.assertIsNone(m, f"Forbidden local path/token pattern {pat.pattern!r} matched in {fp}")
        for root_fp in [ROOT / "README.md", ROOT / "MODEL_CARD.md", ROOT / "pyproject.toml", ROOT / "CITATION.cff", ROOT / "reproduce_all.sh"]:
            if root_fp.exists():
                txt = root_fp.read_text(encoding="utf-8", errors="ignore")
                for pat in forbidden_patterns:
                    m = pat.search(txt)
                    self.assertIsNone(m, f"Forbidden local path/token pattern {pat.pattern!r} matched in {root_fp}")

    def test_default_yaml_config_matches_carat_pq_config_1to1(self) -> None:
        cfg_txt = (ROOT / "configs" / "default.yaml").read_text(encoding="utf-8")
        in_block = False
        parsed_kv = {}
        for raw_line in cfg_txt.splitlines():
            if raw_line.startswith("carat_pq_config:"):
                in_block = True
                continue
            if in_block:
                if raw_line and not raw_line.startswith(" "):
                    break
                stripped = raw_line.split("#", 1)[0].strip()
                if not stripped or ":" not in stripped:
                    continue
                k, v_str = [p.strip() for p in stripped.split(":", 1)]
                if v_str.lower() in ("true", "false"):
                    parsed_kv[k] = v_str.lower() == "true"
                elif v_str in ("native", "legacy", "fp16", "fp32"):
                    parsed_kv[k] = v_str
                elif "." in v_str or "e-" in v_str.lower():
                    parsed_kv[k] = float(v_str)
                else:
                    parsed_kv[k] = int(v_str)

        cfg = CARATPQConfig(**parsed_kv)
        self.assertAlmostEqual(cfg.cov_shrinkage, 0.35)
        self.assertAlmostEqual(cfg.lambda_pq, 0.50)
        self.assertAlmostEqual(cfg.polar_gamma, 0.35)
        self.assertEqual(cfg.routing_mode, "native")
        self.assertTrue(cfg.adaptive_cone_isometry)

    def test_adaptive_progress_non_tty_cr_free_and_metrics_logger(self) -> None:
        import io
        import json as _json
        from carat_pq.progress import AdaptiveProgress, MetricsLogger, collect_run_metadata, seed_everything

        self.assertEqual(seed_everything(42), 42)
        buf = io.StringIO()
        items = list(range(12))
        seen = []
        pbar = AdaptiveProgress(items, desc="UnitCheck", no_tqdm=True, log_interval=5, stream=buf)
        for x in pbar:
            seen.append(x)
            pbar.set_postfix({"loss": 1.0 / (x + 1)})
        out_log = buf.getvalue()
        self.assertEqual(len(seen), 12)
        self.assertNotIn("\r", out_log)
        self.assertIn("[UnitCheck]", out_log)

        with tempfile.TemporaryDirectory() as tmpd:
            m_path = Path(tmpd) / "metrics.jsonl"
            with MetricsLogger(m_path) as logger:
                rec = logger.log(1, {"ndcg10": 27.54}, extra={"suite": "test"})
            self.assertEqual(rec["step"], 1)
            loaded_line = _json.loads(m_path.read_text(encoding="utf-8").strip())
            self.assertAlmostEqual(loaded_line["ndcg10"], 27.54)
            meta = collect_run_metadata(seed=42, cwd=ROOT)
            self.assertEqual(meta["seed"], 42)

    def test_degenerate_calibration_and_hybrid_fusion_guards(self) -> None:
        # 1. Zero-variance (all-identical rows, repeated cal_ids, all-zero matrices, or zero C_10) must raise ValueError in fit()
        dup_z0 = np.tile(self.z0_cal[:1], (8, 1))
        dup_z1 = np.tile(self.z1_cal[:1], (8, 1))
        for gamma_v in (0.35, 0.0):
            with self.assertRaises(ValueError):
                CARATPQTransport(CARATPQConfig(polar_gamma=gamma_v), device="cpu").fit(self.snap, dup_z0, dup_z1)
            with self.assertRaises(ValueError):
                CARATPQTransport(CARATPQConfig(polar_gamma=gamma_v, lambda_pq=0.0), device="cpu").fit_from_codes(
                    self.snap, np.full(8, 5, dtype=np.int64), self.z1_cal[:8]
                )
        with self.assertRaises(ValueError):
            CARATPQTransport(CARATPQConfig(), device="cpu").fit(
                self.snap, np.zeros((8, 64), dtype=np.float32), np.zeros((8, 96), dtype=np.float32)
            )
        # Exact orthogonal centered calibration sequence [a, b, a, b] vs [v, v, -v, -v] producing C_10 === 0
        z0_quad = np.vstack([self.z0_cal[0], self.z0_cal[1], self.z0_cal[0], self.z0_cal[1]])
        z1_quad = np.vstack([self.z1_cal[0], self.z1_cal[0], -self.z1_cal[0], -self.z1_cal[0]])
        with self.assertRaises(ValueError):
            CARATPQTransport(CARATPQConfig(), device="cpu").fit(self.snap, z0_quad, z1_quad)

        # 2. IEEE-754 FP16 S_lut overflow (> 65,504) must raise ValueError instead of silently writing Inf
        z1_unnorm_huge = self.z1_cal[:64] * 3000.0
        with self.assertRaises(ValueError):
            CARATPQTransport(CARATPQConfig(norm_lut_dtype="fp16"), device="cpu").fit(
                self.snap, self.z0_cal[:64], z1_unnorm_huge
            )

        # 2b. Rank-deficient N_cal <= d0 (e.g. N_cal=4 < d0=64 < d1=96) active partial polar factor U_+ has zero SVD nullspace gauge dependence
        tr_rk = CARATPQTransport(CARATPQConfig(), device="cpu").fit(self.snap, self.z0_cal[:4], self.z1_cal[:4])
        _, _, z0_hat4 = self.snap.quantize_external_vectors(self.z0_cal[:4])
        m0_4 = z0_hat4.astype(np.float64).mean(axis=0)
        m1_4 = self.z1_cal[:4].astype(np.float64).mean(axis=0)
        c10_4 = ((self.z1_cal[:4].astype(np.float64) - m1_4).T @ (z0_hat4.astype(np.float64) - m0_4)) / 4.0
        s00_4 = ((z0_hat4.astype(np.float64) - m0_4).T @ (z0_hat4.astype(np.float64) - m0_4)) / 4.0
        g00_4 = 0.65 * s00_4 + 0.35 * (np.trace(s00_4) / 64.0) * np.eye(64)
        w_raw4 = np.linalg.solve(g00_4, c10_4.T).T
        u4, s4, vt4 = np.linalg.svd(w_raw4, full_matrices=False)
        pos4 = s4 > 1e-12
        q_null, _ = np.linalg.qr(np.random.default_rng(7).standard_normal((int(np.sum(~pos4)), int(np.sum(~pos4)))))
        vt4_rot = vt4.copy()
        vt4_rot[~pos4, :] = q_null @ vt4[~pos4, :]
        up_orig = u4[:, pos4] @ vt4[pos4, :]
        up_rot = u4[:, pos4] @ vt4_rot[pos4, :]
        self.assertLess(float(np.max(np.abs(up_orig - up_rot))), 1e-15)
        self.assertGreaterEqual(tr_rk.fit_stats["omega_cone_isometry"], 0.0)

        # 3. compute_spearman_gumbel_fusion_weights must reject NaN/Inf and invalid tail_k / n_total_docs domains
        tr_ok = CARATPQTransport(CARATPQConfig(), device="cpu").fit(self.snap, self.z0_cal[:64], self.z1_cal[:64])
        for bad_scalar in (float("nan"), float("inf"), float("-inf")):
            z1_bad = self.z1_cal[:32].copy()
            z1_bad[0, 0] = np.float32(bad_scalar)
            with self.assertRaises(ValueError):
                compute_spearman_gumbel_fusion_weights(self.snap, tr_ok, None, self.z0_cal[:32], z1_bad, n_total_docs=1000)
            z0_bad = self.z0_cal[:32].copy()
            z0_bad[0, 0] = np.float32(bad_scalar)
            with self.assertRaises(ValueError):
                compute_spearman_gumbel_fusion_weights(self.snap, tr_ok, None, z0_bad, self.z1_cal[:32], n_total_docs=1000)
        for bad_kw in (
            dict(n_total_docs=0),
            dict(n_total_docs=1000, tail_k_min=0, tail_k_max=50),
            dict(n_total_docs=1000, tail_k_min=50, tail_k_max=50),
            dict(n_total_docs=1000, tail_k_min=60, tail_k_max=20),
        ):
            with self.assertRaises(ValueError):
                compute_spearman_gumbel_fusion_weights(
                    self.snap, tr_ok, None, self.z0_cal[:32], self.z1_cal[:32], **bad_kw
                )

        # 4. fuse_hybrid_shard_scores must reject NaN/Inf on valid slots (id >= 0) and invalid scalar params,
        # while continuing to mask arbitrary extreme values (including NaN/+-Inf) on sentinel slots (id < 0)
        sc_o = np.tile(np.linspace(0.6, 0.1, 20, dtype=np.float32), (2, 1))
        id_o = np.tile(np.arange(20, dtype=np.int64), (2, 1))
        sc_n = np.tile(np.linspace(0.55, 0.05, 20, dtype=np.float32), (2, 1))
        id_n = np.tile(np.arange(100, 120, dtype=np.int64), (2, 1))
        for bad_v in (float("nan"), float("inf"), float("-inf")):
            sc_n_bad = sc_n.copy()
            sc_n_bad[0, 3] = np.float32(bad_v)  # valid id=103
            with self.assertRaises(ValueError):
                fuse_hybrid_shard_scores(sc_o, id_o, 500, sc_n_bad, id_n, 500, beta_snr_star=1.05, tau_ev_star=0.3, topk=10)
        for bad_fkw in (
            dict(beta_snr_star=0.0),
            dict(beta_snr_star=-1.0),
            dict(beta_snr_star=float("nan")),
            dict(tau_ev_star=float("nan")),
            dict(topk=0),
            dict(tail_start_idx=-1),
        ):
            with self.assertRaises(ValueError):
                fuse_hybrid_shard_scores(sc_o, id_o, 500, sc_n, id_n, 500, **bad_fkw)

        sc_n_sent = sc_n.copy()
        id_n_sent = id_n.copy()
        id_n_sent[:, 15:] = -1
        sc_n_sent[0, 15:] = np.array([float("nan"), float("inf"), float("-inf"), -3.4e38, 3.4e38], dtype=np.float32)
        f_sc_ok, f_id_ok = fuse_hybrid_shard_scores(
            sc_o, id_o, 500, sc_n_sent, id_n_sent, 500, beta_snr_star=1.05, tau_ev_star=0.3, topk=10, tail_start_idx=5
        )
        self.assertTrue(np.all(np.isfinite(f_sc_ok)))
        self.assertTrue(np.all(f_id_ok >= 0))

    def test_all_cli_scripts_help_clean_exit(self) -> None:
        targets = [
            [sys.executable, "-m", "carat_pq", "--help"],
            [sys.executable, "-m", "carat_pq.cli", "--help"],
            [sys.executable, "-m", "carat_pq", "hub-eval", "--help"],
            [sys.executable, str(ROOT / "scripts" / "check_env.py"), "--help"],
            [sys.executable, str(ROOT / "scripts" / "verify_theorems.py"), "--help"],
            [sys.executable, str(ROOT / "scripts" / "audit_paper_numbers.py"), "--help"],
            [sys.executable, str(ROOT / "scripts" / "download_vision_assets.py"), "--help"],
            [sys.executable, str(ROOT / "scripts" / "export_hf_eval_bundles.py"), "--help"],
            [sys.executable, str(ROOT / "benchmarks" / "run_vision_and_crossmodal.py"), "--help"],
            [sys.executable, str(ROOT / "benchmarks" / "run_1m_dual_track.py"), "--help"],
            [sys.executable, str(ROOT / "benchmarks" / "run_beir_rag_and_hybrid.py"), "--help"],
            [sys.executable, str(ROOT / "benchmarks" / "run_10m_production_and_stats.py"), "--help"],
            [sys.executable, str(ROOT / "benchmarks" / "run_nq1m_fp16_ood_plateaus.py"), "--help"],
        ]
        for cmd in targets:
            proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, f"--help failed for {cmd}: {proc.stderr}")

    def test_yaml_config_loader_and_complementary_tail_ttest(self) -> None:
        import math
        from carat_pq.progress import collect_run_metadata
        from benchmarks.run_10m_production_and_stats import paired_ttest_two_sided

        # 1. CARATPQConfig.from_yaml matches default preset 1:1 and supports keyword overrides + strict field checks
        cfg_default = CARATPQConfig.from_yaml(ROOT / "configs" / "default.yaml")
        self.assertEqual(cfg_default, CARATPQConfig())
        cfg_fp16 = CARATPQConfig.from_yaml(ROOT / "configs" / "default.yaml", norm_lut_dtype="fp16", lambda_pq=0.0)
        self.assertEqual(cfg_fp16.norm_lut_dtype, "fp16")
        self.assertEqual(cfg_fp16.lambda_pq, 0.0)
        self.assertEqual(CARATPQConfig.from_yaml(None, routing_mode="legacy").routing_mode, "legacy")

        with tempfile.TemporaryDirectory() as tmpd:
            custom_y = Path(tmpd) / "custom.yaml"
            custom_y.write_text("carat_pq_config:\n  lambda_pq: 0.25\n  polar_gamma: 0.15\n", encoding="utf-8")
            c2 = CARATPQConfig.from_yaml(custom_y)
            self.assertAlmostEqual(c2.lambda_pq, 0.25)
            self.assertAlmostEqual(c2.polar_gamma, 0.15)

            bad_y = Path(tmpd) / "bad.yaml"
            bad_y.write_text("carat_pq_config:\n  nonexistent_hyperparam: 1.0\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                CARATPQTransport(CARATPQConfig.from_yaml(bad_y))
            with self.assertRaises(FileNotFoundError):
                CARATPQConfig.from_yaml(Path(tmpd) / "missing.yaml")

        # 2. collect_run_metadata includes carat_pq_version
        from carat_pq import __version__

        meta = collect_run_metadata(seed=2026, cwd=ROOT)
        self.assertEqual(meta["carat_pq_version"], __version__)

        # 3. Complementary tail integration avoids FP64 1-CDF cancellation even at extreme |t| > 5e4 (p ~ 6.93e-19)
        x_ext = np.array([10.0, 10.0 + 1e-4, 10.0 - 1e-4, 10.0 + 2e-4, 10.0 - 2e-4], dtype=np.float64)
        y_ext = np.zeros_like(x_ext)
        tt_ext = paired_ttest_two_sided(x_ext, y_ext)
        t_abs = abs(tt_ext["t_stat"])
        # Exact closed-form two-sided df=4 tail: p = 1 - (t/sqrt(4+t^2))*(1 + 2/(4+t^2)) = 12/(4+t^2)^2 + O(t^-6)
        psi = math.atan2(2.0, t_abs)
        c_psi = math.cos(psi)
        one_minus_c = (math.sin(psi) ** 2) / (1.0 + c_psi)
        p_exact_df4 = 0.5 * (one_minus_c ** 2) * (2.0 + c_psi) * 3.0 / 3.0  # (3/2) * ((1-cos)^2 (2+cos) / 3)
        self.assertLess(abs(tt_ext["p_value"] - p_exact_df4) / p_exact_df4, 1e-9)
        self.assertLess(tt_ext["p_value"], 1e-18)

    def test_hub_manifest_resolution_sha256_guard_and_from_hub(self) -> None:
        from contextlib import contextmanager
        from http.server import HTTPServer, SimpleHTTPRequestHandler
        import hashlib
        import json
        import threading

        from carat_pq import download_hub_operator, list_hub_operators

        @contextmanager
        def _serve_dir(root_dir: Path):
            class _QuietHandler(SimpleHTTPRequestHandler):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, directory=str(root_dir), **kwargs)

                def log_message(self, format: str, *args) -> None:  # noqa: A002
                    return

            srv = HTTPServer(("localhost", 0), _QuietHandler)
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                yield f"http://localhost:{srv.server_port}"
            finally:
                srv.shutdown()
                srv.server_close()
                th.join(timeout=2.0)

        with tempfile.TemporaryDirectory() as tmpd:
            tdir = Path(tmpd)
            repo_root = tdir / "Sanicee" / "CARAT-PQ" / "resolve" / "main"
            op_rel = "beir_rag/mock_scifact_64_to_96.safetensors"
            op_file = repo_root / op_rel
            tr = CARATPQTransport(CARATPQConfig(norm_lut_dtype="fp16"), device="cpu").fit(
                self.snap, self.z0_cal, self.z1_cal
            )
            tr.save_safetensors(op_file)
            good_sha = hashlib.sha256(op_file.read_bytes()).hexdigest()

            manifest = {
                "project": "CARAT-PQ",
                "format_version": "carat_pq_v1",
                "num_operators": 1,
                "total_size_bytes": op_file.stat().st_size,
                "total_size_mib": round(op_file.stat().st_size / (1024.0 ** 2), 3),
                "operators": [
                    {
                        "suite_id": "mock_scifact_64_to_96",
                        "path": op_rel,
                        "domain": "beir_scifact",
                        "source_encoder": "mock_64",
                        "target_encoder": "mock_96",
                        "d0": 64,
                        "d1": 96,
                        "Kc": 32,
                        "M_pq": 8,
                        "n_cal": int(self.z0_cal.shape[0]),
                        "norm_lut_dtype": "fp16",
                        "size_bytes": int(op_file.stat().st_size),
                        "size_mib": round(op_file.stat().st_size / (1024.0 ** 2), 3),
                        "sha256": good_sha,
                        "fit_stats": tr.fit_stats,
                    }
                ],
            }
            (repo_root / "MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")

            cache_dir = tdir / "hub_cache"
            with _serve_dir(tdir) as ep:
                ops = list_hub_operators(cache_dir=cache_dir, endpoint=ep)
                self.assertEqual(len(ops), 1)
                self.assertEqual(ops[0]["suite_id"], "mock_scifact_64_to_96")

                # Load via suite_id without snapshot, then bind synthetic codes & verify C++17 search + stage profiler
                op_hub = CARATPQTransport.from_hub(
                    "mock_scifact_64_to_96",
                    snapshot=None,
                    device="cpu",
                    cache_dir=cache_dir,
                    endpoint=ep,
                )
                self.assertIsNotNone(op_hub.hub_entry)
                self.assertFalse(op_hub.has_snapshot)
                syn_snap = op_hub.bind_synthetic_codes(n_docs=2048, seed=7)
                self.assertTrue(op_hub.has_snapshot)
                self.assertEqual(syn_snap.ntotal, 2048)
                sc_syn, id_syn, st_syn = op_hub.search_cpu(self.q1, topk=10, nprobe=8)
                self.assertEqual(sc_syn.shape, (self.q1.shape[0], 10))
                self.assertEqual(id_syn.shape, (self.q1.shape[0], 10))
                self.assertGreater(st_syn["qps"], 0.0)

                # Bind real snapshot and confirm exact bit-for-bit score match against original operator
                op_real = CARATPQTransport.from_hub(
                    "hf://Sanicee/CARAT-PQ/mock_scifact_64_to_96",
                    snapshot=self.snap,
                    device="cpu",
                    cache_dir=cache_dir,
                    endpoint=ep,
                )
                sc_orig, id_orig, _ = tr.search_cpu(self.q1, topk=10, nprobe=8)
                sc_hub, id_hub, _ = op_real.search_cpu(self.q1, topk=10, nprobe=8)
                np.testing.assert_array_equal(id_orig, id_hub)
                np.testing.assert_allclose(sc_orig, sc_hub, atol=1e-6)

                # Unknown suite ID raises informative ValueError
                with self.assertRaises(ValueError):
                    download_hub_operator("nonexistent_suite_xyz", cache_dir=cache_dir, endpoint=ep)

                # Tampered SHA-256 must be rejected and unlinked
                manifest["operators"][0]["sha256"] = "0" * 64
                (repo_root / "MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")
                with self.assertRaises(ValueError):
                    download_hub_operator(
                        "mock_scifact_64_to_96",
                        cache_dir=tdir / "tampered_cache",
                        force_download=True,
                        endpoint=ep,
                    )

    def test_cli_hub_list_and_hub_inspect(self) -> None:
        from contextlib import contextmanager, redirect_stdout
        from http.server import HTTPServer, SimpleHTTPRequestHandler
        import hashlib
        import io
        import json
        import threading

        import faiss
        from carat_pq.cli import main as cli_main

        @contextmanager
        def _serve_dir(root_dir: Path):
            class _QuietHandler(SimpleHTTPRequestHandler):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, directory=str(root_dir), **kwargs)

                def log_message(self, format: str, *args) -> None:  # noqa: A002
                    return

            srv = HTTPServer(("localhost", 0), _QuietHandler)
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                yield f"http://localhost:{srv.server_port}"
            finally:
                srv.shutdown()
                srv.server_close()
                th.join(timeout=2.0)

        with tempfile.TemporaryDirectory() as tmpd:
            tdir = Path(tmpd)
            repo_root = tdir / "Sanicee" / "CARAT-PQ" / "resolve" / "main"
            op_rel = "million_scale/mock_10m_op.safetensors"
            op_file = repo_root / op_rel
            tr = CARATPQTransport(CARATPQConfig(norm_lut_dtype="fp16"), device="cpu").fit(
                self.snap, self.z0_cal, self.z1_cal
            )
            tr.save_safetensors(op_file)
            sha = hashlib.sha256(op_file.read_bytes()).hexdigest()
            manifest = {
                "project": "CARAT-PQ",
                "format_version": "carat_pq_v1",
                "num_operators": 1,
                "total_size_bytes": op_file.stat().st_size,
                "total_size_mib": round(op_file.stat().st_size / (1024.0 ** 2), 3),
                "operators": [
                    {
                        "suite_id": "mock_10m_op",
                        "path": op_rel,
                        "domain": "production_10m",
                        "source_encoder": "clip_64",
                        "target_encoder": "siglip_96",
                        "d0": 64,
                        "d1": 96,
                        "Kc": 32,
                        "M_pq": 8,
                        "n_cal": int(self.z0_cal.shape[0]),
                        "norm_lut_dtype": "fp16",
                        "size_bytes": int(op_file.stat().st_size),
                        "size_mib": round(op_file.stat().st_size / (1024.0 ** 2), 3),
                        "sha256": sha,
                        "fit_stats": tr.fit_stats,
                    }
                ],
            }
            (repo_root / "MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")
            idx_path = tdir / "legacy.faiss"
            q_path = tdir / "q1.npy"
            out_npz = tdir / "out_hf.npz"
            faiss.write_index(self.snap.faiss_index, str(idx_path))
            np.save(q_path, self.q1)
            cache_dir = tdir / "cli_hub_cache"

            with _serve_dir(tdir) as ep:
                buf_list = io.StringIO()
                with redirect_stdout(buf_list):
                    rc1 = cli_main(["hub-list", "--cache-dir", str(cache_dir), "--endpoint", ep])
                self.assertEqual(rc1, 0)
                parsed_list = json.loads(buf_list.getvalue())
                self.assertEqual(parsed_list["matched_operators"], 1)

                buf_insp = io.StringIO()
                with redirect_stdout(buf_insp):
                    rc2 = cli_main(
                        [
                            "hub-inspect",
                            "mock_10m_op",
                            "--bench-kernel",
                            "--n-docs",
                            "1024",
                            "--n-queries",
                            "16",
                            "--device",
                            "cpu",
                            "--cache-dir",
                            str(cache_dir),
                            "--endpoint",
                            ep,
                        ]
                    )
                self.assertEqual(rc2, 0)
                parsed_insp = json.loads(buf_insp.getvalue())
                self.assertTrue(parsed_insp["sha256_verified"])
                self.assertTrue(parsed_insp["manifold_invariants_verified"])
                self.assertIn("kernel_benchmark", parsed_insp)
                self.assertGreater(parsed_insp["kernel_benchmark"]["cpu_qps"], 0.0)

                buf_srch = io.StringIO()
                with redirect_stdout(buf_srch):
                    rc3 = cli_main(
                        [
                            "search",
                            "--faiss-index",
                            str(idx_path),
                            "--operator",
                            "hf://mock_10m_op",
                            "--queries",
                            str(q_path),
                            "--topk",
                            "5",
                            "--nprobe",
                            "8",
                            "--backend",
                            "cpu",
                            "--out",
                            str(out_npz),
                            "--cache-dir",
                            str(cache_dir),
                            "--endpoint",
                            ep,
                        ]
                    )
                self.assertEqual(rc3, 0)
                self.assertTrue(out_npz.is_file())

    def test_hub_eval_zero_pickle_and_exact_fp32_parity(self) -> None:
        from contextlib import contextmanager, redirect_stdout
        from http.server import HTTPServer, SimpleHTTPRequestHandler
        import hashlib
        import io
        import json
        import threading

        import faiss
        from carat_pq import evaluate_hub_suite, list_hub_eval_suites
        from carat_pq.cli import main as cli_main
        from carat_pq.metrics import evaluate_retrieval

        @contextmanager
        def _serve_dir(root_dir: Path):
            class _QuietHandler(SimpleHTTPRequestHandler):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, directory=str(root_dir), **kwargs)

                def log_message(self, format: str, *args) -> None:  # noqa: A002
                    return

            srv = HTTPServer(("localhost", 0), _QuietHandler)
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                yield f"http://localhost:{srv.server_port}"
            finally:
                srv.shutdown()
                srv.server_close()
                th.join(timeout=2.0)

        with tempfile.TemporaryDirectory() as tmpd:
            tdir = Path(tmpd)
            repo_root = tdir / "Sanicee" / "CARAT-PQ" / "resolve" / "main"
            op_rel = "beir_rag/mock_eval_op.safetensors"
            idx_rel = "eval_indices/mock_eval_idx.faiss"
            qry_rel = "eval_queries/mock_eval_op.npz"
            for rel in (op_rel, idx_rel, qry_rel):
                (repo_root / rel).parent.mkdir(parents=True, exist_ok=True)

            # Reference FP32 operator (paper table precision) vs FP16-serialized Hub checkpoint
            tr_fp32 = CARATPQTransport(CARATPQConfig(norm_lut_dtype="fp32"), device="cpu").fit(
                self.snap, self.z0_cal, self.z1_cal
            )
            tr_fp16 = CARATPQTransport(CARATPQConfig(norm_lut_dtype="fp16"), device="cpu").fit(
                self.snap, self.z0_cal, self.z1_cal
            )
            tr_fp16.save_safetensors(repo_root / op_rel)
            faiss.write_index(self.snap.faiss_index, str(repo_root / idx_rel))

            _, ref_ids, _ = tr_fp32.search_cpu(self.q1, topk=100, nprobe=8)
            gt_pos = [{int(ref_ids[i, 0]), int(ref_ids[i, 2])} for i in range(self.q1.shape[0])]
            ref_metrics = evaluate_retrieval(ref_ids, gt_positives=gt_pos, map_k=100)
            pap_ndcg = round(float(ref_metrics["NDCG@10"]), 2)
            pap_r100 = round(float(ref_metrics["R@100"]), 2)

            offsets = [0]
            flat_ids = []
            for s in gt_pos:
                ordered = sorted(int(x) for x in s)
                flat_ids.extend(ordered)
                offsets.append(len(flat_ids))
            np.savez_compressed(
                repo_root / qry_rel,
                eval_mode=np.array("csr_positives"),
                q1=np.ascontiguousarray(self.q1, dtype=np.float32),
                gt_offsets=np.asarray(offsets, dtype=np.int32),
                gt_flat_ids=np.asarray(flat_ids, dtype=np.int32),
            )

            op_sha = hashlib.sha256((repo_root / op_rel).read_bytes()).hexdigest()
            idx_sha = hashlib.sha256((repo_root / idx_rel).read_bytes()).hexdigest()
            qry_sha = hashlib.sha256((repo_root / qry_rel).read_bytes()).hexdigest()
            manifest = {
                "project": "CARAT-PQ",
                "format_version": "carat_pq_v1",
                "num_operators": 1,
                "num_eval_indices": 1,
                "num_eval_suites": 1,
                "operators": [
                    {
                        "suite_id": "mock_eval_op",
                        "path": op_rel,
                        "domain": "beir_scifact",
                        "source_encoder": "mock_64",
                        "target_encoder": "mock_96",
                        "d0": 64,
                        "d1": 96,
                        "Kc": 32,
                        "M_pq": 8,
                        "n_cal": int(self.z0_cal.shape[0]),
                        "norm_lut_dtype": "fp16",
                        "size_bytes": int((repo_root / op_rel).stat().st_size),
                        "size_mib": 0.1,
                        "sha256": op_sha,
                        "fit_stats": tr_fp16.fit_stats,
                    }
                ],
                "eval_indices": [
                    {
                        "path": idx_rel,
                        "size_bytes": int((repo_root / idx_rel).stat().st_size),
                        "size_mib": 0.1,
                        "sha256": idx_sha,
                    }
                ],
                "eval_suites": [
                    {
                        "eval_id": "mock_eval_op",
                        "operator_suite_id": "mock_eval_op",
                        "paper_table": "Table 2",
                        "domain": "beir_scifact",
                        "index_path": idx_rel,
                        "index_sha256": idx_sha,
                        "queries_path": qry_rel,
                        "queries_sha256": qry_sha,
                        "eval_mode": "csr_positives",
                        "nprobe": 8,
                        "topk": 100,
                        "primary_metric": "NDCG@10",
                        "secondary_metric": "R@100",
                        "paper_table_primary": pap_ndcg,
                        "paper_table_secondary": pap_r100,
                    }
                ],
            }
            (repo_root / "MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")

            cache_dir = tdir / "eval_cache"
            with _serve_dir(tdir) as ep:
                suites = list_hub_eval_suites(cache_dir=cache_dir, endpoint=ep)
                self.assertEqual(len(suites), 1)
                res_fp32 = evaluate_hub_suite("mock_eval_op", dtype="fp32", backend="cpu", cache_dir=cache_dir, endpoint=ep)
                self.assertTrue(res_fp32["sha256_verified"])
                self.assertTrue(res_fp32["zero_pickle_verified"])
                self.assertEqual(res_fp32["abs_diff_vs_paper_primary"], 0.0)
                self.assertEqual(res_fp32["abs_diff_vs_paper_secondary"], 0.0)

                buf_cli = io.StringIO()
                with redirect_stdout(buf_cli):
                    rc = cli_main(["hub-eval", "--all", "--backend", "cpu", "--cache-dir", str(cache_dir), "--endpoint", ep])
                self.assertEqual(rc, 0)
                parsed_cli = json.loads(buf_cli.getvalue())
                self.assertEqual(parsed_cli["evaluated_suites"], 1)
                self.assertEqual(parsed_cli["max_abs_diff_vs_paper_primary_pp"], 0.0)

                # Tampered query bundle SHA-256 must fail closed
                manifest["eval_suites"][0]["queries_sha256"] = "f" * 64
                (repo_root / "MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")
                with self.assertRaises(ValueError):
                    evaluate_hub_suite(
                        "mock_eval_op",
                        cache_dir=tdir / "bad_eval_cache",
                        force_download=True,
                        endpoint=ep,
                    )

    def test_download_vision_assets_cli_and_skip_idempotency(self) -> None:
        import os
        from carat_pq.progress import ensure_cached_visual_features

        with tempfile.TemporaryDirectory() as tmpd:
            tdir = Path(tmpd)
            mroot = tdir / "models"
            droot = tdir / "datasets"
            for folder, wname in (
                ("clip-vit-base-patch16", "pytorch_model.bin"),
                ("siglip2-base-patch16-256", "model.safetensors"),
                ("dinov2-base", "model.safetensors"),
                ("clip-vit-large-patch14", "model.safetensors"),
            ):
                mdir = mroot / folder
                mdir.mkdir(parents=True, exist_ok=True)
                (mdir / "config.json").write_text("{}", encoding="utf-8")
                (mdir / wname).write_bytes(b"stub_weights")

            for ds in ("domainnet", "mscoco5k"):
                (droot / ds / "images").mkdir(parents=True, exist_ok=True)
                (droot / ds / "manifest.json").write_text("{}", encoding="utf-8")
            (droot / "sop").mkdir(parents=True, exist_ok=True)
            for fn in ("corpus-00000-of-00001.parquet", "query-00000-of-00001.parquet", "qrels-00000-of-00001.parquet"):
                (droot / "sop" / fn).write_bytes(b"P" * 2048)

            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "download_vision_assets.py"),
                    "--model-root",
                    str(mroot),
                    "--data-root",
                    str(droot),
                    "--no-tqdm",
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertNotIn("\r", proc.stdout)
            self.assertEqual(proc.stdout.count("[Model OK]"), 4)
            self.assertEqual(proc.stdout.count("[Dataset OK]"), 3)

            # Opt-out CARAT_NO_AUTO_DOWNLOAD=1 must fail fast offline without network calls when raw assets are absent
            old_env = {k: os.environ.get(k) for k in ("CARAT_DATA_ROOT", "CARAT_MODEL_ROOT", "CARAT_NO_AUTO_DOWNLOAD")}
            try:
                os.environ["CARAT_DATA_ROOT"] = str(tdir / "empty_data")
                os.environ["CARAT_MODEL_ROOT"] = str(tdir / "empty_models")
                os.environ["CARAT_NO_AUTO_DOWNLOAD"] = "1"
                with self.assertRaises(SystemExit):
                    ensure_cached_visual_features(tdir / "empty_cache", ["domainnet"], ["clip_b16"], ROOT)
            finally:
                for k, v in old_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

    def test_reproduction_visualization_scorecard_and_plots(self) -> None:
        from contextlib import redirect_stderr, redirect_stdout
        import importlib.util
        import io
        import json

        from carat_pq import format_hub_eval_progress_line, plot_hub_eval_parity, render_hub_eval_scorecard
        from carat_pq.cli import main as cli_main

        mock_results = [
            {
                "eval_id": "beir_scifact_minilm_l6_384_to_e5_large_1024",
                "paper_table": "Table 2",
                "backend": "cpu",
                "norm_lut_dtype": "fp32",
                "sha256_verified": True,
                "zero_pickle_verified": True,
                "primary_metric": "NDCG@10",
                "measured_primary": 54.12,
                "paper_table_primary": 54.12,
                "abs_diff_vs_paper_primary": 0.0,
                "secondary_metric": "R@100",
                "measured_secondary": 88.67,
                "paper_table_secondary": 88.67,
                "abs_diff_vs_paper_secondary": 0.0,
                "qps": 18420.5,
            },
            {
                "eval_id": "mscoco23k_t2i_clip_b16_to_siglip2_b16",
                "paper_table": "Table 3",
                "backend": "cpu",
                "norm_lut_dtype": "fp32",
                "sha256_verified": True,
                "zero_pickle_verified": True,
                "primary_metric": "mAP@100",
                "measured_primary": 33.55,
                "paper_table_primary": 33.55,
                "abs_diff_vs_paper_primary": 0.0,
                "secondary_metric": "R@1",
                "measured_secondary": 22.09,
                "paper_table_secondary": 22.09,
                "abs_diff_vs_paper_secondary": 0.0,
                "qps": 21350.0,
            },
        ]

        pline = format_hub_eval_progress_line(1, 2, mock_results[0])
        self.assertIn("PASS (0.00 pp)", pline)
        self.assertNotIn("\r", pline)

        sbuf = io.StringIO()
        table_txt = render_hub_eval_scorecard(mock_results, norm_lut_dtype="fp32", stream=sbuf)
        self.assertIn("CARAT-PQ Paper Reproduction Scorecard", table_txt)
        self.assertIn("2/2 suites at 0.00 pp exact match", table_txt)
        self.assertNotIn("\r", table_txt)

        has_mpl = importlib.util.find_spec("matplotlib") is not None
        with tempfile.TemporaryDirectory() as tmpd:
            tdir = Path(tmpd)
            parity_png = tdir / "parity.png"
            demo_png = tdir / "demo_diag.png"
            fig_dir = tdir / "paper_figs"

            if has_mpl:
                out_p = plot_hub_eval_parity(mock_results, parity_png, dpi=120)
                self.assertTrue(out_p.is_file())
                self.assertEqual(out_p.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

                out_buf = io.StringIO()
                err_buf = io.StringIO()
                with redirect_stdout(out_buf), redirect_stderr(err_buf):
                    rc_demo = cli_main(["demo", "--seed", "42", "--plot", str(demo_png)])
                self.assertEqual(rc_demo, 0)
                demo_json = json.loads(out_buf.getvalue())
                self.assertEqual(demo_json["plot_saved_to"], str(demo_png))
                self.assertEqual(demo_png.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

                proc = subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "scripts" / "generate_paper_assets.py"),
                        "--fig-dir",
                        str(fig_dir),
                        "--export-png",
                        "--png-dpi",
                        "120",
                        "--skip-tables",
                        "--skip-assets-mirror",
                    ],
                    cwd=str(ROOT),
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertEqual(len(list(fig_dir.glob("*.pdf"))), 7)
                self.assertEqual(len(list(fig_dir.glob("*.png"))), 7)
            else:
                with self.assertRaises(RuntimeError):
                    plot_hub_eval_parity(mock_results, parity_png)


if __name__ == "__main__":
    unittest.main()
