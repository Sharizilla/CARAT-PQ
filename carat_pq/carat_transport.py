"""CARAT-PQ: Codebook-Adjoint Regularized Asymmetric Transport on Frozen IVF-PQ Indices."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from statistics import NormalDist
import time
from typing import Any, Dict, Literal, Optional, Tuple

import numpy as np
import torch

from .cpu_adc_kernel import profile_cpu_single_table_stages, run_cpu_single_table_search
from .faiss_pq_index import CompressedPQSnapshot


@dataclass
class CARATPQConfig:
    """Hyperparameters for CARAT-PQ calibration and zero-write ADC query execution."""

    # Stage 1: Shrinkage & PQ-Noise-Aware Rectangular Polar Global Anchor
    cov_shrinkage: float = 0.35   # Ledoit-Wolf shrinkage \alpha \in (0, 1] against Marchenko-Pastur tail blowup
    lambda_pq: float = 0.50       # Anisotropic PQ quantization noise covariance weight
    polar_gamma: float = 0.35     # Base spectral exponent \gamma_0 \in [0, 1] (0 = Stiefel Procrustes, 1 = damped MMSE)
    kappa_max: float = 2.5        # Spectral condition number cap on P_0 (prevents norm warping)
    adaptive_cone_isometry: bool = True  # Closed-form nullspace & cone-alignment law (\omega_{iso} \in [0, 1), zero free constants)

    # Stage 2: IVF Voronoi Graph-Laplacian Smoothed Codebook Lifting
    use_voronoi_bias: bool = True
    use_voronoi_lowrank: bool = False  # Parsimonious cell-center lifting avoids n_c<<d0 Jacobian variance & keeps 1 ADC table/query
    local_rank: int = 0           # Optional rank-r local Jacobian for bias-variance ablation
    knn_graph: int = 16           # Symmetric k-NN graph degree on IVF centroids
    graph_tau: float = 16.0       # Heat-kernel temperature on unit IVF centroids
    bias_prior: float = 10.0      # Effective sample shrinkage \rho_b for cell center offset \Delta b_c
    bias_laplacian: float = 12.0  # Graph Laplacian smoothness \lambda_{G,b}
    slope_prior: float = 160.0    # Effective sample shrinkage \rho_w = O(r * 10) for local r-subspace slope
    slope_laplacian: float = 40.0 # Graph Laplacian smoothness \lambda_{G,w}

    # Stage 3: Native R^{d1} Routing & Static Norm-Correction Lookup Table
    routing_mode: Literal["native", "legacy"] = "native"
    use_norm_lut: bool = True     # Static M x 256 norm correction table S_c[m, b]
    norm_lut_dtype: Literal["fp32", "fp16"] = "fp32"  # Hardware FP32 or F16C/CUDA FP16 (50% S_lut RAM savings)
    norm_eps: float = 1e-6

    @classmethod
    def from_yaml(cls, yaml_path: Optional[Path | str] = None, **overrides: Any) -> "CARATPQConfig":
        """Load a CARATPQConfig preset from a YAML file (nested ``carat_pq_config:`` or flat mapping) with optional keyword overrides."""
        if yaml_path is None:
            return cls(**overrides)
        p = Path(yaml_path)
        if not p.is_file():
            raise FileNotFoundError(f"CARATPQConfig YAML file not found: {p}")
        raw_txt = p.read_text(encoding="utf-8")
        parsed_kv: Dict[str, Any] = {}
        try:
            import yaml as _yaml  # type: ignore[import-untyped]

            loaded = _yaml.safe_load(raw_txt)
            if not isinstance(loaded, dict):
                raise ValueError(f"Expected YAML mapping in {p}, got {type(loaded).__name__}")
            block = loaded.get("carat_pq_config", loaded)
            if not isinstance(block, dict):
                raise ValueError(f"Expected 'carat_pq_config' mapping in {p}, got {type(block).__name__}")
            parsed_kv = dict(block)
        except ImportError:
            has_nested = any(line.startswith("carat_pq_config:") for line in raw_txt.splitlines())
            in_block = not has_nested
            for raw_line in raw_txt.splitlines():
                if has_nested and raw_line.startswith("carat_pq_config:"):
                    in_block = True
                    continue
                if not in_block:
                    continue
                if has_nested and raw_line and not raw_line.startswith(" ") and not raw_line.lstrip().startswith("#"):
                    break
                stripped = raw_line.split("#", 1)[0].strip()
                if not stripped or ":" not in stripped:
                    continue
                k, v_str = [part.strip() for part in stripped.split(":", 1)]
                v_clean = v_str.strip("\"'")
                if v_clean.lower() in ("true", "false"):
                    parsed_kv[k] = v_clean.lower() == "true"
                elif k in ("routing_mode", "norm_lut_dtype"):
                    parsed_kv[k] = v_clean
                else:
                    try:
                        parsed_kv[k] = int(v_clean) if ("." not in v_clean and "e" not in v_clean.lower()) else float(v_clean)
                    except ValueError:
                        parsed_kv[k] = v_clean

        valid_fields = set(cls.__dataclass_fields__.keys())
        unknown = sorted(set(parsed_kv.keys()) - valid_fields)
        if unknown:
            raise ValueError(f"Unknown CARATPQConfig fields in {p}: {unknown}")
        parsed_kv.update(overrides)
        return cls(**parsed_kv)


class CARATPQTransport:
    """Zero-write cross-dimension codebook-adjoint transport on frozen IVF-PQ / OPQ snapshots."""

    def __init__(self, cfg: Optional[CARATPQConfig] = None, device: str = "cuda"):
        self.cfg = cfg or CARATPQConfig()
        req_dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.device = torch.device(req_dev if (req_dev == "cpu" or torch.cuda.is_available()) else "cpu")
        self.is_fitted = False
        self.fit_stats: Dict[str, float] = {}
        self.hub_entry: Optional[Dict[str, Any]] = None

    @staticmethod
    def _build_voronoi_laplacian(centroids: np.ndarray, knn: int, tau: float) -> np.ndarray:
        """Construct symmetric degree-normalized k-NN graph Laplacian L_G on IVF centroids (FP64)."""
        if not math.isfinite(float(tau)) or float(tau) < 0.0:
            raise ValueError(f"Heat-kernel temperature graph_tau must be finite and >= 0, got {tau}")
        Kc = centroids.shape[0]
        if Kc <= 1 or knn <= 0:
            return np.zeros((Kc, Kc), dtype=np.float64)
        norms = np.linalg.norm(centroids, axis=1, keepdims=True)
        c_unit = centroids / np.maximum(norms, 1e-12)
        sim = (c_unit @ c_unit.T).astype(np.float64)
        np.fill_diagonal(sim, -np.inf)

        k_eff = min(knn, Kc - 1)
        nbr_idx = np.argpartition(-sim, kth=k_eff - 1, axis=1)[:, :k_eff]
        W = np.zeros((Kc, Kc), dtype=np.float64)
        rows = np.repeat(np.arange(Kc), k_eff)
        cols = nbr_idx.reshape(-1)
        W[rows, cols] = np.exp(tau * (sim[rows, cols] - 1.0))
        W = 0.5 * (W + W.T)
        deg = np.sum(W, axis=1)
        pos_deg = deg > 0.0
        safe_deg = np.where(pos_deg, deg, 1.0)
        inv_sqrt_d = np.where(pos_deg, 1.0 / np.sqrt(safe_deg), 0.0)
        L = -(W * inv_sqrt_d[:, None]) * inv_sqrt_d[None, :]
        L[np.arange(Kc), np.arange(Kc)] += pos_deg.astype(np.float64)
        return L

    def fit_from_codes(
        self,
        snapshot: CompressedPQSnapshot,
        cal_ids: np.ndarray,
        z1_cal: np.ndarray,
    ) -> "CARATPQTransport":
        """Calibrate CARAT-PQ purely from indexed compressed PQ codes (``lambda_pq == 0``) without ``z0_cal``."""
        return self.fit(snapshot, None, z1_cal, cal_ids=cal_ids)

    def fit(
        self,
        snapshot: CompressedPQSnapshot,
        z0_cal: Optional[np.ndarray],
        z1_cal: np.ndarray,
        *,
        cal_ids: Optional[np.ndarray] = None,
        predecoded_cal: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> "CARATPQTransport":
        """Calibrate CARAT-PQ in closed form using a small unlabeled calibration set D_cal.

        When ``cfg.lambda_pq == 0.0``, ``z0_cal`` may be ``None`` if either ``cal_ids`` (1D array of
        document IDs already indexed in ``snapshot``) or ``predecoded_cal=(cell_cal, z0_hat_cal)`` is
        supplied, eliminating any dependency on the legacy encoder ``phi_0`` or raw ``z0_cal`` vectors.
        """
        t_start = time.perf_counter()
        cfg = self.cfg

        scalar_checks = (
            ("cov_shrinkage", cfg.cov_shrinkage),
            ("lambda_pq", cfg.lambda_pq),
            ("polar_gamma", cfg.polar_gamma),
            ("kappa_max", cfg.kappa_max),
            ("graph_tau", cfg.graph_tau),
            ("bias_prior", cfg.bias_prior),
            ("bias_laplacian", cfg.bias_laplacian),
            ("slope_prior", cfg.slope_prior),
            ("slope_laplacian", cfg.slope_laplacian),
            ("norm_eps", cfg.norm_eps),
        )
        for name, val in scalar_checks:
            if not math.isfinite(float(val)):
                raise ValueError(f"Hyperparameter {name} must be finite, got {val}")

        if not (0.0 < cfg.cov_shrinkage <= 1.0):
            raise ValueError(f"Expected cov_shrinkage in (0, 1], got {cfg.cov_shrinkage}")
        if cfg.lambda_pq < 0.0:
            raise ValueError(f"Expected lambda_pq >= 0.0, got {cfg.lambda_pq}")
        if cfg.graph_tau < 0.0:
            raise ValueError(f"Expected graph_tau >= 0.0, got {cfg.graph_tau}")
        if cfg.bias_prior <= 0.0:
            raise ValueError(f"Theorem 3 requires bias_prior (rho_b) > 0, got {cfg.bias_prior}")
        if cfg.bias_laplacian < 0.0:
            raise ValueError(f"Theorem 3 requires bias_laplacian (lambda_G) >= 0, got {cfg.bias_laplacian}")
        if cfg.kappa_max < 1.0 or not (0.0 <= cfg.polar_gamma <= 1.0):
            raise ValueError(
                f"Expected kappa_max >= 1.0 and polar_gamma in [0, 1], got kappa_max={cfg.kappa_max}, polar_gamma={cfg.polar_gamma}"
            )
        if cfg.norm_eps <= 0.0:
            raise ValueError(f"Expected norm_eps > 0.0, got {cfg.norm_eps}")
        if cfg.use_voronoi_lowrank and int(cfg.local_rank) > 0:
            if cfg.slope_prior <= 0.0 or cfg.slope_laplacian < 0.0:
                raise ValueError(
                    f"Local low-rank branch requires slope_prior > 0 and slope_laplacian >= 0, "
                    f"got slope_prior={cfg.slope_prior}, slope_laplacian={cfg.slope_laplacian}"
                )
        if cfg.routing_mode not in ("native", "legacy"):
            raise ValueError(f"Unsupported routing_mode={cfg.routing_mode!r}; expected 'native' or 'legacy'")
        if cfg.norm_lut_dtype not in ("fp32", "fp16"):
            raise ValueError(f"Unsupported norm_lut_dtype={cfg.norm_lut_dtype!r}; expected 'fp32' or 'fp16'")

        z1_cal64 = np.asarray(z1_cal, dtype=np.float64)
        if z1_cal64.ndim != 2 or not bool(np.all(np.isfinite(z1_cal64))):
            raise ValueError("Calibration target matrix z1_cal must be a finite 2D array")
        n_cal_1, d1 = z1_cal64.shape
        d0 = int(snapshot.d0)
        if n_cal_1 < 2:
            raise ValueError(
                f"Calibration set must contain at least 2 items for centered cross-covariance estimation (got n_cal={n_cal_1})"
            )
        if d1 < d0:
            raise ValueError(
                f"CARAT-PQ codebook-adjoint lifting requires target dimension d1 >= legacy dimension d0 (got d1={d1} < d0={d0})"
            )

        if z0_cal is None:
            if cfg.lambda_pq > 0.0:
                raise ValueError(
                    f"Pure compressed-code calibration without z0_cal requires lambda_pq == 0.0, got lambda_pq={cfg.lambda_pq}"
                )
            if (cal_ids is None) == (predecoded_cal is None):
                raise ValueError("When z0_cal is None, provide exactly one of cal_ids or predecoded_cal=(cell_cal, z0_hat_cal)")
            if cal_ids is not None:
                cell_cal, _, z0_hat_f32 = snapshot.decode_by_ids(cal_ids)
            else:
                assert predecoded_cal is not None
                cell_in, z0_hat_in = predecoded_cal
                cell_cal = np.asarray(cell_in, dtype=np.int64)
                z0_hat_f32 = np.asarray(z0_hat_in, dtype=np.float32)
                if cell_cal.ndim != 1 or z0_hat_f32.ndim != 2 or cell_cal.shape[0] != z0_hat_f32.shape[0]:
                    raise ValueError("predecoded_cal=(cell_cal, z0_hat_cal) must have shapes (N_cal,) and (N_cal, d0)")
                if bool(np.any((cell_cal < 0) | (cell_cal >= snapshot.nlist))):
                    raise ValueError(f"predecoded_cal cell_cal indices out of range [0, {snapshot.nlist})")
            z0_hat64 = z0_hat_f32.astype(np.float64)
            if z0_hat64.shape != (n_cal_1, d0) or not bool(np.all(np.isfinite(z0_hat64))):
                raise ValueError(
                    f"Decoded calibration shape mismatch or non-finite values: z0_hat={z0_hat64.shape}, z1_cal={z1_cal64.shape}, d0={d0}"
                )
            n_cal = n_cal_1
            eps_pq: Optional[np.ndarray] = None
        else:
            z0_cal64 = np.asarray(z0_cal, dtype=np.float64)
            if z0_cal64.ndim != 2 or not bool(np.all(np.isfinite(z0_cal64))):
                raise ValueError("Calibration matrix z0_cal must be a finite 2D array")
            n_cal, d0_in = z0_cal64.shape
            if n_cal != n_cal_1 or d0_in != d0:
                raise ValueError(
                    f"Calibration shape mismatch: z0_cal={z0_cal64.shape}, z1_cal={z1_cal64.shape}, snapshot.d0={d0}"
                )
            # Quantize calibration legacy vectors through the frozen IVF-PQ / OPQ codebooks (or direct ID decode if supplied)
            if cal_ids is not None and cfg.lambda_pq == 0.0:
                cell_cal, _, z0_hat_f32 = snapshot.decode_by_ids(cal_ids)
                if z0_hat_f32.shape != (n_cal, d0):
                    raise ValueError(f"cal_ids length {z0_hat_f32.shape[0]} does not match z1_cal length {n_cal}")
            else:
                cell_cal, _, z0_hat_f32 = snapshot.quantize_external_vectors(z0_cal.astype(np.float32))
            z0_hat64 = z0_hat_f32.astype(np.float64)
            eps_pq = z0_hat64 - z0_cal64

        # ---------------- Stage 1: Shrinkage & PQ-Noise-Aware Rectangular Polar Anchor ----------------
        mean_0 = np.mean(z0_hat64, axis=0)
        mean_1 = np.mean(z1_cal64, axis=0)
        Z0c = z0_hat64 - mean_0
        Z1c = z1_cal64 - mean_1
        if float(np.linalg.norm(Z0c)) <= 1e-12 or float(np.linalg.norm(Z1c)) <= 1e-12:
            raise ValueError(
                "Calibration matrices must contain at least 2 distinct non-degenerate samples with positive centered variance"
            )

        C_10 = (Z1c.T @ Z0c) / max(n_cal, 1)       # (d1, d0)
        Sigma_00 = (Z0c.T @ Z0c) / max(n_cal, 1)   # (d0, d0)
        Sigma_pq = (
            (eps_pq.T @ eps_pq) / max(n_cal, 1)
            if (cfg.lambda_pq > 0.0 and eps_pq is not None)
            else np.zeros_like(Sigma_00)
        )

        base_cov = Sigma_00 + cfg.lambda_pq * Sigma_pq
        iso_var = max(float(np.trace(base_cov)) / max(d0, 1), 1e-8)
        alpha = float(np.clip(cfg.cov_shrinkage, 1e-4, 1.0))
        G_00 = (1.0 - alpha) * base_cov + alpha * iso_var * np.eye(d0)

        W_raw = np.linalg.solve(G_00, C_10.T).T  # (d1, d0)
        U_svd, s_vals, Vt_svd = np.linalg.svd(W_raw, full_matrices=False)
        if s_vals.size == 0 or float(s_vals[0]) <= 1e-12:
            raise ValueError(
                "Calibration cross-covariance C_10 is numerically zero; cannot fit non-degenerate CARAT-PQ operator"
            )
        U_stiefel = U_svd @ Vt_svd  # St(d0, d1) when d1 >= d0; unique when rank(C_10) == d0
        pos_mask = s_vals > 1e-12
        U_active = (
            U_stiefel
            if bool(np.all(pos_mask))
            else ((U_svd[:, pos_mask] @ Vt_svd[pos_mask, :]) if bool(np.any(pos_mask)) else np.zeros_like(U_stiefel))
        )

        # Closed-form unlabeled cone-isometry interpolation ansatz (zero free constants, continuous on [0, 1)):
        # Uses unique Moore-Penrose active partial polar factor U_+ so rank-deficient N_cal <= d0 is gauge-invariant.
        if cfg.adaptive_cone_isometry and d1 > d0:
            f_null = max(0.0, 1.0 - float(d0) / float(d1))
            e_cone = max(0.0, float(np.dot(mean_1, U_active @ mean_0))) ** 2
            e_cov = max(0.0, float(np.sum(U_active * C_10))) ** 2
            denom_cone = e_cone + e_cov
            r_cone = (e_cone / denom_cone) if denom_cone > 0.0 else 0.0
            omega_iso = float(f_null * r_cone)
        else:
            omega_iso = 0.0

        gamma_eff = float(cfg.polar_gamma * (1.0 - omega_iso))
        if gamma_eff <= 0.0:
            rel_s = np.ones_like(s_vals)
        else:
            s_med = float(np.median(s_vals[pos_mask])) if bool(np.any(pos_mask)) else 1.0
            rel_s = np.zeros_like(s_vals)
            rel_s[pos_mask] = np.clip(s_vals[pos_mask] / s_med, 1.0 / cfg.kappa_max, cfg.kappa_max) ** gamma_eff

        W_shape = (U_svd * rel_s[None, :]) @ Vt_svd  # Unscaled spectrally tempered polar operator
        # Exact Bayes-MMSE trace scale \eta_{MMSE}^\star + globally continuous cone-isometry compensation:
        num_eta = float(np.sum(W_shape * C_10))
        W_cov = W_shape @ base_cov
        den_eta = float(np.sum(W_cov * W_shape))
        eta_mmse = max(num_eta / max(den_eta, 1e-12), 1e-6)
        eta_star = float(min(max(1.0, eta_mmse), eta_mmse * ((float(d1) / float(d0)) ** omega_iso)))

        W_glob = eta_star * W_shape
        b_glob = mean_1 - W_glob @ mean_0
        t_stage1_end = time.perf_counter()

        # ---------------- Stage 2: Voronoi Graph-Laplacian Smoothed Subspace Lifting ----------------
        Kc = snapshot.nlist
        mu_orig = snapshot.orig_centroids.astype(np.float64)  # (Kc, d0)
        L_G = self._build_voronoi_laplacian(mu_orig, cfg.knn_graph, cfg.graph_tau)
        counts = np.bincount(cell_cal, minlength=Kc).astype(np.float64)

        pred_glob = z0_hat64 @ W_glob.T + b_glob[None, :]
        res_1 = z1_cal64 - pred_glob
        rho_b_eff = float(cfg.bias_prior / max(1.0 - omega_iso, 1e-3))

        if cfg.use_voronoi_bias:
            R_sum = np.zeros((Kc, d1), dtype=np.float64)
            np.add.at(R_sum, cell_cal, res_1)
            H_bias = np.diag(counts + rho_b_eff) + cfg.bias_laplacian * L_G
            delta_B = np.linalg.solve(H_bias, R_sum)  # (Kc, d1)
        else:
            delta_B = np.zeros((Kc, d1), dtype=np.float64)

        h_cells = mu_orig @ W_glob.T + b_glob[None, :] + delta_B  # (Kc, d1)
        R_opq64 = snapshot.R_opq.astype(np.float64)
        t_stage2_end = time.perf_counter()

        r_rank = min(int(cfg.local_rank), d0, d1) if (cfg.use_voronoi_lowrank and cfg.local_rank > 0) else 0
        if r_rank > 0:
            delta_0 = z0_hat64 - mu_orig[cell_cal]  # (N_cal, d0)
            res_after_bias = z1_cal64 - (h_cells[cell_cal] + delta_0 @ W_glob.T)

            # Extract top-r principal subspace of IVF residuals \delta_0 (avoids full-d0 variance overfitting)
            Cov_delta = (delta_0.T @ delta_0) / max(n_cal, 1)
            eig_vals, eig_vecs = np.linalg.eigh(Cov_delta)
            top_idx = np.argsort(eig_vals)[::-1][:r_rank]
            lam_r = np.maximum(eig_vals[top_idx], 1e-8)
            Phi_r = eig_vecs[:, top_idx]  # (d0, r) orthonormal columns
            # Dimensionless whitened r-D coordinates \xi_j: E[\xi \xi^T] = I_r
            inv_std_r = 1.0 / np.sqrt(lam_r + 0.10 * float(np.mean(lam_r)))
            W_sub = Phi_r * inv_std_r[None, :]  # (d0, r)
            xi = delta_0 @ W_sub                # (N_cal, r)

            E_sum = np.zeros((Kc, d1 * r_rank), dtype=np.float64)
            order = np.argsort(cell_cal)
            sorted_cells = cell_cal[order]
            uniq_c, split_idx = np.unique(sorted_cells, return_index=True)
            res_sorted = res_after_bias[order]
            xi_sorted = xi[order]
            for idx_u, c_id in enumerate(uniq_c):
                st = split_idx[idx_u]
                ed = split_idx[idx_u + 1] if idx_u + 1 < len(uniq_c) else n_cal
                E_sum[c_id] = (res_sorted[st:ed].T @ xi_sorted[st:ed]).reshape(-1)

            H_slope = np.diag(counts + cfg.slope_prior) + cfg.slope_laplacian * L_G
            U_flat = np.linalg.solve(H_slope, E_sum)  # (Kc, d1 * r) closed-form linear solve
            U_cells = U_flat.reshape(Kc, d1, r_rank).astype(np.float32)
            # Shared rotated subspace basis V_rot = R_opq @ W_sub -> (d0, r)
            V_rot_shared = (R_opq64 @ W_sub).astype(np.float32)
        else:
            U_cells = np.zeros((Kc, d1, 0), dtype=np.float32)
            V_rot_shared = np.zeros((d0, 0), dtype=np.float32)

        # ---------------- Stage 3: Fuse OPQ, Native Centroids & Static Norm LUT ----------------
        s_wg_top = float(eta_star * float(np.max(rel_s)))
        if not math.isfinite(s_wg_top) or s_wg_top <= 0.0 or s_wg_top > 1e3:
            raise ValueError(
                f"Fitted W_glob top singular value {s_wg_top} out of valid range (0, 1e3]; check calibration scaling"
            )
        W_glob_rot = (W_glob @ R_opq64.T).astype(np.float32)  # (d1, d0)
        h_cells_f32 = h_cells.astype(np.float32)              # (Kc, d1)

        h_norms64 = np.linalg.norm(h_cells, axis=1, keepdims=True)
        if not bool(np.all(np.isfinite(h_norms64))) or bool(np.any(h_norms64 <= 1e-12)):
            raise ValueError(
                "Lifted Voronoi cell centers h_cells collapsed to zero norm; check calibration inputs and legacy centroids"
            )
        h_norms = np.linalg.norm(h_cells_f32, axis=1, keepdims=True)
        if bool(np.all(h_norms >= 1e-6)):
            nu_native = h_cells_f32 / h_norms
        else:
            nu_native = (h_cells / h_norms64).astype(np.float32)

        mu_orig_f32 = snapshot.orig_centroids.astype(np.float32)
        mu_norms = np.linalg.norm(mu_orig_f32, axis=1, keepdims=True)
        mu_legacy_unit = mu_orig_f32 / np.maximum(mu_norms, 1e-8)

        M_pq = snapshot.M
        B_pq = snapshot.B_pq
        d_sub = snapshot.d_sub

        self.d0 = d0
        self.d1 = d1
        self.Kc = Kc
        self.M_pq = M_pq
        self.B_pq = B_pq
        self.d_sub = d_sub
        self.r_rank = r_rank

        self.W_glob_f32 = torch.from_numpy(W_glob.astype(np.float32)).to(self.device)
        self.b_glob_f32 = torch.from_numpy(b_glob.astype(np.float32)).to(self.device)
        self.mean_0_f32 = torch.from_numpy(mean_0.astype(np.float32)).to(self.device)
        self.mean_1_f32 = torch.from_numpy(mean_1.astype(np.float32)).to(self.device)
        self.W_glob_rot_t = torch.from_numpy(W_glob_rot).to(self.device)         # (d1, d0)
        self.h_cells_t = torch.from_numpy(h_cells_f32).to(self.device)           # (Kc, d1)
        self.nu_native_t = torch.from_numpy(nu_native).to(self.device)           # (Kc, d1)
        self.mu_legacy_t = torch.from_numpy(mu_legacy_unit).to(self.device)      # (Kc, d0)
        self.U_cells_t = torch.from_numpy(U_cells).to(self.device)               # (Kc, d1, r)
        self.V_rot_shared_t = torch.from_numpy(V_rot_shared).to(self.device)     # (d0, r)
        self.pq_cb_t = torch.from_numpy(snapshot.pq_codebooks).to(self.device)   # (M, B_pq, d_sub)

        if cfg.use_norm_lut:
            S_lut = torch.empty((Kc, M_pq, B_pq), device=self.device, dtype=torch.float32)
            cb_flat_T = self.pq_cb_t.permute(0, 2, 1)  # (M, d_sub, B_pq)
            if r_rank == 0:
                # Shared W_glob_rot across all Kc cells: compute quadratic table once (64.0 MiB instead of 8.00 GiB at d1=1024, M=64, Kc=128)
                Wc_shared = self.W_glob_rot_t.view(1, d1, M_pq, d_sub).permute(0, 2, 1, 3)  # (1, M, d1, d_sub)
                quad_shared = torch.matmul(Wc_shared, cb_flat_T.unsqueeze(0)).pow(2).sum(dim=2)  # (1, M, B_pq)
                base_all = (self.h_cells_t.pow(2).sum(dim=1) / float(M_pq))[:, None, None]       # (Kc, 1, 1)
                gc_all = torch.matmul(self.h_cells_t, self.W_glob_rot_t)                         # (Kc, d0)
                lin_all = 2.0 * torch.matmul(
                    gc_all.view(Kc, M_pq, 1, d_sub), cb_flat_T.unsqueeze(0)
                ).squeeze(2)  # (Kc, M, B_pq)
                S_lut[:] = base_all + lin_all + quad_shared
            else:
                chunk = 16
                for st in range(0, Kc, chunk):
                    ed = min(st + chunk, Kc)
                    hc = self.h_cells_t[st:ed]
                    Wc = self.W_glob_rot_t.unsqueeze(0) + torch.matmul(
                        self.U_cells_t[st:ed], self.V_rot_shared_t.T.unsqueeze(0)
                    )
                    base_term = (hc.pow(2).sum(dim=1) / float(M_pq))[:, None, None]
                    gc = torch.bmm(Wc.transpose(1, 2), hc.unsqueeze(2)).squeeze(2)
                    gc_m = gc.view(ed - st, M_pq, 1, d_sub)
                    lin_term = 2.0 * torch.matmul(gc_m, cb_flat_T.unsqueeze(0)).squeeze(2)

                    Wc_m = Wc.view(ed - st, d1, M_pq, d_sub).permute(0, 2, 1, 3)
                    proj_cb = torch.matmul(Wc_m, cb_flat_T.unsqueeze(0))
                    quad_term = proj_cb.pow(2).sum(dim=2)

                    S_lut[st:ed] = base_term + lin_term + quad_term
            if not bool(torch.isfinite(S_lut).all().item()):
                raise ValueError("Static norm LUT S_lut contains non-finite values")
            if cfg.norm_lut_dtype == "fp16":
                max_abs_slut = float(torch.max(torch.abs(S_lut)).item()) if S_lut.numel() > 0 else 0.0
                if max_abs_slut > 65504.0:
                    raise ValueError(
                        f"Static norm LUT S_lut max magnitude {max_abs_slut:.3e} exceeds IEEE-754 FP16 range 65504.0; "
                        "unit-normalize gallery/calibration embeddings or use norm_lut_dtype='fp32'"
                    )
                self.S_lut_t: Optional[torch.Tensor] = S_lut.to(torch.float16)
            else:
                self.S_lut_t = S_lut
        else:
            self.S_lut_t = None

        offsets = [0]
        for c in range(Kc):
            offsets.append(offsets[-1] + int(snapshot.invlist_ids[c].size))
        total_items = offsets[-1]
        flat_ids = np.empty((total_items,), dtype=np.int64)
        flat_codes = np.empty((total_items, M_pq), dtype=np.uint8)
        for c in range(Kc):
            st, ed = offsets[c], offsets[c + 1]
            if ed > st:
                flat_ids[st:ed] = snapshot.invlist_ids[c]
                flat_codes[st:ed] = snapshot.invlist_codes[c]

        self.cell_offsets = np.asarray(offsets, dtype=np.int64)
        self.cell_lengths = np.diff(self.cell_offsets)
        self.cell_offsets_t = torch.from_numpy(self.cell_offsets[:-1]).to(self.device)
        self.cell_lengths_t = torch.from_numpy(self.cell_lengths).to(self.device)
        self.flat_ids_t = torch.from_numpy(flat_ids).to(self.device)
        self.flat_codes_t = torch.from_numpy(flat_codes).to(self.device)

        # Contiguous CPU buffers for zero-copy C++17 AVX2+OpenMP CPU search_cpu()
        self._cpu_nu_native = np.ascontiguousarray(nu_native, dtype=np.float32)
        self._cpu_h_cells = np.ascontiguousarray(h_cells_f32, dtype=np.float32)
        self._cpu_W_glob_rot = np.ascontiguousarray(W_glob_rot, dtype=np.float32)
        self._cpu_pq_cb = np.ascontiguousarray(snapshot.pq_codebooks, dtype=np.float32)
        if self.S_lut_t is not None and cfg.norm_lut_dtype == "fp16":
            self._cpu_S_lut = None
            self._cpu_S_lut_fp16: Optional[np.ndarray] = np.ascontiguousarray(
                self.S_lut_t.cpu().numpy().view(np.uint16), dtype=np.uint16
            )
        elif self.S_lut_t is not None:
            self._cpu_S_lut = np.ascontiguousarray(self.S_lut_t.cpu().numpy(), dtype=np.float32)
            self._cpu_S_lut_fp16 = None
        else:
            self._cpu_S_lut = None
            self._cpu_S_lut_fp16 = None
        self._cpu_flat_ids = np.ascontiguousarray(flat_ids, dtype=np.int64)
        self._cpu_flat_codes = np.ascontiguousarray(flat_codes, dtype=np.uint8)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t_end = time.perf_counter()
        fit_sec = t_end - t_start
        stiefel_err = float(np.linalg.norm(U_stiefel.T @ U_stiefel - np.eye(d0)))
        op_floats = (
            self.W_glob_rot_t.numel()
            + self.h_cells_t.numel()
            + self.nu_native_t.numel()
            + self.U_cells_t.numel()
            + self.V_rot_shared_t.numel()
        )
        slut_elems = self.S_lut_t.numel() if self.S_lut_t is not None else 0
        slut_elem_bytes = 2 if cfg.norm_lut_dtype == "fp16" else 4
        self.fit_stats = {
            "fit_seconds": fit_sec,
            "stage1_polar_seconds": float(t_stage1_end - t_start),
            "stage2_laplacian_seconds": float(t_stage2_end - t_stage1_end),
            "stage3_norm_lut_seconds": float(t_end - t_stage2_end),
            "eta_star_scale": eta_star,
            "eta_mmse_raw": eta_mmse,
            "omega_cone_isometry": omega_iso,
            "gamma_effective": gamma_eff,
            "stiefel_orthogonality_error": stiefel_err,
            "observed_voronoi_cells": float(np.sum(counts > 0)),
            "empty_voronoi_cells": float(np.sum(counts == 0)),
            "metadata_mb_fp32": float((op_floats + slut_elems) * 4 / (1024.0 ** 2)),          # binary MiB (2^20 B)
            "metadata_mb_active": float((op_floats * 4 + slut_elems * slut_elem_bytes) / (1024.0 ** 2)),  # binary MiB (2^20 B)
            "index_bytes_written": 0.0,
        }
        self.is_fitted = True
        self.has_snapshot = True
        return self

    def state_dict_tensors(self) -> Tuple[Dict[str, torch.Tensor], Dict[str, str]]:
        """Export calibrated CARAT-PQ operator tensors and metadata for .safetensors serialization."""
        assert self.is_fitted, "Call fit() before exporting state_dict_tensors()"
        tensors: Dict[str, torch.Tensor] = {
            "W_glob": self.W_glob_f32.detach().cpu().contiguous(),
            "b_glob": self.b_glob_f32.detach().cpu().contiguous(),
            "mean_0": self.mean_0_f32.detach().cpu().contiguous(),
            "mean_1": self.mean_1_f32.detach().cpu().contiguous(),
            "W_glob_rot": self.W_glob_rot_t.detach().cpu().contiguous(),
            "h_cells": self.h_cells_t.detach().cpu().contiguous(),
            "nu_native": self.nu_native_t.detach().cpu().contiguous(),
            "mu_legacy": self.mu_legacy_t.detach().cpu().contiguous(),
            "pq_codebooks": self.pq_cb_t.detach().cpu().contiguous(),
        }
        if self.r_rank > 0:
            tensors["U_cells"] = self.U_cells_t.detach().cpu().contiguous()
            tensors["V_rot_shared"] = self.V_rot_shared_t.detach().cpu().contiguous()
        if self.S_lut_t is not None:
            tensors["S_lut"] = self.S_lut_t.detach().cpu().contiguous()

        meta: Dict[str, str] = {
            "format_version": "carat_pq_v1",
            "d0": str(self.d0),
            "d1": str(self.d1),
            "Kc": str(self.Kc),
            "M_pq": str(self.M_pq),
            "B_pq": str(self.B_pq),
            "d_sub": str(self.d_sub),
            "r_rank": str(self.r_rank),
            "config_json": json.dumps(asdict(self.cfg), sort_keys=True),
            "fit_stats_json": json.dumps(self.fit_stats, sort_keys=True),
        }
        return tensors, meta

    def save_safetensors(self, path: str | Path, extra_metadata: Optional[Dict[str, str]] = None) -> Path:
        """Save calibrated CARAT-PQ operator (0 index codes) to a verifiable .safetensors file."""
        from safetensors.torch import save_file

        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tensors, meta = self.state_dict_tensors()
        if extra_metadata:
            for k, v in extra_metadata.items():
                meta[str(k)] = str(v)
        save_file(tensors, str(out_p), metadata=meta)
        return out_p

    def bind_snapshot(self, snapshot: CompressedPQSnapshot) -> "CARATPQTransport":
        """Attach a target CompressedPQSnapshot's inverted lists to a deserialized CARAT-PQ operator."""
        if (self.d0, self.Kc, self.M_pq, self.B_pq, self.d_sub) != (
            snapshot.d0,
            snapshot.nlist,
            snapshot.M,
            snapshot.B_pq,
            snapshot.d_sub,
        ):
            raise ValueError(
                f"Snapshot geometry mismatch: operator expects (d0={self.d0}, Kc={self.Kc}, M={self.M_pq}, B={self.B_pq}), "
                f"got (d0={snapshot.d0}, Kc={snapshot.nlist}, M={snapshot.M}, B={snapshot.B_pq})"
            )
        if not np.allclose(self.pq_cb_t.detach().cpu().float().numpy(), snapshot.pq_codebooks, atol=1e-4, rtol=1e-4):
            raise ValueError("Codebook mismatch: .safetensors pq_codebooks do not match target CompressedPQSnapshot")

        offsets = [0]
        for c in range(self.Kc):
            offsets.append(offsets[-1] + int(snapshot.invlist_ids[c].size))
        total_items = offsets[-1]
        flat_ids = np.empty((total_items,), dtype=np.int64)
        flat_codes = np.empty((total_items, self.M_pq), dtype=np.uint8)
        for c in range(self.Kc):
            st, ed = offsets[c], offsets[c + 1]
            if ed > st:
                flat_ids[st:ed] = snapshot.invlist_ids[c]
                flat_codes[st:ed] = snapshot.invlist_codes[c]

        self.cell_offsets = np.asarray(offsets, dtype=np.int64)
        self.cell_lengths = np.diff(self.cell_offsets)
        self.cell_offsets_t = torch.from_numpy(self.cell_offsets[:-1]).to(self.device)
        self.cell_lengths_t = torch.from_numpy(self.cell_lengths).to(self.device)
        self.flat_ids_t = torch.from_numpy(flat_ids).to(self.device)
        self.flat_codes_t = torch.from_numpy(flat_codes).to(self.device)
        self._cpu_flat_ids = np.ascontiguousarray(flat_ids, dtype=np.int64)
        self._cpu_flat_codes = np.ascontiguousarray(flat_codes, dtype=np.uint8)
        self.has_snapshot = True
        return self

    def bind_synthetic_codes(self, n_docs: int = 32768, seed: int = 42) -> CompressedPQSnapshot:
        """Bind deterministic synthetic compressed inverted lists onto a loaded operator's real PQ codebooks.

        Enables immediate zero-dataset C++17 OpenMP/F16C and PyTorch CUDA CSR search/latency verification
        on any pre-calibrated operator pulled via :meth:`from_hub` or :meth:`from_safetensors`.
        """
        if not self.is_fitted:
            raise ValueError("Operator must be fitted or loaded before calling bind_synthetic_codes()")
        if int(n_docs) <= 0:
            raise ValueError(f"n_docs must be >= 1, got {n_docs}")
        import faiss

        nbits = int(round(math.log2(self.B_pq)))
        rng = np.random.default_rng(int(seed))
        pq_cb = np.ascontiguousarray(self.pq_cb_t.detach().cpu().float().numpy(), dtype=np.float32)
        mu_orig = np.ascontiguousarray(self.mu_legacy_t.detach().cpu().float().numpy(), dtype=np.float32)
        r_eye = np.eye(self.d0, dtype=np.float32)

        cell_assign = rng.integers(0, self.Kc, size=int(n_docs), endpoint=False)
        all_codes = rng.integers(0, self.B_pq, size=(int(n_docs), self.M_pq), dtype=np.uint8)
        order = np.argsort(cell_assign, kind="mergesort")
        sorted_cells = cell_assign[order]
        counts = np.bincount(sorted_cells, minlength=self.Kc)
        splits = np.cumsum(counts)[:-1]
        id_groups = np.split(order.astype(np.int64), splits)
        code_groups = np.split(all_codes[order], splits, axis=0)

        invlist_ids = [np.ascontiguousarray(g, dtype=np.int64) for g in id_groups]
        invlist_codes = [np.ascontiguousarray(c, dtype=np.uint8).reshape(-1, self.M_pq) for c in code_groups]

        quantizer = faiss.IndexFlatL2(self.d0)
        quantizer.add(mu_orig)
        ivfpq = faiss.IndexIVFPQ(quantizer, self.d0, self.Kc, self.M_pq, nbits)
        ivfpq.by_residual = True
        faiss.copy_array_to_vector(pq_cb.reshape(-1), ivfpq.pq.centroids)
        ivfpq.is_trained = True

        snap = CompressedPQSnapshot(
            d0=self.d0,
            nlist=self.Kc,
            M=self.M_pq,
            nbits=nbits,
            use_opq=False,
            R_opq=r_eye,
            rot_centroids=mu_orig.copy(),
            orig_centroids=mu_orig,
            pq_codebooks=pq_cb,
            invlist_ids=invlist_ids,
            invlist_codes=invlist_codes,
            ntotal=int(n_docs),
            build_seconds=0.0,
            faiss_index=ivfpq,
        )
        self.bind_snapshot(snap)
        return snap

    @classmethod
    def from_safetensors(
        cls,
        path: str | Path,
        snapshot: Optional[CompressedPQSnapshot] = None,
        device: str = "cuda",
        override_norm_lut_dtype: Optional[Literal["fp32", "fp16"]] = None,
    ) -> "CARATPQTransport":
        """Load a calibrated CARAT-PQ operator from local .safetensors (or ``hf://`` URI) with manifold invariant checks."""
        if isinstance(path, str) and path.strip().startswith("hf://"):
            return cls.from_hub(
                path.strip(),
                snapshot=snapshot,
                device=device,
                override_norm_lut_dtype=override_norm_lut_dtype,
            )
        from safetensors import safe_open

        in_p = Path(path)
        tensors: Dict[str, torch.Tensor] = {}
        with safe_open(str(in_p), framework="pt", device="cpu") as f:
            meta = dict(f.metadata() or {})
            for k in f.keys():
                tensors[k] = f.get_tensor(k)

        if meta.get("format_version") != "carat_pq_v1":
            raise ValueError(f"Unsupported CARAT-PQ format_version: {meta.get('format_version')!r}")

        cfg_dict: Dict[str, Any] = json.loads(meta.get("config_json", "{}"))
        if override_norm_lut_dtype is not None:
            cfg_dict["norm_lut_dtype"] = override_norm_lut_dtype
        cfg = CARATPQConfig(**cfg_dict)
        inst = cls(cfg=cfg, device=device)

        d0, d1 = int(meta["d0"]), int(meta["d1"])
        if d1 < d0:
            raise ValueError(f"Invalid CARAT-PQ operator dimensions: expected d1 >= d0, got d1={d1} < d0={d0}")
        Kc, M_pq, B_pq, d_sub = int(meta["Kc"]), int(meta["M_pq"]), int(meta["B_pq"]), int(meta["d_sub"])
        r_rank = int(meta.get("r_rank", "0"))

        required_shapes: Dict[str, Tuple[int, ...]] = {
            "W_glob": (d1, d0),
            "b_glob": (d1,),
            "mean_0": (d0,),
            "mean_1": (d1,),
            "W_glob_rot": (d1, d0),
            "h_cells": (Kc, d1),
            "nu_native": (Kc, d1),
            "mu_legacy": (Kc, d0),
            "pq_codebooks": (M_pq, B_pq, d_sub),
        }
        if r_rank > 0:
            required_shapes["U_cells"] = (Kc, d1, r_rank)
            required_shapes["V_rot_shared"] = (d0, r_rank)
        for name, shp in required_shapes.items():
            if name not in tensors or tuple(tensors[name].shape) != shp:
                raise ValueError(f"Invalid or missing tensor {name!r}: expected {shp}")
            if not bool(torch.isfinite(tensors[name]).all().item()):
                raise ValueError(f"Non-finite values detected in deserialized tensor {name!r}")

        nu_norms = torch.linalg.norm(tensors["nu_native"].float(), dim=1)
        if float(torch.max(torch.abs(nu_norms - 1.0)).item()) > 5e-3:
            raise ValueError("Manifold invariant violation: nu_native rows must have unit L2 norm")

        wg64 = tensors["W_glob"].double()
        wrot64 = tensors["W_glob_rot"].double()
        s_wg = torch.linalg.svdvals(wg64)
        if float(s_wg[0].item()) <= 0.0 or float(s_wg[0].item()) > 1e3:
            raise ValueError(f"Spectral invariant violation: W_glob top singular value {float(s_wg[0].item())} out of (0, 1e3]")
        frob_wg = float(torch.linalg.norm(wg64).item())
        frob_wrot = float(torch.linalg.norm(wrot64).item())
        if abs(frob_wg - frob_wrot) > 1e-3 * max(1.0, frob_wg):
            raise ValueError("OPQ isometry violation: ||W_glob||_F and ||W_glob_rot||_F differ beyond FP32 tolerance")

        inst.d0, inst.d1, inst.Kc = d0, d1, Kc
        inst.M_pq, inst.B_pq, inst.d_sub, inst.r_rank = M_pq, B_pq, d_sub, r_rank

        inst.W_glob_f32 = tensors["W_glob"].float().to(inst.device)
        inst.b_glob_f32 = tensors["b_glob"].float().to(inst.device)
        inst.mean_0_f32 = tensors["mean_0"].float().to(inst.device)
        inst.mean_1_f32 = tensors["mean_1"].float().to(inst.device)
        inst.W_glob_rot_t = tensors["W_glob_rot"].float().to(inst.device)
        inst.h_cells_t = tensors["h_cells"].float().to(inst.device)
        inst.nu_native_t = tensors["nu_native"].float().to(inst.device)
        inst.mu_legacy_t = tensors["mu_legacy"].float().to(inst.device)
        inst.pq_cb_t = tensors["pq_codebooks"].float().to(inst.device)

        if r_rank > 0:
            inst.U_cells_t = tensors["U_cells"].float().to(inst.device)
            inst.V_rot_shared_t = tensors["V_rot_shared"].float().to(inst.device)
        else:
            inst.U_cells_t = torch.zeros((Kc, d1, 0), dtype=torch.float32, device=inst.device)
            inst.V_rot_shared_t = torch.zeros((d0, 0), dtype=torch.float32, device=inst.device)

        if cfg.use_norm_lut:
            if "S_lut" not in tensors:
                raise ValueError("Missing required 'S_lut' tensor in .safetensors when use_norm_lut=True")
            s_raw = tensors["S_lut"]
            if tuple(s_raw.shape) != (Kc, M_pq, B_pq) or not bool(torch.isfinite(s_raw.float()).all().item()):
                raise ValueError("Invalid or non-finite S_lut tensor in .safetensors")
            if cfg.norm_lut_dtype == "fp16":
                max_abs_slut = float(torch.max(torch.abs(s_raw.float())).item()) if s_raw.numel() > 0 else 0.0
                if max_abs_slut > 65504.0:
                    raise ValueError(
                        f"Static norm LUT S_lut max magnitude {max_abs_slut:.3e} exceeds IEEE-754 FP16 range 65504.0; "
                        "unit-normalize gallery/calibration embeddings or load with override_norm_lut_dtype='fp32'"
                    )
                inst.S_lut_t = s_raw.to(dtype=torch.float16, device=inst.device)
            elif override_norm_lut_dtype == "fp32" and s_raw.dtype == torch.float16:
                # Recompute exact FP32 S_lut in closed form (<10 ms) from serialized FP32 (W_glob_rot, h_cells, pq_codebooks)
                cb_flat_T = inst.pq_cb_t.permute(0, 2, 1)  # (M, d_sub, B)
                wc_m = inst.W_glob_rot_t.unsqueeze(0).view(1, d1, M_pq, d_sub).permute(0, 2, 1, 3)
                quad_shared = torch.matmul(wc_m, cb_flat_T.unsqueeze(0)).pow(2).sum(dim=2)  # (1, M, B)
                gc = torch.matmul(inst.h_cells_t, inst.W_glob_rot_t)  # (Kc, d0)
                lin_all = 2.0 * torch.matmul(gc.view(Kc, M_pq, 1, d_sub), cb_flat_T.unsqueeze(0)).squeeze(2)
                base_all = (inst.h_cells_t.pow(2).sum(dim=1) / float(M_pq))[:, None, None]
                inst.S_lut_t = (base_all + lin_all + quad_shared).to(dtype=torch.float32, device=inst.device)
            else:
                inst.S_lut_t = s_raw.to(dtype=torch.float32, device=inst.device)
        else:
            inst.S_lut_t = None

        inst._cpu_nu_native = np.ascontiguousarray(tensors["nu_native"].float().numpy(), dtype=np.float32)
        inst._cpu_h_cells = np.ascontiguousarray(tensors["h_cells"].float().numpy(), dtype=np.float32)
        inst._cpu_W_glob_rot = np.ascontiguousarray(tensors["W_glob_rot"].float().numpy(), dtype=np.float32)
        inst._cpu_pq_cb = np.ascontiguousarray(tensors["pq_codebooks"].float().numpy(), dtype=np.float32)
        if inst.S_lut_t is not None and cfg.norm_lut_dtype == "fp16":
            inst._cpu_S_lut = None
            inst._cpu_S_lut_fp16 = np.ascontiguousarray(
                inst.S_lut_t.detach().cpu().numpy().view(np.uint16), dtype=np.uint16
            )
        elif inst.S_lut_t is not None:
            inst._cpu_S_lut = np.ascontiguousarray(inst.S_lut_t.detach().cpu().numpy(), dtype=np.float32)
            inst._cpu_S_lut_fp16 = None
        else:
            inst._cpu_S_lut = None
            inst._cpu_S_lut_fp16 = None

        inst.fit_stats = json.loads(meta.get("fit_stats_json", "{}"))
        inst.is_fitted = True
        inst.has_snapshot = False
        if snapshot is not None:
            inst.bind_snapshot(snapshot)
        return inst

    @classmethod
    def from_hub(
        cls,
        operator_id_or_path: str,
        snapshot: Optional[CompressedPQSnapshot] = None,
        *,
        repo_id: str = "Sanicee/CARAT-PQ",
        revision: str = "main",
        device: str = "auto",
        cache_dir: Optional[str | Path] = None,
        verify_sha256: bool = True,
        force_download: bool = False,
        override_norm_lut_dtype: Optional[Literal["fp32", "fp16"]] = None,
        token: Optional[str] = None,
        endpoint: Optional[str] = None,
    ) -> "CARATPQTransport":
        """Download, SHA-256 verify, and load a pre-calibrated CARAT-PQ operator from Hugging Face Hub."""
        from .hub import download_hub_operator

        local_path, entry = download_hub_operator(
            operator_id_or_path,
            repo_id=repo_id,
            revision=revision,
            cache_dir=cache_dir,
            verify_sha256=verify_sha256,
            force_download=force_download,
            token=token,
            endpoint=endpoint,
        )
        inst = cls.from_safetensors(
            local_path,
            snapshot=snapshot,
            device=device,
            override_norm_lut_dtype=override_norm_lut_dtype,
        )
        inst.hub_entry = entry
        return inst

    @classmethod
    def from_legacy_identity_gpu(
        cls, snapshot: CompressedPQSnapshot, use_norm_lut: bool = True, device: str = "cuda"
    ) -> "CARATPQTransport":
        """Wrap a d0->d0 legacy PQ snapshot in the exact same GPU/CPU ADC engine for hardware-fair QPS baselines."""
        cfg = CARATPQConfig(
            lambda_pq=0.0,
            use_voronoi_bias=False,
            use_voronoi_lowrank=False,
            local_rank=0,
            routing_mode="native",
            use_norm_lut=use_norm_lut,
        )
        inst = cls(cfg, device=device)
        d0 = snapshot.d0
        eye = np.eye(d0, dtype=np.float32)
        # Fit with exact predecoded identity pairs so W_glob = I_{d0}, h_c = \mu_c even on 1-cell zero-residual indices
        dummy = np.vstack([snapshot.orig_centroids.astype(np.float32), eye[: max(2, min(d0, 4))]])
        norms = np.linalg.norm(dummy, axis=1, keepdims=True)
        dummy_u = np.where(norms > 1e-8, dummy / np.maximum(norms, 1e-8), eye[0:1])
        inst.fit(
            snapshot,
            z0_cal=None,
            z1_cal=dummy_u @ eye,
            predecoded_cal=(np.zeros(dummy_u.shape[0], dtype=np.int64), dummy_u),
        )
        # Override W_glob = I, h_cells = orig_centroids directly for exact unperturbed legacy metric
        W_rot = snapshot.R_opq.T.astype(np.float32)
        hc = snapshot.orig_centroids.astype(np.float32)
        nu = hc / np.maximum(np.linalg.norm(hc, axis=1, keepdims=True), 1e-8)
        inst.W_glob_f32 = torch.from_numpy(eye).to(inst.device)
        inst.W_glob_rot_t = torch.from_numpy(W_rot).to(inst.device)
        inst.h_cells_t = torch.from_numpy(hc).to(inst.device)
        inst.nu_native_t = torch.from_numpy(nu).to(inst.device)
        inst._cpu_W_glob_rot = np.ascontiguousarray(W_rot)
        inst._cpu_h_cells = np.ascontiguousarray(hc)
        inst._cpu_nu_native = np.ascontiguousarray(nu)
        if use_norm_lut:
            Kc, M_pq, B_pq, d_sub = inst.Kc, inst.M_pq, inst.B_pq, inst.d_sub
            S_lut = torch.empty((Kc, M_pq, B_pq), device=inst.device, dtype=torch.float32)
            cb_flat_T = inst.pq_cb_t.permute(0, 2, 1)
            Wc = inst.W_glob_rot_t.unsqueeze(0)
            Wc_m = Wc.view(1, d0, M_pq, d_sub).permute(0, 2, 1, 3)
            quad_shared = torch.matmul(Wc_m, cb_flat_T.unsqueeze(0)).pow(2).sum(dim=2)  # (1, M, B)
            gc = torch.matmul(inst.h_cells_t, inst.W_glob_rot_t)  # (Kc, d0)
            lin_all = 2.0 * torch.matmul(gc.view(Kc, M_pq, 1, d_sub), cb_flat_T.unsqueeze(0)).squeeze(2)
            base_all = (inst.h_cells_t.pow(2).sum(dim=1) / float(M_pq))[:, None, None]
            S_lut[:] = base_all + lin_all + quad_shared
            inst.S_lut_t = S_lut
            inst._cpu_S_lut = np.ascontiguousarray(S_lut.cpu().numpy(), dtype=np.float32)
        return inst

    def _normalize_queries_f32(self, q1: np.ndarray) -> np.ndarray:
        """Unit-normalize query batch in FP32 with an overflow/underflow-free FP64 slow-path and finite check."""
        q_raw = np.asarray(q1)
        if q_raw.ndim != 2 or q_raw.shape[0] <= 0 or q_raw.shape[1] != self.d1:
            raise ValueError(f"q1 must be a non-empty 2D array of shape (nq, {self.d1}), got {q_raw.shape}")
        if q_raw.dtype == np.float32:
            q_np = np.ascontiguousarray(q_raw, dtype=np.float32)
            with np.errstate(over="ignore", invalid="ignore"):
                q_norms = np.linalg.norm(q_np, axis=1, keepdims=True)
            if bool(np.all((q_norms >= 1e-8) & (q_norms <= 1e15))):
                return np.ascontiguousarray(q_np / q_norms, dtype=np.float32)
        if not bool(np.all(np.isfinite(q_raw))):
            raise ValueError("Query matrix q1 must contain only finite values (no NaN or Inf)")
        q64 = np.asarray(q_raw, dtype=np.float64)
        row_max = np.max(np.abs(q64), axis=1, keepdims=True)
        pos = row_max > 0.0
        q_scaled = np.where(pos, q64 / np.where(pos, row_max, 1.0), 0.0)
        n64 = np.linalg.norm(q_scaled, axis=1, keepdims=True)
        q_unit64 = np.where(pos, q_scaled / np.where(n64 > 0.0, n64, 1.0), 0.0)
        return np.ascontiguousarray(q_unit64, dtype=np.float32)

    def search_cpu(
        self,
        q1: np.ndarray,
        topk: int = 100,
        nprobe: int = 32,
        num_threads: int = 0,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        """Execute native C++17 AVX2+OpenMP Single-Table Bilinear ADC on CPU (apples-to-apples vs faiss-cpu)."""
        assert self.is_fitted, "Call fit() before search_cpu()"
        if not getattr(self, "has_snapshot", True):
            raise ValueError("Operator has no bound CompressedPQSnapshot; call bind_snapshot(snapshot) first")
        if int(topk) <= 0:
            raise ValueError(f"topk must be >= 1, got {topk}")
        if int(nprobe) <= 0:
            raise ValueError(f"nprobe must be >= 1, got {nprobe}")
        if self.r_rank > 0 or self.cfg.routing_mode != "native":
            scores, ids, tel = self.search(q1, topk=topk, nprobe=nprobe)
            tel["backend"] = f"fallback_{tel['backend']}"
            return scores, ids, tel
        t0 = time.perf_counter()
        q_unit = self._normalize_queries_f32(q1)

        scores, ids = run_cpu_single_table_search(
            q_unit,
            self._cpu_nu_native,
            self._cpu_h_cells,
            self._cpu_W_glob_rot,
            self._cpu_pq_cb,
            self._cpu_S_lut if self.cfg.use_norm_lut else None,
            self.cell_offsets,
            self._cpu_flat_ids,
            self._cpu_flat_codes,
            nprobe=int(min(nprobe, self.Kc)),
            topk=int(topk),
            norm_eps=float(self.cfg.norm_eps),
            S_lut_fp16=self._cpu_S_lut_fp16 if self.cfg.use_norm_lut else None,
            num_threads=int(num_threads),
        )
        sec = time.perf_counter() - t0
        nq = q_unit.shape[0]
        return scores, ids, {
            "total_query_seconds": sec,
            "us_per_query": (sec / max(nq, 1)) * 1e6,
            "qps": nq / max(sec, 1e-12),
            "backend": f"cpu_cxx_avx2_openmp_{self.cfg.norm_lut_dtype}",
        }

    def profile_cpu_breakdown(
        self,
        q1: np.ndarray,
        topk: int = 100,
        nprobe: int = 16,
        num_threads: int = 0,
    ) -> Dict[str, float]:
        """Measure fine-grained CPU microsecond breakdown across coarse routing, single-table build, and ADC+norm scan."""
        assert self.is_fitted and self.r_rank == 0 and self.cfg.routing_mode == "native"
        if not getattr(self, "has_snapshot", True):
            raise ValueError("Operator has no bound CompressedPQSnapshot; call bind_snapshot(snapshot) first")
        if int(topk) <= 0:
            raise ValueError(f"topk must be >= 1, got {topk}")
        if int(nprobe) <= 0:
            raise ValueError(f"nprobe must be >= 1, got {nprobe}")
        q_unit = self._normalize_queries_f32(q1)
        return profile_cpu_single_table_stages(
            q_unit,
            self._cpu_nu_native,
            self._cpu_h_cells,
            self._cpu_W_glob_rot,
            self._cpu_pq_cb,
            self._cpu_S_lut if self.cfg.use_norm_lut else None,
            self.cell_offsets,
            self._cpu_flat_ids,
            self._cpu_flat_codes,
            nprobe=int(min(nprobe, self.Kc)),
            topk=int(topk),
            norm_eps=float(self.cfg.norm_eps),
            S_lut_fp16=self._cpu_S_lut_fp16 if self.cfg.use_norm_lut else None,
            num_threads=int(num_threads),
        )

    @torch.no_grad()
    def search(
        self,
        q1: np.ndarray,
        topk: int = 100,
        nprobe: int = 32,
        query_batch_size: int = 256,
        max_flat_items_per_step: int = 1_200_000,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        """Zero-per-query-sync batched GPU CSR bilinear ADC search (single device-to-host copy per batch)."""
        assert self.is_fitted, "Call fit() before search()"
        if not getattr(self, "has_snapshot", True):
            raise ValueError("Operator has no bound CompressedPQSnapshot; call bind_snapshot(snapshot) first")
        if int(topk) <= 0:
            raise ValueError(f"topk must be >= 1, got {topk}")
        if int(nprobe) <= 0:
            raise ValueError(f"nprobe must be >= 1, got {nprobe}")
        q_raw = np.asarray(q1)
        if q_raw.ndim != 2 or q_raw.shape[0] <= 0 or q_raw.shape[1] != self.d1:
            raise ValueError(f"q1 must be a non-empty 2D array of shape (nq, {self.d1}), got {q_raw.shape}")
        if q_raw.dtype != np.float32 and not bool(np.all(np.isfinite(q_raw))):
            raise ValueError("Query matrix q1 must contain only finite values (no NaN or Inf)")
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        nq = q_raw.shape[0]
        nprobe_eff = min(int(nprobe), self.Kc)
        topk_eff = int(topk)

        if q_raw.dtype == np.float32:
            q_np = np.ascontiguousarray(q_raw, dtype=np.float32)
            q_t = torch.from_numpy(q_np).to(self.device)
            q_norms_t = torch.linalg.vector_norm(q_t, ord=2, dim=1, keepdim=True)
            if bool(torch.all((q_norms_t >= 1e-8) & (q_norms_t <= 1e15))):
                q_all_t = q_t / q_norms_t
            else:
                if not bool(torch.isfinite(q_t).all().item()):
                    raise ValueError("Query matrix q1 must contain only finite values (no NaN or Inf)")
                q64_t = q_t.to(torch.float64)
                row_max_t = torch.amax(torch.abs(q64_t), dim=1, keepdim=True)
                pos_t = row_max_t > 0.0
                q_scaled_t = torch.where(
                    pos_t,
                    q64_t / torch.where(pos_t, row_max_t, torch.ones_like(row_max_t)),
                    torch.zeros_like(q64_t),
                )
                n64_t = torch.linalg.vector_norm(q_scaled_t, ord=2, dim=1, keepdim=True)
                q_all_t = torch.where(
                    pos_t,
                    q_scaled_t / torch.where(n64_t > 0.0, n64_t, torch.ones_like(n64_t)),
                    torch.zeros_like(q64_t),
                ).to(torch.float32)
        else:
            q_unit_np = self._normalize_queries_f32(q_raw)
            q_all_t = torch.from_numpy(q_unit_np).to(self.device)
        all_scores_t = torch.full((nq, topk_eff), -1e9, device=self.device, dtype=torch.float32)
        all_ids_t = torch.full((nq, topk_eff), -1, device=self.device, dtype=torch.int64)

        m_offsets = (
            torch.arange(self.M_pq, device=self.device, dtype=torch.int32) * self.B_pq
        ).unsqueeze(0)  # (1, M) int32
        cb_T = self.pq_cb_t.permute(0, 2, 1)  # (M, d_sub, B_pq)

        avg_cell_len = max(float(self.flat_ids_t.numel()) / max(self.Kc, 1), 1.0)
        safe_qbs = max(1, min(query_batch_size, int(max_flat_items_per_step / max(nprobe_eff * avg_cell_len, 1.0))))

        lut_norm_cell = (
            self.S_lut_t.view(self.Kc, self.M_pq * self.B_pq)
            if self.S_lut_t is not None
            else None
        )

        for q_st in range(0, nq, safe_qbs):
            q_ed = min(q_st + safe_qbs, nq)
            B = q_ed - q_st
            q_b = q_all_t[q_st:q_ed]

            # Step 1: Coarse Voronoi routing
            if self.cfg.routing_mode == "native":
                coarse_sim = torch.matmul(q_b, self.nu_native_t.T)
            else:
                q_centered = q_b - self.mean_1_f32.unsqueeze(0)
                q_proj0 = torch.nn.functional.normalize(
                    torch.matmul(q_centered, self.W_glob_f32) + self.mean_0_f32.unsqueeze(0),
                    p=2,
                    dim=1,
                    eps=1e-8,
                )
                coarse_sim = torch.matmul(q_proj0, self.mu_legacy_t.T)
            top_cs, probe_cells = torch.topk(coarse_sim, k=nprobe_eff, dim=1)  # (B, nprobe)
            if (
                (nprobe_eff > 1 and bool((top_cs[:, :-1] == top_cs[:, 1:]).any().item()))
                or bool(((coarse_sim >= top_cs[:, -1:]).sum(dim=1) > nprobe_eff).any().item())
            ):
                probe_cells = torch.argsort(coarse_sim, dim=1, descending=True, stable=True)[:, :nprobe_eff]

            # Step 2: Build ADC numerator tables
            u_glob = torch.matmul(q_b, self.W_glob_rot_t)  # (B, d0)
            flat_probe = probe_cells.reshape(-1)           # (P,)
            P = flat_probe.numel()

            h_sel = self.h_cells_t[flat_probe].view(B, nprobe_eff, self.d1)
            base_dot_p = (q_b.unsqueeze(1) * h_sel).sum(dim=2).reshape(P)  # (P,)

            if self.r_rank == 0:
                u_m_q = u_glob.view(B, self.M_pq, 1, self.d_sub).permute(1, 0, 2, 3).squeeze(2)
                lut_res_q = torch.bmm(u_m_q, cb_T).permute(1, 0, 2).contiguous().view(B, self.M_pq * self.B_pq)
                lut_num_flat = None
            else:
                U_sel = self.U_cells_t[flat_probe].view(B, nprobe_eff, self.d1, self.r_rank)
                alpha = torch.einsum("bd,bndr->bnr", q_b, U_sel)
                u_eff = u_glob.unsqueeze(1) + torch.matmul(alpha, self.V_rot_shared_t.T)
                u_m = u_eff.reshape(P, self.M_pq, 1, self.d_sub).permute(1, 0, 2, 3).squeeze(2)
                lut_num = torch.bmm(u_m, cb_T).permute(1, 0, 2).contiguous()
                lut_num = lut_num + (base_dot_p.view(P, 1, 1) / float(self.M_pq))
                lut_num_flat = lut_num.view(P, self.M_pq * self.B_pq)
                lut_res_q = None

            # Step 3: Zero-padding CSR flat gather
            lengths_p = self.cell_lengths_t[flat_probe]
            starts_p = self.cell_offsets_t[flat_probe]
            total_p_items = int(lengths_p.sum().item())
            if total_p_items == 0:
                continue

            probe_idx_flat = torch.repeat_interleave(
                torch.arange(P, device=self.device, dtype=torch.int64), lengths_p
            )
            query_idx_flat = torch.div(probe_idx_flat, nprobe_eff, rounding_mode="floor")
            cell_idx_flat = flat_probe[probe_idx_flat]
            cum_len = torch.cumsum(lengths_p, dim=0) - lengths_p
            intra_ofs = torch.arange(total_p_items, device=self.device, dtype=torch.int64) - cum_len[probe_idx_flat]
            item_pos_flat = starts_p[probe_idx_flat] + intra_ofs

            scores_flat = torch.empty((total_p_items,), device=self.device, dtype=torch.float32)
            for t_st in range(0, total_p_items, max_flat_items_per_step):
                t_ed = min(t_st + max_flat_items_per_step, total_p_items)
                p_sub = probe_idx_flat[t_st:t_ed]
                q_sub = query_idx_flat[t_st:t_ed]
                c_sub = cell_idx_flat[t_st:t_ed]
                i_sub = item_pos_flat[t_st:t_ed]
                codes_sub = (self.flat_codes_t[i_sub].to(torch.int32) + m_offsets).to(torch.int64)
                if lut_res_q is not None:
                    num_s = base_dot_p[p_sub] + lut_res_q[q_sub.unsqueeze(1), codes_sub].sum(dim=1)
                else:
                    num_s = lut_num_flat[p_sub.unsqueeze(1), codes_sub].sum(dim=1)
                if lut_norm_cell is not None:
                    norm2_s = lut_norm_cell[c_sub.unsqueeze(1), codes_sub].float().sum(dim=1)
                    scores_flat[t_st:t_ed] = num_s * torch.rsqrt(
                        torch.clamp(norm2_s, min=self.cfg.norm_eps)
                    )
                else:
                    scores_flat[t_st:t_ed] = num_s

            ids_flat = self.flat_ids_t[item_pos_flat]

            # Vectorized GPU batch Top-K without per-query Python loop or host synchronization
            q_counts = torch.bincount(query_idx_flat, minlength=B)
            max_q_cand = int(q_counts.max().item())
            if max_q_cand > 0:
                q_starts = torch.cumsum(q_counts, dim=0) - q_counts
                col_idx_flat = (
                    torch.arange(total_p_items, device=self.device, dtype=torch.int64)
                    - q_starts[query_idx_flat]
                )
                cand_scores = torch.full(
                    (B, max_q_cand), -1e9, device=self.device, dtype=torch.float32
                )
                cand_ids = torch.full(
                    (B, max_q_cand), -1, device=self.device, dtype=torch.int64
                )
                cand_scores[query_idx_flat, col_idx_flat] = scores_flat
                cand_ids[query_idx_flat, col_idx_flat] = ids_flat

                k_eff = min(topk_eff, max_q_cand)
                top_s, top_p = torch.topk(cand_scores, k=k_eff, dim=1)
                cutoff_s = top_s[:, -1:]
                has_ties = (
                    (k_eff > 1 and bool((top_s[:, :-1] == top_s[:, 1:]).any().item()))
                    or bool(((cand_scores >= cutoff_s).sum(dim=1) > k_eff).any().item())
                )
                if not has_ties:
                    all_scores_t[q_st:q_ed, :k_eff] = top_s
                    all_ids_t[q_st:q_ed, :k_eff] = torch.gather(cand_ids, dim=1, index=top_p)
                else:
                    # Exact deterministic ascending-document-ID tie-breaking (matching C++ search_cpu)
                    invalid_mask = cand_ids < 0
                    id_sort_key = torch.where(
                        invalid_mask,
                        torch.full_like(cand_ids, torch.iinfo(torch.int64).max),
                        cand_ids,
                    )
                    score_sort_key = torch.where(
                        invalid_mask,
                        torch.full_like(cand_scores, -float("inf")),
                        cand_scores,
                    )
                    id_ord = torch.argsort(id_sort_key, dim=1, descending=False, stable=True)
                    scores_by_id = torch.gather(score_sort_key, dim=1, index=id_ord)
                    raw_scores_by_id = torch.gather(cand_scores, dim=1, index=id_ord)
                    ids_by_id = torch.gather(cand_ids, dim=1, index=id_ord)
                    sc_ord = torch.argsort(scores_by_id, dim=1, descending=True, stable=True)[:, :k_eff]
                    all_scores_t[q_st:q_ed, :k_eff] = torch.gather(raw_scores_by_id, dim=1, index=sc_ord)
                    all_ids_t[q_st:q_ed, :k_eff] = torch.gather(ids_by_id, dim=1, index=sc_ord)

        all_scores = all_scores_t.cpu().numpy()
        all_ids = all_ids_t.cpu().numpy()
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        total_sec = time.perf_counter() - t0
        telemetry = {
            "total_query_seconds": total_sec,
            "us_per_query": (total_sec / max(nq, 1)) * 1e6,
            "qps": nq / max(total_sec, 1e-12),
            "backend": f"{self.device.type}_torch_csr",
        }
        return all_scores, all_ids, telemetry


def _gaussian_tail_window_scale(n_shard: int, k_lo: int, k_hi: int) -> float:
    """Closed-form standard-normal order-statistic spread c_tail(N_s) \\approx E[Var_{k in [k_lo, k_hi]}(Z_{(N_s+1-k)})]^{1/2}.

    Converts the truncated Top-[k_lo, k_hi] local sample standard deviation sigma_tail^{(s)} into a
    dimensionally consistent estimator hat{sigma}_0^{(s)} = sigma_tail^{(s)} / c_tail(N_s) of the global
    background Gaussian standard deviation sigma_0^{(s)} (up to within-window order-statistic covariance; zero free parameters).
    """
    nd = NormalDist()
    n_eff = max(float(n_shard), float(k_hi) + 1.0)
    ks = np.arange(k_lo, k_hi + 1, dtype=np.float64)
    if ks.size <= 1:
        return 1.0
    qs = np.clip((ks - 0.5) / n_eff, 1e-9, 1.0 - 1e-9)
    zs = np.array([nd.inv_cdf(float(1.0 - q)) for q in qs], dtype=np.float64)
    pdfs = np.maximum(np.array([nd.pdf(float(z)) for z in zs], dtype=np.float64), 1e-12)
    var_between = float(np.var(zs))
    var_order = float(np.mean(qs * (1.0 - qs) / (n_eff * (pdfs ** 2))))
    return float(np.sqrt(max(var_between + var_order, 1e-6)))


def _gaussian_tail_window_mean(n_shard: int, k_lo: int, k_hi: int) -> float:
    """Closed-form standard-normal upper order-statistic window mean \\bar{z}_W(N_s) = (1/|W|) \\sum_{k=k_lo}^{k_hi} \\Phi^{-1}(1 - (k-0.5)/N_s)."""
    nd = NormalDist()
    n_eff = max(float(n_shard), float(k_hi) + 1.0)
    ks = np.arange(k_lo, k_hi + 1, dtype=np.float64)
    if ks.size == 0:
        return 0.0
    qs = np.clip((ks - 0.5) / n_eff, 1e-9, 1.0 - 1e-9)
    zs = np.array([nd.inv_cdf(float(1.0 - q)) for q in qs], dtype=np.float64)
    return float(np.mean(zs))


def compute_spearman_gumbel_fusion_weights(
    snap_old: Optional[CompressedPQSnapshot],
    carat_old: Optional[CARATPQTransport],
    snap_new: Optional[CompressedPQSnapshot],
    z0_cal: Optional[np.ndarray],
    z1_cal: np.ndarray,
    n_total_docs: int,
    tail_k_min: int = 11,
    tail_k_max: int = 100,
    cal_ids: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    r"""Derive 100% parameter-free closed-form multi-generation shard fusion weights from unlabeled D_cal.

    1. Spearman (1904) measurement-error cosine attenuation ratio:
       beta_snr^* = rho_new / rho_old, where rho_s = E_{z in D_cal}[cos(z^{(1)}, \tilde{g}^{(s)})].
    2. Cramer-Gumbel Gaussian extreme-value inverse Mill's-ratio slope at geometric reference rank \bar{k}:
       tau_ev^* = 1 / Phi^{-1}(1 - \bar{k} / N), \bar{k} = sqrt(tail_k_min * tail_k_max), in global \sigma_0 units.
    Supports both paired (z0_cal, z1_cal) arrays and z0_cal-free pure compressed-code mode via cal_ids.
    """
    if int(n_total_docs) < 1:
        raise ValueError(f"n_total_docs must be >= 1, got {n_total_docs}")
    if int(tail_k_min) < 1 or int(tail_k_max) <= int(tail_k_min):
        raise ValueError(
            f"Expected 1 <= tail_k_min < tail_k_max, got tail_k_min={tail_k_min}, tail_k_max={tail_k_max}"
        )

    z1_raw = np.asarray(z1_cal)
    if z1_raw.ndim != 2 or z1_raw.shape[0] < 1 or z1_raw.shape[1] < 1 or not bool(np.all(np.isfinite(z1_raw))):
        raise ValueError("z1_cal must be a non-empty finite 2D array (no NaN or Inf)")
    z1_f32 = np.asarray(z1_raw, dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        z1_norms = np.linalg.norm(z1_f32, axis=1, keepdims=True)
    if bool(np.all((z1_norms >= 1e-8) & (z1_norms <= 1e15))):
        z1_u = z1_f32 / z1_norms
    else:
        z1_64 = np.asarray(z1_raw, dtype=np.float64)
        row_max = np.max(np.abs(z1_64), axis=1, keepdims=True)
        if bool(np.all(row_max <= 0.0)):
            raise ValueError("z1_cal must contain non-zero target embeddings")
        pos = row_max > 0.0
        z1_sc = np.where(pos, z1_64 / np.where(pos, row_max, 1.0), 0.0)
        n64 = np.linalg.norm(z1_sc, axis=1, keepdims=True)
        z1_u = np.where(pos, z1_sc / np.where(n64 > 0.0, n64, 1.0), 0.0).astype(np.float32)

    if snap_old is not None and carat_old is not None:
        if z0_cal is not None:
            z0_raw = np.asarray(z0_cal)
            if z0_raw.ndim != 2 or not bool(np.all(np.isfinite(z0_raw))):
                raise ValueError("z0_cal must be a finite 2D array (no NaN or Inf)")
            if z0_raw.shape[0] != z1_u.shape[0] or z0_raw.shape[1] != snap_old.d0:
                raise ValueError(
                    f"z0_cal shape {z0_raw.shape} mismatch: expected ({z1_u.shape[0]}, {snap_old.d0})"
                )
            c_cal, _, z0_hat = snap_old.quantize_external_vectors(np.asarray(z0_raw, dtype=np.float32))
        elif cal_ids is not None:
            c_cal, _, z0_hat = snap_old.decode_by_ids(cal_ids)
        else:
            raise ValueError("Provide either z0_cal or cal_ids when snap_old and carat_old are specified")
        if z0_hat.shape[0] != z1_u.shape[0]:
            raise ValueError(
                f"Calibration sample count mismatch between legacy ({z0_hat.shape[0]}) and target ({z1_u.shape[0]})"
            )
        if getattr(carat_old, "is_fitted", False) and z1_u.shape[1] != carat_old.d1:
            raise ValueError(f"z1_cal dimension {z1_u.shape[1]} does not match carat_old.d1={carat_old.d1}")
        W_g = carat_old.W_glob_f32.detach().cpu().numpy()
        h_c = carat_old.h_cells_t.detach().cpu().numpy()
        g_lift = h_c[c_cal] + (z0_hat - snap_old.orig_centroids[c_cal]) @ W_g.T
        g_lift = g_lift / np.maximum(np.linalg.norm(g_lift, axis=1, keepdims=True), 1e-8)
        rho_old = float(np.clip(np.mean(np.sum(z1_u * g_lift, axis=1)), 1e-4, 1.0))
    else:
        rho_old = 1.0

    if snap_new is not None:
        if z1_u.shape[1] != snap_new.d0:
            raise ValueError(f"z1_cal dimension {z1_u.shape[1]} does not match snap_new.d0={snap_new.d0}")
        _, _, z1_hat = snap_new.quantize_external_vectors(z1_u)
        z1_hat = z1_hat / np.maximum(np.linalg.norm(z1_hat, axis=1, keepdims=True), 1e-8)
        rho_new = float(np.clip(np.mean(np.sum(z1_u * z1_hat, axis=1)), 1e-4, 1.0))
    else:
        rho_new = 1.0

    beta_snr_star = float(rho_new / rho_old)
    k_ref = float(np.sqrt(float(tail_k_min) * float(tail_k_max)))
    tail_prob = float(np.clip(k_ref / max(float(n_total_docs), k_ref * 2.0), 1e-9, 0.25))
    tau_ev_star = float(1.0 / NormalDist().inv_cdf(1.0 - tail_prob))

    return {
        "rho_old": rho_old,
        "rho_new": rho_new,
        "beta_snr_star": beta_snr_star,
        "gamma_snr_star": beta_snr_star,  # Backward-compatible alias
        "tau_ev_star": tau_ev_star,
    }


def fuse_hybrid_shard_scores(
    sc_old: np.ndarray,
    id_old: np.ndarray,
    n_old: int,
    sc_new: np.ndarray,
    id_new: np.ndarray,
    n_new: int,
    gamma_snr_star: Optional[float] = None,
    tau_ev_star: float = 0.0,
    topk: int = 100,
    tail_start_idx: int = 10,
    beta_snr_star: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Merge Top-K candidates from lifted legacy PQ shard and native R^{d1} shard in unified global sigma_0 units.

    Valid candidates are strictly masked via ``id >= 0`` in ``FP64`` so ``(-1e9, -1)`` sentinel padding slots
    returned by ``search()`` / ``search_cpu()`` when a cold-start streaming shard or sparse probe yields fewer
    than ``topk`` items never pollute tail statistics or enter the fused Top-K ahead of valid documents.
    When a non-asymptotic or transitional shard falls below Proposition 1's asymptotic extreme-value regime
    ``N_s >= 50 * k_max`` (with ``k_max = max(topk, tail_start_idx + 5)``) while its larger companion shard satisfies
    ``N_other > max(N_s, k_max)`` and ``m_{v,other} > tail_start_idx + 5``, global background parameters
    ``(hat{mu}_0, hat{sigma}_0)`` recovered from the companion shard's clean tail window under Stage 1+2 cone-aligned
    shared background assumptions ``mu_0^{(old)} \\approx mu_0^{(new)}`` and ``sigma_0^{(old)} \\approx sigma_0^{(new)}``
    are used for ``N_s <= 10 * k_max`` and blended smoothly via ``clip(ln(N_s / (10 * k_max)) / ln 5, 0, 1)`` onto
    Eq. (10) across ``10 * k_max < N_s < 50 * k_max``, eliminating both single-item self-centering cancellation at
    ``N_s = 1`` and near-threshold first-order Mill's-ratio tangent jumps near ``N_s ~ k_max`` while remaining
    identically equal to Eq. (10) for ``N_s >= 50 * k_max``.

    Returns ``(fused_scores, fused_ids)`` of shape ``(nq, min(topk, K_old + K_new))`` (identically ``(nq, topk)``
    whenever inputs come from ``search()`` or ``search_cpu()``, which pad sparse candidate lists to ``topk``).
    """
    if int(n_old) < 0 or int(n_new) < 0:
        raise ValueError(f"Shard document counts must be non-negative, got n_old={n_old}, n_new={n_new}")
    if int(topk) < 1:
        raise ValueError(f"topk must be >= 1, got {topk}")
    if int(tail_start_idx) < 0:
        raise ValueError(f"tail_start_idx must be >= 0, got {tail_start_idx}")
    beta_raw = beta_snr_star if beta_snr_star is not None else (gamma_snr_star if gamma_snr_star is not None else 1.0)
    beta_val = float(beta_raw)
    if not math.isfinite(beta_val) or beta_val <= 0.0:
        raise ValueError(f"beta_snr_star must be finite and > 0, got {beta_raw}")
    tau_val = float(tau_ev_star)
    if not math.isfinite(tau_val):
        raise ValueError(f"tau_ev_star must be finite, got {tau_ev_star}")

    sc_old_arr = np.asarray(sc_old)
    id_old_arr = np.asarray(id_old)
    sc_new_arr = np.asarray(sc_new)
    id_new_arr = np.asarray(id_new)
    if n_old > 0 and (sc_old_arr.ndim != 2 or sc_old_arr.shape != id_old_arr.shape):
        raise ValueError(
            f"When n_old > 0, sc_old and id_old must be matching 2D arrays; got {sc_old_arr.shape} vs {id_old_arr.shape}"
        )
    if n_new > 0 and (sc_new_arr.ndim != 2 or sc_new_arr.shape != id_new_arr.shape):
        raise ValueError(
            f"When n_new > 0, sc_new and id_new must be matching 2D arrays; got {sc_new_arr.shape} vs {id_new_arr.shape}"
        )
    if sc_old_arr.ndim != 2 and sc_new_arr.ndim != 2:
        raise ValueError("At least one of sc_old or sc_new must be a 2D array")

    n_total = max(n_old + n_new, 1)
    nq = sc_old_arr.shape[0] if sc_old_arr.ndim == 2 else sc_new_arr.shape[0]
    min_tail_valid = tail_start_idx + 5
    min_asym_shard = max(int(topk), int(min_tail_valid))
    asym_lo_shard = 10 * min_asym_shard
    asym_hi_shard = 50 * min_asym_shard
    log_asym_span = math.log(5.0)

    shift_old = float(tau_val * np.log(max(n_old / n_total, 1e-6))) if n_old > 0 else 0.0
    shift_new = float(tau_val * np.log(max(n_new / n_total, 1e-6))) if n_new > 0 else 0.0

    has_old = n_old > 0 and sc_old_arr.ndim == 2 and sc_old_arr.shape[1] > 0
    has_new = n_new > 0 and sc_new_arr.ndim == 2 and sc_new_arr.shape[1] > 0
    if has_old and has_new and sc_old_arr.shape[0] != sc_new_arr.shape[0]:
        raise ValueError(
            f"Query batch size mismatch between old ({sc_old_arr.shape[0]}) and new ({sc_new_arr.shape[0]}) shards"
        )
    sc_o64 = np.asarray(sc_old_arr, dtype=np.float64) if has_old else np.empty((nq, 0), dtype=np.float64)
    id_o64 = np.asarray(id_old_arr, dtype=np.int64) if has_old else np.empty((nq, 0), dtype=np.int64)
    sc_n64 = np.asarray(sc_new_arr, dtype=np.float64) if has_new else np.empty((nq, 0), dtype=np.float64)
    id_n64 = np.asarray(id_new_arr, dtype=np.int64) if has_new else np.empty((nq, 0), dtype=np.int64)

    if has_old:
        valid_o = id_o64 >= 0
        if bool(np.any(valid_o)) and not bool(np.all(np.isfinite(sc_o64[valid_o]))):
            raise ValueError("sc_old contains non-finite (NaN/Inf) scores on valid candidate slots (id >= 0)")
    if has_new:
        valid_n = id_n64 >= 0
        if bool(np.any(valid_n)) and not bool(np.all(np.isfinite(sc_n64[valid_n]))):
            raise ValueError("sc_new contains non-finite (NaN/Inf) scores on valid candidate slots (id >= 0)")

    def _vectorized_large_shard(
        sc64: np.ndarray, ids64: np.ndarray, n_shard: int, weight: float, prior_shift: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        m_col = sc64.shape[1]
        sc_desc = sc64 if (m_col <= 1 or bool(np.all(sc64[:, :-1] >= sc64[:, 1:]))) else -np.sort(-sc64, axis=1)
        tail = sc_desc[:, tail_start_idx:]
        k_lo = tail_start_idx + 1
        c_tail = _gaussian_tail_window_scale(n_shard, k_lo, m_col)
        mu = tail.mean(axis=1, keepdims=True)
        sigma0_hat = np.maximum(tail.std(axis=1, keepdims=True) / c_tail, 1e-5)
        return weight * (sc64 - mu) / sigma0_hat + prior_shift, ids64

    # Vectorized fast path when both shards are in Proposition 1's pure asymptotic regime (N_s >= 50 * k_max) with zero sentinels
    if (
        has_old
        and has_new
        and n_old >= asym_hi_shard
        and n_new >= asym_hi_shard
        and sc_o64.shape[1] > min_tail_valid
        and sc_n64.shape[1] > min_tail_valid
        and bool(np.all(id_o64 >= 0))
        and bool(np.all(id_n64 >= 0))
    ):
        z_old, id_old_clean = _vectorized_large_shard(sc_o64, id_o64, n_old, 1.0, shift_old)
        z_new, id_new_clean = _vectorized_large_shard(sc_n64, id_n64, n_new, beta_val, shift_new)
    else:
        z_old = np.full(sc_o64.shape, -np.inf, dtype=np.float64)
        z_new = np.full(sc_n64.shape, -np.inf, dtype=np.float64)
        id_old_clean = np.where(id_o64 >= 0, id_o64, -1) if has_old else id_o64
        id_new_clean = np.where(id_n64 >= 0, id_n64, -1) if has_new else id_n64
        c_cache: Dict[Tuple[int, int, int], Tuple[float, float]] = {}

        def _clean_tail_stats(v_sc: np.ndarray, n_shard: int) -> Tuple[float, float, float, float]:
            m_v = int(v_sc.size)
            v_desc = np.sort(v_sc)[::-1]
            tail = v_desc[tail_start_idx:]
            k_lo = tail_start_idx + 1
            key = (int(n_shard), k_lo, m_v)
            if key not in c_cache:
                c_cache[key] = (
                    _gaussian_tail_window_scale(n_shard, k_lo, m_v),
                    _gaussian_tail_window_mean(n_shard, k_lo, m_v),
                )
            c_val, z_bar = c_cache[key]
            mu_tail = float(np.mean(tail))
            sigma0_hat = max(float(np.std(tail)) / c_val, 1e-5)
            mu0_hat = mu_tail - sigma0_hat * z_bar
            return mu_tail, sigma0_hat, mu0_hat, z_bar

        for q_idx in range(nq):
            v_mask_o = id_o64[q_idx] >= 0 if has_old else np.zeros((0,), dtype=bool)
            v_mask_n = id_n64[q_idx] >= 0 if has_new else np.zeros((0,), dtype=bool)
            m_o = int(np.sum(v_mask_o))
            m_n = int(np.sum(v_mask_n))
            if m_o == 0 and m_n == 0:
                continue
            v_o = sc_o64[q_idx, v_mask_o] if m_o > 0 else np.empty((0,), dtype=np.float64)
            v_n = sc_n64[q_idx, v_mask_n] if m_n > 0 else np.empty((0,), dtype=np.float64)
            ok_o = (m_o > min_tail_valid) and (n_old > min_asym_shard)
            ok_n = (m_n > min_tail_valid) and (n_new > min_asym_shard)

            if ok_o and ok_n:
                mu_to, sig_o, mu0_o, zbar_o = _clean_tail_stats(v_o, n_old)
                mu_tn, sig_n, mu0_n, zbar_n = _clean_tail_stats(v_n, n_new)
                z_o_asym = 1.0 * (v_o - mu_to) / sig_o + shift_old
                z_n_asym = beta_val * (v_n - mu_tn) / sig_n + shift_new
                if n_new < asym_hi_shard and n_old > n_new:
                    w_n = float(np.clip(math.log(max(float(n_new), 1.0) / float(asym_lo_shard)) / log_asym_span, 0.0, 1.0))
                    z_n_comp = beta_val * (v_n - mu0_o) / sig_o + (-1.0 * zbar_o + shift_old)
                    z_old[q_idx, v_mask_o] = z_o_asym
                    z_new[q_idx, v_mask_n] = (1.0 - w_n) * z_n_comp + w_n * z_n_asym
                elif n_old < asym_hi_shard and n_new > n_old:
                    w_o = float(np.clip(math.log(max(float(n_old), 1.0) / float(asym_lo_shard)) / log_asym_span, 0.0, 1.0))
                    z_o_comp = 1.0 * (v_o - mu0_n) / sig_n + (-beta_val * zbar_n + shift_new)
                    z_old[q_idx, v_mask_o] = (1.0 - w_o) * z_o_comp + w_o * z_o_asym
                    z_new[q_idx, v_mask_n] = z_n_asym
                else:
                    z_old[q_idx, v_mask_o] = z_o_asym
                    z_new[q_idx, v_mask_n] = z_n_asym
            elif ok_o and not ok_n:
                mu_to, sig_o, mu0_o, zbar_o = _clean_tail_stats(v_o, n_old)
                z_old[q_idx, v_mask_o] = 1.0 * (v_o - mu_to) / sig_o + shift_old
                if m_n > 0:
                    # Zero-point background alignment under mu_0^{(old)} \approx mu_0^{(new)}:
                    # at v_n == mu0_o, z_new(mu0_o) equals z_old(mu0_o) = -1.0 * zbar_o + shift_old
                    ref_offset = -1.0 * zbar_o + shift_old
                    z_new[q_idx, v_mask_n] = beta_val * (v_n - mu0_o) / sig_o + ref_offset
            elif ok_n and not ok_o:
                mu_tn, sig_n, mu0_n, zbar_n = _clean_tail_stats(v_n, n_new)
                z_new[q_idx, v_mask_n] = beta_val * (v_n - mu_tn) / sig_n + shift_new
                if m_o > 0:
                    # Symmetric zero-point alignment when new shard is primary: z_old(mu0_n) == z_new(mu0_n)
                    ref_offset = -beta_val * zbar_n + shift_new
                    z_old[q_idx, v_mask_o] = 1.0 * (v_o - mu0_n) / sig_n + ref_offset
            else:
                pool = np.concatenate([v_o, v_n])
                if pool.size <= 1:
                    mu0_pool = 0.0
                    sig_pool = 0.05
                else:
                    bg_pool = np.sort(pool)[::-1][1:] if pool.size >= 3 else pool
                    mu0_pool = float(np.mean(bg_pool))
                    sig_pool = max(float(np.std(bg_pool)), 0.05)
                if m_o > 0:
                    z_old[q_idx, v_mask_o] = 1.0 * (v_o - mu0_pool) / sig_pool
                if m_n > 0:
                    z_new[q_idx, v_mask_n] = beta_val * (v_n - mu0_pool) / sig_pool

    merged_sc = np.concatenate([z_old, z_new], axis=1)
    merged_id = np.concatenate([id_old_clean, id_new_clean], axis=1)
    if merged_sc.shape[1] == 0:
        return np.empty((nq, 0), dtype=np.float32), np.empty((nq, 0), dtype=np.int64)

    invalid_merged = merged_id < 0
    if bool(np.any(invalid_merged)):
        merged_sc = np.where(invalid_merged, -np.inf, merged_sc)
        merged_id = np.where(invalid_merged, -1, merged_id)

    k_eff = min(topk, merged_sc.shape[1])
    # Deterministic tie-breaking: valid items strictly before sentinels, descending score, ascending document ID
    ord_m = np.lexsort((merged_id, -merged_sc), axis=1)[:, :k_eff]
    out_sc64 = np.take_along_axis(merged_sc, ord_m, axis=1)
    out_id = np.take_along_axis(merged_id, ord_m, axis=1)
    out_sc = np.where(out_id < 0, -1e9, out_sc64).astype(np.float32)
    return out_sc, out_id
