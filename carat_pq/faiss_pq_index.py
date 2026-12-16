"""FAISS IVF-PQ / IVF-OPQ compressed index builder (GPU-accelerated + disk-cached) and zero-raw-vector snapshot."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import List, Optional, Tuple, Union

import faiss
import numpy as np
import torch


def load_faiss_ivfpq_snapshot(
    index_or_path: Union[str, Path, faiss.Index],
) -> "CompressedPQSnapshot":
    """Load an existing FAISS IVF-PQ or IVF-OPQ index (from path or memory) into a zero-raw-vector snapshot."""
    t0 = time.perf_counter()
    if isinstance(index_or_path, (str, Path)):
        fp = Path(index_or_path)
        if not fp.exists():
            raise FileNotFoundError(f"FAISS index file not found: {fp}")
        index = faiss.read_index(str(fp))
    else:
        index = index_or_path

    dc = faiss.downcast_index(index)
    if isinstance(dc, faiss.IndexPreTransform):
        use_opq = True
        ivf = faiss.downcast_index(dc.index)
    else:
        use_opq = False
        ivf = dc

    if not isinstance(ivf, faiss.IndexIVFPQ):
        raise TypeError(
            f"Expected FAISS IndexIVFPQ or IndexPreTransform(..., IndexIVFPQ), got {type(dc).__name__}"
        )
    d0 = int(ivf.d)
    nlist = int(ivf.nlist)
    M = int(ivf.pq.M)
    nbits = int(ivf.pq.nbits)
    return _extract_snapshot_from_faiss_index(
        index=index,
        d0=d0,
        nlist=nlist,
        M=M,
        nbits=nbits,
        use_opq=use_opq,
        build_sec=time.perf_counter() - t0,
    )


def _extract_snapshot_from_faiss_index(
    index: faiss.Index,
    d0: int,
    nlist: int,
    M: int,
    nbits: int,
    use_opq: bool,
    build_sec: float,
) -> "CompressedPQSnapshot":
    if d0 <= 0 or M <= 0 or (d0 % M != 0):
        raise ValueError(f"Dimension d0={d0} must be positive and divisible by M={M}")
    if nbits != 8:
        raise ValueError(f"CARAT-PQ byte-aligned lookup kernels require 8-bit PQ codes (nbits=8), got nbits={nbits}")

    if use_opq:
        pre = faiss.downcast_index(index)
        if int(pre.chain.size()) != 1:
            raise ValueError(
                f"Expected single orthogonal OPQ pre-transform in IndexPreTransform, got chain length {pre.chain.size()}"
            )
        opq_mat = faiss.downcast_VectorTransform(pre.chain.at(0))
        if not isinstance(opq_mat, faiss.LinearTransform):
            raise TypeError(f"Expected FAISS LinearTransform/OPQMatrix, got {type(opq_mat).__name__}")
        if int(opq_mat.d_in) != d0 or int(opq_mat.d_out) != d0:
            raise ValueError(
                f"OPQ transform must be square ({d0}x{d0}), got ({opq_mat.d_in}x{opq_mat.d_out})"
            )
        if bool(getattr(opq_mat, "have_bias", False)) and int(opq_mat.b.size()) > 0:
            b_arr = faiss.vector_to_array(opq_mat.b)
            if float(np.max(np.abs(b_arr))) > 1e-7:
                raise ValueError("LinearTransform with non-zero shift bias is unsupported; expected pure orthogonal OPQ")
        R_opq = faiss.vector_to_array(opq_mat.A).reshape(d0, d0).astype(np.float32).copy()
        r64 = R_opq.astype(np.float64)
        orth_err = float(np.linalg.norm(r64 @ r64.T - np.eye(d0, dtype=np.float64)))
        if orth_err > 1e-2:
            raise ValueError(
                f"Pre-transform matrix R_opq must be orthogonal (||R R^T - I||_F = {orth_err:.4e} > 1e-2)"
            )
        ivf = faiss.downcast_index(pre.index)
    else:
        R_opq = np.eye(d0, dtype=np.float32)
        ivf = faiss.downcast_index(index)

    if not bool(ivf.by_residual):
        raise ValueError("CARAT-PQ requires residual-encoded FAISS IndexIVFPQ (ivf.by_residual == True)")

    cq = faiss.downcast_index(ivf.quantizer)
    if not (bool(index.is_trained) and bool(ivf.is_trained) and bool(cq.is_trained)):
        raise ValueError("CARAT-PQ requires a trained FAISS IndexIVFPQ snapshot (is_trained == True)")
    l2_metric = int(faiss.METRIC_L2)
    if int(index.metric_type) != l2_metric or int(ivf.metric_type) != l2_metric or int(cq.metric_type) != l2_metric:
        raise ValueError(
            "CARAT-PQ Euclidean Voronoi residual decomposition requires faiss.METRIC_L2 "
            f"({l2_metric}), got index.metric_type={index.metric_type}, "
            f"ivf.metric_type={ivf.metric_type}, quantizer.metric_type={cq.metric_type}"
        )

    rot_centroids = cq.reconstruct_n(0, nlist).astype(np.float32)
    orig_centroids = (rot_centroids @ R_opq).astype(np.float32)

    B_pq = 1 << nbits
    d_sub = d0 // M
    pq_codebooks = (
        faiss.vector_to_array(ivf.pq.centroids)
        .reshape(M, B_pq, d_sub)
        .astype(np.float32)
        .copy()
    )

    invlist_ids: List[np.ndarray] = []
    invlist_codes: List[np.ndarray] = []
    for c in range(nlist):
        lsz = ivf.invlists.list_size(c)
        if lsz == 0:
            invlist_ids.append(np.empty((0,), dtype=np.int64))
            invlist_codes.append(np.empty((0, M), dtype=np.uint8))
        else:
            ids = faiss.rev_swig_ptr(ivf.invlists.get_ids(c), lsz).astype(np.int64).copy()
            codes = (
                faiss.rev_swig_ptr(ivf.invlists.get_codes(c), lsz * M)
                .reshape(lsz, M)
                .astype(np.uint8)
                .copy()
            )
            invlist_ids.append(ids)
            invlist_codes.append(codes)

    return CompressedPQSnapshot(
        d0=d0,
        nlist=nlist,
        M=M,
        nbits=nbits,
        use_opq=use_opq,
        R_opq=R_opq,
        rot_centroids=rot_centroids,
        orig_centroids=orig_centroids,
        pq_codebooks=pq_codebooks,
        invlist_ids=invlist_ids,
        invlist_codes=invlist_codes,
        ntotal=int(index.ntotal),
        build_seconds=build_sec,
        faiss_index=index,
    )


@torch.no_grad()
def _gpu_kmeans_2d(x: torch.Tensor, k: int, niter: int, seed: int) -> torch.Tensor:
    """Fast GPU Lloyd k-means on (N, D) float32 tensor with empty-cluster reseeding."""
    n, d = x.shape
    gen = torch.Generator(device=x.device)
    gen.manual_seed(seed)
    perm = torch.randperm(n, generator=gen, device=x.device)
    if k <= n:
        centroids = x[perm[:k]].clone()
    else:
        rep = (k + n - 1) // n
        centroids = x[perm.repeat(rep)[:k]].clone()

    x_norm2 = x.pow(2).sum(dim=1, keepdim=True)  # (N, 1)
    chunk = 65536
    for _ in range(niter):
        c_norm2 = centroids.pow(2).sum(dim=1).unsqueeze(0)  # (1, K)
        assign_chunks = []
        for st in range(0, n, chunk):
            xb = x[st : st + chunk]
            dists = x_norm2[st : st + chunk] + c_norm2 - 2.0 * torch.matmul(xb, centroids.T)
            assign_chunks.append(dists.argmin(dim=1))
        assign = torch.cat(assign_chunks, dim=0)

        counts = torch.bincount(assign, minlength=k)
        sums = torch.zeros((k, d), device=x.device, dtype=torch.float32)
        sums.index_add_(0, assign, x)

        non_empty = counts > 0
        centroids[non_empty] = sums[non_empty] / counts[non_empty].unsqueeze(1).to(torch.float32)
        if not bool(non_empty.all()):
            empty_idx = torch.where(~non_empty)[0]
            rand_pts = torch.randint(0, n, (empty_idx.numel(),), generator=gen, device=x.device)
            centroids[empty_idx] = x[rand_pts] + 1e-4 * torch.randn(
                (empty_idx.numel(), d), generator=gen, device=x.device
            )
    return centroids


@torch.no_grad()
def _gpu_batched_subspace_kmeans(
    x_sub: torch.Tensor, k_pq: int, niter: int, seed: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Parallel M-subspace k-means on GPU: x_sub has shape (M, N, d_sub).

    Returns:
        codebooks: (M, k_pq, d_sub)
        codes: (M, N) int64
    """
    m_sub, n, d_sub = x_sub.shape
    gen = torch.Generator(device=x_sub.device)
    gen.manual_seed(seed)
    init_idx = torch.randperm(n, generator=gen, device=x_sub.device)[:k_pq]
    cb = x_sub[:, init_idx, :].clone()  # (M, B, d_sub)

    chunk = 32768
    codes = torch.empty((m_sub, n), device=x_sub.device, dtype=torch.int64)
    ones_src = torch.ones((m_sub, n), device=x_sub.device, dtype=torch.float32)

    for _ in range(niter):
        cb_norm2 = cb.pow(2).sum(dim=2).unsqueeze(1)  # (M, 1, B)
        cb_T = cb.transpose(1, 2)                     # (M, d_sub, B)
        for st in range(0, n, chunk):
            ed = min(st + chunk, n)
            xb = x_sub[:, st:ed, :]                   # (M, S, d_sub)
            # ||xb||^2 term cancels in argmin over B; only cb_norm2 - 2 * xb @ cb_T is required
            dists = cb_norm2 - 2.0 * torch.bmm(xb, cb_T)  # (M, S, B)
            codes[:, st:ed] = dists.argmin(dim=2)

        counts = torch.zeros((m_sub, k_pq), device=x_sub.device, dtype=torch.float32)
        counts.scatter_add_(1, codes, ones_src)
        sums = torch.zeros((m_sub, k_pq, d_sub), device=x_sub.device, dtype=torch.float32)
        sums.scatter_add_(1, codes.unsqueeze(2).expand(-1, -1, d_sub), x_sub)

        valid = counts > 0
        cb = torch.where(
            valid.unsqueeze(2),
            sums / torch.clamp(counts.unsqueeze(2), min=1.0),
            cb,
        )
        if not bool(valid.all()):
            # Reseed empty PQ centroids from random training points
            r_idx = torch.randint(0, n, (m_sub, k_pq), generator=gen, device=x_sub.device)
            repl = torch.gather(x_sub, 1, r_idx.unsqueeze(2).expand(-1, -1, d_sub))
            cb = torch.where(valid.unsqueeze(2), cb, repl)

    return cb, codes


@torch.no_grad()
def _build_faiss_ivfpq_gpu_pytorch(
    g0: np.ndarray,
    tr: np.ndarray,
    nlist: int,
    M: int,
    nbits: int,
    use_opq: bool,
    seed: int,
    device: str = "cuda",
) -> faiss.Index:
    """Train OPQ + Coarse IVF + M-Subspace PQ and quantize all N vectors on RTX 3090 in pure PyTorch."""
    dev = torch.device(device)
    n_gal, d0 = g0.shape
    B_pq = 1 << nbits
    d_sub = d0 // M

    x_tr = torch.from_numpy(tr).to(dev, dtype=torch.float32)
    n_tr = x_tr.shape[0]

    # 1. Parametric Eigenvalue-Balanced OPQ Init + Alternating Procrustes Refinement (Ge et al., TPAMI'14)
    if use_opq:
        xc = x_tr - x_tr.mean(dim=0, keepdim=True)
        cov = (xc.T @ xc) / float(max(n_tr, 1))
        eig_vals, eig_vecs = torch.linalg.eigh(cov.to(torch.float64))
        order = torch.argsort(eig_vals, descending=True)
        eig_vals_np = np.maximum(eig_vals[order].cpu().numpy(), 1e-9)
        eig_vecs_ord = eig_vecs[:, order].to(torch.float32)  # (d0, d0)

        buckets: List[List[int]] = [[] for _ in range(M)]
        log_prods = np.zeros(M, dtype=np.float64)
        for col_i in range(d0):
            avail = [m for m in range(M) if len(buckets[m]) < d_sub]
            best_m = min(avail, key=lambda m: log_prods[m])
            buckets[best_m].append(col_i)
            log_prods[best_m] += float(np.log(eig_vals_np[col_i]))
        perm_cols = [col_i for m in range(M) for col_i in buckets[m]]
        R_opq_t = eig_vecs_ord[:, perm_cols].T.contiguous()  # (d0, d0): x_rot = x @ R_opq_t.T

        # 10 alternating OPQ Procrustes iterations on GPU
        for it in range(10):
            x_rot = torch.matmul(x_tr, R_opq_t.T)  # (N_tr, d0)
            x_sub = x_rot.view(n_tr, M, d_sub).permute(1, 0, 2).contiguous()
            cb_tmp, codes_tmp = _gpu_batched_subspace_kmeans(x_sub, B_pq, niter=4, seed=seed + it)
            rec_sub = torch.gather(
                cb_tmp, 1, codes_tmp.unsqueeze(2).expand(-1, -1, d_sub)
            )  # (M, N_tr, d_sub)
            rec_rot = rec_sub.permute(1, 0, 2).contiguous().view(n_tr, d0)
            # Orthogonal Procrustes: min ||X R^T - Rec||_F => R = V U^T where X^T Rec = U S V^T
            cross = torch.matmul(x_tr.T, rec_rot).to(torch.float64)
            u_p, _, vt_p = torch.linalg.svd(cross, full_matrices=False)
            R_opq_t = torch.matmul(vt_p.T, u_p.T).to(torch.float32).contiguous()
    else:
        R_opq_t = torch.eye(d0, device=dev, dtype=torch.float32)

    # 2. Coarse IVF K-Means in rotated space
    x_tr_rot = torch.matmul(x_tr, R_opq_t.T)
    rot_centroids_t = _gpu_kmeans_2d(x_tr_rot, k=nlist, niter=22, seed=seed)  # (nlist, d0)

    # Assign training residuals and train final M-subspace PQ codebooks
    c_norm2 = rot_centroids_t.pow(2).sum(dim=1).unsqueeze(0)
    tr_assign_list = []
    for st in range(0, n_tr, 65536):
        xb = x_tr_rot[st : st + 65536]
        d_mat = xb.pow(2).sum(dim=1, keepdim=True) + c_norm2 - 2.0 * torch.matmul(xb, rot_centroids_t.T)
        tr_assign_list.append(d_mat.argmin(dim=1))
    tr_assign = torch.cat(tr_assign_list, dim=0)
    tr_res = (x_tr_rot - rot_centroids_t[tr_assign]).view(n_tr, M, d_sub).permute(1, 0, 2).contiguous()
    pq_cb_t, _ = _gpu_batched_subspace_kmeans(tr_res, B_pq, niter=25, seed=seed + 999)
    del x_tr, x_tr_rot, tr_res

    # 3. Quantize all N gallery vectors in streaming GPU chunks of 100,000 vectors
    all_cell_ids = np.empty((n_gal,), dtype=np.int32)
    all_codes = np.empty((n_gal, M), dtype=np.uint8)
    cb_norm2 = pq_cb_t.pow(2).sum(dim=2).unsqueeze(1)  # (M, 1, B)
    cb_T = pq_cb_t.transpose(1, 2)                     # (M, d_sub, B)

    enc_chunk = 100_000
    pq_sub_chunk = 25_000
    for st in range(0, n_gal, enc_chunk):
        ed = min(st + enc_chunk, n_gal)
        gb = torch.from_numpy(g0[st:ed]).to(dev, dtype=torch.float32)
        gb_rot = torch.matmul(gb, R_opq_t.T)
        # Coarse assignment
        dists_c = gb_rot.pow(2).sum(dim=1, keepdim=True) + c_norm2 - 2.0 * torch.matmul(gb_rot, rot_centroids_t.T)
        c_ids = dists_c.argmin(dim=1)
        res_b = gb_rot - rot_centroids_t[c_ids]  # (C_len, d0)

        c_len = ed - st
        codes_chunk = torch.empty((c_len, M), device=dev, dtype=torch.uint8)
        for pst in range(0, c_len, pq_sub_chunk):
            ped = min(pst + pq_sub_chunk, c_len)
            rb_sub = res_b[pst:ped].view(ped - pst, M, d_sub).permute(1, 0, 2)  # (M, S, d_sub)
            dpq = cb_norm2 - 2.0 * torch.bmm(rb_sub, cb_T)                       # (M, S, B)
            codes_chunk[pst:ped] = dpq.argmin(dim=2).to(torch.uint8).T

        all_cell_ids[st:ed] = c_ids.cpu().numpy().astype(np.int32)
        all_codes[st:ed] = codes_chunk.cpu().numpy()
        del gb, gb_rot, res_b, codes_chunk

    # 4. Populate a 100% standard native FAISS IndexPreTransform(OPQMatrix, IndexIVFPQ)
    R_opq_np = R_opq_t.cpu().numpy().astype(np.float32)
    rot_centroids_np = rot_centroids_t.cpu().numpy().astype(np.float32)
    pq_cb_np = pq_cb_t.cpu().numpy().astype(np.float32)

    cq = faiss.IndexFlatL2(d0)
    cq.add(np.ascontiguousarray(rot_centroids_np))
    ivfpq = faiss.IndexIVFPQ(cq, d0, nlist, M, nbits)
    ivfpq.by_residual = True
    faiss.copy_array_to_vector(np.ascontiguousarray(pq_cb_np).ravel(), ivfpq.pq.centroids)
    ivfpq.is_trained = True

    order_ids = np.argsort(all_cell_ids, kind="stable").astype(np.int64)
    sorted_cells = all_cell_ids[order_ids]
    sorted_codes = np.ascontiguousarray(all_codes[order_ids])
    uniq_cells, split_pts = np.unique(sorted_cells, return_index=True)
    for idx_u, cid in enumerate(uniq_cells):
        s_i = int(split_pts[idx_u])
        e_i = int(split_pts[idx_u + 1]) if idx_u + 1 < len(uniq_cells) else n_gal
        cnt = e_i - s_i
        ids_slice = np.ascontiguousarray(order_ids[s_i:e_i], dtype=np.int64)
        codes_slice = np.ascontiguousarray(sorted_codes[s_i:e_i], dtype=np.uint8)
        ivfpq.invlists.add_entries(int(cid), cnt, faiss.swig_ptr(ids_slice), faiss.swig_ptr(codes_slice))
    ivfpq.ntotal = n_gal

    if use_opq:
        opq = faiss.OPQMatrix(d0, M)
        faiss.copy_array_to_vector(np.ascontiguousarray(R_opq_np).ravel(), opq.A)
        opq.is_trained = True
        opq.is_orthonormal = True
        if hasattr(opq, "set_is_orthonormal"):
            opq.set_is_orthonormal()
        index: faiss.Index = faiss.IndexPreTransform(opq, ivfpq)
        index.is_trained = True
    else:
        index = ivfpq

    return index


@dataclass
class CompressedPQSnapshot:
    """Holds ONLY compressed PQ inverted lists, coarse centroids, and PQ codebooks."""

    d0: int
    nlist: int
    M: int
    nbits: int
    use_opq: bool
    R_opq: np.ndarray            # (d0, d0) float32; x_rot = x @ R_opq.T, x_orig = x_rot @ R_opq
    rot_centroids: np.ndarray    # (nlist, d0) float32; rotated coarse centroids \tilde{\mu}_c
    orig_centroids: np.ndarray   # (nlist, d0) float32; \mu_c = \tilde{\mu}_c @ R_opq
    pq_codebooks: np.ndarray     # (M, B_pq, d_sub) float32
    invlist_ids: List[np.ndarray]    # list of length nlist, each (n_c,) int64
    invlist_codes: List[np.ndarray]  # list of length nlist, each (n_c, M) uint8
    ntotal: int
    build_seconds: float
    faiss_index: faiss.Index

    @property
    def B_pq(self) -> int:
        return 1 << self.nbits

    @property
    def d_sub(self) -> int:
        return self.d0 // self.M

    @property
    def compressed_code_bytes(self) -> int:
        return int(self.ntotal * self.M)

    def quantize_external_vectors(
        self, z0: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Quantize external calibration vectors z0 using frozen codebooks without modifying index."""
        if self.nbits != 8:
            raise ValueError(f"Direct uint8 code extraction expects nbits == 8, got nbits={self.nbits}")
        z0 = np.ascontiguousarray(z0, dtype=np.float32)
        z_rot = z0 @ self.R_opq.T

        if isinstance(self.faiss_index, faiss.IndexPreTransform):
            ivf = faiss.downcast_index(self.faiss_index.index)
        else:
            ivf = faiss.downcast_index(self.faiss_index)
        cq = faiss.downcast_index(ivf.quantizer)

        _, cell_ids = cq.search(np.ascontiguousarray(z_rot), 1)
        cell_ids = cell_ids.reshape(-1)
        residuals = np.ascontiguousarray(z_rot - self.rot_centroids[cell_ids], dtype=np.float32)
        codes = ivf.pq.compute_codes(residuals)

        rec_rot = self.rot_centroids[cell_ids].copy()
        d_sub = self.d_sub
        for m in range(self.M):
            rec_rot[:, m * d_sub : (m + 1) * d_sub] += self.pq_codebooks[m, codes[:, m]]
        z0_hat = rec_rot @ self.R_opq
        return cell_ids, codes, z0_hat.astype(np.float32)

    def decode_by_ids(
        self, doc_ids: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Decode ``(cell_ids, codes, z0_hat)`` directly from stored inverted lists by indexed document IDs.

        Supports pure compressed-code calibration (``lambda_pq == 0``) on an indexed subset
        ``D_cal \\subset I_0`` without retaining the legacy encoder ``phi_0`` or raw ``z0_cal`` vectors,
        and avoids non-idempotent coarse re-quantization of already reconstructed vectors.
        """
        if self.nbits != 8:
            raise ValueError(f"Direct uint8 code decoding expects nbits == 8, got nbits={self.nbits}")
        req_ids = np.asarray(doc_ids, dtype=np.int64)
        if req_ids.ndim != 1 or req_ids.size < 1:
            raise ValueError(f"doc_ids must be a non-empty 1D integer array, got shape {req_ids.shape}")

        uniq_req, inv_idx = np.unique(req_ids, return_inverse=True)
        n_u = uniq_req.size
        found_u = np.zeros(n_u, dtype=bool)
        cells_u = np.empty(n_u, dtype=np.int64)
        codes_u = np.empty((n_u, self.M), dtype=np.uint8)

        for c in range(self.nlist):
            ids = self.invlist_ids[c]
            if ids.size == 0:
                continue
            pos = np.searchsorted(uniq_req, ids)
            in_bounds = pos < n_u
            if not bool(np.any(in_bounds)):
                continue
            cand_local = np.nonzero(in_bounds)[0]
            u_pos = pos[cand_local]
            matched = (ids[cand_local] == uniq_req[u_pos]) & (~found_u[u_pos])
            if not bool(np.any(matched)):
                continue
            hit_local = cand_local[matched]
            hit_u = u_pos[matched]
            # Handle duplicate document IDs inside the same inverted list deterministically (first occurrence)
            uniq_hit_u, first_idx = np.unique(hit_u, return_index=True)
            first_local = hit_local[first_idx]
            found_u[uniq_hit_u] = True
            cells_u[uniq_hit_u] = c
            codes_u[uniq_hit_u] = self.invlist_codes[c][first_local]

        if not bool(np.all(found_u)):
            missing = uniq_req[~found_u][:8].tolist()
            raise ValueError(f"Requested calibration doc_ids not found in snapshot inverted lists: {missing}")

        cell_ids = cells_u[inv_idx]
        codes = codes_u[inv_idx]
        rec_rot = self.rot_centroids[cell_ids].copy()
        d_sub = self.d_sub
        for m in range(self.M):
            rec_rot[:, m * d_sub : (m + 1) * d_sub] += self.pq_codebooks[m, codes[:, m]]
        z0_hat = (rec_rot @ self.R_opq).astype(np.float32)
        return cell_ids, codes, z0_hat

    def reconstruct_all_from_codes(self) -> np.ndarray:
        """Decompress all N items from compressed uint8 PQ codes (used ONLY by DMR baseline)."""
        out_rot = np.empty((self.ntotal, self.d0), dtype=np.float32)
        d_sub = self.d_sub
        for c in range(self.nlist):
            ids = self.invlist_ids[c]
            if ids.size == 0:
                continue
            codes = self.invlist_codes[c]
            block = np.broadcast_to(self.rot_centroids[c], (ids.size, self.d0)).copy()
            for m in range(self.M):
                block[:, m * d_sub : (m + 1) * d_sub] += self.pq_codebooks[m, codes[:, m]]
            out_rot[ids] = block
        return (out_rot @ self.R_opq).astype(np.float32)

    def set_faiss_precomputed_table(
        self, enabled: bool = True, max_bytes: int = 512 * 1024 * 1024
    ) -> None:
        """Explicitly enable (use_precomputed_table=1) or disable (use_precomputed_table=-1) FAISS L2 precomputed tables."""
        if isinstance(self.faiss_index, faiss.IndexPreTransform):
            ivf = faiss.downcast_index(self.faiss_index.index)
        else:
            ivf = faiss.downcast_index(self.faiss_index)
        if enabled:
            req_bytes = max(int(self.nlist * self.M * self.B_pq * 4), int(max_bytes))
            if hasattr(faiss, "cvar") and hasattr(faiss.cvar, "precomputed_table_max_bytes"):
                faiss.cvar.precomputed_table_max_bytes = max(int(faiss.cvar.precomputed_table_max_bytes), req_bytes)
            if hasattr(ivf, "precomputed_table_max_bytes"):
                ivf.precomputed_table_max_bytes = req_bytes
            ivf.use_precomputed_table = 1
            ivf.precompute_table()
        else:
            ivf.use_precomputed_table = -1
            ivf.precomputed_table.clear()

    def enable_faiss_precomputed_table(self, max_bytes: int = 512 * 1024 * 1024) -> None:
        """Force-enable FAISS IndexIVFPQ precomputed L2 table (e.g. 256 MiB at Kc=4096, M=64) for equal-RAM QPS comparisons."""
        self.set_faiss_precomputed_table(enabled=True, max_bytes=max_bytes)

    def search_legacy_faiss(
        self, q0: np.ndarray, topk: int = 100, nprobe: int = 32
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run native FAISS C++ CPU IVF-PQ / OPQ search in legacy space R^{d0}."""
        q0 = np.ascontiguousarray(q0, dtype=np.float32)
        if isinstance(self.faiss_index, faiss.IndexPreTransform):
            ivf = faiss.downcast_index(self.faiss_index.index)
        else:
            ivf = faiss.downcast_index(self.faiss_index)
        ivf.nprobe = int(min(nprobe, self.nlist))
        dists, indices = self.faiss_index.search(q0, topk)
        return -dists, indices


def build_faiss_ivfpq_snapshot(
    gallery_vecs: np.ndarray,
    nlist: int = 256,
    M: int = 64,
    nbits: int = 8,
    use_opq: bool = True,
    train_vecs: Optional[np.ndarray] = None,
    seed: int = 42,
    backend: str = "auto",
    cache_path: Optional[str | Path] = None,
) -> CompressedPQSnapshot:
    """Build (on GPU PyTorch or CPU FAISS) or load from disk cache a genuine FAISS IndexIVFPQ snapshot."""
    g0 = np.ascontiguousarray(gallery_vecs, dtype=np.float32)
    if g0.ndim != 2 or g0.shape[0] <= 0 or not bool(np.all(np.isfinite(g0))):
        raise ValueError(f"gallery_vecs must be a non-empty finite 2D array, got shape {g0.shape}")
    n_gal, d0 = g0.shape
    if nlist <= 0:
        raise ValueError(f"nlist must be >= 1, got nlist={nlist}")
    if d0 <= 0 or M <= 0 or (d0 % M != 0):
        raise ValueError(f"Dimension d0={d0} must be positive and divisible by M={M}")
    if nbits != 8:
        raise ValueError(f"Production byte-aligned PQ requires nbits=8, got nbits={nbits}")
    if backend not in ("auto", "gpu", "cpu"):
        raise ValueError(f"Unsupported backend={backend!r}; expected 'auto', 'gpu', or 'cpu'")

    if cache_path is not None:
        cp = Path(cache_path)
        if cp.exists():
            t_load = time.perf_counter()
            idx_cached = faiss.read_index(str(cp))
            if int(idx_cached.ntotal) == n_gal:
                return _extract_snapshot_from_faiss_index(
                    idx_cached, d0, nlist, M, nbits, use_opq, time.perf_counter() - t_load
                )

    t0 = time.perf_counter()
    tr = np.ascontiguousarray(train_vecs if train_vecs is not None else g0, dtype=np.float32)
    if tr.ndim != 2 or tr.shape[1] != d0 or not bool(np.all(np.isfinite(tr))):
        raise ValueError(f"train_vecs must be a finite 2D array with d0={d0} columns, got shape {tr.shape}")
    min_tr_required = max(int(nlist), 1 << int(nbits))
    if tr.shape[0] < min_tr_required:
        raise ValueError(
            f"Training set size N_train={tr.shape[0]} is smaller than required codebook cardinality "
            f"max(nlist={nlist}, 2^nbits={1 << nbits})={min_tr_required}"
        )
    max_tr = max(45000, nlist * 40)
    if tr.shape[0] > max_tr:
        rng_tr = np.random.default_rng(seed)
        tr = np.ascontiguousarray(tr[rng_tr.choice(tr.shape[0], size=max_tr, replace=False)], dtype=np.float32)

    use_gpu = (backend == "gpu") or (backend == "auto" and torch.cuda.is_available())
    if use_gpu:
        index = _build_faiss_ivfpq_gpu_pytorch(
            g0, tr, nlist=nlist, M=M, nbits=nbits, use_opq=use_opq, seed=seed, device="cuda"
        )
    else:
        quantizer = faiss.IndexFlatL2(d0)
        ivfpq = faiss.IndexIVFPQ(quantizer, d0, nlist, M, nbits)
        ivfpq.by_residual = True
        ivfpq.cp.seed = seed
        ivfpq.pq.cp.seed = seed
        if use_opq:
            opq = faiss.OPQMatrix(d0, M)
            if hasattr(opq, "cp"):
                opq.cp.seed = seed
            index = faiss.IndexPreTransform(opq, ivfpq)
        else:
            index = ivfpq
        index.train(tr)
        index.add(g0)

    build_sec = time.perf_counter() - t0
    if cache_path is not None:
        cp = Path(cache_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(cp))

    return _extract_snapshot_from_faiss_index(index, d0, nlist, M, nbits, use_opq, build_sec)
