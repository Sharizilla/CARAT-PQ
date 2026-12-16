"""Auto-compiling ctypes wrapper for CARAT-PQ C++17 AVX2/FMA/F16C + OpenMP CPU ADC kernel."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import platform
import shutil
import subprocess
import time
from typing import Dict, Optional

import numpy as np

_SRC_PATH = Path(__file__).resolve().parent / "_carat_cpu_adc.cpp"
_SO_NAME = f"libcarat_cpu_adc_{platform.machine().lower()}.so"
_CACHE_SO_DIR = Path(os.environ.get("CARAT_SO_CACHE_DIR", str(Path.home() / ".cache" / "carat_pq")))
_LIB_HANDLE: Optional[ctypes.CDLL] = None
_ACTIVE_SO_PATH: Optional[Path] = None


def get_cpu_adc_lib() -> ctypes.CDLL:
    global _LIB_HANDLE, _ACTIVE_SO_PATH
    if (
        _LIB_HANDLE is not None
        and _ACTIVE_SO_PATH is not None
        and _ACTIVE_SO_PATH.exists()
        and not (_SRC_PATH.stat().st_mtime > _ACTIVE_SO_PATH.stat().st_mtime)
    ):
        return _LIB_HANDLE

    _CACHE_SO_DIR.mkdir(parents=True, exist_ok=True)
    so_path = _CACHE_SO_DIR / _SO_NAME
    need_build = (not so_path.exists()) or (_SRC_PATH.stat().st_mtime > so_path.stat().st_mtime)
    if need_build:
        cxx = os.environ.get("CXX") or shutil.which("g++") or "/usr/bin/g++"
        arch = platform.machine().lower()
        isa_flags = ["-mavx2", "-mfma", "-mf16c"] if arch in ("x86_64", "amd64") else []
        cmd = [
            cxx,
            "-O3",
            *isa_flags,
            "-fopenmp",
            "-shared",
            "-fPIC",
            "-std=c++17",
            str(_SRC_PATH),
            "-o",
            str(so_path),
        ]
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError:
            # Graceful fallback for older x86_64 CPUs lacking AVX2/F16C
            cmd_fallback = [cxx, "-O3", "-fopenmp", "-shared", "-fPIC", "-std=c++17", str(_SRC_PATH), "-o", str(so_path)]
            subprocess.run(cmd_fallback, check=True)

    lib = ctypes.CDLL(str(so_path))
    f32_p = ctypes.POINTER(ctypes.c_float)
    u16_p = ctypes.POINTER(ctypes.c_uint16)
    i64_p = ctypes.POINTER(ctypes.c_int64)
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    f64_p = ctypes.POINTER(ctypes.c_double)

    common_head = [f32_p, f32_p, f32_p, f32_p, f32_p]
    common_tail = [
        i64_p, i64_p, u8_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int,
        f32_p, i64_p,
    ]
    lib.carat_cpu_search_single_table.argtypes = common_head + [f32_p] + common_tail
    lib.carat_cpu_search_single_table.restype = None

    lib.carat_cpu_search_single_table_fp16.argtypes = common_head + [u16_p] + common_tail
    lib.carat_cpu_search_single_table_fp16.restype = None

    lib.carat_cpu_profile_single_table.argtypes = common_head + [f32_p] + common_tail + [f64_p]
    lib.carat_cpu_profile_single_table.restype = None

    lib.carat_cpu_profile_single_table_fp16.argtypes = common_head + [u16_p] + common_tail + [f64_p]
    lib.carat_cpu_profile_single_table_fp16.restype = None

    _ACTIVE_SO_PATH = so_path
    _LIB_HANDLE = lib
    return lib


def _validate_and_align_inputs(
    q1: np.ndarray,
    nu_native: np.ndarray,
    h_cells: np.ndarray,
    W_glob_rot: np.ndarray,
    pq_cb: np.ndarray,
    cell_offsets: np.ndarray,
    flat_ids: np.ndarray,
    flat_codes: np.ndarray,
    topk: int,
):
    if topk <= 0:
        raise ValueError(f"topk must be >= 1, got {topk}")
    q_c = np.ascontiguousarray(q1, dtype=np.float32)
    nu_c = np.ascontiguousarray(nu_native, dtype=np.float32)
    hc_c = np.ascontiguousarray(h_cells, dtype=np.float32)
    w_c = np.ascontiguousarray(W_glob_rot, dtype=np.float32)
    cb_c = np.ascontiguousarray(pq_cb, dtype=np.float32)
    ofs_c = np.ascontiguousarray(cell_offsets, dtype=np.int64)
    ids_c = np.ascontiguousarray(flat_ids, dtype=np.int64)
    codes_c = np.ascontiguousarray(flat_codes, dtype=np.uint8)

    if q_c.ndim != 2 or q_c.shape[0] <= 0:
        raise ValueError(f"q1 must be non-empty 2D array, got {q_c.shape}")
    nq, d1 = q_c.shape
    Kc = nu_c.shape[0]
    d0 = w_c.shape[1]
    M = cb_c.shape[0]
    if d0 <= 0 or M <= 0 or (d0 % M != 0):
        raise ValueError(f"d0={d0} must be positive and divisible by M={M}")
    if nu_c.shape != (Kc, d1) or hc_c.shape != (Kc, d1) or w_c.shape != (d1, d0):
        raise ValueError("Operator shape mismatch among nu_native, h_cells, and W_glob_rot")
    if cb_c.shape != (M, 256, d0 // M) or ofs_c.shape != (Kc + 1,):
        raise ValueError("Codebook or CSR cell_offsets shape mismatch")
    if int(ofs_c[0]) != 0 or bool(np.any(ofs_c[1:] < ofs_c[:-1])) or int(ofs_c[-1]) > ids_c.shape[0]:
        raise ValueError(
            "Invalid CSR cell_offsets: must start at 0, be monotonically non-decreasing, and end <= len(flat_ids)"
        )
    if codes_c.shape != (ids_c.shape[0], M):
        raise ValueError("flat_codes and flat_ids cardinality mismatch")
    return q_c, nu_c, hc_c, w_c, cb_c, ofs_c, ids_c, codes_c, nq, d0, d1, Kc, M


def run_cpu_single_table_search(
    q1: np.ndarray,
    nu_native: np.ndarray,
    h_cells: np.ndarray,
    W_glob_rot: np.ndarray,
    pq_cb: np.ndarray,
    S_lut: Optional[np.ndarray],
    cell_offsets: np.ndarray,
    flat_ids: np.ndarray,
    flat_codes: np.ndarray,
    nprobe: int,
    topk: int,
    norm_eps: float = 1e-6,
    S_lut_fp16: Optional[np.ndarray] = None,
    num_threads: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    if int(nprobe) <= 0:
        raise ValueError(f"nprobe must be >= 1, got {nprobe}")
    lib = get_cpu_adc_lib()
    q_c, nu_c, hc_c, w_c, cb_c, ofs_c, ids_c, codes_c, nq, d0, d1, Kc, M = _validate_and_align_inputs(
        q1, nu_native, h_cells, W_glob_rot, pq_cb, cell_offsets, flat_ids, flat_codes, topk
    )

    out_scores = np.empty((nq, topk), dtype=np.float32)
    out_ids = np.empty((nq, topk), dtype=np.int64)

    f32_p = ctypes.POINTER(ctypes.c_float)
    u16_p = ctypes.POINTER(ctypes.c_uint16)
    i64_p = ctypes.POINTER(ctypes.c_int64)
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    n_thr = int(num_threads) if num_threads > 0 else int(os.environ.get("CARAT_OMP_THREADS", "0") or "0")

    if S_lut_fp16 is not None:
        if tuple(np.shape(S_lut_fp16)) != (Kc, M, 256):
            raise ValueError(f"S_lut_fp16 shape mismatch: expected {(Kc, M, 256)}, got {np.shape(S_lut_fp16)}")
        s16_c = np.ascontiguousarray(S_lut_fp16, dtype=np.uint16)
        s16_ptr = s16_c.ctypes.data_as(u16_p)
        lib.carat_cpu_search_single_table_fp16(
            q_c.ctypes.data_as(f32_p),
            nu_c.ctypes.data_as(f32_p),
            hc_c.ctypes.data_as(f32_p),
            w_c.ctypes.data_as(f32_p),
            cb_c.ctypes.data_as(f32_p),
            s16_ptr,
            ofs_c.ctypes.data_as(i64_p),
            ids_c.ctypes.data_as(i64_p),
            codes_c.ctypes.data_as(u8_p),
            int(nq), int(d0), int(d1), int(Kc), int(M), int(nprobe), int(topk), float(norm_eps), int(n_thr),
            out_scores.ctypes.data_as(f32_p),
            out_ids.ctypes.data_as(i64_p),
        )
    else:
        if S_lut is not None and tuple(np.shape(S_lut)) != (Kc, M, 256):
            raise ValueError(f"S_lut shape mismatch: expected {(Kc, M, 256)}, got {np.shape(S_lut)}")
        s32_c = np.ascontiguousarray(S_lut, dtype=np.float32) if S_lut is not None else None
        s_ptr = s32_c.ctypes.data_as(f32_p) if s32_c is not None else ctypes.cast(0, f32_p)
        lib.carat_cpu_search_single_table(
            q_c.ctypes.data_as(f32_p),
            nu_c.ctypes.data_as(f32_p),
            hc_c.ctypes.data_as(f32_p),
            w_c.ctypes.data_as(f32_p),
            cb_c.ctypes.data_as(f32_p),
            s_ptr,
            ofs_c.ctypes.data_as(i64_p),
            ids_c.ctypes.data_as(i64_p),
            codes_c.ctypes.data_as(u8_p),
            int(nq), int(d0), int(d1), int(Kc), int(M), int(nprobe), int(topk), float(norm_eps), int(n_thr),
            out_scores.ctypes.data_as(f32_p),
            out_ids.ctypes.data_as(i64_p),
        )
    return out_scores, out_ids


def profile_cpu_single_table_stages(
    q1: np.ndarray,
    nu_native: np.ndarray,
    h_cells: np.ndarray,
    W_glob_rot: np.ndarray,
    pq_cb: np.ndarray,
    S_lut: Optional[np.ndarray],
    cell_offsets: np.ndarray,
    flat_ids: np.ndarray,
    flat_codes: np.ndarray,
    nprobe: int,
    topk: int,
    norm_eps: float = 1e-6,
    S_lut_fp16: Optional[np.ndarray] = None,
    num_threads: int = 0,
) -> Dict[str, float]:
    """Return wall-clock-normalized microsecond breakdown across routing, single-table build, and ADC+norm scan."""
    if int(nprobe) <= 0:
        raise ValueError(f"nprobe must be >= 1, got {nprobe}")
    lib = get_cpu_adc_lib()
    q_c, nu_c, hc_c, w_c, cb_c, ofs_c, ids_c, codes_c, nq, d0, d1, Kc, M = _validate_and_align_inputs(
        q1, nu_native, h_cells, W_glob_rot, pq_cb, cell_offsets, flat_ids, flat_codes, topk
    )

    out_scores = np.empty((nq, topk), dtype=np.float32)
    out_ids = np.empty((nq, topk), dtype=np.int64)
    stage_accum = np.zeros((3,), dtype=np.float64)

    f32_p = ctypes.POINTER(ctypes.c_float)
    u16_p = ctypes.POINTER(ctypes.c_uint16)
    i64_p = ctypes.POINTER(ctypes.c_int64)
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    f64_p = ctypes.POINTER(ctypes.c_double)
    n_thr = int(num_threads) if num_threads > 0 else int(os.environ.get("CARAT_OMP_THREADS", "0") or "0")

    t0 = time.perf_counter()
    if S_lut_fp16 is not None:
        if tuple(np.shape(S_lut_fp16)) != (Kc, M, 256):
            raise ValueError(f"S_lut_fp16 shape mismatch: expected {(Kc, M, 256)}, got {np.shape(S_lut_fp16)}")
        s16_c = np.ascontiguousarray(S_lut_fp16, dtype=np.uint16)
        lib.carat_cpu_profile_single_table_fp16(
            q_c.ctypes.data_as(f32_p),
            nu_c.ctypes.data_as(f32_p),
            hc_c.ctypes.data_as(f32_p),
            w_c.ctypes.data_as(f32_p),
            cb_c.ctypes.data_as(f32_p),
            s16_c.ctypes.data_as(u16_p),
            ofs_c.ctypes.data_as(i64_p),
            ids_c.ctypes.data_as(i64_p),
            codes_c.ctypes.data_as(u8_p),
            int(nq), int(d0), int(d1), int(Kc), int(M), int(nprobe), int(topk), float(norm_eps), int(n_thr),
            out_scores.ctypes.data_as(f32_p),
            out_ids.ctypes.data_as(i64_p),
            stage_accum.ctypes.data_as(f64_p),
        )
    else:
        if S_lut is not None and tuple(np.shape(S_lut)) != (Kc, M, 256):
            raise ValueError(f"S_lut shape mismatch: expected {(Kc, M, 256)}, got {np.shape(S_lut)}")
        s32_c = np.ascontiguousarray(S_lut, dtype=np.float32) if S_lut is not None else None
        s_ptr = s32_c.ctypes.data_as(f32_p) if s32_c is not None else ctypes.cast(0, f32_p)
        lib.carat_cpu_profile_single_table(
            q_c.ctypes.data_as(f32_p),
            nu_c.ctypes.data_as(f32_p),
            hc_c.ctypes.data_as(f32_p),
            w_c.ctypes.data_as(f32_p),
            cb_c.ctypes.data_as(f32_p),
            s_ptr,
            ofs_c.ctypes.data_as(i64_p),
            ids_c.ctypes.data_as(i64_p),
            codes_c.ctypes.data_as(u8_p),
            int(nq), int(d0), int(d1), int(Kc), int(M), int(nprobe), int(topk), float(norm_eps), int(n_thr),
            out_scores.ctypes.data_as(f32_p),
            out_ids.ctypes.data_as(i64_p),
            stage_accum.ctypes.data_as(f64_p),
        )
    wall_s = time.perf_counter() - t0
    total_us = (wall_s / max(nq, 1)) * 1e6
    cpu_sum = max(float(np.sum(stage_accum)), 1e-12)
    shares = stage_accum / cpu_sum
    return {
        "total_us_per_query": float(total_us),
        "route_us_per_query": float(total_us * shares[0]),
        "table_us_per_query": float(total_us * shares[1]),
        "scan_us_per_query": float(total_us * shares[2]),
        "route_pct": float(shares[0] * 100.0),
        "table_pct": float(shares[1] * 100.0),
        "scan_pct": float(shares[2] * 100.0),
    }
