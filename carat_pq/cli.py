"""Command-line interface for CARAT-PQ zero-reindex cross-model vector database upgrades."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import sys
import time
from typing import List, Optional

import numpy as np
import torch

from . import (
    CARATPQConfig,
    CARATPQTransport,
    __version__,
    build_faiss_ivfpq_snapshot,
    evaluate_retrieval,
    load_faiss_ivfpq_snapshot,
)
from .cpu_adc_kernel import get_cpu_adc_lib


def _cmd_info(_args: argparse.Namespace) -> int:
    lib = get_cpu_adc_lib()
    info = {
        "package": "carat-pq",
        "version": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cpu_openmp_kernel_loaded": bool(lib is not None),
    }
    print(json.dumps(info, indent=2))
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    if args.cal_old is None and args.cal_ids is None:
        raise ValueError("calibrate requires either --cal-old (legacy embeddings) or --cal-ids (indexed document IDs)")
    snap = load_faiss_ivfpq_snapshot(args.faiss_index)
    z1_cal = np.load(args.cal_new).astype(np.float32)
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    base_cfg = CARATPQConfig.from_yaml(args.config)
    dtype_val = (base_cfg.norm_lut_dtype if args.config is not None else "fp16") if args.dtype is None else args.dtype

    if args.cal_old is None:
        lpq = 0.0 if args.lambda_pq is None else float(args.lambda_pq)
        cal_ids = np.load(args.cal_ids).astype(np.int64)
        cfg = CARATPQConfig.from_yaml(args.config, norm_lut_dtype=dtype_val, lambda_pq=lpq)
        tr = CARATPQTransport(cfg, device=device).fit(snap, None, z1_cal, cal_ids=cal_ids)
    else:
        lpq = base_cfg.lambda_pq if args.lambda_pq is None else float(args.lambda_pq)
        z0_cal = np.load(args.cal_old).astype(np.float32)
        cfg = CARATPQConfig.from_yaml(args.config, norm_lut_dtype=dtype_val, lambda_pq=lpq)
        tr = CARATPQTransport(cfg, device=device).fit(snap, z0_cal, z1_cal)
    out_path = Path(args.out)
    tr.save_safetensors(out_path)
    summary = {
        "status": "ok",
        "operator_path": str(out_path),
        "d0": int(tr.d0),
        "d1": int(tr.d1),
        "nlist": int(tr.Kc),
        "M_pq": int(tr.M_pq),
        "lambda_pq": lpq,
        "calibration_mode": "compressed_codes_only" if args.cal_old is None else "paired_embeddings",
        "norm_lut_dtype": dtype_val,
        "fit_seconds": round(float(tr.fit_stats["fit_seconds"]), 4),
        "metadata_mb_active": round(float(tr.fit_stats["metadata_mb_active"]), 3),
        "index_bytes_written": int(tr.fit_stats["index_bytes_written"]),
    }
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    snap = load_faiss_ivfpq_snapshot(args.faiss_index)
    device = args.backend if args.backend != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    tr = CARATPQTransport.from_safetensors(args.operator, snapshot=snap, device=device)
    queries = np.load(args.queries).astype(np.float32)

    t0 = time.perf_counter()
    if device == "cpu":
        scores, ids, stats = tr.search_cpu(queries, topk=args.topk, nprobe=args.nprobe)
    else:
        scores, ids, stats = tr.search(queries, topk=args.topk, nprobe=args.nprobe)
    elapsed = time.perf_counter() - t0

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_p, scores=scores, ids=ids)

    report = {
        "status": "ok",
        "backend": device,
        "num_queries": int(queries.shape[0]),
        "topk": int(args.topk),
        "nprobe": int(args.nprobe),
        "wall_seconds": round(elapsed, 5),
        "qps": round(float(stats.get("qps", queries.shape[0] / max(elapsed, 1e-9))), 1),
        "saved_to": str(args.out) if args.out else None,
    }
    print(json.dumps(report, indent=2))
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    rng = np.random.default_rng(args.seed)
    n_docs, n_cal, n_q, d0, d1 = 10_240, 1_024, 128, 128, 256
    n_classes = 256
    labels = rng.integers(0, n_classes, size=n_docs)
    q_labels = rng.integers(0, n_classes, size=n_q)

    cls_proto = rng.standard_normal((n_classes, d0)).astype(np.float32)
    cls_proto /= np.linalg.norm(cls_proto, axis=1, keepdims=True)
    g0 = cls_proto[labels] + 0.14 * rng.standard_normal((n_docs, d0)).astype(np.float32)
    g0 /= np.linalg.norm(g0, axis=1, keepdims=True)

    w_lift = rng.standard_normal((d1, d0)).astype(np.float32) * (1.0 / np.sqrt(d0))
    bias_cone = rng.standard_normal((1, d1)).astype(np.float32) * 0.08
    g1_oracle = np.tanh(g0 @ w_lift.T) + bias_cone
    g1_oracle /= np.linalg.norm(g1_oracle, axis=1, keepdims=True)

    q0_src = cls_proto[q_labels] + 0.14 * rng.standard_normal((n_q, d0)).astype(np.float32)
    q0_src /= np.linalg.norm(q0_src, axis=1, keepdims=True)
    q1 = np.tanh(q0_src @ w_lift.T) + bias_cone
    q1 /= np.linalg.norm(q1, axis=1, keepdims=True)

    cal_idx = rng.choice(n_docs, size=n_cal, replace=False)
    snap = build_faiss_ivfpq_snapshot(g0, nlist=32, M=16, nbits=8, use_opq=True, seed=args.seed, backend="auto")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tr = CARATPQTransport(CARATPQConfig(norm_lut_dtype="fp16"), device=device).fit(
        snap, g0[cal_idx], g1_oracle[cal_idx]
    )
    scores_cpu, ids_cpu, stats_cpu = tr.search_cpu(q1, topk=100, nprobe=8)
    metrics = evaluate_retrieval(ids_cpu, query_labels=q_labels, gallery_labels=labels)
    prof = tr.profile_cpu_breakdown(q1, topk=100, nprobe=8)

    print(
        json.dumps(
            {
                "demo": f"Synthetic Cross-Model Upgrade ({d0}-D IVF32-OPQ16 -> {d1}-D Native Queries)",
                "ntotal": n_docs,
                "n_cal": n_cal,
                "index_bytes_written": 0,
                "fit_seconds": round(float(tr.fit_stats["fit_seconds"]), 4),
                "metadata_mb_fp16": round(float(tr.fit_stats["metadata_mb_active"]), 3),
                "cpu_qps": round(float(stats_cpu["qps"]), 1),
                "R@1": round(float(metrics["R@1"]), 2),
                "mAP@100": round(float(metrics["mAP@100"]), 2),
                "cpu_stage_us_per_query": {
                    "route_us": round(prof["route_us_per_query"], 2),
                    "single_table_us": round(prof["table_us_per_query"], 2),
                    "adc_norm_scan_us": round(prof["scan_us_per_query"], 2),
                },
            },
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="carat-pq",
        description="CARAT-PQ: Zero-Reindex Cross-Model Upgrades for Product-Quantized Vector Databases",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="Print runtime, C++17 OpenMP/F16C kernel, and CUDA diagnostics")

    p_demo = sub.add_parser("demo", help="Run a self-contained zero-dataset cross-model upgrade demo")
    p_demo.add_argument("--seed", type=int, default=42, help="Random seed")

    p_cal = sub.add_parser("calibrate", help="Calibrate a CARAT-PQ .safetensors operator on a frozen .faiss index")
    p_cal.add_argument("--faiss-index", required=True, help="Path to frozen legacy FAISS IVF-PQ/OPQ index")
    p_cal.add_argument(
        "--cal-old",
        default=None,
        help="Path to .npy calibration embeddings from legacy model (N_cal, d0); optional when --cal-ids is used with --lambda-pq 0",
    )
    p_cal.add_argument(
        "--cal-ids",
        default=None,
        help="Path to 1D .npy int64 calibration document IDs in the frozen index (pure compressed-code mode, no legacy encoder needed)",
    )
    p_cal.add_argument("--cal-new", required=True, help="Path to .npy calibration embeddings from target model (N_cal, d1)")
    p_cal.add_argument("--out", required=True, help="Output .safetensors operator path")
    p_cal.add_argument(
        "--config",
        default=None,
        help="Optional path to YAML preset file (e.g. configs/default.yaml); overridden by explicit --lambda-pq / --dtype flags",
    )
    p_cal.add_argument(
        "--lambda-pq",
        type=float,
        default=None,
        help="PQ noise covariance penalty weight (default: 0.50 with --cal-old, or 0.0 with --cal-ids)",
    )
    p_cal.add_argument(
        "--dtype",
        choices=["fp16", "fp32"],
        default=None,
        help="Static norm LUT precision (default: fp16, or value from --config)",
    )
    p_cal.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="Calibration device")

    p_srch = sub.add_parser("search", help="Search a frozen .faiss index directly with native d1 queries")
    p_srch.add_argument("--faiss-index", required=True, help="Path to frozen legacy FAISS IVF-PQ/OPQ index")
    p_srch.add_argument("--operator", required=True, help="Path to calibrated CARAT-PQ .safetensors operator")
    p_srch.add_argument("--queries", required=True, help="Path to .npy query embeddings in target space (N_q, d1)")
    p_srch.add_argument("--topk", type=int, default=100, help="Top-K neighbors to return (default: 100)")
    p_srch.add_argument("--nprobe", type=int, default=16, help="Number of Voronoi cells to probe (default: 16)")
    p_srch.add_argument("--backend", choices=["auto", "cpu", "cuda"], default="cpu", help="Search execution engine")
    p_srch.add_argument("--out", default=None, help="Optional output .npz path for (scores, ids)")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    dispatch = {
        "info": _cmd_info,
        "demo": _cmd_demo,
        "calibrate": _cmd_calibrate,
        "search": _cmd_search,
    }
    return dispatch[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
