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
    DEFAULT_HF_REPO_ID,
    __version__,
    build_faiss_ivfpq_snapshot,
    evaluate_hub_suite,
    evaluate_retrieval,
    fetch_hub_manifest,
    list_hub_eval_suites,
    list_hub_operators,
    load_faiss_ivfpq_snapshot,
)
from .cpu_adc_kernel import get_cpu_adc_lib
from .viz import (
    format_hub_eval_progress_line,
    plot_demo_manifold_and_latency,
    plot_hub_eval_parity,
    render_hub_eval_scorecard,
)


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
    op_spec = str(args.operator).strip()
    if op_spec.startswith("hf://"):
        tr = CARATPQTransport.from_hub(
            op_spec,
            snapshot=snap,
            device=device,
            cache_dir=args.cache_dir,
            endpoint=args.endpoint,
        )
    else:
        tr = CARATPQTransport.from_safetensors(op_spec, snapshot=snap, device=device)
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
    cls_extra = rng.standard_normal((n_classes, d1)).astype(np.float32)
    cls_extra /= np.linalg.norm(cls_extra, axis=1, keepdims=True)

    g0 = cls_proto[labels] + 0.16 * rng.standard_normal((n_docs, d0)).astype(np.float32)
    g0 /= np.linalg.norm(g0, axis=1, keepdims=True)

    w_lift = rng.standard_normal((d1, d0)).astype(np.float32) * (1.0 / np.sqrt(d0))
    doc_cone = rng.standard_normal((1, d1)).astype(np.float32) * 0.14
    qry_cone = -doc_cone  # Asymmetric query-vs-gallery modality / instruction-prefix cone offset (Theorem 1b)
    g1_oracle = 0.78 * np.tanh(g0 @ w_lift.T) + 0.35 * cls_extra[labels] + doc_cone
    g1_oracle /= np.linalg.norm(g1_oracle, axis=1, keepdims=True)

    q0_src = cls_proto[q_labels] + 0.16 * rng.standard_normal((n_q, d0)).astype(np.float32)
    q0_src /= np.linalg.norm(q0_src, axis=1, keepdims=True)
    q1 = 0.78 * np.tanh(q0_src @ w_lift.T) + 0.35 * cls_extra[q_labels] + qry_cone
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

    out_obj = {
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
    }
    if getattr(args, "plot", None):
        saved_plot = plot_demo_manifold_and_latency(
            g0=g0,
            g1_oracle=g1_oracle,
            q1=q1,
            labels=labels,
            q_labels=q_labels,
            cal_idx=cal_idx,
            snap=snap,
            tr=tr,
            carat_metrics=metrics,
            stage_prof=prof,
            out_path=args.plot,
        )
        out_obj["plot_saved_to"] = str(saved_plot)
    print(json.dumps(out_obj, indent=2))
    return 0


def _cmd_hub_list(args: argparse.Namespace) -> int:
    manifest = fetch_hub_manifest(
        repo_id=args.repo_id,
        cache_dir=args.cache_dir,
        endpoint=args.endpoint,
    )
    ops = list_hub_operators(
        repo_id=args.repo_id,
        domain=args.domain,
        cache_dir=args.cache_dir,
        endpoint=args.endpoint,
    )
    compact = [
        {
            "suite_id": op["suite_id"],
            "path": op["path"],
            "domain": op["domain"],
            "upgrade": f"{op['d0']} -> {op['d1']}",
            "Kc": op["Kc"],
            "M_pq": op["M_pq"],
            "n_cal": op["n_cal"],
            "size_mib": op["size_mib"],
            "sha256": str(op["sha256"])[:16],
        }
        for op in ops
    ]
    print(
        json.dumps(
            {
                "status": "ok",
                "repo_id": args.repo_id,
                "format_version": manifest.get("format_version"),
                "matched_operators": len(compact),
                "total_repo_operators": int(manifest.get("num_operators", len(compact))),
                "total_repo_size_mib": manifest.get("total_size_mib"),
                "operators": compact,
            },
            indent=2,
        )
    )
    return 0


def _cmd_hub_inspect(args: argparse.Namespace) -> int:
    if not args.all and not args.operator:
        raise ValueError("hub-inspect requires either an <operator> suite ID/path or --all")
    if args.all:
        targets = [
            str(op["suite_id"])
            for op in list_hub_operators(
                repo_id=args.repo_id,
                domain=args.domain,
                cache_dir=args.cache_dir,
                endpoint=args.endpoint,
            )
        ]
    else:
        targets = [str(args.operator)]

    results = []
    for target in targets:
        t0 = time.perf_counter()
        op = CARATPQTransport.from_hub(
            target,
            snapshot=None,
            repo_id=args.repo_id,
            device=args.device,
            cache_dir=args.cache_dir,
            verify_sha256=True,
            endpoint=args.endpoint,
        )
        load_sec = time.perf_counter() - t0
        entry = op.hub_entry or {}
        nu_err = float(torch.max(torch.abs(torch.linalg.norm(op.nu_native_t.float(), dim=1) - 1.0)).item())
        max_slut = float(torch.max(torch.abs(op.S_lut_t.float())).item()) if op.S_lut_t is not None else 0.0
        rec = {
            "suite_id": entry.get("suite_id", target),
            "path": entry.get("path", target),
            "sha256_verified": True,
            "manifold_invariants_verified": True,
            "d0": int(op.d0),
            "d1": int(op.d1),
            "Kc": int(op.Kc),
            "M_pq": int(op.M_pq),
            "norm_lut_dtype": op.cfg.norm_lut_dtype,
            "archive_size_mib": entry.get("size_mib"),
            "active_resident_mib": round(float(op.fit_stats.get("metadata_mb_active", 0.0)), 3),
            "empty_voronoi_cells": int(round(float(op.fit_stats.get("empty_voronoi_cells", 0.0)))),
            "nu_unit_norm_max_err": round(nu_err, 7),
            "S_lut_max_abs": round(max_slut, 4),
            "load_and_verify_seconds": round(load_sec, 4),
        }
        if args.bench_kernel:
            op.bind_synthetic_codes(n_docs=args.n_docs, seed=42)
            rng = np.random.default_rng(42)
            q1 = rng.standard_normal((args.n_queries, op.d1)).astype(np.float32)
            q1 /= np.linalg.norm(q1, axis=1, keepdims=True)
            eff_np = min(int(args.nprobe), int(op.Kc))
            sc_cpu, id_cpu, st_cpu = op.search_cpu(q1, topk=args.topk, nprobe=eff_np)
            prof = op.profile_cpu_breakdown(q1, topk=args.topk, nprobe=eff_np)
            bench_info = {
                "synthetic_n_docs": int(args.n_docs),
                "n_queries": int(args.n_queries),
                "nprobe": eff_np,
                "cpu_qps": round(float(st_cpu["qps"]), 1),
                "cpu_stage_us_per_query": {
                    "route_us": round(float(prof["route_us_per_query"]), 2),
                    "single_table_us": round(float(prof["table_us_per_query"]), 2),
                    "adc_norm_scan_us": round(float(prof["scan_us_per_query"]), 2),
                },
            }
            if op.device.type == "cuda" and torch.cuda.is_available():
                sc_gpu, id_gpu, st_gpu = op.search(q1, topk=args.topk, nprobe=eff_np)
                bench_info["gpu_qps"] = round(float(st_gpu["qps"]), 1)
                bench_info["top1_id_agreement"] = round(float(np.mean(id_cpu[:, 0] == id_gpu[:, 0])), 4)
                bench_info["max_abs_gpu_cpu_top1_score_diff"] = float(
                    np.max(np.abs(sc_cpu[:, 0] - sc_gpu[:, 0]))
                )
            rec["kernel_benchmark"] = bench_info
        results.append(rec)

    payload = (
        {"status": "ok", "repo_id": args.repo_id, "verified_count": len(results), "operators": results}
        if args.all or len(results) > 1
        else {"status": "ok", "repo_id": args.repo_id, **results[0]}
    )
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_hub_eval(args: argparse.Namespace) -> int:
    if not args.all and not args.suite:
        raise ValueError("hub-eval requires either a <suite> ID (e.g. beir_scifact_minilm_l6_384_to_e5_large_1024) or --all")
    if args.all:
        targets = [
            str(s["eval_id"])
            for s in list_hub_eval_suites(
                repo_id=args.repo_id,
                domain=args.domain,
                exclude_10m=args.skip_10m,
                cache_dir=args.cache_dir,
                endpoint=args.endpoint,
            )
        ]
    else:
        targets = [str(args.suite)]

    results = []
    max_diff_prim = 0.0
    show_table = not bool(getattr(args, "no_table", False))
    for idx, target in enumerate(targets, 1):
        res = evaluate_hub_suite(
            target,
            repo_id=args.repo_id,
            dtype=args.dtype,
            backend=args.backend,
            nprobe=args.nprobe,
            num_threads=args.threads,
            cache_dir=args.cache_dir,
            verify_sha256=True,
            endpoint=args.endpoint,
        )
        max_diff_prim = max(max_diff_prim, float(res["abs_diff_vs_paper_primary"]))
        results.append(res)
        if show_table:
            sys.stderr.write(format_hub_eval_progress_line(idx, len(targets), res) + "\n")
            sys.stderr.flush()

    if show_table and len(results) > 1:
        render_hub_eval_scorecard(results, norm_lut_dtype=args.dtype, stream=sys.stderr)

    saved_plot: Optional[Path] = None
    if getattr(args, "plot", None):
        saved_plot = plot_hub_eval_parity(results, args.plot)
        if show_table:
            sys.stderr.write(f"[Plot Saved] {saved_plot}\n")
            sys.stderr.flush()

    payload = (
        {
            "status": "ok",
            "repo_id": args.repo_id,
            "evaluated_suites": len(results),
            "norm_lut_dtype": args.dtype,
            "max_abs_diff_vs_paper_primary_pp": round(max_diff_prim, 2),
            "results": results,
        }
        if args.all or len(results) > 1
        else {"status": "ok", "repo_id": args.repo_id, **results[0]}
    )
    if saved_plot is not None:
        payload["plot_saved_to"] = str(saved_plot)
    print(json.dumps(payload, indent=2))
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
    p_demo.add_argument(
        "--plot",
        default=None,
        help="Optional output .png/.pdf path to render a 3-panel manifold lifting, Q2L cone-drift & µs latency diagnostic chart",
    )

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
    p_srch.add_argument(
        "--operator",
        required=True,
        help="Path to local .safetensors operator OR Hugging Face URI (e.g. hf://nq1m_minilm_l6_384_to_e5_large_1024)",
    )
    p_srch.add_argument("--queries", required=True, help="Path to .npy query embeddings in target space (N_q, d1)")
    p_srch.add_argument("--topk", type=int, default=100, help="Top-K neighbors to return (default: 100)")
    p_srch.add_argument("--nprobe", type=int, default=16, help="Number of Voronoi cells to probe (default: 16)")
    p_srch.add_argument("--backend", choices=["auto", "cpu", "cuda"], default="cpu", help="Search execution engine")
    p_srch.add_argument("--out", default=None, help="Optional output .npz path for (scores, ids)")
    p_srch.add_argument("--cache-dir", default=None, help="Optional local cache directory when --operator uses hf://")
    p_srch.add_argument("--endpoint", default=None, help="Optional Hugging Face Hub endpoint override")

    p_hl = sub.add_parser("hub-list", help="List all 23 pre-calibrated operators hosted on Hugging Face Hub")
    p_hl.add_argument("--repo-id", default=DEFAULT_HF_REPO_ID, help=f"Hugging Face model repo (default: {DEFAULT_HF_REPO_ID})")
    p_hl.add_argument("--domain", default=None, help="Optional substring filter (e.g. beir, vision, nq1m, 10m)")
    p_hl.add_argument("--cache-dir", default=None, help="Optional local cache directory")
    p_hl.add_argument("--endpoint", default=None, help="Optional Hugging Face Hub endpoint override")

    p_hi = sub.add_parser(
        "hub-inspect",
        help="Pull, SHA-256 verify, audit manifold invariants, and optionally benchmark any Hugging Face operator",
    )
    p_hi.add_argument(
        "operator",
        nargs="?",
        default=None,
        help="Suite ID or relative path (e.g. beir_scifact_minilm_l6_384_to_e5_large_1024 or prod10m_clip_b16_to_siglip2_b16)",
    )
    p_hi.add_argument("--all", action="store_true", help="Pull and verify all operators matching --domain (or all 23)")
    p_hi.add_argument("--repo-id", default=DEFAULT_HF_REPO_ID, help=f"Hugging Face model repo (default: {DEFAULT_HF_REPO_ID})")
    p_hi.add_argument("--domain", default=None, help="Optional domain filter when --all is set")
    p_hi.add_argument("--cache-dir", default=None, help="Optional local cache directory")
    p_hi.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="Verification/benchmark device")
    p_hi.add_argument(
        "--bench-kernel",
        action="store_true",
        help="Mount synthetic compressed codes onto the operator's real PQ codebooks and profile C++17/CUDA search latency",
    )
    p_hi.add_argument("--n-docs", type=int, default=32768, help="Synthetic inverted-list size for --bench-kernel")
    p_hi.add_argument("--n-queries", type=int, default=128, help="Query batch size for --bench-kernel")
    p_hi.add_argument("--nprobe", type=int, default=16, help="Voronoi cells probed during --bench-kernel")
    p_hi.add_argument("--topk", type=int, default=100, help="Top-K candidates during --bench-kernel")
    p_hi.add_argument("--endpoint", default=None, help="Optional Hugging Face Hub endpoint override")

    p_he = sub.add_parser(
        "hub-eval",
        help="Pull frozen .faiss snapshot + operator + queries from Hugging Face and reproduce exact paper accuracy",
    )
    p_he.add_argument(
        "suite",
        nargs="?",
        default=None,
        help="Evaluation suite ID (e.g. beir_scifact_minilm_l6_384_to_e5_large_1024, nq1m_minilm_l6_384_to_e5_large_1024, prod10m_clip_b16_to_siglip2_b16)",
    )
    p_he.add_argument("--all", action="store_true", help="Evaluate all matching suites (up to all 24 paper settings)")
    p_he.add_argument("--skip-10m", action="store_true", help="When --all is set, skip the 696 MiB 10M index download")
    p_he.add_argument("--domain", default=None, help="Optional filter (e.g. beir, scifact, domainnet, mscoco, nq1m, prod10m)")
    p_he.add_argument("--repo-id", default=DEFAULT_HF_REPO_ID, help=f"Hugging Face model repo (default: {DEFAULT_HF_REPO_ID})")
    p_he.add_argument(
        "--dtype",
        choices=["fp32", "fp16"],
        default="fp32",
        help="Recompute exact FP32 S_lut for 0.00-pp main-table parity (default: fp32) or evaluate hardware FP16 S_lut",
    )
    p_he.add_argument("--backend", choices=["cpu", "cuda", "auto"], default="cpu", help="Search execution backend")
    p_he.add_argument("--nprobe", type=int, default=None, help="Optional nprobe override (default: paper table nprobe)")
    p_he.add_argument("--threads", type=int, default=0, help="OpenMP threads for CPU search (0 = all cores)")
    p_he.add_argument("--cache-dir", default=None, help="Optional local cache directory")
    p_he.add_argument("--endpoint", default=None, help="Optional Hugging Face Hub endpoint override")
    p_he.add_argument(
        "--plot",
        default=None,
        help="Optional output .png/.pdf path to render a 2-panel paper-table parity (y=x) & QPS throughput figure",
    )
    p_he.add_argument(
        "--no-table",
        action="store_true",
        help="Suppress live stderr progress lines and aligned ASCII summary scorecard",
    )

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    dispatch = {
        "info": _cmd_info,
        "demo": _cmd_demo,
        "calibrate": _cmd_calibrate,
        "search": _cmd_search,
        "hub-list": _cmd_hub_list,
        "hub-inspect": _cmd_hub_inspect,
        "hub-eval": _cmd_hub_eval,
    }
    return dispatch[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
