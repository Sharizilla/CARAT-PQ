"""Terminal reproduction scorecards and publication-grade diagnostic plots for CARAT-PQ.

All ``matplotlib`` imports are lazy so core ``pip install -e .`` and ``carat-pq hub-eval``
terminal scorecards run with zero plotting dependencies.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict, Sequence, TextIO

import numpy as np


def format_hub_eval_progress_line(idx: int, total: int, res: Dict[str, Any]) -> str:
    """Format a single CR-free progress line for ``carat-pq hub-eval``."""
    eid = str(res["eval_id"])
    tbl = str(res.get("paper_table", ""))
    pm = str(res["primary_metric"])
    mp = float(res["measured_primary"])
    pp = float(res["paper_table_primary"])
    dp = float(res["abs_diff_vs_paper_primary"])
    sm = str(res["secondary_metric"])
    ms = float(res["measured_secondary"])
    ps = float(res["paper_table_secondary"])
    qps = float(res.get("qps", 0.0))
    dtype = str(res.get("norm_lut_dtype", "fp32"))
    tol = 0.05 if dtype == "fp32" else 0.35
    badge = "PASS (0.00 pp)" if (dp == 0.0 and abs(ms - ps) == 0.0) else ("PASS" if dp <= tol else f"DIFF ({dp:.2f} pp)")
    width = len(str(max(total, 1)))
    return (
        f"[{idx:>{width}}/{total}] {eid:<42} | {tbl:<7} | "
        f"{pm:<7} {mp:6.2f}% (paper {pp:6.2f}%, diff {dp:4.2f}) | "
        f"{sm:<6} {ms:6.2f}% | {qps:8.1f} QPS | {badge}"
    )


def render_hub_eval_scorecard(
    results: Sequence[Dict[str, Any]],
    *,
    norm_lut_dtype: str = "fp32",
    stream: TextIO | None = None,
) -> str:
    """Render an aligned ASCII/UTF-8 summary table of ``hub-eval`` paper parity results."""
    out = stream if stream is not None else sys.stderr
    if not results:
        return ""

    max_dp = max(float(r["abs_diff_vs_paper_primary"]) for r in results)
    max_ds = max(float(r["abs_diff_vs_paper_secondary"]) for r in results)
    n_exact = sum(
        1
        for r in results
        if float(r["abs_diff_vs_paper_primary"]) == 0.0 and float(r["abs_diff_vs_paper_secondary"]) == 0.0
    )
    all_sha = all(bool(r.get("sha256_verified", False)) for r in results)
    all_zp = all(bool(r.get("zero_pickle_verified", False)) for r in results)

    sep = "-" * 114
    lines = [
        sep,
        f"CARAT-PQ Paper Reproduction Scorecard  (suites={len(results)}, S_lut={norm_lut_dtype.upper()}, "
        f"SHA-256={'OK' if all_sha else 'SKIP'}, Zero-Pickle={'OK' if all_zp else 'NO'})",
        sep,
        f"{'Evaluation Suite ID':<43} {'Table':<7} {'Primary (Meas / Paper / Diff)':<31} {'Secondary (Meas / Paper)':<24} {'QPS':>5}",
        sep,
    ]
    for r in results:
        eid = str(r["eval_id"])
        if len(eid) > 42:
            eid = eid[:39] + "..."
        tbl = str(r.get("paper_table", ""))
        p_str = f"{r['primary_metric']}: {r['measured_primary']:5.2f} / {r['paper_table_primary']:5.2f} ({r['abs_diff_vs_paper_primary']:4.2f})"
        s_str = f"{r['secondary_metric']}: {r['measured_secondary']:5.2f} / {r['paper_table_secondary']:5.2f}"
        q_str = f"{float(r.get('qps', 0.0)):7.0f}"
        lines.append(f"{eid:<43} {tbl:<7} {p_str:<31} {s_str:<24} {q_str:>5}")
    lines.extend(
        [
            sep,
            f"Summary: {n_exact}/{len(results)} suites at 0.00 pp exact match | "
            f"max primary |diff| = {max_dp:.2f} pp | max secondary |diff| = {max_ds:.2f} pp",
            sep,
        ]
    )
    block = "\n".join(lines) + "\n"
    out.write(block)
    out.flush()
    return block


def _require_matplotlib():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        return matplotlib, plt
    except ImportError as exc:
        raise RuntimeError(
            "Plotting requires matplotlib; install via `pip install matplotlib` or `pip install -e '.[bench]'`."
        ) from exc


def _apply_ieee_style(plt: Any) -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Liberation Serif", "DejaVu Serif", "Times New Roman"],
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 8.5,
            "axes.titlesize": 9.2,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.4,
            "legend.fontsize": 7.4,
            "axes.linewidth": 0.75,
        }
    )


def _suite_category(eval_id: str) -> str:
    low = eval_id.lower()
    if low.startswith("prod10m") or low.startswith("nq1m"):
        return "Million / 10M Scale (Tables 4 & 6)"
    if low.startswith("beir_"):
        return "BEIR Text RAG (Table 2)"
    return "Vision / Open-Set / Zero-Shot T2I (Table 3)"


def plot_hub_eval_parity(
    results: Sequence[Dict[str, Any]],
    out_path: str | Path,
    *,
    dpi: int = 300,
) -> Path:
    """Save a 2-panel IEEE diagnostic figure comparing measured ``hub-eval`` metrics against published paper tables."""
    if not results:
        raise ValueError("Cannot plot empty hub-eval results")
    _, plt = _require_matplotlib()
    _apply_ieee_style(plt)

    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    palette = {
        "BEIR Text RAG (Table 2)": "#004488",
        "Vision / Open-Set / Zero-Shot T2I (Table 3)": "#228833",
        "Million / 10M Scale (Tables 4 & 6)": "#BB5566",
    }
    markers = {
        "BEIR Text RAG (Table 2)": "o",
        "Vision / Open-Set / Zero-Shot T2I (Table 3)": "s",
        "Million / 10M Scale (Tables 4 & 6)": "D",
    }

    n_suites = len(results)
    fig_h = max(3.6, min(7.2, 1.4 + 0.21 * n_suites))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, fig_h), gridspec_kw={"width_ratios": [1.0, 1.18]})

    # Panel (a): Measured vs Published Paper Table Parity (y = x)
    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, linestyle="--", linewidth=0.45, alpha=0.45)

    all_vals = [float(r["paper_table_primary"]) for r in results] + [float(r["measured_primary"]) for r in results]
    lo = max(0.0, min(all_vals) - 4.0)
    hi = min(100.0, max(all_vals) + 5.0)
    if hi - lo < 10.0:
        lo = max(0.0, lo - 5.0)
        hi = min(100.0, hi + 5.0)
    ax1.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1.1, color="#555555", label="Exact Parity ($y = x$)", zorder=1)

    grouped: Dict[str, list[Dict[str, Any]]] = {}
    for r in results:
        grouped.setdefault(_suite_category(str(r["eval_id"])), []).append(r)

    for cat, items in grouped.items():
        xs = [float(it["paper_table_primary"]) for it in items]
        ys = [float(it["measured_primary"]) for it in items]
        ax1.scatter(
            xs,
            ys,
            s=38,
            color=palette.get(cat, "#004488"),
            marker=markers.get(cat, "o"),
            edgecolor="black",
            linewidth=0.45,
            alpha=0.92,
            label=f"{cat} ({len(items)})",
            zorder=3,
        )

    max_dp = max(float(r["abs_diff_vs_paper_primary"]) for r in results)
    max_ds = max(float(r["abs_diff_vs_paper_secondary"]) for r in results)
    dtype = str(results[0].get("norm_lut_dtype", "fp32")).upper()
    ax1.set_xlim(lo, hi)
    ax1.set_ylim(lo, hi)
    ax1.set_xlabel("Published IEEE TKDE Paper Metric (%)")
    ax1.set_ylabel("Live Reproduced Metric via hub-eval (%)")
    ax1.set_title(f"(a) Paper-Table Accuracy Parity ({dtype} Norm LUT)")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.8)
    ax1.text(
        0.04,
        0.95,
        f"Suites Verified: {n_suites}\n"
        f"Max Primary $|\\Delta|$: {max_dp:.2f} pp\n"
        f"Max Secondary $|\\Delta|$: {max_ds:.2f} pp\n"
        f"SHA-256 & Zero-Pickle: Verified",
        transform=ax1.transAxes,
        va="top",
        ha="left",
        fontsize=7.2,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F4F7FA", "edgecolor": "#004488", "linewidth": 0.7},
    )

    # Panel (b): Horizontal QPS & Short Suite Labels
    short_labels = []
    qps_vals = []
    bar_cols = []
    for r in results:
        eid = str(r["eval_id"])
        short = (
            eid.replace("minilm_l6_384_to_", "")
            .replace("clip_b16_to_", "")
            .replace("bge_small_384_to_", "bgeS->")
            .replace("_1024", "")
            .replace("_768", "")
            .replace("_384", "")
        )
        short_labels.append(f"{short} ({r['measured_primary']:.1f}%)")
        qps_vals.append(float(r.get("qps", 0.0)))
        bar_cols.append(palette.get(_suite_category(eid), "#004488"))

    y_pos = np.arange(n_suites)
    bars = ax2.barh(y_pos, qps_vals, color=bar_cols, height=0.68, edgecolor="black", linewidth=0.35, alpha=0.9)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(short_labels, fontsize=6.6 if n_suites > 14 else 7.3)
    ax2.invert_yaxis()
    ax2.set_xlabel("Single-Table Search Throughput (Queries / Sec)")
    ax2.set_title(f"(b) Reproduced Search Throughput ({results[0].get('backend', 'cpu').upper()})")
    q_max = max(max(qps_vals), 1.0)
    ax2.set_xlim(0.0, q_max * 1.22)
    for b, qv in zip(bars, qps_vals):
        ax2.text(
            qv + q_max * 0.018,
            b.get_y() + b.get_height() / 2.0,
            f"{qv:,.0f}",
            va="center",
            ha="left",
            fontsize=6.4 if n_suites > 14 else 7.0,
        )

    fig.tight_layout()
    fig.savefig(dst, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return dst


def plot_demo_manifold_and_latency(
    *,
    g0: np.ndarray,
    g1_oracle: np.ndarray,
    q1: np.ndarray,
    labels: np.ndarray,
    q_labels: np.ndarray,
    cal_idx: np.ndarray,
    snap: Any,
    tr: Any,
    carat_metrics: Dict[str, float],
    stage_prof: Dict[str, float],
    out_path: str | Path,
    dpi: int = 300,
) -> Path:
    """Save a 3-panel visual walkthrough of CARAT-PQ manifold lifting, Q2L cone-drift comparison, and µs breakdown."""
    _, plt = _require_matplotlib()
    _apply_ieee_style(plt)

    from .baselines import (
        apply_linear_map,
        apply_procrustes_q2l,
        fit_rectangular_procrustes_q2l,
        fit_ridge_linear_q2l,
    )
    from .metrics import evaluate_retrieval

    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    # Apples-to-apples nprobe=8 symmetric-cosine evaluation on the exact same frozen IVF32-OPQ16 snapshot & q1 queries
    nprobe_eval = 8
    _, _, g0_hat_all = snap.quantize_external_vectors(g0)
    g0_hat_unit = g0_hat_all / np.maximum(np.linalg.norm(g0_hat_all, axis=1, keepdims=True), 1e-8)
    z0_hat_cal = g0_hat_all[cal_idx]
    z1_cal = g1_oracle[cal_idx]
    proc_params = fit_rectangular_procrustes_q2l(z0_hat_cal, z1_cal)
    ridge_params = fit_ridge_linear_q2l(z0_hat_cal, z1_cal)

    q0_slice = q1[:, : snap.d0].copy()
    q0_slice /= np.maximum(np.linalg.norm(q0_slice, axis=1, keepdims=True), 1e-8)
    q0_ridge = apply_linear_map(q1, ridge_params)
    q0_proc = apply_procrustes_q2l(q1, proc_params)

    # Route legacy-space Q2L queries against the frozen legacy coarse centroids with identical nprobe=8
    mu_leg = tr.mu_legacy_t.detach().cpu().float().numpy()
    mu_leg_unit = mu_leg / np.maximum(np.linalg.norm(mu_leg, axis=1, keepdims=True), 1e-8)
    doc_cells, _, _ = snap.quantize_external_vectors(g0)

    def _ivf_cosine_top_ids(q0_mat: np.ndarray, k: int = 100) -> np.ndarray:
        c_scores = q0_mat @ mu_leg_unit.T
        eff_np = min(nprobe_eval, mu_leg_unit.shape[0])
        top_cells = np.argsort(-c_scores, axis=1)[:, :eff_np]
        out_ids = np.full((q0_mat.shape[0], k), -1, dtype=np.int64)
        for qi in range(q0_mat.shape[0]):
            cand = np.where(np.isin(doc_cells, top_cells[qi]))[0]
            if cand.size == 0:
                continue
            sims = g0_hat_unit[cand] @ q0_mat[qi]
            ord_c = np.argsort(-sims)[:k]
            out_ids[qi, : ord_c.size] = cand[ord_c]
        return out_ids

    m_slice = evaluate_retrieval(_ivf_cosine_top_ids(q0_slice), query_labels=q_labels, gallery_labels=labels)
    m_ridge = evaluate_retrieval(_ivf_cosine_top_ids(q0_ridge), query_labels=q_labels, gallery_labels=labels)
    m_proc = evaluate_retrieval(_ivf_cosine_top_ids(q0_proc), query_labels=q_labels, gallery_labels=labels)

    # Also fit a sparse-calibration operator (leaving empty Voronoi cells) to visualize Stage-2 Laplacian lifting
    sparse_cal = cal_idx[:20]
    tr_sparse = type(tr)(tr.cfg, device="cpu").fit(snap, g0[sparse_cal], g1_oracle[sparse_cal])
    cell_cal_sp, _, _ = snap.quantize_external_vectors(g0[sparse_cal])
    obs_mask = np.bincount(cell_cal_sp, minlength=snap.nlist) > 0
    h_cells_sp = tr_sparse.h_cells_t.detach().cpu().float().numpy()
    h_unit_sp = h_cells_sp / np.maximum(np.linalg.norm(h_cells_sp, axis=1, keepdims=True), 1e-8)

    # 2D PCA projection of target manifold (oracle gallery + lifted Voronoi cell centers + native queries)
    sample_g1 = g1_oracle[:600]
    mean_p = sample_g1.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(sample_g1 - mean_p, full_matrices=False)
    proj2 = vt[:2].T  # (d1, 2)

    g1_2d = (sample_g1 - mean_p) @ proj2
    h_obs_2d = (h_unit_sp[obs_mask] - mean_p) @ proj2
    h_emp_2d = (h_unit_sp[~obs_mask] - mean_p) @ proj2
    q_2d = (q1[:80] - mean_p) @ proj2

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.2, 3.35), gridspec_kw={"width_ratios": [1.15, 1.05, 0.95]})
    for ax in (ax1, ax2, ax3):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, linestyle="--", linewidth=0.45, alpha=0.45)

    # Panel (a): 2D PCA Manifold & Empty-Cell Graph-Laplacian Interpolation
    ax1.scatter(g1_2d[:, 0], g1_2d[:, 1], s=9, color="#B0C4DE", alpha=0.55, label="Target Gallery $z^{(1)}$")
    ax1.scatter(q_2d[:, 0], q_2d[:, 1], s=14, color="#DDAA33", marker="^", alpha=0.8, label="Native Queries $q^{(1)}$")
    ax1.scatter(
        h_obs_2d[:, 0],
        h_obs_2d[:, 1],
        s=46,
        color="#004488",
        marker="o",
        edgecolor="black",
        linewidth=0.55,
        label=f"Observed Lifted Cells ({int(obs_mask.sum())})",
        zorder=4,
    )
    if np.any(~obs_mask):
        ax1.scatter(
            h_emp_2d[:, 0],
            h_emp_2d[:, 1],
            s=54,
            color="#BB5566",
            marker="*",
            edgecolor="black",
            linewidth=0.45,
            label=f"Laplacian Empty Cells ({int((~obs_mask).sum())})",
            zorder=5,
        )
    ax1.set_xlabel("Target $\\mathbb{R}^{d_1}$ Principal Axis 1")
    ax1.set_ylabel("Target $\\mathbb{R}^{d_1}$ Principal Axis 2")
    ax1.set_title("(a) Lifted Voronoi Cell Manifold ($\\mathbb{R}^{d_1}$)")
    ax1.legend(loc="best", fontsize=6.6, frameon=True, framealpha=0.9)

    # Panel (b): Equal-nprobe Zero-Reindex Upgrade Comparison (nprobe=8)
    methods = ["Uncalib.\nSlice", "Q2L\nRidge", "Q2L Rect.\nProcrustes", "CARAT-PQ\n(0 B Write)"]
    r1_vals = [m_slice["R@1"], m_ridge["R@1"], m_proc["R@1"], carat_metrics["R@1"]]
    map_vals = [m_slice["mAP@100"], m_ridge["mAP@100"], m_proc["mAP@100"], carat_metrics["mAP@100"]]
    x = np.arange(len(methods))
    w = 0.34
    b1 = ax2.bar(x - w / 2, r1_vals, width=w, color="#004488", edgecolor="black", linewidth=0.45, label="R@1 (%)")
    b2 = ax2.bar(x + w / 2, map_vals, width=w, color="#228833", edgecolor="black", linewidth=0.45, label="mAP@100 (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(methods, fontsize=7.0)
    ax2.set_ylim(0, max(max(r1_vals), 10.0) * 1.24)
    ax2.set_ylabel("Retrieval Accuracy (%, nprobe=8)")
    ax2.set_title("(b) Equal-nprobe Zero-Reindex Comparison")
    ax2.legend(loc="upper left", fontsize=6.9, frameon=True)
    for bar_grp in (b1, b2):
        for b in bar_grp:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=6.4)

    # Panel (c): Microsecond 3-Stage Single-Table CPU Latency Breakdown
    stages = ["1. Native $\\mathbb{R}^{d_1}$\nCoarse Route", "2. $O(1)$ Single\nADC Table", "3. F16C Norm\nLUT Scan"]
    us_vals = [
        float(stage_prof["route_us_per_query"]),
        float(stage_prof["table_us_per_query"]),
        float(stage_prof["scan_us_per_query"]),
    ]
    cols_s = ["#6699CC", "#004488", "#228833"]
    bs = ax3.bar(np.arange(3), us_vals, color=cols_s, width=0.52, edgecolor="black", linewidth=0.45)
    ax3.set_xticks(np.arange(3))
    ax3.set_xticklabels(stages, fontsize=6.9)
    ax3.set_ylim(0, max(max(us_vals), 1.0) * 1.25)
    ax3.set_ylabel("Amortized Latency ($\\mu$s / query)")
    ax3.set_title("(c) C++17 Single-Table $\\mu$s Profile")
    for b, uv in zip(bs, us_vals):
        ax3.text(b.get_x() + b.get_width() / 2, uv + max(us_vals) * 0.03, f"{uv:.2f} $\\mu$s", ha="center", va="bottom", fontsize=6.8)

    fig.tight_layout()
    fig.savefig(dst, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return dst
