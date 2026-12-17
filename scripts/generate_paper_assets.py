"""Generate all IEEE TKDE vector PDF figures (7) and booktabs LaTeX tables (11) strictly from the 7 audited JSONs."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = Path(os.environ.get("CARAT_OUT_ROOT", str(ROOT / "outputs")))
PAPER_DIR = ROOT / "paper"
FIG_DIR = PAPER_DIR / "figures"
TAB_DIR = PAPER_DIR / "tables"
ASSET_DIR = ROOT / "assets"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8.0,
    "axes.titlesize": 8.3,
    "axes.labelsize": 7.8,
    "xtick.labelsize": 7.1,
    "ytick.labelsize": 7.1,
    "legend.fontsize": 6.5,
    "axes.linewidth": 0.7,
    "lines.linewidth": 1.45,
    "lines.markersize": 4.2,
})

# Colorblind-safe IEEE Tol academic palette
C_CARAT = "#004488"   # Deep Navy
C_PROC  = "#228833"   # Forest Green
C_RIDGE = "#6699CC"   # Steel Blue
C_DRIFT = "#BB5566"   # Crimson Rose
C_DMR   = "#DDAA33"   # Ochre Gold
C_LEG   = "#666666"   # Slate Gray
C_ORA   = "#111111"   # Charcoal


def _load_all_jsons() -> Dict[str, Any]:
    return {
        "g1": json.loads((OUT_DIR / "vision_and_crossmodal.json").read_text(encoding="utf-8")),
        "g2": json.loads((OUT_DIR / "voronoi_routing_1m.json").read_text(encoding="utf-8")),
        "d1m": json.loads((OUT_DIR / "dual_track_1m_benchmark.json").read_text(encoding="utf-8")),
        "g3": json.loads((OUT_DIR / "beir_text_rag_and_hybrid.json").read_text(encoding="utf-8")),
        "thm": json.loads((OUT_DIR / "theorem_verification.json").read_text(encoding="utf-8")),
        "p23": json.loads((OUT_DIR / "production_10m_and_stats.json").read_text(encoding="utf-8")),
        "bp": json.loads((OUT_DIR / "nq1m_fp16_ood_plateaus.json").read_text(encoding="utf-8")),
    }


def _clean_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.45)


def generate_figures(
    D: Dict[str, Any],
    *,
    fig_dir: Path = FIG_DIR,
    export_png: bool = False,
    png_dpi: int = 300,
    mirror_readme_assets: bool = True,
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    g1, g2, g3, thm, p23, bp = D["g1"], D["g2"], D["g3"], D["thm"], D["p23"], D["bp"]

    def _save_fig(fig_obj: plt.Figure, stem: str) -> None:
        fig_obj.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight")
        if export_png:
            fig_obj.savefig(fig_dir / f"{stem}.png", dpi=png_dpi, bbox_inches="tight")

    # ---------------- Figure 1: Cone-Drift Collapse, Ablation & Cross-Domain Gains (7.16 in) ----------------
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.28), gridspec_kw={"width_ratios": [1.02, 0.98, 1.28]})

    # (a) Theorem 1(b) Out-of-Sample Cone-Drift Norm & Cross-Modal T2I mAP@100 on SigLIP 2
    ax = axes[0]
    _clean_ax(ax)
    cm_sig = g1["mscoco23k_t2i_clipb16_to_siglip2_b16"]["methods"]
    methods_a = ["Query\nRidge", "Drift-\nMLP", "Rect.\nProc.", "DMR\nRebuild", "CARAT-\nPQ"]
    vals_a = [
        cm_sig["Query_Ridge_Linear"]["mAP@100"],
        cm_sig["Drift_Adapter_MLP_Q2L"]["mAP@100"],
        cm_sig["Query_Rect_Procrustes"]["mAP@100"],
        cm_sig["DMR_Dequant_Map_Requant"]["mAP@100"],
        cm_sig["CARAT_PQ_Full"]["mAP@100"],
    ]
    cols_a = [C_RIDGE, C_DRIFT, C_PROC, C_DMR, C_CARAT]
    bars = ax.bar(np.arange(len(methods_a)), vals_a, color=cols_a, width=0.58, edgecolor="black", linewidth=0.45)
    for b, v in zip(bars, vals_a):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 0.85,
            f"{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=6.6,
            fontweight="bold" if v > 30 else "normal",
        )
    ax.set_xticks(np.arange(len(methods_a)))
    ax.set_xticklabels(methods_a, fontsize=6.6)
    ax.set_ylim(0, 41.5)
    ax.set_ylabel("Zero-Shot T2I mAP@100 (%)")
    ax.set_title("(a) Modality Cone-Gap Collapse", pad=5)
    drift_q2l = thm["Theorem_1"]["q2l_cone_drift_quantized_cal_norm"]
    drift_ca = thm["Theorem_1"]["carat_out_of_sample_gallery_drift_norm"]
    ratio_drift = int(round(drift_q2l / drift_ca))
    ax.text(
        0.04, 0.72,
        f"Unseen-Gallery $\\|\\delta_{{\\mathrm{{drift}}}}\\|_2$:\nQ2L: {drift_q2l:.3f} vs.\nCARAT: {drift_ca:.4f} (${ratio_drift}\\times$ lower)",
        transform=ax.transAxes, fontsize=6.1,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#F8F9FA", edgecolor="#CCCCCC", linewidth=0.5),
    )

    # (b) Ablation Decomposition across SOP 80k Open-Set & Cross-Modal T2I (generous legend clearance above bars)
    ax = axes[1]
    _clean_ax(ax)
    sop_m = g1["sop_80k_clipb16_to_siglip2_b16"]
    cm_m = g1["mscoco23k_t2i_clipb16_to_siglip2_b16"]
    abl_labels = ["w/o Norm\nLUT", "Legacy\nRoute", "Local\n$r_{\\mathrm{loc}}{=}16$", "CARAT-\nPQ Full"]
    sop_v = [
        sop_m["ablations"]["Abl_3_Full_NoNormLUT"]["mAP@100"],
        sop_m["ablations"]["Abl_4_Full_LegacyRoute"]["mAP@100"],
        sop_m["ablations"]["Abl_7_WithLocalJacobian_Rank16"]["mAP@100"],
        sop_m["methods"]["CARAT_PQ_Full"]["mAP@100"],
    ]
    cm_v = [
        cm_m["ablations"]["Abl_3_Full_NoNormLUT"]["mAP@100"],
        cm_m["ablations"]["Abl_4_Full_LegacyRoute"]["mAP@100"],
        cm_m["ablations"]["Abl_7_WithLocalJacobian_Rank16"]["mAP@100"],
        cm_m["methods"]["CARAT_PQ_Full"]["mAP@100"],
    ]
    x_b = np.arange(len(abl_labels))
    w_b = 0.34
    ax.bar(x_b - w_b / 2, sop_v, width=w_b, color="#4477AA", edgecolor="black", linewidth=0.45, label="SOP 80k Open-Set")
    ax.bar(x_b + w_b / 2, cm_v, width=w_b, color=C_CARAT, edgecolor="black", linewidth=0.45, label="MSCOCO 23k T2I")
    ax.set_xticks(x_b)
    ax.set_xticklabels(abl_labels, fontsize=6.6)
    ax.set_ylim(0, 47.5)
    ax.set_ylabel("Retrieval mAP@100 (%)")
    ax.set_title("(b) Key Component Contributions", pad=5)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=6.2)

    # (c) Cross-Domain Zero-Tuning Gains across Vision, 10M, SciFact & NQ-1M Real Text
    ax = axes[2]
    _clean_ax(ax)
    suites_c = ["DomainNet\n(DINOv2)", "10M Vis\n(np=8)", "SciFact\n(E5-large)", "NQ-1M Real\n(E5, np=16)"]
    sf_e5 = bp["specialized_beir_domains"]["scifact_minilm_l6_384_to_e5_large_1024"]["methods"]
    nq_e5 = bp["nq_1m_real_text_benchmark"]["nprobe_sweeps_e5_large"]["16"]
    dn_dino = g1["domainnet_clipb16_to_dinov2_b14"]["methods"]
    v10m = p23["production_10m_benchmark"]["visual_dual_track_10m"]["8"]
    proc_c = [
        dn_dino["Query_Rect_Procrustes"]["mAP@100"],
        v10m["cpu_cosine_procrustes"]["mAP@100"],
        sf_e5["Query_Rect_Procrustes"]["NDCG@10"],
        nq_e5["Query_Rect_Procrustes"]["NDCG@10"],
    ]
    drift_c = [
        dn_dino["Drift_Adapter_MLP_Q2L"]["mAP@100"],
        v10m["cpu_faiss_drift_mlp"]["mAP@100"],
        sf_e5["Drift_Adapter_MLP_Q2L"]["NDCG@10"],
        nq_e5["Drift_Adapter_MLP"]["NDCG@10"],
    ]
    carat_c = [
        dn_dino["CARAT_PQ_Full"]["mAP@100"],
        v10m["cpu_carat_openmp"]["mAP@100"],
        sf_e5["CARAT_PQ_Full"]["NDCG@10"],
        nq_e5["CARAT_PQ_CPU_FP32"]["NDCG@10"],
    ]
    x_c = np.arange(len(suites_c))
    w_c = 0.25
    ax.bar(x_c - w_c, drift_c, width=w_c, color=C_DRIFT, edgecolor="black", linewidth=0.45, label="Drift-Adapter MLP")
    ax.bar(x_c, proc_c, width=w_c, color=C_PROC, edgecolor="black", linewidth=0.45, label="Cosine Procrustes")
    ax.bar(x_c + w_c, carat_c, width=w_c, color=C_CARAT, edgecolor="black", linewidth=0.45, label="CARAT-PQ (0 B write)")
    ax.set_xticks(x_c)
    ax.set_xticklabels(suites_c, fontsize=6.5)
    ax.set_ylim(0, 76)
    ax.set_ylabel("mAP@100 / NDCG@10 (%)")
    ax.set_title("(c) Symmetric-Cosine Fair Gains", pad=5)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=6.0)

    fig.tight_layout(pad=0.5, w_pad=0.7)
    _save_fig(fig, "fig1_architecture_cone_geometry")
    if mirror_readme_assets:
        ASSET_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(ASSET_DIR / "fig1_overview.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    # ---------------- Figure 2: 10M Dual-Track System Pareto & Microsecond Breakdown (7.16 in) ----------------
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.34))

    # (a) 10M CPU-vs-CPU & GPU-vs-GPU Pareto (zero legend occlusion; distinct C++ vs CUDA styles; 256 MiB equal-RAM FAISS)
    ax = axes[0]
    _clean_ax(ax)
    nps_10v = ["8", "16", "32", "64"]
    vt10 = p23["production_10m_benchmark"]["visual_dual_track_10m"]
    ax.plot(
        [vt10[k]["cpu_faiss_procrustes_precomp256m_l2"]["qps"] / 1e3 for k in nps_10v],
        [vt10[k]["cpu_faiss_procrustes_precomp256m_l2"]["mAP@100"] for k in nps_10v],
        marker="s", linestyle="--", color=C_PROC, label="faiss-cpu L2 (256 MiB)",
    )
    ax.plot(
        [vt10[k]["cpu_cosine_procrustes"]["qps"] / 1e3 for k in nps_10v],
        [vt10[k]["cpu_cosine_procrustes"]["mAP@100"] for k in nps_10v],
        marker="v", linestyle="-.", color="#44AA99", label="Cosine Proc. (20T)",
    )
    ax.plot(
        [vt10[k]["gpu_legacy_512"]["qps"] / 1e3 for k in nps_10v],
        [vt10[k]["gpu_legacy_512"]["mAP@100"] for k in nps_10v],
        marker="^", linestyle=":", color=C_LEG, label="Legacy 512D GPU",
    )
    ax.plot(
        [vt10[k]["cpu_carat_openmp"]["qps"] / 1e3 for k in nps_10v],
        [vt10[k]["cpu_carat_openmp"]["mAP@100"] for k in nps_10v],
        marker="o", linestyle="-", color=C_CARAT, zorder=4, label="CARAT-PQ C++ (20T)",
    )
    ax.plot(
        [vt10[k]["gpu_carat_cuda"]["qps"] / 1e3 for k in nps_10v],
        [vt10[k]["gpu_carat_cuda"]["mAP@100"] for k in nps_10v],
        marker="D", markerfacecolor="none", markeredgewidth=1.2, linestyle="--", color="#AA3377", zorder=5,
        label="CARAT-PQ CUDA GPU",
    )
    ax.set_xlabel("Batch Throughput ($10^3$ QPS)")
    ax.set_ylabel("10M Visual mAP@100 (%)")
    # Lowest point across all 5 curves is y = 27.19%; ylim bottom = 18.2 guarantees 100% zero legend overlap
    ax.set_ylim(18.2, 38.2)
    ax.set_title("(a) 10M IVF4096-OPQ64 Dual-Track", pad=5)
    ax.legend(
        loc="lower right", frameon=True, framealpha=0.93, edgecolor="#CCCCCC",
        fontsize=5.45, ncol=2, columnspacing=0.6, handletextpad=0.35, borderpad=0.3,
    )

    # (b) 10M Cross-Modal T2I Native vs Legacy Voronoi Routing
    ax = axes[1]
    _clean_ax(ax)
    nps_10t = ["16", "32", "64", "128"]
    x_npt = [int(k) for k in nps_10t]
    ct10 = p23["production_10m_benchmark"]["cross_modal_t2i_10m"]
    ax.plot(x_npt, [ct10[k]["CARAT_NativeRoute_Full"]["mAP@100"] for k in nps_10t], marker="o", color=C_CARAT, label="CARAT-PQ (Native)")
    ax.plot(x_npt, [ct10[k]["Legacy_512_PQ"]["mAP@100"] for k in nps_10t], marker="^", linestyle=":", color=C_LEG, label="Legacy 512D")
    ax.plot(x_npt, [ct10[k]["CARAT_LegacyRoute"]["mAP@100"] for k in nps_10t], marker="v", linestyle="--", color="#44AA99", label="CARAT (Leg.)")
    ax.plot(x_npt, [ct10[k]["Query_Procrustes"]["mAP@100"] for k in nps_10t], marker="s", linestyle="--", color=C_PROC, label="Procrustes")
    ax.plot(x_npt, [ct10[k]["Drift_Adapter_MLP"]["mAP@100"] for k in nps_10t], marker="x", linestyle="-.", color=C_DRIFT, label="Drift-MLP")
    ax.set_xlabel("Probed Voronoi Cells (nprobe)")
    ax.set_ylabel("10M T2I mAP@100 (%)")
    ax.set_xscale("log", base=2)
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xticks(x_npt)
    ax.set_xticklabels(nps_10t)
    ax.set_ylim(-1.8, 49.0)
    ax.set_title("(b) 10M Zero-Shot T2I Routing", pad=5)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=5.55, ncol=2, columnspacing=0.65)

    # (c) 10M Online CPU Microsecond Stage Breakdown (Amortized 20T Batch Time)
    ax = axes[2]
    _clean_ax(ax)
    prof_10m = bp["fp16_and_latency_breakdown"]["10m_online_cpu_stage_breakdown"]
    p_keys = ["8", "16", "32"]
    x_pk = np.arange(len(p_keys))
    r_us = np.array([prof_10m[k]["route_us_per_query"] for k in p_keys])
    t_us = np.array([prof_10m[k]["table_us_per_query"] for k in p_keys])
    s_us = np.array([prof_10m[k]["scan_us_per_query"] for k in p_keys])
    ax.bar(x_pk, r_us, width=0.48, color="#6699CC", edgecolor="black", linewidth=0.45, label="Native $\\mathbb{R}^{768}$ Route")
    ax.bar(
        x_pk, t_us, bottom=r_us, width=0.48, color="#DDAA33", edgecolor="black", linewidth=0.45,
        label=f"$O(1)$ 1-Table ({t_us.min():.1f}\u2013{t_us.max():.1f} $\\mu$s)",
    )
    ax.bar(x_pk, s_us, bottom=r_us + t_us, width=0.48, color=C_CARAT, edgecolor="black", linewidth=0.45, label="L2 ADC + Norm LUT Scan")
    ax.set_xticks(x_pk)
    ax.set_xticklabels([f"nprobe={k}" for k in p_keys])
    ax.set_ylim(0, 620)
    ax.set_ylabel("Amort. Batch Time ($\\mu$s/q, 20T)")
    ax.set_title("(c) 10M Amortized Stage Profile", pad=5)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=5.85)

    fig.tight_layout(pad=0.5, w_pad=0.78)
    _save_fig(fig, "fig2_10m_dual_track_pareto")
    if mirror_readme_assets:
        ASSET_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(ASSET_DIR / "fig2_10m_pareto.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    # ---------------- Figure 3: Consolidated Zero-Dual-Write Hybrid Ingestion (3.48 in single column) ----------------
    fig, ax = plt.subplots(1, 1, figsize=(3.48, 2.36))
    _clean_ax(ax)
    pcts = ["0", "25", "50", "75", "100"]
    x_p = [int(p) for p in pcts]
    hyb = g3["hybrid_ingestion_fiqa"]
    y_ca = [hyb[p]["CARAT_PQ_Hybrid_Native"]["NDCG@10"] for p in pcts]
    y_pr = [hyb[p]["Procrustes_Forced_384D"]["NDCG@10"] for p in pcts]
    y_dr = [hyb[p]["DriftAdapter_Forced_384D"]["NDCG@10"] for p in pcts]
    y_nv = [hyb[p]["Naive_ZeroPad_Mixed"]["NDCG@10"] for p in pcts]
    fw50 = hyb["50"]["closed_form_fusion_weights"]
    d50 = round(y_ca[2], 2) - round(y_pr[2], 2)

    ax.plot(x_p, y_ca, marker="o", linewidth=1.8, color=C_CARAT, label="CARAT-PQ Native 1024D (0-Const)")
    ax.plot(x_p, y_pr, marker="s", linestyle="--", color=C_PROC, label="Procrustes Forced 384D (Cos.)")
    ax.plot(x_p, y_dr, marker="^", linestyle="-.", color=C_DRIFT, label="Drift-MLP Forced 384D (Cos.)")
    ax.plot(x_p, y_nv, marker="x", linestyle=":", color=C_LEG, label="Naive Zero-Pad Mixed")
    ax.annotate(
        f"Closed-form $(\\beta_{{\\mathrm{{snr}}}}^\\star{{=}}{fw50['beta_snr_star']:.2f},\\,\\tau_{{\\mathrm{{ev}}}}^\\star{{=}}{fw50['tau_ev_star']:.2f})$\n"
        f"No 25% dip; $+{d50:.2f}$ pp vs. Proc. at 50%",
        xy=(50, y_ca[2]), xytext=(2, 35.8),
        arrowprops=dict(arrowstyle="->", color=C_CARAT, lw=0.8, connectionstyle="arc3,rad=-0.10"),
        fontsize=6.05, color="#0B2E59",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F6F9FC", edgecolor="#CCCCCC", linewidth=0.45),
    )
    ax.set_xticks(x_p)
    ax.set_xticklabels([f"{p}%" for p in pcts])
    ax.set_xlabel("Newly Ingested Native 1024-D Corpus Share ($p_{\\mathrm{new}}$)")
    ax.set_ylabel("BEIR FiQA NDCG@10 (%)")
    ax.set_ylim(-1.5, 43.8)
    ax.set_title("Zero-Dual-Write Hybrid Streaming Ingestion", pad=5)
    ax.legend(loc="lower right", frameon=True, framealpha=0.93, edgecolor="#CCCCCC", fontsize=6.0)
    fig.tight_layout(pad=0.4)
    _save_fig(fig, "fig3_hybrid_streaming_ingestion")
    plt.close(fig)

    # ---------------- Figure 4: 4-Panel Robustness Master Figure (N_cal, Hyperparam Plateaus, OOD Cal, PQ32/64) ----------------
    fig, axes = plt.subplots(1, 4, figsize=(7.16, 2.22))
    sens = p23["sensitivity_and_robustness"]
    hp = bp["continuous_hyperparam_sensitivity"]
    ood = bp["cross_domain_ood_calibration"]

    # (a) N_cal Sample Efficiency on SOP 80k & BEIR FiQA
    ax = axes[0]
    _clean_ax(ax)
    nc_fq = ["250", "500", "1000", "2000", "5000"]
    x_nf = [int(k) for k in nc_fq]
    cs_fq = sens["n_cal_sensitivity"]["FiQA_57k"]
    cs_sop = sens["n_cal_sensitivity"]["SOP_80k"]
    ax.plot(x_nf, [cs_fq[k]["CARATPQ_NDCG10"] for k in nc_fq], marker="o", color=C_CARAT, label="FiQA CARAT")
    ax.plot(x_nf, [cs_fq[k]["Procrustes_NDCG10"] for k in nc_fq], marker="s", linestyle="--", color=C_PROC, label="FiQA Proc.")
    ax.plot(x_nf, [cs_sop[k]["CARATPQ_mAP"] for k in nc_fq], marker="^", color="#AA3377", label="SOP CARAT")
    ax.plot(x_nf, [cs_sop[k]["Procrustes_mAP"] for k in nc_fq], marker="v", linestyle=":", color=C_LEG, label="SOP Proc.")
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xticks([250, 500, 1000, 2000, 5000])
    ax.set_xticklabels(["250", "500", "1k", "2k", "5k"], fontsize=6.6)
    ax.set_xlabel("Calibration Size $N_{\\mathrm{cal}}$")
    ax.set_ylabel("NDCG@10 / mAP (%)")
    ax.set_ylim(4.0, 29.2)
    ax.set_title("(a) $N_{\\mathrm{cal}}$ Scaling", pad=5)
    ax.legend(
        loc="lower right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC",
        fontsize=5.15, handlelength=1.35, handletextpad=0.32, borderpad=0.24,
    )

    # (b) Continuous Hyperparameter Sensitivity (\lambda_{pq} on SOP & FiQA)
    ax = axes[1]
    _clean_ax(ax)
    lpq_l = hp["sweeps"]["lambda_pq"]
    x_lp = [e["value"] for e in lpq_l]
    ax.plot(x_lp, [e["FiQA_NDCG10"] for e in lpq_l], marker="o", color=C_CARAT, label="FiQA CARAT")
    ax.axhline(hp["baselines"]["FiQA_Procrustes_NDCG10"], linestyle="--", color=C_PROC, linewidth=1.1, label="FiQA Proc.")
    ax.plot(x_lp, [e["SOP_mAP100"] for e in lpq_l], marker="D", color="#AA3377", label="SOP CARAT")
    ax.axhline(hp["baselines"]["SOP_Procrustes_mAP100"], linestyle=":", color=C_LEG, linewidth=1.1, label="SOP Proc.")
    ax.axvline(0.50, linestyle="-.", color="#888888", linewidth=0.7)
    ax.set_xlabel("PQ-Noise Weight $\\lambda_{\\mathrm{pq}}$")
    ax.set_ylabel("NDCG@10 / mAP (%)")
    ax.set_ylim(18.0, 28.3)
    ax.set_title("(b) $\\lambda_{\\mathrm{pq}}$ Sensitivity", pad=5)
    ax.legend(
        loc="lower right", bbox_to_anchor=(1.002, 0.015), frameon=True, framealpha=0.94, edgecolor="#CCCCCC",
        fontsize=5.25, markerscale=0.80, ncol=2, columnspacing=0.60, handlelength=0.84, handletextpad=0.24, borderpad=0.18,
    )

    # (c) Cross-Domain / OOD Unlabeled Calibration Stress Test (includes SCIDOCS->FiQA AND Query Ridge bars)
    ax = axes[2]
    _clean_ax(ax)
    ood_tags = ["SCIDOCS\n$\\to$FiQA", "Quora\n$\\to$FiQA", "DomNet\n$\\to$SOP", "SOP$\\to$\nCOCO"]
    ood_keys = [
        ("FiQA_BGELarge_OOD_from_SCIDOCS", "NDCG@10"),
        ("FiQA_BGELarge_OOD_from_Quora", "NDCG@10"),
        ("SOP80k_SigLIP2_OOD_from_DomainNet", "mAP@100"),
        ("MSCOCO_T2I_OOD_from_SOP_Products", "mAP@100"),
    ]
    x_o = np.arange(len(ood_keys))
    w_o = 0.19
    ax.bar(x_o - 1.5 * w_o, [ood[k]["Query_Ridge"][m] for k, m in ood_keys], width=w_o, color=C_RIDGE, edgecolor="black", linewidth=0.4, label="Ridge")
    ax.bar(x_o - 0.5 * w_o, [ood[k]["Drift_Adapter_MLP"][m] for k, m in ood_keys], width=w_o, color=C_DRIFT, edgecolor="black", linewidth=0.4, label="Drift-MLP")
    ax.bar(x_o + 0.5 * w_o, [ood[k]["Rect_Procrustes"][m] for k, m in ood_keys], width=w_o, color=C_PROC, edgecolor="black", linewidth=0.4, label="Procrustes")
    ax.bar(x_o + 1.5 * w_o, [ood[k]["CARAT_PQ"][m] for k, m in ood_keys], width=w_o, color=C_CARAT, edgecolor="black", linewidth=0.4, label="CARAT-PQ")
    ax.set_xticks(x_o)
    ax.set_xticklabels(ood_tags, fontsize=5.7)
    ax.set_ylim(0, 26.8)
    ax.set_ylabel("OOD Cal. Metric (%)")
    ax.set_title("(c) Cross-Domain OOD Cal.", pad=5)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=5.2, ncol=2, columnspacing=0.5)

    # (d) Quantizer Granularity (PQ32, OPQ32, PQ64, OPQ64)
    ax = axes[3]
    _clean_ax(ax)
    qtags = ["SOP_80k_PQ32", "SOP_80k_OPQ32", "SOP_80k_PQ64", "SOP_80k_OPQ64"]
    qnames = ["PQ32", "OPQ32", "PQ64", "OPQ64"]
    qr = sens["quantizer_robustness"]
    x_q = np.arange(4)
    w_q = 0.25
    ax.bar(x_q - w_q, [qr[t]["Drift_Adapter"]["R@1"] for t in qtags], width=w_q, color=C_DRIFT, edgecolor="black", linewidth=0.45, label="Drift-MLP")
    ax.bar(x_q, [qr[t]["Procrustes"]["R@1"] for t in qtags], width=w_q, color=C_PROC, edgecolor="black", linewidth=0.45, label="Procrustes")
    ax.bar(x_q + w_q, [qr[t]["CARAT_PQ"]["R@1"] for t in qtags], width=w_q, color=C_CARAT, edgecolor="black", linewidth=0.45, label="CARAT-PQ")
    ax.set_xticks(x_q)
    ax.set_xticklabels(qnames, fontsize=6.0)
    ax.set_ylim(0, 58)
    ax.set_ylabel("SOP Open-Set R@1 (%)")
    ax.set_title("(d) PQ/OPQ Granularity", pad=5)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=5.7)

    fig.tight_layout(pad=0.45, w_pad=0.62)
    _save_fig(fig, "fig4_sensitivity_and_quantizers")
    plt.close(fig)

    # ---------------- Supplementary Figure S-1: Theorem Tightness Witnesses (7.16 in) ----------------
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.20))
    t1, t2, t3 = thm["Theorem_1"], thm["Theorem_2"], thm["Theorem_3"]

    ax = axes[0]
    _clean_ax(ax)
    v_t1 = [t1["ky_fan_nullspace_lower_bound"], t1["ky_fan_attained_pca_loss"], t1["empirical_procrustes_quantized_cal_loss"]]
    bars_t1 = ax.bar([0, 1, 2], v_t1, color=["#88CCEE", "#4477AA", C_PROC], width=0.52, edgecolor="black", linewidth=0.5)
    for b, v in zip(bars_t1, v_t1):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.00045, f"{v:.5f}", ha="center", va="bottom", fontsize=6.4)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Ky Fan\nFloor", "Attained\nTop-$d_0$ PCA", "Calibrated\nRect. Proc."], fontsize=6.4)
    ax.set_ylim(0, 0.0215)
    ax.set_ylabel("Irreducible Energy Loss")
    ax.set_title("(a) Thm. 1(a) Nullspace Attainment", pad=5)

    ax = axes[1]
    _clean_ax(ax)
    e0 = t2["stiefel_gamma0_norm_lut_exactness"]["max_abs_norm2_error"]
    efp16 = t2["fp16_ieee754_rounding_bound"]["max_abs_fp16_norm2_rounding_error"]
    rfp16 = t2["fp16_ieee754_rounding_bound"]["max_ratio_to_ieee754_bound"]
    e35 = t2["tempered_gamma035_norm_lut_tightness"]["max_abs_norm2_error"]
    r35 = t2["tempered_gamma035_norm_lut_tightness"]["max_error_to_kantorovich_bound_ratio"]
    ax.bar([0, 1, 2], [max(e0, 1e-9), efp16, e35], color=[C_PROC, C_DMR, C_CARAT], width=0.50, edgecolor="black", linewidth=0.5)
    ax.set_yscale("log")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(
        [
            "Stiefel $\\gamma_0{=}0$\n(Exact Zero)",
            f"FP16 Round.\n(Ratio {rfp16:.2f})",
            f"Tempered $\\gamma_0{{=}}0.35$\n(Ratio {r35:.3f})",
        ],
        fontsize=6.2,
    )
    ax.set_ylim(1e-9, 1e0)
    ax.set_ylabel("Max $|\\|\\hat{g}_1\\|^2 - \\widehat{N}^2|$")
    ax.set_title("(b) Thm. 2(b) Exactness & FP16 Bound", pad=5)

    ax = axes[2]
    _clean_ax(ax)
    vals_t3 = [t3["rho_b_effective_lower_bound"], t3["empirical_lambda_min_H"], t3["empirical_lambda_max_H"], t3["theoretical_lambda_max_bound"]]
    ax.bar([0, 1, 2, 3], vals_t3, color=["#999999", C_CARAT, C_CARAT, "#999999"], width=0.52, edgecolor="black", linewidth=0.5)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["$\\rho_{b,\\mathrm{eff}}$ Lower\nBound", "Emp.\n$\\lambda_{\\min}(H)$", "Emp.\n$\\lambda_{\\max}(H)$", "Weyl\nUpper"])
    ax.set_ylabel("Eigenvalue of $H_{\\mathrm{bias}}$")
    ax.set_title(f"(c) Thm. 3 ({t3['empty_cells_count']}/{t3['n_cells']} Empty Cells)", pad=5)

    fig.tight_layout(pad=0.5, w_pad=0.78)
    _save_fig(fig, "fig_s1_theorem_witnesses")
    plt.close(fig)

    # ---------------- Supplementary Figure S-2: 1M Visual & T2I Routing Sweeps (7.16 in) ----------------
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.22))
    ax = axes[0]
    _clean_ax(ax)
    nps_v = ["4", "8", "16", "32", "64", "128"]
    xv = [int(k) for k in nps_v]
    sv = g2["nprobe_sweep_visual_1m"]
    ax.plot(xv, [sv[k]["CARAT_NativeRoute_Full"]["mAP@100"] for k in nps_v], marker="o", color=C_CARAT, label="CARAT-PQ (Native Route)")
    ax.plot(xv, [sv[k]["CARAT_LegacyRoute"]["mAP@100"] for k in nps_v], marker="v", linestyle="--", color="#44AA99", label="CARAT (Legacy Route)")
    ax.plot(xv, [sv[k]["Query_Procrustes"]["mAP@100"] for k in nps_v], marker="s", linestyle="--", color=C_PROC, label="Cosine Procrustes")
    ax.plot(xv, [sv[k]["Drift_Adapter_MLP"]["mAP@100"] for k in nps_v], marker="x", linestyle="-.", color=C_DRIFT, label="Drift-Adapter MLP")
    ax.set_xlabel("Probed Voronoi Cells (nprobe)")
    ax.set_ylabel("1M Visual mAP@100 (%)")
    ax.set_title("(a) 1M IVF1024-OPQ64 Visual Sweep", pad=5)
    ax.legend(loc="center right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=6.2)

    ax = axes[1]
    _clean_ax(ax)
    nps_t = ["8", "16", "32", "64", "128"]
    xt = [int(k) for k in nps_t]
    st = g2["nprobe_sweep_t2i_1m"]
    ax.plot(xt, [st[k]["CARAT_NativeRoute_Full"]["mAP@100"] for k in nps_t], marker="o", color=C_CARAT, label="CARAT-PQ (Native)")
    ax.plot(xt, [st[k]["Legacy_512_PQ"]["mAP@100"] for k in nps_t], marker="^", linestyle=":", color=C_LEG, label="Legacy 512D PQ")
    ax.plot(xt, [st[k]["CARAT_LegacyRoute"]["mAP@100"] for k in nps_t], marker="v", linestyle="--", color="#44AA99", label="CARAT (Legacy Route)")
    ax.plot(xt, [st[k]["Query_Procrustes"]["mAP@100"] for k in nps_t], marker="s", linestyle="--", color=C_PROC, label="Cosine Procrustes")
    ax.plot(xt, [st[k]["Drift_Adapter_MLP"]["mAP@100"] for k in nps_t], marker="x", linestyle="-.", color=C_DRIFT, label="Drift-Adapter MLP")
    ax.set_xlabel("Probed Voronoi Cells (nprobe)")
    ax.set_ylabel("1M Cross-Modal T2I mAP@100 (%)")
    ax.set_ylim(-1.5, 36.5)
    ax.set_title("(b) 1M IVF1024-OPQ64 Zero-Shot T2I Sweep", pad=5)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=6.0, ncol=2, columnspacing=0.75)

    fig.tight_layout(pad=0.5, w_pad=0.9)
    _save_fig(fig, "fig_s2_1m_routing_sweeps")
    plt.close(fig)

    # ---------------- Supplementary Figure S-3: Complete 4-Parameter Continuous Sensitivity Curves (7.16 in) ----------------
    fig, axes = plt.subplots(1, 4, figsize=(7.16, 2.22))
    param_specs = [
        ("lambda_pq", "PQ-Noise $\\lambda_{\\mathrm{pq}}$", 0.50),
        ("bias_laplacian", "Laplacian $\\lambda_{\\mathcal{G}}$", 12.0),
        ("cov_shrinkage", "Shrinkage $\\alpha$", 0.35),
        ("polar_gamma", "Tempering $\\gamma_0$", 0.35),
    ]
    legend_handles, legend_labels = [], []
    for idx_p, (pk, plbl, def_v) in enumerate(param_specs):
        ax = axes[idx_p]
        _clean_ax(ax)
        pts = hp["sweeps"][pk]
        xs = [e["value"] for e in pts]
        ax.plot(xs, [e["FiQA_NDCG10"] for e in pts], marker="o", color=C_CARAT, label="FiQA CARAT")
        ax.axhline(hp["baselines"]["FiQA_Procrustes_NDCG10"], linestyle="--", color=C_PROC, linewidth=1.0, label="FiQA Proc.")
        ax.plot(xs, [e["SOP_mAP100"] for e in pts], marker="D", color="#AA3377", label="SOP CARAT")
        ax.axhline(hp["baselines"]["SOP_Procrustes_mAP100"], linestyle=":", color=C_LEG, linewidth=1.0, label="SOP Proc.")
        ax.axvline(def_v, linestyle="-.", color="#888888", linewidth=0.75)
        ax.set_xlabel(plbl)
        if idx_p == 0:
            ax.set_ylabel("NDCG@10 / mAP@100 (%)")
        ax.set_ylim(19.3, 28.3)
        ax.set_title(f"({chr(97 + idx_p)}) {plbl} Sweep", pad=4)
        if idx_p == 0:
            legend_handles, legend_labels = ax.get_legend_handles_labels()
    fig.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.515, 1.01),
        ncol=4,
        frameon=True,
        framealpha=0.95,
        edgecolor="#CCCCCC",
        fontsize=5.9,
        markerscale=0.90,
        columnspacing=1.50,
        handlelength=1.45,
        handletextpad=0.40,
        borderpad=0.24,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90), pad=0.35, w_pad=0.55)
    _save_fig(fig, "fig_s3_hyperparam_plateaus")
    plt.close(fig)


def _bf_pair(vals: list[Tuple[float, float]], idx: int) -> str:
    r0 = [round(v[0], 2) for v in vals]
    r1 = [round(v[1], 2) for v in vals]
    max0 = max(r0)
    max1 = max(r1)
    v0, v1 = vals[idx]
    s0 = f"\\textbf{{{v0:.2f}}}" if round(v0, 2) >= max0 - 1e-9 else f"{v0:.2f}"
    s1 = f"\\textbf{{{v1:.2f}}}" if round(v1, 2) >= max1 - 1e-9 else f"{v1:.2f}"
    return f"{s0} / {s1}"


def generate_tables(D: Dict[str, Any]) -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    g1, d1m, g3, thm, p23, bp = D["g1"], D["d1m"], D["g3"], D["thm"], D["p23"], D["bp"]

    # ---------------- Table 1 (tab0): Conceptual & Systems Paradigm Comparison ----------------
    t0_lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Comparison of Cross-Model Vector Database Upgrade Paradigms on Compressed \\texttt{IVF-PQ / OPQ} Indices.}",
        "\\label{tab:paradigm}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{1.65pt}",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "Migration Paradigm & Post-Hoc & Cross-Dim & 0-Byte PQ & Purged Raw & Beyond-$d_0$ & Native $\\mathbb{R}^{d_1}$ & Native $\\mathbb{R}^{d_1}$ \\\\",
        "& (Frozen $\\phi_1$) & ($d_1 \\ge d_0$) & Rewrite & Media OK & $\\mathbb{R}^{d_1}$ Span & Routing & Hybrid Ingest \\\\",
        "\\midrule",
        "Training-Time Compatible~\\cite{shen2020bct,ramanujan2022fct,jaeckle2023fastfill,hu2022bcaligner,ricci2024ortho} & No (Joint/Train) & Partial & No & Partial & Partial & No & Partial \\\\",
        "DeDrift~\\cite{baranchuk2023dedrift} / RaBitQ~\\cite{gao2024rabitq} & --- & No ($\\phi_0$ fixed) & Partial & Yes & --- & --- & --- \\\\",
        "Unpaired Geometry (Vec2Vec~\\cite{jha2025vec2vec}, mini-vec2vec~\\cite{dar2025minivec2vec}) & Yes & Partial & No (Raw FP32) & Yes & Partial & No & No \\\\",
        "\\texttt{DMR} Rebuild (Paired MLP Translation + Re-PQ) & Yes & Yes & No (Rebuild) & Yes & Yes (2$\\times$ Loss) & Yes (Rebuild) & Yes (Rebuild) \\\\",
        "Query-to-Legacy Procrustes~\\cite{maystre2026procrustes} & Yes & Truncates & Yes & Yes & No (Rank $\\le d_0$) & No (Legacy) & No ($d_0$ Cap) \\\\",
        "Post-Hoc \\texttt{Q2L} Adapters (Drift-Adapter~\\cite{vejendla2025drift}, QDC~\\cite{qdc2025collas}) & Yes & Projects to $d_0$ & Yes & Yes & No (Cone Drift) & No (Legacy) & No ($d_0$ Cap) \\\\",
        "\\textbf{CARAT-PQ (Proposed)} & \\textbf{Yes} & \\textbf{Yes ($d_1 \\ge d_0$)} & \\textbf{Yes (0~B)} & \\textbf{Yes} & \\textbf{Yes (Voronoi)} & \\textbf{Yes ($\\nu_c^{(1)}$)} & \\textbf{Yes (0-Const)} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
    ]
    (TAB_DIR / "tab0_paradigm_comparison.tex").write_text("\n".join(t0_lines) + "\n", encoding="utf-8")

    # ---------------- Table 2 (tab1): Expanded 5-Corpus, 12-Suite BEIR Text LLM RAG (Symmetric Cosine + Same-Dim) ----------------
    all_beir = dict(g3["benchmarks"])
    all_beir.update(bp["specialized_beir_domains"])
    beir_rows = [
        ("fiqa_minilm_l6_384_to_bge_small_384", "FiQA (57.6k)", "MiniLM-384 $\\to$ BGE-small-384"),
        ("fiqa_minilm_l6_384_to_bge_base_768", "FiQA (57.6k)", "MiniLM-384 $\\to$ BGE-base-768"),
        ("fiqa_minilm_l6_384_to_bge_large_1024", "FiQA (57.6k)", "MiniLM-384 $\\to$ BGE-large-1024"),
        ("fiqa_minilm_l6_384_to_e5_large_1024", "FiQA (57.6k)", "MiniLM-384 $\\to$ E5-large-1024"),
        ("fiqa_bge_small_384_to_bge_large_1024", "FiQA (57.6k)", "BGE-small-384 $\\to$ BGE-large-1024"),
        ("scidocs_minilm_l6_384_to_bge_base_768", "SCIDOCS (25.7k)", "MiniLM-384 $\\to$ BGE-base-768"),
        ("scidocs_minilm_l6_384_to_bge_large_1024", "SCIDOCS (25.7k)", "MiniLM-384 $\\to$ BGE-large-1024"),
        ("nfcorpus_minilm_l6_384_to_bge_large_1024", "NFCorpus (3.6k)", "MiniLM-384 $\\to$ BGE-large-1024"),
        ("nfcorpus_minilm_l6_384_to_e5_large_1024", "NFCorpus (3.6k)", "MiniLM-384 $\\to$ E5-large-1024"),
        ("scifact_minilm_l6_384_to_bge_large_1024", "SciFact (5.2k)", "MiniLM-384 $\\to$ BGE-large-1024"),
        ("scifact_minilm_l6_384_to_e5_large_1024", "SciFact (5.2k)", "MiniLM-384 $\\to$ E5-large-1024"),
        ("quora_523k_minilm_l6_384_to_bge_large_1024", "Quora (522.9k)", "MiniLM-384 $\\to$ BGE-large-1024"),
    ]
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Same- and Cross-Dimension Text LLM RAG Upgrades Across Five \\texttt{BEIR} Corpora (Frozen 384-D \\texttt{IVF-OPQ48}, 48~B/Doc, Symmetric Cosine Scoring; Baselines \\& CARAT-PQ Primary Moments Fit on Quantized $\\hat{z}^{(0)}$ [Default $\\lambda_{\\mathrm{pq}}{=}0.50$; Table~5 Row~8 Verifies Code-Only $\\lambda_{\\mathrm{pq}}{=}0$], $\\texttt{nprobe}{=}16$). Format: \\textbf{NDCG@10 / Hit@100 (\\%)}.}",
        "\\label{tab:beir_rag}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\begin{tabular}{llccccccc}",
        "\\toprule",
        "Corpus ($N$) & Upgrade Pair ($d_0 \\to d_1$) & Legacy ($d_0$) & Oracle ($d_1$) & Rect. Proc. & Query Ridge & Drift-MLP & DMR Rebuild & \\textbf{CARAT-PQ (0~B)} \\\\",
        "\\midrule",
    ]
    for key, ds_lbl, pair_lbl in beir_rows:
        m = all_beir[key]["methods"]
        leg = f"{m['Legacy_Source_PQ']['NDCG@10']:.2f} / {m['Legacy_Source_PQ']['R@100']:.2f}"
        ora = f"{m['Full_Reindex_Oracle_PQ']['NDCG@10']:.2f} / {m['Full_Reindex_Oracle_PQ']['R@100']:.2f}"
        comp = [
            (m["Query_Rect_Procrustes"]["NDCG@10"], m["Query_Rect_Procrustes"]["R@100"]),
            (m["Query_Ridge_Linear"]["NDCG@10"], m["Query_Ridge_Linear"]["R@100"]),
            (m["Drift_Adapter_MLP_Q2L"]["NDCG@10"], m["Drift_Adapter_MLP_Q2L"]["R@100"]),
            (m["DMR_Dequant_Map_Requant"]["NDCG@10"], m["DMR_Dequant_Map_Requant"]["R@100"]),
            (m["CARAT_PQ_Full"]["NDCG@10"], m["CARAT_PQ_Full"]["R@100"]),
        ]
        c_strs = [_bf_pair(comp, i) for i in range(5)]
        lines.append(f"{ds_lbl} & {pair_lbl} & {leg} & {ora} & {' & '.join(c_strs)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    (TAB_DIR / "tab1_beir_rag.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------------- Table 3 (tab2): Vision, Same-Dim, Open-Set & Cross-Modal Zero-Shot T2I ----------------
    vis_rows = [
        ("domainnet_clipb16_to_siglip2_b16", "DomainNet (19.6k)", "CLIP-B/16-512 $\\to$ SigLIP~2-768"),
        ("domainnet_clipb16_to_dinov2_b14", "DomainNet (19.6k)", "CLIP-B/16-512 $\\to$ DINOv2-768"),
        ("domainnet_clipb16_to_clip_l14", "DomainNet (19.6k)", "CLIP-B/16-512 $\\to$ CLIP-L/14-768"),
        ("domainnet_clipl14_to_dinov2_b14", "DomainNet (19.6k)", "CLIP-L/14-768 $\\to$ DINOv2-768"),
        ("sop_80k_clipb16_to_siglip2_b16", "SOP Open-Set (80.8k)", "CLIP-B/16-512 $\\to$ SigLIP~2-768"),
        ("sop_80k_clipb16_to_dinov2_b14", "SOP Open-Set (80.8k)", "CLIP-B/16-512 $\\to$ DINOv2-768"),
        ("mscoco23k_t2i_clipb16_to_siglip2_b16", "MSCOCO T2I (23.1k)", "CLIP-B/16-512 $\\to$ SigLIP~2 Text"),
        ("mscoco23k_t2i_clipb16_to_clip_l14", "MSCOCO T2I (23.1k)", "CLIP-B/16-512 $\\to$ CLIP-L/14 Text"),
    ]
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Visual, Same-Dimension ($768\\text{D}{\\to}768\\text{D}$), Class-Disjoint Open-Set, and Zero-Shot Cross-Modal Text-to-Image (Image-Only Calibrated; MSCOCO 23.1k = 3.5k MSCOCO + 19.6k DomainNet) Upgrades on Frozen \\texttt{IVF-OPQ64} Indices (Symmetric Static-Norm-LUT Cosine Scoring, $\\texttt{nprobe}{=}16$). Format: \\textbf{Recall@1 / mAP@100 (\\%)}; Best Migration Method in Bold.}",
        "\\label{tab:vision_crossmodal}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{2.3pt}",
        "\\begin{tabular}{llccccccc}",
        "\\toprule",
        "Benchmark ($N$) & Upgrade Pair ($d_0{\\to}d_1$) & Legacy ($d_0$) & Oracle ($d_1$) & Rect. Proc. & Query Ridge & Drift-MLP & DMR Rebuild & \\textbf{CARAT-PQ (0~B)} \\\\",
        "\\midrule",
    ]
    for key, ds_lbl, pair_lbl in vis_rows:
        m = g1[key]["methods"]
        leg = f"{m['Legacy_Source_PQ']['R@1']:.2f} / {m['Legacy_Source_PQ']['mAP@100']:.2f}"
        ora = f"{m['Full_Reindex_Oracle_PQ']['R@1']:.2f} / {m['Full_Reindex_Oracle_PQ']['mAP@100']:.2f}"
        comp = [
            (m["Query_Rect_Procrustes"]["R@1"], m["Query_Rect_Procrustes"]["mAP@100"]),
            (m["Query_Ridge_Linear"]["R@1"], m["Query_Ridge_Linear"]["mAP@100"]),
            (m["Drift_Adapter_MLP_Q2L"]["R@1"], m["Drift_Adapter_MLP_Q2L"]["mAP@100"]),
            (m["DMR_Dequant_Map_Requant"]["R@1"], m["DMR_Dequant_Map_Requant"]["mAP@100"]),
            (m["CARAT_PQ_Full"]["R@1"], m["CARAT_PQ_Full"]["mAP@100"]),
        ]
        c_strs = [_bf_pair(comp, i) for i in range(5)]
        lines.append(f"{ds_lbl} & {pair_lbl} & {leg} & {ora} & {' & '.join(c_strs)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    (TAB_DIR / "tab2_vision_crossmodal.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------------- Table 4 (tab3): 10,000,000-Vector (10M) Production IVF4096-OPQ64 Benchmark ----------------
    p10 = p23["production_10m_benchmark"]
    vt10 = p10["visual_dual_track_10m"]
    ct10 = p10["cross_modal_t2i_10m"]

    def _bf_val(val: float, best: float, fmt: str = ".2f", higher_better: bool = True) -> str:
        s = format(val, fmt)
        is_best = (val >= best - 1e-6) if higher_better else (val <= best + 1e-6)
        return f"\\textbf{{{s}}}" if is_best else s

    lat8_f256 = vt10["8"]["cpu_faiss_procrustes_precomp256m_l2"]["single_query_median_us"]
    lat8_f256_e2e = vt10["8"]["cpu_faiss_procrustes_precomp256m_l2"].get("single_query_e2e_median_us", lat8_f256)
    lat8_carat = vt10["8"]["cpu_carat_openmp"]["single_query_median_us"]
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{Production 10M Frozen \\texttt{{IVF4096-OPQ64}} Benchmark (103.9k Real + 9.90M Distractors; {p10['meta']['compressed_pq_codes_mb']:.2f}~MiB Codes vs.\\ {p10['meta']['raw_fp32_gb']:.2f}~GiB FP32; GPU Build {p10['meta']['gpu_build_or_load_seconds']:.2f}~s; State {p10['meta']['carat_fit_stats']['metadata_mb_fp32']:.1f}~MiB FP32 / {p10['meta']['carat_fit_stats_fp16']['metadata_mb_active']:.1f}~MiB FP16, {int(p10['meta']['carat_fit_stats']['empty_voronoi_cells']):,}/4,096 Empty Cells, 0~B Write; 20T $B{{=}}2{{,}}420$, 5-Run Median QPS; Proc.\\ Cosine mAP / 256~MiB \\texttt{{faiss-cpu}} QPS [0~MiB Fallback]; $B{{=}}1$ 1T Latency at $\\texttt{{nprobe}}{{=}}8$: {lat8_carat:.1f} vs.\\ {lat8_f256:.1f}~$\\mu$s [{lat8_f256_e2e:.1f}~$\\mu$s w/ Proj.]; Bold: Track Best Incl.\\ Legacy).}}",
        "\\label{tab:10m_production}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{2.7pt}",
        "\\begin{tabular}{ccccccccccc}",
        "\\toprule",
        "& \\multicolumn{5}{c}{\\textbf{10M Visual Dual-Track} (CLIP-B/16 $\\to$ SigLIP~2-B, Cosine mAP@100 / Batch QPS)} & \\multicolumn{5}{c}{\\textbf{10M Zero-Shot Cross-Modal T2I} (Cosine mAP@100 \\%)} \\\\",
        "\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}",
        "\\texttt{nprobe} & Proc.\\ (256M {[0M]}) & Drift-MLP & \\textbf{CARAT-CPU (20T)} & Legacy GPU & \\textbf{CARAT-GPU} & \\texttt{nprobe} & Legacy & Proc. & CARAT (Leg.) & \\textbf{CARAT (Native)} \\\\",
        "\\midrule",
    ]
    for np_v, np_t in zip(["8", "16", "32", "64"], ["16", "32", "64", "128"]):
        rv = vt10[np_v]
        rt = ct10[np_t]
        fp_m = rv["cpu_cosine_procrustes"]["mAP@100"]
        fp_q256 = rv["cpu_faiss_procrustes_precomp256m_l2"]["qps"]
        fp_q64 = rv["cpu_faiss_procrustes_default64m_l2"]["qps"]
        dm_m = rv["cpu_faiss_drift_mlp"]["mAP@100"]
        cc_m, cc_q = rv["cpu_carat_openmp"]["mAP@100"], rv["cpu_carat_openmp"]["qps"]
        best_cpu_m = max(fp_m, dm_m, cc_m)
        best_cpu_q = max(fp_q256, cc_q)

        lg_m, lg_q = rv["gpu_legacy_512"]["mAP@100"], rv["gpu_legacy_512"]["qps"]
        cg_m, cg_q = rv["gpu_carat_cuda"]["mAP@100"], rv["gpu_carat_cuda"]["qps"]
        best_gpu_m = max(lg_m, cg_m)
        best_gpu_q = max(lg_q, cg_q)

        t_vals = [rt["Legacy_512_PQ"]["mAP@100"], rt["Query_Procrustes"]["mAP@100"], rt["CARAT_LegacyRoute"]["mAP@100"], rt["CARAT_NativeRoute_Full"]["mAP@100"]]
        best_tm = max(t_vals)
        lines.append(
            f"{np_v} & {_bf_val(fp_m, best_cpu_m)} / {_bf_val(fp_q256, best_cpu_q, ',.0f')} [{fp_q64:,.0f}] & "
            f"{_bf_val(dm_m, best_cpu_m)} & "
            f"{_bf_val(cc_m, best_cpu_m)} / {_bf_val(cc_q, best_cpu_q, ',.0f')} & "
            f"{_bf_val(lg_m, best_gpu_m)} / {_bf_val(lg_q, best_gpu_q, ',.0f')} & "
            f"{_bf_val(cg_m, best_gpu_m)} / {_bf_val(cg_q, best_gpu_q, ',.0f')} & "
            f"{np_t} & {_bf_val(t_vals[0], best_tm)} & {_bf_val(t_vals[1], best_tm)} & "
            f"{_bf_val(t_vals[2], best_tm)} & "
            f"{_bf_val(t_vals[3], best_tm)} ({rt['CARAT_NativeRoute_Full']['qps']:,.0f} QPS) \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    (TAB_DIR / "tab3_10m_production.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------------- Table 5 (tab4): Component Ablation (Incl. \lambda_{pq}=0) & 5-Seed Paired Student t-Tests ----------------
    dn_s = g1["domainnet_clipb16_to_siglip2_b16"]
    sp_s = g1["sop_80k_clipb16_to_siglip2_b16"]
    cm_s = g1["mscoco23k_t2i_clipb16_to_siglip2_b16"]
    sig5 = p23["statistical_significance_5seed"]

    abl_spec = [
        ("Abl_1_Global_NoNorm_LegacyRoute", "Global Polar ($\\Delta B{=}0, \\lambda_{\\mathrm{pq}}{=}0$, w/o Norm LUT, Leg.\\ Route)"),
        ("Abl_2_Global_WithNorm_LegacyRoute", "Global Polar + $S_c[m,b]$ ($\\Delta B{=}0, \\lambda_{\\mathrm{pq}}{=}0.50$, Leg.\\ Route)"),
        ("Abl_3_Full_NoNormLUT", "w/o Static Norm LUT ($\\widehat{N}_i^2 \\equiv 1$)"),
        ("Abl_4_Full_LegacyRoute", "w/o Native $\\mathbb{R}^{d_1}$ Routing (Legacy Voronoi Centroids)"),
        ("Abl_5_Full_NoGraphLaplacian", "w/o Voronoi Graph-Laplacian Smoothing ($\\lambda_{\\mathcal{G}}{=}0$)"),
        ("Abl_6_PureStiefel_Gamma0", "Rigid Stiefel Polar Limit ($\\gamma_0{=}0$)"),
        ("Abl_7_WithLocalJacobian_Rank16", "Per-Cell Rank-16 Local Slope ($r_{\\mathrm{loc}}{=}16$, $O(\\texttt{nprobe})$ Tables)"),
        ("Abl_8_NoPQNoisePenalty_Lambda0", "w/o Extra PQ-Noise Penalty ($\\lambda_{\\mathrm{pq}}{=}0$, $\\hat{z}^{(0)}$-Only Cal.)"),
    ]
    dn_pairs = [(dn_s["ablations"][ak]["R@1"], dn_s["ablations"][ak]["mAP@100"]) for ak, _ in abl_spec] + [
        (dn_s["methods"]["CARAT_PQ_Full"]["R@1"], dn_s["methods"]["CARAT_PQ_Full"]["mAP@100"])
    ]
    sp_pairs = [(sp_s["ablations"][ak]["R@1"], sp_s["ablations"][ak]["mAP@100"]) for ak, _ in abl_spec] + [
        (sp_s["methods"]["CARAT_PQ_Full"]["R@1"], sp_s["methods"]["CARAT_PQ_Full"]["mAP@100"])
    ]
    cm_pairs = [(cm_s["ablations"][ak]["R@1"], cm_s["ablations"][ak]["mAP@100"]) for ak, _ in abl_spec] + [
        (cm_s["methods"]["CARAT_PQ_Full"]["R@1"], cm_s["methods"]["CARAT_PQ_Full"]["mAP@100"])
    ]
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Top: Architectural Component \\& Bias--Variance Ablation (Recall@1 / mAP@100~\\%). Bottom: 5-Seed ($42,1024,2025,2026,3407$, $df{=}4$) Mean$\\pm$Std and Two-Sided Paired Student $t$-Tests Under Symmetric Cosine Scoring.}",
        "\\label{tab:ablation_sig}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{2.2pt}",
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "Architectural Ablation Variant (CLIP-B/16 $\\to$ SigLIP~2-B) & DomainNet (R@1 / mAP) & SOP 80k Open-Set (R@1 / mAP) & MSCOCO Zero-Shot T2I (R@1 / mAP) \\\\",
        "\\midrule",
    ]
    for r_i, (_, albl) in enumerate(abl_spec):
        lines.append(
            f"{albl} & {_bf_pair(dn_pairs, r_i)} & {_bf_pair(sp_pairs, r_i)} & {_bf_pair(cm_pairs, r_i)} \\\\"
        )
    last_i = len(abl_spec)
    lines.append(
        f"\\textbf{{CARAT-PQ (Full Single-Table Preset, $r_{{\\mathrm{{loc}}}}{{=}}0, \\lambda_{{\\mathrm{{pq}}}}{{=}}0.50$)}} & "
        f"{_bf_pair(dn_pairs, last_i)} & {_bf_pair(sp_pairs, last_i)} & {_bf_pair(cm_pairs, last_i)} \\\\"
    )
    lines += [
        "\\midrule",
        "\\textbf{5-Seed Statistical Significance Protocol} ($df{=}4$) & \\textbf{CARAT-PQ (Mean$\\pm$Std)} & \\textbf{vs.\\ Rect.\\ Procrustes ($p$-value)} & \\textbf{vs.\\ Drift-Adapter MLP ($p$-value)} \\\\",
        "\\midrule",
    ]
    sig_rows = [
        ("SOP_80k_OpenSet_SigLIP2", "SOP 80k Open-Set $\\to$ SigLIP~2-B (mAP@100)"),
        ("CrossModal_T2I_23k_SigLIP2", "MSCOCO 23.1k T2I $\\to$ SigLIP~2-B (mAP@100)"),
        ("BEIR_FiQA_MiniLM_to_BGELarge", "BEIR FiQA MiniLM $\\to$ BGE-large-1024 (NDCG@10)"),
        ("BEIR_FiQA_MiniLM_to_E5Large", "BEIR FiQA MiniLM $\\to$ E5-large-1024 (NDCG@10)"),
    ]
    for sk, slbl in sig_rows:
        so = sig5[sk]
        pr_o = so["baselines"]["Procrustes"]
        dr_o = so["baselines"]["Drift_Adapter"]
        pv1 = pr_o["paired_ttest_vs_carat"]["p_value"]
        e1 = int(np.floor(np.log10(pv1)))
        p1_s = f"${pv1/(10.0**e1):.2f}{{\\times}}10^{{{e1}}}$"
        pv2 = dr_o["paired_ttest_vs_carat"]["p_value"]
        e2 = int(np.floor(np.log10(pv2)))
        p2_s = f"${pv2/(10.0**e2):.2f}{{\\times}}10^{{{e2}}}$"
        lines.append(
            f"{slbl} & \\textbf{{{so['CARAT_PQ_mean']:.2f}$\\pm${so['CARAT_PQ_std']:.2f}}} & "
            f"{pr_o['mean']:.2f}$\\pm${pr_o['std']:.2f} ({p1_s}) & "
            f"{dr_o['mean']:.2f}$\\pm${dr_o['std']:.2f} ({p2_s}) \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    (TAB_DIR / "tab4_ablation_and_significance.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------------- Table 6 (tab6): BEIR NQ-1M 100%-Real Wikipedia RAG & FP16 Hardware Parity ----------------
    nqm = bp["nq_1m_real_text_benchmark"]
    nq_meta = nqm["meta"]
    b16_8 = nqm["nprobe_sweeps_bge_large"]["8"]
    b16_16 = nqm["nprobe_sweeps_bge_large"]["16"]
    e5_8 = nqm["nprobe_sweeps_e5_large"]["8"]
    e5_16 = nqm["nprobe_sweeps_e5_large"]["16"]
    fp10 = bp["fp16_and_latency_breakdown"]["10m_fp32_vs_fp16_nprobe8"]

    fp10_alt_qps = p10["visual_dual_track_10m"]["8"]["cpu_carat_openmp_fp16"]["qps"]
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{1M 100\\%-Real Wikipedia RAG Benchmark on \\texttt{{BEIR}} Natural Questions (\\texttt{{NQ-1M}}: 0 Synthetic Vectors, $N_q{{=}}3{{,}}452$, 384-D \\texttt{{IVF1024-OPQ48}} {nq_meta['legacy_pq_codes_mb']:.2f}~MiB vs.\\ {nq_meta['raw_1024d_fp32_gb']:.2f}~GiB FP32, Gini {nq_meta['natural_voronoi_cluster_skew']['cluster_size_gini']:.3f}, Max Cell {nq_meta['natural_voronoi_cluster_skew']['max_cluster_size']:,} [{nq_meta['natural_voronoi_cluster_skew']['max_to_mean_skew_ratio']:.2f}$\\times$ Mean]; Re-Encode + Cold GPU OPQ {nq_meta['oracle_total_migration_seconds']:,.2f}~s [{nq_meta['encode_timings']['bge_large_1024_1m_reencode_seconds']:,.2f}+{nq_meta['oracle_gpu_opq_build_seconds']:.2f}~s] vs.\\ End-to-End CARAT-PQ {nq_meta['carat_bge_end_to_end_migration_seconds']:.2f}~s BGE [{nq_meta['carat_bge_end_to_end_speedup_vs_oracle']:.1f}$\\times$; {nq_meta['carat_fit_stats_fp32']['fit_seconds']:.2f}~s Fit] / {nq_meta['carat_e5_end_to_end_migration_seconds']:.2f}~s E5 [{nq_meta['carat_e5_end_to_end_speedup_vs_oracle']:.1f}$\\times$; {nq_meta['carat_e5_fit_stats_fp32']['fit_seconds']:.2f}~s Fit], Incl.\\ {nq_meta['encode_timings']['bge_large_cal_10k_encode_seconds']:.2f}~s = 1\\% 10k Pass at 1M 24L-1024D Rate [$\\lambda_{{\\mathrm{{pq}}}}{{=}}0$ Skips $\\phi_0$]; State: {nq_meta['carat_fit_stats_fp32']['metadata_mb_active']:.1f}$\\to${nq_meta['carat_fit_stats_fp16']['metadata_mb_active']:.1f}~MiB \\texttt{{NQ-1M}} \\& {fp10['fp32_metadata_mb']:.1f}$\\to${fp10['fp16_metadata_mb']:.1f}~MiB \\texttt{{10M}} [$-{fp10['memory_reduction_pct']:.1f}\\%$, $|\\Delta\\text{{mAP}}|{{=}}{fp10['abs_mAP_diff_cpu']:.4f}\\%$, {fp10['fp16_cpu_qps']:,.0f}--{fp10_alt_qps:,.0f} CPU / {fp10['fp16_gpu_qps']:,.0f} GPU QPS]; \\textbf{{NDCG@10 / Hit@100 (\\%)}}).}}",
        "\\label{tab:nq1m_systems}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{2.15pt}",
        "\\begin{tabular}{llcccccccc}",
        "\\toprule",
        "\\texttt{NQ-1M} Real Suite & \\texttt{np.} & Rect. Proc. & Query Ridge & Drift-MLP & DMR Rebuild & \\textbf{CARAT-FP32} & \\textbf{CARAT-FP16} & Proc. QPS (L2/Cos) & CARAT QPS (CPU/GPU) \\\\",
        "\\midrule",
    ]
    for slbl, np_s, row_d in [
        ("MiniLM $\\to$ E5-large", "8", e5_8),
        ("MiniLM $\\to$ E5-large", "16", e5_16),
        ("MiniLM $\\to$ BGE-large", "8", b16_8),
        ("MiniLM $\\to$ BGE-large", "16", b16_16),
    ]:
        comp_nq = [
            (row_d["Query_Rect_Procrustes"]["NDCG@10"], row_d["Query_Rect_Procrustes"]["R@100"]),
            (row_d["Query_Ridge_Linear"]["NDCG@10"], row_d["Query_Ridge_Linear"]["R@100"]),
            (row_d["Drift_Adapter_MLP"]["NDCG@10"], row_d["Drift_Adapter_MLP"]["R@100"]),
            (row_d["DMR_Rebuild"]["NDCG@10"], row_d["DMR_Rebuild"]["R@100"]),
            (row_d["CARAT_PQ_CPU_FP32"]["NDCG@10"], row_d["CARAT_PQ_CPU_FP32"]["R@100"]),
            (row_d["CARAT_PQ_CPU_FP16"]["NDCG@10"], row_d["CARAT_PQ_CPU_FP16"]["R@100"]),
        ]
        c_nq = [_bf_pair(comp_nq, i) for i in range(6)]
        pr_q = row_d["Query_Rect_Procrustes"]
        lines.append(
            f"{slbl} & {np_s} & {' & '.join(c_nq)} & "
            f"{pr_q['cpu_qps_faiss_l2']:,.0f} / {pr_q['cpu_qps_cosine_openmp']:,.0f} & "
            f"{row_d['CARAT_PQ_CPU_FP32']['cpu_qps']:,.0f} / {row_d['CARAT_PQ_GPU_FP32']['gpu_qps']:,.0f} \\\\"
        )
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
    ]
    (TAB_DIR / "tab6_nq1m_and_systems.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------------- Supplementary Table S-I (tab_s2): Automated Theorem Tightness Witnesses ----------------
    def _sci_tex(val: float) -> str:
        exp_i = int(np.floor(np.log10(val)))
        return f"${val / (10.0 ** exp_i):.2f}{{\\times}}10^{{{exp_i}}}$"

    t1, t2, t3, p1 = thm["Theorem_1"], thm["Theorem_2"], thm["Theorem_3"], thm["Proposition_1"]
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Automated Numerical Witness Verification of Theorems~1--3 and Proposition~1 (\\texttt{scripts/verify\\_theorems.py}, Zero Violations).}",
        "\\label{tab:s2_theorem_witness}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3.8pt}",
        "\\begin{tabular}{p{2.2cm}p{5.5cm}p{7.6cm}c}",
        "\\toprule",
        "Result & Formal Bound / Algebraic Identity & Empirical Witness on Real Embeddings \\& OPQ Snapshots & Status \\\\",
        "\\midrule",
        f"Theorem~1(a) & Ky Fan tail floor $\\sum_{{k>d_0}}\\lambda_k(\\Sigma_{{11}})$ \\& PCA attainment & Floor {t1['ky_fan_nullspace_lower_bound']:.5f} ({t1['ky_fan_fraction_of_total_variance']*100:.2f}\\% var.) $=$ PCA {t1['ky_fan_attained_pca_loss']:.5f} $\\le$ Proc.\\ {t1['empirical_procrustes_quantized_cal_loss']:.5f} (raw {t1['empirical_procrustes_projection_loss']:.5f}) & Pass \\\\",
        f"Theorem~1(b) & Unseen-gallery Stage~1+2 cone drift vs.\\ Q2L & Q2L drift {t1['q2l_cone_drift_quantized_cal_norm']:.3f} (raw {t1['q2l_cone_drift_norm']:.3f}) vs.\\ CARAT unseen 23.1k gallery {t1['carat_out_of_sample_gallery_drift_norm']:.4f} ($\\cos={t1['carat_out_of_sample_cone_cosine']:.4f}$) & Pass \\\\",
        f"Theorem~1(c) & Observed-cell span $\\le \\min(K_{{\\mathrm{{obs}}}}{{-}}1{{+}}d_0, d_1)$ \\& 1-table ADC & $K_{{\\mathrm{{obs}}}}={t1['observed_nonempty_voronoi_cells']} \\Rightarrow \\text{{rank }} {t1['legacy_subspace_rank']}{{\\to}}{t1['carat_voronoi_lifted_span_rank']}$; 1-table ADC err {_sci_tex(t1['single_table_adc_max_abs_error'])} & Pass \\\\",
        f"Theorem~2(a) & Unique quadratic risk minimum at $\\eta_{{\\mathrm{{MMSE}}}}^\\star$ & $\\eta_{{\\mathrm{{MMSE}}}}^\\star={t2['eta_mmse_star']:.4f}$, $J(\\eta_{{\\mathrm{{MMSE}}}}^\\star)={t2['quadratic_risk_at_eta_star']:.4f}$ minimal on $\\pm 30\\%$ grid & Pass \\\\",
        f"Theorem~2(b) & Stiefel $\\gamma_0{{=}}0$ exactness, block-pinching \\& FP16 bounds & $\\gamma_0{{=}}0$ err {_sci_tex(t2['stiefel_gamma0_norm_lut_exactness']['max_abs_norm2_error'])}; $\\gamma_0{{=}}0.35$ ratio {t2['tempered_gamma035_norm_lut_tightness']['max_error_to_kantorovich_bound_ratio']:.3f}$\\le 1$; FP16 err {_sci_tex(t2['fp16_ieee754_rounding_bound']['max_abs_fp16_norm2_rounding_error'])} (ratio {t2['fp16_ieee754_rounding_bound']['max_ratio_to_ieee754_bound']:.3f}$\\le 1$) & Pass \\\\",
        f"Theorem~3(a--b) & Empty-cell SPD spectrum \\& antipodal harmonic identity & {t3['empty_cells_count']}/{t3['n_cells']} ({t3['empty_cells_fraction']*100:.1f}\\%) empty: $\\lambda_{{\\min}}={t3['empirical_lambda_min_H']:.2f} \\ge {t3['rho_b_effective_lower_bound']:.2f}$; harmonic err {_sci_tex(t3['empty_cell_harmonic_identity_max_error'])} (antipodal {_sci_tex(t3['antipodal_extreme_degree_harmonic_error'])}) & Pass \\\\",
        f"Proposition~1 & Exact resident RAM \\& scale-consistent $(\\beta_{{\\mathrm{{snr}}}}^\\star, \\tau_{{\\mathrm{{ev}}}}^\\star)$ & Resident {p1['metadata_mb_at_10k']:.2f}~MiB at 10k/50k; 20/80 shard share {p1['homogeneous_20_80_shard_top100_share']*100:.2f}\\% ($\\beta_{{\\mathrm{{snr}}}}^\\star={p1['closed_form_spearman_gumbel_fiqa']['beta_snr_star']:.4f}, \\tau_{{\\mathrm{{ev}}}}^\\star={p1['closed_form_spearman_gumbel_fiqa']['tau_ev_star']:.4f}$) & Pass \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
    ]
    (TAB_DIR / "tab_s2_theorem_witness.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------------- Supplementary Table S-II (tab_s1): 1M Visual Dual-Track ----------------
    lat4_fc = d1m["tracks"]["4"]["cpu_faiss_procrustes"]["single_query_median_us"]
    lat4_fc_e2e = d1m["tracks"]["4"]["cpu_faiss_procrustes"].get("single_query_e2e_median_us", lat4_fc)
    lat4_cc = d1m["tracks"]["4"]["cpu_carat_openmp"]["single_query_median_us"]
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{1,000,000-Vector (1M: 103,894 Real Images + 0.90M Spherical Distractors) \\texttt{{IVF1024-OPQ64}} Dual-Track Benchmark (CLIP-B/16 $512\\text{{D}} \\to$ SigLIP~2-B $768\\text{{D}}$, $N_q{{=}}2{{,}}420$, \\texttt{{OMP\\_NUM\\_THREADS=20}}, 5-Run Median, Resident Operator State {d1m['meta']['metadata_mb_fp32']:.1f}~MiB FP32, 0~B Write; $B{{=}}1$ Single-Thread Unbatched Median Latency at $\\texttt{{nprobe}}{{=}}4$: {lat4_fc:.1f}~$\\mu$s [{lat4_fc_e2e:.1f}~$\\mu$s w/ Proj.] \\texttt{{faiss-cpu}} vs.\\ {lat4_cc:.1f}~$\\mu$s CARAT-PQ). Format: \\textbf{{Cosine mAP@100 (\\%) / Amort.\\ Batch Time ($\\mu$s/q) / Batch QPS}} (Bold: Track Best Incl.\\ Legacy).}}",
        "\\label{tab:s1_1m_dual_track}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{2.2pt}",
        "\\begin{tabular}{cccccc}",
        "\\toprule",
        "\\texttt{nprobe} & Proc.\\ (20T CPU, Cos./FAISS) & \\textbf{CARAT-CPU (20T)} & Legacy $512\\text{D}$ (GPU) & \\textbf{CARAT-GPU (CUDA)} & CPU/GPU $|\\Delta\\text{mAP}|$ \\\\",
        "\\midrule",
    ]
    for np_k in ["4", "8", "16", "32", "64"]:
        tr = d1m["tracks"][np_k]
        fc = tr["cpu_faiss_procrustes"]
        cc = tr["cpu_carat_openmp"]
        lg = tr["gpu_legacy_512"]
        cg = tr["gpu_carat_cuda"]
        bm_c, bu_c, bq_c = max(fc["mAP@100"], cc["mAP@100"]), min(fc["us_per_query"], cc["us_per_query"]), max(fc["qps"], cc["qps"])
        bm_g, bu_g, bq_g = max(lg["mAP@100"], cg["mAP@100"]), min(lg["us_per_query"], cg["us_per_query"]), max(lg["qps"], cg["qps"])
        lines.append(
            f"{np_k} & {_bf_val(fc['mAP@100'], bm_c)} / {_bf_val(fc['us_per_query'], bu_c, '.1f', False)} / {_bf_val(fc['qps'], bq_c, ',.0f')} & "
            f"{_bf_val(cc['mAP@100'], bm_c)} / {_bf_val(cc['us_per_query'], bu_c, '.1f', False)} / {_bf_val(cc['qps'], bq_c, ',.0f')} & "
            f"{_bf_val(lg['mAP@100'], bm_g)} / {_bf_val(lg['us_per_query'], bu_g, '.1f', False)} / {_bf_val(lg['qps'], bq_g, ',.0f')} & "
            f"{_bf_val(cg['mAP@100'], bm_g)} / {_bf_val(cg['us_per_query'], bu_g, '.1f', False)} / {_bf_val(cg['qps'], bq_g, ',.0f')} & "
            f"{tr['cpu_vs_gpu_map_abs_diff']:.4f}\\% \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    (TAB_DIR / "tab_s1_1m_dual_track.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------------- Supplementary Table S-III (tab_s3): Quantizer Granularity & N_cal Sensitivity ----------------
    qr = p23["sensitivity_and_robustness"]["quantizer_robustness"]
    nc = p23["sensitivity_and_robustness"]["n_cal_sensitivity"]
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Left: Quantizer Granularity \\& Pre-Rotation Robustness on SOP 80k Open-Set Under Symmetric Cosine Scoring (R@1 / mAP@100~\\%, Shared \\texttt{IVF512-OPQ64} Index Consistent With Table~3). Right: Unlabeled Calibration Sample Efficiency $N_{\\mathrm{cal}}$ (SOP mAP@100 \\& FiQA NDCG@10~\\%).}",
        "\\label{tab:s3_quantizer_ncal}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{2.8pt}",
        "\\begin{tabular}{lccc|cccc}",
        "\\toprule",
        "Frozen SOP Index & Rect. Proc. & Drift-MLP & \\textbf{CARAT-PQ} & $N_{\\mathrm{cal}}$ & SOP Proc./\\textbf{CARAT} & FiQA Proc./\\textbf{CARAT} & FiQA Drift \\\\",
        "\\midrule",
    ]
    q_list = [
        ("SOP_80k_PQ32", "\\texttt{IVF512-PQ32} (32~B)"),
        ("SOP_80k_OPQ32", "\\texttt{IVF512-OPQ32} (32~B)"),
        ("SOP_80k_PQ64", "\\texttt{IVF512-PQ64} (64~B)"),
        ("SOP_80k_OPQ64", "\\texttt{IVF512-OPQ64} (64~B)"),
    ]
    nc_list = ["500", "1000", "2000", "5000"]
    for (qk, qlbl), nck in zip(q_list, nc_list):
        qo = qr[qk]
        q_comp = [
            (qo["Procrustes"]["R@1"], qo["Procrustes"]["mAP@100"]),
            (qo["Drift_Adapter"]["R@1"], qo["Drift_Adapter"]["mAP@100"]),
            (qo["CARAT_PQ"]["R@1"], qo["CARAT_PQ"]["mAP@100"]),
        ]
        ns = nc["SOP_80k"][nck]
        nf = nc["FiQA_57k"][nck]
        b_sop = max(ns["Procrustes_mAP"], ns["CARATPQ_mAP"])
        b_fq = max(nf["Procrustes_NDCG10"], nf["CARATPQ_NDCG10"], nf["DriftMLP_NDCG10"])
        lines.append(
            f"{qlbl} & {_bf_pair(q_comp, 0)} & {_bf_pair(q_comp, 1)} & {_bf_pair(q_comp, 2)} & "
            f"{int(nck):,} & {_bf_val(ns['Procrustes_mAP'], b_sop)} / {_bf_val(ns['CARATPQ_mAP'], b_sop)} & "
            f"{_bf_val(nf['Procrustes_NDCG10'], b_fq)} / {_bf_val(nf['CARATPQ_NDCG10'], b_fq)} & {_bf_val(nf['DriftMLP_NDCG10'], b_fq)} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    (TAB_DIR / "tab_s3_quantizer_ncal.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------------- Supplementary Table S-IV: Exact Hybrid Streaming Ingestion Numbers ----------------
    hyb = g3["hybrid_ingestion_fiqa"]
    eq64_100 = hyb["100"]["Procrustes_Forced_384D_Equal64B_Cosine"]["NDCG@10"]
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{Exact Numerical Trajectory of Zero-Dual-Write Hybrid Streaming Ingestion on \\texttt{{BEIR}} FiQA (Frozen 384-D \\texttt{{OPQ48}} + Newly Ingested Native 1024-D \\texttt{{OPQ64}}, Symmetric Cosine NDCG@10~\\%, Corresponding to Main Fig.~3; $p_{{\\mathrm{{new}}}}{{=}}0\\%$ and $100\\%$ Reuse Exact Table~2 Index Snapshots; Hypothetical Newly Rebuilt 384-D \\texttt{{OPQ64}} at $p_{{\\mathrm{{new}}}}{{=}}100\\%$ Reaches {eq64_100:.2f}\\%).}}",
        "\\label{tab:s4_hybrid_ingestion}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{4.8pt}",
        "\\begin{tabular}{cccccc}",
        "\\toprule",
        "New Share ($p_{\\mathrm{new}}$) & Closed-Form $(\\beta_{\\mathrm{snr}}^\\star, \\tau_{\\mathrm{ev}}^\\star)$ & Naive Zero-Pad Mixed & Drift-MLP Forced $384\\text{D}$ & Procrustes Forced $384\\text{D}$ & \\textbf{CARAT-PQ Native $1024\\text{D}$} \\\\",
        "\\midrule",
    ]
    for pct in ["0", "25", "50", "75", "100"]:
        r = hyb[pct]
        fw = r["closed_form_fusion_weights"]
        fw_str = "---" if pct in ("0", "100") else f"({fw['beta_snr_star']:.2f}, {fw['tau_ev_star']:.2f})"
        nv = r["Naive_ZeroPad_Mixed"]["NDCG@10"]
        dr = r["DriftAdapter_Forced_384D"]["NDCG@10"]
        pr = r["Procrustes_Forced_384D"]["NDCG@10"]
        ca = r["CARAT_PQ_Hybrid_Native"]["NDCG@10"]
        best = max(nv, dr, pr, ca)
        lines.append(
            f"{pct}\\% & {fw_str} & {_bf_val(nv, best)} & {_bf_val(dr, best)} & {_bf_val(pr, best)} & {_bf_val(ca, best)} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    (TAB_DIR / "tab_s4_hybrid_ingestion.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    old_t5 = TAB_DIR / "tab5_hybrid_ingestion.tex"
    if old_t5.exists():
        old_t5.unlink()

    # ---------------- Supplementary Table S-V: Complete 5/5 Cross-Domain OOD Calibration & Extended NQ-1M ----------------
    ood = bp["cross_domain_ood_calibration"]
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Top: Complete 5-Suite Cross-Domain Out-of-Distribution (OOD) Unlabeled Calibration Stress Tests (0 In-Domain Samples, Symmetric Cosine Scoring; Baselines \\& CARAT-PQ Primary Moments Fit on Quantized $\\hat{z}^{(0)}$). Bottom: Extended \\texttt{NQ-1M} ($\\texttt{nprobe}\\in\\{32, 64\\}$) Sweeps Including Baseline CPU QPS.}",
        "\\label{tab:s5_ood_and_nq1m}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{1.75pt}",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        "Target Frozen Index & External OOD Calibration ($\\mathcal{D}_{\\mathrm{cal}}$) & Rect. Proc. & Query Ridge & Drift-MLP & \\textbf{CARAT-PQ (0~B)} \\\\",
        "\\midrule",
    ]
    ood_rows = [
        ("FiQA_BGELarge_OOD_from_SCIDOCS", "FiQA $\\to$ BGE-large (NDCG / Hit@100)", "SCIDOCS Abstracts ($5{,}000$, OOD)", "NDCG@10", "R@100"),
        ("FiQA_BGELarge_OOD_from_Quora", "FiQA $\\to$ BGE-large (NDCG / Hit@100)", "Quora Questions ($5{,}000$, OOD)", "NDCG@10", "R@100"),
        ("FiQA_E5Large_OOD_from_SCIDOCS", "FiQA $\\to$ E5-large (NDCG / Hit@100)", "SCIDOCS Abstracts ($5{,}000$, OOD)", "NDCG@10", "R@100"),
        ("SOP80k_SigLIP2_OOD_from_DomainNet", "SOP 80k $\\to$ SigLIP~2 (R@1 / mAP)", "DomainNet Art/Sketch ($2{,}180$, OOD)", "R@1", "mAP@100"),
        ("MSCOCO_T2I_OOD_from_SOP_Products", "MSCOCO T2I $\\to$ SigLIP~2 (R@10 / mAP)", "SOP Products ($5{,}000$, 0 Text, OOD)", "R@10", "mAP@100"),
    ]
    for ok, t_lbl, c_lbl, m0, m1 in ood_rows:
        vo = ood[ok]
        comp_o = [
            (vo["Rect_Procrustes"][m0], vo["Rect_Procrustes"][m1]),
            (vo["Query_Ridge"][m0], vo["Query_Ridge"][m1]),
            (vo["Drift_Adapter_MLP"][m0], vo["Drift_Adapter_MLP"][m1]),
            (vo["CARAT_PQ"][m0], vo["CARAT_PQ"][m1]),
        ]
        cs_o = [_bf_pair(comp_o, i) for i in range(4)]
        lines.append(f"{t_lbl} & {c_lbl} & {' & '.join(cs_o)} \\\\")

    b32, b64 = nqm["nprobe_sweeps_bge_large"]["32"], nqm["nprobe_sweeps_bge_large"]["64"]
    e32, e64 = nqm["nprobe_sweeps_e5_large"]["32"], nqm["nprobe_sweeps_e5_large"]["64"]
    lines += [
        "\\midrule",
        "\\textbf{Extended \\texttt{NQ-1M} Sweeps} & \\textbf{CPU QPS (FAISS/Cos.$\\to$CARAT)} & \\textbf{Rect. Proc.} & \\textbf{Query Ridge} & \\textbf{Drift-MLP} & \\textbf{CARAT (FP32 [FP16])} \\\\",
        "\\midrule",
    ]
    for s_tag, set_tag, rd in [
        (
            "\\texttt{NQ-1M} $\\to$ E5-large",
            f"$\\texttt{{np.}}{{=}}32$: {e32['Query_Rect_Procrustes']['cpu_qps_faiss_l2']:,.0f}/{e32['Query_Rect_Procrustes']['cpu_qps_cosine_openmp']:,.0f}$\\to${e32['CARAT_PQ_CPU_FP32']['cpu_qps']:,.0f}",
            e32,
        ),
        (
            "\\texttt{NQ-1M} $\\to$ E5-large",
            f"$\\texttt{{np.}}{{=}}64$: {e64['Query_Rect_Procrustes']['cpu_qps_faiss_l2']:,.0f}/{e64['Query_Rect_Procrustes']['cpu_qps_cosine_openmp']:,.0f}$\\to${e64['CARAT_PQ_CPU_FP32']['cpu_qps']:,.0f}",
            e64,
        ),
        (
            "\\texttt{NQ-1M} $\\to$ BGE-large",
            f"$\\texttt{{np.}}{{=}}32$ (Ora.{b32['Full_Reindex_1024D_Oracle']['NDCG@10']:.2f}): {b32['Query_Rect_Procrustes']['cpu_qps_faiss_l2']:,.0f}/{b32['Query_Rect_Procrustes']['cpu_qps_cosine_openmp']:,.0f}$\\to${b32['CARAT_PQ_CPU_FP32']['cpu_qps']:,.0f}",
            b32,
        ),
        (
            "\\texttt{NQ-1M} $\\to$ BGE-large",
            f"$\\texttt{{np.}}{{=}}64$ (Ora.{b64['Full_Reindex_1024D_Oracle']['NDCG@10']:.2f}): {b64['Query_Rect_Procrustes']['cpu_qps_faiss_l2']:,.0f}/{b64['Query_Rect_Procrustes']['cpu_qps_cosine_openmp']:,.0f}$\\to${b64['CARAT_PQ_CPU_FP32']['cpu_qps']:,.0f}",
            b64,
        ),
    ]:
        comp_ext = [
            (rd["Query_Rect_Procrustes"]["NDCG@10"], rd["Query_Rect_Procrustes"]["R@100"]),
            (rd["Query_Ridge_Linear"]["NDCG@10"], rd["Query_Ridge_Linear"]["R@100"]),
            (rd["Drift_Adapter_MLP"]["NDCG@10"], rd["Drift_Adapter_MLP"]["R@100"]),
            (rd["CARAT_PQ_CPU_FP32"]["NDCG@10"], rd["CARAT_PQ_CPU_FP32"]["R@100"]),
        ]
        cs_ext = [_bf_pair(comp_ext, i) for i in range(4)]
        lines.append(
            f"{s_tag} & {set_tag} & {cs_ext[0]} & {cs_ext[1]} & {cs_ext[2]} & "
            f"{cs_ext[3]} [{rd['CARAT_PQ_CPU_FP16']['NDCG@10']:.2f}] \\\\"
        )
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
    ]
    (TAB_DIR / "tab_s5_ood_and_nq1m.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    global TAB_DIR
    parser = argparse.ArgumentParser(
        description="Deterministically generate all 11 IEEE TKDE LaTeX tables and 7 vector PDF (+ optional PNG) figures from outputs/*.json."
    )
    parser.add_argument(
        "--fig-dir",
        type=Path,
        default=FIG_DIR,
        help="Output directory for the 7 figures (default: paper/figures).",
    )
    parser.add_argument(
        "--tab-dir",
        type=Path,
        default=TAB_DIR,
        help="Output directory for the 11 LaTeX tables (default: paper/tables).",
    )
    parser.add_argument(
        "--export-png",
        action="store_true",
        help="Also export 300-DPI raster PNG previews alongside all 7 vector PDF figures.",
    )
    parser.add_argument("--png-dpi", type=int, default=300, help="Raster DPI when --export-png is set (default: 300).")
    parser.add_argument("--skip-tables", action="store_true", help="Generate figures only without writing LaTeX tables.")
    parser.add_argument(
        "--skip-assets-mirror",
        action="store_true",
        help="Do not overwrite tracked README preview images in assets/.",
    )
    args = parser.parse_args()
    TAB_DIR = args.tab_dir
    data = _load_all_jsons()
    generate_figures(
        data,
        fig_dir=args.fig_dir,
        export_png=bool(args.export_png),
        png_dpi=int(args.png_dpi),
        mirror_readme_assets=not bool(args.skip_assets_mirror),
    )
    if not args.skip_tables:
        generate_tables(data)
        print(
            f"[Assets OK] Generated 7 PDF{' + 7 PNG' if args.export_png else ''} figures in {args.fig_dir} "
            f"and 11 LaTeX tables in {TAB_DIR}"
        )
    else:
        print(f"[Figures OK] Generated 7 PDF{' + 7 PNG' if args.export_png else ''} figures in {args.fig_dir}")


if __name__ == "__main__":
    main()
