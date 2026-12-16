"""Pure-stdlib zero-dependency strict auditor for CARAT-PQ IEEE TKDE manuscript, tables, logs & PDFs.

Run in isolated stdlib mode:
    /usr/bin/python3 -I scripts/audit_paper_numbers.py --strict
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Dict, List, Set

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
PAPER_DIR = ROOT / "paper"
TAB_DIR = PAPER_DIR / "tables"


def _collect_finite_numbers(obj: Any, path: str, issues: List[str], pool_2f: Set[str], pool_int: Set[str]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, int):
        pool_int.add(str(obj))
        pool_int.add(f"{obj:,}")
    elif isinstance(obj, float):
        if not math.isfinite(obj):
            issues.append(f"[NON-FINITE JSON] {path} = {obj}")
            return
        pool_2f.add(f"{obj:.2f}")
        pool_2f.add(f"{obj:.1f}")
        pool_2f.add(f"{obj:.3f}")
        pool_2f.add(f"{obj:.4f}")
        pool_2f.add(f"{obj:.5f}")
        pool_2f.add(f"{obj * 100.0:.2f}")
        pool_2f.add(f"{obj * 100.0:.1f}")
        pool_int.add(f"{obj:,.0f}")
        pool_int.add(f"{round(obj)}")
        if obj > 0:
            exp_p = math.floor(math.log10(obj))
            mant_p = obj / (10.0 ** exp_p)
            pool_2f.add(f"{mant_p:.2f}")
            pool_2f.add(f"{obj:.2e}")
            pool_2f.add(f"{obj:.1e}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k == "provenance":
                continue
            if isinstance(k, str) and k.isdigit():
                pool_int.add(k)
                pool_int.add(f"{int(k):,}")
            _collect_finite_numbers(v, f"{path}.{k}", issues, pool_2f, pool_int)
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            _collect_finite_numbers(v, f"{path}[{idx}]", issues, pool_2f, pool_int)


def audit_jsons(issues: List[str]) -> tuple[Dict[str, Any], Set[str], Set[str]]:
    expected = [
        "vision_and_crossmodal.json",
        "voronoi_routing_1m.json",
        "dual_track_1m_benchmark.json",
        "beir_text_rag_and_hybrid.json",
        "theorem_verification.json",
        "production_10m_and_stats.json",
        "nq1m_fp16_ood_plateaus.json",
    ]
    loaded: Dict[str, Any] = {}
    pool_2f: Set[str] = set()
    pool_int: Set[str] = set()
    for name in expected:
        fp = OUT_DIR / name
        if not fp.exists():
            issues.append(f"[MISSING JSON] {fp}")
            continue
        data = json.loads(fp.read_text(encoding="utf-8"))
        prov = data.get("provenance")
        if not isinstance(prov, dict):
            issues.append(f"[MISSING PROVENANCE] {name} lacks top-level 'provenance' metadata")
        else:
            for req_k in ("seed", "cmd", "python_version", "torch_version"):
                if req_k not in prov:
                    issues.append(f"[INCOMPLETE PROVENANCE] {name} missing '{req_k}'")
            if "git_commit" not in prov and "git_tag" not in prov:
                issues.append(f"[INCOMPLETE PROVENANCE] {name} missing 'git_commit' or 'git_tag'")
        loaded[name] = data
        _collect_finite_numbers(data, name, issues, pool_2f, pool_int)
    return loaded, pool_2f, pool_int


def audit_tables_against_json(tab_dir: Path, pool_2f: Set[str], pool_int: Set[str], issues: List[str]) -> int:
    checked_cells = 0
    header_skips = (
        "Corpus (",
        "Benchmark (",
        "\\texttt{nprobe} &",
        "Architectural Ablation Variant",
        "5-Seed Statistical Significance",
        "New Share ($p_{\\mathrm{new}}$)",
        "New $p_{\\mathrm{new}}$",
        "New $r$",
        "Result & Formal Bound",
        "Frozen SOP Index",
        "10M Visual Dual-Track",
        "\\texttt{NQ-1M} Real Suite",
        "Target Frozen Index",
        "Extended \\texttt{NQ-1M} Sweeps",
        "Extended \\texttt{NQ-1M} Real Sweeps",
        "Migration Paradigm &",
        "Same-Dimension",
    )
    for tex_p in sorted(tab_dir.glob("*.tex")):
        txt = tex_p.read_text(encoding="utf-8")
        if "\\resizebox" in txt:
            issues.append(f"[FORBIDDEN \\resizebox] Found in {tex_p.name}")
        for line in txt.splitlines():
            s = line.strip()
            if not s or s.startswith(("\\begin", "\\end", "\\toprule", "\\midrule", "\\bottomrule", "\\cmidrule", "\\caption", "\\label", "\\centering", "\\scriptsize", "\\footnotesize", "\\setlength")):
                continue
            if any(h in s for h in header_skips):
                continue
            s_norm = s.replace("{,}", ",")
            for m in re.finditer(r"(?<![A-Za-z0-9_.])\d+\.\d{1,5}(?![0-9])", s_norm):
                tok = m.group(0)
                checked_cells += 1
                if tok not in pool_2f:
                    issues.append(f"[UNTRACED TABLE FLOAT] {tex_p.name}: '{tok}' not traced to any of the 7 JSONs (line: {s[:85]})")
            for m_int in re.finditer(r"(?<![A-Za-z0-9_.,])\d{1,3}(?:,\d{3})+(?![0-9.])", s_norm):
                itok = m_int.group(0)
                checked_cells += 1
                if itok not in pool_int:
                    issues.append(f"[UNTRACED TABLE INTEGER] {tex_p.name}: '{itok}' not traced to any of the 7 JSONs (line: {s[:85]})")
    return checked_cells


def audit_readme_table_against_json(pool_2f: Set[str], issues: List[str]) -> int:
    readme_p = ROOT / "README.md"
    if not readme_p.exists():
        issues.append("[MISSING README] README.md not found")
        return 0
    checked = 0
    for line in readme_p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s.startswith("| **"):
            continue
        for m in re.finditer(r"(?<![A-Za-z0-9_])\d+\.\d{2}(?![0-9])", s):
            tok = m.group(0)
            checked += 1
            if tok not in pool_2f:
                issues.append(f"[UNTRACED README TABLE FLOAT] README.md: '{tok}' not traced to 7 JSONs (row: {s[:85]})")
    return checked


def audit_prose_exact_claims(paper_dir: Path, loaded: Dict[str, Any], issues: List[str]) -> int:
    g1 = loaded["vision_and_crossmodal.json"]
    g3 = loaded["beir_text_rag_and_hybrid.json"]
    d1m = loaded["dual_track_1m_benchmark.json"]
    thm = loaded["theorem_verification.json"]
    p23 = loaded["production_10m_and_stats.json"]
    bp = loaded["nq1m_fp16_ood_plateaus.json"]

    p10 = p23["production_10m_benchmark"]
    vt8 = p10["visual_dual_track_10m"]["8"]
    ct16 = p10["cross_modal_t2i_10m"]["16"]
    hyb = g3["hybrid_ingestion_fiqa"]
    nq_m = bp["nq_1m_real_text_benchmark"]["meta"]
    nq_e5_16 = bp["nq_1m_real_text_benchmark"]["nprobe_sweeps_e5_large"]["16"]
    sf_m = bp["specialized_beir_domains"]["scifact_minilm_l6_384_to_e5_large_1024"]["methods"]
    sf_e5 = sf_m["CARAT_PQ_Full"]
    nf_bge = bp["specialized_beir_domains"]["nfcorpus_minilm_l6_384_to_bge_large_1024"]["methods"]["CARAT_PQ_Full"]
    fp10 = bp["fp16_and_latency_breakdown"]["10m_fp32_vs_fp16_nprobe8"]
    ood_t2i = bp["cross_domain_ood_calibration"]["MSCOCO_T2I_OOD_from_SOP_Products"]["CARAT_PQ"]

    # Derived deltas & speedups verified directly from table-rounded (2-decimal) & raw JSON floats (zero cell-vs-prose rounding conflict)
    delta_10m_cpu_map = round(vt8["cpu_carat_openmp"]["mAP@100"], 2) - round(vt8["cpu_cosine_procrustes"]["mAP@100"], 2)  # +5.09
    speedup_10m_cpu_pct = (vt8["cpu_carat_openmp"]["qps"] / vt8["cpu_faiss_procrustes_precomp256m_l2"]["qps"] - 1.0) * 100.0  # 12.3%
    delta_10m_t2i_route = round(ct16["CARAT_NativeRoute_Full"]["mAP@100"], 2) - round(ct16["CARAT_LegacyRoute"]["mAP@100"], 2)  # +17.58
    delta_scifact_proc = round(sf_e5["NDCG@10"], 2) - round(sf_m["Query_Rect_Procrustes"]["NDCG@10"], 2)  # +15.60
    delta_hyb_50 = round(hyb["50"]["CARAT_PQ_Hybrid_Native"]["NDCG@10"], 2) - round(hyb["50"]["Procrustes_Forced_384D"]["NDCG@10"], 2)  # 3.38
    sop_full = g1["sop_80k_clipb16_to_siglip2_b16"]["methods"]["CARAT_PQ_Full"]["mAP@100"]
    sop_nonorm = g1["sop_80k_clipb16_to_siglip2_b16"]["ablations"]["Abl_3_Full_NoNormLUT"]["mAP@100"]
    delta_sop_norm_drop = round(sop_full, 2) - round(sop_nonorm, 2)  # 13.25
    dn_512_fits = [
        g1[k]["methods"]["CARAT_PQ_Full"]["fit_seconds"]
        for k in ["domainnet_clipb16_to_siglip2_b16", "domainnet_clipb16_to_dinov2_b14", "domainnet_clipb16_to_clip_l14"]
    ]
    dn_fit_min, dn_fit_max = min(dn_512_fits), max(dn_512_fits)
    t2i_l14_l2_oracle = g1["mscoco23k_t2i_clipb16_to_clip_l14"]["methods_unnormalized_l2"]["Full_Reindex_Oracle_PQ"]["mAP@100"]
    t2i_full = g1["mscoco23k_t2i_clipb16_to_siglip2_b16"]["methods"]["CARAT_PQ_Full"]["mAP@100"]
    sop_t2i_lg_g0_drops = [
        round(sop_full, 2) - round(g1["sop_80k_clipb16_to_siglip2_b16"]["ablations"]["Abl_5_Full_NoGraphLaplacian"]["mAP@100"], 2),
        round(sop_full, 2) - round(g1["sop_80k_clipb16_to_siglip2_b16"]["ablations"]["Abl_6_PureStiefel_Gamma0"]["mAP@100"], 2),
        round(t2i_full, 2) - round(g1["mscoco23k_t2i_clipb16_to_siglip2_b16"]["ablations"]["Abl_5_Full_NoGraphLaplacian"]["mAP@100"], 2),
        round(t2i_full, 2) - round(g1["mscoco23k_t2i_clipb16_to_siglip2_b16"]["ablations"]["Abl_6_PureStiefel_Gamma0"]["mAP@100"], 2),
    ]
    abl_lg_g0_min, abl_lg_g0_max = min(sop_t2i_lg_g0_drops), max(sop_t2i_lg_g0_drops)
    nq_dmr_tab6 = [
        bp["nq_1m_real_text_benchmark"]["nprobe_sweeps_e5_large"]["8"]["DMR_Rebuild"]["NDCG@10"],
        bp["nq_1m_real_text_benchmark"]["nprobe_sweeps_e5_large"]["16"]["DMR_Rebuild"]["NDCG@10"],
        bp["nq_1m_real_text_benchmark"]["nprobe_sweeps_bge_large"]["8"]["DMR_Rebuild"]["NDCG@10"],
        bp["nq_1m_real_text_benchmark"]["nprobe_sweeps_bge_large"]["16"]["DMR_Rebuild"]["NDCG@10"],
    ]
    nq_dmr_min, nq_dmr_max = min(nq_dmr_tab6), max(nq_dmr_tab6)
    all_beir_m = [v["methods"] for v in g3["benchmarks"].values()] + [v["methods"] for v in bp["specialized_beir_domains"].values()]
    dmr_vs_carat = [round(m["CARAT_PQ_Full"]["NDCG@10"], 2) - round(m["DMR_Dequant_Map_Requant"]["NDCG@10"], 2) for m in all_beir_m]
    dmr_vs_ora = [round(m["Full_Reindex_Oracle_PQ"]["NDCG@10"], 2) - round(m["DMR_Dequant_Map_Requant"]["NDCG@10"], 2) for m in all_beir_m]

    must_appear_main = [
        f"{p10['meta']['compressed_pq_codes_mb']:.2f}",                                  # 610.35
        f"{p10['meta']['gpu_build_or_load_seconds']:.2f}",                               # 20.61
        f"{p10['meta']['carat_fit_stats']['fit_seconds']:.2f}",                          # 3.63
        f"{int(p10['meta']['carat_fit_stats']['empty_voronoi_cells']):,}",               # 2,293
        f"{vt8['cpu_carat_openmp']['mAP@100']:.2f}\\%",                                  # 36.47%
        f"{vt8['cpu_carat_openmp']['R@1']:.2f}\\%",                                      # 79.88%
        f"{vt8['cpu_carat_openmp']['qps']:,.0f}",                                        # 12,621
        f"{vt8['cpu_faiss_procrustes_precomp256m_l2']['qps']:,.0f}",                     # 11,235
        f"{vt8['cpu_carat_openmp']['single_query_median_us']:.1f}",                      # 1T B=1 CARAT-PQ median us
        f"{vt8['cpu_faiss_procrustes_precomp256m_l2']['single_query_median_us']:.1f}",   # 1T B=1 256M faiss-cpu median us
        f"{vt8['gpu_carat_cuda']['qps']:,.0f}",                                          # 16,609
        f"+{delta_10m_cpu_map:.2f}",                                                     # +5.09
        f"{speedup_10m_cpu_pct:.1f}\\%",                                                 # 12.3%
        f"{ct16['CARAT_NativeRoute_Full']['mAP@100']:.2f}\\%",                           # 32.21%
        f"{ct16['CARAT_NativeRoute_Full']['qps']:,.0f}",                                 # 33,748
        f"+{delta_10m_t2i_route:.2f}",                                                   # +17.58
        f"{d1m['tracks']['4']['gpu_carat_cuda']['qps']:,.0f}",                           # 23,712
        f"{d1m['tracks']['4']['cpu_carat_openmp']['qps']:,.0f}",                         # 23,090
        f"{g1['domainnet_clipb16_to_dinov2_b14']['methods']['CARAT_PQ_Full']['mAP@100']:.2f}\\%",   # 48.16%
        f"{g1['domainnet_clipl14_to_dinov2_b14']['methods']['CARAT_PQ_Full']['mAP@100']:.2f}\\%",   # 52.12% (same-dim)
        f"{g1['sop_80k_clipb16_to_siglip2_b16']['methods']['CARAT_PQ_Full']['R@1']:.2f}\\%",        # 41.32%
        f"{delta_sop_norm_drop:.2f}",                                                    # 13.25
        f"{g1['mscoco23k_t2i_clipb16_to_siglip2_b16']['methods']['CARAT_PQ_Full']['mAP@100']:.2f}\\%", # 33.55%
        f"{g3['benchmarks']['fiqa_minilm_l6_384_to_bge_small_384']['methods']['CARAT_PQ_Full']['NDCG@10']:.2f}\\%", # 26.88% (same-dim)
        f"{g3['benchmarks']['fiqa_bge_small_384_to_bge_large_1024']['methods']['CARAT_PQ_Full']['NDCG@10']:.2f}\\%", # 27.25%
        f"{g3['benchmarks']['fiqa_bge_small_384_to_bge_large_1024']['ablations']['Abl_NoConeIsometry_Omega0']['NDCG@10']:.2f}\\%", # 26.05%
        f"{g3['benchmarks']['fiqa_bge_small_384_to_bge_large_1024']['methods']['CARAT_PQ_Full']['R@100']:.2f}\\%",   # 79.94%
        f"{g3['benchmarks']['fiqa_minilm_l6_384_to_e5_large_1024']['methods']['CARAT_PQ_Full']['NDCG@10']:.2f}\\%",  # 23.05%
        f"{sf_e5['NDCG@10']:.2f}\\%",                                                    # 54.12%
        f"+{delta_scifact_proc:.2f}",                                                    # +15.60
        f"{nq_m['legacy_pq_codes_mb']:.2f}",                                             # 45.78
        f"{nq_m['oracle_total_migration_seconds']:,.2f}",                                # 1,285.70
        f"{nq_m['carat_bge_end_to_end_migration_seconds']:.2f}",                         # 14.38
        f"{nq_m['carat_e5_end_to_end_migration_seconds']:.2f}",                          # 13.17
        f"{nq_m['carat_bge_end_to_end_speedup_vs_oracle']:.1f}\\times",                  # 89.4\times
        f"{nq_m['carat_e5_end_to_end_speedup_vs_oracle']:.1f}\\times",                   # 97.6\times
        f"{nq_e5_16['CARAT_PQ_CPU_FP32']['NDCG@10']:.2f}\\%",                            # 27.56%
        f"{fp10['fp16_metadata_mb']:.1f}",                                               # 153.5
        f"{fp10['abs_mAP_diff_cpu']:.4f}\\%",                                            # 0.0015%
        f"{ood_t2i['mAP@100']:.2f}\\%",                                                  # 16.09%
        f"{delta_hyb_50:.2f}",                                                           # 3.38
        f"{hyb['0']['CARAT_PQ_Hybrid_Native']['NDCG@10']:.2f}\\%",                       # 26.91%
        f"{hyb['25']['CARAT_PQ_Hybrid_Native']['NDCG@10']:.2f}\\%",                      # 27.31%
        f"{hyb['50']['CARAT_PQ_Hybrid_Native']['NDCG@10']:.2f}\\%",                      # 32.19%
        f"{hyb['75']['CARAT_PQ_Hybrid_Native']['NDCG@10']:.2f}\\%",                      # 35.54%
        f"{hyb['100']['CARAT_PQ_Hybrid_Native']['NDCG@10']:.2f}\\%",                     # 38.38%
        f"{hyb['0']['Naive_ZeroPad_Mixed']['NDCG@10']:.2f}\\%",                          # 0.01%
        f"{dn_fit_min:.2f}\\text{{--}}{dn_fit_max:.2f}",                                 # 0.22\text{--}0.24
        f"{t2i_l14_l2_oracle:.2f}\\%",                                                   # 15.42%
        f"{abl_lg_g0_min:.2f}\\text{{--}}{abl_lg_g0_max:.2f}",                           # 0.29\text{--}1.44
        f"{min(dmr_vs_carat):.2f}\\text{{--}}{max(dmr_vs_carat):.2f}",                   # 3.16\text{--}13.67
        f"{min(dmr_vs_ora):.2f}\\text{{--}}{max(dmr_vs_ora):.2f}",                       # 7.42\text{--}30.96
        f"{nq_dmr_min:.2f}\\%\\text{{--}}{nq_dmr_max:.2f}\\%",                           # 12.27\%\text{--}13.46\%
        f"{thm['Theorem_1']['q2l_cone_drift_quantized_cal_norm']:.3f}",                  # 1.094
        f"{thm['Theorem_1']['carat_out_of_sample_gallery_drift_norm']:.4f}",             # 0.0236
    ]
    main_txt = (paper_dir / "main.tex").read_text(encoding="utf-8")
    main_txt_norm = main_txt.replace("{,}", ",")
    for fact in must_appear_main:
        if fact not in main_txt and fact not in main_txt_norm:
            issues.append(f"[MISSING/DRIFTED MAIN PROSE FACT] Expected '{fact}' from JSON in {paper_dir / 'main.tex'}")
    for stale_mib in ("$12.0$\\,MiB", "$16$\\,MiB", "$12\\text{--}16$\\,MiB"):
        if stale_mib in main_txt:
            issues.append(f"[STALE FLOAT32 BYTE COUNT] Found unmultiplied float count '{stale_mib}' in main.tex")
    for req_mib in ("$48.0$\\,MiB", "$64.0$\\,MiB"):
        if req_mib not in main_txt:
            issues.append(f"[MISSING EXACT L2 TABLE SIZE] Expected '{req_mib}' in main.tex")

    supp_txt = (paper_dir / "supplementary.tex").read_text(encoding="utf-8")
    cov_txt = (paper_dir / "cover_letter.tex").read_text(encoding="utf-8").replace("{,}", ",")
    for cov_fact in ["36.47\\%", "12,621", "32.21\\%", "33,748", "1,285.70", "1,000,000"]:
        if cov_fact not in cov_txt:
            issues.append(f"[MISSING/DRIFTED COVER LETTER FACT] Expected '{cov_fact}' in {paper_dir / 'cover_letter.tex'}")
    for fn, ftxt in [("main.tex", main_txt), ("supplementary.tex", supp_txt), ("cover_letter.tex", cov_txt)]:
        if re.search(r"\b(we|our)\b", ftxt, flags=re.IGNORECASE):
            issues.append(f"[SOLE-AUTHOR PRONOUN MISMATCH] {fn} contains plural 'we'/'our'")
        if re.search(r"(?:~|\\,|\s)\b(?:MB|GB|KB)\b", ftxt):
            issues.append(f"[DECIMAL BYTE UNIT MIX] {fn} uses decimal MB/GB/KB instead of binary MiB/GiB/KiB")
    if re.search(r"\bthe author\b", cov_txt, flags=re.IGNORECASE):
        issues.append("[COVER LETTER VOICE MIX] cover_letter.tex mixes 'I' with 'the author'")
    for supp_lbl in [
        "tab:s2_theorem_witness",
        "tab:s1_1m_dual_track",
        "tab:s3_quantizer_ncal",
        "tab:s4_hybrid_ingestion",
        "tab:s5_ood_and_nq1m",
        "fig:s1_witness",
        "fig:s2_1m_sweep",
        "fig:s3_plateaus",
    ]:
        # Must be cited in supplementary body outside the abstract
        body_supp = supp_txt.split("\\maketitle", 1)[-1]
        if f"\\ref{{{supp_lbl}}}" not in body_supp:
            issues.append(f"[UNCITED SUPPLEMENT FLOAT] {supp_lbl} never cited via \\ref in supplementary.tex body")

    return len(must_appear_main)


def audit_bibtex(paper_dir: Path, issues: List[str]) -> int:
    bib_p = paper_dir / "references.bib"
    if not bib_p.exists():
        issues.append(f"[MISSING BIB] {bib_p}")
        return 0
    bib_txt = bib_p.read_text(encoding="utf-8")
    bib_keys = re.findall(r"@\w+\{([^,\s]+),", bib_txt)
    for k in set(bib_keys):
        if bib_keys.count(k) > 1:
            issues.append(f"[DUPLICATE BIB KEY] {k}")

    cited: Set[str] = set()
    tab_dir = paper_dir / "tables"
    tex_pool = [paper_dir / "main.tex", paper_dir / "supplementary.tex", *sorted(tab_dir.glob("*.tex"))]
    for tp in tex_pool:
        if not tp.exists():
            continue
        for m in re.finditer(r"\\cite\{([^}]+)\}", tp.read_text(encoding="utf-8")):
            for k in m.group(1).split(","):
                cited.add(k.strip())
    for k in bib_keys:
        if k not in cited:
            issues.append(f"[ORPHAN BIB ENTRY] '{k}' in references.bib is never cited")
    for k in cited:
        if k not in bib_keys:
            issues.append(f"[UNDEFINED CITATION KEY] '{k}' cited in LaTeX but absent from references.bib")
    return len(bib_keys)


def audit_latex_and_pdfs(paper_dir: Path, issues: List[str], require_logs: bool = False) -> Dict[str, Any]:
    main_txt = (paper_dir / "main.tex").read_text(encoding="utf-8")
    supp_txt = (paper_dir / "supplementary.tex").read_text(encoding="utf-8")
    cov_txt = (paper_dir / "cover_letter.tex").read_text(encoding="utf-8")

    local_home_re = re.compile(r"/(?:home|Users)/[A-Za-z0-9_.-]+/")
    prose_ai_blacklist = [
        r"\bdelve\w*\b",
        r"\bunderscore\w*\b",
        r"\bpivotal\b",
        r"\bparamount\b",
        r"\btapestry\b",
        r"\brealm\b",
        r"\bseamless\w*\b",
        r"\bholistic\b",
        r"\bdominate\w*\b",
        r"\bdominance\b",
        r"\bmay potentially\b",
        r"\bmight arguably\b",
        r"\bpreliminary\b",
        r"\bwe do not claim\b",
        r"\bunfortunately\b",
        r"\bregrettably\b",
    ]
    for name, txt in [("main.tex", main_txt), ("supplementary.tex", supp_txt), ("cover_letter.tex", cov_txt)]:
        if "\\linespread" in txt:
            issues.append(f"[FORBIDDEN \\linespread] Found in {name}")
        if "\\resizebox" in txt:
            issues.append(f"[FORBIDDEN \\resizebox] Found in {name}")
        if local_home_re.search(txt):
            issues.append(f"[LOCAL PATH LEAK] Found local home path in {name}")
        if "**" in txt:
            issues.append(f"[MARKDOWN BOLD REMNANT] Found '**' in {name}")
        for pat in prose_ai_blacklist:
            m_ai = re.search(pat, txt, flags=re.IGNORECASE)
            if m_ai:
                issues.append(f"[AI-FLAVOR / HEDGING BLACKLIST in {name}] Matched {m_ai.group(0)!r}")

    tab_dir = paper_dir / "tables"
    for tex_p in sorted(tab_dir.glob("*.tex")):
        ttxt = tex_p.read_text(encoding="utf-8")
        if "**" in ttxt:
            issues.append(f"[MARKDOWN BOLD REMNANT] Found '**' in {tex_p.name}")

    # Verify monotonic first-citation order of Figures and Tables in main.tex
    fig_order = ["fig:arch_cone", "fig:10m_pareto", "fig:hybrid_curve", "fig:sensitivity"]
    fig_pos = []
    for fl in fig_order:
        m = re.search(rf"\\ref\{{{re.escape(fl)}\}}", main_txt)
        if not m:
            issues.append(f"[UNCITED FIGURE] {fl} never cited via \\ref in main.tex")
        else:
            fig_pos.append(m.start())
    if fig_pos != sorted(fig_pos):
        issues.append(f"[NON-MONOTONIC FIGURE CITATION ORDER] Positions: {list(zip(fig_order, fig_pos))}")

    tab_order = [
        "tab:paradigm",
        "tab:beir_rag",
        "tab:vision_crossmodal",
        "tab:10m_production",
        "tab:ablation_sig",
        "tab:nq1m_systems",
    ]
    tab_pos = []
    for tl in tab_order:
        m = re.search(rf"\\ref\{{{re.escape(tl)}\}}", main_txt)
        if not m:
            issues.append(f"[UNCITED TABLE] {tl} never cited via \\ref in main.tex")
        else:
            tab_pos.append(m.start())
    if tab_pos != sorted(tab_pos):
        issues.append(f"[NON-MONOTONIC TABLE CITATION ORDER] Positions: {list(zip(tab_order, tab_pos))}")

    # Verify main_preprint.tex body stays 1:1 synchronized with main.tex whenever present
    prep_p = paper_dir / "main_preprint.tex"
    if prep_p.exists():
        prep_txt = prep_p.read_text(encoding="utf-8")
        anchor = "\\IEEEtitleabstractindextext{%"
        if anchor not in main_txt or anchor not in prep_txt:
            issues.append("[PREPRINT SYNC] Missing \\IEEEtitleabstractindextext{% anchor in main.tex or main_preprint.tex")
        elif main_txt.split(anchor, 1)[1] != prep_txt.split(anchor, 1)[1]:
            issues.append("[PREPRINT BODY DRIFT] main_preprint.tex body diverges from main.tex after \\IEEEtitleabstractindextext{%")

    # Audit .log files for Overfull \hbox, undefined citations/references when present (or required)
    log_list = ["main.log", "supplementary.log", "cover_letter.log"]
    if (paper_dir / "main_preprint.log").exists():
        log_list.append("main_preprint.log")
    for log_name in log_list:
        lp = paper_dir / log_name
        if not lp.exists():
            if require_logs and log_name != "main_preprint.log":
                issues.append(f"[MISSING LOG] {lp}")
            continue
        ltxt = lp.read_text(encoding="utf-8", errors="replace")
        for m in re.finditer(r"Overfull \\[hv]box .*", ltxt):
            issues.append(f"[OVERFULL BOX in {log_name}] {m.group(0)}")
        for pat in [
            r"LaTeX Warning: Reference .* undefined",
            r"LaTeX Warning: Citation .* undefined",
            r"LaTeX Warning: There were multiply-defined labels",
            r"Package hyperref Warning: Token not allowed in a PDF string.*",
            r"Package inputenc Warning:.*",
        ]:
            for m in re.finditer(pat, ltxt):
                issues.append(f"[LATEX WARNING in {log_name}] {m.group(0)}")

    # Audit PDF page counts & Type 3 fonts (allow <= 12.0 pages IEEE TKDE $0 limit for manuscript;
    # fall back automatically to pdflatex/tectonic default names {main,supplementary,cover_letter}.pdf)
    pdf_specs = [
        ("CARAT-PQ_TKDE_Manuscript.pdf", "main.pdf", 9, 12),
        ("CARAT-PQ_TKDE_Supplement.pdf", "supplementary.pdf", 4, 7),
        ("CARAT-PQ_TKDE_CoverLetter.pdf", "cover_letter.pdf", 1, 1),
    ]
    if (paper_dir / "CARAT-PQ_Preprint.pdf").exists():
        pdf_specs.append(("CARAT-PQ_Preprint.pdf", "main_preprint.pdf", 9, 12))
    pdf_report: Dict[str, Any] = {}
    for pdf_name, fallback_name, min_p, max_p in pdf_specs:
        candidates = [
            paper_dir / pdf_name,
            paper_dir.parent / pdf_name,
            paper_dir / fallback_name,
            paper_dir.parent / fallback_name,
        ]
        pp = next((cand for cand in candidates if cand.exists()), candidates[0])
        if not pp.exists():
            issues.append(f"[MISSING PDF] {pp} (also checked {fallback_name})")
            continue
        info_out = subprocess.check_output(["pdfinfo", str(pp)], text=True)
        m_pg = re.search(r"Pages:\s+(\d+)", info_out)
        pages = int(m_pg.group(1)) if m_pg else -1
        if not (min_p <= pages <= max_p):
            issues.append(f"[PAGE LIMIT VIOLATION] {pp.name} has {pages} pages (expected {min_p}..{max_p})")
        fonts_out = subprocess.check_output(["pdffonts", str(pp)], text=True)
        if "Type 3" in fonts_out:
            issues.append(f"[FORBIDDEN TYPE 3 FONT] Found bitmap Type 3 font in {pp.name}")
        pdf_report[pdf_name] = {"resolved_file": pp.name, "pages": pages, "type3_fonts": 0}

    pdf_report["bibtex_entries"] = audit_bibtex(paper_dir, issues)
    pdf_report["unit_test_functions"] = audit_unit_test_count_sync(issues)
    return pdf_report


def audit_unit_test_count_sync(issues: List[str]) -> int:
    ut_txt = (ROOT / "tests" / "test_carat_pq.py").read_text(encoding="utf-8")
    n_tests = len(re.findall(r"^\s*def test_", ut_txt, flags=re.MULTILINE))
    if n_tests < 15:
        issues.append(f"[UNIT TEST COUNT] Expected >= 15 tests, found {n_tests}")
    doc_checks = [
        (ROOT / "README.md", f"# {n_tests} unit tests"),
        (ROOT / "docs" / "REPRODUCE.md", f"all {n_tests} unit tests"),
        (ROOT / ".github" / "workflows" / "ci.yml", f"Run {n_tests}/{n_tests} "),
    ]
    for fp, expected_phrase in doc_checks:
        if fp.exists() and expected_phrase not in fp.read_text(encoding="utf-8"):
            issues.append(f"[STALE TEST COUNT] {fp.relative_to(ROOT)} missing '{expected_phrase}'")
    return n_tests


def audit_model_card_against_manifest(issues: List[str]) -> None:
    mc_p = ROOT / "MODEL_CARD.md"
    mf_p = ROOT / "checkpoints" / "MANIFEST.json"
    if not mc_p.exists() or not mf_p.exists():
        return
    mc_txt = mc_p.read_text(encoding="utf-8")
    mf = json.loads(mf_p.read_text(encoding="utf-8"))
    ops = mf.get("operators", [])
    if not isinstance(ops, list) or not ops:
        return
    total_mib = sum(int(o["size_bytes"]) for o in ops) / (1024.0 ** 2)
    if f"{total_mib:.2f} MiB" not in mc_txt:
        issues.append(f"[MODEL_CARD ARCHIVE TOTAL MISMATCH] Expected '{total_mib:.2f} MiB' from MANIFEST.json in MODEL_CARD.md")
    for op in ops:
        rel_f = str(op.get("file", ""))
        sz_mib = int(op["size_bytes"]) / (1024.0 ** 2)
        if "nq1m_" in rel_f and f"`{sz_mib:.2f} MiB` `.safetensors` archive" not in mc_txt:
            issues.append(
                f"[MODEL_CARD NQ-1M ARCHIVE SIZE MISMATCH] Expected '`{sz_mib:.2f} MiB` `.safetensors` archive' for {rel_f}"
            )
        if "prod10m_" in rel_f and f"`{sz_mib:.2f} MiB` `.safetensors` file" not in mc_txt:
            issues.append(
                f"[MODEL_CARD 10M ARCHIVE SIZE MISMATCH] Expected '`{sz_mib:.2f} MiB` `.safetensors` file' for {rel_f}"
            )


def audit_codebase_hygiene(issues: List[str]) -> int:
    bad_patterns = [
        re.compile(r"/(?:home|Users)/[A-Za-z0-9_.-]+/"),
        re.compile(r"127\.0\.0\.1:\d+"),
        re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
        re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
        re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
        re.compile(r"\bZENODO_TOKEN\s*=\s*['\"]?[A-Za-z0-9]{30,}"),
    ]
    scanned = 0
    exts = {".py", ".cpp", ".md", ".yml", ".yaml", ".toml", ".cff", ".sh", ".json"}
    for sub in ["carat_pq", "core", "benchmarks", "examples", "scripts", "tests", "docs", "configs", "outputs", ".github"]:
        d = ROOT / sub
        if not d.exists():
            continue
        for fp in sorted(d.rglob("*")):
            if not fp.is_file() or fp.suffix not in exts:
                continue
            scanned += 1
            txt = fp.read_text(encoding="utf-8", errors="replace")
            for pat in bad_patterns:
                if pat.search(txt):
                    issues.append(f"[REPO HYGIENE LEAK] {fp.relative_to(ROOT)} matched {pat.pattern!r}")
    for root_name in ["README.md", "MODEL_CARD.md", "pyproject.toml", "CITATION.cff", "reproduce_all.sh"]:
        fp = ROOT / root_name
        if fp.exists():
            scanned += 1
            txt = fp.read_text(encoding="utf-8", errors="replace")
            for pat in bad_patterns:
                if pat.search(txt):
                    issues.append(f"[REPO HYGIENE LEAK] {root_name} matched {pat.pattern!r}")
    return scanned


def main() -> None:
    ap = argparse.ArgumentParser(description="Strict zero-dependency numerical, BibTeX, PDF & repo hygiene auditor for CARAT-PQ.")
    ap.add_argument("--strict", action="store_true", help="Exit non-zero on any audit issue")
    ap.add_argument("--require-paper", action="store_true", help="Require LaTeX manuscript directory to exist")
    ap.add_argument("--require-latex-logs", action="store_true", help="Require main.log/supplementary.log/cover_letter.log")
    ap.add_argument("--paper-dir", type=Path, default=PAPER_DIR, help="Path to LaTeX manuscript directory (default: ./paper)")
    args = ap.parse_args()

    paper_dir = args.paper_dir.resolve()
    issues: List[str] = []
    loaded, pool_2f, pool_int = audit_jsons(issues)
    scanned_files = audit_codebase_hygiene(issues)
    audit_model_card_against_manifest(issues)
    n_readme_cells = audit_readme_table_against_json(pool_2f, issues) if loaded else 0

    has_paper = (paper_dir / "main.tex").exists()
    if args.require_paper and not has_paper:
        issues.append(f"[MISSING PAPER DIR] {paper_dir / 'main.tex'} not found")

    if has_paper:
        n_cells = audit_tables_against_json(paper_dir / "tables", pool_2f, pool_int, issues) if loaded else 0
        n_prose = audit_prose_exact_claims(paper_dir, loaded, issues) if len(loaded) == 7 else 0
        pdf_rep = audit_latex_and_pdfs(paper_dir, issues, require_logs=args.require_latex_logs)
    else:
        n_cells = 0
        n_prose = 0
        n_tests = audit_unit_test_count_sync(issues)
        pdf_rep = {"paper_dir_present": False, "unit_test_functions": n_tests}

    summary = {
        "audited_json_files": len(loaded),
        "scanned_source_files": scanned_files,
        "traced_readme_float_cells": n_readme_cells,
        "traced_table_float_cells": n_cells,
        "verified_main_prose_anchors": n_prose,
        "pdfs": pdf_rep,
        "total_issues": len(issues),
        "issues": issues,
    }
    print(json.dumps(summary, indent=2))
    if args.strict and issues:
        sys.exit(1)


if __name__ == "__main__":
    main()
