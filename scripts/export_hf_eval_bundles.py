"""Export zero-pickle frozen .faiss snapshots & query/qrel evaluation bundles for 1-command `carat-pq hub-eval`."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carat_pq import (
    CARATPQTransport,
    add_progress_args,
    configure_cpu_threads,
    evaluate_retrieval,
    load_faiss_ivfpq_snapshot,
    seed_everything,
)
from benchmarks.run_beir_rag_and_hybrid import load_beir_corpus_and_test_queries

CACHE_ROOT = Path(os.environ.get("CARAT_CACHE_ROOT", str(ROOT / "cache")))
IDX_DIR = CACHE_ROOT / "indices"
OUT_CKPT_DIR = Path(os.environ.get("CARAT_CKPT_ROOT", str(ROOT / "checkpoints")))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def pack_csr_positives(gt_positives: Sequence[Set[int]]) -> Tuple[np.ndarray, np.ndarray]:
    """Encode a list of positive ID sets into zero-pickle CSR int32 arrays (offsets, flat_ids)."""
    offsets = np.zeros((len(gt_positives) + 1,), dtype=np.int32)
    flat: List[int] = []
    for i, pos in enumerate(gt_positives):
        ordered = sorted(int(x) for x in pos)
        flat.extend(ordered)
        offsets[i + 1] = len(flat)
    return offsets, np.asarray(flat, dtype=np.int32)


def save_eval_query_bundle(
    out_npz: Path,
    q1: np.ndarray,
    *,
    gt_positives: Optional[Sequence[Set[int]]] = None,
    query_labels: Optional[np.ndarray] = None,
    gallery_labels: Optional[np.ndarray] = None,
) -> None:
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    q1_f32 = np.ascontiguousarray(q1, dtype=np.float32)
    if gt_positives is not None:
        offsets, flat_ids = pack_csr_positives(gt_positives)
        np.savez_compressed(
            out_npz,
            eval_mode=np.array("csr_positives"),
            q1=q1_f32,
            gt_offsets=offsets,
            gt_flat_ids=flat_ids,
        )
    else:
        assert query_labels is not None and gallery_labels is not None
        np.savez_compressed(
            out_npz,
            eval_mode=np.array("class_labels"),
            q1=q1_f32,
            query_labels=np.ascontiguousarray(query_labels, dtype=np.int32),
            gallery_labels=np.ascontiguousarray(gallery_labels, dtype=np.int32),
        )


def stage_index_file(src_faiss: Path, dst_rel: str, index_registry: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    if dst_rel in index_registry:
        return index_registry[dst_rel]
    if not src_faiss.is_file():
        raise FileNotFoundError(f"Missing cached FAISS index: {src_faiss}")
    dst_p = OUT_CKPT_DIR / dst_rel
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    if not dst_p.exists() or dst_p.stat().st_size != src_faiss.stat().st_size:
        shutil.copy2(src_faiss, dst_p)
    digest = sha256_file(dst_p)
    info = {
        "path": dst_rel,
        "size_bytes": int(dst_p.stat().st_size),
        "size_mib": round(dst_p.stat().st_size / (1024.0 ** 2), 3),
        "sha256": digest,
    }
    index_registry[dst_rel] = info
    print(f"[Index Staged] {dst_rel} ({info['size_mib']:.2f} MiB, sha256={digest[:12]}...)")
    return info


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export frozen .faiss indices and zero-pickle query/qrel bundles for `carat-pq hub-eval`."
    )
    parser.add_argument("--seed", type=int, default=42)
    add_progress_args(parser)
    args = parser.parse_args()
    seed_everything(args.seed)
    configure_cpu_threads(20)

    manifest_p = OUT_CKPT_DIR / "MANIFEST.json"
    if not manifest_p.is_file():
        raise FileNotFoundError(f"Run scripts/export_hf_operators.py first; missing {manifest_p}")
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    op_by_id = {str(o["suite_id"]): o for o in manifest["operators"]}

    # Load reference paper JSON ledgers to cross-check exact paper table parity
    out_dir = ROOT / "outputs"
    j_beir = json.loads((out_dir / "beir_text_rag_and_hybrid.json").read_text(encoding="utf-8"))
    j_vis = json.loads((out_dir / "vision_and_crossmodal.json").read_text(encoding="utf-8"))
    j_p10 = json.loads((out_dir / "production_10m_and_stats.json").read_text(encoding="utf-8"))
    j_nq = json.loads((out_dir / "nq1m_fp16_ood_plateaus.json").read_text(encoding="utf-8"))

    index_registry: Dict[str, Dict[str, Any]] = {}
    snap_cache: Dict[str, Any] = {}
    eval_suites: List[Dict[str, Any]] = []

    def _register_eval(
        eval_id: str,
        operator_suite_id: str,
        paper_table: str,
        src_faiss: Path,
        index_rel: str,
        q1: np.ndarray,
        nprobe: int,
        primary_metric: str,
        secondary_metric: str,
        paper_fp32_primary: float,
        paper_fp32_secondary: float,
        *,
        gt_positives: Optional[Sequence[Set[int]]] = None,
        query_labels: Optional[np.ndarray] = None,
        gallery_labels: Optional[np.ndarray] = None,
    ) -> None:
        idx_info = stage_index_file(src_faiss, index_rel, index_registry)
        q_rel = f"eval_queries/{eval_id}.npz"
        q_path = OUT_CKPT_DIR / q_rel
        save_eval_query_bundle(
            q_path,
            q1,
            gt_positives=gt_positives,
            query_labels=query_labels,
            gallery_labels=gallery_labels,
        )
        q_sha = sha256_file(q_path)

        if index_rel not in snap_cache:
            # Keep at most 2 large snapshots in RAM at once
            if len(snap_cache) >= 2:
                snap_cache.clear()
            snap_cache[index_rel] = load_faiss_ivfpq_snapshot(OUT_CKPT_DIR / index_rel)
        snap = snap_cache[index_rel]

        op_entry = op_by_id[operator_suite_id]
        op_path = OUT_CKPT_DIR / str(op_entry["path"])
        tr = CARATPQTransport.from_safetensors(op_path, snapshot=snap, device="cpu")
        _, ids_cpu, stats_cpu = tr.search_cpu(q1, topk=100, nprobe=nprobe, num_threads=20)
        metrics = evaluate_retrieval(
            ids_cpu,
            query_labels=query_labels,
            gallery_labels=gallery_labels,
            gt_positives=gt_positives,
            map_k=100,
        )
        fp16_prim = float(metrics[primary_metric])
        fp16_sec = float(metrics[secondary_metric])
        diff_prim = abs(fp16_prim - float(paper_fp32_primary))
        assert diff_prim < 0.08, (
            f"Unexpected FP16 vs paper FP32 drift on {eval_id}: fp16={fp16_prim:.4f}, "
            f"paper={paper_fp32_primary:.4f} (diff={diff_prim:.4f})"
        )
        print(
            f"[Eval Verified] {eval_id:46s} | {primary_metric}={fp16_prim:6.2f}% "
            f"(Paper={paper_fp32_primary:6.2f}%) | {secondary_metric}={fp16_sec:6.2f}% | "
            f"QPS={stats_cpu['qps']:,.0f}"
        )
        eval_suites.append(
            {
                "eval_id": eval_id,
                "operator_suite_id": operator_suite_id,
                "operator_path": str(op_entry["path"]),
                "index_path": index_rel,
                "index_sha256": idx_info["sha256"],
                "index_size_mib": idx_info["size_mib"],
                "queries_path": q_rel,
                "queries_sha256": q_sha,
                "queries_size_mib": round(q_path.stat().st_size / (1024.0 ** 2), 3),
                "paper_table": paper_table,
                "nprobe": int(nprobe),
                "topk": 100,
                "num_queries": int(q1.shape[0]),
                "ntotal": int(snap.ntotal),
                "primary_metric": primary_metric,
                "secondary_metric": secondary_metric,
                "expected_fp16_primary": round(fp16_prim, 4),
                "expected_fp16_secondary": round(fp16_sec, 4),
                "paper_table_primary": round(float(paper_fp32_primary), 2),
                "paper_table_secondary": round(float(paper_fp32_secondary), 2),
            }
        )

    # 1. 12 BEIR Text RAG Suites (Table 2)
    beir_specs = [
        ("fiqa", "minilm_l6_384", "bge_small_384", 128),
        ("fiqa", "minilm_l6_384", "bge_base_768", 128),
        ("fiqa", "minilm_l6_384", "bge_large_1024", 128),
        ("fiqa", "minilm_l6_384", "e5_large_1024", 128),
        ("fiqa", "bge_small_384", "bge_large_1024", 128),
        ("scidocs", "minilm_l6_384", "bge_base_768", 128),
        ("scidocs", "minilm_l6_384", "bge_large_1024", 128),
        ("nfcorpus", "minilm_l6_384", "bge_large_1024", 64),
        ("nfcorpus", "minilm_l6_384", "e5_large_1024", 64),
        ("scifact", "minilm_l6_384", "bge_large_1024", 64),
        ("scifact", "minilm_l6_384", "e5_large_1024", 64),
        ("quora", "minilm_l6_384", "bge_large_1024", 512),
    ]
    gt_beir_cache: Dict[str, List[Set[int]]] = {}
    for ds, src_k, tgt_k, nlist in beir_specs:
        if ds not in gt_beir_cache:
            _, _, gt_pos, _ = load_beir_corpus_and_test_queries(ds)
            gt_beir_cache[ds] = gt_pos
        q1 = np.load(CACHE_ROOT / "beir" / ds / f"{tgt_k}.npz")["query"]
        op_id = f"beir_{ds}_{src_k}_to_{tgt_k}"
        faiss_name = f"beir_{ds}_{src_k}_ivf{nlist}_opq48.faiss"
        if ds in ("nfcorpus", "scifact"):
            ref_m = j_nq["specialized_beir_domains"][f"{ds}_{src_k}_to_{tgt_k}"]["methods"]["CARAT_PQ_Full"]
        elif ds == "quora":
            ref_m = j_beir["benchmarks"][f"quora_523k_{src_k}_to_{tgt_k}"]["methods"]["CARAT_PQ_Full"]
        else:
            ref_m = j_beir["benchmarks"][f"{ds}_{src_k}_to_{tgt_k}"]["methods"]["CARAT_PQ_Full"]
        _register_eval(
            eval_id=op_id,
            operator_suite_id=op_id,
            paper_table="Table 2",
            src_faiss=IDX_DIR / faiss_name,
            index_rel=f"eval_indices/{faiss_name}",
            q1=q1,
            nprobe=16,
            primary_metric="NDCG@10",
            secondary_metric="R@100",
            paper_fp32_primary=ref_m["NDCG@10"],
            paper_fp32_secondary=ref_m["R@100"],
            gt_positives=gt_beir_cache[ds],
        )

    # 2. 8 Vision, Same-Dimension, Open-Set & Cross-Modal Suites (Table 3)
    dn_meta = np.load(CACHE_ROOT / "domainnet" / "metadata.npz")
    for tgt_k in ["siglip2_b16", "dinov2_b14", "clip_l14"]:
        dn_t = np.load(CACHE_ROOT / "domainnet" / f"{tgt_k}.npz")
        op_id = f"domainnet_clip_b16_to_{tgt_k}"
        ref_m = j_vis[f"domainnet_clipb16_to_{tgt_k}"]["methods"]["CARAT_PQ_Full"]
        _register_eval(
            eval_id=op_id,
            operator_suite_id=op_id,
            paper_table="Table 3",
            src_faiss=IDX_DIR / "dn_clipb16_opq64_ivf128.faiss",
            index_rel="eval_indices/dn_clipb16_opq64_ivf128.faiss",
            q1=dn_t["query"],
            nprobe=16,
            primary_metric="mAP@100",
            secondary_metric="R@1",
            paper_fp32_primary=ref_m["mAP@100"],
            paper_fp32_secondary=ref_m["R@1"],
            query_labels=dn_meta["query_labels"],
            gallery_labels=dn_meta["gallery_labels"],
        )

    dn_dino = np.load(CACHE_ROOT / "domainnet" / "dinov2_b14.npz")
    ref_same = j_vis["domainnet_clipl14_to_dinov2_b14"]["methods"]["CARAT_PQ_Full"]
    _register_eval(
        eval_id="domainnet_clip_l14_to_dinov2_b14",
        operator_suite_id="domainnet_clip_l14_to_dinov2_b14",
        paper_table="Table 3",
        src_faiss=IDX_DIR / "dn_clip_l14_opq64_ivf128.faiss",
        index_rel="eval_indices/dn_clip_l14_opq64_ivf128.faiss",
        q1=dn_dino["query"],
        nprobe=16,
        primary_metric="mAP@100",
        secondary_metric="R@1",
        paper_fp32_primary=ref_same["mAP@100"],
        paper_fp32_secondary=ref_same["R@1"],
        query_labels=dn_meta["query_labels"],
        gallery_labels=dn_meta["gallery_labels"],
    )

    sop_meta = np.load(CACHE_ROOT / "sop" / "metadata.npz")
    tgal_mask = sop_meta["test_mask_gal"]
    tqry_indices = np.where(sop_meta["test_mask_qry"])[0][:5000]
    for tgt_k in ["siglip2_b16", "dinov2_b14"]:
        sop_t = np.load(CACHE_ROOT / "sop" / f"{tgt_k}.npz")
        op_id = f"sop80k_clip_b16_to_{tgt_k}"
        ref_m = j_vis[f"sop_80k_clipb16_to_{tgt_k}"]["methods"]["CARAT_PQ_Full"]
        _register_eval(
            eval_id=op_id,
            operator_suite_id=op_id,
            paper_table="Table 3",
            src_faiss=IDX_DIR / "sop80k_clipb16_ivf512_opq64.faiss",
            index_rel="eval_indices/sop80k_clipb16_ivf512_opq64.faiss",
            q1=sop_t["query_all"][tqry_indices],
            nprobe=16,
            primary_metric="mAP@100",
            secondary_metric="R@1",
            paper_fp32_primary=ref_m["mAP@100"],
            paper_fp32_secondary=ref_m["R@1"],
            query_labels=sop_meta["qry_cls"][tqry_indices],
            gallery_labels=sop_meta["gal_cls"][tgal_mask],
        )

    coco_meta = np.load(CACHE_ROOT / "mscoco5k" / "metadata.npz")
    gt_coco = [{int(gid)} for gid in coco_meta["caption_to_gal_id"]]
    for tgt_k in ["siglip2_b16", "clip_l14"]:
        coco_t = np.load(CACHE_ROOT / "mscoco5k" / f"{tgt_k}.npz")
        op_id = f"mscoco23k_t2i_clip_b16_to_{tgt_k}"
        ref_m = j_vis[f"mscoco23k_t2i_clipb16_to_{tgt_k}"]["methods"]["CARAT_PQ_Full"]
        _register_eval(
            eval_id=op_id,
            operator_suite_id=op_id,
            paper_table="Table 3",
            src_faiss=IDX_DIR / "mscoco23k_clipb16_ivf128_opq64.faiss",
            index_rel="eval_indices/mscoco23k_clipb16_ivf128_opq64.faiss",
            q1=coco_t["qry_txt"],
            nprobe=16,
            primary_metric="mAP@100",
            secondary_metric="R@1",
            paper_fp32_primary=ref_m["mAP@100"],
            paper_fp32_secondary=ref_m["R@1"],
            gt_positives=gt_coco,
        )

    # 3. 2 Million-Scale Real Wikipedia Suites (BEIR NQ-1M, Table 6, nprobe=16)
    nq_dir = CACHE_ROOT / "beir" / "nq_1m"
    nq_meta = np.load(nq_dir / "meta_and_queries.npz", allow_pickle=True)
    nq_gt = [set(int(x) for x in arr) for arr in nq_meta["gt_positives"]]
    q1_nq_bge = nq_meta["q1"]
    q1_nq_e5 = np.load(nq_dir / "e5_large_1024_cal_and_queries.npz")["q1"]

    ref_nq_e5 = j_nq["nq_1m_real_text_benchmark"]["nprobe_sweeps_e5_large"]["16"]["CARAT_PQ_CPU_FP32"]
    _register_eval(
        eval_id="nq1m_minilm_l6_384_to_e5_large_1024",
        operator_suite_id="nq1m_minilm_l6_384_to_e5_large_1024",
        paper_table="Table 6",
        src_faiss=IDX_DIR / "beir_nq1m_minilm_384_ivf1024_opq48.faiss",
        index_rel="eval_indices/beir_nq1m_minilm_384_ivf1024_opq48.faiss",
        q1=q1_nq_e5,
        nprobe=16,
        primary_metric="NDCG@10",
        secondary_metric="R@100",
        paper_fp32_primary=ref_nq_e5["NDCG@10"],
        paper_fp32_secondary=ref_nq_e5["R@100"],
        gt_positives=nq_gt,
    )
    ref_nq_bge = j_nq["nq_1m_real_text_benchmark"]["nprobe_sweeps_bge_large"]["16"]["CARAT_PQ_CPU_FP32"]
    _register_eval(
        eval_id="nq1m_minilm_l6_384_to_bge_large_1024",
        operator_suite_id="nq1m_minilm_l6_384_to_bge_large_1024",
        paper_table="Table 6",
        src_faiss=IDX_DIR / "beir_nq1m_minilm_384_ivf1024_opq48.faiss",
        index_rel="eval_indices/beir_nq1m_minilm_384_ivf1024_opq48.faiss",
        q1=q1_nq_bge,
        nprobe=16,
        primary_metric="NDCG@10",
        secondary_metric="R@100",
        paper_fp32_primary=ref_nq_bge["NDCG@10"],
        paper_fp32_secondary=ref_nq_bge["R@100"],
        gt_positives=nq_gt,
    )

    # 4. Ten-Million-Scale (10M) Production IVF4096-OPQ64 Visual (nprobe=8) & Zero-Shot T2I (nprobe=16) (Table 4)
    dn_sig = np.load(CACHE_ROOT / "domainnet" / "siglip2_b16.npz")
    coco_sig = np.load(CACHE_ROOT / "mscoco5k" / "siglip2_b16.npz")
    n_coco_g = int(np.load(CACHE_ROOT / "mscoco5k" / "clip_b16.npz")["gal_img"].shape[0])
    n_dn_g = int(dn_sig["gallery"].shape[0])
    gal_labels_10m = np.full((10_000_000,), -1, dtype=np.int32)
    gal_labels_10m[n_coco_g : n_coco_g + n_dn_g] = dn_meta["gallery_labels"]

    ref_10m_vis = j_p10["production_10m_benchmark"]["visual_dual_track_10m"]["8"]["cpu_carat_openmp"]
    _register_eval(
        eval_id="prod10m_clip_b16_to_siglip2_b16",
        operator_suite_id="prod10m_clip_b16_to_siglip2_b16",
        paper_table="Table 4",
        src_faiss=IDX_DIR / "10m_clipb16_ivf4096_opq64.faiss",
        index_rel="eval_indices/10m_clipb16_ivf4096_opq64.faiss",
        q1=dn_sig["query"],
        nprobe=8,
        primary_metric="mAP@100",
        secondary_metric="R@1",
        paper_fp32_primary=ref_10m_vis["mAP@100"],
        paper_fp32_secondary=ref_10m_vis["R@1"],
        query_labels=dn_meta["query_labels"],
        gallery_labels=gal_labels_10m,
    )

    ref_10m_t2i = j_p10["production_10m_benchmark"]["cross_modal_t2i_10m"]["16"]["CARAT_NativeRoute_Full"]
    _register_eval(
        eval_id="prod10m_t2i_clip_b16_to_siglip2_b16",
        operator_suite_id="prod10m_clip_b16_to_siglip2_b16",
        paper_table="Table 4",
        src_faiss=IDX_DIR / "10m_clipb16_ivf4096_opq64.faiss",
        index_rel="eval_indices/10m_clipb16_ivf4096_opq64.faiss",
        q1=coco_sig["qry_txt"][:3500],
        nprobe=16,
        primary_metric="mAP@100",
        secondary_metric="R@10",
        paper_fp32_primary=ref_10m_t2i["mAP@100"],
        paper_fp32_secondary=ref_10m_t2i["R@10"],
        gt_positives=gt_coco[:3500],
    )

    manifest["num_eval_indices"] = len(index_registry)
    manifest["num_eval_suites"] = len(eval_suites)
    manifest["eval_indices_total_size_mib"] = round(
        sum(v["size_bytes"] for v in index_registry.values()) / (1024.0 ** 2), 2
    )
    manifest["eval_queries_total_size_mib"] = round(
        sum((OUT_CKPT_DIR / e["queries_path"]).stat().st_size for e in eval_suites) / (1024.0 ** 2), 2
    )
    manifest["eval_indices"] = list(index_registry.values())
    manifest["eval_suites"] = eval_suites
    manifest_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Refresh SHA256SUMS.txt covering operators, eval_indices, eval_queries, MANIFEST.json, and README.md
    sha_lines: List[str] = []
    for o in manifest["operators"]:
        sha_lines.append(f"{o['sha256']}  {o['path']}")
    for idx_v in manifest["eval_indices"]:
        sha_lines.append(f"{idx_v['sha256']}  {idx_v['path']}")
    for ev in eval_suites:
        sha_lines.append(f"{ev['queries_sha256']}  {ev['queries_path']}")
    sha_lines.append(f"{sha256_file(manifest_p)}  MANIFEST.json")
    readme_p = OUT_CKPT_DIR / "README.md"
    if readme_p.is_file():
        sha_lines.append(f"{sha256_file(readme_p)}  README.md")
    (OUT_CKPT_DIR / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    print(
        f"\n[Export Eval Bundles OK] {len(eval_suites)} evaluation suites + {len(index_registry)} frozen .faiss indices "
        f"(indices={manifest['eval_indices_total_size_mib']:.2f} MiB, queries={manifest['eval_queries_total_size_mib']:.2f} MiB)"
    )


if __name__ == "__main__":
    main()
