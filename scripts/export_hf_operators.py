"""Export all 23 calibrated CARAT-PQ .safetensors operators (FP16 S_lut), MANIFEST.json, SHA256SUMS.txt & HF README."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from carat_pq import (
    CARATPQConfig,
    CARATPQTransport,
    add_progress_args,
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
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _require_cached_file(path: Path) -> Path:
    if not path.exists():
        raise SystemExit(
            f"[export_hf_operators] Missing prerequisite cached asset: {path}\n"
            "Run `./reproduce_all.sh --full` (Stages 1-7) first to extract embeddings and build all 23 benchmark FAISS indices."
        )
    return path


def load_cached_snapshot(faiss_path: Path, d0: int, nlist: int, M: int, use_opq: bool = True):
    _require_cached_file(faiss_path)
    snap = load_faiss_ivfpq_snapshot(faiss_path)
    if (snap.d0, snap.nlist, snap.M, snap.use_opq) != (d0, nlist, M, use_opq):
        raise ValueError(
            f"Cached index geometry mismatch at {faiss_path}: expected {(d0, nlist, M, use_opq)}, "
            f"got {(snap.d0, snap.nlist, snap.M, snap.use_opq)}"
        )
    return snap


def export_one(
    rel_path: str,
    suite_id: str,
    domain: str,
    src_model: str,
    tgt_model: str,
    snap,
    z0_cal: np.ndarray,
    z1_cal: np.ndarray,
    manifest_entries: List[Dict[str, Any]],
) -> None:
    cfg = CARATPQConfig(norm_lut_dtype="fp16")
    tr = CARATPQTransport(cfg, device="cuda").fit(snap, z0_cal, z1_cal)
    out_p = OUT_CKPT_DIR / rel_path
    tr.save_safetensors(
        out_p,
        extra_metadata={
            "suite_id": suite_id,
            "domain": domain,
            "source_encoder": src_model,
            "target_encoder": tgt_model,
            "n_cal": str(z0_cal.shape[0]),
        },
    )
    # Round-trip deserialization & manifold invariant check (both snapshot-free & snapshot-bound)
    op_detached = CARATPQTransport.from_safetensors(out_p, snapshot=None, device="cpu")
    op_detached.bind_snapshot(snap)
    _ = CARATPQTransport.from_safetensors(out_p, snap, device="cpu")
    digest = sha256_file(out_p)
    size_mb = out_p.stat().st_size / (1024.0 ** 2)
    print(f"[Export OK] {rel_path} (N_cal={z0_cal.shape[0]}, {size_mb:.2f} MiB, sha256={digest[:12]}...)")
    manifest_entries.append(
        {
            "suite_id": suite_id,
            "path": rel_path,
            "domain": domain,
            "source_encoder": src_model,
            "target_encoder": tgt_model,
            "d0": int(tr.d0),
            "d1": int(tr.d1),
            "Kc": int(tr.Kc),
            "M_pq": int(tr.M_pq),
            "n_cal": int(z0_cal.shape[0]),
            "norm_lut_dtype": "fp16",
            "size_bytes": int(out_p.stat().st_size),
            "size_mib": round(size_mb, 3),
            "sha256": digest,
            "fit_stats": tr.fit_stats,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export all 23 pre-calibrated CARAT-PQ .safetensors operators with MANIFEST.json and SHA256SUMS.txt."
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    add_progress_args(parser)
    args = parser.parse_args()
    seed_everything(args.seed)

    OUT_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_entries: List[Dict[str, Any]] = []

    # 1. 12 BEIR Text LLM RAG Suites (1 same-dimension + 11 cross-dimension; exact 1:1 N_cal parity with Table 2)
    beir_specs: List[Tuple[str, str, str, int]] = [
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
    cal_cache: Dict[str, np.ndarray] = {}
    for ds, src_k, tgt_k, nlist in beir_specs:
        if ds not in cal_cache:
            _, _, _, raw_cal_idx = load_beir_corpus_and_test_queries(ds)
            if ds == "scifact":
                raw_cal_idx = raw_cal_idx[:3000]
            elif ds == "nfcorpus":
                raw_cal_idx = raw_cal_idx[:2000]
            cal_cache[ds] = raw_cal_idx
        cal_idx = cal_cache[ds]
        z0 = np.load(_require_cached_file(CACHE_ROOT / "beir" / ds / f"{src_k}.npz"))["corpus"][cal_idx]
        z1 = np.load(_require_cached_file(CACHE_ROOT / "beir" / ds / f"{tgt_k}.npz"))["corpus"][cal_idx]
        snap = load_cached_snapshot(IDX_DIR / f"beir_{ds}_{src_k}_ivf{nlist}_opq48.faiss", d0=384, nlist=nlist, M=48)
        sid = f"beir_{ds}_{src_k}_to_{tgt_k}"
        export_one(
            f"beir_rag/{sid}.safetensors", sid, f"beir_{ds}", src_k, tgt_k, snap, z0, z1, manifest_entries
        )

    # 2. 8 Visual, Class-Disjoint Open-Set & Zero-Shot Cross-Modal Suites (7 cross-dim + 1 same-dim)
    dn_b16 = np.load(_require_cached_file(CACHE_ROOT / "domainnet" / "clip_b16.npz"))
    snap_dn = load_cached_snapshot(IDX_DIR / "dn_clipb16_opq64_ivf128.faiss", d0=512, nlist=128, M=64)
    for tgt_k in ["siglip2_b16", "dinov2_b14", "clip_l14"]:
        dn_t = np.load(_require_cached_file(CACHE_ROOT / "domainnet" / f"{tgt_k}.npz"))
        sid = f"domainnet_clip_b16_to_{tgt_k}"
        export_one(
            f"vision_crossmodal/{sid}.safetensors", sid, "domainnet_vision", "clip_b16", tgt_k,
            snap_dn, dn_b16["cal"], dn_t["cal"], manifest_entries
        )

    dn_l14 = np.load(_require_cached_file(CACHE_ROOT / "domainnet" / "clip_l14.npz"))
    dn_dino = np.load(_require_cached_file(CACHE_ROOT / "domainnet" / "dinov2_b14.npz"))
    snap_dn_l14 = load_cached_snapshot(IDX_DIR / "dn_clip_l14_opq64_ivf128.faiss", d0=768, nlist=128, M=64)
    export_one(
        "vision_crossmodal/domainnet_clip_l14_to_dinov2_b14.safetensors",
        "domainnet_clip_l14_to_dinov2_b14",
        "domainnet_vision_same_dim",
        "clip_l14",
        "dinov2_b14",
        snap_dn_l14,
        dn_l14["cal"],
        dn_dino["cal"],
        manifest_entries,
    )

    sop_meta = np.load(_require_cached_file(CACHE_ROOT / "sop" / "metadata.npz"))
    sop_b16 = np.load(_require_cached_file(CACHE_ROOT / "sop" / "clip_b16.npz"))
    cal_mask = sop_meta["cal_mask_gal"]
    rng_sop = np.random.default_rng(42)
    cal_sop_10k = rng_sop.choice(np.where(cal_mask)[0], size=10000, replace=False)
    snap_sop = load_cached_snapshot(IDX_DIR / "sop80k_clipb16_ivf512_opq64.faiss", d0=512, nlist=512, M=64)
    for tgt_k in ["siglip2_b16", "dinov2_b14"]:
        sop_t = np.load(_require_cached_file(CACHE_ROOT / "sop" / f"{tgt_k}.npz"))
        sid = f"sop80k_clip_b16_to_{tgt_k}"
        export_one(
            f"vision_crossmodal/{sid}.safetensors", sid, "sop_openset", "clip_b16", tgt_k,
            snap_sop, sop_b16["gallery_all"][cal_sop_10k], sop_t["gallery_all"][cal_sop_10k], manifest_entries
        )

    coco_b16 = np.load(_require_cached_file(CACHE_ROOT / "mscoco5k" / "clip_b16.npz"))
    snap_cm = load_cached_snapshot(IDX_DIR / "mscoco23k_clipb16_ivf128_opq64.faiss", d0=512, nlist=128, M=64)
    z0_cm = np.concatenate([coco_b16["cal_img"], dn_b16["cal"]], axis=0)
    for tgt_k in ["siglip2_b16", "clip_l14"]:
        coco_t = np.load(_require_cached_file(CACHE_ROOT / "mscoco5k" / f"{tgt_k}.npz"))
        dn_t = np.load(_require_cached_file(CACHE_ROOT / "domainnet" / f"{tgt_k}.npz"))
        z1_cm = np.concatenate([coco_t["cal_img"], dn_t["cal"]], axis=0)
        sid = f"mscoco23k_t2i_clip_b16_to_{tgt_k}"
        export_one(
            f"vision_crossmodal/{sid}.safetensors", sid, "mscoco_zeroshot_t2i", "clip_b16", tgt_k,
            snap_cm, z0_cm, z1_cm, manifest_entries
        )

    # 3. 2 Million-Scale 100%-Real Wikipedia Suites (BEIR NQ-1M)
    nq_dir = CACHE_ROOT / "beir" / "nq_1m"
    nq_meta = np.load(_require_cached_file(nq_dir / "meta_and_queries.npz"), allow_pickle=True)
    nq_cal_idx = nq_meta["cal_indices"]
    g0_mmap = np.load(_require_cached_file(nq_dir / "minilm_l6_384_corpus.npy"), mmap_mode="r")
    z0_nq = np.asarray(g0_mmap[nq_cal_idx], dtype=np.float32)
    g1_bge_mmap = np.load(_require_cached_file(nq_dir / "bge_large_1024_corpus.npy"), mmap_mode="r")
    z1_nq_bge = np.asarray(g1_bge_mmap[nq_cal_idx], dtype=np.float32)
    z1_nq_e5 = np.load(_require_cached_file(nq_dir / "e5_large_1024_cal_and_queries.npz"))["z1_cal"]
    snap_nq = load_cached_snapshot(IDX_DIR / "beir_nq1m_minilm_384_ivf1024_opq48.faiss", d0=384, nlist=1024, M=48)

    export_one(
        "million_scale/nq1m_minilm_l6_384_to_e5_large_1024.safetensors",
        "nq1m_minilm_l6_384_to_e5_large_1024", "beir_nq_1m_real_wikipedia", "minilm_l6_384", "e5_large_1024",
        snap_nq, z0_nq, z1_nq_e5, manifest_entries
    )
    export_one(
        "million_scale/nq1m_minilm_l6_384_to_bge_large_1024.safetensors",
        "nq1m_minilm_l6_384_to_bge_large_1024", "beir_nq_1m_real_wikipedia", "minilm_l6_384", "bge_large_1024",
        snap_nq, z0_nq, z1_nq_bge, manifest_entries
    )

    # 4. 1 Ten-Million-Scale (10M) Production IVF4096-OPQ64 Operator
    snap_10m = load_cached_snapshot(IDX_DIR / "10m_clipb16_ivf4096_opq64.faiss", d0=512, nlist=4096, M=64)
    rng_10m = np.random.default_rng(2026)
    cal_sop_4k = rng_10m.choice(np.where(cal_mask)[0], size=4000, replace=False)
    coco_sig = np.load(CACHE_ROOT / "mscoco5k" / "siglip2_b16.npz")
    dn_sig = np.load(CACHE_ROOT / "domainnet" / "siglip2_b16.npz")
    sop_sig = np.load(CACHE_ROOT / "sop" / "siglip2_b16.npz")
    z0_10m = np.concatenate([coco_b16["cal_img"], dn_b16["cal"], sop_b16["gallery_all"][cal_sop_4k]], axis=0)
    z1_10m = np.concatenate([coco_sig["cal_img"], dn_sig["cal"], sop_sig["gallery_all"][cal_sop_4k]], axis=0)
    export_one(
        "million_scale/prod10m_clip_b16_to_siglip2_b16.safetensors",
        "prod10m_clip_b16_to_siglip2_b16", "production_10m_ivf4096_opq64", "clip_b16", "siglip2_b16",
        snap_10m, z0_10m, z1_10m, manifest_entries
    )

    total_bytes = sum(e["size_bytes"] for e in manifest_entries)
    manifest_p = OUT_CKPT_DIR / "MANIFEST.json"
    prev_manifest = {}
    if manifest_p.is_file():
        try:
            prev_manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        except Exception:
            prev_manifest = {}

    manifest_obj = {
        "project": "CARAT-PQ",
        "format_version": "carat_pq_v1",
        "num_operators": len(manifest_entries),
        "total_size_bytes": total_bytes,
        "total_size_mib": round(total_bytes / (1024.0 ** 2), 2),
        "exported_operator_config": CARATPQConfig(norm_lut_dtype="fp16").__dict__,
        "operators": manifest_entries,
    }
    if prev_manifest.get("eval_indices") and prev_manifest.get("eval_suites"):
        for k_keep in (
            "num_eval_indices",
            "num_eval_suites",
            "eval_indices_total_size_mib",
            "eval_queries_total_size_mib",
            "eval_indices",
            "eval_suites",
        ):
            if k_keep in prev_manifest:
                manifest_obj[k_keep] = prev_manifest[k_keep]
    manifest_p.write_text(json.dumps(manifest_obj, indent=2) + "\n", encoding="utf-8")

    # Write HF Model Card README.md inside checkpoints/
    hf_readme = f"""---
license: mit
library_name: safetensors
tags:
  - vector-database
  - product-quantization
  - faiss
  - approximate-nearest-neighbor-search
  - retrieval-augmented-generation
  - backward-compatible-learning
  - cross-modal-retrieval
---

# CARAT-PQ: Pre-Calibrated Zero-Reindex Codebook-Adjoint Transport Operators & Evaluation Bundles (`v1.0.2`)

This repository hosts all **{len(manifest_entries)} pre-calibrated `.safetensors` CARAT-PQ operators** (`{manifest_obj['total_size_mib']:.2f} MiB` total, hardware `FP16` static norm lookup tables `S_lut`), **12 deduplicated frozen legacy `.faiss` indices** (`eval_indices/*.faiss`, `814.30 MiB`), and **24 zero-pickle (`allow_pickle=False`) compressed CSR/label query bundles** (`eval_queries/*.npz`, `160.59 MiB`) for **CARAT-PQ** (*Codebook-Adjoint Regularized Asymmetric Transport for Zero-Reindex Cross-Model Upgrades in Product-Quantized Vector Databases*).

- **Code & Benchmark Suite:** [`https://github.com/Sharizilla/CARAT-PQ`](https://github.com/Sharizilla/CARAT-PQ) (Zenodo Software `v1.0.2`: [`10.5281/zenodo.25273229`](https://doi.org/10.5281/zenodo.25273229), Concept DOI: [`10.5281/zenodo.25265411`](https://doi.org/10.5281/zenodo.25265411))
- **Preprint & Supplementary Proofs:** [`10.5281/zenodo.25265417`](https://doi.org/10.5281/zenodo.25265417)

## Contents & Integrity Verification

- `beir_rag/` (12 operators): `FiQA` (including same-dimension `384-D -> 384-D` and cross-dimension `384-D -> 768-D / 1024-D`), `SCIDOCS`, `NFCorpus` (`N_cal=505`), `SciFact` (`N_cal=3,000`), and `Quora-523k` (`IVF-OPQ48`).
- `vision_crossmodal/` (8 operators): `DomainNet` (three `512-D -> 768-D` upgrades plus same-dimension `CLIP-L/14 768-D -> DINOv2-B/14 768-D`), class-disjoint `SOP 80k`, and zero-shot `MSCOCO T2I` (`IVF-OPQ64`).
- `million_scale/` (3 operators):
  - `nq1m_minilm_l6_384_to_e5_large_1024.safetensors` & `nq1m_minilm_l6_384_to_bge_large_1024.safetensors` (`1,000,000` real Wikipedia passages, `IVF1024-OPQ48`);
  - `prod10m_clip_b16_to_siglip2_b16.safetensors` (`10,000,000`-vector `IVF4096-OPQ64` index).
- `eval_indices/` (12 `.faiss` snapshots, `814.30 MiB`) & `eval_queries/` (24 zero-pickle `.npz` CSR/label query bundles, `160.59 MiB`): Enables `0.00-pp` exact paper-table reproduction via `carat-pq hub-eval` on CPU or GPU without downloading 40+ GiB of raw corpora.
- `MANIFEST.json`: Complete dimensions, `exported_operator_config`, `fit_stats` (warm-session batch export timings, e.g., `0.52 s` / `0.62 s` on `NQ-1M`, vs. first-call cold-session `1.70 s` / `0.49 s` in Table 6 including initial LAPACK/OpenMP & CUDA workspace initialization), byte sizes, SHA-256 checksums, and paper reference metrics for all {len(manifest_entries)} operators and 24 evaluation suites.
- `SHA256SUMS.txt`: Verifiable via `sha256sum -c SHA256SUMS.txt`.
- **Memory Accounting (`metadata_mb_active` vs. `.safetensors` Size):** Online C++17 `search_cpu()` retains only `(W_glob_rot, h_cells, nu_native, S_lut)` (`153.50 MiB` at 10M, `33.50 MiB` on `NQ-1M` in binary `MiB = 2^20 B`), while each `.safetensors` archive (e.g., `163.51 MiB` at 10M) additionally serializes offline manifold-isometry and legacy-routing audit tensors (`W_glob` `1.50 MiB`, `mu_legacy` `8.00 MiB`, `pq_codebooks` `0.50 MiB`, plus means/bias `0.0078 MiB` = `+10.01 MiB`). Alongside the `uint8` PQ codes (`610.35 MiB` at 10M, `45.78 MiB` on `NQ-1M`), FAISS and CARAT-PQ share the identical `N x 8 B` `int64` document-ID array (`76.29 MiB` / `7.63 MiB`).

## One-Command Pulling, SHA-256 Verification & Exact Paper Table Reproduction (`carat-pq` CLI & Python SDK)

```bash
# 1. List all 23 hosted operators, verify SHA-256 + manifold invariants, and benchmark C++17/CUDA search latency (zero datasets required):
carat-pq hub-list
carat-pq hub-inspect beir_scifact_minilm_l6_384_to_e5_large_1024 --bench-kernel
carat-pq hub-inspect prod10m_clip_b16_to_siglip2_b16 --bench-kernel

# 2. Reproduce exact 0.00-pp paper-table metrics (Tables 2, 3, 4 & 6) on CPU or GPU directly from hosted frozen .faiss indices + zero-pickle queries:
carat-pq hub-eval beir_scifact_minilm_l6_384_to_e5_large_1024
carat-pq hub-eval nq1m_minilm_l6_384_to_e5_large_1024
carat-pq hub-eval prod10m_clip_b16_to_siglip2_b16
carat-pq hub-eval --all --skip-10m

# 3. Or pass `hf://` directly to `carat-pq search` against a local frozen .faiss index:
carat-pq search --faiss-index beir_nq1m_minilm_384_ivf1024_opq48.faiss --operator hf://nq1m_minilm_l6_384_to_e5_large_1024 --queries q1.npy
```

```python
from carat_pq import CARATPQTransport, evaluate_hub_suite, list_hub_eval_suites, list_hub_operators

# 1. Pull & cryptographically verify any operator directly from Sanicee/CARAT-PQ (zero extra dependencies beyond core carat-pq):
print(len(list_hub_operators()), len(list_hub_eval_suites()))  # 23, 24
op_meta = CARATPQTransport.from_hub("nq1m_minilm_l6_384_to_e5_large_1024", snapshot=None)

# 2. Either mount synthetic compressed codes for instant zero-dataset kernel profiling, or evaluate any paper suite to 0.00 pp:
op_meta.bind_synthetic_codes(n_docs=65536, seed=42)
scores, ids, stats = op_meta.search_cpu(q1_queries, topk=100, nprobe=16)
res = evaluate_hub_suite("beir_scifact_minilm_l6_384_to_e5_large_1024")
```
"""
    readme_p = OUT_CKPT_DIR / "README.md"
    readme_p.write_text(hf_readme, encoding="utf-8")

    # Generate SHA256SUMS.txt covering all .safetensors (+ eval_indices/eval_queries if present) + MANIFEST.json + README.md
    sha_lines = []
    for e in manifest_entries:
        sha_lines.append(f"{e['sha256']}  {e['path']}")
    for idx_v in manifest_obj.get("eval_indices", []):
        sha_lines.append(f"{idx_v['sha256']}  {idx_v['path']}")
    for ev in manifest_obj.get("eval_suites", []):
        sha_lines.append(f"{ev['queries_sha256']}  {ev['queries_path']}")
    sha_lines.append(f"{sha256_file(manifest_p)}  MANIFEST.json")
    sha_lines.append(f"{sha256_file(readme_p)}  README.md")
    (OUT_CKPT_DIR / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    print(f"\n[All Done] Exported {len(manifest_entries)} verified .safetensors operators ({manifest_obj['total_size_mib']:.2f} MiB) to {OUT_CKPT_DIR}")


if __name__ == "__main__":
    main()
