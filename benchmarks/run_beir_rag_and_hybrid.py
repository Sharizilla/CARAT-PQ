"""BEIR Text LLM RAG Cross-Dimension Upgrades (384D -> 768D / 1024D) & Hybrid Native Streaming Ingestion."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time
import urllib.request
import zipfile
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from carat_pq import (
    AdaptiveProgress,
    CARATPQConfig,
    CARATPQTransport,
    CompressedPQSnapshot,
    add_progress_args,
    build_faiss_ivfpq_snapshot,
    collect_run_metadata,
    compute_spearman_gumbel_fusion_weights,
    configure_cpu_threads,
    evaluate_retrieval,
    fuse_hybrid_shard_scores,
    print_stage,
    reset_gpu_peak_mem,
    seed_everything,
)
from carat_pq.baselines import (
    apply_linear_map,
    apply_mlp_adapter,
    apply_procrustes_q2l,
    fit_drift_adapter_mlp,
    fit_rectangular_procrustes_q2l,
    fit_ridge_linear_q2l,
    run_dmr_rebuild_baseline,
)

BEIR_ROOT = Path(os.environ.get("CARAT_BEIR_ROOT", str(Path.home() / "work" / "datasets" / "beir")))
TEXT_MODEL_ROOT = Path(os.environ.get("CARAT_TEXT_MODEL_ROOT", str(Path.home() / "work" / "models" / "text_rag")))
_BASE_CACHE = Path(os.environ.get("CARAT_CACHE_ROOT", str(ROOT / "cache")))
CACHE_ROOT = _BASE_CACHE / "beir"
IDX_CACHE_ROOT = _BASE_CACHE / "indices"
OUT_ROOT = Path(os.environ.get("CARAT_OUT_ROOT", str(ROOT / "outputs")))
ACTIVE_CONFIG_PATH: Path | None = None


def _build_cfg(**overrides: Any) -> CARATPQConfig:
    return CARATPQConfig.from_yaml(ACTIVE_CONFIG_PATH, **overrides)

# (hf_repo_id, pooling_mode, query_prefix, passage_prefix, max_len_default)
TEXT_MODEL_SPECS: Dict[str, Tuple[str, str, str, str, int]] = {
    "minilm_l6_384": (
        "sentence-transformers/all-MiniLM-L6-v2",
        "mean",
        "",
        "",
        256,
    ),
    "bge_small_384": (
        "BAAI/bge-small-en-v1.5",
        "cls",
        "Represent this sentence for searching relevant passages: ",
        "",
        256,
    ),
    "bge_base_768": (
        "BAAI/bge-base-en-v1.5",
        "cls",
        "Represent this sentence for searching relevant passages: ",
        "",
        256,
    ),
    "bge_large_1024": (
        "BAAI/bge-large-en-v1.5",
        "cls",
        "Represent this sentence for searching relevant passages: ",
        "",
        256,
    ),
    "e5_large_1024": (
        "intfloat/e5-large-v2",
        "mean",
        "query: ",
        "passage: ",
        256,
    ),
}


def ensure_beir_dataset(ds_name: str) -> Path:
    BEIR_ROOT.mkdir(parents=True, exist_ok=True)
    ds_dir = BEIR_ROOT / ds_name
    if (ds_dir / "corpus.jsonl").exists() and (ds_dir / "queries.jsonl").exists():
        return ds_dir

    url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{ds_name}.zip"
    zip_path = BEIR_ROOT / f"{ds_name}.zip"
    if not zip_path.exists():
        print(f"[BEIR] Downloading {url} ...")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=180) as resp, open(zip_path, "wb") as f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
    print(f"[BEIR] Unpacking {zip_path} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(BEIR_ROOT)
    return ds_dir


def ensure_local_text_model(model_key: str) -> Path:
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    from huggingface_hub import snapshot_download

    repo_id = TEXT_MODEL_SPECS[model_key][0]
    local_dir = TEXT_MODEL_ROOT / model_key
    if (local_dir / "config.json").exists() and (local_dir / "model.safetensors").exists():
        return local_dir
    local_dir.mkdir(parents=True, exist_ok=True)

    # Optional token from standard HF environment variables for official huggingface.co CDN
    hf_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None

    print(f"[HF] Downloading safetensors weights for {repo_id} -> {local_dir} ...")
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(local_dir),
        token=hf_tok,
        allow_patterns=[
            "*.json",
            "vocab.txt",
            "merges.txt",
            "sentencepiece*",
            "model.safetensors",
        ],
    )
    return local_dir


def load_beir_corpus_and_test_queries(
    ds_name: str, max_test_queries: int = 5000
) -> Tuple[List[str], List[str], List[Set[int]], np.ndarray]:
    """Load BEIR corpus texts, test query texts, positive gallery index sets, and strictly leak-free cal indices."""
    ds_dir = ensure_beir_dataset(ds_name)

    doc_id_to_idx: Dict[str, int] = {}
    corpus_texts: List[str] = []
    with open(ds_dir / "corpus.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            did = str(obj["_id"])
            title = (obj.get("title") or "").strip()
            text = (obj.get("text") or "").strip()
            full_txt = f"{title}. {text}".strip(". ").strip() if title else text
            doc_id_to_idx[did] = len(corpus_texts)
            corpus_texts.append(full_txt if full_txt else " ")

    raw_queries: Dict[str, str] = {}
    with open(ds_dir / "queries.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            raw_queries[str(obj["_id"])] = (obj.get("text") or "").strip()

    qrels_map: Dict[str, Set[int]] = {}
    all_positive_doc_indices: Set[int] = set()
    with open(ds_dir / "qrels" / "test.tsv", "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader, None)
        for row in reader:
            if len(row) < 3:
                continue
            qid, cid, score_s = str(row[0]), str(row[1]), row[2]
            try:
                sc = float(score_s)
            except ValueError:
                continue
            if sc > 0 and qid in raw_queries and cid in doc_id_to_idx:
                g_idx = doc_id_to_idx[cid]
                qrels_map.setdefault(qid, set()).add(g_idx)
                all_positive_doc_indices.add(g_idx)

    sorted_qids = sorted(qrels_map.keys())
    if len(sorted_qids) > max_test_queries:
        rng_q = np.random.default_rng(42)
        sel_q = sorted(rng_q.choice(len(sorted_qids), size=max_test_queries, replace=False).tolist())
        sorted_qids = [sorted_qids[i] for i in sel_q]

    query_texts = [raw_queries[qid] for qid in sorted_qids]
    gt_positives = [qrels_map[qid] for qid in sorted_qids]

    # Strictly non-test-positive unlabeled calibration pool (zero query overlap, zero ground-truth positive doc overlap)
    n_corpus = len(corpus_texts)
    non_pos_mask = np.ones(n_corpus, dtype=bool)
    if all_positive_doc_indices:
        non_pos_mask[np.fromiter(all_positive_doc_indices, dtype=np.int64)] = False
    cand_cal = np.where(non_pos_mask)[0]
    rng_c = np.random.default_rng(2026)
    n_cal = min(10000 if n_corpus > 100000 else 5000, cand_cal.size)
    cal_indices = np.sort(rng_c.choice(cand_cal, size=n_cal, replace=False))

    return corpus_texts, query_texts, gt_positives, cal_indices


@torch.no_grad()
def encode_text_list_sorted(
    model_key: str,
    texts: List[str],
    is_query: bool,
    max_length: int,
    batch_size: int = 512,
    device: str = "cuda",
    no_tqdm: bool = False,
    log_interval: int = 25,
) -> np.ndarray:
    """Length-sorted dynamic-padding GPU text encoder (3-4x faster with exact original order restoration)."""
    from transformers import AutoModel, AutoTokenizer

    _, pool_mode, q_pref, p_pref, _ = TEXT_MODEL_SPECS[model_key]
    pref = q_pref if is_query else p_pref
    prefixed = [pref + t for t in texts] if pref else texts

    local_dir = ensure_local_text_model(model_key)
    tok = AutoTokenizer.from_pretrained(str(local_dir), local_files_only=True)
    model = AutoModel.from_pretrained(
        str(local_dir), local_files_only=True, dtype=torch.bfloat16
    ).to(device)
    model.eval()
    reset_gpu_peak_mem()

    n = len(prefixed)
    lengths = np.fromiter((len(s) for s in prefixed), dtype=np.int32, count=n)
    order = np.argsort(lengths, kind="stable")

    out_sorted: List[np.ndarray] = []
    starts = list(range(0, n, batch_size))
    role_tag = "qry" if is_query else "doc"
    pbar = AdaptiveProgress(
        starts,
        total=len(starts),
        desc=f"Encode {model_key}:{role_tag}",
        unit="batch",
        no_tqdm=no_tqdm,
        log_interval=log_interval,
    )
    for st in pbar:
        ed = min(st + batch_size, n)
        batch_s = [prefixed[int(i)] for i in order[st:ed]]
        enc = tok(
            batch_s,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        hid = model(**enc).last_hidden_state
        if pool_mode == "cls":
            emb = hid[:, 0]
        else:
            mask = enc["attention_mask"].unsqueeze(-1).to(hid.dtype)
            emb = (hid * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1e-6)
        emb = torch.nn.functional.normalize(emb.float(), p=2, dim=-1)
        out_sorted.append(emb.cpu().numpy())

    del model
    torch.cuda.empty_cache()

    stacked = np.concatenate(out_sorted, axis=0)
    restored = np.empty_like(stacked, dtype=np.float32)
    restored[order] = stacked
    return restored


def get_or_extract_beir_embeddings(
    ds_name: str,
    model_keys: List[str],
    no_tqdm: bool = False,
    log_interval: int = 25,
) -> Tuple[Dict[str, Dict[str, np.ndarray]], List[Set[int]], np.ndarray]:
    ds_cache = CACHE_ROOT / ds_name
    ds_cache.mkdir(parents=True, exist_ok=True)
    corpus_texts, query_texts, gt_positives, cal_indices = load_beir_corpus_and_test_queries(ds_name)
    max_len = 96 if ds_name == "quora" else 256

    bundles: Dict[str, Dict[str, np.ndarray]] = {}
    for mk in model_keys:
        fpath = ds_cache / f"{mk}.npz"
        if fpath.exists():
            data = np.load(fpath)
            if data["corpus"].shape[0] == len(corpus_texts) and data["query"].shape[0] == len(query_texts):
                bundles[mk] = {"corpus": data["corpus"], "query": data["query"]}
                print(f"[{ds_name}] Loaded cached {mk} ({data['corpus'].shape})")
                continue

        t0 = time.perf_counter()
        bs = 256 if "large" in mk and max_len > 128 else 768
        print(f"[{ds_name}] Encoding {len(corpus_texts)} passages + {len(query_texts)} queries with {mk}...")
        c_emb = encode_text_list_sorted(mk, corpus_texts, is_query=False, max_length=max_len, batch_size=bs, no_tqdm=no_tqdm, log_interval=log_interval)
        q_emb = encode_text_list_sorted(mk, query_texts, is_query=True, max_length=max_len, batch_size=bs, no_tqdm=no_tqdm, log_interval=log_interval)
        np.savez(fpath, corpus=c_emb, query=q_emb)
        bundles[mk] = {"corpus": c_emb, "query": q_emb}
        print(f"[{ds_name}] Cached {mk} ({c_emb.shape[1]}-D) in {time.perf_counter()-t0:.1f}s")

    return bundles, gt_positives, cal_indices


def run_beir_upgrade_suite(
    ds_name: str,
    src_key: str,
    tgt_key: str,
    src_bundle: Dict[str, np.ndarray],
    tgt_bundle: Dict[str, np.ndarray],
    gt_positives: List[Set[int]],
    cal_indices: np.ndarray,
    nlist: int,
    M_old: int = 48,
    M_new: int = 64,
    nprobe: int = 16,
) -> Dict[str, Any]:
    g0 = src_bundle["corpus"]
    q0 = src_bundle["query"]
    g1 = tgt_bundle["corpus"]
    q1 = tgt_bundle["query"]
    z0_cal = g0[cal_indices]
    z1_cal = g1[cal_indices]
    n_threads = int(os.environ.get("CARAT_OMP_THREADS", "20") or "20")

    suite_title = f"{ds_name.upper()} ({g0.shape[0]} docs): {src_key} ({g0.shape[1]}D) -> {tgt_key} ({q1.shape[1]}D)"
    print(f"\n==================== {suite_title} ====================")

    snap0 = build_faiss_ivfpq_snapshot(
        g0,
        nlist=nlist,
        M=M_old,
        nbits=8,
        use_opq=True,
        backend="gpu",
        cache_path=IDX_CACHE_ROOT / f"beir_{ds_name}_{src_key}_ivf{nlist}_opq{M_old}.faiss",
    )
    snap1_ora = build_faiss_ivfpq_snapshot(
        g1,
        nlist=nlist,
        M=M_new,
        nbits=8,
        use_opq=True,
        backend="gpu",
        cache_path=IDX_CACHE_ROOT / f"beir_{ds_name}_{tgt_key}_ivf{nlist}_opq{M_new}.faiss",
    )
    eval_kw = dict(gt_positives=gt_positives, map_k=100)

    # Exact Stiefel-identity cosine PQ evaluators (symmetric cosine metric across all baselines & Oracle)
    cos0 = CARATPQTransport.from_legacy_identity_gpu(snap0, use_norm_lut=True, device="cuda")
    cos_ora = CARATPQTransport.from_legacy_identity_gpu(snap1_ora, use_norm_lut=True, device="cuda")
    # Quantized calibration parity: all migration baselines fit on identical quantized legacy targets z0_hat_cal
    _, _, z0_hat_cal = snap0.quantize_external_vectors(z0_cal)

    methods: Dict[str, Any] = {}
    methods_l2: Dict[str, Any] = {}

    _, id_leg_cos, _ = cos0.search(q0, topk=100, nprobe=nprobe)
    methods["Legacy_Source_PQ"] = evaluate_retrieval(id_leg_cos, **eval_kw)
    _, id_leg_l2 = snap0.search_legacy_faiss(q0, topk=100, nprobe=nprobe)
    methods_l2["Legacy_Source_PQ"] = evaluate_retrieval(id_leg_l2, **eval_kw)

    _, id_ora_cos, _ = cos_ora.search(q1, topk=100, nprobe=nprobe)
    methods["Full_Reindex_Oracle_PQ"] = evaluate_retrieval(id_ora_cos, **eval_kw)
    _, id_ora_l2 = snap1_ora.search_legacy_faiss(q1, topk=100, nprobe=nprobe)
    methods_l2["Full_Reindex_Oracle_PQ"] = evaluate_retrieval(id_ora_l2, **eval_kw)
    del cos_ora

    proc_p = fit_rectangular_procrustes_q2l(z0_hat_cal, z1_cal)
    q1_pr = apply_procrustes_q2l(q1, proc_p)
    _, id_pr_cos, _ = cos0.search(q1_pr, topk=100, nprobe=nprobe)
    methods["Query_Rect_Procrustes"] = evaluate_retrieval(id_pr_cos, **eval_kw)
    _, id_pr_l2 = snap0.search_legacy_faiss(q1_pr, topk=100, nprobe=nprobe)
    methods_l2["Query_Rect_Procrustes"] = evaluate_retrieval(id_pr_l2, **eval_kw)

    ridge_p = fit_ridge_linear_q2l(z0_hat_cal, z1_cal, ridge=1e-2)
    q1_ri = apply_linear_map(q1, ridge_p)
    _, id_ri_cos, _ = cos0.search(q1_ri, topk=100, nprobe=nprobe)
    methods["Query_Ridge_Linear"] = evaluate_retrieval(id_ri_cos, **eval_kw)
    _, id_ri_l2 = snap0.search_legacy_faiss(q1_ri, topk=100, nprobe=nprobe)
    methods_l2["Query_Ridge_Linear"] = evaluate_retrieval(id_ri_l2, **eval_kw)

    mlp_q2l = fit_drift_adapter_mlp(z1_cal, z0_hat_cal, device="cuda")
    q1_ml = apply_mlp_adapter(q1, mlp_q2l)
    _, id_ml_cos, _ = cos0.search(q1_ml, topk=100, nprobe=nprobe)
    methods["Drift_Adapter_MLP_Q2L"] = evaluate_retrieval(id_ml_cos, **eval_kw)
    _, id_ml_l2 = snap0.search_legacy_faiss(q1_ml, topk=100, nprobe=nprobe)
    methods_l2["Drift_Adapter_MLP_Q2L"] = evaluate_retrieval(id_ml_l2, **eval_kw)

    snap_dmr, dmr_stats = run_dmr_rebuild_baseline(
        snap0, z0_cal, z1_cal, nlist=nlist, M_new=M_new, use_opq=True, device="cuda"
    )
    cos_dmr = CARATPQTransport.from_legacy_identity_gpu(snap_dmr, use_norm_lut=True, device="cuda")
    _, id_dmr_cos, _ = cos_dmr.search(q1, topk=100, nprobe=nprobe)
    res_dmr = evaluate_retrieval(id_dmr_cos, **eval_kw)
    res_dmr.update(dmr_stats)
    methods["DMR_Dequant_Map_Requant"] = res_dmr
    _, id_dmr_l2 = snap_dmr.search_legacy_faiss(q1, topk=100, nprobe=nprobe)
    methods_l2["DMR_Dequant_Map_Requant"] = evaluate_retrieval(id_dmr_l2, **eval_kw)
    del cos0, cos_dmr
    torch.cuda.empty_cache()

    carat = CARATPQTransport(_build_cfg(), device="cuda").fit(snap0, z0_cal, z1_cal)
    carat.search(q1[:32], topk=100, nprobe=nprobe)
    carat.search_cpu(q1[:32], topk=100, nprobe=nprobe, num_threads=n_threads)
    _, id_ca_gpu, tel_gpu = carat.search(q1, topk=100, nprobe=nprobe)
    res_ca = evaluate_retrieval(id_ca_gpu, **eval_kw)
    res_ca.update(carat.fit_stats)
    res_ca["gpu_us_per_query"] = tel_gpu["us_per_query"]
    res_ca["gpu_qps"] = tel_gpu["qps"]

    _, id_ca_cpu, tel_cpu = carat.search_cpu(q1, topk=100, nprobe=nprobe, num_threads=n_threads)
    res_ca_cpu = evaluate_retrieval(id_ca_cpu, **eval_kw)
    res_ca["cpu_openmp_us_per_query"] = tel_cpu["us_per_query"]
    res_ca["cpu_openmp_qps"] = tel_cpu["qps"]
    res_ca["cpu_gpu_ndcg10_diff"] = abs(res_ca["NDCG@10"] - res_ca_cpu["NDCG@10"])
    methods["CARAT_PQ_Full"] = res_ca

    ablations: Dict[str, Any] = {}
    if q1.shape[1] > g0.shape[1]:
        carat_no_iso = CARATPQTransport(_build_cfg(adaptive_cone_isometry=False), device="cuda").fit(
            snap0, z0_cal, z1_cal
        )
        _, id_no_iso, _ = carat_no_iso.search(q1, topk=100, nprobe=nprobe)
        res_no_iso = evaluate_retrieval(id_no_iso, **eval_kw)
        res_no_iso.update(
            {
                "eta_star_scale": carat_no_iso.fit_stats["eta_star_scale"],
                "omega_cone_isometry": carat_no_iso.fit_stats["omega_cone_isometry"],
                "gamma_effective": carat_no_iso.fit_stats["gamma_effective"],
            }
        )
        ablations["Abl_NoConeIsometry_Omega0"] = res_no_iso

    for mname, mres in methods.items():
        l2_note = f" (L2={methods_l2[mname]['NDCG@10']:5.2f}%)" if mname in methods_l2 else ""
        print(
            f"  {mname:26s} | NDCG@10={mres['NDCG@10']:6.2f}%{l2_note} | R@10={mres['R@10']:6.2f}% | "
            f"Hit@100={mres['R@100']:6.2f}% | mAP@100={mres['mAP@100']:6.2f}%"
        )
    print(
        f"  [Telemetry] CARAT fit={carat.fit_stats['fit_seconds']:.3f}s | "
        f"GPU={tel_gpu['us_per_query']:.1f} us/q ({tel_gpu['qps']:.0f} QPS) | "
        f"CPU-OpenMP={tel_cpu['us_per_query']:.1f} us/q ({tel_cpu['qps']:.0f} QPS)"
    )

    return {
        "meta": {
            "dataset": ds_name,
            "src_model": src_key,
            "tgt_model": tgt_key,
            "d0": int(g0.shape[1]),
            "d1": int(q1.shape[1]),
            "n_corpus": int(g0.shape[0]),
            "n_cal": int(z0_cal.shape[0]),
            "n_queries": int(q1.shape[0]),
            "nlist": nlist,
            "M_old": M_old,
            "M_new": M_new,
            "nprobe": nprobe,
            "metric_protocol": "symmetric_cosine_norm_lut_primary_with_faiss_l2_reference",
        },
        "methods": methods,
        "methods_unnormalized_l2": methods_l2,
        **({"ablations": ablations} if ablations else {}),
    }


def run_hybrid_streaming_ingestion_curve(
    src_bundle: Dict[str, np.ndarray],
    tgt_bundle: Dict[str, np.ndarray],
    gt_positives: List[Set[int]],
    cal_indices: np.ndarray,
) -> Dict[str, Any]:
    """Evaluate 0% -> 100% new native 1024-D ingestion with endpoint-exact snapshots & symmetric cosine baselines."""
    print("\n================ HYBRID STREAMING INGESTION (FiQA: 384D OPQ48 + New Native 1024D OPQ64) ================")
    g0 = src_bundle["corpus"]
    g1 = tgt_bundle["corpus"]
    q1 = tgt_bundle["query"]
    n_docs = g0.shape[0]
    z0_cal = g0[cal_indices]
    z1_cal = g1[cal_indices]

    snap_base_384 = build_faiss_ivfpq_snapshot(
        g0,
        nlist=128,
        M=48,
        nbits=8,
        use_opq=True,
        backend="gpu",
        cache_path=IDX_CACHE_ROOT / "beir_fiqa_minilm_l6_384_ivf128_opq48.faiss",
    )
    snap_ora_1024 = build_faiss_ivfpq_snapshot(
        g1,
        nlist=128,
        M=64,
        nbits=8,
        use_opq=True,
        backend="gpu",
        cache_path=IDX_CACHE_ROOT / "beir_fiqa_bge_large_1024_ivf128_opq64.faiss",
    )
    _, _, z0_hat_cal = snap_base_384.quantize_external_vectors(z0_cal)

    rng = np.random.default_rng(2026)
    perm_docs = rng.permutation(n_docs)
    eval_kw = dict(gt_positives=gt_positives, map_k=100)

    proc_q2l = fit_rectangular_procrustes_q2l(z0_hat_cal, z1_cal)
    mlp_q2l = fit_drift_adapter_mlp(z1_cal, z0_hat_cal, device="cuda")
    q1_proc_384 = apply_procrustes_q2l(q1, proc_q2l)
    q1_mlp_384 = apply_mlp_adapter(q1, mlp_q2l)

    curve: Dict[str, Any] = {}
    for pct in [0, 25, 50, 75, 100]:
        if pct == 0:
            new_doc_ids = np.empty((0,), dtype=np.int64)
            old_doc_ids = np.arange(n_docs, dtype=np.int64)
        elif pct == 100:
            new_doc_ids = np.arange(n_docs, dtype=np.int64)
            old_doc_ids = np.empty((0,), dtype=np.int64)
        else:
            n_new = int(round(n_docs * (pct / 100.0)))
            new_doc_ids = perm_docs[:n_new]
            old_doc_ids = perm_docs[n_new:]

        row: Dict[str, Any] = {
            "new_native_fraction": pct / 100.0,
            "n_old_pq": int(old_doc_ids.size),
            "n_new_native": int(new_doc_ids.size),
        }

        snap_old: CompressedPQSnapshot | None = None
        carat_old: CARATPQTransport | None = None
        snap_new: CompressedPQSnapshot | None = None

        if old_doc_ids.size > 0:
            if pct == 0:
                snap_old = snap_base_384
                nlist_old = 128
            else:
                nlist_old = min(128, max(16, int(old_doc_ids.size // 200)))
                snap_old = build_faiss_ivfpq_snapshot(
                    g0[old_doc_ids], nlist=nlist_old, M=48, nbits=8, use_opq=True, backend="gpu", seed=42
                )
            carat_old = CARATPQTransport(_build_cfg(), device="cuda").fit(snap_old, z0_cal, z1_cal)
            nprobe_old = min(16, nlist_old)
            sc_carat_old_raw, loc_id_carat_old, _ = carat_old.search(q1, topk=100, nprobe=nprobe_old)
            glob_id_carat_old = np.where(loc_id_carat_old >= 0, old_doc_ids[np.maximum(loc_id_carat_old, 0)], -1)

            g0_rec_old = snap_old.reconstruct_all_from_codes()
            g0_rec_norms = np.maximum(np.linalg.norm(g0_rec_old, axis=1, keepdims=True), 1e-8)
            sc_naive_old = q1[:, :384] @ (g0_rec_old / g0_rec_norms).T
            top_naive_loc = np.argpartition(-sc_naive_old, kth=min(99, old_doc_ids.size - 1), axis=1)[:, :100]
            top_naive_sc_old = np.take_along_axis(sc_naive_old, top_naive_loc, axis=1)
            top_naive_id_old = old_doc_ids[top_naive_loc]
        else:
            sc_carat_old_raw = np.empty((q1.shape[0], 0), dtype=np.float32)
            glob_id_carat_old = np.empty((q1.shape[0], 0), dtype=np.int64)
            top_naive_sc_old = np.empty((q1.shape[0], 0), dtype=np.float32)
            top_naive_id_old = np.empty((q1.shape[0], 0), dtype=np.int64)

        if new_doc_ids.size > 0:
            if pct == 100:
                snap_new = snap_ora_1024
                nlist_new = 128
            else:
                nlist_new = min(128, max(16, int(new_doc_ids.size // 200)))
                snap_new = build_faiss_ivfpq_snapshot(
                    g1[new_doc_ids], nlist=nlist_new, M=64, nbits=8, use_opq=True, backend="gpu", seed=42
                )
            leg_new_1024 = CARATPQTransport.from_legacy_identity_gpu(snap_new, use_norm_lut=True, device="cuda")
            sc_new_raw, loc_id_new, _ = leg_new_1024.search(q1, topk=100, nprobe=min(16, nlist_new))
            glob_id_new = np.where(loc_id_new >= 0, new_doc_ids[np.maximum(loc_id_new, 0)], -1)
            del leg_new_1024
            torch.cuda.empty_cache()
        else:
            sc_new_raw = np.empty((q1.shape[0], 0), dtype=np.float32)
            glob_id_new = np.empty((q1.shape[0], 0), dtype=np.int64)

        # Scale-consistent parameter-free Spearman (1904) + Cramer-Gumbel fusion:
        fusion_w = compute_spearman_gumbel_fusion_weights(
            snap_old, carat_old, snap_new, z0_cal, z1_cal, n_total_docs=n_docs
        )
        if pct == 0:
            final_carat_ids = glob_id_carat_old[:, :100]
        elif pct == 100:
            final_carat_ids = glob_id_new[:, :100]
        else:
            _, final_carat_ids = fuse_hybrid_shard_scores(
                sc_carat_old_raw,
                glob_id_carat_old,
                int(old_doc_ids.size),
                sc_new_raw,
                glob_id_new,
                int(new_doc_ids.size),
                beta_snr_star=fusion_w["beta_snr_star"],
                tau_ev_star=fusion_w["tau_ev_star"],
                topk=100,
            )
        row["closed_form_fusion_weights"] = fusion_w
        row["CARAT_PQ_Hybrid_Native"] = evaluate_retrieval(final_carat_ids, **eval_kw)
        if carat_old is not None:
            del carat_old
            torch.cuda.empty_cache()

        naive_sc = np.concatenate([top_naive_sc_old, sc_new_raw], axis=1)
        naive_id = np.concatenate([top_naive_id_old, glob_id_new], axis=1)
        ord_n = np.lexsort((naive_id, -naive_sc), axis=1)[:, :100]
        final_naive_ids = np.take_along_axis(naive_id, ord_n, axis=1)
        row["Naive_ZeroPad_Mixed"] = evaluate_retrieval(final_naive_ids, **eval_kw)

        # Symmetric Cosine Norm-LUT on Forced 384-D Ingestion (OPQ48 frozen bitrate + OPQ64 equal-64B bitrate)
        if pct == 0:
            cos_forced_mlp = CARATPQTransport.from_legacy_identity_gpu(snap_base_384, use_norm_lut=True, device="cuda")
            _, id_forced_mlp, _ = cos_forced_mlp.search(q1_mlp_384, topk=100, nprobe=16)
            _, id_fproc, _ = cos_forced_mlp.search(q1_proc_384, topk=100, nprobe=16)
            del cos_forced_mlp
        else:
            g_forced_384 = np.empty_like(g0)
            if old_doc_ids.size > 0:
                g_forced_384[old_doc_ids] = g0[old_doc_ids]
            if new_doc_ids.size > 0:
                g_forced_384[new_doc_ids] = apply_mlp_adapter(g1[new_doc_ids], mlp_q2l)
            snap_forced = build_faiss_ivfpq_snapshot(
                g_forced_384, nlist=128, M=48, nbits=8, use_opq=True, backend="gpu", seed=42
            )
            cos_f_mlp = CARATPQTransport.from_legacy_identity_gpu(snap_forced, use_norm_lut=True, device="cuda")
            _, id_forced_mlp, _ = cos_f_mlp.search(q1_mlp_384, topk=100, nprobe=16)
            del cos_f_mlp

            g_forced_proc = np.empty_like(g0)
            if old_doc_ids.size > 0:
                g_forced_proc[old_doc_ids] = g0[old_doc_ids]
            if new_doc_ids.size > 0:
                g_forced_proc[new_doc_ids] = apply_procrustes_q2l(g1[new_doc_ids], proc_q2l)
            snap_fproc = build_faiss_ivfpq_snapshot(
                g_forced_proc, nlist=128, M=48, nbits=8, use_opq=True, backend="gpu", seed=42
            )
            cos_f_pr = CARATPQTransport.from_legacy_identity_gpu(snap_fproc, use_norm_lut=True, device="cuda")
            _, id_fproc, _ = cos_f_pr.search(q1_proc_384, topk=100, nprobe=16)
            del cos_f_pr

            if pct == 100:
                # Equal-bitrate (64 B/doc, OPQ64) + Cosine Norm-LUT 384-D control isolating pure nullspace ceiling
                snap_fproc_64 = build_faiss_ivfpq_snapshot(
                    g_forced_proc, nlist=128, M=64, nbits=8, use_opq=True, backend="gpu", seed=42
                )
                cos_f_pr64 = CARATPQTransport.from_legacy_identity_gpu(snap_fproc_64, use_norm_lut=True, device="cuda")
                _, id_fproc64, _ = cos_f_pr64.search(q1_proc_384, topk=100, nprobe=16)
                row["Procrustes_Forced_384D_Equal64B_Cosine"] = evaluate_retrieval(id_fproc64, **eval_kw)
                del cos_f_pr64

        row["DriftAdapter_Forced_384D"] = evaluate_retrieval(id_forced_mlp, **eval_kw)
        row["Procrustes_Forced_384D"] = evaluate_retrieval(id_fproc, **eval_kw)

        curve[str(pct)] = row
        eq64_note = ""
        if "Procrustes_Forced_384D_Equal64B_Cosine" in row:
            eq64_note = f" (384D-OPQ64={row['Procrustes_Forced_384D_Equal64B_Cosine']['NDCG@10']:5.2f}%)"
        print(
            f"  New Native={pct:3d}% | NaiveMixed NDCG@10={row['Naive_ZeroPad_Mixed']['NDCG@10']:5.2f}% | "
            f"DriftMLP(->384D)={row['DriftAdapter_Forced_384D']['NDCG@10']:5.2f}% | "
            f"Procrustes(->384D)={row['Procrustes_Forced_384D']['NDCG@10']:5.2f}%{eq64_note} | "
            f"CARAT-PQ Hybrid(->1024D)={row['CARAT_PQ_Hybrid_Native']['NDCG@10']:5.2f}%"
        )
    return curve


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run BEIR text RAG cross-dimension upgrades (Table 2) and zero-constant hybrid streaming ingestion (Fig. 3, Table S-IV)."
    )
    parser.add_argument(
        "--corpora",
        nargs="+",
        default=["fiqa", "scidocs", "quora"],
        choices=["fiqa", "scidocs", "nfcorpus", "scifact", "quora"],
        help="BEIR corpora to evaluate (default: fiqa scidocs quora; supports nfcorpus and scifact as well).",
    )
    parser.add_argument(
        "--skip-hybrid",
        action="store_true",
        help="Skip the 0%%->100%% FiQA hybrid streaming ingestion sweep.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=OUT_ROOT / "beir_text_rag_and_hybrid.json",
        help="Output JSON path.",
    )
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic random seed.")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional YAML hyperparameter preset file (e.g., configs/default.yaml).",
    )
    add_progress_args(parser)
    args = parser.parse_args()
    global ACTIVE_CONFIG_PATH
    if args.config is not None:
        CARATPQConfig.from_yaml(args.config)
        ACTIVE_CONFIG_PATH = args.config
    seed_everything(args.seed)
    configure_cpu_threads(20)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    beir_results: Dict[str, Any] = {
        "provenance": collect_run_metadata(seed=args.seed, cwd=ROOT),
        "benchmarks": {},
        "hybrid_ingestion_fiqa": {},
    }
    total_stages = len(args.corpora)
    stage_i = 0

    if "fiqa" in args.corpora:
        stage_i += 1
        print_stage(stage_i, total_stages, "BEIR FiQA-2018 (57,638 Financial Passages) Cross- & Same-Dimension RAG")
        fiqa_bundles, fiqa_gt, fiqa_cal = get_or_extract_beir_embeddings(
            "fiqa",
            ["minilm_l6_384", "bge_small_384", "bge_base_768", "bge_large_1024", "e5_large_1024"],
            no_tqdm=args.no_tqdm,
            log_interval=args.log_interval,
        )
        for src_k, tgt_k, m_new in [
            ("minilm_l6_384", "bge_small_384", 48),
            ("minilm_l6_384", "bge_base_768", 64),
            ("minilm_l6_384", "bge_large_1024", 64),
            ("minilm_l6_384", "e5_large_1024", 64),
            ("bge_small_384", "bge_large_1024", 64),
        ]:
            beir_results["benchmarks"][f"fiqa_{src_k}_to_{tgt_k}"] = run_beir_upgrade_suite(
                "fiqa", src_k, tgt_k, fiqa_bundles[src_k], fiqa_bundles[tgt_k], fiqa_gt, fiqa_cal,
                nlist=128, M_old=48, M_new=m_new, nprobe=16,
            )

        if not args.skip_hybrid:
            beir_results["hybrid_ingestion_fiqa"] = run_hybrid_streaming_ingestion_curve(
                fiqa_bundles["minilm_l6_384"], fiqa_bundles["bge_large_1024"], fiqa_gt, fiqa_cal
            )

    if "scidocs" in args.corpora:
        stage_i += 1
        print_stage(stage_i, total_stages, "BEIR SCIDOCS (25,657 Scientific Abstracts) Cross-Dimension RAG")
        sci_bundles, sci_gt, sci_cal = get_or_extract_beir_embeddings(
            "scidocs",
            ["minilm_l6_384", "bge_base_768", "bge_large_1024"],
            no_tqdm=args.no_tqdm,
            log_interval=args.log_interval,
        )
        for src_k, tgt_k in [
            ("minilm_l6_384", "bge_base_768"),
            ("minilm_l6_384", "bge_large_1024"),
        ]:
            beir_results["benchmarks"][f"scidocs_{src_k}_to_{tgt_k}"] = run_beir_upgrade_suite(
                "scidocs", src_k, tgt_k, sci_bundles[src_k], sci_bundles[tgt_k], sci_gt, sci_cal, nlist=128, nprobe=16
            )

    for spec_ds, max_cal_sp, spec_title in [
        ("nfcorpus", 2000, "BEIR NFCorpus (3,633 Biomedical Documents) Cross-Dimension RAG"),
        ("scifact", 3000, "BEIR SciFact (5,183 Claim-Verification Abstracts) Cross-Dimension RAG"),
    ]:
        if spec_ds in args.corpora:
            stage_i += 1
            print_stage(stage_i, total_stages, spec_title)
            sp_bundles, sp_gt, sp_cal_full = get_or_extract_beir_embeddings(
                spec_ds,
                ["minilm_l6_384", "bge_large_1024", "e5_large_1024"],
                no_tqdm=args.no_tqdm,
                log_interval=args.log_interval,
            )
            sp_cal = sp_cal_full[: min(max_cal_sp, sp_cal_full.size)]
            for tgt_k in ["bge_large_1024", "e5_large_1024"]:
                beir_results["benchmarks"][f"{spec_ds}_minilm_l6_384_to_{tgt_k}"] = run_beir_upgrade_suite(
                    spec_ds, "minilm_l6_384", tgt_k, sp_bundles["minilm_l6_384"], sp_bundles[tgt_k], sp_gt, sp_cal, nlist=64, nprobe=16
                )

    if "quora" in args.corpora:
        stage_i += 1
        print_stage(stage_i, total_stages, "BEIR Quora (522,931 Questions) Cross-Dimension RAG")
        quo_bundles, quo_gt, quo_cal = get_or_extract_beir_embeddings(
            "quora",
            ["minilm_l6_384", "bge_large_1024"],
            no_tqdm=args.no_tqdm,
            log_interval=args.log_interval,
        )
        beir_results["benchmarks"]["quora_523k_minilm_l6_384_to_bge_large_1024"] = run_beir_upgrade_suite(
            "quora",
            "minilm_l6_384",
            "bge_large_1024",
            quo_bundles["minilm_l6_384"],
            quo_bundles["bge_large_1024"],
            quo_gt,
            quo_cal,
            nlist=512,
            nprobe=16,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(beir_results, indent=2) + "\n")
    print(f"\n[BEIR RAG] Saved results to {args.out}")


if __name__ == "__main__":
    main()
