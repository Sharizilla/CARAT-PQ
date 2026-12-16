"""Extract and cache frozen visual and multimodal foundation model embeddings for CARAT-PQ."""

from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoProcessor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carat_pq.progress import (
    AdaptiveProgress,
    add_progress_args,
    print_stage,
    reset_gpu_peak_mem,
    seed_everything,
    worker_init_fn,
)
DATA_ROOT = Path(os.environ.get("CARAT_DATA_ROOT", str(Path.home() / "work" / "datasets" / "retrieval")))
MODEL_ROOT = Path(os.environ.get("CARAT_MODEL_ROOT", str(Path.home() / "work" / "models")))
CACHE_ROOT = Path(os.environ.get("CARAT_CACHE_ROOT", str(ROOT / "cache")))

MODEL_SPECS: Dict[str, Tuple[str, bool]] = {
    "clip_b16": ("clip-vit-base-patch16", True),
    "siglip2_b16": ("siglip2-base-patch16-256", True),
    "dinov2_b14": ("dinov2-base", False),
    "clip_l14": ("clip-vit-large-patch14", True),
}


class PathImageDataset(Dataset):
    def __init__(self, paths: List[Path]):
        self.paths = paths

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Image.Image:
        return Image.open(self.paths[idx]).convert("RGB")


class BytesImageDataset(Dataset):
    def __init__(self, byte_list: List[bytes]):
        self.byte_list = byte_list

    def __len__(self) -> int:
        return len(self.byte_list)

    def __getitem__(self, idx: int) -> Image.Image:
        return Image.open(io.BytesIO(self.byte_list[idx])).convert("RGB")


def _pil_collate(batch: List[Image.Image]) -> List[Image.Image]:
    return batch


def load_encoder(model_key: str, device: str = "cuda"):
    folder, _ = MODEL_SPECS[model_key]
    target_dir = MODEL_ROOT / folder
    has_weights = (target_dir / "model.safetensors").is_file() or (target_dir / "pytorch_model.bin").is_file()
    if not ((target_dir / "config.json").is_file() and has_weights):
        if os.environ.get("CARAT_NO_AUTO_DOWNLOAD", "").strip().lower() not in {"1", "true", "yes"}:
            from scripts.download_vision_assets import download_visual_models

            download_visual_models([model_key], MODEL_ROOT)
    mpath = str(target_dir.resolve())
    processor = AutoProcessor.from_pretrained(mpath, local_files_only=True)
    model = AutoModel.from_pretrained(
        mpath, local_files_only=True, dtype=torch.bfloat16
    ).to(device)
    model.eval()
    return model, processor


@torch.no_grad()
def encode_images(
    model,
    processor,
    dataset: Dataset,
    batch_size: int = 256,
    num_workers: int = 8,
    device: str = "cuda",
    desc: str = "Images",
    no_tqdm: bool = False,
    log_interval: int = 20,
) -> np.ndarray:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=_pil_collate,
        pin_memory=False,
        worker_init_fn=worker_init_fn,
    )
    chunks: List[np.ndarray] = []
    reset_gpu_peak_mem()
    for imgs in AdaptiveProgress(loader, total=len(loader), desc=desc, unit="batch", no_tqdm=no_tqdm, log_interval=log_interval):
        inputs = processor(images=imgs, return_tensors="pt").to(device)
        if hasattr(model, "get_image_features"):
            feats = model.get_image_features(**inputs)
            if not isinstance(feats, torch.Tensor):
                feats = feats.pooler_output
        else:
            feats = model(**inputs).last_hidden_state[:, 0]
        feats = torch.nn.functional.normalize(feats.float(), p=2, dim=-1)
        chunks.append(feats.cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float32)


@torch.no_grad()
def encode_texts(
    model,
    processor,
    model_key: str,
    texts: List[str],
    batch_size: int = 512,
    device: str = "cuda",
    desc: str = "Texts",
    no_tqdm: bool = False,
    log_interval: int = 20,
) -> np.ndarray:
    pad_kw = (
        {"padding": "max_length", "max_length": 64, "truncation": True}
        if "siglip2" in model_key
        else {"padding": True, "truncation": True}
    )
    chunks: List[np.ndarray] = []
    starts = list(range(0, len(texts), batch_size))
    for st in AdaptiveProgress(starts, total=len(starts), desc=desc, unit="batch", no_tqdm=no_tqdm, log_interval=log_interval):
        batch_txt = texts[st : st + batch_size]
        inputs = processor(text=batch_txt, return_tensors="pt", **pad_kw).to(device)
        feats = model.get_text_features(**inputs)
        if not isinstance(feats, torch.Tensor):
            feats = feats.pooler_output
        feats = torch.nn.functional.normalize(feats.float(), p=2, dim=-1)
        chunks.append(feats.cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float32)


def extract_domainnet(models: List[str], no_tqdm: bool = False, log_interval: int = 20) -> None:
    out_dir = CACHE_ROOT / "domainnet"
    out_dir.mkdir(parents=True, exist_ok=True)
    dn_root = DATA_ROOT / "domainnet"
    records = json.loads((dn_root / "manifest.json").read_text())["records"]

    splits = {"train": [], "validation": [], "test": []}
    for r in records:
        splits[r["split"]].append(r)

    meta_path = out_dir / "metadata.npz"
    if not meta_path.exists():
        np.savez(
            meta_path,
            gallery_labels=np.array([r["label"] for r in splits["train"]], dtype=np.int32),
            gallery_domains=np.array([r["domain"] for r in splits["train"]]),
            cal_labels=np.array([r["label"] for r in splits["validation"]], dtype=np.int32),
            query_labels=np.array([r["label"] for r in splits["test"]], dtype=np.int32),
            query_domains=np.array([r["domain"] for r in splits["test"]]),
        )

    for mk in models:
        fpath = out_dir / f"{mk}.npz"
        if fpath.exists():
            print(f"[DomainNet] Cached {mk} exists, skipping.")
            continue
        t0 = time.perf_counter()
        print(f"[DomainNet] Extracting {mk} across 24,200 images...")
        model, proc = load_encoder(mk)
        bs = 128 if mk == "clip_l14" else 256
        g_vecs = encode_images(model, proc, PathImageDataset([dn_root / r["path"] for r in splits["train"]]), batch_size=bs, desc=f"DomainNet-gal:{mk}", no_tqdm=no_tqdm, log_interval=log_interval)
        c_vecs = encode_images(model, proc, PathImageDataset([dn_root / r["path"] for r in splits["validation"]]), batch_size=bs, desc=f"DomainNet-cal:{mk}", no_tqdm=no_tqdm, log_interval=log_interval)
        q_vecs = encode_images(model, proc, PathImageDataset([dn_root / r["path"] for r in splits["test"]]), batch_size=bs, desc=f"DomainNet-qry:{mk}", no_tqdm=no_tqdm, log_interval=log_interval)
        np.savez(fpath, gallery=g_vecs, cal=c_vecs, query=q_vecs)
        del model
        torch.cuda.empty_cache()
        print(f"[DomainNet] Saved {mk} ({g_vecs.shape[1]}-D) in {time.perf_counter()-t0:.1f}s")


def extract_mscoco(models: List[str], no_tqdm: bool = False, log_interval: int = 20) -> None:
    out_dir = CACHE_ROOT / "mscoco5k"
    out_dir.mkdir(parents=True, exist_ok=True)
    coco_root = DATA_ROOT / "mscoco5k"
    items = json.loads((coco_root / "manifest.json").read_text())["items"]

    # Deterministic disjoint split: first 1,500 items for unlabeled image calibration, remaining 3,500 for test
    rng = np.random.default_rng(2026)
    perm = rng.permutation(len(items))
    cal_idx = perm[:1500]
    test_idx = perm[1500:]

    cal_paths = [coco_root / items[i]["image"] for i in cal_idx]
    gal_paths = [coco_root / items[i]["image"] for i in test_idx]
    test_captions: List[str] = []
    caption_to_gal_id: List[int] = []
    for local_gid, orig_i in enumerate(test_idx):
        for cap in items[orig_i]["captions"][:5]:
            test_captions.append(cap)
            caption_to_gal_id.append(local_gid)

    meta_path = out_dir / "metadata.npz"
    if not meta_path.exists():
        np.savez(
            meta_path,
            caption_to_gal_id=np.array(caption_to_gal_id, dtype=np.int32),
            cal_orig_idx=cal_idx.astype(np.int32),
            test_orig_idx=test_idx.astype(np.int32),
        )

    for mk in models:
        _, has_txt = MODEL_SPECS[mk]
        if not has_txt:
            continue
        fpath = out_dir / f"{mk}.npz"
        if fpath.exists():
            print(f"[MSCOCO-5K] Cached {mk} exists, skipping.")
            continue
        t0 = time.perf_counter()
        print(f"[MSCOCO-5K] Extracting {mk} (5,000 images + 17,500 held-out captions)...")
        model, proc = load_encoder(mk)
        bs = 128 if mk == "clip_l14" else 256
        cal_img = encode_images(model, proc, PathImageDataset(cal_paths), batch_size=bs, desc=f"MSCOCO-cal:{mk}", no_tqdm=no_tqdm, log_interval=log_interval)
        gal_img = encode_images(model, proc, PathImageDataset(gal_paths), batch_size=bs, desc=f"MSCOCO-gal:{mk}", no_tqdm=no_tqdm, log_interval=log_interval)
        qry_txt = encode_texts(model, proc, mk, test_captions, batch_size=512, desc=f"MSCOCO-txt:{mk}", no_tqdm=no_tqdm, log_interval=log_interval)
        np.savez(fpath, cal_img=cal_img, gal_img=gal_img, qry_txt=qry_txt)
        del model
        torch.cuda.empty_cache()
        print(f"[MSCOCO-5K] Saved {mk} in {time.perf_counter()-t0:.1f}s")


def extract_sop(models: List[str], no_tqdm: bool = False, log_interval: int = 20) -> None:
    out_dir = CACHE_ROOT / "sop"
    out_dir.mkdir(parents=True, exist_ok=True)
    sop_root = DATA_ROOT / "sop"

    print("[SOP] Reading Parquet tables into RAM...")
    c_tbl = pq.read_table(sop_root / "corpus-00000-of-00001.parquet")
    q_tbl = pq.read_table(sop_root / "query-00000-of-00001.parquet")
    r_tbl = pq.read_table(sop_root / "qrels-00000-of-00001.parquet")

    corpus_ids = c_tbl.column("id").to_pylist()
    corpus_bytes = c_tbl.column("image").to_pylist()
    query_ids = q_tbl.column("id").to_pylist()
    query_bytes = q_tbl.column("image").to_pylist()

    qrels = r_tbl.to_pydict()
    # In SOP, product class ID is the prefix before '_' in corpus_id, matching query_id
    # Map query_id -> class_int (0 .. 22633)
    sorted_qids = sorted(query_ids)
    qid_to_cls = {qid: idx for idx, qid in enumerate(sorted_qids)}

    # Build corpus_id -> class_int via qrels
    cid_to_cls_map: Dict[str, int] = {}
    for qid_r, cid_r in zip(qrels["query-id"], qrels["corpus-id"]):
        if qid_r in qid_to_cls:
            cid_to_cls_map[cid_r] = qid_to_cls[qid_r]

    # Separate strictly non-query corpus gallery items (97,419 items) from query items
    gal_indices_in_corpus: List[int] = []
    gal_cls_list: List[int] = []
    for idx_c, cid in enumerate(corpus_ids):
        if cid in cid_to_cls_map:
            gal_indices_in_corpus.append(idx_c)
            gal_cls_list.append(cid_to_cls_map[cid])

    gal_cls_arr = np.array(gal_cls_list, dtype=np.int32)
    qry_cls_arr = np.array([qid_to_cls[qid] for qid in query_ids], dtype=np.int32)

    # Class-disjoint split: classes [0, 4000) -> unlabeled calibration pool; classes [4000, 22634) -> unseen open-set test
    cal_mask_gal = gal_cls_arr < 4000
    test_mask_gal = gal_cls_arr >= 4000
    test_mask_qry = qry_cls_arr >= 4000

    meta_path = out_dir / "metadata.npz"
    if not meta_path.exists():
        np.savez(
            meta_path,
            gal_cls=gal_cls_arr,
            qry_cls=qry_cls_arr,
            cal_mask_gal=cal_mask_gal,
            test_mask_gal=test_mask_gal,
            test_mask_qry=test_mask_qry,
        )
        print(
            f"[SOP] Metadata saved: total non-query gallery={len(gal_cls_arr)}, "
            f"disjoint cal pool={int(cal_mask_gal.sum())}, unseen test gallery={int(test_mask_gal.sum())}, "
            f"unseen test queries={int(test_mask_qry.sum())}"
        )

    gal_bytes_filtered = [corpus_bytes[i] for i in gal_indices_in_corpus]

    for mk in models:
        fpath = out_dir / f"{mk}.npz"
        if fpath.exists():
            print(f"[SOP] Cached {mk} exists, skipping.")
            continue
        t0 = time.perf_counter()
        print(f"[SOP] Extracting {mk} ({len(gal_bytes_filtered)} gallery + {len(query_bytes)} queries)...")
        model, proc = load_encoder(mk)
        bs = 128 if mk == "clip_l14" else 256
        g_vecs = encode_images(model, proc, BytesImageDataset(gal_bytes_filtered), batch_size=bs, num_workers=8, desc=f"SOP-gal:{mk}", no_tqdm=no_tqdm, log_interval=log_interval)
        q_vecs = encode_images(model, proc, BytesImageDataset(query_bytes), batch_size=bs, num_workers=8, desc=f"SOP-qry:{mk}", no_tqdm=no_tqdm, log_interval=log_interval)
        np.savez(fpath, gallery_all=g_vecs, query_all=q_vecs)
        del model
        torch.cuda.empty_cache()
        print(f"[SOP] Saved {mk} in {time.perf_counter()-t0:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract and cache frozen visual and multimodal foundation model embeddings.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["domainnet", "mscoco5k", "sop"],
        choices=["domainnet", "mscoco5k", "sop"],
        help="Visual/multimodal datasets to extract (default: domainnet mscoco5k sop).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["clip_b16", "siglip2_b16", "dinov2_b14", "clip_l14"],
        choices=["clip_b16", "siglip2_b16", "dinov2_b14", "clip_l14"],
        help="Frozen backbone encoders to extract.",
    )
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic random seed.")
    add_progress_args(parser)
    args = parser.parse_args()
    seed_everything(args.seed)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    total_stages = len(args.datasets)
    stage_i = 0
    if "domainnet" in args.datasets:
        stage_i += 1
        print_stage(stage_i, total_stages, "DomainNet Frozen Feature Extraction")
        extract_domainnet(args.models, no_tqdm=args.no_tqdm, log_interval=args.log_interval)
    if "mscoco5k" in args.datasets:
        stage_i += 1
        print_stage(stage_i, total_stages, "MSCOCO-5K Image & Caption Feature Extraction")
        extract_mscoco(args.models, no_tqdm=args.no_tqdm, log_interval=args.log_interval)
    if "sop" in args.datasets:
        stage_i += 1
        print_stage(stage_i, total_stages, "Stanford Online Products (SOP) Feature Extraction")
        sop_models = [m for m in args.models if m in ("clip_b16", "siglip2_b16", "dinov2_b14")]
        extract_sop(sop_models, no_tqdm=args.no_tqdm, log_interval=args.log_interval)


if __name__ == "__main__":
    main()
