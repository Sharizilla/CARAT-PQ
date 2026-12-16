"""Automatically download and unpack all 3 visual/multimodal datasets and 4 frozen ViT/CLIP/SigLIP2/DINOv2 backbones.

Makes ``./reproduce_all.sh --full`` and ``benchmarks/extract_vision_features.py`` 100% self-contained
on a blank machine without manual dataset or backbone preparation:
  - Backbones (into ``$CARAT_MODEL_ROOT``):
    1. ``clip_b16``    -> ``openai/clip-vit-base-patch16``
    2. ``siglip2_b16`` -> ``google/siglip2-base-patch16-256``
    3. ``dinov2_b14``  -> ``facebook/dinov2-base``
    4. ``clip_l14``    -> ``openai/clip-vit-large-patch14``
  - Datasets (into ``$CARAT_DATA_ROOT``):
    1. ``domainnet`` -> ``HongyiPeng/DomainNet_FL_by_domain`` (4 domains: real, clipart, painting, sketch)
    2. ``mscoco5k``  -> ``clip-benchmark/wds_mscoco_captions`` (Karpathy 5,000-image / 25,000-caption split)
    3. ``sop``       -> ``mteb/stanford-online-products`` (Parquet corpus, query & qrels tables)
"""

from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import sys
import tarfile
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carat_pq.progress import AdaptiveProgress, add_progress_args, print_stage

VISION_MODEL_REPOS: Dict[str, tuple[str, str]] = {
    "clip_b16": ("clip-vit-base-patch16", "openai/clip-vit-base-patch16"),
    "siglip2_b16": ("siglip2-base-patch16-256", "google/siglip2-base-patch16-256"),
    "dinov2_b14": ("dinov2-base", "facebook/dinov2-base"),
    "clip_l14": ("clip-vit-large-patch14", "openai/clip-vit-large-patch14"),
}


def _configure_hf_progress(no_tqdm: bool) -> None:
    if no_tqdm or (not sys.stderr.isatty()) or os.environ.get("NO_TQDM", "").strip().lower() in {"1", "true", "yes"}:
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        os.environ.setdefault("HF_XET_PRINT_PROGRESS", "0")


def _get_hf_token() -> Optional[str]:
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None


def download_visual_models(
    models: List[str],
    model_root: Path,
    no_tqdm: bool = False,
) -> None:
    _configure_hf_progress(no_tqdm)
    model_root.mkdir(parents=True, exist_ok=True)
    tok = _get_hf_token()
    snapshot_download = None
    for mk in models:
        folder, repo_id = VISION_MODEL_REPOS[mk]
        target = model_root / folder
        has_weights = (target / "model.safetensors").is_file() or (target / "pytorch_model.bin").is_file()
        if (target / "config.json").is_file() and has_weights:
            print(f"[Model OK] {mk} ({repo_id}) already present at {target}")
            continue
        if snapshot_download is None:
            from huggingface_hub import snapshot_download as _sd
            import huggingface_hub

            if no_tqdm and hasattr(huggingface_hub, "utils") and hasattr(huggingface_hub.utils, "disable_progress_bars"):
                huggingface_hub.utils.disable_progress_bars()
            snapshot_download = _sd
        print(f"[Model Download] Fetching {repo_id} -> {target} ...")
        ignore = ["*.msgpack", "*.h5", "tf_*", "flax_*", "*.ot", "rust_model.ot"]
        if mk != "clip_b16":
            ignore.append("pytorch_model.bin")
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(target),
            ignore_patterns=ignore,
            token=tok,
        )
        print(f"[Model Done] {mk} -> {target}")


def _load_domainnet_class_names(tok: Optional[str]) -> List[str]:
    from huggingface_hub import hf_hub_download

    readme_p = Path(
        hf_hub_download("HongyiPeng/DomainNet_FL_by_domain", "README.md", repo_type="dataset", token=tok)
    )
    txt = readme_p.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore[import-untyped]

        meta = yaml.safe_load(txt.split("---", 2)[1])
        names_obj = meta["dataset_info"][0]["features"][1]["dtype"]["class_label"]["names"]
        if isinstance(names_obj, dict):
            return [str(names_obj[str(i)]) for i in range(len(names_obj))]
        if isinstance(names_obj, list):
            return [str(x) for x in names_obj]
    except Exception:
        pass
    return [f"class_{i:03d}" for i in range(345)]


def download_and_unpack_domainnet(
    data_root: Path,
    no_tqdm: bool = False,
    log_interval: int = 10,
) -> None:
    _configure_hf_progress(no_tqdm)
    target = data_root / "domainnet"
    manifest_p = target / "manifest.json"
    img_root = target / "images"
    if manifest_p.is_file() and img_root.is_dir():
        print(f"[Dataset OK] domainnet already unpacked at {target}")
        return

    from huggingface_hub import snapshot_download
    from PIL import Image
    import pyarrow.parquet as pq

    tok = _get_hf_token()
    raw_dir = target / "raw_parquet"
    raw_dir.mkdir(parents=True, exist_ok=True)
    allow = [
        f"data/{dom}_{spl}-*.parquet"
        for dom in ("real", "clipart", "painting", "sketch")
        for spl in ("train", "validation", "test")
    ] + [
        f"{dom}_{spl}.parquet"
        for dom in ("real", "clipart", "painting", "sketch")
        for spl in ("train", "validation", "test")
    ]
    print(f"[Dataset Download] Fetching HongyiPeng/DomainNet_FL_by_domain -> {raw_dir} ...")
    snapshot_download(
        repo_id="HongyiPeng/DomainNet_FL_by_domain",
        repo_type="dataset",
        local_dir=str(raw_dir),
        allow_patterns=allow,
        token=tok,
    )

    class_names = _load_domainnet_class_names(tok)
    records = []
    splits = [(dom, spl) for dom in ("real", "clipart", "painting", "sketch") for spl in ("train", "validation", "test")]
    for dom, spl in AdaptiveProgress(splits, total=len(splits), desc="Unpack DomainNet", no_tqdm=no_tqdm, log_interval=log_interval):
        candidates = sorted(raw_dir.glob(f"{dom}_{spl}*.parquet")) + sorted((raw_dir / "data").glob(f"{dom}_{spl}*.parquet"))
        if not candidates:
            raise FileNotFoundError(f"Missing DomainNet parquet shard for {dom}/{spl} under {raw_dir}")
        out_dir = img_root / dom / spl
        out_dir.mkdir(parents=True, exist_ok=True)
        idx_counter = 0
        for pq_path in candidates:
            tbl = pq.read_table(pq_path)
            imgs = tbl["image"].to_pylist()
            lbls = tbl["label"].to_pylist()
            for img_obj, lbl in zip(imgs, lbls):
                raw_bytes = img_obj["bytes"] if isinstance(img_obj, dict) else img_obj
                rel_path = f"images/{dom}/{spl}/{idx_counter:05d}.jpg"
                dst = target / rel_path
                if not dst.is_file():
                    with Image.open(io.BytesIO(raw_bytes)) as im:
                        im.convert("RGB").save(dst, format="JPEG", quality=92)
                lbl_i = int(lbl)
                cname = class_names[lbl_i] if lbl_i < len(class_names) else f"class_{lbl_i:03d}"
                records.append({"domain": dom, "split": spl, "label": lbl_i, "class_name": cname, "path": rel_path})
                idx_counter += 1

    manifest_p.write_text(json.dumps({"class_names": class_names, "records": records}, indent=2) + "\n", encoding="utf-8")
    print(f"[Dataset Done] domainnet ({len(records)} images) -> {target}")


def download_and_unpack_mscoco5k(data_root: Path, no_tqdm: bool = False) -> None:
    _configure_hf_progress(no_tqdm)
    target = data_root / "mscoco5k"
    manifest_p = target / "manifest.json"
    if manifest_p.is_file() and (target / "images").is_dir():
        print(f"[Dataset OK] mscoco5k already unpacked at {target}")
        return

    from huggingface_hub import hf_hub_download

    tok = _get_hf_token()
    tar_dir = target / "_tars"
    img_dir = target / "images"
    tar_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Dataset Download] Fetching clip-benchmark/wds_mscoco_captions test/0..4.tar -> {target} ...")
    items = []
    for shard in range(5):
        fname = f"test/{shard}.tar"
        local_tar = hf_hub_download(
            repo_id="clip-benchmark/wds_mscoco_captions",
            repo_type="dataset",
            filename=fname,
            local_dir=str(tar_dir),
            token=tok,
        )
        with tarfile.open(local_tar, "r") as tf:
            grouped: dict[str, dict[str, bytes]] = {}
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                p = Path(member.name)
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                grouped.setdefault(p.stem, {})[p.suffix.lower()] = fobj.read()
            for stem, files in sorted(grouped.items()):
                img_ext = next((e for e in (".jpg", ".jpeg", ".png", ".webp") if e in files), None)
                txt_bytes = files.get(".txt")
                if img_ext is None or txt_bytes is None:
                    continue
                img_name = f"s{shard}_{stem}{img_ext}"
                (img_dir / img_name).write_bytes(files[img_ext])
                caps = [c.strip() for c in txt_bytes.decode("utf-8", errors="ignore").splitlines() if c.strip()]
                if caps:
                    items.append({"image": f"images/{img_name}", "captions": caps})

    manifest_p.write_text(json.dumps({"num_images": len(items), "items": items}, indent=2) + "\n", encoding="utf-8")
    for p in tar_dir.rglob("*.tar"):
        p.unlink(missing_ok=True)
    print(f"[Dataset Done] mscoco5k ({len(items)} images) -> {target}")


def download_sop(data_root: Path, no_tqdm: bool = False) -> None:
    _configure_hf_progress(no_tqdm)
    target = data_root / "sop"
    target.mkdir(parents=True, exist_ok=True)
    files = ["corpus-00000-of-00001.parquet", "query-00000-of-00001.parquet", "qrels-00000-of-00001.parquet"]
    if all((target / fn).is_file() and (target / fn).stat().st_size > 1024 for fn in files):
        print(f"[Dataset OK] sop already present at {target}")
        return

    from huggingface_hub import hf_hub_download

    tok = _get_hf_token()
    print(f"[Dataset Download] Fetching mteb/stanford-online-products -> {target} ...")
    for fn in files:
        out_p = target / fn
        if out_p.is_file() and out_p.stat().st_size > 1024:
            continue
        hf_hub_download(
            repo_id="mteb/stanford-online-products",
            repo_type="dataset",
            filename=fn,
            local_dir=str(target),
            token=tok,
        )
    print(f"[Dataset Done] sop -> {target}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and unpack visual/multimodal datasets (DomainNet, MSCOCO-5K, SOP) and frozen ViT/CLIP/SigLIP2/DINOv2 backbones."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["domainnet", "mscoco5k", "sop"],
        choices=["domainnet", "mscoco5k", "sop"],
        help="Visual/multimodal datasets to download and unpack.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["clip_b16", "siglip2_b16", "dinov2_b14", "clip_l14"],
        choices=["clip_b16", "siglip2_b16", "dinov2_b14", "clip_l14"],
        help="Frozen foundation model backbones to download.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ.get("CARAT_DATA_ROOT", str(Path.home() / "work" / "datasets" / "retrieval"))),
        help="Target dataset root directory (default: $CARAT_DATA_ROOT or ~/work/datasets/retrieval).",
    )
    parser.add_argument(
        "--model-root",
        type=Path,
        default=Path(os.environ.get("CARAT_MODEL_ROOT", str(Path.home() / "work" / "models"))),
        help="Target backbone model root directory (default: $CARAT_MODEL_ROOT or ~/work/models).",
    )
    parser.add_argument("--skip-models", action="store_true", help="Skip downloading frozen backbone weights.")
    parser.add_argument("--skip-datasets", action="store_true", help="Skip downloading visual/multimodal datasets.")
    add_progress_args(parser)
    args = parser.parse_args()

    n_stages = int(not args.skip_models) + int(not args.skip_datasets)
    cur = 0
    if not args.skip_models:
        cur += 1
        print_stage(cur, max(n_stages, 1), "Ensuring Frozen Visual/Multimodal Foundation Backbones")
        download_visual_models(args.models, args.model_root.expanduser(), no_tqdm=args.no_tqdm)
    if not args.skip_datasets:
        cur += 1
        print_stage(cur, max(n_stages, 1), "Ensuring Visual & Cross-Modal Retrieval Datasets")
        droot = args.data_root.expanduser()
        if "domainnet" in args.datasets:
            download_and_unpack_domainnet(droot, no_tqdm=args.no_tqdm, log_interval=args.log_interval)
        if "mscoco5k" in args.datasets:
            download_and_unpack_mscoco5k(droot, no_tqdm=args.no_tqdm)
        if "sop" in args.datasets:
            download_sop(droot, no_tqdm=args.no_tqdm)


if __name__ == "__main__":
    main()
