"""Lightweight progress visualization, deterministic seeding, and offline JSONL telemetry for CARAT-PQ."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any, Dict, Iterable, Iterator, Optional, TextIO

import numpy as np

try:
    from tqdm import tqdm as _tqdm
except ImportError:
    _tqdm = None


def suppress_third_party_tqdm_if_needed(no_tqdm: bool = False, stream: Optional[TextIO] = None) -> None:
    """Disable third-party (HuggingFace / tqdm) carriage-return bars in non-TTY or --no-tqdm runs."""
    target_stream = stream if stream is not None else sys.stderr
    env_disable = os.environ.get("NO_TQDM", "").strip().lower() in {"1", "true", "yes"}
    is_tty = bool(hasattr(target_stream, "isatty") and target_stream.isatty())
    if no_tqdm or env_disable or (not is_tty):
        os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        os.environ["TQDM_DISABLE"] = "1"
        try:
            import transformers

            transformers.utils.logging.disable_progress_bar()
        except Exception:
            pass


def configure_cpu_threads(num_threads: int = 20) -> int:
    """Bind OpenMP thread count explicitly across CARAT-PQ C++ kernel, FAISS C++, and PyTorch CPU."""
    eff = max(1, min(int(num_threads), int(os.cpu_count() or num_threads)))
    os.environ["OMP_NUM_THREADS"] = str(eff)
    os.environ["CARAT_OMP_THREADS"] = str(eff)
    try:
        import faiss

        faiss.omp_set_num_threads(eff)
    except Exception:
        pass
    try:
        import torch

        torch.set_num_threads(eff)
    except Exception:
        pass
    return eff


def seed_everything(seed: int = 42) -> int:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    suppress_third_party_tqdm_if_needed()
    s = int(seed)
    os.environ["PYTHONHASHSEED"] = str(s)
    random.seed(s)
    np.random.seed(s)
    try:
        import torch

        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)
    except Exception:
        pass
    return s


def worker_init_fn(worker_id: int) -> None:
    """Deterministic DataLoader worker seeding helper."""
    base_seed = np.random.get_state()[1][0]
    s = int((int(base_seed) + int(worker_id)) % (2**32 - 1))
    random.seed(s)
    np.random.seed(s)


def print_stage(idx: int, total: int, title: str, stream: Optional[TextIO] = None) -> None:
    """Emit standardized outer stage progress banner with immediate stream flush."""
    out = stream if stream is not None else sys.stdout
    out.write(f"[Stage {idx}/{total}] {title}\n")
    out.flush()


def gpu_peak_mem_mb() -> float:
    """Return current CUDA peak allocated memory in MiB (0.0 on CPU-only runtimes)."""
    try:
        import torch

        if torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
    except Exception:
        pass
    return 0.0


def reset_gpu_peak_mem() -> None:
    """Reset CUDA peak memory statistics prior to an isolated benchmark stage."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def collect_run_metadata(seed: int, argv: Optional[list[str]] = None, cwd: Optional[Path] = None) -> Dict[str, Any]:
    """Capture reproducibility provenance (git commit, seed, CLI command, Python/PyTorch versions)."""
    git_commit = "unknown"
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd) if cwd is not None else None,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if out:
            git_commit = out
    except Exception:
        pass

    torch_ver = "unavailable"
    try:
        import torch

        torch_ver = torch.__version__
    except Exception:
        pass

    carat_ver = "1.0.2"
    try:
        from . import __version__ as _ver

        carat_ver = str(_ver)
    except Exception:
        pass

    cmd_tokens = argv if argv is not None else [Path(sys.argv[0]).name, *sys.argv[1:]]
    return {
        "carat_pq_version": carat_ver,
        "git_commit": git_commit,
        "seed": int(seed),
        "cmd": " ".join(cmd_tokens),
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "torch_version": torch_ver,
    }


def _format_metrics(metrics: Optional[Dict[str, Any]]) -> str:
    if not metrics:
        return ""
    parts: list[str] = []
    for key, val in metrics.items():
        if isinstance(val, float):
            parts.append(f"{key}={val:.4f}")
        else:
            parts.append(f"{key}={val}")
    return " | ".join(parts)


class AdaptiveProgress:
    """TTY-aware progress iterator: uses tqdm on interactive terminals and CR-free line logs otherwise."""

    def __init__(
        self,
        iterable: Iterable[Any],
        total: Optional[int] = None,
        desc: str = "",
        unit: str = "it",
        no_tqdm: bool = False,
        log_interval: int = 10,
        stream: Optional[TextIO] = None,
    ) -> None:
        self.iterable = iterable
        if total is None and hasattr(iterable, "__len__"):
            try:
                total = len(iterable)  # type: ignore[arg-type]
            except TypeError:
                total = None
        self.total = total
        self.desc = desc or "Progress"
        self.unit = unit
        self.log_interval = max(1, int(log_interval))
        self.stream = stream if stream is not None else sys.stderr

        env_disable = os.environ.get("NO_TQDM", "").strip().lower() in {"1", "true", "yes"}
        is_tty = bool(hasattr(self.stream, "isatty") and self.stream.isatty())
        self.use_tqdm = bool((not no_tqdm) and (not env_disable) and is_tty and (_tqdm is not None))
        if not self.use_tqdm:
            suppress_third_party_tqdm_if_needed(no_tqdm=True, stream=self.stream)

        self._pbar: Any = None
        self._start_time = 0.0
        self._step = 0
        self._last_logged_step = 0
        self._latest_metrics: Dict[str, Any] = {}

    def __enter__(self) -> "AdaptiveProgress":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._pbar is not None:
            self._pbar.close()
            self._pbar = None

    def _should_log_step(self, step: int) -> bool:
        if step <= 0:
            return False
        if step == 1 or (step % self.log_interval == 0):
            return True
        if self.total is not None and step == self.total:
            return True
        return False

    def _emit_plain_line(self, step: int) -> None:
        elapsed = max(0.0, time.monotonic() - self._start_time)
        if self.total and self.total > 0:
            pct = min(100.0, 100.0 * step / self.total)
            eta = (elapsed / step) * max(0, self.total - step) if step > 0 else 0.0
            prefix = f"[{self.desc}] {step}/{self.total} ({pct:.1f}%) | elapsed {elapsed:.1f}s | ETA {eta:.1f}s"
        else:
            prefix = f"[{self.desc}] {step} {self.unit} | elapsed {elapsed:.1f}s"

        metric_str = _format_metrics(self._latest_metrics)
        line = f"{prefix} | {metric_str}\n" if metric_str else f"{prefix}\n"
        self.stream.write(line)
        self.stream.flush()
        self._last_logged_step = step

    def set_postfix(self, metrics: Dict[str, Any]) -> None:
        self._latest_metrics = dict(metrics)
        if self.use_tqdm and self._pbar is not None:
            formatted = {
                k: (f"{v:.4f}" if isinstance(v, float) else v)
                for k, v in self._latest_metrics.items()
            }
            self._pbar.set_postfix(formatted, refresh=False)
        elif (not self.use_tqdm) and self._should_log_step(self._step) and self._last_logged_step < self._step:
            self._emit_plain_line(self._step)

    def __iter__(self) -> Iterator[Any]:
        self._start_time = time.monotonic()
        self._step = 0
        self._last_logged_step = 0

        if self.use_tqdm and _tqdm is not None:
            self._pbar = _tqdm(
                self.iterable,
                total=self.total,
                desc=self.desc,
                unit=self.unit,
                file=self.stream,
                dynamic_ncols=True,
                mininterval=0.5,
                leave=True,
            )
            try:
                for item in self._pbar:
                    self._step += 1
                    yield item
            finally:
                self.close()
            return

        try:
            for item in self.iterable:
                if self._should_log_step(self._step) and self._last_logged_step < self._step:
                    self._emit_plain_line(self._step)
                self._step += 1
                yield item
            if self._step > 0 and self._last_logged_step < self._step:
                if self._should_log_step(self._step) or self.total is None:
                    self._emit_plain_line(self._step)
        finally:
            self.close()


class MetricsLogger:
    """Append-only local JSONL telemetry writer with zero external account dependencies."""

    def __init__(self, log_path: str | Path) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def __enter__(self) -> "MetricsLogger":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        pass

    def log(
        self,
        step: int,
        metrics: Dict[str, Any],
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        record: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "step": int(step),
            "gpu_peak_mb": round(gpu_peak_mem_mb(), 2),
        }
        record.update(metrics)
        if extra:
            record.update(extra)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record


def add_progress_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Attach standard --no-tqdm and --log-interval CLI flags to an ArgumentParser."""
    parser.add_argument(
        "--no-tqdm",
        action="store_true",
        help="Disable interactive tqdm bars and emit single-line plain-text logs.",
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=10,
        help="Step interval for plain-text progress logging in non-TTY mode (default: 10).",
    )
    return parser


def ensure_cached_visual_features(
    cache_root: Path,
    datasets: list[str],
    models: list[str],
    repo_root: Path,
    caller: str = "CARAT-PQ",
    no_tqdm: bool = False,
    log_interval: int = 20,
) -> None:
    """Ensure cached visual/multimodal .npz embeddings exist, extracting on cold-start or emitting clear guidance."""
    missing_ds: list[str] = []
    missing_files: list[Path] = []
    for ds in datasets:
        meta_p = cache_root / ds / "metadata.npz"
        ds_missing = not meta_p.exists()
        if not meta_p.exists():
            missing_files.append(meta_p)
        for m in models:
            mp = cache_root / ds / f"{m}.npz"
            if not mp.exists():
                ds_missing = True
                missing_files.append(mp)
        if ds_missing:
            missing_ds.append(ds)
    if not missing_files:
        return

    data_root = Path(os.environ.get("CARAT_DATA_ROOT", str(Path.home() / "work" / "datasets" / "retrieval")))
    model_root = Path(os.environ.get("CARAT_MODEL_ROOT", str(Path.home() / "work" / "models")))
    dl_script = repo_root / "scripts" / "download_vision_assets.py"
    if any(not (data_root / ds).exists() for ds in missing_ds):
        auto_off = os.environ.get("CARAT_NO_AUTO_DOWNLOAD", "").strip().lower() in {"1", "true", "yes"}
        if not auto_off and dl_script.is_file():
            dl_cmd = [
                sys.executable,
                "-u",
                str(dl_script),
                "--datasets",
                *missing_ds,
                "--models",
                *models,
                "--data-root",
                str(data_root),
                "--model-root",
                str(model_root),
                "--log-interval",
                str(log_interval),
            ]
            if no_tqdm:
                dl_cmd.append("--no-tqdm")
            print(f"[{caller}] Raw visual assets missing at {data_root}; auto-downloading ({', '.join(missing_ds)})...")
            subprocess.run(dl_cmd, cwd=str(repo_root), check=True)
        else:
            ds_str = " ".join(missing_ds)
            mod_str = " ".join(models)
            miss_preview = ", ".join(str(p) for p in missing_files[:4])
            raise SystemExit(
                f"[{caller}] Missing prerequisite visual feature caches ({miss_preview}) and raw datasets were not found at {data_root}.\n"
                f"Run `python scripts/download_vision_assets.py --datasets {ds_str} --models {mod_str}` or configure CARAT_DATA_ROOT / CARAT_MODEL_ROOT."
            )

    cmd = [
        sys.executable,
        "-u",
        str(repo_root / "benchmarks" / "extract_vision_features.py"),
        "--datasets",
        *missing_ds,
        "--models",
        *models,
        "--log-interval",
        str(log_interval),
    ]
    if no_tqdm:
        cmd.append("--no-tqdm")
    print(f"[{caller}] Cold-start cache miss detected: auto-extracting visual features ({', '.join(missing_ds)})...")
    subprocess.run(cmd, cwd=str(repo_root), check=True)


def ensure_cached_beir_features(
    cache_root: Path,
    dataset: str,
    models: list[str],
    repo_root: Path,
    caller: str = "CARAT-PQ",
    no_tqdm: bool = False,
    log_interval: int = 20,
) -> None:
    """Ensure cached BEIR .npz text embeddings exist, extracting on cold-start or emitting clear guidance."""
    missing_models = [m for m in models if not (cache_root / "beir" / dataset / f"{m}.npz").exists()]
    if not missing_models:
        return

    beir_root = Path(os.environ.get("CARAT_BEIR_ROOT", str(Path.home() / "work" / "datasets" / "beir")))
    if not (beir_root / dataset / "corpus.jsonl").exists():
        miss_preview = ", ".join(str(cache_root / "beir" / dataset / f"{m}.npz") for m in missing_models)
        raise SystemExit(
            f"[{caller}] Missing prerequisite BEIR feature caches ({miss_preview}) and raw corpus was not found at {beir_root / dataset}.\n"
            f"Configure CARAT_BEIR_ROOT / CARAT_TEXT_MODEL_ROOT and run:\n"
            f"  python benchmarks/run_beir_rag_and_hybrid.py"
        )

    print(f"[{caller}] Cold-start cache miss detected: auto-extracting BEIR {dataset} ({', '.join(missing_models)})...")
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from benchmarks.run_beir_rag_and_hybrid import get_or_extract_beir_embeddings

    get_or_extract_beir_embeddings(dataset, missing_models, no_tqdm=no_tqdm, log_interval=log_interval)
