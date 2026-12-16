"""Environment and C++17 OpenMP/F16C toolchain preflight checker for CARAT-PQ."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Python, PyTorch/CUDA, FAISS, and C++17 OpenMP/F16C kernel readiness.")
    _ = parser.parse_args()
    import faiss
    import numpy as np
    import safetensors
    import torch

    from carat_pq import __version__
    from carat_pq.cpu_adc_kernel import get_cpu_adc_lib

    cxx = os.environ.get("CXX") or shutil.which("g++")
    lib = get_cpu_adc_lib()

    report = {
        "carat_pq_version": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cxx_compiler": cxx,
        "cpu_openmp_kernel_ready": bool(lib is not None),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "faiss": getattr(faiss, "__version__", "installed"),
        "safetensors": safetensors.__version__,
        "audited_outputs_present": len(list((ROOT / "outputs").glob("*.json"))),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
