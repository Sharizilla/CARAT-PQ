# CARAT-PQ: Codebook-Adjoint Regularized Asymmetric Transport for Zero-Reindex Cross-Model Upgrades in Product-Quantized Vector Databases

[![CI](https://github.com/Sharizilla/CARAT-PQ/actions/workflows/ci.yml/badge.svg)](https://github.com/Sharizilla/CARAT-PQ/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![C++17 OpenMP/F16C](https://img.shields.io/badge/CPU_Kernel-C%2B%2B17_OpenMP%2FF16C-00599C.svg)](carat_pq/_carat_cpu_adc.cpp)
[![CUDA PyTorch CSR](https://img.shields.io/badge/GPU_Kernel-PyTorch_CUDA_CSR-76B900.svg)](carat_pq/carat_transport.py)
[![Hugging Face Operators](https://img.shields.io/badge/Hugging%20Face-Sanicee%2FCARAT--PQ-FFD21E.svg)](https://huggingface.co/Sanicee/CARAT-PQ)
[![Preprint DOI](https://img.shields.io/badge/Preprint-10.5281%2Fzenodo.25265417-007ec6.svg)](https://doi.org/10.5281/zenodo.25265417)
[![Software DOI](https://img.shields.io/badge/Code%20v1.0.2-10.5281%2Fzenodo.25273229-007ec6.svg)](https://doi.org/10.5281/zenodo.25273229)

Official `carat_pq` Python SDK, `carat-pq` (`python -m carat_pq`) CLI, C++17 `OpenMP/F16C` + CUDA `CSR` dual-track search engines, automated theorem witness verification, and full symmetric-cosine benchmark suite for **CARAT-PQ** (*Codebook-Adjoint Regularized Asymmetric Transport for Zero-Reindex Cross-Model Upgrades in Product-Quantized Vector Databases*).

### Three-Tier Reproducibility Quick-Menu (CPU or GPU) — Full Step-by-Step Guide: [`docs/REPRODUCE.md`](docs/REPRODUCE.md)

| Reproducibility Tier | Command | Runtime & Scope |
| :--- | :--- | :--- |
| `Level 1` — Zero-Dataset Code, Kernel & Audit Check | `./reproduce_all.sh --quick` | `~20 s` on any CPU/GPU: C++17 `OpenMP/F16C` compile, 26 unit tests, CLI demo, 3 SDK tutorials & `--strict` audit *(add `./reproduce_all.sh --plots` to render all 7 paper figures in `~3 s`)* |
| `Level 2` — Exact `0.00-pp` Paper Table Reproduction from Hugging Face | `carat-pq hub-eval --all --skip-10m` *(or `--all` across all 24 suites incl. `NQ-1M` & `10M`)* | `~10–35 s`: pulls SHA-256-verified `.safetensors` (23 operators covering 24 evaluation suites, as the 10M operator serves both visual & zero-shot T2I tracks) + frozen `.faiss` + zero-pickle `.npz` queries from `Sanicee/CARAT-PQ`, reproducing Tables 2/3/4/6 to `0.00 pp` |
| `Level 3` — Unattended Raw-Data Cold-Start Full Pipeline | `./reproduce_all.sh --full` | `~1.5–2 h` on 24 GiB CUDA GPU (`~30–35 GiB` disk): auto-downloads raw visual/BEIR corpora & frozen foundation backbones, builds `IVF-OPQ` indices, runs all 7 benchmark ledgers & exports checkpoints |

*Prerequisite: `pip install -e .` for Levels 1–2 (lightweight CPU/GPU core, zero `transformers`/`huggingface_hub` dependency); `pip install -e ".[bench]"` for Level 3.*

<p align="center">
  <img src="assets/fig1_overview.png" width="96%" alt="CARAT-PQ Structural Motivation and Unified Zero-Tuning Performance"/>
</p>

---

## 1. Overview & Key Contributions

Production vector database management systems (VDBMSs) store millions to billions of items as byte-packed Inverted File with Product Quantization (`IVF-PQ` / `IVF-OPQ`) codes while purging raw media and uncompressed `FP32` vectors. Upgrading a deployed system to a newer foundation encoder ($d_1 \ge d_0$, e.g., $384\text{-D} \to 1024\text{-D}$ in text RAG or $512\text{-D} \to 768\text{-D}$ in multimodal search) exposes three fundamental bottlenecks:
1. **Training-time compatible learning** requires modifying the training of $\phi_1$ rather than adopting frozen off-the-shelf foundation encoders;
2. **Dequantize-Map-Requantize (`DMR`) rebuilds** incur full index-rewrite downtime and double-quantization distortion ($-3.16$ to $-13.67\text{ pp}$ `NDCG@10` vs. zero-reindex CARAT-PQ across `BEIR`, and $-7.42$ to $-30.96\text{ pp}$ vs. native $\mathbb{R}^{d_1}$ `PQ`);
3. **Query-to-Legacy (`Q2L`) projections** project queries into a rank $d_0$ bottleneck, suffer modality/instruction-prefix **cone-gap drift** ($\Vert\delta _ {\mathrm{drift}}\Vert _ 2 = 1.094$ under quantized $\hat{z}^{(0)}$ calibration [ $1.180$ under raw $z^{(0)}$ ] vs. $0.0236$ unseen-gallery drift for CARAT-PQ), and restrict newly ingested documents to legacy dimensionality.

**CARAT-PQ** reverses the transport direction at the **codebook level** in closed form using a small unlabeled calibration set $\mathcal{D} _ {\mathrm{cal}}$ ($N _ {\mathrm{cal}} \ll N$) and writes **zero bytes (`0 B`)** to the $N \times M$ compressed inverted lists:

- **Stage 1 — Shrinkage Polar Operator + Continuous Cone-Isometry Interpolation Ansatz:** Solves a Ledoit–Wolf shrinkage-regularized rectangular polar operator scaled by the exact Bayes-MMSE posterior trace gain $\eta _ {\mathrm{MMSE}}^\star$, coupled with a continuous cone-isometry interpolation ansatz (where $\omega _ {\mathrm{iso}} \in [0, 1)$ lies in the half-open unit interval) for concentric model families (**Theorem 2(a)**).
- **Stage 2 — Voronoi Graph-Laplacian Resolvent Cell-Center Lifting:** Lifts coarse IVF cell centers into $\mathbb{R}^{d_1}$ via a normalized centroid graph-Laplacian resolvent with unconditional SPD conditioning and discrete harmonic contraction across empty Voronoi cells (**Theorem 3**), expanding centered manifold span up to $\min(\max(0, K _ {\mathrm{obs}}-1) + d_0, d_1)$ while factorizing online inner products into **one single $M \times 256$ residual `ADC` table per query** ($O(1)$ in `nprobe`, profiled at `5.8–8.2 µs/query` amortized batch time, **Theorem 1(c)**).
- **Stage 3 — Native $\mathbb{R}^{d_1}$ Routing, Stiefel-Exact Hardware `FP16` Static Norm Table & Scale-Consistent Spearman–Gumbel Hybrid Fusion:** Re-routes queries directly against unit lifted centroids $\nu _ c^{(1)} \in \mathbb{S}^{d_1-1}$, corrects non-isometric cosine denominators via a static $K_c \times M \times 256$ norm table $S_c[m,b]$ (**exact** $\mathcal{E} _ {\mathrm{cross}} \equiv 0$ **at** $\gamma _ {\mathrm{eff}}^\star = 0$ and formally bounded in IEEE-754 `FP16`, **Theorem 2(b)**, cutting 10M operator RAM by `45.5%` to `153.5 MiB` with `0.0015%` mAP delta), and supports zero-dual-write native $\mathbb{R}^{d_1}$ streaming ingestion via scale-consistent Spearman–Gumbel shard fusion (**Proposition 1**).

<p align="center">
  <img src="assets/fig2_10m_pareto.png" width="96%" alt="10M IVF4096-OPQ64 Dual-Track Scalability and Microsecond Stage Breakdown"/>
</p>

---

## 2. Installation & Out-of-the-Box Usage

### 2.1 Install as a Standard Python Package (`carat_pq` SDK + `carat-pq` CLI)

```bash
pip install -e .               # Core SDK + auto-compiling C++17 OpenMP/F16C kernel + CLI
# Or with full benchmark / model extraction dependencies:
pip install -e ".[bench]"
```

### 2.2 Python SDK Quickstart (Load Any Existing `.faiss` Index in 3 Lines)

For a self-contained runnable example that synthesizes a legacy `.faiss` index and runs without external files, execute [`python examples/01_quickstart_zero_reindex.py`](examples/01_quickstart_zero_reindex.py).

```python
from carat_pq import CARATPQConfig, CARATPQTransport, load_faiss_ivfpq_snapshot

# Input array conventions (2D contiguous `np.ndarray`, `dtype=np.float32`):
#   - z0_cal:    shape (N_cal, d0), paired legacy embeddings matching the index's L2-normalized preprocessing
#   - z1_cal:    shape (N_cal, d1), paired target embeddings (unit L2-normalized)
#   - q1_native: shape (N_q, d1),   target query embeddings (`search_cpu` / `search` auto-L2-normalize internally)

# 1. Auto-detect and validate an existing frozen legacy d0=384 FAISS IVF-PQ or IVF-OPQ index
snap_legacy = load_faiss_ivfpq_snapshot("legacy_ivf1024_opq48.faiss")

# 2. Closed-form zero-write calibration to d1=1024 (0 bytes written to codes, FP16 norm LUT)
carat = CARATPQTransport(CARATPQConfig(norm_lut_dtype="fp16"), device="cuda").fit(
    snap_legacy, z0_cal, z1_cal
)
# (Or pure compressed-code mode without phi_0 / z0_cal on indexed int64 record IDs `cal_ids` of shape (N_cal,):
#  CARATPQTransport(CARATPQConfig(lambda_pq=0.0, norm_lut_dtype="fp16")).fit_from_codes(snap_legacy, cal_ids, z1_cal))

# 3. Microsecond single-table online search on CPU (C++17 OpenMP/F16C) or GPU (CUDA CSR)
scores_cpu, ids_cpu, stats_cpu = carat.search_cpu(q1_native, topk=100, nprobe=16, num_threads=20)
scores_gpu, ids_gpu, stats_gpu = carat.search(q1_native, topk=100, nprobe=16)

# 4. Persist / reload local .safetensors, or pull any of the 23 paper operators (covering 24 evaluation suites) from Hugging Face Hub
carat.save_safetensors("carat_operator_fp16.safetensors")
carat_reloaded = CARATPQTransport.from_safetensors("carat_operator_fp16.safetensors", snap_legacy)
carat_hub = CARATPQTransport.from_hub("nq1m_minilm_l6_384_to_e5_large_1024", snapshot=None)  # auto-verifies SHA-256 & manifold invariants
```

### 2.3 Zero-Code Command-Line Interface (`carat-pq` / `python -m carat_pq`) & Hugging Face Hub Pull

```bash
# Runtime & C++17 OpenMP/F16C kernel diagnostics + 5-second zero-dataset upgrade demo (pass --plot to render a 3-panel manifold & µs diagnostic chart)
carat-pq info
python -m carat_pq demo --plot outputs/figures/demo_manifold_diagnostic.png

# List, pull, SHA-256 verify, audit manifold invariants, and benchmark any of the 23 Hugging Face operators (`Sanicee/CARAT-PQ`) in ~5 seconds (zero datasets required):
carat-pq hub-list
carat-pq hub-inspect beir_scifact_minilm_l6_384_to_e5_large_1024 --bench-kernel
carat-pq hub-inspect prod10m_clip_b16_to_siglip2_b16 --bench-kernel

# Exact 0.00-pp paper-table accuracy reproduction directly from Hugging Face frozen .faiss indices + zero-pickle queries (prints live scorecard & optional y=x parity plot):
carat-pq hub-eval beir_scifact_minilm_l6_384_to_e5_large_1024
carat-pq hub-eval nq1m_minilm_l6_384_to_e5_large_1024
carat-pq hub-eval prod10m_clip_b16_to_siglip2_b16
carat-pq hub-eval --all --skip-10m --plot outputs/figures/hub_eval_parity.png

# Render all 7 IEEE TKDE publication figures (300-DPI PNG + vector PDF) from outputs/*.json in ~3 seconds:
./reproduce_all.sh --plots

# Calibrate and search directly on saved .faiss and .npy files (supports local .safetensors OR remote `hf://` Hub URIs)
carat-pq calibrate --faiss-index legacy.faiss --cal-old z0.npy --cal-new z1.npy --out carat_op.safetensors
carat-pq calibrate --faiss-index legacy.faiss --cal-ids cal_ids.npy --cal-new z1.npy --out carat_op_codeonly.safetensors
carat-pq search --faiss-index legacy.faiss --operator carat_op.safetensors --queries q1.npy --topk 100 --nprobe 16 --out topk.npz
carat-pq search --faiss-index legacy.faiss --operator hf://nq1m_minilm_l6_384_to_e5_large_1024 --queries q1.npy --topk 100 --nprobe 16

# Self-contained tutorials for usage, hybrid streaming shards, and custom research extensions
python examples/01_quickstart_zero_reindex.py
python examples/02_hybrid_streaming_shards.py
python examples/03_custom_research_extension.py
```

---

## 3. Summary of Main Experimental Results (Symmetric Cosine Scoring, Single Zero-Tuning Preset)

All 20 same- and cross-dimensional suites (12 `BEIR` RAG + 8 Vision/Open-Set/T2I), `BEIR NQ-1M` (1,000,000 real Wikipedia passages), and `1M / 10M` `IVF4096-OPQ64` benchmarks use **one identical hyperparameter preset** ([`configs/default.yaml`](configs/default.yaml)), quantized $\hat{z}^{(0)}$ calibration, and symmetric Static-Norm-LUT cosine scoring across all methods.

| Benchmark Suite | Upgrade ($d_0 \to d_1$) | Frozen PQ Index | Rect. Procrustes | Drift-MLP | DMR Rebuild | **CARAT-PQ (0 B Write)** |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **BEIR FiQA** (`57.6k`, Same-Dim) | `MiniLM-384 → BGE-small-384` | `IVF128-OPQ48` | 25.99 / 78.55 | 22.35 / 74.38 | 19.21 / 73.30 | **26.88 / 79.48** *(NDCG / Hit@100)* |
| **BEIR FiQA** (`57.6k`) | `MiniLM-384 → BGE-large-1024` | `IVF128-OPQ48` | 25.61 / 78.24 | 21.89 / 75.15 | 19.13 / 74.85 | **26.91 / 80.25** *(NDCG / Hit@100)* |
| **BEIR FiQA** (`57.6k`) | `MiniLM-384 → E5-large-1024` | `IVF128-OPQ48` | 17.18 / 72.07 | 16.76 / 73.46 | 14.10 / 67.44 | **23.05 / 76.70** *(NDCG / Hit@100)* |
| **BEIR SciFact** (`5.2k`) | `MiniLM-384 → E5-large-1024` | `IVF64-OPQ48` | 38.52 / 78.33 | 38.17 / 81.33 | 45.41 / 87.33 | **54.12 / 88.67** *(NDCG / Hit@100)* |
| **BEIR Quora** (`522.9k`) | `MiniLM-384 → BGE-large-1024` | `IVF512-OPQ48` | 68.64 / 96.30 | 65.60 / 95.74 | 55.78 / 92.96 | **69.45 / 96.66** *(NDCG / Hit@100)* |
| **BEIR NQ-1M** (`1,000,000` Real Wiki) | `MiniLM-384 → E5-large-1024` | `IVF1024-OPQ48` (`45.78 MiB`, `np=16`) | 24.71 / 67.93 | 20.90 / 64.28 | 13.46 / 50.17 | **27.56 / 69.84** *(`13.17 s` E2E [`0.49 s` solver] vs `1,285.7 s`, `97.6×`)* |
| **DomainNet** (`19.6k`, Same-Dim) | `CLIP-L/14-768 → DINOv2-768` | `IVF128-OPQ64` | 75.74 / 48.90 | 69.50 / 35.42 | 73.72 / 50.22 | **76.24 / 52.12** *(R@1 / mAP@100)* |
| **SOP Open-Set** (`80.8k`) | `CLIP-B/16-512 → SigLIP 2-768` | `IVF512-OPQ64` | 36.88 / 22.74 | 23.20 / 14.45 | 33.50 / 21.24 | **41.32 / 25.42** *(R@1 / mAP@100)* |
| **MSCOCO Zero-Shot T2I** (`23.1k`) | `CLIP-B/16-512 → SigLIP 2-768` | `IVF128-OPQ64` *(0 Text Cal)* | 10.23 / 17.24 | 0.19 / 0.63 | 11.37 / 20.67 | **22.09 / 33.55** *(R@1 / mAP@100)* |
| **10M Visual Dual-Track** (`10,000,000`) | `CLIP-B/16-512 → SigLIP 2-768` | `IVF4096-OPQ64` (`610.35 MiB`, `np=8`) | 31.38 (`11,235` 256M FAISS QPS) | 21.55 | — | **36.47** (`12,621` CPU / `16,609` GPU QPS) |
| **10M Zero-Shot T2I** (`10,000,000`) | `CLIP-B/16-512 → SigLIP 2-768` | `IVF4096-OPQ64` (`nprobe=16`) | 7.83 | 0.01 | — | **32.21** (`33,748` GPU QPS) |

---

## 4. Modular Repository Architecture & Paper Reproduction Map

```text
CARAT-PQ/
├── carat_pq/                                  # Installable Python SDK & CLI (`pip install -e .`)
│   ├── carat_transport.py                     # Closed-form 3-stage calibration, CUDA CSR search, .safetensors I/O & hybrid fusion
│   ├── _carat_cpu_adc.cpp                     # C++17 OpenMP/SIMD + F16C FP16 single-table CPU kernel & 3-stage µs profiler
│   ├── cpu_adc_kernel.py                      # Portable auto-compiling ctypes wrapper (x86_64 AVX2/F16C + ARM64 fallback)
│   ├── faiss_pq_index.py                      # Precondition-checked FAISS IVF-PQ/OPQ loader & PyTorch GPU streaming OPQ/IVF builder
│   ├── baselines.py                           # Symmetric-cosine Rectangular Procrustes, trace-scaled Ridge, EMNLP'25 Drift-MLP & DMR
│   ├── metrics.py                             # Retrieval evaluation metrics (R@K, mAP@100, binary NDCG@10, Hit@100)
│   ├── progress.py                            # 20T thread binding, TTY-adaptive progress (`--no-tqdm`), seeding & JSONL telemetry
│   ├── hub.py                                 # Zero-extra-dependency Hugging Face Hub downloader, SHA-256 verifier & exact `hub-eval` engine
│   ├── viz.py                                 # Live terminal reproduction scorecards, `y=x` paper-parity plots & manifold/latency diagnostics
│   ├── cli.py                                 # `carat-pq` CLI (`info`, `demo`, `calibrate`, `search`, `hub-list`, `hub-inspect`, `hub-eval`)
│   └── __main__.py                            # `python -m carat_pq` entry point
├── examples/                                  # Zero-dataset runnable tutorials & research extension templates
│   ├── 01_quickstart_zero_reindex.py          # Minimal .faiss upgrade, .safetensors round-trip, CPU/GPU search & µs profile
│   ├── 02_hybrid_streaming_shards.py          # Dual-shard streaming ingestion with scale-consistent Spearman-Gumbel calibration
│   └── 03_custom_research_extension.py        # Subclassing CARATPQTransport & benchmarking against built-in baselines
├── benchmarks/                                # Paper-mapped experimental benchmark suites
│   ├── extract_vision_features.py             # Frozen backbone feature extraction (CLIP-B/16, SigLIP 2-B, DINOv2-B/14, CLIP-L/14)
│   ├── run_vision_and_crossmodal.py           # Table 3 (8 suites), Table 5 Top ablation (incl. lambda_pq=0), Fig. S-2 1M sweeps
│   ├── run_1m_dual_track.py                   # Table S-II 1M CPU vs. CPU & GPU vs. GPU apples-to-apples benchmark (20T + B=1)
│   ├── run_beir_rag_and_hybrid.py             # Table 2 (FiQA/SCIDOCS/Quora), Fig. 3 & Table S-IV hybrid streaming ingestion
│   ├── run_10m_production_and_stats.py        # Table 4 & Fig. 2 (10M IVF4096-OPQ64, 256M equal-RAM), Table 5 t-tests, Table S-III
│   └── run_nq1m_fp16_ood_plateaus.py          # Table 2 (NFCorpus/SciFact), Table 6 & S-V (NQ-1M, FP16, 5/5 OOD), Fig. 4 & S-3
├── configs/
│   └── default.yaml                           # Universal zero-tuning hyperparameter preset & Table-to-Script registry
├── scripts/                                   # Verification, theorem witnesses, paper asset generation & HF export utilities
│   ├── check_env.py                           # Toolchain, C++17 OpenMP/F16C kernel & CUDA preflight checker
│   ├── download_vision_assets.py              # Unattended cold-start downloader/unpacker for DomainNet, MSCOCO-5K, SOP & 4 frozen backbones
│   ├── verify_theorems.py                     # Automated numerical tightness witnesses for Theorems 1-3 & Prop. 1 (cold-start capable)
│   ├── generate_paper_assets.py               # Deterministic generator of all 11 LaTeX tables & 7 vector PDF figures
│   ├── export_hf_operators.py                 # Exports all 23 pre-calibrated .safetensors operators + SHA-256 manifest
│   ├── export_hf_eval_bundles.py              # Stages 12 frozen .faiss snapshots + 24 zero-pickle CSR/label query bundles for `hub-eval`
│   └── audit_paper_numbers.py                 # Pure-stdlib zero-dependency `--strict` JSON, prose, LaTeX log, PDF & hygiene auditor
├── outputs/                                   # All 7 audited 0-NaN empirical benchmark JSON ledgers (with provenance metadata)
├── docs/                                      # Complete mathematical proofs (THEOREMS_AND_PROOFS.md) & REPRODUCE.md
├── tests/                                     # 26 unit tests (algebraic exactness, empty cells, CPU/GPU/FP16, Hub/hub-eval, viz, CLI, hygiene)
└── reproduce_all.sh                           # One-command driver (`--quick` | `--plots` | `--theorems` | `--full` pipeline)
```

*(Note: A lightweight `core/` re-export shim is retained at the repository root for backward-compatible in-repo `from core import ...` execution; installed wheel distributions package the canonical `carat_pq` module.)*

Run the one-command fast verification (zero external datasets required):

```bash
./reproduce_all.sh --quick
```

---

## 5. Open-Science Archives, License & Citation

- **Source Code & Benchmark Ledgers:** [`https://github.com/Sharizilla/CARAT-PQ`](https://github.com/Sharizilla/CARAT-PQ) (Zenodo Software Archive `v1.0.2`: [`10.5281/zenodo.25273229`](https://doi.org/10.5281/zenodo.25273229), Concept DOI: [`10.5281/zenodo.25265411`](https://doi.org/10.5281/zenodo.25265411))
- **Pre-Calibrated SafeTensors Operators (23 Operators, `427.80 MiB`, covering all 24 Paper Evaluation Suites) & Frozen Evaluation Bundles (`eval_indices/` + `eval_queries/`):** [`https://huggingface.co/Sanicee/CARAT-PQ`](https://huggingface.co/Sanicee/CARAT-PQ)
- **Preprint & Supplementary Proofs:** [`10.5281/zenodo.25265417`](https://doi.org/10.5281/zenodo.25265417)

Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for machine-readable citation metadata:

```bibtex
@misc{chen2026caratpq,
  author    = {Chen, Hao},
  title     = {Codebook-Adjoint Regularized Asymmetric Transport for Zero-Reindex Cross-Model Upgrades in Product-Quantized Vector Databases},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25265417},
  url       = {https://doi.org/10.5281/zenodo.25265417},
  note      = {Software archive (v1.0.2): https://doi.org/10.5281/zenodo.25273229}
}
```
