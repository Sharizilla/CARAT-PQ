# Reproducibility & Developer Guide for CARAT-PQ

## Three-Tier Reproducibility Quick-Menu

| Reproducibility Tier | Entry Command | Hardware & Expected Time | Verification Target |
| :--- | :--- | :--- | :--- |
| `Level 1` — Zero-Dataset Sanity & Kernel Check | `./reproduce_all.sh --quick` | Any Linux CPU or GPU (`~20–30 s`) | C++17 `OpenMP/F16C` compile, all 26 unit tests, CLI demo, 3 SDK tutorials & `--strict` JSON/hygiene audit *(run `./reproduce_all.sh --plots` to render all 7 paper figures as 300-DPI PNG + PDF in `~3 s`)* |
| `Level 2` — Exact `0.00-pp` Paper Table Parity via Hugging Face | `carat-pq hub-eval --all --skip-10m` *(or `carat-pq hub-eval --all`)* | Any CPU or GPU (`~10–35 s` non-10M; `+10–25 s` for `10M`) | Pulls SHA-256-verified `.safetensors` + 12 frozen `.faiss` snapshots + 24 zero-pickle `.npz` query/qrel bundles from `Sanicee/CARAT-PQ`, matching Tables 2, 3, 4 & 6 to `0.00 pp` |
| `Level 3` — Unattended Raw-Data Cold-Start Full Pipeline | `./reproduce_all.sh --full` | Linux + 24 GiB CUDA GPU (`~1.5–2 h` compute, `~30–35 GiB` disk) | Automatically downloads raw visual/BEIR datasets & frozen foundation backbones, extracts embeddings, builds `IVF-OPQ` indices, runs all 7 benchmark ledgers & exports Hub bundles |

*Prerequisite: `pip install -e .` for Levels 1–2 (lightweight CPU/GPU core); `pip install -e ".[bench]"` for Level 3.*

## 1. System & Environment Requirements

- **OS & Compiler:** Linux (`x86_64` with `AVX2/FMA/F16C` or `ARM64` with IEEE-754 half-float fallback), `g++ >= 9.0` supporting `-std=c++17 -fopenmp`.
- **Python:** `Python >= 3.10` (`3.11` recommended), `PyTorch >= 2.1`, `faiss-cpu >= 1.8.0`, `safetensors >= 0.4.0`.
- **Reference Hardware Used in Paper:** Intel Core i9-13900HK (`OMP_NUM_THREADS=20`) + 1× NVIDIA RTX 3090 (24 GiB VRAM, `270 W`).

```bash
pip install -e ".[bench]"
# Or via requirements.txt:
pip install -r requirements.txt && pip install -e .
```

## 2. Fast Zero-Dataset Verification (~20–30 Seconds, CPU or GPU)

Run the unified verification driver to validate the C++17 `OpenMP/F16C` compiler toolchain, all 26 unit tests, both `carat-pq` and `python -m carat_pq` CLIs, all 3 runnable `examples/*.py` tutorials, and the pure-stdlib `--strict` JSON/hygiene auditor:

```bash
./reproduce_all.sh --quick

# Optional (~3 s, requires matplotlib): render all 7 paper figures (300-DPI PNG + vector PDF) into outputs/figures/
# plus a 3-panel manifold lifting, Q2L cone-drift & microsecond stage-breakdown diagnostic chart:
./reproduce_all.sh --plots
carat-pq demo --plot outputs/figures/demo_manifold_diagnostic.png
```

### 2.1 Five-Second Hugging Face Pre-Calibrated Operator Audit (Zero Datasets Required)

All 23 pre-calibrated `.safetensors` operators (`427.80 MiB`, `Sanicee/CARAT-PQ`) can be pulled, cryptographically verified against `MANIFEST.json` SHA-256 digests, checked for manifold/FP16 invariants, and benchmarked through the C++17 `OpenMP/F16C` (and optional CUDA `CSR`) search kernels in one command without downloading raw image or Wikipedia corpora:

```bash
# List all 23 hosted paper operators (domains, dimensions, Kc, M_pq, sizes & SHA-256 prefixes)
carat-pq hub-list

# Pull & verify individual paper operators (e.g. BEIR SciFact, NQ-1M, or 10M IVF4096-OPQ64) and benchmark kernel latency
carat-pq hub-inspect beir_scifact_minilm_l6_384_to_e5_large_1024 --bench-kernel
carat-pq hub-inspect nq1m_minilm_l6_384_to_e5_large_1024 --bench-kernel
carat-pq hub-inspect prod10m_clip_b16_to_siglip2_b16 --bench-kernel

# Or pull & verify all 5 BEIR SciFact/NFCorpus/SCIDOCS operators (or pass --all alone for all 23 suites):
carat-pq hub-inspect --all --domain scifact
```

In Python (`pip install -e .`, zero extra dependencies required):

```python
from carat_pq import CARATPQTransport, evaluate_hub_suite, list_hub_eval_suites, list_hub_operators

print(len(list_hub_operators()), len(list_hub_eval_suites()))  # 23 operators, 24 evaluation suites at Sanicee/CARAT-PQ
op = CARATPQTransport.from_hub("prod10m_clip_b16_to_siglip2_b16", snapshot=None)
# Attach either a frozen .faiss index (`op.bind_snapshot(snap)`) or deterministic synthetic compressed codes:
op.bind_synthetic_codes(n_docs=65536, seed=42)
# Or reproduce exact 0.00-pp paper table metrics on any evaluation suite:
res = evaluate_hub_suite("beir_scifact_minilm_l6_384_to_e5_large_1024")
```

### 2.2 Ten-Second `0.00-pp` Exact Paper Table Reproduction (`carat-pq hub-eval`, CPU or GPU)

To reproduce the exact published metrics in **Table 2, Table 3, Table 4, and Table 6** (`0.00 pp` primary & secondary delta) without downloading 40+ GiB of raw image or Wikipedia files or encountering cold GPU `IVF-OPQ` k-means variance, `Sanicee/CARAT-PQ` hosts all **12 deduplicated frozen legacy `.faiss` indices** (`eval_indices/*.faiss`, `814.30 MiB` including `55.85 MiB` `NQ-1M` and `696.18 MiB` `10M`) and **24 zero-pickle (`allow_pickle=False`) compressed CSR/label query bundles** (`eval_queries/*.npz`, `160.59 MiB`). In default `--dtype fp32` mode, `carat-pq hub-eval` recomputes the exact closed-form `FP32` static norm table `S_lut` in `< 10 ms` from the serialized `FP32` `(W_glob_rot, h_cells, pq_codebooks)` tensors:

```bash
# Reproduce individual paper suites on CPU or GPU (auto-verifies SHA-256 on operator, .faiss index & zero-pickle queries):
carat-pq hub-eval beir_scifact_minilm_l6_384_to_e5_large_1024       # Table 2: NDCG@10 = 54.12%, R@100 = 88.67% (diff = 0.00)
carat-pq hub-eval mscoco23k_t2i_clip_b16_to_siglip2_b16             # Table 3: mAP@100 = 33.55%, R@1   = 22.09% (diff = 0.00)
carat-pq hub-eval nq1m_minilm_l6_384_to_e5_large_1024               # Table 6: NDCG@10 = 27.56%, R@100 = 69.84% (diff = 0.00)
carat-pq hub-eval prod10m_clip_b16_to_siglip2_b16                   # Table 4: mAP@100 = 36.47%, R@1   = 79.88% (diff = 0.00)
carat-pq hub-eval prod10m_t2i_clip_b16_to_siglip2_b16               # Table 4: mAP@100 = 32.21%, R@10  = 54.09% (diff = 0.00)

# Reproduce all 22 non-10M paper suites in one command (~15-35 s, prints live aligned scorecard & optional y=x parity plot), or all 24 suites (`--all`):
carat-pq hub-eval --all --skip-10m --plot outputs/figures/hub_eval_parity.png
carat-pq hub-eval --all --domain nq
```

## 3. Paper Artifact <-> Benchmark Script <-> Output JSON Map

Every benchmark uses the single zero-tuning hyperparameter preset in [`configs/default.yaml`](../configs/default.yaml) under symmetric Static-Norm-LUT cosine scoring and quantized $\hat{z}^{(0)}$ calibration (`Table 1` in the manuscript is the conceptual paradigm comparison table):

| Paper Tables & Figures | Benchmark / Verification Script | Audited Output JSON Ledger |
| :--- | :--- | :--- |
| **Table S-I**, **Fig. S-1** *(Theorems 1–3 & Prop. 1 Witnesses)* | `scripts/verify_theorems.py` | `outputs/theorem_verification.json` |
| **Table 3**, **Table 5 (Top Ablation)**, **Fig. S-2** *(8 Vision/Same-Dim/Open-Set/T2I Suites & 1M Sweeps)* | `benchmarks/run_vision_and_crossmodal.py` | `outputs/vision_and_crossmodal.json`, `outputs/voronoi_routing_1m.json` |
| **Table S-II** *(1M CPU vs. CPU & GPU vs. GPU Apples-to-Apples, 20T Bound)* | `benchmarks/run_1m_dual_track.py` | `outputs/dual_track_1m_benchmark.json` |
| **Table 2 (FiQA Same/Cross-Dim, SCIDOCS, Quora)**, **Fig. 3**, **Table S-IV** *(Hybrid Streaming)* | `benchmarks/run_beir_rag_and_hybrid.py` | `outputs/beir_text_rag_and_hybrid.json` |
| **Table 4**, **Fig. 2**, **Table 5 (Bottom $t$-Tests)**, **Table S-III** *(10M `IVF4096-OPQ64`, 256 MiB Equal-RAM)* | `benchmarks/run_10m_production_and_stats.py` | `outputs/production_10m_and_stats.json` |
| **Table 2 (NFCorpus/SciFact)**, **Table 6**, **Table S-V**, **Fig. 4**, **Fig. S-3** *(`NQ-1M`, `FP16`, `5/5 OOD`, Plateaus)* | `benchmarks/run_nq1m_fp16_ood_plateaus.py` | `outputs/nq1m_fp16_ood_plateaus.json` |
| **All 11 LaTeX Tables & 7 Vector PDF Figures** | `scripts/generate_paper_assets.py` | `paper/tables/*.tex`, `paper/figures/*.pdf` |
| **All 23 Pre-Calibrated `.safetensors` Operators (`427.80 MiB`) & 24 `hub-eval` Bundles** | `scripts/export_hf_operators.py`, `scripts/export_hf_eval_bundles.py` | `checkpoints/{MANIFEST.json, SHA256SUMS.txt, eval_indices/, eval_queries/}` |

## 4. Cold-Start Subset Reproduction (Zero Cache From Raw Text/Images) & Full Pipeline

Configure local dataset and pretrained backbone directories if stored outside `~/work/`:

```bash
export CARAT_DATA_ROOT=~/work/datasets/retrieval
export CARAT_MODEL_ROOT=~/work/models
export CARAT_BEIR_ROOT=~/work/datasets/beir
export CARAT_TEXT_MODEL_ROOT=~/work/models/text_rag
export CARAT_CACHE_ROOT=./cache
```

All benchmark and verification scripts support `--help`, `--no-tqdm` (automatically emitting CR-free single-line ETA logs when redirected to non-TTY files), and `--log-interval`:

```bash
# Cold-start theorem witness verification (auto-extracts DomainNet, MSCOCO & FiQA features if CARAT_CACHE_ROOT is empty, ~6-7 min cold / ~35s cached):
./reproduce_all.sh --theorems

# Cold-start real-data BEIR RAG verification (~4-5 min cold from raw corpus.jsonl -> reproduces Table 2 NFCorpus [N_cal=505] & SciFact [N_cal=3,000]):
python -u benchmarks/run_beir_rag_and_hybrid.py --corpora nfcorpus scifact --skip-hybrid --out outputs/coldstart_beir.json

# Cold-start visual, same-dim & zero-shot cross-modal T2I verification (~8-10 min cold from raw images / ~7-8 min after --theorems -> reproduces Table 3 DomainNet & MSCOCO T2I + Table 5 ablations):
python -u benchmarks/extract_vision_features.py --datasets domainnet mscoco5k
python -u benchmarks/run_vision_and_crossmodal.py --suites domainnet mscoco_t2i --out-vision outputs/coldstart_vision.json
```

> **Note (Determinism & Cold-Start Prerequisites):**
> - **Fixed-Snapshot Determinism:** On any given frozen `.faiss` index snapshot, closed-form `CARATPQTransport.fit()`, C++ `search_cpu()`, PyTorch `search()`, and `fuse_hybrid_shard_scores()` are deterministic to `< 1e-6` with exact ascending-document-ID tie-breaking across CPU and CUDA backends.
> - **Automatic Cold-Start Bootstrapping (Raw Datasets & Frozen Backbones Included):** Every script in `benchmarks/` (including all five `--parts beir_spec nq1m plateaus ood fp16` of `run_nq1m_fp16_ood_plateaus.py`, where `fp16` automatically builds or loads `10m_clipb16_ivf4096_opq64.faiss`) detects empty `CARAT_CACHE_ROOT` directories and extracts required visual/BEIR embeddings automatically. When `CARAT_DATA_ROOT` or `CARAT_MODEL_ROOT` is missing, `scripts/download_vision_assets.py` (invoked automatically unless `CARAT_NO_AUTO_DOWNLOAD=1` is set) pulls and unpacks `DomainNet`, `MSCOCO-5K`, `SOP`, and all four frozen vision/multimodal backbones from official Hugging Face Hub repositories (`BEIR` text corpora and `sentence-transformers` encoders download automatically on first run as well); pre-archived `outputs/*.json` record in `provenance.git_commit` the internal snapshot commit prior to single-root public packaging.
> - **Cold GPU `IVF-OPQ` Clustering Variance:** Training a fresh `OPQ + IVF-PQ` index from scratch on GPU without cached `.faiss` files introduces standard `±0.2–0.8 pp` Lloyd k-means atomic-reduction variance (`±1.0–1.5 pp` on tiny corpora such as `NFCorpus` with $N=3,633, N_{\mathrm{cal}}=505$) while preserving method rankings; for narrow-margin pairs (`< 0.5 pp`, e.g., concentric `BGE-small → BGE-large` on FiQA), compare methods on the same saved `.faiss` snapshot or via multi-seed paired $t$-tests as in Table 5.

Run the complete paper pipeline via `./reproduce_all.sh --full`, or execute individual stages step-by-step:

```bash
python -u scripts/download_vision_assets.py
python -u benchmarks/extract_vision_features.py
python -u benchmarks/run_vision_and_crossmodal.py
python -u benchmarks/run_1m_dual_track.py
python -u benchmarks/run_beir_rag_and_hybrid.py
python -u scripts/verify_theorems.py
python -u benchmarks/run_10m_production_and_stats.py
python -u benchmarks/run_nq1m_fp16_ood_plateaus.py
python -u scripts/export_hf_operators.py
python -u scripts/export_hf_eval_bundles.py
python -u scripts/generate_paper_assets.py
python -I scripts/audit_paper_numbers.py --strict  # Add --require-paper --require-latex-logs --paper-dir ./paper when auditing compiled LaTeX sources
```

## 5. Extending CARAT-PQ for Further Research

- **Custom Transport Operators:** Subclass `carat_pq.CARATPQTransport` (see [`examples/03_custom_research_extension.py`](../examples/03_custom_research_extension.py)) to plug in custom Stage-1 polar/optimal-transport alignment matrices or Stage-2 graph-Laplacian filters while retaining the L2-resident C++17 `OpenMP/F16C` and PyTorch CUDA `CSR` single-table search engines.
- **Adding New Baselines or Quantizers:** Use `carat_pq.load_faiss_ivfpq_snapshot` (which enforces trained `faiss.METRIC_L2` Euclidean metric, orthonormal `OPQ` pre-rotation, residual encoding, and 8-bit sub-quantizer preconditions), `snap.decode_by_ids(cal_ids)` / `carat-pq calibrate --cal-ids` for `z0_cal`-free compressed-code calibration (`lambda_pq=0`), or `carat_pq.CARATPQTransport.from_safetensors(path, snapshot=None)` followed by `bind_snapshot(snap)` to inspect manifold operators and benchmark directly against `carat_pq.baselines`.
