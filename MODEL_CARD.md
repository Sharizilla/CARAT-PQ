# CARAT-PQ Calibrated Operator Checkpoints & Evaluation Bundles (`safetensors` + `faiss`)

This document describes the **23 pre-calibrated CARAT-PQ** (`carat_pq_v1`, `427.80 MiB` total) `.safetensors` codebook-adjoint transport operators, **12 deduplicated frozen legacy `.faiss` compressed indices** (`eval_indices/*.faiss`, `814.30 MiB`), and **24 zero-pickle (`allow_pickle=False`) compressed CSR/label query bundles** (`eval_queries/*.npz`, `160.59 MiB`) hosted on Hugging Face ([`Sanicee/CARAT-PQ`](https://huggingface.co/Sanicee/CARAT-PQ)), paired with the official source repository ([`Sharizilla/CARAT-PQ`](https://github.com/Sharizilla/CARAT-PQ), Zenodo Software `v1.0.2` DOI: [`10.5281/zenodo.25273229`](https://doi.org/10.5281/zenodo.25273229), Concept DOI: [`10.5281/zenodo.25265411`](https://doi.org/10.5281/zenodo.25265411)) and preprint archive ([`10.5281/zenodo.25265417`](https://doi.org/10.5281/zenodo.25265417)).

## Format & Security Invariants

- **Zero Pickle Execution:** Every operator is stored strictly in Hugging Face `.safetensors` format (`W_glob`, `b_glob`, `mean_0`, `mean_1`, `W_glob_rot`, `h_cells`, `nu_native`, `mu_legacy`, `pq_codebooks`, and 16-bit IEEE-754 `FP16` static norm lookup table `S_lut`) with embedded JSON configuration (`config_json`) and calibration statistics (`fit_stats_json`) in the `.safetensors` metadata header (indexed by `MANIFEST.json`'s `exported_operator_config`). All 24 evaluation query bundles in `eval_queries/*.npz` serialize plain numeric `float32` / `int32` CSR or class-label arrays and are loaded strictly with `np.load(..., allow_pickle=False)`.
- **Deserialization Manifold Verification & Exact `FP32` Norm-Table Recomputation:** `CARATPQTransport.from_safetensors(path, snapshot=None)` and `CARATPQTransport.from_hub(suite_id, snapshot=None)` support both snapshot-free manifold inspection (verifying cryptographic SHA-256 against `MANIFEST.json`, format version, `(d0, d1, Kc, M_pq, B_pq, d_sub)` geometry, `d1 >= d0`, `torch.isfinite` across all tensors, positive singular spectrum of `W_glob`, unit $\ell_2$-norm on lifted routing centroids $\nu_c^{(1)} \in \mathbb{S}^{d_1-1}$, `FP16` `S_lut <= 65,504` range, and `W_glob_rot` OPQ isometry) and direct snapshot binding via `snapshot`, `bind_snapshot(snap)`, or zero-dataset kernel profiling via `bind_synthetic_codes()`. Passing `override_norm_lut_dtype="fp32"` (default in `carat-pq hub-eval`) recomputes the exact closed-form `FP32` static norm table `S_lut` in `< 10 ms` from the serialized `FP32` `(W_glob_rot, h_cells, pq_codebooks)` tensors so every paper table score reproduces to `0.00 pp`.

## One-Command Pulling, Verification & Exact Paper Table Reproduction (CLI & Python SDK)

```bash
# 1. List all 23 operators on Hugging Face Hub (`Sanicee/CARAT-PQ`) and verify/benchmark any suite in ~5 seconds:
carat-pq hub-list
carat-pq hub-inspect beir_scifact_minilm_l6_384_to_e5_large_1024 --bench-kernel
carat-pq hub-inspect prod10m_clip_b16_to_siglip2_b16 --bench-kernel

# 2. Reproduce exact 0.00-pp paper table metrics (Tables 2, 3, 4 & 6) directly from hosted frozen .faiss indices + zero-pickle queries:
carat-pq hub-eval beir_scifact_minilm_l6_384_to_e5_large_1024
carat-pq hub-eval nq1m_minilm_l6_384_to_e5_large_1024
carat-pq hub-eval prod10m_clip_b16_to_siglip2_b16
carat-pq hub-eval --all --skip-10m
```

```python
from carat_pq import CARATPQTransport, evaluate_hub_suite

op = CARATPQTransport.from_hub("nq1m_minilm_l6_384_to_e5_large_1024", snapshot=None)
op.bind_synthetic_codes(n_docs=65536, seed=42)
res = evaluate_hub_suite("beir_scifact_minilm_l6_384_to_e5_large_1024")
```

## Suite Coverage (23 Operators)

1. **Five `BEIR` Text LLM RAG Corpora (12 Operators, `384-D → 384-D / 768-D / 1024-D`):** `FiQA` (5 pairs including same-dimension `MiniLM-384 → BGE-small-384`, $N_{\mathrm{cal}}=5,000$), `SCIDOCS` (2 pairs, $N_{\mathrm{cal}}=5,000$), `NFCorpus` (2 pairs, $N_{\mathrm{cal}}=505$), `SciFact` (2 pairs, $N_{\mathrm{cal}}=3,000$), and `Quora-523k` (1 pair, $N_{\mathrm{cal}}=10,000$).
2. **Visual, Same-Dimension, Class-Disjoint Open-Set & Zero-Shot Cross-Modal T2I (8 Operators, `512-D / 768-D → 768-D`):** `DomainNet` (SigLIP 2, DINOv2, CLIP-L/14, plus same-dimension `CLIP-L/14 768-D → DINOv2 768-D`, $N_{\mathrm{cal}}=2,180$), `SOP 80k` (SigLIP 2, DINOv2, $N_{\mathrm{cal}}=10,000$), and `MSCOCO Zero-Shot T2I` (SigLIP 2, CLIP-L/14, $N_{\mathrm{cal}}=3,680$ images, zero captions).
3. **Million-Scale 100%-Real Wikipedia RAG (`BEIR NQ-1M`, 2 Operators, `384-D → 1024-D`, `K_c=1024, M=48`, $N_{\mathrm{cal}}=10,000$):** `MiniLM-L6 → E5-large-v2` and `MiniLM-L6 → BGE-large-v1.5` (`33.50 MiB` active resident state in `FP16`, `36.89 MiB` `.safetensors` archive; alongside the `45.78 MiB` `uint8` PQ codes, both FAISS `IndexIVFPQ` and CARAT-PQ share the identical $N \times 8\text{ B} = 7.63\text{ MiB}$ `int64` document-ID array).
4. **Ten-Million-Scale (`10M`) Production `IVF4096-OPQ64` Index (1 Operator, `512-D → 768-D`, `K_c=4096, M=64`, $N _ {\mathrm{cal}}=7,680$):** `CLIP-B/16 → SigLIP 2-B` (`153.50 MiB` active online resident state in `FP16` [ $d_1 d_0 + 2 K_c d_1$ `FP32` floats = `25.50 MiB` plus $K_c M B _ {\mathrm{pq}}$ `FP16` entries = `128.00 MiB` ], `163.51 MiB` `.safetensors` file on disk where the `+10.01 MiB` delta comprises offline manifold-isometry & legacy-routing audit tensors: `W_glob` `1.50 MiB`, `mu_legacy` `8.00 MiB`, `pq_codebooks` `0.50 MiB`, plus `mean_0`, `mean_1`, `b_glob` `0.0078 MiB` and JSON header; alongside the `610.35 MiB` `uint8` PQ codes, both FAISS and CARAT-PQ hold the shared $N \times 8\text{ B} = 76.29\text{ MiB}$ `int64` document-ID array).

## Timing & Memory Accounting Notes

- **Online Resident State vs. Serialized `.safetensors` Archive:** Online C++17 `search_cpu()` touches only `(W_glob_rot, h_cells, nu_native, S_lut)` (plus the existing index's `pq_codebooks`), matching Proposition 1(a)'s exact $d_1 d_0 + 2 K_c d_1 + K_c M B_{\mathrm{pq}}$ scalar count (`metadata_mb_active` in `fit_stats`, denominated in binary `MiB = 2^20 B`). Each `.safetensors` file additionally stores `(W_glob, b_glob, mean_0, mean_1, mu_legacy, pq_codebooks)` to enable standalone snapshot-free manifold auditing (`from_safetensors(path, snapshot=None)`) and optional legacy-routing ablation.
- **Cold-Session Benchmark vs. Warm-Session Export `fit_seconds`:** Benchmark tables report end-to-end first-call calibration timing (e.g., `1.70 s` for `NQ-1M BGE-large` including first-call LAPACK/OpenMP and CUDA workspace initialization, vs. `0.49 s` for the subsequent `E5-large` solver call), whereas `MANIFEST.json` records warm-session batch export timings (`0.52 s` / `0.62 s` on `NQ-1M`) within a single persistent export process.
