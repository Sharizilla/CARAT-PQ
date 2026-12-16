# CARAT-PQ: Formal Mathematical Theory, Tight Bounds, and Complete Proofs

> **Manuscript Alignment (`IEEE TKDE` Compsoc Target)**: All definitions, operators, numerical guards, and constants in this document correspond 1:1 to `carat_pq/carat_transport.py` (`CARATPQConfig`, `CARATPQTransport`, `compute_spearman_gumbel_fusion_weights`, `fuse_hybrid_shard_scores`), and every theorem and inequality is numerically witnessed with **zero violations** by `scripts/verify_theorems.py` (`outputs/theorem_verification.json`).

---

## 1. Problem Formulation and Bilinear `IVF-PQ / OPQ` Structure

Let a legacy production vector database store $N$ items ($N \in [10^3, 10^7]$) encoded by a frozen legacy encoder $\phi _ 0: \mathcal{X} \to \mathbb{S}^{d _ 0-1}$ into a compressed **Inverted File with Optimized Product Quantization (`IVF-OPQ` / `IVF-PQ`)** index $\mathcal{I} _ 0$, after which raw media and uncompressed `FP32` gallery vectors are permanently discarded:

1. **Orthonormal Pre-Rotation**: $R _ {\mathrm{opq}} \in O(d _ 0)$ ($R _ {\mathrm{opq}}^\top R _ {\mathrm{opq}} = I _ {d _ 0}$, zero shift bias; standard `IVF-PQ` corresponds to $R _ {\mathrm{opq}} = I _ {d _ 0}$).
2. **Coarse Voronoi Partition**: $K _ c$ rotated coarse centroids $\lbrace \tilde{\mu} _ c \rbrace _ {c=1}^{K _ c} \subset \mathbb{R}^{d _ 0}$ with original-domain counterparts $\mu _ c = R _ {\mathrm{opq}}^\top \tilde{\mu} _ c$ (`orig_centroids = rot_centroids @ R_opq` in row-major convention).
3. **Orthogonal Subspace Residual Codebooks**: $d _ 0$ is partitioned into $M$ disjoint subspaces of dimension $d _ {\mathrm{sub}} = d _ 0 / M$ with canonical projection matrices $P _ m \in \mathbb{R}^{d _ {\mathrm{sub}} \times d _ 0}$ ($\sum _ {m=1}^M P _ m^\top P _ m = I _ {d _ 0}$, $P _ m P _ {m'}^\top = \delta _ {m,m'} I _ {d _ {\mathrm{sub}}}$), each equipped with $B _ {\mathrm{pq}} = 2^8 = 256$ residual codewords $\lbrace e _ {m,b} \rbrace _ {b=0}^{B _ {\mathrm{pq}}-1} \subset \mathbb{R}^{d _ {\mathrm{sub}}}$.
4. **Compressed Storage**: Item $i \in \lbrace 1,\dots,N \rbrace$ stores only $(c _ i, b _ {i,1},\dots,b _ {i,M}) \in \lbrace 1,\dots,K _ c \rbrace \times \lbrace 0,\dots,255 \rbrace^M$ ($M$ bytes of `uint8` payload), defining the implicit legacy residual reconstruction:

   ```math
   \hat{g}_i^{(0)} = \mu_{c_i} + R_{\mathrm{opq}}^\top \delta_{\mathrm{rot}, i}, \qquad \delta_{\mathrm{rot}, i} = \sum_{m=1}^M P_m^\top e_{m, b_{i,m}} \in \mathbb{R}^{d_0}. \tag{1}
   ```

Upon upgrading to a heterogeneous foundation encoder $\phi _ 1: \mathcal{X} \to \mathbb{S}^{d _ 1-1}$ of equal or higher dimension ($d _ 1 \ge d _ 0$; dimensionality-reducing migrations $d _ 1 < d _ 0$ break Stiefel column orthonormality $U _ 0^\top U _ 0 = I _ {d _ 0}$ and are explicitly rejected by `CARATPQTransport.fit()`), an unlabeled calibration set $\mathcal{D} _ {\mathrm{cal}} = \lbrace (\hat{z} _ j^{(0)}, z _ j^{(1)}) \rbrace _ {j=1}^{N _ {\mathrm{cal}}}$ ($N _ {\mathrm{cal}} \ll N$, $0$ labels, $0$ query prompts) is available (where $\hat{z} _ j^{(0)} = \mathcal{Q} _ 0(z _ j^{(0)})$ denotes the quantized legacy reconstruction; when $\mathcal{D} _ {\mathrm{cal}} \subset \mathcal{I} _ 0$ is drawn from already indexed record IDs and $\lambda _ {\mathrm{pq}} = 0$, `(cell_cal, z0_hat_cal)` are decoded directly from the stored compressed codes via `snapshot.decode_by_ids(cal_ids)` / `fit_from_codes` without retaining raw $z _ j^{(0)}$ or $\phi _ 0$). The goal is to rank all $N$ items for incoming native queries $q^{(1)} \in \mathbb{S}^{d _ 1-1}$ and support native $\mathbb{R}^{d _ 1}$ ingestion of new items with **`0` bytes written** to $\lbrace (c _ i, b _ {i,1..M}) \rbrace _ {i=1}^N$.

---

## 2. Theorem 1: Structural Bottlenecks of Query-to-Legacy Maps vs. Codebook-Adjoint Lifting

### Theorem 1 (Tri-Fold Bottlenecks of Query-Side Projection & Exact $O(1)$-Table Adjoint Lifting)
Let target gallery embeddings have mean $\mu _ 1^{\mathrm{doc}} = \mathbb{E}[z^{(1)}]$ and centered covariance $\Sigma _ {11} = \operatorname{Cov}(z^{(1)})$ with ordered eigenvalues $\lambda _ 1(\Sigma _ {11}) \ge \dots \ge \lambda _ {d _ 1}(\Sigma _ {11}) \ge 0$, and let online queries follow $q^{(1)} = \mu _ 1^{\mathrm{qry}} + \xi _ q$ ($\mathbb{E}[\xi _ q]=0$, $\operatorname{Cov}(\xi _ q) = \Sigma _ {qq}$) with modality/instruction cone gap $\Delta _ {\mathrm{gap}} = \mu _ 1^{\mathrm{qry}} - \mu _ 1^{\mathrm{doc}}$. Then:

1. **(a) Cross-Dimensional Nullspace Tail-Spectrum Loss ($d _ 1 > d _ 0$)**: Whenever $d _ 1 > d _ 0$ and $\operatorname{rank}(\Sigma _ {11}) > d _ 0$, every rank $\le d _ 0$ linear projection $A \in \mathbb{R}^{d _ 0 \times d _ 1}$ possesses a nontrivial nullspace $\dim\ker(A) \ge d _ 1 - d _ 0 > 0$, incurring an irreducible energy floor across all $(A, P) \in \mathbb{R}^{d _ 0 \times d _ 1} \times \mathbb{R}^{d _ 1 \times d _ 0}$:

   ```math
   \inf_{A \in \mathbb{R}^{d_0 \times d_1},\; P \in \mathbb{R}^{d_1 \times d_0}} \mathbb{E}\!\left[\|(z^{(1)} - \mu_1^{\mathrm{doc}}) - P A (z^{(1)} - \mu_1^{\mathrm{doc}})\|_2^2\right] = \sum_{k=d_0+1}^{d_1} \lambda_k(\Sigma_{11}) > 0, \tag{2}
   ```

   which is attained when $P = Q _ {1:d _ 0}$ and $A = Q _ {1:d _ 0}^\top$ for the top $d _ 0$ eigenvectors $Q _ {1:d _ 0} \in \mathrm{St}(d _ 0, d _ 1)$ of $\Sigma _ {11}$. Consequently, projecting newly ingested $\mathbb{R}^{d _ 1}$ documents through $A$ into $\mathcal{I} _ 0$ permanently discards tail-eigenspace variance.
2. **(b) Asymmetric Modality & Instruction-Prefix Cone-Gap Drift**: Let an affine query-to-legacy adapter $f _ {\mathrm{qry}}(q^{(1)}) = A(q^{(1)} - \mu _ 1^{\mathrm{doc}}) + \mu _ 0^{\mathrm{doc}}$ be calibrated strictly on unlabeled gallery pairs $(\hat{z}^{(0)}, z^{(1)}) \sim \mathcal{P} _ {\mathrm{doc}}$ where legacy queries have mean $\mu _ 0^{\mathrm{qry}} = \mu _ 0^{\mathrm{doc}} + \Delta _ 0$. Then $f _ {\mathrm{qry}}(q^{(1)})$ incurs a systematic cone-drift vector

   ```math
   \delta_{\mathrm{drift}} = A \Delta_{\mathrm{gap}} - \Delta_0 \in \mathbb{R}^{d_0}, \tag{3}
   ```

   reducing the unnormalized second-moment query variation fraction $\frac{\operatorname{Tr}(A\Sigma _ {qq}A^\top)}{\mathbb{E}[\Vert f _ {\mathrm{qry}}(q^{(1)})\Vert _ 2^2]}$ (whenever $\operatorname{Tr}(A\Sigma _ {qq}A^\top) > 0$) to $\left(1 + \frac{\Vert \mu _ 0^{\mathrm{qry}} + \delta _ {\mathrm{drift}}\Vert _ 2^2}{\operatorname{Tr}(A \Sigma _ {qq} A^\top)}\right)^{-1}$ (and pushing nonlinear gallery-calibrated `Q2L` residual networks out of distribution whenever $q^{(1)}$ occupies a disjoint modality or prefix cone). Conversely, Stage-1 global codebook-adjoint lifting $\hat{g} _ {\mathrm{glob}}^{(0\to 1)} = \mu _ 1^{\mathrm{doc}} + W _ {\mathrm{glob}}(\hat{g}^{(0)} - \mathbb{E}[\hat{g}^{(0)}])$ satisfies $\mathbb{E}[\hat{g} _ {\mathrm{glob}}^{(0\to 1)}] = \mu _ 1^{\mathrm{doc}}$, evaluating $\langle \mu _ 1^{\mathrm{doc}} + \Delta _ {\mathrm{gap}} + \xi _ q, \hat{g}^{(0\to 1)}\rangle$ natively in $\mathbb{R}^{d _ 1}$ (empirically yielding an out-of-sample Stage-1+2 lifted gallery mean drift of $0.0236$ with cone cosine $0.9994$ on the unseen $23{,}100$-image MSCOCO T2I gallery, versus $\Vert \delta _ {\mathrm{drift}}\Vert _ 2 = 1.094$ under quantized $\hat{z}^{(0)}$ calibration [ $1.180$ under raw $z^{(0)}$ ] for `Q2L`).
3. **(c) Observed-Cell Manifold Span & Exact $O(1)$ Single-Table Residual `ADC` ($d _ 1 \ge d _ 0$)**: Under Voronoi cell-center manifold lifting $\hat{g} _ i^{(0\to 1)} = h _ {c _ i} + W _ {\mathrm{glob}} R _ {\mathrm{opq}}^\top \delta _ {\mathrm{rot}, i}$ with $h _ c = W _ {\mathrm{glob}}\mu _ c + b _ {\mathrm{glob}} + \Delta b _ c \in \mathbb{R}^{d _ 1}$ and $\Delta B = H _ {\mathrm{bias}}^{-1} R _ {\mathrm{sum}}$, let $K _ {\mathrm{obs}} = |\lbrace c \in \lbrace 1,\dots,K _ c \rbrace : n _ c > 0 \rbrace| \le \min(K _ c, N _ {\mathrm{cal}})$ denote the number of non-empty Voronoi cells observed in $\mathcal{D} _ {\mathrm{cal}}$. Then the centered lifted database subspace is contained in $\operatorname{span}\lbrace h _ c - \bar{h} \rbrace _ {c=1}^{K _ c} + \operatorname{Im}(W _ {\mathrm{glob}})$ with dimension bounded above by $\min(\max(0, K _ {\mathrm{obs}} - 1) + d _ 0, d _ 1)$ (attaining full $\mathbb{R}^{d _ 1}$ span generically whenever $\operatorname{rank}(W _ {\mathrm{glob}}) = d _ 0$ and $K _ {\mathrm{obs}} - 1 \ge d _ 1 - d _ 0$), while its exact inner product with any native query $q^{(1)} \in \mathbb{S}^{d _ 1-1}$ admits the **single-table bilinear decomposition**:

   ```math
   \mathrm{Num}_i \triangleq \langle q^{(1)}, \hat{g}_i^{(0\to 1)} \rangle = \langle q^{(1)}, h_{c_i} \rangle + \sum_{m=1}^M \mathrm{LUT}_q^{\mathrm{res}}[m, b_{i,m}], \qquad \mathrm{LUT}_q^{\mathrm{res}}[m, b] = \left\langle P_m (R_{\mathrm{opq}} W_{\mathrm{glob}}^\top q^{(1)}), \; e_{m,b} \right\rangle, \tag{4}
   ```

   requiring **exactly one** $M \times B _ {\mathrm{pq}}$ lookup table per query, independent of `nprobe` ($O(1)$ table complexity).

#### Proof of Theorem 1
- **Part (a)**: Write $\Sigma _ {11} = Q \Lambda Q^\top$ with $Q \in O(d _ 1)$ and $\Lambda = \operatorname{diag}(\lambda _ 1,\dots,\lambda _ {d _ 1})$. For any $A \in \mathbb{R}^{d _ 0 \times d _ 1}$ and $P \in \mathbb{R}^{d _ 1 \times d _ 0}$, $M = PA \in \mathbb{R}^{d _ 1 \times d _ 1}$ has $k _ M \triangleq \operatorname{rank}(M) \le d _ 0$. Letting $\Pi _ M$ denote the orthogonal projector onto $\operatorname{Im}(M)$ ($\operatorname{rank}(\Pi _ M) = k _ M \le d _ 0$), pointwise orthogonal projection minimizes Euclidean residual norm: $\Vert \tilde{z} _ 1 - M\tilde{z} _ 1\Vert _ 2^2 \ge \Vert (I _ {d _ 1} - \Pi _ M)\tilde{z} _ 1\Vert _ 2^2$. Taking expectation and applying Ky Fan's extremal trace theorem yields $\mathbb{E}[\Vert \tilde{z} _ 1 - PA\tilde{z} _ 1\Vert _ 2^2] \ge \operatorname{Tr}(\Sigma _ {11}) - \operatorname{Tr}(\Pi _ M\Sigma _ {11}) \ge \sum _ {k=1}^{d _ 1}\lambda _ k - \sum _ {k=1}^{k _ M}\lambda _ k \ge \sum _ {k=d _ 0+1}^{d _ 1}\lambda _ k(\Sigma _ {11})$. Conversely, choosing $P = Q _ {1:d _ 0}$ and $A = Q _ {1:d _ 0}^\top$ gives $PA = Q _ {1:d _ 0}Q _ {1:d _ 0}^\top$ and $\mathbb{E}[\Vert (I _ {d _ 1} - Q _ {1:d _ 0}Q _ {1:d _ 0}^\top)\tilde{z} _ 1\Vert _ 2^2] = \sum _ {k=d _ 0+1}^{d _ 1}\lambda _ k(\Sigma _ {11})$, proving exact attainment of the infimum in (2); strict positivity follows from $\operatorname{rank}(\Sigma _ {11}) > d _ 0 \implies \lambda _ {d _ 0+1}(\Sigma _ {11}) > 0$.
- **Part (b)**: Substituting $q^{(1)} = \mu _ 1^{\mathrm{doc}} + \Delta _ {\mathrm{gap}} + \xi _ q$ into $f _ {\mathrm{qry}}$ gives $f _ {\mathrm{qry}}(q^{(1)}) = \mu _ 0^{\mathrm{doc}} + A\Delta _ {\mathrm{gap}} + A\xi _ q = \mu _ 0^{\mathrm{qry}} + (A\Delta _ {\mathrm{gap}} - \Delta _ 0) + A\xi _ q = \mu _ 0^{\mathrm{qry}} + \delta _ {\mathrm{drift}} + A\xi _ q$. Since $\mathbb{E}[\xi _ q]=0$, $\mathbb{E}[\Vert f _ {\mathrm{qry}}(q^{(1)})\Vert _ 2^2] = \Vert \mu _ 0^{\mathrm{qry}} + \delta _ {\mathrm{drift}}\Vert _ 2^2 + \operatorname{Tr}(A\Sigma _ {qq}A^\top)$, yielding the exact unnormalized second-moment signal fraction $(1 + \Vert \mu _ 0^{\mathrm{qry}} + \delta _ {\mathrm{drift}}\Vert _ 2^2 / \operatorname{Tr}(A\Sigma _ {qq}A^\top))^{-1}$. Under Stage-1 codebook-adjoint lifting, $b _ {\mathrm{glob}} = \mu _ 1^{\mathrm{doc}} - W _ {\mathrm{glob}}\mathbb{E}[\hat{g}^{(0)}]$ ensures $\mathbb{E}[\hat{g} _ {\mathrm{glob}}^{(0\to 1)}] = \mu _ 1^{\mathrm{doc}}$.
- **Part (c)**: For every empty Voronoi cell ($n _ c = 0$), $R _ {\mathrm{sum}}[c] = \mathbf{0}$, while across all observed cells $\sum _ {c: n _ c > 0} R _ {\mathrm{sum}}[c] = \sum _ {j=1}^{N _ {\mathrm{cal}}}(z _ j^{(1)} - W _ {\mathrm{glob}}\hat{z} _ j^{(0)} - b _ {\mathrm{glob}}) = \mathbf{0}$ by definition of $b _ {\mathrm{glob}} = \bar{z} _ 1 - W _ {\mathrm{glob}}\bar{z} _ {\hat{0}}$. Hence $\operatorname{rank}(R _ {\mathrm{sum}}) \le \max(0, K _ {\mathrm{obs}} - 1)$. Since $H _ {\mathrm{bias}}$ is nonsingular (Theorem 3), $\operatorname{rank}(\Delta B) = \operatorname{rank}(H _ {\mathrm{bias}}^{-1} R _ {\mathrm{sum}}) = \operatorname{rank}(R _ {\mathrm{sum}}) \le \max(0, K _ {\mathrm{obs}} - 1)$. Noting $h _ c - \bar{h} = W _ {\mathrm{glob}}(\mu _ c - \bar{\mu}) + (\Delta b _ c - \overline{\Delta b})$ with $W _ {\mathrm{glob}}(\mu _ c - \bar{\mu}) \in \operatorname{Im}(W _ {\mathrm{glob}})$, every centered lifted item $\hat{g} _ i^{(0\to 1)} - \bar{g}$ lies in $\operatorname{Im}(\Delta B^\top _ {\mathrm{centered}}) + \operatorname{Im}(W _ {\mathrm{glob}})$, whose dimension is at most $\min(\max(0, K _ {\mathrm{obs}} - 1) + d _ 0, d _ 1)$ (witnessed on DomainNet $K _ c=128, K _ {\mathrm{obs}}=127, d _ 0=512 \implies \operatorname{rank}=638 = 512 + 127 - 1$, and on sparse $K _ c=256, N _ {\mathrm{cal}}=90, K _ {\mathrm{obs}}=58 \implies \operatorname{rank}(\Delta B)=57$). Substituting (1) into $\langle q^{(1)}, \hat{g} _ i^{(0\to 1)} \rangle$ gives $\langle q^{(1)}, h _ {c _ i} \rangle + \sum _ {m=1}^M \langle P _ m R _ {\mathrm{opq}} W _ {\mathrm{glob}}^\top q^{(1)}, e _ {m, b _ {i,m}} \rangle$, where $u _ q = R _ {\mathrm{opq}} W _ {\mathrm{glob}}^\top q^{(1)} \in \mathbb{R}^{d _ 0}$ is independent of $c _ i$. $\blacksquare$

---

## 3. Stage 1 Cone-Isometry Ansatz & Theorem 2: Spherical Bayes Optimality and Static Norm-Table Bounds

### Closed-Form Stage-1 Operator & Cone-Isometry Interpolation Ansatz
Let $\Sigma _ {\mathrm{eff}} = \hat{\Sigma} _ {\hat{0}\hat{0}} + \lambda _ {\mathrm{pq}}\hat{\Sigma} _ {\mathrm{pq}}$ ($\lambda _ {\mathrm{pq}} \ge 0$), $\alpha \in [10^{-4}, 1]$, $\sigma _ {\mathrm{iso}}^2 = \max(\operatorname{Tr}(\Sigma _ {\mathrm{eff}})/d _ 0, 10^{-8})$, and $G _ {00} = (1-\alpha)\Sigma _ {\mathrm{eff}} + \alpha \sigma _ {\mathrm{iso}}^2 I _ {d _ 0}$. The thin `FP64` SVD $W _ {\mathrm{raw}} = C _ {10} G _ {00}^{-1} = \tilde{U}\operatorname{diag}(\sigma _ 1,\dots,\sigma _ {d _ 0})\tilde{V}^\top$ ($d _ 1 \ge d _ 0$) yields the rectangular Stiefel polar factor $U _ 0 = \tilde{U}\tilde{V}^\top \in \mathrm{St}(d _ 0, d _ 1)$ ($U _ 0^\top U _ 0 = I _ {d _ 0}$, unique when $\operatorname{rank}(C _ {10}) = d _ 0$) and the unique active partial polar factor $U _ + = \sum _ {k \in \mathcal{K} _ +} \tilde{u} _ k \tilde{v} _ k^\top$ on $\mathcal{K} _ + = \lbrace k \in \lbrace 1,\dots,d _ 0 \rbrace : \sigma _ k > 10^{-12} \rbrace$ ($U _ + \equiv U _ 0$ whenever $|\mathcal{K} _ +| = d _ 0$). To interpolate smoothly without tunable thresholds or SVD nullspace gauge sensitivity when $N _ {\mathrm{cal}} \le d _ 0$ between centered Bayes-MMSE shrinkage ($r _ {\mathrm{cone}} = 0$) and same-family concentric cone energy preservation ($r _ {\mathrm{cone}} \to 1$), define the bounded ansatz:

```math
f_{\mathrm{null}} = \max\!\left(0, 1 - \frac{d_0}{d_1}\right), \qquad E_{\mathrm{cone}} = \langle \bar{z}_1, U_+\bar{z}_{\hat{0}}\rangle_+^2, \qquad E_{\mathrm{cov}} = \operatorname{Tr}(U_+^\top C_{10})_+^2, \qquad r_{\mathrm{cone}} = \begin{cases}\dfrac{E_{\mathrm{cone}}}{E_{\mathrm{cone}} + E_{\mathrm{cov}}}, & E_{\mathrm{cone}} + E_{\mathrm{cov}} > 0,\\[4pt] 0, & \text{otherwise},\end{cases}
```

with $\omega _ {\mathrm{iso}} = f _ {\mathrm{null}} r _ {\mathrm{cone}} \in [0, 1)$ and $\gamma _ {\mathrm{eff}}^\star = (1 - \omega _ {\mathrm{iso}})\gamma _ 0 \in [0, 1]$. For $\gamma _ {\mathrm{eff}}^\star = 0$, $W _ {\mathrm{shape}} = U _ 0$; for $\gamma _ {\mathrm{eff}}^\star > 0$, letting $\sigma _ {\mathrm{med}} = \operatorname{median} _ {k \in \mathcal{K} _ +} \sigma _ k$ ($1$ if $\mathcal{K} _ + = \emptyset$), define the spectrally tempered weights

```math
s_k^{\mathrm{rel}} = \begin{cases}\operatorname{clip}(\sigma_k / \sigma_{\mathrm{med}}, \kappa_{\max}^{-1}, \kappa_{\max})^{\gamma_{\mathrm{eff}}^\star}, & k \in \mathcal{K}_+,\\ 0, & k \notin \mathcal{K}_+,\end{cases} \qquad W_{\mathrm{shape}} = \tilde{U}\operatorname{diag}(s_1^{\mathrm{rel}},\dots,s_{d_0}^{\mathrm{rel}})\tilde{V}^\top,
```

so zero singular values when $N _ {\mathrm{cal}} \le d _ 0$ are never lifted into arbitrary nullspace basis directions (whereas at the explicit Stiefel setting $\gamma _ {\mathrm{eff}}^\star = 0$, $W _ {\mathrm{shape}} = U _ 0 \in \mathrm{St}(d _ 0, d _ 1)$ intentionally retains full orthonormal columns so Theorem 2(b)(i) cross-subspace exactness $\mathcal{E} _ {\mathrm{cross}} \equiv 0$ holds universally; under full active rank $|\mathcal{K} _ +| = d _ 0$, the two branches meet continuously as $\gamma _ {\mathrm{eff}}^\star \to 0^+$). Finally, with $\eta _ {\mathrm{MMSE}}^\star$ from (6) (denominator floored at $10^{-12}$ and $\eta _ {\mathrm{MMSE}}^\star$ floored numerically at $10^{-6}$ when $\operatorname{Tr}(W _ {\mathrm{shape}}^\top C _ {10}) \le 0$), the globally continuous scale across $\omega _ {\mathrm{iso}} \in [0, 1)$ is:

```math
\eta_{\mathrm{eff}}^\star = \min\!\left(\max(1, \eta_{\mathrm{MMSE}}^\star), \; \eta_{\mathrm{MMSE}}^\star \!\left(\frac{d_1}{d_0}\right)^{\!\omega_{\mathrm{iso}}}\right), \qquad W_{\mathrm{glob}} = \eta_{\mathrm{eff}}^\star W_{\mathrm{shape}}, \qquad b_{\mathrm{glob}} = \bar{z}_1 - W_{\mathrm{glob}}\bar{z}_{\hat{0}},
```

which reduces continuously to $\eta _ {\mathrm{eff}}^\star \equiv \eta _ {\mathrm{MMSE}}^\star$ at $\omega _ {\mathrm{iso}} = 0$ whether $\eta _ {\mathrm{MMSE}}^\star \le 1$ or $\eta _ {\mathrm{MMSE}}^\star > 1$.

### Theorem 2 (Spherical Bayes Cosine Optimality, Static Norm Table Tightness, and IEEE-754 `FP16` Bound)
Let $d _ 1 \ge d _ 0$ and $\kappa _ {\max} \ge 1$.
1. **(a) Spherical Bayes-Cosine Optimality & Trace Scale $\eta _ {\mathrm{MMSE}}^\star$**: For any quantized observation $\hat{g} _ 0 \in \mathbb{R}^{d _ 0}$ with conditional target law $\mathcal{P}(z _ 1 \mid \hat{g} _ 0)$ on $\mathbb{S}^{d _ 1-1}$ and $m _ 1(\hat{g} _ 0) = \mathbb{E}[z _ 1 \mid \hat{g} _ 0] \neq \mathbf{0}$, $\mathbb{E} _ {z _ 1 \mid \hat{g} _ 0}[\langle \psi(\hat{g} _ 0), z _ 1 \rangle]$ is **uniquely maximized** over $\psi(\hat{g} _ 0) \in \mathbb{S}^{d _ 1-1}$ by:

   ```math
   \psi^\star(\hat{g}_0) = \frac{\mathbb{E}[z_1 \mid \hat{g}_0]}{\|\mathbb{E}[z_1 \mid \hat{g}_0]\|_2}. \tag{5}
   ```

   Along any nonzero operator direction $W _ {\mathrm{shape}}$ satisfying $W _ {\mathrm{shape}}\Sigma _ {\mathrm{eff}}^{1/2} \neq 0$, the PQ-noise-penalized centered quadratic trace risk $J(\eta) = \operatorname{Tr}(\hat{\Sigma} _ {11}) - 2\eta\operatorname{Tr}(W _ {\mathrm{shape}}^\top C _ {10}) + \eta^2\operatorname{Tr}(W _ {\mathrm{shape}}\Sigma _ {\mathrm{eff}}W _ {\mathrm{shape}}^\top)$ is uniquely minimized over $\eta \in \mathbb{R}$ at:

   ```math
   \eta_{\mathrm{MMSE}}^\star = \frac{\operatorname{Tr}(W_{\mathrm{shape}}^\top C_{10})}{\operatorname{Tr}\!\left(W_{\mathrm{shape}}(\hat{\Sigma}_{\hat{0}\hat{0}} + \lambda_{\mathrm{pq}}\hat{\Sigma}_{\mathrm{pq}})W_{\mathrm{shape}}^\top\right)}. \tag{6}
   ```

2. **(b) Exact Stiefel Vanishing, Block-Pinching Bound & IEEE-754 `FP16` Rounding Bound for $S _ c[m,b]$**: Define

   ```math
   S_c[m, b] = \frac{\|h_c\|_2^2}{M} + 2\langle \tilde{W}_{\mathrm{glob},m}^\top h_c, \; e_{m,b}\rangle + \|\tilde{W}_{\mathrm{glob},m} e_{m,b}\|_2^2, \qquad \widehat{N}_i^2 = \sum_{m=1}^M S_{c_i}[m, b_{i,m}], \tag{7}
   ```

   where $\tilde{W} _ {\mathrm{glob}} = W _ {\mathrm{glob}} R _ {\mathrm{opq}}^\top = [\tilde{W} _ {\mathrm{glob},1},\dots,\tilde{W} _ {\mathrm{glob},M}]$, and let $\mathcal{E} _ {\mathrm{cross}}(i) \triangleq \Vert \hat{g} _ i^{(0\to 1)}\Vert _ 2^2 - \widehat{N} _ i^2 = 2 \sum _ {1 \le m < m' \le M} e _ {m, b _ {i,m}}^\top (\tilde{W} _ {\mathrm{glob},m}^\top \tilde{W} _ {\mathrm{glob},m'}) e _ {m', b _ {i,m'}}$. Then:
   - **(i) Stiefel Exactness ($\gamma _ {\mathrm{eff}}^\star = 0$)**: Whenever $\gamma _ {\mathrm{eff}}^\star = 0$ and $d _ 1 \ge d _ 0$, $\tilde{W} _ {\mathrm{glob}}^\top \tilde{W} _ {\mathrm{glob}} = (\eta _ {\mathrm{eff}}^\star)^2 I _ {d _ 0}$, so $\mathcal{E} _ {\mathrm{cross}}(i) \equiv 0$ **identically for all** $i \in \lbrace 1,\dots,N \rbrace$.
   - **(ii) Block-Pinching Spectral-Spread Bound ($\gamma _ {\mathrm{eff}}^\star \in [0, 1]$, $d _ 1 \ge d _ 0$)**: Letting $s _ {\max} = \sigma _ 1(\tilde{W} _ {\mathrm{glob}})$ and $s _ {\min} = \sigma _ {d _ 0}(\tilde{W} _ {\mathrm{glob}})$, every item $i$ obeys $|\mathcal{E} _ {\mathrm{cross}}(i)| \le (s _ {\max}^2 - s _ {\min}^2)\Vert \delta _ {\mathrm{rot}, i}\Vert _ 2^2$; whenever $\mathcal{K} _ + = \lbrace 1,\dots,d _ 0 \rbrace$ (full column rank), $s _ {\max} \le \eta _ {\mathrm{eff}}^\star \kappa _ {\max}^{\gamma _ {\mathrm{eff}}^\star}$ and $s _ {\min} \ge \eta _ {\mathrm{eff}}^\star \kappa _ {\max}^{-\gamma _ {\mathrm{eff}}^\star}$, yielding

     ```math
     |\mathcal{E}_{\mathrm{cross}}(i)| \le (s_{\max}^2 - s_{\min}^2)\,\|\delta_{\mathrm{rot}, i}\|_2^2 \le (\eta_{\mathrm{eff}}^\star)^2\!\left(\kappa_{\max}^{2\gamma_{\mathrm{eff}}^\star} - \kappa_{\max}^{-2\gamma_{\mathrm{eff}}^\star}\right)\|\delta_{\mathrm{rot}, i}\|_2^2, \tag{8}
     ```

     with $\mathbb{E}[\mathcal{E} _ {\mathrm{cross}}(i)] = 0$ under mutually uncorrelated zero-mean OPQ subspace residuals.
   - **(iii) Hardware IEEE-754 `FP16` Quantization Bound**: When each non-overflowing table entry ($|S _ c[m,b]| \le 65{,}504$) is stored in IEEE-754 binary16 $S _ {c,\mathrm{fp16}}[m,b] = \operatorname{fl} _ {16}(S _ c[m,b])$ (unit roundoff $u _ {16} = 2^{-11} \approx 4.88\times 10^{-4}$) and accumulated in `FP32` via hardware `F16C`/CUDA instructions as $\widehat{N} _ {i,\mathrm{fp16}}^2 = \sum _ {m=1}^M S _ {c _ i,\mathrm{fp16}}[m, b _ {i,m}]$, the storage quantization discrepancy satisfies:

     ```math
     \left|\widehat{N}_{i,\mathrm{fp16}}^2 - \widehat{N}_i^2\right| \le 2^{-11} \sum_{m=1}^M \left|S_{c_i}[m, b_{i,m}]\right| \quad (\text{normalized entries}), \qquad \left|\widehat{N}_{i,\mathrm{fp16}}^2 - \widehat{N}_i^2\right| \le 2^{-11} \sum_{m=1}^M \left|S_{c_i}[m, b_{i,m}]\right| + M\cdot 2^{-25} \quad (\text{unconditional incl.\ subnormals}),
     ```

     holding even when negative linear cross-terms $2\langle \tilde{W} _ {\mathrm{glob},m}^\top h _ c, e _ {m,b}\rangle$ cause $S _ c[m,b]$ to cross zero (with $M\cdot 2^{-25} \approx 1.91\times 10^{-6}$ at $M=64$, and online `FP32` accumulation adding at most $\gamma _ {M-1}^{(32)} \approx (M-1)2^{-24} \ll 2^{-11}$).

#### Proof of Theorem 2
Parts (a) and (b)(i)–(ii) follow directly by Cauchy–Schwarz on $\mathbb{S}^{d _ 1-1}$, strict convexity of $J(\eta)$ ($\partial^2 J / \partial \eta^2 = 2\operatorname{Tr}(W _ {\mathrm{shape}}\Sigma _ {\mathrm{eff}}W _ {\mathrm{shape}}^\top) > 0$), $U _ 0^\top U _ 0 = I _ {d _ 0}$ for $d _ 1 \ge d _ 0$, and spectral contraction of block-diagonal pinching $\Vert G - \operatorname{blockdiag}(G)\Vert _ {\mathrm{op}} \le 2\Vert G - \frac{1}{2}(s _ {\max}^2 + s _ {\min}^2)I _ {d _ 0}\Vert _ {\mathrm{op}} = s _ {\max}^2 - s _ {\min}^2$. For Part (b)(iii), IEEE-754 round-to-nearest-even binary16 satisfies $|\operatorname{fl} _ {16}(x) - x| \le u _ {16}|x| = 2^{-11}|x|$ for all normalized binary16 numbers ($2^{-14} \le |x| \le 65504$; zero if $x=0$, and bounded by $2^{-25}$ for subnormals). Applying the triangle inequality across the $M$ summands gives $|\sum _ {m=1}^M (\operatorname{fl} _ {16}(S _ {c _ i}[m,b _ {i,m}]) - S _ {c _ i}[m,b _ {i,m}])| \le 2^{-11}\sum _ {m=1}^M |S _ {c _ i}[m,b _ {i,m}]| + M\cdot 2^{-25}$ (witnessed at max ratio $0.234 \le 1$, `outputs/theorem_verification.json`). Propagating through $g _ \varepsilon(u) = (\max(u, \varepsilon))^{-1/2}$ ($\varepsilon = 10^{-6}$), any unit query $q^{(1)} \in \mathbb{S}^{d _ 1-1}$ obeys $|\widehat{\cos} _ {i,\mathrm{fp16}} - \widehat{\cos} _ i| \le \frac{|\mathrm{Num} _ i|}{2\nu _ {\min}^3}|\widehat{N} _ {i,\mathrm{fp16}}^2 - \widehat{N} _ i^2|$ whenever $\widehat{N} _ i^2, \widehat{N} _ {i,\mathrm{fp16}}^2 \ge \nu _ {\min}^2 \ge \varepsilon$ (and is globally Lipschitz-bounded with slope $\frac{1}{2}\varepsilon^{-3/2}$ near $\varepsilon$). $\blacksquare$

---

## 4. Theorem 3: Voronoi Graph-Laplacian Resolvent Stability & Empty-Cell Interpolation

### Theorem 3 (Unconditional SPD Conditioning & Discrete Harmonic Contraction on Empty Voronoi Cells)
Let $K _ c \ge 2$, $1 \le k _ {\mathcal{G}} \le K _ c - 1$, $\rho _ b > 0$ (so $\rho _ {b,\mathrm{eff}} = \rho _ b / \max(1 - \omega _ {\mathrm{iso}}, 10^{-3}) > 0$), and $\lambda _ {\mathcal{G}} \ge 0$. Define the $k _ {\mathcal{G}}$-NN heat-kernel adjacency $\tilde{\Omega} _ {cc'} = \mathbb{I}[c' \in \mathcal{N} _ {k _ {\mathcal{G}}}(c)] \exp(\tau _ {\mathcal{G}}(\langle \hat{\mu} _ c, \hat{\mu} _ {c'}\rangle - 1))$ for $c' \neq c$ with $\tilde{\Omega} _ {cc} = 0$, $\Omega = \frac{1}{2}(\tilde{\Omega} + \tilde{\Omega}^\top)$ (hence every degree $d _ c = \sum _ {c'}\Omega _ {cc'} > 0$ strictly in real and `FP64` arithmetic whenever $\tau _ {\mathcal{G}}$ avoids underflow below `FP64` subnormal range), and $L _ {\mathcal{G}} = I _ {K _ c} - D _ \Omega^{-1/2}\Omega D _ \Omega^{-1/2}$. Let $\Delta B = H _ {\mathrm{bias}}^{-1} R _ {\mathrm{sum}}$ where $H _ {\mathrm{bias}} = \operatorname{diag}(n _ 1 + \rho _ {b,\mathrm{eff}}, \dots, n _ {K _ c} + \rho _ {b,\mathrm{eff}}) + \lambda _ {\mathcal{G}} L _ {\mathcal{G}}$ ($n _ c \ge 0$). Then:

1. **(a) Unconditional Spectral Conditioning Under Arbitrary Empty-Cell Sparsity**: Regardless of how many Voronoi cells have $n _ c = 0$, $H _ {\mathrm{bias}}$ is symmetric positive definite with eigenvalues bounded by:

   ```math
   \rho_{b,\mathrm{eff}} \le \lambda_{\min}(H_{\mathrm{bias}}) \le \lambda_{\max}(H_{\mathrm{bias}}) \le \max_{1 \le c \le K_c} n_c + \rho_{b,\mathrm{eff}} + 2\lambda_{\mathcal{G}}, \qquad \kappa_2(H_{\mathrm{bias}}) \le 1 + \frac{\max_c n_c + 2\lambda_{\mathcal{G}}}{\rho_{b,\mathrm{eff}}}. \tag{9}
   ```

2. **(b) Empty-Cell Discrete Contraction Principle**: For every unobserved empty Voronoi cell $c$ ($n _ c = 0$, hence $R _ {\mathrm{sum}}[c] = \mathbf{0}$), its lifted offset $\Delta b _ c \in \mathbb{R}^{d _ 1}$ satisfies the exact degree-weighted harmonic interpolation identity

   ```math
   \Delta b_c = \frac{\lambda_{\mathcal{G}}}{\rho_{b,\mathrm{eff}} + \lambda_{\mathcal{G}}} \sum_{c' \in \mathcal{N}(c)} \frac{\Omega_{c c'}}{\sqrt{d_c d_{c'}}}\,\Delta b_{c'}, \tag{10}
   ```

   and consequently obeys the norm contraction bound via Cauchy–Schwarz:

   ```math
   \|\Delta b_c\|_2 \le \frac{\lambda_{\mathcal{G}}}{\rho_{b,\mathrm{eff}} + \lambda_{\mathcal{G}}} \sqrt{\sum_{c' \in \mathcal{N}(c)} \frac{\Omega_{c c'}}{d_c}} \sqrt{\sum_{c' \in \mathcal{N}(c)} \frac{\Omega_{c c'}}{d_{c'}} \|\Delta b_{c'}\|_2^2} \le \frac{\lambda_{\mathcal{G}}}{\rho_{b,\mathrm{eff}} + \lambda_{\mathcal{G}}} \sqrt{\frac{d_{\max}}{d_{\min}}} \max_{c' \in \mathcal{N}(c)} \|\Delta b_{c'}\|_2, \tag{11}
   ```

   and globally $\Vert \Delta B\Vert _ F \le \frac{1}{\rho _ {b,\mathrm{eff}}}\Vert R _ {\mathrm{sum}}\Vert _ F$, guaranteeing zero divergence under arbitrary empty-cell ratios.

#### Proof of Theorem 3
Since $\Omega _ {cc'} \ge 0$ and $d _ c > 0$, $0 \preceq L _ {\mathcal{G}} \preceq 2 I _ {K _ c}$ and $\lambda _ {\mathcal{G}} L _ {\mathcal{G}} \succeq 0$ for $\lambda _ {\mathcal{G}} \ge 0$. Because $\rho _ {b,\mathrm{eff}} > 0$ and $n _ c \ge 0$, Weyl's inequality gives (9) and $\Vert H _ {\mathrm{bias}}^{-1}\Vert _ {\mathrm{op}} \le \rho _ {b,\mathrm{eff}}^{-1}$. At any empty cell $c$ ($n _ c = 0, R _ {\mathrm{sum}}[c]=\mathbf{0}, (L _ {\mathcal{G}}) _ {cc} = 1$), row $c$ of $H _ {\mathrm{bias}}\Delta B = R _ {\mathrm{sum}}$ reads $(\rho _ {b,\mathrm{eff}} + \lambda _ {\mathcal{G}})\Delta b _ c = \lambda _ {\mathcal{G}} \sum _ {c'\in\mathcal{N}(c)} \frac{\Omega _ {cc'}}{\sqrt{d _ c d _ {c'}}}\Delta b _ {c'}$; dividing by $\rho _ {b,\mathrm{eff}} + \lambda _ {\mathcal{G}} \ge \rho _ {b,\mathrm{eff}} > 0$ yields (10), and Cauchy–Schwarz yields (11) (with equality when $\lambda _ {\mathcal{G}} = 0$ or $\Delta b _ {c'} = \mathbf{0}$). $\blacksquare$

---

## 5. Proposition 1: $O(1)$ Resident Complexity & Scale-Consistent Spearman–Gumbel Hybrid Fusion

### Proposition 1 (System Invariants & Scale-Consistent Multi-Generation Hybrid Score Calibration)
1. **(a) Database-Size-Independent Resident Operator Footprint**: Online CARAT-PQ execution retains $(\tilde{W} _ {\mathrm{glob}} \in \mathbb{R}^{d _ 1 \times d _ 0}, \lbrace h _ c \rbrace \in \mathbb{R}^{K _ c \times d _ 1}, \lbrace \nu _ c^{(1)} \rbrace \in \mathbb{R}^{K _ c \times d _ 1}, \lbrace S _ c \rbrace \in \mathbb{R}^{K _ c \times M \times B _ {\mathrm{pq}}})$, totaling exactly $d _ 1 d _ 0 + 2 K _ c d _ 1 + K _ c M B _ {\mathrm{pq}}$ scalars ($O(1)$ in database cardinality $N$; e.g., $71.5\text{ MiB}$ in `FP32` for $d _ 0{=}512, d _ 1{=}768, K _ c{=}1024, M{=}64$; $57.5\text{ MiB} \to 33.5\text{ MiB}$ with `FP16` $S _ c$ on `NQ-1M` $K _ c{=}1024, M{=}48$; and $281.5\text{ MiB} \to 153.5\text{ MiB}$ at 10M $K _ c{=}4096, M{=}64$, writing `0 B` to the $N \times M$ inverted lists).
2. **(b) `nprobe`-Invariant Single-Table Query Complexity**: Per query $q^{(1)} \in \mathbb{S}^{d _ 1-1}$, CARAT-PQ executes $O(K _ c d _ 1 + K _ c \log\texttt{nprobe})$ coarse routing ops, $O(d _ 1 d _ 0 + d _ 0 B _ {\mathrm{pq}})$ ops to build **one** $M \times B _ {\mathrm{pq}}$ residual table $\mathrm{LUT} _ q^{\mathrm{res}}$ (independent of `nprobe`), $O(\texttt{nprobe}\cdot d _ 1)$ cell base dots $\beta _ {q,c} = \langle q^{(1)}, h _ c\rangle$, and $O(|\mathcal{L} _ {\mathcal{P}}|(M + \log K))$ table-scan and size $K$ min-heap maintenance operations over $|\mathcal{L} _ {\mathcal{P}}| = \sum _ {c\in\mathcal{P}(q^{(1)})}|\mathcal{L} _ c|$ candidates.
3. **(c) Scale-Consistent Spearman–Gumbel Hybrid Shard Fusion**: During streaming migration where $(1 - p _ {\mathrm{new}})N$ legacy items stay in frozen $\mathbb{R}^{d _ 0}$ `PQ` and $p _ {\mathrm{new}} N$ new items enter a native $\mathbb{R}^{d _ 1}$ `PQ` shard ($p _ {\mathrm{new}} \in (0, 1)$, shard shares $\pi _ {\mathrm{old}} = 1 - p _ {\mathrm{new}}, \pi _ {\mathrm{new}} = p _ {\mathrm{new}}$, zero dual-writes), assume: (A1) background non-relevant cosine scores in shard $s \in \lbrace \mathrm{old}, \mathrm{new} \rbrace$ follow an asymptotic Gaussian law $\mathcal{N}(\mu _ 0^{(s)}, (\sigma _ 0^{(s)})^2)$ with comparable isotropic spherical background spread $\sigma _ 0^{(\mathrm{old})} \approx \sigma _ 0^{(\mathrm{new})}$ in $\mathbb{S}^{d _ 1-1}$; (A2) true positives per query satisfy $|G _ q^+| \ll k _ {\min} = 11$ so ranks $W = \lbrace k _ {\min},\dots,k _ {\max} \rbrace$ ($k _ {\max}=100$) sample the background upper order statistics in the asymptotic tail regime $N _ s \gg k _ {\max}$ ($\pi _ s = \Theta(1)$ fixed) and $N > 2\bar{k}$ ($\bar{k} = \sqrt{k _ {\min} k _ {\max}}$); and (A3) quantized/lifted unit vectors satisfy Spearman's (1904) measurement-error spherical attenuation $\tilde{g}^{(s)} = \rho _ s z^{(1)} + \sqrt{1 - \rho _ s^2} \zeta _ \perp^{(s)}$ with $\mathbb{E}[\zeta _ \perp^{(s)} \mid z^{(1)}, q^{(1)}] = \mathbf{0}$ (offline quantization/lifting error conditionally uncorrelated with online queries $q^{(1)}$), where $\rho _ s = \mathbb{E} _ {z \in \mathcal{D} _ {\mathrm{cal}}}[\langle z^{(1)}, \tilde{g}^{(s)}\rangle]$. Define the closed-form standard-normal Top $W$ order-statistic spread factor ($q _ k = (k - 0.5)/N _ s$, $z _ {k,N _ s} = \Phi^{-1}(1 - q _ k)$, up to negligible within-window covariance):

   ```math
   c_{\mathrm{tail}}(N_s) = \sqrt{\operatorname{Var}_{k \in W}(z_{k,N_s}) + \frac{1}{|W|}\sum_{k \in W}\frac{q_k(1 - q_k)}{N_s\,\phi(z_{k,N_s})^2}}, \qquad \hat{\sigma}_0^{(s)} = \frac{\sigma_{\mathrm{tail}}^{(s)}}{c_{\mathrm{tail}}(N_s)}. \tag{12}
   ```

   Then $\hat{\sigma} _ 0^{(s)}$ estimates the global background standard deviation $\sigma _ 0^{(s)}$ in the same dimensionless units as the Cramér–Gumbel inverse Mill's-ratio shard-cardinality slope $\tau _ {\mathrm{ev}}^\star$. Under homoscedastic binary Gaussian signal detection where standardized background scores obey $Z^{(s)} = (S^{(s)} - \mu _ 0^{(s)})/\sigma _ 0^{(s)} \mid H _ 0 \sim \mathcal{N}(0, 1)$ while relevant positives with true target cosine excess $\Delta\theta _ + > 0$ obey $Z^{(s)} \mid H _ 1 \sim \mathcal{N}(\rho _ s \Delta\theta _ + / \sigma _ 0^{(s)}, 1)$ by Spearman attenuation $\mathbb{E}[\langle q^{(1)}, \tilde{g}^{(s)}\rangle \mid q^{(1)}, z^{(1)}] = \rho _ s \langle q^{(1)}, z^{(1)}\rangle$, the optimal Bayes / Neyman–Pearson matched-filter log-likelihood ratio $\operatorname{LLR} _ s(Z^{(s)}) = \frac{\rho _ s \Delta\theta _ +}{\sigma _ 0^{(s)}} Z^{(s)} - \frac{1}{2}(\frac{\rho _ s \Delta\theta _ +}{\sigma _ 0^{(s)}})^2$ has ranking slope proportional to $\rho _ s / \sigma _ 0^{(s)}$. Under $\sigma _ 0^{(\mathrm{old})} \approx \sigma _ 0^{(\mathrm{new})}$, normalizing relative to $\beta _ {\mathrm{old}} = 1$ yields the exact cross-shard SNR slope ratio $\beta _ {\mathrm{snr}}^\star = \rho _ {\mathrm{new}} / \rho _ {\mathrm{old}}$ and parameter-free asymptotic fusion score (centering at $\mu _ {\mathrm{tail}}^{(s)}$ with $+\tau _ {\mathrm{ev}}^\star\ln\pi _ s$ anchors both shards' background extreme-value decision boundaries at the global Top $\bar{k}$ quantile $Z = z(1)$, up to $O((\ln\pi _ s)^2 / z(1)^3)$ concavity remainder):

   ```math
   \beta_{\mathrm{snr}}^\star = \frac{\rho_{\mathrm{new}}}{\rho_{\mathrm{old}}}, \qquad \tau_{\mathrm{ev}}^\star = \frac{1}{\Phi^{-1}(1 - \bar{k}/N)}, \qquad \tilde{s}_{k}^{(s)} = \beta_s \frac{s_k^{(s)} - \mu_{\mathrm{tail}}^{(s)}}{\hat{\sigma}_0^{(s)}} + \tau_{\mathrm{ev}}^\star \ln \pi_s \quad (\beta_{\mathrm{old}}=1,\; \beta_{\mathrm{new}}=\beta_{\mathrm{snr}}^\star). \tag{13}
   ```

#### Implementation Numerical Guards
- **Input & Sentinel Masking:** `carat_transport.py` validates finite inputs and domain preconditions on both `compute_spearman_gumbel_fusion_weights` and `fuse_hybrid_shard_scores`, and masks valid returned candidates via `id >= 0` in `FP64` so `(-1e9, -1)` sentinel padding slots on tiny shards $N _ s < K$ never pollute tail statistics.
- **Range Floors & `FP16` Overflow Protection:** Clips $\rho _ s \in [10^{-4}, 1]$, $\bar{k}/\max(N, 2\bar{k}) \in [10^{-9}, 0.25]$, $\hat{\sigma} _ 0^{(s)} \ge 10^{-5}$, and $\pi _ s \ge 10^{-6}$, while both `fit()` and `from_safetensors(..., override_norm_lut_dtype="fp16")` reject $|S _ c[m,b]| > 65{,}504$ prior to `FP16` casting.
- **Cold-Start & Transitional Shard Smoothing:** When a smaller shard falls below the pure asymptotic threshold $50 k _ {\max}$ (or returns $1 \le m _ v \le 15$ valid items) alongside a larger companion shard, global background $(\hat{\mu} _ 0, \hat{\sigma} _ 0)$ recovered from the companion shard's clean tail window under Stage 1+2 cone-aligned $\mu _ 0^{(\mathrm{old})} \approx \mu _ 0^{(\mathrm{new})}$ and $\sigma _ 0^{(\mathrm{old})} \approx \sigma _ 0^{(\mathrm{new})}$ is used up to $10 k _ {\max}$ and log-blended smoothly onto (13) across $[10 k _ {\max}, 50 k _ {\max}]$ (falling back to a shared rank-1-trimmed pool if both shards are tiny).
- **Compressed-Code Fusion & Deterministic Tie-Breaking:** Supports `z0_cal`-free compressed-code weight estimation via `compute_spearman_gumbel_fusion_weights(..., cal_ids=...)` and breaks exact score ties deterministically by ascending document ID via `np.lexsort` (leaving only a second-order residual $(1-\beta _ {\mathrm{snr}}^\star)\tau _ {\mathrm{ev}}^\star\ln\pi _ {\mathrm{new}}$ when $\beta _ {\mathrm{snr}}^\star \neq 1$).

---

## 6. Auxiliary Formulas for Ablation Variants and Baseline Regularization

1. **Rectangular Procrustes Baseline (`carat_pq/baselines.py` `fit_rectangular_procrustes_q2l`)**:
   From centered quantized pairs, thin SVD $C _ {01} = \frac{1}{N _ {\mathrm{cal}}}\sum _ j (\hat{z} _ j^{(0)} - \bar{z} _ {\hat{0}})(z _ j^{(1)} - \bar{z} _ 1)^\top = U _ {01}\Sigma _ {01} V _ {01}^\top$ yields $Q _ {01} = U _ {01}V _ {01}^\top \in \mathbb{R}^{d _ 0 \times d _ 1}$ ($Q _ {01}Q _ {01}^\top = I _ {d _ 0}$) and $\hat{q}^{(0)} = \operatorname{Norm} _ 2(Q _ {01}(q^{(1)} - \bar{z} _ 1) + \bar{z} _ {\hat{0}})$.
2. **Trace-Scaled `Query Ridge` Baseline (`carat_pq/baselines.py` `fit_ridge_linear_q2l`)**:

   ```math
   A^\top = \left(\hat{\Sigma}_{11} + \lambda \max\!\left(\frac{\operatorname{Tr}(\hat{\Sigma}_{11})}{d_1}, 10^{-6}\right) I_{d_1}\right)^{-1} C_{10} \in \mathbb{R}^{d_1 \times d_0}, \qquad b_0 = \bar{z}_{\hat{0}} - A\bar{z}_1 \quad (\lambda = 10^{-2}).
   ```

3. **Regularized `Drift-Adapter MLP` & `DMR Rebuild` (`carat_pq/baselines.py` `fit_drift_adapter_mlp`, `run_dmr_rebuild_baseline`)**:

   ```math
   \hat{q}^{(0)} = \operatorname{Norm}_2\!\Big(A q^{(1)} + b_0 + W_2\,\operatorname{LN}\!\big(\operatorname{Drop}_{0.1}(\operatorname{SiLU}(W_1\operatorname{LN}(q^{(1)}) + b_1))\big) + b_2\Big),
   ```

   with $W _ {\mathrm{hid}}=256$, $(A,b _ 0)$ warm-started on the $90\%$ training split of $\mathcal{D} _ {\mathrm{cal}}$, $(W _ 2, b _ 2)$ zero-initialized, trained with AdamW (`lr=3e-4`, `weight_decay=1e-2`, loss $(1-\cos) + \frac{1}{2}\mathrm{MSE}$, $10\%$ validation early stopping `patience=8`); `DMR Rebuild` fits the forward $d _ 0 \to d _ 1$ residual MLP on $(\hat{z} _ j^{(0)}, z _ j^{(1)})$, translates all $N$ decoded gallery vectors $\hat{g} _ i^{(0)}$, and retrains a target $\mathbb{R}^{d _ 1}$ `IVF-OPQ` index.
4. **Inverse-Adjoint Legacy Routing Ablation (`routing_mode="legacy"`, Table 5 Row 4)**:

   ```math
   \hat{q}_{\mathrm{leg}}^{(0)} = \frac{W_{\mathrm{glob}}^\top (q^{(1)} - \bar{z}_1) + \bar{z}_{\hat{0}}}{\max\!\left(\|W_{\mathrm{glob}}^\top (q^{(1)} - \bar{z}_1) + \bar{z}_{\hat{0}}\|_2, 10^{-8}\right)}, \qquad \mathcal{P}_{\mathrm{leg}}(q^{(1)}) = \operatorname{Top-\texttt{nprobe}}_{1 \le c \le K_c} \left\langle \hat{q}_{\mathrm{leg}}^{(0)}, \frac{\mu_c}{\|\mu_c\|_2} \right\rangle.
   ```

5. **Per-Cell Rank $r _ {\mathrm{loc}}$ Local Slope Ablation (`r_loc = 16`, Table 5 Row 7)**:
   Let $\delta _ {0,j} = \hat{z} _ j^{(0)} - \mu _ {c(j)}$ have uncentered second-moment matrix $\Sigma _ \delta = \frac{1}{N _ {\mathrm{cal}}}\sum _ j \delta _ {0,j}\delta _ {0,j}^\top$ with top $r _ {\mathrm{loc}}$ eigenpairs $\lbrace (\lambda _ k^\delta, \phi _ k^\delta) \rbrace _ {k=1}^{r _ {\mathrm{loc}}}$ (floored at $10^{-8}$, mean $\bar{\lambda}^\delta = \frac{1}{r _ {\mathrm{loc}}}\sum _ {k=1}^{r _ {\mathrm{loc}}}\lambda _ k^\delta$). Defining damped whitened coordinates $\xi _ j = W _ {\mathrm{sub}}^\top \delta _ {0,j} \in \mathbb{R}^{r _ {\mathrm{loc}}}$ via $W _ {\mathrm{sub}} = \Phi _ {r _ {\mathrm{loc}}} \operatorname{diag}((\lambda _ k^\delta + 0.10 \bar{\lambda}^\delta)^{-1/2})$ and cell post-bias residuals $r _ {1,j} = z _ j^{(1)} - (h _ {c(j)} + W _ {\mathrm{glob}}\delta _ {0,j})$, cell slope factors $\lbrace U _ c \in \mathbb{R}^{d _ 1 \times r _ {\mathrm{loc}}} \rbrace _ {c=1}^{K _ c}$ solve $(\operatorname{diag}(n _ c + \rho _ w) + \lambda _ {\mathcal{G},w} L _ {\mathcal{G}}) U _ {\mathrm{flat}} = E _ {\mathrm{sum}}$ ($\rho _ w = 160, \lambda _ {\mathcal{G},w} = 40$), requiring $O(\texttt{nprobe})$ per-cell `ADC` tables online via $u _ {q,c} = \tilde{W} _ {\mathrm{glob}}^\top q^{(1)} + (R _ {\mathrm{opq}} W _ {\mathrm{sub}})(U _ c^\top q^{(1)})$.
