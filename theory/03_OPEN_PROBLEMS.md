# Open Mathematical Problems (`P1–P7`)

This living ledger tracks the next formal theorems to prove in Lean 4 and test empirically as we push toward undisputed SOTA on 30B+ flagship models.

---

### P1 — Discrete KKT Convex-Hull Optimality for Mixed-Precision GGML Bit Allocation *(Priority #1 — unlocks Track A)*
- **Statement to Formalize (`Pillar6_KKT_Allocation.lean`):** Given $M$ tensors with finite discrete format menu $\mathcal{Q}_\ell = \{(b_{\ell,k}, D_{\ell,k})\}$ (byte cost vs Fisher-weighted distortion) and global byte cap $B_{\max}$, prove that selecting tensor formats on the lower convex hull of $(b_{\ell,k}, D_{\ell,k})$ by decreasing marginal ratio $\Delta D / \Delta b$ achieves exact Lagrangian global optimality at every breakpoint $B^*$ and strictly bounds the integrality gap between breakpoints by at most one tensor's incremental distortion.
- **Target Empirical Test:** `Muse-Glimmer-1.5-30B` at `B_max = 10.65 GiB` vs `Unsloth UD-IQ2_XS` (`10.7179 GiB`).

### P2 — Exact Non-Diagonal Cholesky/LDLQ Advantage over Diagonal `imatrix` on Non-Uniform `IQ2_S`/`IQ3_S` Lattices
- **Statement to Formalize:** Extend `Pillar4 :: theorem4a` from 2D correlation to general $d$-dimensional positive-definite Hessian $H = L D L^T$, proving strict distortion reduction of sequential error-feedback quantization (`LDLQ` / `GPTQ`) combined with Theorem 2c's closed-form signed lattice projector over independent diagonal-weighted projection.
- **Target Empirical Test:** Offline `LDLQ + IQ2_S/IQ3_S` quantizer on the 85 bottleneck tensors of `Muse-Glimmer-1.5-30B`.

### P3 — End-to-End Router-Margin Preservation for Sparse MoE (`128+` Experts)
- **Statement to Formalize:** Extend `Pillar2 :: theorem4b` (single-layer Cauchy–Schwarz router margin) to $L$-layer cascaded sparse MoEs, bounding the compound routing-path divergence probability under quantization perturbation and proving that an explicit **Router Top-$k$ Margin Hinge** term reduces cross-layer expert-switch cascades.
- **Target Empirical Test:** `Qwen3-30B-A3B` (true `3.10 bpw IQ3_XXS`) — breaking the local `imatrix` plateau (`44.6% MATH-500`).

### P4 — Optimal Calibration Sample Size Scaling Law for Post-Quantization Distillation
- **Statement to Formalize:** Sharpen `Pillar5 :: theorem5d` into an explicit sample-complexity lower bound $N^*(d_{\text{eff}}, L_0, \sigma^2)$ showing how the required calibration token budget scales inversely with initial quantization KL $L_0$ as $N^* = \Omega(d_{\text{eff}} \sigma^2 / L_0)$, predicting quantitatively when `226K` tokens suffices (`L_0 = 0.16`) vs when `> 2M` tokens is required (`L_0 = 0.048`).

### P5 — Exact Multi-Layer Bit-Width Interaction in Hybrid SWA + NoPE Architectures
- **Statement to Formalize:** `Muse-Glimmer-1.5-30B` interleaves `3` Sliding-Window Attention (`SWA=2048`, RoPE) layers with `1` Global Full-Context (`NoPE`) layer every 4 blocks. Characterize mathematically why Global NoPE attention layers (`il % 4 == 3`) carry disproportionate long-context Fisher curvature and should receive higher bit allocation under Theorem 1.

### P6 — Exact Margin-to-Pass@1 Transfer Bound for Multi-Step Greedy Reasoning
- **Statement to Formalize:** Combine `Pillar3 :: theorem3a` (horizon $H$ Bernoulli survival) and `Pillar4 :: theorem4b` (Top-2 margin hinge) into a tight end-to-end lower bound on greedy reasoning accuracy (`MATH-500` / `HumanEval`) in terms of the token-level margin deficit on high-entropy decision tokens (branch points) vs low-entropy syntax tokens.

### P7 — Zero-Overhead Block-Local Gauge Equivariance Without `RMSNorm` Folding
- **Statement to Formalize:** `Pillar3 :: theorem6` proved offline global `R1` rotation fails on `W2A16` because it folds `RMSNorm` gains into 2-bit weights. Investigate whether **in-block paired Hadamard / Givens rotations** that commute with or exclude `RMSNorm` gains (e.g., inside `FFN` `gate`/`up` ↔ `down` pairs where no `RMSNorm` sits between `SiLU` and `down`, or per-sub-block `Q/K` head rotations) contract weight outliers WITHOUT violating `theorem6`!
