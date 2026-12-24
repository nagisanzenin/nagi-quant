# Open Mathematical Problems (`P1–P9`)

This living ledger tracks solved and open formal theorems in Lean 4 as our unified body of quantization science evolves toward undisputed SOTA on 30B+ flagship models.

---

## Resolved Problems (Machine-Checked in Lean 4.37.1, `0 sorry`)

### ~~P1~~ — Discrete KKT Convex-Hull Optimality for Mixed-Precision GGML Bit Allocation — **RESOLVED (`Pillar6 :: theorem6c + theorem6g` & `Pillar7 :: theorem7a`)**
- **Resolution:** Formalized exact KKT Lagrangian marginal slope exchange (`theorem6c_kkt_lagrangian_exchange`), `16×` GQA `K/V` precision dominance (`theorem6d_gqa_kv_dominance`), and seeded `(1+λ)`-EvoPress monotonicity (`theorem6g_seeded_evopress_dominance`). Empirical E13 (`Nagi-Apex v1`) further revealed the proxy-corruption failure mode when `output.weight` is omitted from `imatrix`, resolved via `Pillar7 :: theorem7a` (zero allocation deficit by anchoring on $A_U$).

### ~~P2~~ — Exact Non-Diagonal Cholesky/LDLQ Advantage over Diagonal `imatrix` on Non-Uniform `IQ2_S`/`IQ3_S` Lattices — **RESOLVED (`Pillar6 :: theorem6b + theorem6f`)**
- **Resolution:** Proved strict Schur-complement dominance of Block-Cholesky LDLQ over diagonal projection (`theorem6b_block_ldlq_schur_dominance`) and exact `8,388,608`-codeword paired-parity `IQ3_XXS` argmin (`theorem6f_iq3_xxs_paired_parity_optimality`). Empirically validated on `Muse-Glimmer-1.5-30B` with **`417 / 417` (`100.0%`)** matrix wins (`-10%` to `-62%` MSE; `-31.05%` LM head).

### ~~P6~~ — Exact Margin-to-Pass@1 Transfer Bound for Multi-Step Greedy Reasoning — **RESOLVED (`Pillar7 :: theorem7g + theorem7h` & `Pillar8 :: theorem8a–8d`)**
- **Resolution:** Proved exact strict monotonicity and telescoping linear lower bound $(1 - p_{\text{v2}})^K - (1 - p_U)^K \ge (p_U - p_{\text{v2}}) K (1 - p_U)^{K-1} > 0$ for multi-step greedy trajectory survival (`theorem7g`), coupled with the empirical 30B Pinsker scaling law $\text{Acc} = 91.18\% - 23.28\sqrt{\text{KL}_{\text{gen}}}$ ($R^2 = 0.9593$) and algebraic Cantelli finite-sample win-probability monotonicity (`theorem7h`). Extended in **Pillar VIII** to exact Harmony control-token subspace covariate shift (`theorem8a`), geometric stopping-hazard truncation amplification (`theorem8b`), 5-channel deployment simplex $\Delta^4$ Pareto dominance (`theorem8c`), and truncation-penalized accuracy recovery (`theorem8d`).

---

## Active Open Problems (`P3–P5, P7–P10`)

### ~~P10~~ — Zero-Nullspace Hessian Coverage Bounds for Special Control-Token Subspaces in Second-Order PTQ (`LDLQ` / `QEP`) — **PARTIALLY RESOLVED (`Pillar9 :: theorem9a + theorem9e`)**
- **Resolution & Remaining Tightness:** `Pillar9 :: theorem9a` proved the exact KKT nullspace error amplification identity $e_2^* = \frac{\lambda_1}{\lambda_1 + \epsilon} E$ explaining Stage 3's `-13.3%` FineWeb win paired with `4.66×` Harmony KL / `7.33×` Margin blowup (`E15`). Remaining work: derive the tightest empirical Harmony rollout fraction $p_{\text{jinja}}^*$ in $H_{\text{cal}}$ (`Track B`: `50%` FineWeb + `50%` greedy Harmony `--jinja`) for multi-layer `QEP + LDLQ`.

### P11 — Mode-Seeking Reverse-KL vs Norm-Locked Forward-KL Distillation for Reasoning Models (`Boundary Law #10`)
- **Motivation (`Pillar9 :: theorem9b + theorem9c`):** All `4/4` unconstrained Forward-KL Post-RCO runs (`E11, E13, E14, E15`) inflated `MATH-500` reasoning length (`+9%` to `+26%`) because mass-covering Forward KL uniquely shrinks global logit scale $\beta^* = v/(v+s) < 1$ under irreducible 2-bit angular noise $s > 0$.
- **Statement to Formalize:** Prove that replacing Forward KL $D_{\text{KL}}(P \,\|\, Q)$ with mode-seeking Reverse KL $D_{\text{KL}}(Q \,\|\, P)$ (or enforcing hard `||output_norm||_2` norm-locking + greedy `temp=0.0` teacher rollouts) yields $\beta_{\text{RKL}}^* \ge 1$, preserving or sharpening `<|end|>` stopping hazards without sacrificing `FineWeb` or `HumanEval` fidelity.

### P3 — End-to-End Router-Margin Preservation for Sparse MoE (`128+` Experts)
- **Statement to Formalize:** Extend `Pillar2 :: theorem4b` (single-layer Cauchy–Schwarz router margin) to $L$-layer cascaded sparse MoEs, bounding the compound routing-path divergence probability under quantization perturbation and proving that an explicit **Router Top-$k$ Margin Hinge** term reduces cross-layer expert-switch cascades.
- **Target Empirical Test:** `Qwen3-30B-A3B` (true `3.10 bpw IQ3_XXS`) — breaking the local `imatrix` plateau (`44.6% MATH-500`).

### P4 — Optimal Calibration Sample Size Scaling Law for Post-Quantization Distillation
- **Statement to Formalize:** Sharpen `Pillar5 :: theorem5d` into an explicit sample-complexity lower bound $N^*(d_{\text{eff}}, L_0, \sigma^2) = \Omega(d_{\text{eff}} \sigma^2 / L_0)$, quantifying the exact transition from `226K` tokens (`L_0 = 0.16`) to `~1M–4M` tokens (`L_0 = 0.03–0.048`).

### P5 — Exact Multi-Layer Bit-Width Interaction in Hybrid SWA + NoPE Architectures
- **Statement to Formalize:** `Muse-Glimmer-1.5-30B` interleaves `3` Sliding-Window Attention (`SWA=2048`, RoPE) layers with `1` Global Full-Context (`NoPE`) layer every 4 blocks. Characterize why Global NoPE attention layers (`il % 4 == 3`) carry disproportionate long-context Fisher curvature under Theorem 1.

### P7 — Zero-Overhead Block-Local Gauge Equivariance Without `RMSNorm` Folding
- **Statement to Formalize:** `Pillar3 :: theorem6` proved offline global `R1` rotation fails on `W2A16` because it folds `RMSNorm` gains into 2-bit weights. Investigate whether **in-block paired Hadamard / Givens rotations** that exclude `RMSNorm` gains (e.g., per-sub-block `Q/K` head rotations or post-`SiLU` `FFN` `down` transforms) contract weight outliers without violating `theorem6`.

### P8 — Optimal Multi-Domain Calibration Hessian Mixing Ratio (`FineWeb` vs On-Policy) for Pareto-Strict QEP+LDLQ
- **Statement to Formalize:** Given domain Hessians $H_{\text{fw}}, H_{\text{op}}$ with spectral mismatch $\kappa(H_{\text{fw}}^{-1/2} H_{\text{op}} H_{\text{fw}}^{-1/2})$, derive the exact mixing weight $\lambda^* \in [0, 1]$ for $H(\lambda) = \lambda H_{\text{fw}} + (1 - \lambda) H_{\text{op}}$ that maximizes the minimum relative KL reduction across all three domains (`min-max Pareto margin`) — directly guiding `Nagi-Apex v2` (`75%` FineWeb / `25%` On-Policy).

### P9 — Minimum-Cost Paired Benchmark Power Design (`< 0.45 pp` McNemar SE)
- **Statement to Formalize:** Combine `Pillar7 :: theorem7h` with domain-specific discordant rates $p_{\text{disc},m}$ and inference token-cost $c_m$ to solve the minimum-dollar benchmark allocation $(N_1, \dots, N_M)$ achieving `> 97%` paired statistical power at true margin $\Delta = +1.0\text{ pp}$ under indie GPU budgets (`< $2.00`).
