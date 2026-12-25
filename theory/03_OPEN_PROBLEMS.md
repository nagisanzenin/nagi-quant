# Open Mathematical Problems (`P1–P12`)

This living ledger tracks solved and open formal theorems in Lean 4 as our unified body of quantization science evolves toward undisputed SOTA on 30B+ flagship models.

---

## Resolved Problems (Machine-Checked in Lean 4.37.1, `0 sorry`)

### ~~P1~~ — Discrete KKT Convex-Hull Optimality for Mixed-Precision GGML Bit Allocation — **RESOLVED (`Pillar6 :: theorem6c + theorem6g` & `Pillar7 :: theorem7a`)**
- **Resolution:** Formalized exact KKT Lagrangian marginal slope exchange (`theorem6c_kkt_lagrangian_exchange`), `16×` GQA `K/V` precision dominance (`theorem6d_gqa_kv_dominance`), and seeded `(1+λ)`-EvoPress monotonicity (`theorem6g_seeded_evopress_dominance`). Empirical E13 (`Nagi-Apex v1`) further revealed the proxy-corruption failure mode when `output.weight` is omitted from `imatrix`, resolved via `Pillar7 :: theorem7a` (zero allocation deficit by anchoring on $A_U$).

### ~~P2~~ — Exact Non-Diagonal Cholesky/LDLQ Advantage over Diagonal `imatrix` on Non-Uniform `IQ2_S`/`IQ3_S` Lattices — **RESOLVED (`Pillar6 :: theorem6b + theorem6f`)**
- **Resolution:** Proved strict Schur-complement dominance of Block-Cholesky LDLQ over diagonal projection (`theorem6b_block_ldlq_schur_dominance`) and exact `8,388,608`-codeword paired-parity `IQ3_XXS` argmin (`theorem6f_iq3_xxs_paired_parity_optimality`). Empirically validated on `Muse-Glimmer-1.5-30B` with **`417 / 417` (`100.0%`)** matrix wins (`-10%` to `-62%` MSE; `-31.05%` LM head).

### ~~P6~~ — Exact Margin-to-Pass@1 Transfer Bound for Multi-Step Greedy Reasoning — **RESOLVED (`Pillar7 :: theorem7g + theorem7h` & `Pillar8 :: theorem8a–8d`)**
- **Resolution:** Proved exact strict monotonicity and telescoping linear lower bound $(1 - p_{\text{v2}})^K - (1 - p_U)^K \ge (p_U - p_{\text{v2}}) K (1 - p_U)^{K-1} > 0$ for multi-step greedy trajectory survival (`theorem7g`), coupled with the empirical 30B Pinsker scaling law $\text{Acc} = 91.18\% - 23.28\sqrt{\text{KL}_{\text{gen}}}$ ($R^2 = 0.9593$) and algebraic Cantelli finite-sample win-probability monotonicity (`theorem7h`). Extended in **Pillar VIII** to exact Harmony control-token subspace covariate shift (`theorem8a`), geometric stopping-hazard truncation amplification (`theorem8b`), 5-channel deployment simplex $\Delta^4$ Pareto dominance (`theorem8c`), and truncation-penalized accuracy recovery (`theorem8d`).

### ~~P8~~ — Optimal Multi-Domain Calibration Hessian Mixing Ratio (`FineWeb` vs On-Policy) for Pareto-Strict QEP+LDLQ — **RESOLVED (`Pillar10 :: theorem10d + 10e`)**
- **Resolution:** `Pillar10 :: theorem10d` derived the exact feasible mixing band $(E_{\text{fw,max}} - B_{\text{fw}})/s_{\text{fw}} < \lambda < (B_{\text{harm}} - E_{\text{harm,min}})/s_{\text{harm}}$ where both `FineWeb` and `Harmony` strictly beat baseline; E16 proved $\lambda = 0.50$ at `n_cal=160` falls below $\lambda_{\min}$ (`FineWeb +8.79%`, `Margin +24.0%`), motivating $\lambda \in [0.75, 0.85]$ with `n_cal >= 512` + `0` FFN donor downgrades (`theorem10b`).

### ~~P10~~ — Zero-Nullspace Hessian Coverage Bounds for Special Control-Token Subspaces in Second-Order PTQ (`LDLQ` / `QEP`) — **RESOLVED (`Pillar9 :: theorem9a` + `Pillar10 :: theorem10a + 10d`, Empirically Confirmed in E16–E17)**
- **Resolution:** `E16` proved empirically that mixing Harmony into $H_{\text{cal}}$ completely eliminates the `4.66×` nullspace blowup (`Jinja-Ctrl KL -45.67%`, `Jinja-Math KL -40.17%`), while `E17` confirmed that scaling to `512 × 1,024` diverse + strict-greedy `temp=0.0` Harmony tokens with zero FFN donor downgrades cures `Jinja-Sci` (`+3.21% → -9.10%`) and sweeps `12/12` Harmony metrics.

### ~~P12~~ — Variance-Debiased Errors-in-Variables (`EIV`) Asymmetric CDQuant (`E17` Discovery) — **ALGEBRAICALLY RESOLVED (`Pillar12 :: theorem12a–12d`, Empirical 30B `v2` Verification Pending)**
- **Resolution (`formal/Pillar12_MasterKL_Saturation_EIV.lean`, Lean 4.37.1, `0 sorry`):**
  - `theorem12a_eiv_exact_slope_attenuation` proves the exact completed-square identity $L_{\text{EIV}}(q) = (v+s)(q - \frac{v}{v+s}w^\star)^2 + \frac{vs}{v+s}(w^\star)^2$, explaining why `E17` cut LM-head L2 MSE by `-38.34%` yet suffered contractive OOD slope bias $\beta_{\text{EIV}} = v/(v+s) < 1$ (`+10.60%` plain-text FineWeb KL).
  - `theorem12b_eiv_debiased_spd_and_slope` proves strict SPD safety $0 < v \le h_{\text{deb}}(\alpha) < v+s$ across the entire debiasing interval $\alpha \in (0, 1]$ with exact zero bias at $\alpha = 1$.
  - `theorem12c_eiv_bias_variance_optimal_alpha` proves the **exact perfect-square factorization** $R(u) - R^\star = \frac{(Bvu - V)^2}{(Bv^2 + V)(v + u)^2} \ge 0$ at $u^\star = \frac{V}{Bv}$ ($\alpha^\star = 1 - \frac{V}{Bvs} \in (0,1)$), proving interior regularized EIV debiasing strictly dominates **both** vanilla asymmetric OLS ($\alpha=0$, `E17`) and unregularized full TLS ($\alpha=1$).
  - `theorem12d_logit_variance_restoration` proves zero-byte `output_norm` logit-variance restoration $\gamma_{\text{var}}^2 = v_z/(\beta^2 v_z + s_z)$ strictly satisfies $1 < \gamma_{\text{var}}^2 < \gamma_{\text{slope}}^2$, restoring teacher logit variance while damping noise amplification.
- **Empirical Milestone (`E18a/E18b`, Completed — Boundary Law #13):** Read-only 4-way X-ray `E18a` (`$0.2130`) proved global scalar `T12d` shifts FineWeb KL by only `0.000057` because `E17` already beat Unsloth `-10.7%` at median `p50` (`0.0292 vs 0.0327`) with `+10.6%` mean loss driven by top-1% tail spikes (`p99 +24.4%`, `95.2%` from `blk.0..51`) + Bug #1 (`-α·λ·I` contraction). `E18b` fixed Bug #1, added `IQ4_XS` codeword CDQ + `CMPQ` `V_drift` + `55/45` trace-balanced Hessians, slashing Overall KL to **`0.07637` (`-19.05%` vs `UD-IQ2_XXS`, beating `+737 MiB` larger `UD-IQ2_XS` on 4/4 Harmony channels)**—yet confirmed **`T12f` saturation** (`MATH-500 78.80%`, `HumanEval 96.95%` unchanged) while overly tight guard rejections (`60/417` matrices) fragmented mid-layer attention and dropped `MMLU-Pro STEM` `86.0% → 82.0%` (`trunc 15→20`, HF withheld).

---

## Active Open Problems (`P3–P5, P7, P9, P11`)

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

### P9 — Minimum-Cost Paired Benchmark Power Design (`< 0.45 pp` McNemar SE)
- **Statement to Formalize:** Combine `Pillar7 :: theorem7h` with domain-specific discordant rates $p_{\text{disc},m}$ and inference token-cost $c_m$ to solve the minimum-dollar benchmark allocation $(N_1, \dots, N_M)$ achieving `> 97%` paired statistical power at true margin $\Delta = +1.0\text{ pp}$ under indie GPU budgets (`< $2.00`).
