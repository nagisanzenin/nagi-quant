# Open Mathematical Problems (`P1–P16`)

This living ledger tracks **resolved** (machine-checked in Lean 4.37.1, `0 sorry`) and **active next-generation** open problems in extreme sub-4-bit LLM quantization, updated through the concluded `Muse-Glimmer-1.5-30B` campaign (`23` experiment suites `E01–E21` incl. `E18a/b/c`, **`16/16` Pillars / `187` axiom-audited Lean 4 headline theorems / `0 sorry`**, **22 Boundary Laws**).

---

## Resolved Problems (Machine-Checked in Lean 4.37.1, `0 sorry`)

### ~~P1~~ — Discrete KKT Convex-Hull Optimality for Mixed-Precision GGML Bit Allocation — **RESOLVED (`Pillar VI :: T6c + T6g`, `Pillar VII :: T7a`, `Pillar X :: T10b`)**
- **Resolution:** Formalized exact KKT Lagrangian marginal slope exchange (`T6c`), `16×` GQA `K/V` precision dominance (`T6d`), seeded `(1+λ)`-EvoPress monotonicity (`T6g`), zero-allocation-deficit anchoring (`T7a`), and convex-knee zero-FFN-donor asymmetry (`T10b`). *(Further sharpened by `Pillar XVI :: T16c` / Law #21 showing `attn_q` donor raids still incur long-horizon math penalties.)*

### ~~P2~~ — Exact Non-Diagonal Cholesky/LDLQ & Block-Newton Advantage over Diagonal `imatrix` — **RESOLVED (`Pillar VI :: T6b + T6f`, `Pillar XI :: T11a–c`, `Pillar XIII :: T13a–c`)**
- **Resolution:** Proved Schur-complement LDLQ dominance (`T6b`), exact `IQ3_XXS` paired-parity argmin (`T6f`), inversion-free asymmetric CDQuant exactness (`T11a–c`), and the exact universal diagonal-proxy energy loss law $\|q_{\mathrm{diag}} - q^\star\|_H^2 = \rho^2 \|q^\star\|_H^2$ (`T13b`) with Schur-precision weighting $p_1 = (ac - b^2)/c \le a$ (`T13c`), validated at `416/417` deployed-stream wins in `E18c`.

### ~~P6~~ — Exact Margin-to-Pass@1 Transfer & Censored Evaluation Bounds for Multi-Step Reasoning — **RESOLVED (`Pillar VII :: T7g–h`, `Pillar VIII :: T8a–d`, `Pillar XIV :: T14b–c`, `Pillar XV :: T15d–e`)**
- **Resolution:** Unified greedy trajectory survival (`T7g`), Cantelli win-rate bounds (`T7h`), Harmony control-token covariate shift and stopping-hazard truncation (`T8a–d`), heavy-tail dispersion chain penalties (`T14b`), Condorcet `maj@3` frontier compression (`T14c`), $K$-step attractor trap superlinear amplification (`T15d`), and exact censored straggler survivorship bias (`T15e`).

### ~~P8~~ — Optimal Multi-Domain Calibration Hessian Mixing Ratio (`FineWeb` vs. On-Policy) — **RESOLVED (`Pillar X :: T10d–e`, `Pillar XIV :: T14a`)**
- **Resolution:** Derived the exact feasible mixing band (`T10d`), per-channel strict Pareto sufficiency (`T10e`), and minimax Zero-QEP + Ledoit-Wolf shrinkage ($\eta = 0.28$, `T14a`), eliminating `E16–E18c` FineWeb OOD regressions (`E19` `S1a` beat Unsloth on all 5 channels at Step 0).

### ~~P10~~ — Zero-Nullspace Hessian Coverage Bounds for Special Control-Token Subspaces — **RESOLVED (`Pillar IX :: T9a`, `Pillar X :: T10a + T10d`, Cured in `E16–E20`)**
- **Resolution:** Formalized zero-Hessian nullspace error dumping (`T9a`, explaining `E15`'s `4.66×` blowup) and empirically eliminated it across `E16–E21` (`-35.0%` to `-45.7%` Harmony control-token KL).

### ~~P11~~ — Mode-Seeking Reverse-KL vs. Norm-Locked Forward-KL Scale Preservation (`Boundary Laws #10 & #15`) — **RESOLVED (`Pillar XIV :: T14d`, `Pillar XV :: T15a–b`, Validated in `E20`)**
- **Resolution:** Proved zero-shrinkage FKL/RKL equilibrium (`T14d`), uncovered the RMSNorm directional-contraction bypass (`T15a`) plus the dual mechanism of asymmetric pure-FKL Huber shrinkage and `185×` flipped-token margin collapse (`T15b`), and proved exact scale-invariant margin normalization $\hat{m}_q(\beta) = \frac{\beta m_q}{\beta s_q} s_p$. **100% validated in `E20`:** locked all `5/5` domain `beta_top10` values into `[0.989, 1.008]` with hard-frozen `output_norm = 1.000000` and zero length inflation (`-8.4%` fewer tokens than Unsloth) — while exposing the opposite over-sharpening cliff (**Law #19**, spawning Open Problem `P14`).

### ~~P12~~ — Variance-Debiased Errors-in-Variables (`EIV`) Asymmetric CDQuant (`Boundary Laws #12–#13`) — **RESOLVED (`Pillar XII :: T12a–d`, `Pillar XIV :: T14a`, Empirically Closed in `E18a–E20`)**
- **Resolution:** Algebraically solved the exact perfect-square bias–variance optimum $\alpha^\star$ (`T12c`) and zero-byte `output_norm` variance restoration (`T12d`). Read-only X-ray `E18a` proved global scalar `T12d` moves FineWeb KL by only `0.000057` because `95.2%` of EIV tail spikes originate inside `blk.0..51`; `Pillar XIV :: T14a` (Zero-QEP + Ledoit-Wolf shrinkage) + single-pass Tail-Aware OPKL (`E19/E20`) completely eliminated FineWeb OOD regression (`+10.6%` in `E17` → `-13.3%` in `E19` and `-11.5%` in `E20`).

---

## Active Next-Generation Open Problems (`P13–P16` from Laws `#19–#22`, Plus `P3–P5, P7, P9`)

### P13 — Native `4,096–8,192`-Token Teacher Calibration Without `attn_q` Donor Downgrades (`Laws #21–#22`, `Pillar XVI :: T16c–d`)
- **Motivation:** `E21-Ultimate` proved two coupled barriers: (i) even zero-NoPE SWA `attn_q` downgrades (`S2-L23`/`S2-18SWA`) immediately degraded Hard OOD Math `-6.2` to `-7.8 pp` *before* Stage 3 (**Law #21**); and (ii) optimizing `506` scales + `208` RMSNorms on `seq_len = 1024` teacher KL won `4/4` non-long-tail MMLU STEM subjects (`+1.1 pp`) while losing `-22.2 pp` on `MATH [2048, ∞)` and `-4.4 pp` on `MMLU Eng` (**Law #22**).
- **Statement to Formalize & Solve:** Characterize the minimum calibration sequence horizon $L_{\mathrm{cal}}^\star(H)$ required for teacher-forced KL reduction to remain positively correlated with accuracy on target trajectory horizon $H \in [2048, 8192]$, and construct a strictly zero-`attn_q`-donor allocation + `4,096–8,192`-token scale/Hessian compiler whose empirical risk decreases uniformly on both `[0, 1024)` and `[2048, 8192]`.

### P14 — Horizon-Matched On-Policy Distillation Without Truncated-Prior Exit Collapse (`Law #19`, `Pillar XVI :: T16a`)
- **Motivation:** In `E20`, `seq_len = 1024` on-policy rollouts cured `HumanEval` (`p99 = 992 < 1024`, `0/492` loops!) yet created a sharp premature-exit cliff right across `1,024` tokens on `MATH-500` (`[1024, 2048)` dropped `-7.1 pp` vs Unsloth / `-9.1 pp` vs `E19`; completion density plunged `0.99× → 0.54×`; `-37.5%` self-verification markers). In `E21-C1`, `169` `2048`-token sequences improved `val_long_2048` KL (`0.08772 / 0.07808`) but lacked enough statistical mass and could not undo Stage-2 `attn_q` loss.
- **Statement to Formalize & Solve:** Prove an exact hazard-preservation condition linking teacher-rollout truncation cutoff $L_{\mathrm{rollout}}$, per-domain stopping-token weight $w_{\mathrm{ctrl}}$, and target logit slope $\beta_d^\star \in (\beta_{\min}, 1)$ that eliminates absorbing-basin loops (`T15d`) without raising premature-exit hazards on reasoning chains of length $D \in [1024, 8192]$.

### P15 — Unbiased High-$n$ / Larger-$N$ Non-Saturated Evaluation Design & Tail-Risk Certification (`Laws #18, #22`, `Pillar XVI :: T16e`)
- **Motivation:** `Muse-Glimmer-1.5-30B` `Unsloth UD-IQ2_XXS` (`95.08%`) already sits within `~0.99 pp` of the BF16 ceiling (`~96.07%`) on `MATH-500 + HumanEval + MMLU-Pro STEM` (`4` universally `0/12` MATH items, `99.59%` HE, `100%` JSON). Under `T16e`, finite-$N$ Bernoulli variance makes true `+0.2–0.5 pp` improvements statistically unidentifiable on saturated suites while deadline censoring creates `+0.7–1.8 pp` mirages (`T15e`).
- **Statement to Formalize & Solve:** Derive an optimal non-saturated, zero-censoring benchmark portfolio (combining long-horizon `AIME`/`OlympiadBench`/`MMLU-Pro Engineering`/`LiveCodeBench-Hard` with exact `k`-sample variance reduction and sequential fail-closed tail loop bounds) minimizing GPU dollars per unit statistical power for detecting $\Delta = +1.0\text{ pp}$ at `95%` confidence.

### P16 — Unbounded Extreme-Tail Distillation Objectives Without `4·JSD` Saturation or FKL Scale Contraction (`Laws #15, #20`, `Pillar XVI :: T16b`)
- **Motivation:** `E20` revealed a fundamental tension: applying `Huber-Tail` to bounded `4·JSD ≤ 4 ln 2 ≈ 2.77` preserves $\beta \approx 1$ yet saturates on extreme outliers (`105.6%` of `E20`'s `fw_max` gap `8.43` vs `E19 7.16`), whereas applying `Huber-Tail` to unbounded `FKL` crushes `fw_max` (`7.16`) at the risk of directional contraction (`T15b`).
- **Statement to Formalize & Solve:** Construct a strictly unbounded, $C^1$-smooth, scale-invariant divergence functional $\mathcal{D}_{\mathrm{tail}}(p \,\|\, q)$ whose gradient with respect to global logit scale $\beta$ vanishes identically at $\beta = 1$ ($\partial \mathcal{D}_{\mathrm{tail}} / \partial \beta |_{\beta=1} = 0$) while maintaining non-vanishing $\Omega(1)$ recovery slope on arbitrarily extreme crushed-token outliers ($\mathrm{KL} \in [3, 15]$).

---

## Ongoing Structural & Multi-Architecture Open Problems (`P3–P5, P7, P9`)

### P3 — End-to-End Router-Margin Preservation for Sparse MoE (`128+` Experts)
- **Statement to Formalize:** Extend `Pillar II :: theorem4b` (single-layer Cauchy–Schwarz router margin) to $L$-layer cascaded sparse MoEs, bounding compound routing-path divergence probability under quantization perturbation and proving that an explicit **Router Top-$k$ Margin Hinge** reduces cross-layer expert-switch cascades.
- **Target Empirical Test:** `Qwen3-30B-A3B` (true `3.10 bpw IQ3_XXS`) — breaking the local `imatrix` plateau (`44.6% MATH-500`).

### P4 — Optimal Calibration Sample Size Scaling Law for Post-Quantization Distillation
- **Statement to Formalize:** Sharpen `Pillar V :: theorem5d` into an explicit sample-complexity lower bound $N^*(d_{\mathrm{eff}}, L_0, \sigma^2, H) = \Omega(d_{\mathrm{eff}} \sigma^2 / L_0)$ incorporating trajectory horizon $H$, quantifying the transition from `226K` tokens (`E12` SNR wall) to `1.57M–1.97M` tokens (`E19–E20`) and `4,096–8,192`-token long-CoT corpora (`E21-C1`).

### P5 — Analytical Curvature Theory for Hybrid SWA + Global NoPE Architectures
- **Progress (`E19–E21`):** Empirically & formally established two pieces: `Pillar XV :: T15c` proved why late Global NoPE `attn_q` `dmin` stripping amplifies repeated-key loops (`Law #17`), while `E21-Ultimate` (`Law #21`) showed even SWA-only `attn_q` donors degrade long-horizon math.
- **Remaining Formal Problem:** Characterize analytically how `3:1` interleaved `SWA=2048` (RoPE) and Global `NoPE` (`il % 4 == 3`) attention layers couple Fisher information across multi-hop reasoning chains of length $L > 2048$.

### P7 — Zero-Overhead Block-Local Gauge Equivariance Without `RMSNorm` Folding
- **Progress (`E21-Ultimate`):** `Pillar XIV :: T14e` proved the exact post-norm / sigmoid-gate obstruction $\|Q D - D Q\|_F^2 = 2 s^2 (g_1 - g_2)^2$ and certified exact bilinear SwiGLU / GQA `VO-gauge` rescaling, which achieved **`4/4` MSE acceptance on `L0..3`** in both `S2-L23` and `S2-18SWA`.
- **Remaining Formal Problem:** Determine whether paired block-local Hadamard / Givens transforms that exclude `RMSNorm` gains (e.g., per-head `Q/K` rotations or post-`SiLU` `FFN` transforms) can further contract weight outliers on stock GGML super-blocks without violating `Pillar III :: theorem6` or `Pillar XIV :: T14e`.

### P9 — Minimum-Cost Paired Benchmark Power Design (`< 0.40 pp` McNemar SE)
- **Statement to Formalize:** Combine `Pillar VII :: theorem7h` and `Pillar XVI :: T16e` with domain-specific discordant rates $p_{\mathrm{disc},m}$, BF16 ceiling headroom $\Delta_{\max,m}$, and token cost $c_m$ to solve the minimum-dollar benchmark allocation $(N_1, k_1, \dots, N_M, k_M)$ achieving `> 95%` paired statistical power under indie GPU budgets.
