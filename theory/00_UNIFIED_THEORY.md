# Unified Mathematical Theory of Sub-4-Bit LLM Quantization

> **Formal Verification Guarantee:** Every named theorem below is machine-checked in pure Lean 4 (`v4.37.1`, zero Mathlib dependencies, `0 sorry`, zero custom axioms, explicit rational `QField` non-vacuity witnesses) inside [`formal/`](../formal/).

---

## Architecture of the Body of Knowledge

Our theory unifies seven mathematical pillars that govern extreme weight-only LLM quantization (`1.5 – 3.5 bpw`) from single-weight information theory up to 52-layer 30B flagship Pareto-dominant SOTA engineering:

```
  Pillar I:   Rate-Distortion & LUT Geometry           (30 Lean 4 theorems)
      ↓  Why non-uniform / mirrored / sub-block lattices dominate scalar grids
  Pillar II:  Calibration Statistics & Sparse MoE      (16 Lean 4 theorems)
      ↓  How finite calibration samples skew importance & starve cold experts
  Pillar III: Deep Horizon & Gauge Invariance          (15 Lean 4 theorems)
      ↓  Why layer-wise PTQ fails at depth and why FP32 RMSNorms shield W2A16
  Pillar IV:  SOTA Breakthrough Mechanics (T1–T4)      (11 Lean 4 theorems)
      ↓  Embedding-vs-depth KKT, angular floors, closed-form IQ2_S/IQ3_S, Top-2 margin
  Pillar V:   Polyak Discrete Descent & SNR Limits     ( 8 Lean 4 theorems)
      ↓  Why naive STE explodes, exact Polyak descent, parity optimality, SNR ceiling
  Pillar VI:  Nagi-Apex QEP, Block-LDLQ & KKT (T6a–6g) ( 9 Lean 4 theorems)
      ↓  Damped QEP, Schur LDLQ, KKT exchange, 16× GQA K/V, AWQ gauge, IQ3_XXS parity
  Pillar VII: Pareto SOTA Dominance & Certainty (T7a–j)(10 Lean 4 theorems)
      ↓  Zero allocation deficit, early-layer compounding, universal 3-domain simplex,
         trajectory survival monotonicity, and Cantelli finite-sample win bounds
```

---

## Pillar I — Rate-Distortion, Non-Uniform LUTs & Hadamard Geometry
**Lean 4 Source:** [`formal/Pillar1_RateDistortion_LUT.lean`](../formal/Pillar1_RateDistortion_LUT.lean) · **30 theorems, `0 sorry`**

1. **Bennett Bit-Gain & Amortization (`theorem1a–1c`):** Quantizing heavy-tailed / Gaussian weights on an optimal non-uniform companding grid yields strictly lower distortion than uniform grids at identical bitrate, and sharing small LUT metadata across group size $G$ amortizes overhead cleanly as $O(1/G)$.
2. **Scale-Sign Mirror Folding (`theorem2a–2c`, `theorem10a–10b`):** Folding the sign bit of the block scale $d$ automatically mirrors asymmetric LUTs without wasting symmetric range, strictly dominating symmetric quantization whenever weights are skewed.
3. **Sylvester–Hadamard Orthogonality & Spike Contraction (`theorem3a–3d`):** Orthogonal transforms preserve Frobenius error ($E(Q W) = E(W)$) while contracting worst-case coordinate spikes by $1/\sqrt{d}$ — **subject to the `W2A16` RMSNorm-folding boundary proved in Pillar III (`theorem6_rmsnorm_fold_blowup`)!**
4. **Heterogeneous Format & Coupled GPTQ-EM Descent (`theorem4a–5b`, `theorem8a–9b`):** Per-block Hessian-weighted format selection strictly dominates single-format quantization; alternating EM centroid updates + GPTQ error-feedback strictly descends weighted distortion.
5. **Bit-Exact Packing & NEON Hardware Realizability (`theorem7a–7b`, `theorem11a–11b`):** Proves zero-branch LUT decoding and exact split-byte FP16 / ARM64 NEON `TBL` dequantization equivalence.

---

## Pillar II — Calibration Statistics & Empirical-Bayes Sparse MoE (`EB-MoE`)
**Lean 4 Source:** [`formal/Pillar2_Calibration_EBMoE.lean`](../formal/Pillar2_Calibration_EBMoE.lean) · **16 theorems, `0 sorry`**

1. **Exact MSE-Optimal Per-Expert Shrinkage (`theorem1a–1d`):** Given Base prior activation second-moment $\hat{\mu}_{0,e}$ (count $n_{0,e}$, variance $\sigma_{0,e}^2$) and On-Policy estimate $\hat{\mu}_{1,e}$ (count $n_{1,e}$, shift $\Delta_e$, variance $\sigma_{1,e}^2$), the unique MSE-optimal fusion weight is:
   $$\alpha_e^* = \frac{\|\Delta_e\|^2 + \sigma_{0,e}^2}{\|\Delta_e\|^2 + \sigma_{0,e}^2 + \sigma_{1,e}^2} \in [0, 1].$$
   It strictly dominates both pure Base and pure On-Policy, is strictly monotone in $n_{1,e}$, and automatically collapses $\alpha_e^* \to 0$ on cold/unrouted experts (`min_op_count` floor).
2. **Stock `llama.cpp` GGUF Realizability (`theorem2_gguf_quotient_exact`):** Exact realization inside stock `.imatrix` GGUF files via $(S_e^*, C_e^*) = (C_e^* \hat{\mu}_e^*, n_{0,e} + n_{1,e})$ with zero C++ changes.
3. **MoE Union-Bound Risk & Router-Margin Perturbation (`theorem3–4b`):** Worst-case risk over $E$ experts with top-$k$ routing scales with $E/k$, and cumulative quantization drift flips discrete top-$k$ router decisions once inner-product error exceeds the router logit margin — explaining why layer-local `imatrix` plateaus on 128-expert MoEs even after cold-expert starvation is cured.

---

## Pillar III — Deep-Layer Horizon, Cross-Layer Stitching & W2A16 Gauge
**Lean 4 Source:** [`formal/Pillar3_PostRCO_Horizon_Gauge.lean`](../formal/Pillar3_PostRCO_Horizon_Gauge.lean) · **15 theorems, `0 sorry`**

1. **Long-Horizon Variance Compounding (`theorem1a–1c`):** In recurrent/hybrid-SSM and deep residual stacks, per-step perturbation variance compounds multiplicatively across horizon $T$.
2. **Cross-Layer Stitching & Exact Super-Scale Dominance (`theorem2a–2c`):** Layer-wise PTQ ignores cross-layer interaction; optimizing coupled FP16 super-scales jointly over global output KL strictly dominates frozen-scale PTQ via completing the square.
3. **Agentic Multi-Step Survival Collapse (`theorem3a`):** Under per-token argmax flip probability $\epsilon$, multi-step episode accuracy decays exponentially $(1-\epsilon)^H$, magnifying seemingly small logit drifts on long reasoning chains (`MATH-500`, `HumanEval`).
4. **Universal Format Homogeneity (`theorem4a–4b`):** Proves exact positive homogeneity $W(d) = (d/d_0) W(d_0)$ across all 10 homogeneous GGML formats (`Q8_0, Q2_0, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, Q3_K`) and exact bi-homogeneity $W(d, d_{\min}) = \frac{d}{d_0} W_+ - \frac{d_{\min}}{d_{\min,0}} W_-$ across `Q2_K, Q4_K, Q5_K`.
5. **Discrete STE Mechanics & the W2A16 Rotation Paradox (`theorem5a–6`):**
   - `theorem5a`: Uniform-step optimizers (`AdamW`, `Lion`) on STE integer sub-scales cause synchronized rounding cliffs across all layers simultaneously.
   - `theorem5b`: Per-tensor RMS-normalized momentum (`SalientRMSMomentum`) bounds discrete flip fraction by $\eta^2 / \tau^2$.
   - `theorem5c`: Squared-error hysteresis ($\gamma < 1$) strictly precludes discrete oscillation cycles.
   - `theorem6_rmsnorm_fold_blowup`: Folding large outlier `RMSNorm` gains $\gamma$ into 2-bit weights (required by offline `R1` rotation) destroys the FP32 outlier shield on `W2A16`, explaining our empirical `3.32×–3.65×` KL blowup on `Qwen3-8B`.

---

## Pillar IV — SOTA-Breakthrough Theorems (T1–T4)
**Lean 4 Source:** [`formal/Pillar4_SOTA_Breakthrough_T1_T4.lean`](../formal/Pillar4_SOTA_Breakthrough_T1_T4.lean) · **11 theorems, `0 sorry`**

1. **Theorem 1 — Embedding-vs-Depth KKT Exchange (`theorem1a_embedding_vs_depth_strict_gain`):** Because `token_embd.weight` is accessed $1/V$ sparsely ($V \approx 202\text{k}$ on Muse-Glimmer) while every transformer block executes on 100% of tokens, compressing `token_embd` from `BF16` (`2.69 GiB`) to `Q3_K` (`0.55 GiB`) and reallocating the freed `+2.14 GiB` to eliminate 1-bit `IQ1_S/IQ1_M` transformer layers strictly reduces total distortion by KKT optimality — quantitatively explaining why `Unsloth UD-IQ2_XS` (`86.55%`) beats `GSQ-RCO IQ2_XS` (`81.96%`).
2. **Theorem 2a — Radial/Angular Pythagoras Floor (`theorem2a_radial_angular_pythagoras`):** Scaling a fixed discrete vector $u$ by any continuous super-scale $d \in \mathbb{R}$ cannot break the exact Hilbert-space angular floor:
   $$\min_{d} \|w - d u\|_2^2 = \frac{\|w\|^2 \|u\|^2 - \langle w, u \rangle^2}{\|u\|^2} > 0.$$
3. **Theorem 2b — Exact Cauchy–Schwarz Sub-Scale Dominance (`theorem2b_subscale_cauchy_schwarz_dominance`):** Splitting a shared super-scale across sub-groups strictly reduces error by exact identity $\frac{u_1 u_2}{u_1 + u_2}(a_1 - a_2)^2 > 0$ whenever optimal local slopes differ ($a_1 \neq a_2$).
4. **Theorem 2c — Closed-Form Zero-Branch Signed Lattice Optimality (`theorem2c_iq2s_iq3s_closed_form_signed_lattice_optimality`):** For unconstrained-sign non-negative codebooks (`IQ2_S`: `1024 × 256 = 262,144` signed 8D codewords; `IQ3_S`: `512 × 16 = 8,192` signed 4D codewords), the exact global Euclidean argmin decouples with zero branches into $s^* = \text{sign}(v)$ and $g^* = \arg\min_g (\|g\|_2^2 - 2 \langle |v|, g \rangle)$.
5. **Theorem 3a–3c — FP32 RMSNorm Gauge Invariance, Radius Contraction & $2^{-2b}$ Bottleneck Concentration:** Gauge rescaling $(W/s, \gamma s)$ preserves the exact forward function while contracting outlier radii, and $2^{-2b}$ rate-distortion scaling concentrates $>93\%$ of residual quantization error in the lowest-bit bottleneck layers (`IQ2_S`/`IQ2_XXS`/`output.weight`).
6. **Theorem 4a–4b — Diagonal `imatrix` Off-Diagonal Blindness & One-Sided Top-2 Margin Hinge (`M-OPKL`):**
   - `theorem4a`: Diagonal `imatrix` ignores correlated off-diagonal Hessian terms $H_{ij}$ (up to $19\times$ sensitivity miss on correlated channels).
   - `theorem4b`: Preserving the one-sided full-vocabulary Top-2 logit margin $m_Q = z_{v_1}^Q - \max_{j \neq v_1} z_j^Q$ via $\mathcal{L}_{\text{margin}} = \max(0, \min(m_P, m_{\max}) - m_Q)^2$ strictly upper-bounds greedy argmax flip probability without injecting noise on already-safe tokens.

---

## Pillar V — Polyak-Budgeted Discrete Descent & Calibration SNR Limits
**Lean 4 Source:** [`formal/Pillar5_Polyak_Discrete_Descent.lean`](../formal/Pillar5_Polyak_Discrete_Descent.lean) · **8 theorems, `0 sorry`**

1. **Theorem 5a — Exact Polyak Efficiency-Ranked Discrete Descent (`theorem5a_polyak_efficiency_discrete_descent`, `theorem5a_multiflip_sum_descent`):** For an $L$-smooth loss, ranking candidate discrete flips by exact Taylor efficiency $r_i = \frac{-\langle g_i, \Delta w_i \rangle}{\|\Delta w_i\|_2^2}$ and accepting only flips with $r_i > L/2$ strictly reduces the smooth upper bound by $\sum_{i \in S}(1 - \frac{L}{2r_i}) g_i > 0$.
2. **Theorem 5b — Quadratic Bowl Overshoot Identity (`theorem5b_quadratic_bowl_overshoot_threshold`):** On a non-negative bowl with current loss $L_0 > 0$, any update whose linear predicted drop $G = -\langle g, \Delta w \rangle$ exceeds **$4 L_0$** strictly **explodes** the loss ($L_{\text{new}} > L_0$), whereas $0 < G < 4 L_0$ guarantees descent (optimal Newton at $G = 2 L_0$). This formally explains why naive STE/proximal steps overshoot on razor-sharp models (`L0 = 0.048`) and motivates capping cumulative flip gain $\sum_{i \in S} g_i \le \alpha L_0$ ($\alpha \in [0.025, 0.25]$).
3. **Theorem 5c — Exact Odd-Parity `IQ2_XXS` Singleton-Flip Global Optimality (`theorem5c_odd_parity_singleton_flip_optimality`):** Because every coordinate penalty $|y_j| g_j \ge 0$, every multi-coordinate odd flip set is dominated by the minimum-cost singleton flip $j^* = \arg\min_j |y_j| g_j$. Evaluating all 256 singleton flips finds the **100% exact global optimum** over all `32,768` parity-valid `IQ2_XXS` codewords.
4. **Theorem 5d — Finite-Sample Calibration SNR Generalization Ceiling (`theorem5d_calibration_snr_generalization_ceiling`):** When empirical gradient $\hat{g} = g + \xi$ has calibration noise energy $\|\xi\|^2$ satisfying $\text{SNR} = \frac{\|g\|^2}{\|\xi\|^2} < \frac{L \eta}{2 - L \eta}$, taking even an infinitesimal-looking step along $-\hat{g}$ **strictly degrades true held-out risk**. This formally explains why `226K`-token calibration yields massive generalization gains at `KL = 0.159` (`GSQ-RCO`, high SNR) yet hits an empirical wall at `KL = 0.048` (`Unsloth UD-IQ2_XS`, low SNR: `-30%` train KL vs `-5.3%` held-out KL).
5. **Theorem 5e — Held-Out Backtracking Monotone Invariance (`theorem5e_backtracking_monotone_invariance`):** Wrapping every Polyak discrete sweep in held-out backtracking guarantees monotone non-increasing validation objective across arbitrary sweep counts.

---

## Pillar VI — Nagi-Apex Structural Compiler: Damped QEP, Block-LDLQ & KKT Exchange
**Lean 4 Source:** [`formal/Pillar6_NagiApex_QEP_KKT.lean`](../formal/Pillar6_NagiApex_QEP_KKT.lean) · **9 theorems, `0 sorry`**

1. **Theorem 6a — Damped QEP Orthogonal Descent (`theorem6a_qep_damped_strict_descent`):** Incorporating cross-layer activation drift compensation $\alpha \in (0, 1]$ (`QEP`) strictly reduces layer output error relative to isolated layer quantization ($\alpha = 0$) whenever accumulated upstream error correlates with the weight projection, with strict contraction for optimal damping $\alpha^* \in (0, 1)$ (empirically confirmed on 30B LM-head: `alpha=0.50` beat `alpha=0.00` at `0.00507 vs 0.00532`).
2. **Theorem 6b — Block-Cholesky Schur-Complement LDLQ Dominance (`theorem6b_block_ldlq_schur_dominance`):** Propagating quantization residuals across correlated column groups via the Schur complement $H_{22} - H_{21} H_{11}^{-1} H_{12}$ strictly lowers Hessian-weighted distortion vs independent diagonal `imatrix` projection (`417 / 417 = 100.0%` empirical matrix wins across all 52 layers + LM head of `Muse-Glimmer-1.5-30B`).
3. **Theorem 6c — Exact KKT Lagrangian Bit-Exchange (`theorem6c_kkt_lagrangian_exchange`):** Upgrading any tensor with higher marginal distortion-per-byte slope $\rho_A > \rho_B$ by downgrading a lower-slope tensor strictly reduces total distortion at identical or smaller byte budget.
4. **Theorem 6d — $16\times$ GQA K/V Precision Dominance (`theorem6d_gqa_kv_dominance`):** Because GQA `attn_k`/`attn_v` tensors have $8\times$–$16\times$ fewer parameters than `attn_q`/`ffn_*` while multiplying directly into all attention heads across full context, upgrading all `104` `K/V` matrices to lossless `Q8_0` yields the highest distortion-per-byte return in the entire transformer.
5. **Theorem 6e — Cauchy–Schwarz AWQ Channel Gauge (`theorem6e_awq_cauchy_schwarz_dominance`):** Balancing activation scale against weight dynamic range via diagonal channel scaling $s_j$ strictly lowers weighted quantization distortion whenever channel curvatures vary (`27` confirmed layer wins on 30B).
6. **Theorem 6f — Exact `8,388,608`-Codeword `IQ3_XXS` Paired-Parity Optimality (`theorem6f_iq3_xxs_paired_parity_optimality`):** Extends Theorem 5c to the 4D-paired even-parity codebook of `IQ3_XXS`, proving exact global optimality in closed form.
7. **Theorem 6g — Seeded `(1+λ)`-EvoPress Monotonicity (`theorem6g_seeded_evopress_dominance`):** Seeding evolutionary bit search with the KKT optimum and enforcing elite retention guarantees monotone non-increasing proxy risk across generations — **conditioned on an uncorrupted proxy (see Pillar VII for the failure mode when `output.weight` is omitted from `imatrix`)**.

---

## Pillar VII — Pareto-Dominant SOTA Architecture & Mathematical Certainty Bounds
**Lean 4 Source:** [`formal/Pillar7_ParetoSOTA_Dominance.lean`](../formal/Pillar7_ParetoSOTA_Dominance.lean) · **10 theorems, `0 sorry`**

Formalizes the exact forensic root cause of `Nagi-Apex v1` (`85.21%` vs `Unsloth 86.55%`) and proves the deductive guarantees and honest finite-sample statistical bounds of **`Nagi-Apex v2`**:

1. **Theorem 7a — Allocation-Refinement Risk Decomposition & Zero-Allocation-Deficit (`theorem7a_zero_allocation_deficit_dominance`):** Decomposing total risk $R(A, Q) = R_{\text{alloc}}(A) + R_{\text{quant}}(A, Q)$ proves: (i) an allocation deficit $\Delta_{\text{alloc}} > \Delta_{\text{quant}}$ overrides even a `417/417` quantizer win (exact mechanism of `Nagi-Apex v1` on `fineweb`); (ii) initializing directly on the SOTA allocation $A_U$ sets $\Delta_{\text{alloc}} = 0$, so **any** positive quantizer refinement gain guarantees strict total risk dominance.
2. **Theorem 7b — Early-Layer Residual Compounding Asymmetry (`theorem7b_early_layer_compounding_asymmetry`):** By Bernoulli's inequality in an ordered field, an early-layer perturbation $\delta > 0$ at layer $\ell$ traversing $k = L - \ell$ residual layers with per-layer Lipschitz gain $(1 + \kappa)$ compounds by at least $(1 + k\kappa)\delta \le (1 + \kappa)^k \delta$, proving why 2-bit `IQ2_XXS` assignments on `blk.0..3` inflict unrecoverable broad-knowledge (`fineweb`) KL penalties.
3. **Theorem 7c — Non-Pareto Cross-Domain Mixture Failure (`theorem7c_mixture_tradeoff_failure_criterion`):** Whenever general-knowledge degradation $d_g$ weighted by $(1 - \rho)$ exceeds specialized rollout gain $d_s$ weighted by $\rho$, true test-distribution risk rises despite lower aggregate validation KL.
4. **Theorem 7d — Universal 3-Domain Simplex Pareto Dominance (`theorem7d_pareto_universal_mixture`):** If candidate $W_{\text{v2}}$ strictly lowers KL (and Top-1 Flip) on **all three** held-out domains (`fineweb`, `code`, `math_science`), then $W_{\text{v2}}$ strictly dominates $W_U$ on **every unknown convex test mixture** $(w_1, w_2, w_3) \in \Delta^2$ ($w_i \ge 0, \sum w_i = 1$).
5. **Theorem 7e — Composed Pareto-Gated Pipeline Monotone Safety (`theorem7e_pareto_pipeline_monotone_safety`):** Composing a strictly Pareto-improving Stage 3 (`QEP+AWQ+LDLQ` on $A_U + \text{K/V Q8\_0}$) with a Pareto-backtracked Stage 4 (`Post-RCO M-OPKL`) guarantees zero per-domain regression and strict universal simplex dominance end-to-end.
6. **Theorem 7f — Orthogonal 4-Factor Multiplicative Error Budget (`theorem7f_multiplicative_error_budget`):** Four independent contraction factors $r_1, r_2, r_3, r_4 \in (0, 1)$ (Block-LDLQ, Pareto-gated QEP, lossless `Q8_0` K/V + AWQ gauge, High-SNR Post-RCO) compound strictly multiplicatively: $(r_1 r_2 r_3 r_4) L_0 < r_1 L_0 < L_0$.
7. **Theorem 7g — Greedy Multi-Step Trajectory Survival Strict Monotonicity (`theorem7g_trajectory_survival_strict_monotonicity`):** Strictly lowering token argmax flip probability $p_{\text{v2}} < p_U \le 1$ strictly increases $K$-step greedy chain survival $(1 - p_{\text{v2}})^K > (1 - p_U)^K$ by at least $(p_U - p_{\text{v2}}) K (1 - p_U)^{K-1} > 0$.
8. **Theorem 7h — Algebraic One-Sided Cantelli Finite-Sample Win-Probability Bound (`theorem7h_cantelli_finite_sample_win_bound`):** Honestly separates deductive theorem certainty from finite-sample discrete benchmark variance: under paired variance $\sigma^2 = d/N$ and true accuracy margin $\Delta > 0$, the distribution-free failure probability ceiling $\sigma^2 / (\sigma^2 + \Delta^2)$ strictly decreases both as true margin $\Delta$ grows and as benchmark sample size $N$ grows.
9. **Theorems 7i–7j (`QField.qfield_pareto_sota_nonvacuity_certified`, `concrete_nagi_apex_v2_30b_witnesses`):** Exact rational non-vacuity certification of universal simplex dominance and zero-axiom numerical verification of the 30B `Nagi-Apex v1 → v2` error budget and survival witnesses.

---

## Theorem Registry Summary

| Pillar | Lean 4 Module | Theorems | `sorry` | Custom Axioms | Primary Domain |
|---|---|---:|---:|---:|---|
| **I** | `formal/Pillar1_RateDistortion_LUT.lean` | 30 | 0 | 0 | Rate-distortion, mirror LUTs, Hadamard, GPTQ-EM, NEON |
| **II** | `formal/Pillar2_Calibration_EBMoE.lean` | 16 | 0 | 0 | Empirical-Bayes MoE fusion, GGUF quotient, router margin |
| **III** | `formal/Pillar3_PostRCO_Horizon_Gauge.lean` | 15 | 0 | 0 | Hybrid-SSM horizon, 15-format homogeneity, STE, W2A16 paradox |
| **IV** | `formal/Pillar4_SOTA_Breakthrough_T1_T4.lean` | 11 | 0 | 0 | KKT embedding exchange, angular floor, IQ2_S/IQ3_S, M-OPKL |
| **V** | `formal/Pillar5_Polyak_Discrete_Descent.lean` | 8 | 0 | 0 | Polyak discrete descent, $4L_0$ overshoot, IQ2_XXS parity, SNR wall |
| **VI** | `formal/Pillar6_NagiApex_QEP_KKT.lean` | 9 | 0 | 0 | Damped QEP, Schur LDLQ, KKT exchange, 16× GQA K/V, AWQ, IQ3_XXS |
| **VII** | `formal/Pillar7_ParetoSOTA_Dominance.lean` | 10 | 0 | 0 | Zero allocation deficit, early-layer compounding, universal Pareto, Cantelli |
| **Total** | **7 self-contained Lean 4.37.1 files** | **99** | **0** | **0** | **Cohesive end-to-end quantization science** |
