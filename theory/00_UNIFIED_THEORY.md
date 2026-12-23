# Unified Mathematical Theory of Sub-4-Bit LLM Quantization

> **Formal Verification Guarantee:** Every named theorem below is machine-checked in pure Lean 4 (`v4.37.1`, zero Mathlib dependencies, `0 sorry`, zero custom axioms, explicit rational `QField` non-vacuity witnesses) inside [`formal/`](../formal/).

---

## Architecture of the Body of Knowledge

Our theory unifies five mathematical pillars that govern extreme weight-only LLM quantization (`1.5 – 3.5 bpw`) from single-weight information theory up to 52-layer 30B flagship inference:

```
  Pillar I: Rate-Distortion & LUT Geometry           (30 Lean 4 theorems)
      ↓  Why non-uniform / mirrored / sub-block lattices dominate scalar grids
  Pillar II: Calibration Statistics & Sparse MoE     (16 Lean 4 theorems)
      ↓  How finite calibration samples skew importance & starve cold experts
  Pillar III: Deep Horizon & Gauge Invariance        (15 Lean 4 theorems)
      ↓  Why layer-wise PTQ fails at depth and why FP32 RMSNorms shield W2A16
  Pillar IV: SOTA Breakthrough Mechanics (T1–T4)     (11 Lean 4 theorems)
      ↓  Embedding-vs-depth KKT, angular floors, closed-form IQ2_S/IQ3_S, Top-2 margin
  Pillar V: Polyak Discrete Descent & SNR Limits     (8 Lean 4 theorems)
      ↓  Why naive STE explodes, exact Polyak descent, parity optimality, SNR ceiling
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

## Theorem Registry Summary

| Pillar | Lean 4 Module | Theorems | `sorry` | Custom Axioms | Primary Domain |
|---|---|---:|---:|---:|---|
| **I** | `formal/Pillar1_RateDistortion_LUT.lean` | 30 | 0 | 0 | Rate-distortion, mirror LUTs, Hadamard, GPTQ-EM, NEON |
| **II** | `formal/Pillar2_Calibration_EBMoE.lean` | 16 | 0 | 0 | Empirical-Bayes MoE fusion, GGUF quotient, router margin |
| **III** | `formal/Pillar3_PostRCO_Horizon_Gauge.lean` | 15 | 0 | 0 | Hybrid-SSM horizon, 13-format homogeneity, STE, W2A16 paradox |
| **IV** | `formal/Pillar4_SOTA_Breakthrough_T1_T4.lean` | 11 | 0 | 0 | KKT embedding exchange, angular floor, IQ2_S/IQ3_S, M-OPKL |
| **V** | `formal/Pillar5_Polyak_Discrete_Descent.lean` | 8 | 0 | 0 | Polyak discrete descent, $4L_0$ overshoot, IQ2_XXS parity, SNR wall |
| **Total** | **5 self-contained Lean 4.37.1 files** | **80** | **0** | **0** | **Cohesive end-to-end quantization science** |
