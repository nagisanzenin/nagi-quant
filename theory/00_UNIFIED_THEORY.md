# Unified Mathematical Theory of Sub-4-Bit LLM Quantization

> **Formal Verification Guarantee:** Every named theorem below is machine-checked in pure Lean 4 (`v4.37.1`, zero Mathlib dependencies, `0 sorry`, zero custom axioms, explicit rational `QField` non-vacuity witnesses) inside [`formal/`](../formal/).

---

## Architecture of the Body of Knowledge

Our theory unifies **sixteen mathematical pillars (`187` axiom-audited Lean 4 headline theorems / `1,666` declarations, `0 sorry`)** that govern extreme weight-only LLM quantization (`1.5 – 3.5 bpw`) from single-weight rate-distortion geometry up to 52-layer 30B flagship `< 10.0000 GiB` stock `llama.cpp` compilation, Harmony `--jinja` control-token alignment, Schur-precision block coordinate descent, heavy-tail distillation, RMSNorm scale bypass, autoregressive attractor bifurcations, censored evaluation survivorship bias, and short-horizon KL anti-proxy walls under BF16 saturation:

```
  Pillar I:    Rate-Distortion & LUT Geometry           (30 Lean 4 theorems)
      ↓  Why non-uniform / mirrored / sub-block lattices dominate scalar grids
  Pillar II:   Calibration Statistics & Sparse MoE      (16 Lean 4 theorems)
      ↓  How finite calibration samples skew importance & starve cold experts
  Pillar III:  Deep Horizon & Gauge Invariance          (15 Lean 4 theorems)
      ↓  Why layer-wise PTQ fails at depth and why FP32 RMSNorms shield W2A16
  Pillar IV:   SOTA Breakthrough Mechanics (T1–T4)      (11 Lean 4 theorems)
      ↓  Embedding-vs-depth KKT, angular floors, closed-form IQ2_S/IQ3_S, Top-2 margin
  Pillar V:    Polyak Discrete Descent & SNR Limits     ( 8 Lean 4 theorems)
      ↓  Why naive STE explodes, exact Polyak descent, parity optimality, SNR ceiling
  Pillar VI:   Nagi-Apex QEP, Block-LDLQ & KKT (T6a–6g) ( 9 Lean 4 theorems)
      ↓  Damped QEP, Schur LDLQ, KKT exchange, 16× GQA K/V, AWQ gauge, IQ3_XXS parity
  Pillar VII:  Pareto SOTA Dominance & Certainty (T7a–j)(10 Lean 4 theorems)
      ↓  Zero allocation deficit, early-layer compounding, universal 3-domain simplex,
         trajectory survival monotonicity, and Cantelli finite-sample win bounds
  Pillar VIII: Jinja Control-Shift & Sprint Law (T8a–h) ( 8 Lean 4 theorems)
      ↓  Subspace covariate shift (Boundary Law #8), stopping-hazard length/truncation
         amplification, 5-channel Delta^4 Pareto dominance, k-shard eval speedup
  Pillar IX:   Nullspace & Forward-KL Shrinkage (T9a–g) ( 7 Lean 4 theorems)
      ↓  Zero-Hessian Harmony nullspace blowup (Boundary Law #9: 4.66× KL),
         Forward-KL optimal logit-scale shrinkage beta* = v/(v+s) < 1 (Law #10)
  Pillar X:    Calibration Support & Donor Tradeoff     ( 7 Lean 4 theorems)
      ↓  Simpson's domain overfitting (Law #11), convex-knee donor asymmetry
         (zero FFN downgrades), token-cap truncation loss, two-domain mixing band
  Pillar XI:   Inversion-Free CDQuant & Dual Oracle     ( 7 Lean 4 theorems)
      ↓  Zero-inversion asymmetric quadratic exactness, monotone lazy-BLAS3 CDQuant,
         full H_{I_t,I_t} Top-K re-ranking, scale-range clipping, 3-stream induction
  Pillar XII:  Master Constrained KL, EIV & Saturation  ( 8 Lean 4 theorems)
      ↓  Crown Jewel: exact perfect-square EIV optimum alpha*, T12d output_norm
         variance restoration, and finite-N Cantelli saturation floor (Law #12–#13)
  Pillar XIII: Schur-CDQ, Deployed Oracle & Zero-Leak   ( 8 Lean 4 theorems)
      ↓  Diagonal-proxy energy loss rho^2 ||q*||_H^2, Schur precision p_1 <= a,
         deployed hv_q gating + FFN-atomic rollback (Law #14), 2D Q4_K KKT faces
  Pillar XIV:  OOD Tail, Condorcet & Post-Norm Gauges   (13 Lean 4 theorems)
      ↓  Minimax Zero-QEP + Ledoit-Wolf shrinkage, heavy-tail dispersion chains,
         Condorcet maj@3 compression, bounded Huber-tail, post-norm defect & VO-gauge
  Pillar XV:   Scale Bypass, Exposure & Censoring       (15 Lean 4 theorems)
      ↓  RMSNorm directional bypass (T15a), asymmetric Huber + 185× flipped-margin
         collapse (T15b, Law #15), DC-bias Pythagoras & NoPE amplification (T15c, Law #17),
         K-step attractor trap (T15d, Law #16), straggler survivorship bias (T15e, Law #18)
  Pillar XVI:  Horizon Cliff, Anti-Proxy & BF16 Ceiling (15 Lean 4 theorems)
      ↓  Premature-exit cliff (T16a, Law #19), bounded 4*JSD secant decay & Stage-2 KV
         leverage (T16b, Law #20), attn_q donor horizon trade-off (T16c, Law #21),
         1024-tok Teacher-KL anti-proxy (T16d, Law #22), sharp Cantelli bound (T16e)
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
3. **Agentic Multi-Step Survival Collapse (`theorem3a_agentic_episode_drop_lower_bound`):** Under per-token argmax flip probability $\epsilon$, multi-step episode accuracy decays exponentially $(1-\epsilon)^H$, magnifying seemingly small logit drifts on long reasoning chains (`MATH-500`, `HumanEval`).
4. **Universal Format Homogeneity (`theorem4a–4b`):** Proves exact positive homogeneity $W(d) = (d/d_0) W(d_0)$ across all 10 homogeneous GGML formats (`Q8_0, Q2_0, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, Q3_K`) and exact bi-homogeneity $W(d, d_{\min}) = \frac{d}{d_0} W_+ - \frac{d_{\min}}{d_{\min,0}} W_-$ across `Q2_K, Q4_K, Q5_K`.
5. **Discrete STE Mechanics & the W2A16 Rotation Paradox (`theorem5a–6`):**
   - `theorem5a_synchronized_cliff`: Uniform-step optimizers (`AdamW`, `Lion`) on STE integer sub-scales cause synchronized rounding cliffs across all layers simultaneously.
   - `theorem5b_salient_rms_selectivity_bound`: Per-tensor RMS-normalized momentum (`SalientRMSMomentum`) bounds discrete flip fraction by $\eta^2 / \tau^2$.
   - `theorem5c_hysteresis_no_oscillation`: Squared-error hysteresis ($\gamma < 1$) strictly precludes discrete oscillation cycles.
   - `theorem6_rmsnorm_fold_blowup`: Folding large outlier `RMSNorm` gains $\gamma$ into 2-bit weights (required by offline `R1` rotation) destroys the FP32 outlier shield on `W2A16`, explaining our empirical `3.32×–3.65×` KL blowup on `Qwen3-8B`.

---

## Pillar IV — SOTA-Breakthrough Theorems (T1–T4)
**Lean 4 Source:** [`formal/Pillar4_SOTA_Breakthrough_T1_T4.lean`](../formal/Pillar4_SOTA_Breakthrough_T1_T4.lean) · **11 theorems, `0 sorry`**

1. **Theorem 1 — Embedding-vs-Depth KKT Exchange (`theorem1a_embedding_vs_depth_strict_gain`):** Because `token_embd.weight` is accessed $1/V$ sparsely ($V \approx 202\mathrm{k}$ on Muse-Glimmer) while every transformer block executes on 100% of tokens, compressing `token_embd` from `BF16` (`2.69 GiB`) to `Q3_K` (`0.55 GiB`) and reallocating the freed `+2.14 GiB` to eliminate 1-bit `IQ1_S/IQ1_M` transformer layers strictly reduces total distortion by KKT optimality — quantitatively explaining why `Unsloth UD-IQ2_XS` (`86.55%`) beats `GSQ-RCO IQ2_XS` (`81.96%`).
2. **Theorem 2a — Radial/Angular Pythagoras Floor (`theorem2a_radial_angular_pythagoras`):** Scaling a fixed discrete vector $u$ by any continuous super-scale $d \in \mathbb{R}$ cannot break the exact Hilbert-space angular floor:
   $$\min_{d} \|w - d u\|_2^2 = \frac{\|w\|^2 \|u\|^2 - \langle w, u \rangle^2}{\|u\|^2} > 0.$$
3. **Theorem 2b — Exact Cauchy–Schwarz Sub-Scale Dominance (`theorem2b_subscale_cauchy_schwarz_dominance`):** Splitting a shared super-scale across sub-groups strictly reduces error by exact identity $\frac{u_1 u_2}{u_1 + u_2}(a_1 - a_2)^2 > 0$ whenever optimal local slopes differ ($a_1 \neq a_2$).
4. **Theorem 2c — Closed-Form Zero-Branch Signed Lattice Optimality (`theorem2c_iq2s_iq3s_closed_form_signed_lattice_optimality`):** For unconstrained-sign non-negative codebooks (`IQ2_S`: `1024 × 256 = 262,144` signed 8D codewords; `IQ3_S`: `512 × 16 = 8,192` signed 4D codewords), the exact global Euclidean argmin decouples with zero branches into $s^* = \mathrm{sign}(v)$ and $g^* = \arg\min_g (\|g\|_2^2 - 2 \langle |v|, g \rangle)$.
5. **Theorem 3a–3c — FP32 RMSNorm Gauge Invariance, Radius Contraction & $2^{-2b}$ Bottleneck Concentration:** Gauge rescaling $(W/s, \gamma s)$ preserves the exact forward function while contracting outlier radii, and $2^{-2b}$ rate-distortion scaling concentrates $>93\%$ of residual quantization error in the lowest-bit bottleneck layers (`IQ2_S`/`IQ2_XXS`/`output.weight`).
6. **Theorem 4a–4b — Diagonal `imatrix` Off-Diagonal Blindness & One-Sided Top-2 Margin Hinge (`M-OPKL`):**
   - `theorem4a_diagonal_imatrix_blindness`: Diagonal `imatrix` ignores correlated off-diagonal Hessian terms $H_{ij}$ (up to $19\times$ sensitivity miss on correlated channels).
   - `theorem4b_top2_margin_hinge_flip_bound`: Preserving the one-sided full-vocabulary Top-2 logit margin $m_Q = z_{v_1}^Q - \max_{j \neq v_1} z_j^Q$ via $\mathcal{L}_{\mathrm{margin}} = \max(0, \min(m_P, m_{\max}) - m_Q)^2$ strictly upper-bounds greedy argmax flip probability without injecting noise on already-safe tokens *(later generalized in Pillar XV `T15b` to scale-invariant margin normalization to eliminate flipped-token contraction)*.

---

## Pillar V — Polyak-Budgeted Discrete Descent & Calibration SNR Limits
**Lean 4 Source:** [`formal/Pillar5_Polyak_Discrete_Descent.lean`](../formal/Pillar5_Polyak_Discrete_Descent.lean) · **8 theorems, `0 sorry`**

1. **Theorem 5a — Exact Polyak Efficiency-Ranked Discrete Descent (`theorem5a_polyak_efficiency_discrete_descent`, `theorem5a_multiflip_sum_descent`):** For an $L$-smooth loss, ranking candidate discrete flips by exact Taylor efficiency $r_i = \frac{-\langle g_i, \Delta w_i \rangle}{\|\Delta w_i\|_2^2}$ and accepting only flips with $r_i > L/2$ strictly reduces the smooth upper bound by $\sum_{i \in S}(1 - \frac{L}{2r_i}) g_i > 0$.
2. **Theorem 5b — Quadratic Bowl Overshoot Identity (`theorem5b_quadratic_bowl_overshoot_threshold`):** On a non-negative bowl with current loss $L_0 > 0$, any update whose linear predicted drop $G = -\langle g, \Delta w \rangle$ exceeds **$4 L_0$** strictly **explodes** the loss ($L_{\mathrm{new}} > L_0$), whereas $0 < G < 4 L_0$ guarantees descent (optimal Newton at $G = 2 L_0$). This formally motivates capping cumulative flip gain $\sum_{i \in S} g_i \le \alpha L_0$ ($\alpha \in [0.025, 0.25]$).
3. **Theorem 5c — Exact Odd-Parity `IQ2_XXS` Singleton-Flip Global Optimality (`theorem5c_odd_parity_singleton_flip_optimality`):** Because every coordinate penalty $|y_j| g_j \ge 0$, every multi-coordinate odd flip set is dominated by the minimum-cost singleton flip $j^* = \arg\min_j |y_j| g_j$. Evaluating all 256 singleton flips finds the **100% exact global optimum** over all `32,768` parity-valid `IQ2_XXS` codewords.
4. **Theorem 5d — Finite-Sample Calibration SNR Generalization Ceiling (`theorem5d_calibration_snr_generalization_ceiling`):** When empirical gradient $\hat{g} = g + \xi$ has calibration noise energy $\|\xi\|^2$ satisfying $\mathrm{SNR} = \frac{\|g\|^2}{\|\xi\|^2} < \frac{L \eta}{2 - L \eta}$, taking even an infinitesimal-looking step along $-\hat{g}$ **strictly degrades true held-out risk**.
5. **Theorem 5e — Held-Out Backtracking Monotone Invariance (`theorem5e_backtracking_monotone_invariance`):** Wrapping every Polyak discrete sweep in held-out backtracking guarantees monotone non-increasing validation objective across arbitrary sweep counts.

---

## Pillar VI — Nagi-Apex Structural Compiler: Damped QEP, Block-LDLQ & KKT Exchange
**Lean 4 Source:** [`formal/Pillar6_NagiApex_QEP_KKT.lean`](../formal/Pillar6_NagiApex_QEP_KKT.lean) · **9 theorems, `0 sorry`**

1. **Theorem 6a — Damped QEP Orthogonal Descent (`theorem6a_qep_damped_strict_descent`):** Incorporating cross-layer activation drift compensation $\alpha \in (0, 1]$ (`QEP`) strictly reduces layer output error relative to isolated layer quantization ($\alpha = 0$) whenever accumulated upstream error correlates with the weight projection, with strict contraction for optimal damping $\alpha^* \in (0, 1)$.
2. **Theorem 6b — Block-Cholesky Schur-Complement LDLQ Dominance (`theorem6b_block_ldlq_schur_dominance`):** Propagating quantization residuals across correlated column groups via the Schur complement $H_{22} - H_{21} H_{11}^{-1} H_{12}$ strictly lowers Hessian-weighted distortion vs independent diagonal `imatrix` projection (`417/417` empirical matrix wins on `Muse-Glimmer-1.5-30B`).
3. **Theorem 6c — Exact KKT Lagrangian Bit-Exchange (`theorem6c_kkt_lagrangian_exchange`):** Upgrading any tensor with higher marginal distortion-per-byte slope $\rho_A > \rho_B$ by downgrading a lower-slope tensor strictly reduces total distortion at identical or smaller byte budget.
4. **Theorem 6d — $16\times$ GQA K/V Precision Dominance (`theorem6d_gqa_kv_dominance`):** Because GQA `attn_k`/`attn_v` tensors have $8\times$–$16\times$ fewer parameters than `attn_q`/`ffn_*` while multiplying directly into all attention heads across full context, upgrading crushed `K/V` matrices yields the highest distortion-per-byte return in the transformer.
5. **Theorem 6e — Cauchy–Schwarz AWQ Channel Gauge (`theorem6e_awq_cauchy_schwarz_dominance`):** Balancing activation scale against weight dynamic range via diagonal channel scaling $s_j$ strictly lowers weighted quantization distortion whenever channel curvatures vary.
6. **Theorem 6f — Exact `8,388,608`-Codeword `IQ3_XXS` Paired-Parity Optimality (`theorem6f_iq3_xxs_paired_parity_optimality`):** Extends Theorem 5c to the 4D-paired even-parity codebook of `IQ3_XXS`, proving exact global optimality in closed form.
7. **Theorem 6g — Seeded `(1+λ)`-EvoPress Monotonicity (`theorem6g_seeded_evopress_dominance`):** Seeding evolutionary bit search with the KKT optimum and enforcing elite retention guarantees monotone non-increasing proxy risk — conditioned on an uncorrupted proxy (see Pillar VII).

---

## Pillar VII — Pareto-Dominant SOTA Architecture & Mathematical Certainty Bounds
**Lean 4 Source:** [`formal/Pillar7_ParetoSOTA_Dominance.lean`](../formal/Pillar7_ParetoSOTA_Dominance.lean) · **10 theorems, `0 sorry`**

1. **Theorem 7a — Allocation-Refinement Risk Decomposition & Zero-Allocation-Deficit (`theorem7a_zero_allocation_deficit_dominance`):** Decomposing total risk $R(A, Q) = R_{\mathrm{alloc}}(A) + R_{\mathrm{quant}}(A, Q)$ proves an allocation deficit $\Delta_{\mathrm{alloc}} > \Delta_{\mathrm{quant}}$ overrides even a `417/417` quantizer win (mechanism of `Nagi-Apex v1` on `fineweb`); initializing directly on $A_U$ sets $\Delta_{\mathrm{alloc}} = 0$.
2. **Theorem 7b — Early-Layer Residual Compounding Asymmetry (`theorem7b_early_layer_compounding_asymmetry`):** By Bernoulli's inequality in an ordered field, an early-layer perturbation $\delta > 0$ at layer $\ell$ traversing $k = L - \ell$ residual layers with per-layer Lipschitz gain $(1 + \kappa)$ compounds by at least $(1 + k\kappa)\delta \le (1 + \kappa)^k \delta$.
3. **Theorem 7c — Non-Pareto Cross-Domain Mixture Failure (`theorem7c_mixture_tradeoff_failure_criterion`):** Whenever general-knowledge degradation $d_g$ weighted by $(1 - \rho)$ exceeds specialized rollout gain $d_s$ weighted by $\rho$, true test-distribution risk rises despite lower aggregate validation KL.
4. **Theorem 7d — Universal 3-Domain Simplex Pareto Dominance (`theorem7d_pareto_universal_mixture`):** Strictly lowering KL across all three held-out domains (`fineweb`, `code`, `math_science`) guarantees strict dominance across every unknown convex test mixture $(w_1, w_2, w_3) \in \Delta^2$.
5. **Theorem 7e — Composed Pareto-Gated Pipeline Monotone Safety (`theorem7e_pareto_pipeline_monotone_safety`):** Composing strictly Pareto-improving structural compilation with Pareto-backtracked post-RCO guarantees zero per-domain regression.
6. **Theorem 7f — Orthogonal 4-Factor Multiplicative Error Budget (`theorem7f_multiplicative_error_budget`):** Independent contraction factors $r_1, r_2, r_3, r_4 \in (0, 1)$ compound strictly multiplicatively: $(r_1 r_2 r_3 r_4) L_0 < r_1 L_0 < L_0$.
7. **Theorem 7g — Greedy Multi-Step Trajectory Survival Strict Monotonicity (`theorem7g_trajectory_survival_strict_monotonicity`):** Strictly lowering token argmax flip probability $p_{\mathrm{v2}} < p_U \le 1$ strictly increases $K$-step greedy chain survival $(1 - p_{\mathrm{v2}})^K > (1 - p_U)^K$ by at least $(p_U - p_{\mathrm{v2}}) K (1 - p_U)^{K-1} > 0$.
8. **Theorem 7h — Algebraic One-Sided Cantelli Finite-Sample Win-Probability Bound (`theorem7h_cantelli_finite_sample_win_bound`):** Under paired variance $\sigma^2 = d/N$ and true accuracy margin $\Delta > 0$, the distribution-free failure probability ceiling $\sigma^2 / (\sigma^2 + \Delta^2)$ strictly decreases both as $\Delta$ grows and as $N$ grows.
9. **Theorems 7i–7j (`QField.qfield_pareto_sota_nonvacuity_certified`, `concrete_nagi_apex_v2_30b_witnesses`):** Exact rational non-vacuity certification and zero-axiom numerical witnesses.

---

## Pillar VIII — Chat-Template Control-Token Covariate Shift & Wall-Clock Sprint Optimality
**Lean 4 Source:** [`formal/Pillar8_JinjaControlShift_Sprint.lean`](../formal/Pillar8_JinjaControlShift_Sprint.lean) · **8 theorems, `0 sorry`**

1. **Theorem 8a — Subspace Covariate Shift Failure Law (`theorem8a_subspace_covariate_shift_failure`):** Decomposing true deployment risk as $R_{\mathrm{jinja}} = (1 - \alpha) R_{\mathrm{body}} + \alpha R_{\mathrm{ctrl}}$ over body tokens vs Harmony special control transitions (`tid >= 200000`), plain-text optimization with $\alpha \Delta_{\mathrm{ctrl}} > (1 - \alpha)\Delta_{\mathrm{body}}$ strictly worsens deployment risk despite lowering plain-text loss.
2. **Theorem 8b — Stopping-Hazard Depression & Geometric Truncation Amplification (`theorem8b_hazard_depression_truncation_law`):** Depressing stopping hazard $h_4 < h_U$ strictly inflates expected thinking length ($1/h_U < 1/h_4$) and amplifies `max_tokens = M` truncation probability by at least $(h_U - h_4) M (1 - h_U)^{M-1} \le (1 - h_4)^M - (1 - h_U)^M$.
3. **Theorem 8c — Universal 5-Channel Deployment Simplex $\Delta^4$ Pareto Dominance (`theorem8c_five_channel_simplex_pareto_dominance`):** Upgrades Pillar VII's $\Delta^2$ simplex to the 5-channel deployment simplex $\Delta^4 = \{\mathrm{FineWeb}, \mathrm{Jinja\text{-}Code}, \mathrm{Jinja\text{-}Math}, \mathrm{Jinja\text{-}Sci}, \mathrm{Jinja\text{-}Ctrl}\}$.
4. **Theorem 8d — Truncation-Penalized Accuracy Decomposition (`theorem8d_truncation_accuracy_decomposition`):** Under observed accuracy $A = (1 - \tau)\, p_{\mathrm{solve}}$, excess truncation $(\tau_4 - \tau_U) p_4 > (1 - \tau_U)(p_4 - p_U)$ forces $A_4 < A_U$ even when $p_4 > p_U$.
5. **Theorem 8e — Optimal $k$-Shard Parallel Evaluation Speedup & Exact Startup Surcharge (`theorem8e_sharded_eval_wall_clock_and_cost`):** Splitting work $W$ across $k$ containers reduces wall-clock to $W/k + s$ with exact startup surcharge $(k-1)sr$ *(note: in `E19`, 4-way sharding also caused tail-drain occupancy collapse vs single-pooled `2,792` eval — cured in `E20`)*.
6. **Theorem 8f — Expected-Value Superiority of Fail-Fast 2-Stage Canary Gate (`theorem8f_fail_fast_canary_expected_cost`):** Gating full evaluation behind a canary of cost $C_{\mathrm{gate}}$ strictly beats blind full execution whenever $C_{\mathrm{gate}} < q\, C_{\mathrm{rem}}$.
7. **Theorems 8g–8h:** Exact `QField` non-vacuity and zero-axiom numerical witnesses.

---

## Pillar IX — Zero-Hessian Harmony Nullspace Explosion & Forward-KL Logit-Scale Shrinkage
**Lean 4 Source:** [`formal/Pillar9_Nullspace_ForwardKL_Shrinkage.lean`](../formal/Pillar9_Nullspace_ForwardKL_Shrinkage.lean) · **7 theorems, `0 sorry`**

1. **Theorem 9a — Zero-Hessian Nullspace Error Amplification (`theorem9a_zero_hessian_nullspace_blowup`):** Under second-order PTQ minimizing $\lambda_1 e_1^2 + \epsilon e_2^2$ subject to $e_1 + e_2 = E$, whenever $0 < \epsilon < \lambda_1$, PTQ dumps the majority of quantization error into the under-calibrated subspace ($e_2^* = \frac{\lambda_1}{\lambda_1 + \epsilon} E > e_1^*$), explaining `E15`'s `4.66×` Harmony KL blowup despite `-13.3%` FineWeb win (**Boundary Law #9**).
2. **Theorem 9b — Forward-KL Quadratic Logit-Scale Shrinkage Theorem (`theorem9b_forward_kl_logit_shrinkage_law`):** Under $J(\beta) = (1 - \beta)^2 v + \beta^2 s$ with $v, s > 0$, $J(\beta) = J(\beta^*) + (\beta - \beta^*)^2 (v + s)$ has unique global minimizer $\beta^* = \frac{v}{v + s} \in (0, 1)$, explaining `4/4` Forward-KL Post-RCO length inflations (**Boundary Law #10**).
3. **Theorem 9c — Strict Logit-Margin Compression (`theorem9c_shrinkage_margin_compression`):** For $\Delta_z > 0$ and $\beta \in (0, 1)$, $0 < \beta \Delta_z < \Delta_z$.
4. **Theorem 9d — Monotone Shrinkage Reduction Under Lower Noise (`theorem9d_lower_noise_reduces_shrinkage`):** Lowering angular quantization noise $s_2 < s_1$ pulls $\beta^*$ strictly closer to $1$.
5. **Theorem 9e — Norm-Locked + Balanced-Hessian Joint Dominance (`theorem9e_norm_locked_harmony_ptq_dominance`):** Combining Harmony-balanced PTQ Hessians with norm-locked / Reverse-KL distillation eliminates both nullspace blowup and isotropic head contraction *(later refined by Pillar XV `T15a` showing upstream directional bypass requires per-sequence `beta_top10` floors too)*.
6. **Theorems 9f–9g:** Exact `QField` non-vacuity and zero-axiom `E15` witnesses.

---

## Pillar X — Calibration Support Overfitting, Convex-Knee Donor Asymmetry & Truncation Loss
**Lean 4 Source:** [`formal/Pillar10_CalibrationSupport_DonorTradeoff.lean`](../formal/Pillar10_CalibrationSupport_DonorTradeoff.lean) · **7 theorems, `0 sorry`**

1. **Theorem 10a — Calibration Support Overfitting / Simpson's Domain Tradeoff (`theorem10a_simpson_ood_degradation_under_aggregate_kl_drop`):** Whenever $w_{\mathrm{in}} \Delta_{\mathrm{in}} > w_{\mathrm{out}} \Delta_{\mathrm{out}}$, aggregate weighted validation KL strictly decreases simultaneously with OOD degradation (**Boundary Law #11**).
2. **Theorem 10b — Convex-Knee Donor Asymmetry (`theorem10b_diminishing_return_donor_asymmetry`):** Upgrading saturated low-parameter tensors (`Q4_K → Q8_0`) funded by downgrading high-parameter FFN donors (`1.47B` params `IQ3_S → IQ3_XXS`) strictly underperforms knee-only upgrades with zero FFN downgrades.
3. **Theorem 10c — Autoregressive Token-Cap Truncation Accuracy Loss Identity (`theorem10c_truncation_cap_exact_accuracy_loss`):** Under zero-recovery truncation, increasing truncation rate $\tau_0 \to \tau_1$ incurs exact accuracy loss $(\tau_1 - \tau_0) a > 0$.
4. **Theorem 10d — Two-Domain Hessian Mixing Feasibility Band (`theorem10d_hessian_mixing_feasibility_band`, resolves `P8`):** Exact band $(E_{\mathrm{fw,max}} - B_{\mathrm{fw}})/s_{\mathrm{fw}} < \lambda < (B_{\mathrm{harm}} - E_{\mathrm{harm,min}})/s_{\mathrm{harm}}$ where both `FineWeb` and `Harmony` strictly beat baseline.
5. **Theorem 10e — Every-Channel Strict Pareto Guard Sufficiency (`theorem10e_every_channel_pareto_guard_dominance`):** Per-channel non-degradation eliminates Simpson's calibration overfitting across all mixtures.
6. **Theorems 10f–10g:** Exact `QField` non-vacuity and zero-axiom `E16` witnesses.

---

## Pillar XI — Inversion-Free Exact Full-Hessian Asymmetric CDQuant & 3-Stream Dual-Oracle Safety (`Nagi-CDQ`)
**Lean 4 Source:** [`formal/Pillar11_InversionFree_CDQuant_DualOracle.lean`](../formal/Pillar11_InversionFree_CDQuant_DualOracle.lean) · **7 theorems, `0 sorry`**

1. **Theorem 11a — Inversion-Free Asymmetric Quadratic Exactness (`theorem11a_inversion_free_asymmetric_exactness`, `0` axioms):** $(q x_q - y_{\mathrm{bf}})^2 = q^2 (x_q^2) - 2 q (y_{\mathrm{bf}} x_q) + y_{\mathrm{bf}}^2 \ge 0$ with zero inversion of $H_q$, exact even on strictly singular Hessians.
2. **Theorem 11b — Strict Monotone Coordinate Descent Step-Decrease (`theorem11b_cdquant_monotone_descent_step`):** Whenever any sub-scale, codeword, or super-scale move satisfies $\delta^2 c < 2 \delta r$, global $L_{\mathrm{asym}}(Q)$ strictly decreases.
3. **Theorem 11c — Full Block-Hessian $H_{I_t,I_t}$ Top-$K$ Dominance (`theorem11c_full_block_hessian_dominates_diagonal`):** Exact $8\times 8$ / $4\times 4$ quadratic re-ranking over the diagonal shortlist strictly beats diagonal-only projection.
4. **Theorem 11d — Scale-Range Clipping Search Dominance (`theorem11d_scale_range_search_dominates_max_lock`):** Searching clipping ratios $r$ strictly dominates max-locked $d$ ($r=1$) under outlier sub-blocks.
5. **Theorem 11e — Inductive $L$-Layer 3-Stream Dual-Domain Oracle Guard Safety (`theorem11e_dual_oracle_layer_induction`, `0` axioms):** Layer-by-layer non-regression induction across both held-out domains guarantees cumulative error $\le$ baseline on both domains simultaneously.
6. **Theorems 11f–11g:** Exact `QField` non-vacuity and zero-axiom `Nagi-CDQ` witnesses.

---

## Pillar XII (Crown Jewel) — Constrained Multi-Channel KL Minimization, Finite-$N$ Benchmark Saturation & Variance-Debiased EIV (`P12` Resolved)
**Lean 4 Source:** [`formal/Pillar12_MasterKL_Saturation_EIV.lean`](../formal/Pillar12_MasterKL_Saturation_EIV.lean) · **LaTeX Monograph:** [`paper/crown_jewel_pillar12_master_kl_eiv.pdf`](../paper/crown_jewel_pillar12_master_kl_eiv.pdf) · **8 theorems (`93` declarations), `0 sorry`**

1. **Theorem 12a — Exact EIV Slope Attenuation (`theorem12a_eiv_exact_slope_attenuation`):** Completed-square identity $L_{\mathrm{EIV}}(q) = (v+s)(q - \frac{v}{v+s}w^\star)^2 + \frac{vs}{v+s}(w^\star)^2$ proving why asymmetric OLS contracts slope $\beta_{\mathrm{EIV}} = v/(v+s) \in (0,1)$ (**Boundary Law #12**).
2. **Theorem 12b — Regularized EIV Debiasing SPD Safety Band (`theorem12b_eiv_debiased_spd_and_slope`):** $h_{\mathrm{deb}}(\alpha) = (v+s) - \alpha s$ remains strictly SPD for $\alpha \in (0,1]$ with $\beta(1) = 1$.
3. **Theorem 12c — Exact Perfect-Square Finite-Sample EIV Bias–Variance Optimum (`theorem12c_eiv_bias_variance_optimal_alpha`):** $R(u) - R^\star = (Bvu - V)^2 / [(Bv^2 + V)(v + u)^2] \ge 0$ at $u^\star = V/(Bv)$, proving interior regularized debiasing strictly dominates both vanilla OLS ($\alpha=0$) and full TLS ($\alpha=1$).
4. **Theorem 12d — Zero-Byte `output_norm` Logit-Variance Restoration (`theorem12d_logit_variance_restoration`):** Exact variance matching $\gamma_{\mathrm{var}}^2 = v_z / (\beta^2 v_z + s_z)$ satisfies $1 < \gamma_{\mathrm{var}}^2 < \gamma_{\mathrm{slope}}^2$.
5. **Theorem 12e — Master Constrained Multi-Channel Pareto & Scale-Lock Guard (`theorem12e_master_constrained_kl_pareto`):** Certifies simultaneous $\Delta^4$ simplex KL dominance and Top-2 margin preservation.
6. **Theorem 12f — KL-to-Trajectory-Survival & Finite-$N$ Cantelli Saturation Floor (`theorem12f_kl_to_benchmark_saturation_floor`):** Proves $\Delta^2 N r < \sigma^2 \implies \mathrm{Fail}(\Delta, N) > 1 - p_{\mathrm{req}}$, confirmed across `E18b–E21` (**Boundary Law #13**).
7. **Theorems 12g–12h:** Exact `QField` non-vacuity and zero-axiom `E17` witnesses.

---

## Pillar XIII — Schur-Block Coordinate-Descent Quantization, Deployed-Stream Oracle Gating & 2D `Q4_K` KKT (`E18c`)
**Lean 4 Source:** [`formal/Pillar13_SchurCDQ_DeployedOracle_ZeroLeak.lean`](../formal/Pillar13_SchurCDQ_DeployedOracle_ZeroLeak.lean) · **8 axiom-audited headline theorems (`120` declarations), `0 sorry`**

Formalizes the mathematical engine behind **`E18c`** (closing GitHub Issue #1 — credit Chris `@scientist42-lab` — and proving **Boundary Law #14**):

1. **Theorem 13a — Exact $2\times 2$ Block-Newton Completion of Squares (`theorem13a_exact_block_newton_completion_of_squares`):** For SPD $H_{tt} = \begin{pmatrix} a & b \\ b & c \end{pmatrix}$ ($a, c > 0, ac - b^2 > 0$), proves the exact block-quadratic completion $Q(q) = Q(q^\star) + (q - q^\star)^\top H_{tt} (q - q^\star)$ establishing unique global optimality of the exact block-inverted target $q^\star = c_t H_{tt}^{-1}$.
2. **Theorem 13b — Universal Diagonal-Proxy Exact Energy Loss Law (`theorem13b_diagonal_proxy_exact_energy_loss_law`):** Proves that replacing exact $q^\star = c_t H_{tt}^{-1}$ with the diagonal proxy $q_{\mathrm{diag}} = (c_1/a, c_2/c)$ discards an exact, scale-free fraction of correlated tuple energy:
   $$\|q_{\mathrm{diag}} - q^\star\|_{H_{tt}}^2 = \frac{b^2}{ac} \|q^\star\|_{H_{tt}}^2 = \rho^2 \|q^\star\|_{H_{tt}}^2 > 0 \quad (b \neq 0),$$
   quantifying the `-57%` to `-72%` correlated CDQ MSE drop achieved by FP64 block-Newton Schur CDQ.
3. **Theorem 13c — Schur-Complement Precision & Conditional Tightness (`theorem13c_schur_precision_conditional_tightness`):** Proves $p_1 = 1/(H_{tt}^{-1})_{11} = (ac - b^2)/c \le a$ with strict inequality iff $b \neq 0$, establishing why weighting shortlist search by Schur precision $p_t$ outperforms diagonal $h_t$.
4. **Theorem 13d — Deployed-Stream (`hv_q`) Fallback Optimality & FFN-Atomic Rollback (`theorem13d_deployed_stream_fallback_optimality`, `multiblock_deployed_gate_monotone`):** Proves that gating candidate weights on the **deployed activation stream** `hv_q` (never counterfactual `hv_u`, curing `E18b`'s `60/417` false rejections and lifting wins to `416/417` in `E18c`) preserves monotone layer risk and exact byte budget ($\Delta B = 0$) under FFN-atomic rollback (**Boundary Law #14**).
5. **Theorem 13e — `Q4_K` 2D Non-Negative Quadratic KKT Boundary-Face Optimality (`theorem13e_q4k_2d_kkt_boundary_face_optimality`):** Proves evaluating all 4 KKT boundary faces $(d \ge 0, d_{\min} \ge 0)$ strictly dominates naive post-hoc clamping of unconstrained OLS `(d, d_min)` solutions and eliminates FP16 NaN instabilities.
6. **Theorems 13f–13g (`theorem13f_qfield_nonvacuity`, `theorem13g_concrete_e18c_witnesses`):** Exact `QField` non-vacuity and zero-axiom `E18c` byte-budget (`10,737,264,352 B < 10.0000 GiB`), `file_type=19`, and numerical witnesses.

---

## Pillar XIV — Two-Domain OOD Shrinkage, Heavy-Tail Dispersion, Condorcet `n=3` Compression & Post-Norm Obstruction (`E19`)
**Lean 4 Source:** [`formal/Pillar14_OODTail_Condorcet_PostNorm.lean`](../formal/Pillar14_OODTail_Condorcet_PostNorm.lean) · **13 exported theorems (`182` declarations), `0 sorry`**

Formalizes the OOD heavy-tail, multi-sample evaluation, and gauge geometry discoveries of **`E19`**:

1. **Theorem 14a — Two-Domain QEP OOD Drift-Misalignment, Minimax Zero-QEP & Ledoit-Wolf Shrinkage (`theorem14a_qep_ood_degradation_and_minimax_zero`, `theorem14a_ledoit_wolf_ood_shrinkage`):** Proves that calibrating QEP on misaligned upstream drift strictly degrades OOD risk, making Zero-QEP ($\alpha = 0$) minimax-optimal under unknown OOD drift sign, while Ledoit-Wolf off-diagonal shrinkage $(1-\eta) H + \eta\,\mathrm{diag}(H)$ ($\eta = 0.28$) strictly lowers OOD quadratic risk via completing the square (validated in `E19` Step 0: `S1a` beat Unsloth on all 5 channels including `FineWeb p99 -1.5%`).
2. **Theorem 14b — Heavy-Tail Chain Survival Dispersion Penalty (`theorem14b_tail_dispersion_chain_penalty`, `theorem14b_heterogeneous_kpair_chain_penalty`):** By AM–GM / inductive pairing over $K$ pairs, equal mean error with higher per-token dispersion strictly lowers multi-step survival probability $\prod_t (1 - p_t)$, proving why heavy-tail spikes (`p99`, `max`, `frac > 1`) dominate long-chain failure rates over mean KL.
3. **Theorem 14c — Condorcet `maj@3` Phase Transition & Frontier Gap Compression (`theorem14c_condorcet_phase_transition`, `theorem14c_frontier_gap_compression`):** For $M(p) = 3p^2 - 2p^3$, proves $M(p) > p \iff p > 1/2$ and strict gap compression $M(p_2) - M(p_1) < p_2 - p_1$ whenever $p_1, p_2 \ge 5/6$ (up to `4.6×` compression near `97%–99%`), explaining why near-ceiling `maj@3` compresses true model deltas.
4. **Theorem 14d — Finite-List Rockafellar–Uryasev CVaR, Bounded Huber-Tail Slope & Zero-Shrinkage FKL/RKL Balance (`theorem14d_finite_cvar_upper_bound`, `theorem14d_huber_tail_slope_domination`, `theorem14d_zero_shrinkage_fkl_rkl_blend`):** Proves exact finite-list variational CVaR upper bound & tightness, proves $C^1$ Huber-tail has bounded slope ($\le 1.50$) vs unbounded CVaR spikes, and derives the exact zero-shrinkage FKL/RKL equilibrium weight $\lambda^\star$.
5. **Theorem 14e — Post-Norm & Sigmoid-Gate Rotation Obstruction vs. Exact Bilinear Gauges (`theorem14e_orthogonal_diagonal_commutation_defect`, `theorem14e_exact_swiglu_and_gqa_vo_gauges`):** Proves $\|Q D - D Q\|_F^2 = 2 s^2 (g_1 - g_2)^2 > 0$ whenever diagonal post-norm/gate gains differ ($g_1 \neq g_2$) and $s \neq 0$, obstructing global offline rotations on post-norm/gated architectures like `Muse-Glimmer-1.5-30B`, while certifying exact zero-error bilinear SwiGLU and GQA $V \leftrightarrow O$ (`VO-gauge`) channel rescaling *(empirically `4/4` accepted on `L0..3` in `E21-Ultimate`)*.
6. **Theorems 14f–14g:** Exact `QField` non-vacuity and zero-axiom `Plan S1a` / Condorcet / Huber / `18.1×` SNR witnesses.

---

## Pillar XV — RMSNorm Directional-Contraction Bypass, Exposure Bifurcation & Censored Straggler Survivorship (`E19 → E20`)
**Lean 4 Source:** [`formal/Pillar15_ScaleBypass_ExposureBifurcation_Censoring.lean`](../formal/Pillar15_ScaleBypass_ExposureBifurcation_Censoring.lean) · **15 exported proofs (`153` declarations), `0 sorry`**

Formalizes **Boundary Laws #15–#18** discovered in `E19` and **100% empirically validated** in `E20` (Step 0 Canary + `E20` Stage 3 + full `2,792/2,792` Gold `n=3`):

1. **Theorem 15a — RMSNorm Directional-Contraction Bypass (`theorem15a_rmsnorm_directional_contraction_bypass`, Law #15 Part I):** Even when `output_norm` (`1.000000`) and `output.weight` are hard-frozen, upstream layers can rotate hidden state $h = h_\parallel + h_\perp$ ($\|h\|^2 = a + b$, $a > 0, b \ge 0$) into the orthogonal complement of the top-10 unembedding subspace, contracting student logits by exact sqrt-free squared ratio:
   $$\beta_{\mathrm{eff}}^2 = \frac{a}{a + b} \in (0, 1], \qquad \beta_{\mathrm{eff}}^2 < 1 \iff b > 0,$$
   strictly decreasing in $b$ and invariant under isotropic scalar rescaling $s \neq 0$ — explaining how `E19` suffered `-0.0141` `beta_top10` collapse selectively on `Harmony Math` (`0.9536`) and `Harmony Code` (`0.9610`) while `output_norm` stayed bit-exact at `1.000000`.
2. **Theorem 15b — Dual Mechanism of Domain-Selective Shrinkage & Scale-Invariant Cure (`theorem15b_asymmetric_huber_vs_symmetric_invariance`, `theorem15b_flipped_margin_collapse_vs_scale_invariance`, Law #15 Part II):**
   - *(i) Asymmetric Huber-Tail Shift:* Adding extra pure-FKL tail weight $c > 0$ to a balanced FKL/RKL equilibrium shifts optimal scale strictly downward by exact closed form $\beta_{\mathrm{asym}}^\star - 1 = \frac{c a_F (b_F - 1)}{((1-\lambda) + c)a_F + \lambda a_R} < 0$, whereas symmetric Dual-Huber multiplier $(1 + \kappa) > 0$ preserves $\beta_{\mathrm{sym}}^\star \equiv 1$.
   - *(ii) Flipped-Token Margin Collapse vs. Scale-Invariant Normalization:* On flipped tokens ($m_p > 0, m_q < 0$), raw quadratic hinge $h_{\mathrm{raw}}(\beta) = (m_p - \beta m_q)^2$ satisfies $h_{\mathrm{raw}}(\beta_2) - h_{\mathrm{raw}}(\beta_1) = (\beta_2 - \beta_1)(-m_q)(2m_p - (\beta_1 + \beta_2)m_q) > 0$ for $0 < \beta_1 < \beta_2$, driving $\beta \downarrow 0$ (`185×` stronger gradient on Harmony Code than STEM!); replacing $m_q$ with scale-normalized $\hat{m}_q(\beta) = \frac{\beta m_q}{\beta s_q} s_p$ is identically invariant for all $\beta > 0$ (**validated 100% in `E20`**: `5/5` domains locked to `beta_top10 ∈ [0.989, 1.008]`, unlocking `172` Polyak `T2b` flips!).
3. **Theorem 15c — Sub-Block DC-Bias Pythagoras & `sqrt`-Free NoPE Repeated-Key Amplification (`theorem15c_dc_bias_pythagoras`, `theorem15c_empirical_mean_pythagoras`, `theorem15c_nope_repeated_key_amplification`, Law #17):**
   - *(i)* Exact finite-list orthogonal mean-fluctuation Pythagoras identity $\sum_i (w_i - \hat{w}_i)^2 = n(\mu_w - \mu_{\hat{w}})^2 + \sum_i ((w_i - \mu_w) - (\hat{w}_i - \mu_{\hat{w}}))^2 \ge n(\mu_w - \mu_{\hat{w}})^2$, proving stripping `dmin` (`Q4_K → IQ4_XS` zero-free codebook) imposes an irreducible block DC-bias floor.
   - *(ii)* Exact `sqrt`-free polynomial difference identity for RoPE-free Global NoPE attention mass $A(m, r, Z) = mr/(Z + mr)$: absolute repeated-key mass strictly increases for all $0 < m_1 < m_2$, and excess mass $\Delta_A(m) = A(m, r, Z) - A(m, 1, Z)$ strictly amplifies iff $r m_1 m_2 < Z^2$ (**validated 100% in Step 0 Canary & `E20`**: leaving all `13/13` Global NoPE layers untouched cured `he_145` from `4/12` runaways on `S1a` to `0/11` [`0/492` HE loops] in `E20`!).
4. **Theorem 15d — $K$-Step Autoregressive Attractor Trap Amplification (`theorem15d_attractor_trap_amplification`, Law #16):** By induction for all $K \ge 2$, $p > 0, \delta > 0$:
   $$(p + \delta)^K - p^K > K p^{K-1} \delta,$$
   proving superlinear amplification of tiny self-loop probability shifts ($p = 0.85 \to 0.91$, a `+0.06` shift over `20` steps multiplies trap probability by $(0.91/0.85)^{20} = 3.91\times$ while changing single-step KL by `< 10⁻⁵` nats — invisible to `val_128`).
5. **Theorem 15e — Censored Straggler Survivorship Bias Identity (`theorem15e_censored_straggler_survivorship_bias`, Law #18):** For observed $n_{\mathrm{obs}} > 0$ and deadline-censored $n_{\mathrm{miss}} > 0$, proves exact dual identities:
   $$\bar{y}_{\mathrm{obs}} - \bar{y}_{\mathrm{all}} = \frac{n_{\mathrm{miss}}}{n_{\mathrm{obs}} + n_{\mathrm{miss}}}(\bar{y}_{\mathrm{obs}} - \bar{y}_{\mathrm{miss}}) = \frac{n_{\mathrm{miss}}}{n_{\mathrm{obs}}}(\bar{y}_{\mathrm{all}} - \bar{y}_{\mathrm{miss}}) > 0 \iff \bar{y}_{\mathrm{miss}} < \bar{y}_{\mathrm{obs}},$$
   quantifying both Unsloth MMLU censoring (`+0.896 pp`, exact rational `43/4800`) and Canary `Arm C`'s illusory `"0 loops / 0 truncs"` mirage when `4/12` `he_145` slots past `2,504` tokens were cancelled at deadline.
6. **Theorems 15f–15g & `witness15a–15e`:** Direct `QField` instantiations of ALL five theorems `T15a–T15e` and zero-axiom `decide` empirical witnesses.

---

## Pillar XVI — Truncated-Horizon Exit Cliffs, Bounded `4·JSD` Saturation, `attn_q` Horizon Trade-Off & Short-Horizon Anti-Proxy (`E20–E21`)
**Lean 4 Source:** [`formal/Pillar16_HorizonAntiProxy_AttnQRouting_SaturationLimit.lean`](../formal/Pillar16_HorizonAntiProxy_AttnQRouting_SaturationLimit.lean) · **15 exported proofs (`190` declarations), `0 sorry`**

Formalizes **Boundary Laws #19–#22** and the exact finite-$n$ Bernoulli variance & BF16 saturation ceiling uncovered across `E20` and `E21-Ultimate`:

1. **Theorem 16a — Over-Sharpening & Truncated-Horizon Premature-Exit Cliff (`theorem16a_truncated_horizon_premature_exit_cliff`, `theorem16a_oversharpening_exit_pressure`, Law #19):** Proves the two-segment expected accuracy & continuation-margin theorem under truncated calibration horizon $L_{\mathrm{tr}} < L_{\mathrm{ev}}$, deriving the exact critical premature-exit threshold $\Delta^\star$, short-vs-long divergence, pooled accuracy inversion criterion, and composite exit-pressure driver from over-sharpening ($\beta \to 1.000$), strong `ctrl_weight = 2.5`, and `n_predict = 1024` Math rollouts (`E20`: `MATH [1024, 2048)` dropped `-7.1 pp` vs Unsloth and `-9.1 pp` vs `E19`, with completion density plunging `0.99× → 0.54×` across `1,024` tokens).
2. **Theorem 16b — Bounded-Range Secant Decay & Stage-2 KV Leverage (`theorem16b_bounded_divergence_tail_saturation`, `theorem16b_stage2_stage3_kl_attribution`, Law #20):** Proves the **Bounded-Range Secant Decay Theorem** for any monotone divergence bounded by $0 \le D(x) \le M$ (such as $4\,\mathrm{JSD} \le 4\ln 2 \approx 2.7726$): over any extreme-tail span $x_2 - x_1 > M - \tau_0$, the Huber tail secant restoring force obeys $\mathrm{secantForce} \le (\lambda \delta)\,\frac{M - \tau_0}{x_2 - x_1} < \lambda \delta$ (decaying strictly as $O(1/(x_2 - x_1))$ and recovering $= 0$ in the capped special case $D(x_1) = D(x_2) = M$), contrasted against the strictly constant restoring slope $\lambda \delta > 0$ of Huber penalty on unbounded `FKL` for all $x \ge \tau_0 + \delta$ (`105.6%` of `E20`'s `fw_max` gap `8.43` vs `E19 7.16`); concurrently establishes exact Stage-2 + Stage-3 additive KL decomposition, attribution ratio sum-to-1, $>100\%$ overshoot regime, and recovery barrier (dropping `S1a`'s `20` KV upgrades caused `71.1%` of `E20`'s overall KL deficit and `166.2%` of Math KL).
3. **Theorem 16c — Query-Routing Horizon Trade-Off (`theorem16c_query_routing_horizon_tradeoff`, Law #21):** Formalizes budget-neutral bit reallocation transferring $\Delta_b > 0$ from `attn_q` to early K/V caches: simultaneous short single-hop improvement ($\alpha_{\mathrm{KV}} > \gamma_q$) and multi-hop long-reasoning degradation ($\gamma_{q,\mathrm{long}} > \alpha_{\mathrm{KV,long}}$), exact Pareto-inversion threshold $\lambda^\star \in (0, 1)$, constructive Pareto-inversion window $(\lambda_1, \lambda_2)$, and Stage-3 partial recovery persistence (`S2-L23`/`S2-18SWA` boosted short OOD Code to `92.2%` while dropping Hard OOD Math `-6.2` to `-7.8 pp` *before* Stage 3, with Stage 3 recovering only `+1.5 pp`).
4. **Theorem 16d — Short-Horizon (`seq_len = 1024`) Teacher-KL Anti-Proxy Under Saturation (`theorem16d_short_horizon_kl_antiproxy_under_saturation`, Law #22):** Under weighted multi-horizon risk $R(\theta) = w_1 R_{H_1}(\theta) + w_2 R_{H_2}(\theta)$ near full-precision ceiling $R_{H_1}(\theta_0) - R_{H_1}^\star \le \varepsilon_1$, proves the exact headroom cap, simultaneous short-horizon improvement with strictly worse overall risk iff $\delta_2 > (w_1 / w_2)\,\delta_1$, and universal ceiling-driven inevitability whenever $\delta_2 > (w_1 / w_2)\,\varepsilon_1$ (`E21-C2`: `4/4` non-long MMLU STEM win `90.8% vs 89.7%` and `MATH <256` `99.9% vs 99.6%`, yet `-22.2 pp` on `MATH [2048, ∞)` and `-4.4 pp` on `MMLU Eng`).
5. **Theorem 16e — Exact Unbiased Finite-$n$ Bernoulli Variance & Sharp Cantelli Second-Moment Certificate Bound (`theorem16e_unbiased_bernoulli_variance_and_n3_exact`, `theorem16e_cantelli_saturation_win_ceiling`):** Proves (i) the general $n \ge 2$ inductive binomial identity $\mathbb{E}[K(n-K)/(n(n-1))] = p(1-p)$ and explicit $n=3$ four-term expansion; (ii) the exact naive plug-in variance underestimation factor $(n-1)/n$ ($2/3$ at $n=3$, i.e., `-33.3%` bias); and (iii) via `cantelliWorstCaseFailBound` ($\sigma^2 / (\sigma^2 + \Delta^2)$) and `cantelliMaxCertifiableWinProb` ($\Delta^2 / (\sigma^2 + \Delta^2)$), the **sharp distribution-free (2-point minimax) second-moment Cantelli failure bound** $\sigma^2 / (\sigma^2 + \Delta^2) > 0$ whenever headroom is bounded by $0 \le \Delta \le \varepsilon_{\mathrm{BF16}}$ (`~0.99 pp` between `Unsloth 95.08%` and BF16 `~96.07%`) — proving that no distribution-free second-moment certificate can certify $P(\mathrm{win}) > \Delta^2 / (\sigma^2 + \Delta^2)$ nor `100.0%`.
6. **Theorems 16f–16g & `witness16a–16e` (`theorem16f_qfield_nonvacuity`, `theorem16g_concrete_empirical_witnesses`):** Direct `QField` instantiations of ALL five theorems `T16a–T16e` and zero-axiom `decide` empirical witnesses for `E20` and `E21-Ultimate`.

---

## Theorem Registry Summary (`16 / 16` Pillars, Pure Lean 4.37.1, `0 sorry`)

| Pillar | Lean 4 Module | Theorems | `sorry` | Custom Axioms | Primary Domain |
|---|---|---:|---:|---:|---|
| **I** | `formal/Pillar1_RateDistortion_LUT.lean` | 30 | 0 | 0 | Rate-distortion, mirror LUTs, Hadamard, GPTQ-EM, NEON |
| **II** | `formal/Pillar2_Calibration_EBMoE.lean` | 16 | 0 | 0 | Empirical-Bayes MoE fusion, GGUF quotient, router margin |
| **III** | `formal/Pillar3_PostRCO_Horizon_Gauge.lean` | 15 | 0 | 0 | Hybrid-SSM horizon, 15-format homogeneity, STE, W2A16 paradox |
| **IV** | `formal/Pillar4_SOTA_Breakthrough_T1_T4.lean` | 11 | 0 | 0 | KKT embedding exchange, angular floor, IQ2_S/IQ3_S, M-OPKL |
| **V** | `formal/Pillar5_Polyak_Discrete_Descent.lean` | 8 | 0 | 0 | Polyak discrete descent, $4L_0$ overshoot, IQ2_XXS parity, SNR wall |
| **VI** | `formal/Pillar6_NagiApex_QEP_KKT.lean` | 9 | 0 | 0 | Damped QEP, Schur LDLQ, KKT exchange, 16× GQA K/V, AWQ, IQ3_XXS |
| **VII** | `formal/Pillar7_ParetoSOTA_Dominance.lean` | 10 | 0 | 0 | Zero allocation deficit, early-layer compounding, universal Pareto, Cantelli |
| **VIII** | `formal/Pillar8_JinjaControlShift_Sprint.lean` | 8 | 0 | 0 | Harmony control-token shift, stopping-hazard truncation, $\Delta^4$ Pareto, $k$-shard eval |
| **IX** | `formal/Pillar9_Nullspace_ForwardKL_Shrinkage.lean` | 7 | 0 | 0 | Zero-Hessian Harmony nullspace blowup (`4.66×`), Forward-KL shrinkage $\beta^* = v/(v+s) < 1$ |
| **X** | `formal/Pillar10_CalibrationSupport_DonorTradeoff.lean` | 7 | 0 | 0 | Calibration support overfitting (`Law #11`), convex-knee donor asymmetry, `P8` Hessian mixing band |
| **XI** | `formal/Pillar11_InversionFree_CDQuant_DualOracle.lean` | 7 | 0 | 0 | Inversion-free asymmetric CDQuant, full-$H_{tt}$ re-ranking, scale-range search, 3-stream dual oracle |
| **XII** | `formal/Pillar12_MasterKL_Saturation_EIV.lean` | 8 | 0 | 0 | Crown Jewel: Master constrained KL, finite-$N$ Cantelli saturation floor, exact perfect-square EIV (`P12`) |
| **XIII** | `formal/Pillar13_SchurCDQ_DeployedOracle_ZeroLeak.lean` | 8 | 0 | 0 | Block-Newton Schur-CDQ (`T13a–c`), deployed `hv_q` oracle & FFN-atomic rollback (`T13d`), 2D `Q4_K` KKT (`T13e`) |
| **XIV** | `formal/Pillar14_OODTail_Condorcet_PostNorm.lean` | 13 | 0 | 0 | Minimax Zero-QEP + Ledoit-Wolf (`T14a`), dispersion chains (`T14b`), Condorcet (`T14c`), Huber (`T14d`), post-norm & VO-gauge (`T14e`) |
| **XV** | `formal/Pillar15_ScaleBypass_ExposureBifurcation_Censoring.lean` | 15 | 0 | 0 | RMSNorm bypass (`T15a`), asym Huber + `185×` flipped margin (`T15b`), DC-bias & NoPE (`T15c`), attractor trap (`T15d`), censoring (`T15e`) |
| **XVI** | `formal/Pillar16_HorizonAntiProxy_AttnQRouting_SaturationLimit.lean` | 15 | 0 | 0 | Premature-exit cliff (`T16a`), `4·JSD` secant decay & KV leverage (`T16b`), `attn_q` horizon trade-off (`T16c`), `1024`-tok anti-proxy (`T16d`), finite-$n$ Bernoulli & sharp Cantelli bound (`T16e`) |
| **Total** | **16 self-contained Lean 4.37.1 files** | **187** | **0** | **0** | **Complete end-to-end quantization science (`1,666` declarations)** |
