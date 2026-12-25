# `nagi-quant-theory` — Formal Mathematical & Experimental Laboratory for Sub-4-Bit Flagship LLM Quantization

> **Open Research Monograph, Formal Proof Canon & Reproducible Quantization Lab**  
> [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25604534.svg)](https://doi.org/10.5281/zenodo.25604534)  
> **Author:** Duong Quan (`nagisanzenin`) · **License:** Apache-2.0 · **DOI:** [`10.5281/zenodo.25604534`](https://doi.org/10.5281/zenodo.25604534)  
> **Artifacts:** [**Crown-Jewel Monograph PDF (`Pillar XII`, 3 pp.)**](paper/crown_jewel_pillar12_master_kl_eiv.pdf) · [**Technical Report PDF (`v1.0.1`, 8 pp.)**](paper/nagi_quant_theory_v1.pdf) · [Hugging Face `Muse-Glimmer-1.5-30B-Nagi-GGUF`](https://huggingface.co/nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-GGUF) · [`ggml-org/llama.cpp` Discussion #35799](https://github.com/ggml-org/llama.cpp/discussions/35799) · [Companion `Qwen3-8B` Release](https://huggingface.co/nagisanzeninz/Qwen3-8B-Nagi-GGUF)

![Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS Paired Benchmark Overview](docs/figures/e17_nagi_iq2_xxs_benchmark.png)

> **Why this repository is public:** Most extreme GGUF quantization pipelines ship only final weights (and occasionally binary `imatrix` artifacts) without publishing the mathematical theory, failure modes, calibration design, or quantization solver code. This repository releases the entire scientific record—**12 self-contained Lean 4 proof pillars (136 named theorems / 742 declarations, `0 sorry`)**, **17 full experiment suites (`E01–E17`) including every failed hypothesis and 12 empirical boundary laws**, and the **bit-exact GPU GGML compiler & unit test suite (`61/61 pytest`)**—as an open foundation for the local-LLM quantization community.

---

## Crown Jewel (`Pillar XII`): Unified Master Formulation, Benchmark Saturation & Exact EIV Debiasing

> **Rendered LaTeX Monograph (3 pp., `0` overfull hboxes):** [`paper/crown_jewel_pillar12_master_kl_eiv.pdf`](paper/crown_jewel_pillar12_master_kl_eiv.pdf) · **Lean 4.37.1 Source:** [`formal/Pillar12_MasterKL_Saturation_EIV.lean`](formal/Pillar12_MasterKL_Saturation_EIV.lean) · **Axiom Receipt:** [`Pillar12_receipt.txt`](formal/receipts/Pillar12_receipt.txt)

All 12 pillars unify into a single constrained minimax multi-channel KL optimization problem over unmodified stock `llama.cpp` GGUF space $\mathcal{G}_{\text{stock}}(\le B)$:

$$\min_{Q \in \mathcal{G}_{\text{stock}}(\le B)} \;\; \sup_{w \in \Delta^{C-1}} \sum_{c=1}^{C} w_c\, D_{\mathrm{KL}}(P_c \,\|\, Q_c) \quad \text{s.t.} \quad \begin{cases} D_{\mathrm{KL}}(P_c \| Q_c) \le D_{\mathrm{KL}}(P_c \| Q_c^{\text{ref}}) \;\;\forall c \in \mathcal{C}_{\text{guard}}, \\ \beta(Q) \ge 1 - \eta \;\; (\text{no CoT length inflation}), \\ \mathrm{Acc}_{\text{exec}}(Q) \ge \mathrm{Acc}_{\text{exec}}(Q^{\text{ref}}) - \varepsilon_{\text{stat}}. \end{cases}$$

**Key Machine-Checked Breakthroughs in `Pillar XII` (`T12a–T12h`, `0 sorry`, core axioms only):**
- **Exact Perfect-Square EIV Optimum (Resolves Open Problem `P12` algebraically, `T12a–T12c`):** Under noisy upstream quantized activations ($x_q = x + \epsilon$), asymmetric OLS incurs strict contractive slope bias $\beta_{\text{EIV}} = \frac{v}{v+s} < 1$ (explaining `E17`'s `-38.34%` LM-head MSE alongside `+10.60%` plain-text FineWeb KL). Regularized EIV debiasing ($h_{\text{deb}}(\alpha) = v + (1-\alpha)s$) stays strictly SPD on $\alpha \in [0,1]$, and its finite-sample OOD risk $R(u) = (Bu^2+V)/(v+u)^2$ factors into an **exact perfect square**:

  $$R(u) - R^\star = \frac{(Bvu - V)^2}{(Bv^2 + V)(v + u)^2} \ge 0 \qquad \text{at } u^\star = \frac{V}{Bv}, \;\; \alpha^\star = 1 - \frac{V}{Bvs} \in (0, 1),$$

  proving that interior debiasing $\alpha^\star \in (0,1)$ **strictly dominates BOTH vanilla asymmetric OLS ($\alpha = 0$, `E17`) AND unregularized Total Least Squares ($\alpha = 1$)**!
- **Zero-Byte `output_norm` Logit-Variance Restoration (`T12d`):** Rescaling exact FP32 `output_norm.weight` by $\gamma_{\text{var}}^2 = v_z / (\beta^2 v_z + s_z)$ restores exact teacher logit variance at `0 B` cost while strictly damping noise amplification ($1 < \gamma_{\text{var}}^2 < \gamma_{\text{slope}}^2$).
- **KL-to-Trajectory-Survival & Finite-$N$ Cantelli Saturation Floor (`T12f`):** Proves both multi-step trajectory gain $(1-p_1)^K - (1-p_2)^K \ge (p_2-p_1)K(1-p_2)^{K-1}$ and the exact finite-$N$ saturation floor ($\Delta^2 N r < \sigma^2 \implies \mathrm{Fail}(\Delta, N) > 1 - p_{\text{req}}$), certifying why `E17` sweeps `12/12` Harmony KL (`-39.65%` Math) and breaks above floor on `MMLU-Pro STEM` (`+2.50 pp`, `0.125 > 0.085`) while `MATH-500` (`N=500`, `|Δ|=0.80 pp`, `0.032 < 0.080`) sits inside the finite-$N$ saturation zone.

---

## 1. The Cohesive 12-Pillar Mathematical Body (`136` Lean 4.37.1 Theorems, `0 sorry`, `0` Custom Axioms)

Every algorithmic decision in this repository is anchored to pure Lean 4 proofs (`0` Mathlib dependencies, explicit `QField` rational non-vacuity witnesses, verified `#print axioms` receipts):

| Pillar | Lean 4 Module | Theorems | Core Scientific Content | Verification Receipt |
|---|---|---:|---|---|
| **Pillar I** | [`formal/Pillar1_RateDistortion_LUT.lean`](formal/Pillar1_RateDistortion_LUT.lean) | 30 | Bennett non-uniform bit-gain, scale-sign mirror folding, Sylvester–Hadamard spike contraction, heterogeneous GPTQ-EM descent, branchless LUT / NEON exactness | [`Pillar1_receipt.txt`](formal/receipts/Pillar1_receipt.txt) |
| **Pillar II** | [`formal/Pillar2_Calibration_EBMoE.lean`](formal/Pillar2_Calibration_EBMoE.lean) | 16 | MSE-optimal Empirical-Bayes per-expert shrinkage (`EB-MoE`), exact stock GGUF imatrix quotient realizability, $E/k$ MoE union-bound risk, router-margin perturbation | [`Pillar2_receipt.txt`](formal/receipts/Pillar2_receipt.txt) |
| **Pillar III** | [`formal/Pillar3_PostRCO_Horizon_Gauge.lean`](formal/Pillar3_PostRCO_Horizon_Gauge.lean) | 15 | Long-horizon variance compounding, cross-layer scale stitching, 15-format GGML homogeneity/bi-homogeneity, `SalientRMSMomentum` selectivity, hysteresis, **W2A16 RMSNorm-folding blowup** | [`Pillar3_receipt.txt`](formal/receipts/Pillar3_receipt.txt) |
| **Pillar IV** | [`formal/Pillar4_SOTA_Breakthrough_T1_T4.lean`](formal/Pillar4_SOTA_Breakthrough_T1_T4.lean) | 11 | **T1** Embedding-vs-depth KKT exchange, **T2a/b/c** radial/angular Pythagoras floor + Cauchy–Schwarz sub-scale dominance + closed-form `IQ2_S` (`262,144`) & `IQ3_S` (`8,192`) lattice optimality, **T3** RMSNorm gauge & $2^{-2b}$ bottleneck concentration, **T4** diagonal `imatrix` blindness & Top-2 margin hinge (`M-OPKL`) | [`Pillar4_receipt.txt`](formal/receipts/Pillar4_receipt.txt) |
| **Pillar V** | [`formal/Pillar5_Polyak_Discrete_Descent.lean`](formal/Pillar5_Polyak_Discrete_Descent.lean) | 8 | **T5a** Polyak efficiency-ranked multi-flip descent, **T5b** exact quadratic-bowl $4 L_0$ overshoot explosion threshold, **T5c** exact odd-parity `IQ2_XXS` (`32,768`) singleton-flip optimality, **T5d** finite-sample calibration SNR generalization ceiling, **T5e** held-out backtracking invariance | [`Pillar5_receipt.txt`](formal/receipts/Pillar5_receipt.txt) |
| **Pillar VI** | [`formal/Pillar6_NagiApex_QEP_KKT.lean`](formal/Pillar6_NagiApex_QEP_KKT.lean) | 9 | **T6a** Damped QEP orthogonal descent, **T6b** Block-Cholesky LDLQ Schur-complement dominance, **T6c** KKT Lagrangian exchange, **T6d** 16× GQA K/V precision dominance, **T6e** Cauchy–Schwarz AWQ gauge, **T6f** exact 8,388,608-codeword `IQ3_XXS` paired-parity argmin, **T6g** seeded `(1+λ)`-EvoPress monotonicity | [`Pillar6_receipt.txt`](formal/receipts/Pillar6_receipt.txt) |
| **Pillar VII** | [`formal/Pillar7_ParetoSOTA_Dominance.lean`](formal/Pillar7_ParetoSOTA_Dominance.lean) | 10 | **T7a** Zero allocation deficit dominance, **T7b** early-layer residual compounding asymmetry, **T7c** non-Pareto cross-domain failure criterion, **T7d** universal 3-domain simplex Pareto dominance, **T7e** composed Pareto-gated pipeline safety, **T7f** 4-factor multiplicative error budget, **T7g** greedy trajectory survival strict monotonicity, **T7h** Cantelli finite-sample win-probability bound | [`Pillar7_receipt.txt`](formal/receipts/Pillar7_receipt.txt) |
| **Pillar VIII** | [`formal/Pillar8_JinjaControlShift_Sprint.lean`](formal/Pillar8_JinjaControlShift_Sprint.lean) | 8 | **T8a** Harmony control-token subspace covariate shift (`Law #8`), **T8b** geometric stopping-hazard thinking-length inflation & truncation law, **T8c** universal 5-channel $\Delta^4$ simplex Pareto dominance, **T8d** truncation-penalized accuracy recovery, **T8e** $k$-shard parallel eval speedup & cost-surcharge invariance, **T8f** fail-fast canary expected-cost optimality | [`Pillar8_receipt.txt`](formal/receipts/Pillar8_receipt.txt) |
| **Pillar IX** | [`formal/Pillar9_Nullspace_ForwardKL_Shrinkage.lean`](formal/Pillar9_Nullspace_ForwardKL_Shrinkage.lean) | 7 | **T9a** Zero-Hessian Harmony nullspace error amplification (`Law #9`: `4.66×` KL blowup), **T9b** Forward-KL optimal logit-scale shrinkage $\beta^* = v/(v+s) < 1$ (`Law #10`), **T9c** strict stopping-margin compression, **T9d** monotone shrinkage reduction, **T9e** norm-locked + Harmony-Hessian joint dominance | [`Pillar9_receipt.txt`](formal/receipts/Pillar9_receipt.txt) |
| **Pillar X** | [`formal/Pillar10_CalibrationSupport_DonorTradeoff.lean`](formal/Pillar10_CalibrationSupport_DonorTradeoff.lean) | 7 | **T10a** Calibration support overfitting / Simpson's domain tradeoff (`Law #11`), **T10b** convex-knee donor asymmetry (saturated `Q4_K→Q8_0` vs `1.47B` FFN donors), **T10c** token-cap truncation loss identity, **T10d** two-domain Hessian mixing band (`P8`), **T10e** every-channel Pareto guard sufficiency | [`Pillar10_receipt.txt`](formal/receipts/Pillar10_receipt.txt) |
| **Pillar XI** | [`formal/Pillar11_InversionFree_CDQuant_DualOracle.lean`](formal/Pillar11_InversionFree_CDQuant_DualOracle.lean) | 7 | **T11a** Inversion-free asymmetric quadratic exactness (zero $H^{-1}$ rank-deficiency immunity), **T11b** strict monotone CDQuant step-decrease, **T11c** full $H_{I_t,I_t}$ Top-$K$ dominance over diagonal projection, **T11d** scale-range clipping search dominance, **T11e** inductive $L$-layer 3-stream dual-oracle safety | [`Pillar11_receipt.txt`](formal/receipts/Pillar11_receipt.txt) |
| **Pillar XII** *(Crown Jewel)* | [`formal/Pillar12_MasterKL_Saturation_EIV.lean`](formal/Pillar12_MasterKL_Saturation_EIV.lean) | 8 | **T12a** Exact completed-square EIV slope attenuation ($\beta_{\text{EIV}}{=}v/(v{+}s) < 1$), **T12b** SPD debiasing band & TLS bias removal, **T12c** **exact perfect-square EIV Bias–Variance optimum** $\alpha^\star \in (0,1)$ beating BOTH OLS & TLS (`P12` algebraically resolved), **T12d** 0-byte `output_norm` logit-variance restoration ($1 < \gamma_{\text{var}}^2 < \gamma_{\text{slope}}^2$), **T12e** Master constrained 5-channel Fisher-KL Pareto + scale-lock guard, **T12f** KL-to-trajectory-survival & finite-$N$ Cantelli benchmark saturation floor | [`Pillar12_receipt.txt`](formal/receipts/Pillar12_receipt.txt) |
| **Total** | **12 self-contained Lean 4 modules** | **136** | **Unified end-to-end theory (`742` declarations, `0 sorry`, core axioms only)** | [`formal/verify_all.sh`](formal/verify_all.sh) |

Read the complete narrative synthesis in [`theory/00_UNIFIED_THEORY.md`](theory/00_UNIFIED_THEORY.md).

---

## 2. Empirical Highlights & Flagship SOTA Status (`1.5B → 30B`)

Full positive, negative, and boundary-law ledger in [`theory/01_EMPIRICAL_SYNTHESIS.md`](theory/01_EMPIRICAL_SYNTHESIS.md) and [`experiments/INDEX.md`](experiments/INDEX.md).

### Verified Wins (Live on Hugging Face & Stock `llama.cpp`, 0 Format Changes)
- **NEW FLAGSHIP 30B SUB-10 GiB SOTA WIN — `Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS` (`9.9983 GiB < 10.00 GiB`, `-4.79 MiB` smaller than `Unsloth UD-IQ2_XXS`, Pillar XI `Nagi-CDQ`, LIVE at [`nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-GGUF`](https://huggingface.co/nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-GGUF)):** Beats `Unsloth UD-IQ2_XXS` (`10.0029 GiB`) head-to-head across the **full `1,064`-prompt greedy suite** (`Full 3-Bench Avg: 87.25% vs 86.68% [+0.57 pp]`): **`MMLU-Pro STEM (200, max_tok=1024)`: `86.00%` vs `83.50%` (`+2.50 pp`, McNemar 11–6, `-12.6` tok, `17.5%` faster!)**, **`HumanEval (164)`: `96.95%` tie**, **`Full MATH-500 (500, max_tok=2048)`: `78.80%` (`394/500`) vs `79.60%` (`398/500`) (`-2.0` shorter tok, `2×` fewer loops `0.41% vs 0.82%`)**, **`Strict JSON (200)`: `100.0%` (`19.6%` faster)**, **`0.000%` loops**, and sweeps **`12 / 12` Harmony `val_64` metrics** (`Overall KL -12.98%`, `Math KL -39.65%`, `Code KL -21.20%`, `Sci KL -9.10%`, `Ctrl KL -39.93%`, `verify-logits 3/3`).
- **`Qwen3-8B` Native 2-Bit `IQ2_XXS` (`2.319 GiB`, `2.426 bpw`, 5.0m H100):** **`+13.87 pp` GSM8K** (`66.57% → 80.44%`), **`+11.80 pp` MATH-500** (`26.00% → 37.80%`), `100.0%` Strict JSON, `5.6×` fewer loops, `-42.5%` held-out KL.
- **`Qwen3-8B` `GSQ + Nagi-OPKL Q2_K` (`3.056 GiB`, `3.199 bpw`, 3.4m H100):** Beats `ISTA-DASLab GSQ Q2_K` SOTA by **`+2.60 pp` MATH-500** (`49.80% → 52.40%`), **`+1.22 pp` Avg Math** (`70.58% → 71.80%`), `0.89%` loops.
- **`Muse-Glimmer-1.5-30B` `GSQ-RCO + Post-RCO OPKL` (`10.2346 GiB`, `0 B` diff, 8.3m H200):** Beats `ISTA-DASLab GSQ-RCO IQ2_XS` by **`-28.04%` 3-domain KL** (`0.1590 → 0.1144`), **`+1.80 pp` MATH-500** (`73.80% → 75.60%`), **`+3.66 pp` HumanEval** (`92.07% → 95.73%`, **`2.0×` faster**), **`+1.32 pp` 3-Bench Avg** (`81.96% → 83.28%`).
- **Dense `50/50` On-Policy `llama-imatrix` Scaling Law (`4/4` byte-identical wins):** `Qwen3-1.7B` (`+3.70 pp`), `Qwen3-8B` (`+2.55 pp`), `Muse-Glimmer-1.5-30B IQ3_XXS` (`+0.80 pp` MATH-500, `100%` JSON).

### Current Flagship Target (`Muse-Glimmer-1.5-30B` at `<= 10.72 GiB`)
- **Current 2-bit benchmark to beat:** `Unsloth UD-IQ2_XS` (`10.7179 GiB`, `val_64 KL = 0.040947`, `MATH-500: 78.20%`, `HumanEval: 96.95%`, `MMLU-Pro STEM: 84.50%`, **`3-Bench Avg: 86.55%`**).
- **Track A (`Nagi-Apex v1`, [`docs/NAGI_APEX_V1_REPORT.md`](docs/NAGI_APEX_V1_REPORT.md)) — Completed (`10.6462 GiB`, `38/38 pytest PASS`):**
  - **Stage 3 (`QEP + AWQ + Block-ActOrder Schur LDLQ`):** Won **`417 / 417` (`100%`)** matrices vs stock `llama-quantize --imatrix` (`-10%` to `-62%` layer MSE, `-31.05%` LM-head MSE).
  - **Stage 4 (`Post-RCO M-OPKL` + `8,788` Polyak flips):** Beat `Unsloth UD-IQ2_XS` on overall held-out `val_64` KL (`0.040078 vs 0.040947`), Top-1 Flip (`6.826% vs 7.188%`), `math_science` KL (`-15.47%`), and `code` KL (`-13.72%`).
  - **Stage 5 (Stock `llama-server` 1,064-prompt greedy eval):** **`85.21%` 3-Bench Avg** (`MATH-500: 76.80%`, `HumanEval: 96.34%`, `MMLU-Pro STEM: 82.50%`, `Strict JSON: 100.00%`, `Loops: 0.0%`) — **`+1.93 pp` above v0.5.0 (`83.28%`)**, `-1.34 pp` short of `Unsloth UD-IQ2_XS` (`86.55%`) due to Stage 2 EvoPress assigning `IQ2_XXS` to `blk.0..3` under unweighted `output.weight` (`fineweb KL 0.0549 vs 0.0483`).
- **Pareto-Dominant Run (`E14 Nagi-Apex Pareto`, `10.7023 GiB`, `-16.05 MB` smaller than Unsloth, `$4.17 / $5.00` cap):**
  - Anchored directly on $A_U$ + `77` lossless `Q8_0` GQA `K/V` (`63/63` mid-layer `IQ4_XS` wins vs Unsloth `Q4_K`): won **`417 / 417` (`100%`)** matrices vs Unsloth's own weights and swept **`10 / 10` `val_64` Pareto metrics** (`Overall KL 0.03725 [-9.03%]`, `FineWeb 0.04508 [-6.67%]`, `Code 0.03013 [-5.89%]`, `Math+Sci 0.03498 [-14.80%]`, `Overall Flip 6.670% [-0.518pp]`, `verify-logits 3/3`).
  - **Stock `llama-server` Greedy Eval:** **`85.52%` 3-Bench Avg** (`HumanEval 96.95%` **SOTA TIE**, `MMLU-Pro STEM 83.00%`, `MATH-500 76.60%`) — `+2.24 pp` above v0.5.0 (`83.28%`), `-1.03 pp` short of Unsloth (`86.55%`); HF release cleanly withheld.
  - **Root-Cause Breakthrough (`Boundary Laws #8–#10`, E15 Sprint):**
    - **3-Way 5-Channel Harmony `--jinja` Diagnostic (`Boundary Law #9`):** Proved that `Stage 3` (`QEP+AWQ+LDLQ` calibrated on plain text) actually **beat `Unsloth` `-13.3%` on held-out `FineWeb`** (`0.05217 vs 0.06018`) while exploding **`3.87×–4.66×` in KL / `7.33×` in Margin** on native Harmony `--jinja` tokens (`200000–200023`) due to zero Hessian energy in the Harmony control-token nullspace (`Pillar9 :: theorem9a`).
    - **Harmony-Native `Post-RCO` on `Unsloth UD-IQ2_XS` (`0 B` diff, `0.6536%` bytes patched):** Swept **`16 / 16` Harmony metrics** (`Overall KL -14.96%`, `FineWeb -7.40%`, `Jinja-Code -18.07%`, `Jinja-Math -18.04%`, `Jinja-Sci -16.58%`, **`Jinja-Ctrl -20.75%`**, **`Jinja-Math Margin -48.20%`**, `Jinja-Code Flip -1.021 pp`, `verify-logits 3/3`), yet STILL inflated `MATH-250` generation length (`323s/250`, `trunc=20/250`, `193/250 = 77.20%`; fail-fast stopped, HF release withheld) — proving **`Boundary Law #10` (`Pillar9 :: theorem9b`)**: unconstrained **Forward-KL** uniquely shrinks logit temperature ($\beta^* = v/(v+s) < 1$), inflating thinking length on `4/4` runs (`E11, E13, E14, E15`).
    - **E16 `< 10 GiB` Harmony-Hessian Stage 3 on `UD-IQ2_XXS` (`9.9964 GiB`, `-7.04 MB`, `ZERO` Forward-KL, `Boundary Law #11`):** Won **`417/417` (`100%`)** matrices (`verify-logits 3/3`) and **completely cured Boundary Law #9** (`Overall Harmony KL -9.51%`, **`Jinja-Ctrl KL -45.67%`**, **`Jinja-Math KL -40.17%`**, `Jinja-Code KL -18.02%` — beating even `+721 MB` bigger `UD-IQ2_XS` on Math & Ctrl KL!). Yet `FineWeb` degraded `+8.79%` KL / `+24.03%` Margin (`Jinja-Sci +3.21%`) from `n_cal=160` narrow GSM8K/MBPP Hessian overfitting + `14` mid-layer `ffn_gate/up` (`1.47B` params) `IQ3_S→IQ3_XXS` donors, dropping live `MATH-64` from `51/64 (79.69%, trunc=1)` → `48/64 (75.00%, trunc=4, p90=821)` (fail-fast aborted at `~$3.41/$4.50`, HF withheld, formalized in **Pillar X**).
    - **E17 Pillar XI `Nagi-CDQ` Sub-10 GiB Win (`9.9983 GiB`, `-4.79 MiB`, HF LIVE):** Eliminated FFN donor downgrades (`56/56` crushed K/V → `Q4_K` funded purely by `27/27` `Q4_K → IQ4_XS`), scaled calibration to `512 × 1,024` zero-contamination diverse + strict-greedy `temp=0.0` Harmony tokens, and deployed inversion-free full-$H_{I_t,I_t}$ `CDQuant` + `Full-Tuple LDLQ` + 3-Stream Dual-Oracle Guard (`413/417` wins, `-38.34%` LM-head MSE, `verify-logits 3/3`). Swept **`12/12` Harmony `val_64` metrics** (`Overall KL -12.98%`, `Math KL -39.65%`, `Code KL -21.20%`, `Sci KL -9.10%`, `Ctrl KL -39.93%`; honest `+10.60%` plain-text FineWeb KL trade-off via EIV attenuation) and beat `Unsloth UD-IQ2_XXS` on the full **`1,064`-prompt** paired greedy eval (`3-Bench Macro Avg: 87.25% vs 86.68% [+0.57 pp]`): **`MMLU-Pro STEM (200)` `86.00%` vs `83.50%` (`+2.50 pp`, McNemar 11–6, `-12.6` mean tok, `17.5%` faster)**, **`HumanEval (164)` `96.95%` tie**, **`Full MATH-500 (500, max_tok=2048)` `78.80%` vs `79.60%` (`-0.80 pp`, `2×` fewer loops on split 2)**, **`Strict JSON (200)` `100.0%` (`19.6%` faster)**, **`0.000%` loops** across MMLU+JSON. Released live at [`nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-GGUF`](https://huggingface.co/nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-GGUF) and [`ggml-org/llama.cpp#35799`](https://github.com/ggml-org/llama.cpp/discussions/35799).
    - **E18a/E18b Frontier & Saturation-Wall Verification (`Boundary Law #13`, HF Withheld — `E17` Remains Flagship):** Read-only 4-way X-ray `E18a` (`$0.2130`) proved `E17` already beat Unsloth `-10.7%` at median FineWeb `p50` (`0.0292 vs 0.0327`) with `+10.6%` mean loss driven by top-1% spikes (`p99 +24.4%`, `95.2%` from `blk.0..51`) + Bug #1 (`-α·λ·I` shrinkage). Fixing Bug #1, adding `IQ4_XS` codeword CDQ + `CMPQ` `V_drift` + `55/45` trace-balanced Hessians + tail-aware guard (`E18b v2`, `9.9983 GiB`, `verify-logits 3/3`) crushed `Overall KL` to **`0.07637` (`-19.05%` vs `UD-IQ2_XXS`)** — even beating `+737 MB` larger `UD-IQ2_XS` (`10.72 GiB`) on **4/4 Harmony channels** (`Math -34.2%`, `Ctrl -36.4%`, `Code -3.9%`, `Sci -0.3%`) — yet on live `1,064`-prompt eval hit the **`Pillar XII` (`T12f`) saturation floor** (`MATH-500` frozen at `78.80%`, `HumanEval` at `96.95%`, `JSON 100.0%`) while overly tight `fw_tol=1.000` guard rejection (`60/417` matrices vs `4/417` in `E17`) fragmented mid-layer attention and dropped `MMLU-Pro STEM` `86.0% → 82.0%` (`p90 +60 tok`, `trunc 15→20`, `3-Bench Avg 85.92%`). Cleanly withheld from HF, confirming `E17` (`87.25%`) sits at the true stock-`llama.cpp` `< 10 GiB` Pareto frontier.

---

## 3. Repository Map & Verification Commands

```text
theory/          Unified mathematical monograph (12 Pillars), empirical synthesis (E01–E17, 12 Findings/Boundary Laws), SOTA roadmap, open problems (P1–P12)
formal/          12 pure Lean 4.37.1 proof pillars (136 named theorems / 742 declarations, 0 sorry) + verify_all.sh + axiom receipts
src/nagi_quant/  13-format bit-exact GPU GGUF codecs, Inversion-Free Asymmetric Nagi-CDQ + Full-Tuple LDLQ + Scale-Range Search + Dual-Oracle compiler, Polyak T2b/c engine, M-OPKL & Harmony Sprint trainer, EB-MoE, eval harness
tests/           Unit & brute-force optimality tests (64/64 pytest PASS: all 15 formats, 262K/32K/8K lattices, CDQuant lazy-BLAS3, IQ4_XS codeword CDQ, CMPQ V_drift & AWQ invariance, Knee-KV allocator, Dual-Oracle guard, Harmony boundary mask, Reverse-KL, EB-MoE)
experiments/     Master experiment index & raw JSON receipts across 1.5B -> 30B (E01–E18b)
paper/           Crown-Jewel Pillar XII Monograph (`crown_jewel_pillar12_master_kl_eiv.pdf`, 3 pp.) + Technical Report PDF (`nagi_quant_theory_v1.pdf`, 8 pp.) + LaTeX sources
docs/            Technical reports, Hugging Face Model Card mirror & publication benchmark figures
```

### Run All Tests Locally
```bash
PYTHONPATH=src uv run --with torch --with numpy --with gguf --with jsonschema --with pytest pytest -v tests/
```

### Re-Verify All 136 Lean 4 Theorems (`0 sorry`, Core Axioms Only)
```bash
./formal/verify_all.sh
```

## 4. Citation & License

Released under the [Apache-2.0 License](LICENSE). If you build on the Lean 4 theorems, boundary laws, or `Nagi-CDQ` GGUF compiler:

```bibtex
@techreport{duong2026nagiquanttheory,
  author      = {Duong, Quan},
  title       = {Why Extreme Sub-4-Bit Quantization Fails on Reasoning LLMs: 12 Empirical Boundary Laws, 128 Machine-Checked Lean 4 Theorems, and Inversion-Free Stock-GGUF Compilation (Nagi-CDQ)},
  institution = {Independent Research},
  year        = {2026},
  month       = dec,
  doi         = {10.5281/zenodo.25604534},
  url         = {https://github.com/nagisanzenin/nagi-quant-theory}
}
```
