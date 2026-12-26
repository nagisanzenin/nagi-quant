# `nagi-quant`

**Sub-10 GiB 2-Bit Flagship LLM Quantization in Unmodified Stock `llama.cpp` — Open-Source `Nagi-CDQ` Compiler, 156 Lean 4 Proofs & 14 Empirical Boundary Laws**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25604534.svg)](https://doi.org/10.5281/zenodo.25604534)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Lean 4.37.1](https://img.shields.io/badge/Lean%204.37.1-156%20Theorems%20%7C%200%20sorry-1D4ED8.svg)](formal/verify_all.sh)
[![Tests](https://img.shields.io/badge/pytest-140%2F140%20PASS-1D4ED8.svg)](tests/)

**Author:** Duong Quan (`nagisanzenin`)  
**Quick Links:** [**Hugging Face Flagship Weights (`9.998 GiB`)**](https://huggingface.co/nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-GGUF) · [**Crown-Jewel Monograph PDF (`Pillar XII`, 3 pp.)**](paper/crown_jewel_pillar12_master_kl_eiv.pdf) · [**Technical Report PDF (`v1.0.1`, 8 pp.)**](paper/nagi_quant_theory_v1.pdf) · [**`llama.cpp` Discussion #35799**](https://github.com/ggml-org/llama.cpp/discussions/35799) · [**`llama.cpp` PR #35810**](https://github.com/ggml-org/llama.cpp/pull/35810) · [**Companion `Qwen3-8B` GGUF**](https://huggingface.co/nagisanzeninz/Qwen3-8B-Nagi-GGUF) · [**Research Protocol Skill**](https://github.com/nagisanzenin/formal-empirical-research)

![Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS E19 Paired Gold n=3 Benchmark Overview](docs/figures/e19_nagi_iq2_xxs_benchmark.png)

> **Why this repository is open:** Most extreme GGUF quantization pipelines ship only final weights without exposing the mathematical theory, calibration recipe, failure modes, or solver code. This repository publishes the complete scientific record under Apache-2.0—**14 self-contained Lean 4 proof pillars (`156` numbered theorems / `1,276` declarations, `0 sorry`, core axioms only)**, **20 full experiment suites (`E01–E19`) including every negative result and `14` Empirical Boundary Laws**, and the **bit-exact GPU GGML `Nagi-CDQ` + Tail-Aware OPKL compiler (`140/140 pytest PASS`)**.

---

## 1. Flagship Result: Zero-Leak `< 10 GiB` 2-Bit Pareto Frontier (`Muse-Glimmer-1.5-30B`, `E19 Option X+`)

All Gold-Standard `n=3` benchmarks run identically on **unmodified stock `llama-server`** (`-ngl 99 -fa on --jinja`, `temp=0.6`, `top_p=0.95`, `top_k=40`, `reasoning_effort=low`, uniform `max_tokens=8192`, `ctx_size=10240`, `v2` canonical+symbolic grader, `0` C++ changes, `0` custom kernels) and pass **`3/3` bit-exact logit parity** against PyTorch (`verify-logits`).

| Metric (Gold `n=3` Paired `2,754/2,792` + `131K`-tok `val_128`) | `BF16` Ref (`51.90 GiB`) | `Unsloth UD-IQ2_XXS` (`10.0029 GiB`) | **`Nagi E19` LIVE (`9.9983 GiB`, `−4.95 MiB`)** | `Nagi E18c` *(prior)* |
|---|---:|---:|---:|---:|
| **Exact Size / `general.file_type`** | `51.90 GiB` | `10.0029 GiB` / `19` | **`9.9983 GiB` / `19` (`MOSTLY_IQ2_XXS`)** | `9.9999 GiB` / `19` |
| **Paired 3-Bench Macro (`avg@3` / `maj@3` / `pass@1`)** | — | `95.43%` / `95.82%` / `95.29%` *(full: `95.08%`)* | **`95.53%` / `96.27%` / `95.95%`** | `94.28%` *(full)* |
| **MMLU-Pro STEM (`200`, `avg@3`)** | `87.50%` *(n=1)* | `89.06%` *(full: `88.17%`)* | **`90.62%` (`+1.56 pp`, `pass@1 91.71%`, `maj@3 91.44%`)** | `87.33%` |
| **MATH-500 (`500`, `avg@3` / `maj@3`)** | — | `97.64%` / `98.58%` *(full: `97.47%`)* | **`97.38%` / `98.78%` (`+0.20 pp` maj@3, `0` loops)** | `96.53%` |
| **HumanEval (`164`, `avg@3`)** | — | **`99.59%`** | `98.58%` *(pass@1: `98.17%`)* | `98.98%` |
| **Strict JSON (`200`) / Loops (`MATH+MMLU+JSON`)** | `0` loops | `100.0%` / `0` (`0.000%`) | **`100.0%` / `0`** *(HE: `2` loops on `idx=145`, `0.073%` overall)* | `100.0%` / `0.215%` |
| **`val_128` 6-Channel Composite KL (`131K` tok)** | `0.000` | `0.15022` | **`0.11318` (`−24.7%`, 100% ZERO-LEAK!)** | — |
| **`val_128` FineWeb Mean / `p99` / `max` / Margin** | `0` | `0.0821 / 0.931 / 8.63 / 0.303` | **`0.0712 (−13.3%) / 0.777 (−16.5%) / 7.16 (−17.0%) / 0.247 (−18.7%)`** | `+2.4% / +15.5% / +35%` |
| **`val_128` STEM / Math / Code / Sci / Ctrl KL** | `0` | `0.0387 / 0.0823 / 0.1113 / 0.1172 / 0.2839` | **`0.0352 / 0.0595 / 0.0741 / 0.0905 / 0.1677`** *(`−8.9%` to `−40.9%`!)* | — |
| **Legacy `val_64` Overall / FineWeb KL** | `0` | `0.09409 / 0.08238` | **`0.07586 (−19.4%) / 0.07448 (−9.6%)`** | `0.08060 / 0.08569` |

> **Why `E19 (Option X+)` Beats `Unsloth UD-IQ2_XXS` Across Both Gold `n=3` & All 12 KL Channels (`Pillar XIV`):** Diagnosing why `E18c` lost `−0.80 pp` on Gold `n=3` (`T=0.6, max_tok=8192`) revealed 4 root causes: `t12d_gamma=0.97` temperature distortion, OOD heavy-tail blowup (`fw_p99 +15.5%`), `L16-19`/`L24-27` `attn_output` donor raids, and missing tail-aware E2E distillation. `E19` fixes all four via **Surgical `Plan S1a`** (`36` tensors upgraded/funded, `381` Unsloth tensors kept bit-exact, `9.9983 GiB < 10.00 GiB`), **Zero-QEP + Ledoit-Wolf shrinkage (`η=0.28`) + 3-channel `Q4_K`/`IQ4_XS` CDQ**, and **single-pass `1.57M`-token Tail-Aware OPKL** (`Skew-Dual-KL + C¹ Huber-Tail + Top-2 Margin + exact top10_logits β anchor + hard-frozen output_norm=1.000000 & output.weight`), verified zero-leak against all `14,215` eval items (incl. all `12,032` `MMLU-Pro` test questions). Full raw generations & paired receipts archived transparently (`2,754/2,792` = `98.64%` paired; `14` MATH + `24` MMLU stragglers hit the 17-min shard deadline on 4-way parallel eval).

### Additional Verified Cross-Scale Wins (`1.7B → 30B`, Live Stock `llama.cpp`)

| Model & Format | Method | Key Gain vs. Strongest Baseline | Receipts |
|---|---|---|---|
| **`Qwen3-8B` Native 2-Bit `IQ2_XXS`** (`2.319 GiB`) | `Nagi-OPKL` (`5.0m` H100) | **`+13.87 pp` GSM8K** (`66.57% → 80.44%`), **`+11.80 pp` MATH-500** (`26.0% → 37.8%`), `100%` JSON, `5.6×` fewer loops | [`experiments/receipts/gguf_opkl_qwen3_8b/`](experiments/receipts/gguf_opkl_qwen3_8b/) |
| **`Qwen3-8B` `Q2_K`** (`3.056 GiB`) | `GSQ + Nagi-OPKL` (`3.4m` H100) | Beats `ISTA-DASLab GSQ Q2_K` SOTA by **`+2.60 pp` MATH-500** (`49.8% → 52.4%`), `+1.22 pp` Avg Math | [`experiments/receipts/gguf_opkl_qwen3_8b/`](experiments/receipts/gguf_opkl_qwen3_8b/) |
| **`Muse-Glimmer-1.5-30B` `IQ2_XS`** (`10.235 GiB`) | `GSQ-RCO + Post-RCO OPKL` (`0 B` diff) | Beats `ISTA-DASLab GSQ-RCO` by **`+1.80 pp` MATH-500**, **`+3.66 pp` HumanEval** (`2.0×` faster), **`+1.32 pp` 3-Bench Avg** | [`experiments/receipts/post_rco_glimmer_30b/`](experiments/receipts/post_rco_glimmer_30b/) |
| **Dense `50/50` On-Policy `imatrix`** (`1.7B–30B`) | Byte-identical `llama-imatrix` scaling | **`4/4` wins:** `Qwen3-1.7B` `+3.70 pp`, `Qwen3-8B` `+2.55 pp`, `Glimmer-30B IQ3_XXS` `+0.80 pp` MATH-500 (`100%` JSON) | [`experiments/INDEX.md`](experiments/INDEX.md) |

---

## 2. How `Nagi-CDQ` Works (`0` Format Changes, `~29m` on 1× GPU)

1. **Convex-Knee Bit Allocation (`plan_knee_kv_qtypes`, Pillar X `T10b`):** Upgrades all `56/56` sub-4-bit GQA `attn_k/v` matrices to `Q4_K`, funded purely by `27/27` mid-layer `Q4_K → IQ4_XS` donors—**zero FFN downgrades** and strictly `< 10.00 GiB`.
2. **Inversion-Free Full-Hessian Asymmetric `CDQuant` (`apex_ldlq.py`, Pillar XI `T11a–T11c`):** Directly minimizes the exact asymmetric quadratic objective $\mathrm{tr}(Q H_{\mathrm{obj}} Q^\top - 2 Q P^\top)$ over native GGML 256-weight super-blocks (`IQ2_XXS/XS/S`, `IQ3_XXS/S`, `IQ4_XS`) with lazy BLAS-3 global residual updates and zero $H^{-1}$ matrix inversion—completely immune to rank-deficient Hessians.
3. **Full-Tuple LDLQ + 3-Stream Dual-Oracle Guard (`run_apex.py`, Pillar XI `T11e`):** Evaluates every matrix against Unsloth's own clean activation stream across both FineWeb and native `--jinja` Harmony slices, preventing Simpson's-paradox domain regressions.
4. **Zero-Contamination Diverse + Strict-Greedy `temp=0.0` Calibration:** Eliminates both the Harmony control-token nullspace blowup (`Boundary Law #9`) and `temp=0.6` CoT length inflation (`Boundary Law #11`).

---

## 3. Crown Jewel (`Pillar XII`) & 12-Pillar Lean 4 Proof Canon (`136` Theorems, `0 sorry`)

> **Crown-Jewel Monograph (3 pp., `0` warnings):** [`paper/crown_jewel_pillar12_master_kl_eiv.pdf`](paper/crown_jewel_pillar12_master_kl_eiv.pdf) · **Full Narrative:** [`theory/00_UNIFIED_THEORY.md`](theory/00_UNIFIED_THEORY.md)

All 12 pillars unify into one constrained minimax multi-channel KL problem over stock `llama.cpp` GGUF space $\mathcal{G}_{\mathrm{stock}}(\le B)$:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/figures/crown_jewel_pillar12_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/figures/crown_jewel_pillar12_light.png">
    <img alt="Pillar XII Crown-Jewel Master Constrained Multi-Channel KL Formulation, Exact EIV Optimum (T12c), and Finite-N Saturation Floor (T12f)" src="docs/figures/crown_jewel_pillar12_light.png" width="100%">
  </picture>
</p>

In **`Pillar XII`** (`T12a–T12h`), we prove the exact perfect-square EIV bias–variance optimum (`T12c`), zero-byte `output_norm` variance restoration (`T12d`), and the finite-$N$ Cantelli saturation floor (`T12f`)—which `E18b` directly confirmed on live 30B hardware.

Every module below is pure zero-dependency Lean 4.37.1 (`0` Mathlib, computable `QField` non-vacuity witnesses, verified `#print axioms` receipts):

| Pillar | Lean 4 Module | Theorems | Core Content | Receipt |
|---|---|---:|---|---|
| **I** | [`Pillar1_RateDistortion_LUT.lean`](formal/Pillar1_RateDistortion_LUT.lean) | 30 | Non-uniform bit-gain, mirror folding, Hadamard spike contraction, GPTQ-EM descent, branchless LUT | [`Pillar1`](formal/receipts/Pillar1_receipt.txt) |
| **II** | [`Pillar2_Calibration_EBMoE.lean`](formal/Pillar2_Calibration_EBMoE.lean) | 16 | MSE-optimal `EB-MoE` shrinkage, stock GGUF imatrix quotient realizability, router-margin bounds | [`Pillar2`](formal/receipts/Pillar2_receipt.txt) |
| **III** | [`Pillar3_PostRCO_Horizon_Gauge.lean`](formal/Pillar3_PostRCO_Horizon_Gauge.lean) | 15 | Horizon compounding, 15-format GGML homogeneity, `SalientRMSMomentum`, **W2A16 RMSNorm-fold blowup** | [`Pillar3`](formal/receipts/Pillar3_receipt.txt) |
| **IV** | [`Pillar4_SOTA_Breakthrough_T1_T4.lean`](formal/Pillar4_SOTA_Breakthrough_T1_T4.lean) | 11 | Embedding-vs-depth KKT, radial/angular Pythagoras floor, `IQ2_S`/`IQ3_S` closed-form lattice, `M-OPKL` | [`Pillar4`](formal/receipts/Pillar4_receipt.txt) |
| **V** | [`Pillar5_Polyak_Discrete_Descent.lean`](formal/Pillar5_Polyak_Discrete_Descent.lean) | 8 | Polyak efficiency-ranked multi-flip descent, $4L_0$ overshoot cliff, `IQ2_XXS` parity optimality, SNR ceiling | [`Pillar5`](formal/receipts/Pillar5_receipt.txt) |
| **VI** | [`Pillar6_NagiApex_QEP_KKT.lean`](formal/Pillar6_NagiApex_QEP_KKT.lean) | 9 | Damped QEP descent, Block-Cholesky Schur LDLQ, 16× GQA K/V dominance, AWQ gauge, `IQ3_XXS` argmin | [`Pillar6`](formal/receipts/Pillar6_receipt.txt) |
| **VII** | [`Pillar7_ParetoSOTA_Dominance.lean`](formal/Pillar7_ParetoSOTA_Dominance.lean) | 10 | Zero allocation deficit, early-layer compounding, simplex Pareto dominance, Cantelli win-rate bound | [`Pillar7`](formal/receipts/Pillar7_receipt.txt) |
| **VIII** | [`Pillar8_JinjaControlShift_Sprint.lean`](formal/Pillar8_JinjaControlShift_Sprint.lean) | 8 | Harmony control-token covariate shift, stopping-hazard length inflation, 5-channel simplex Pareto | [`Pillar8`](formal/receipts/Pillar8_receipt.txt) |
| **IX** | [`Pillar9_Nullspace_ForwardKL_Shrinkage.lean`](formal/Pillar9_Nullspace_ForwardKL_Shrinkage.lean) | 7 | Zero-Hessian Harmony nullspace `4.66×` blowup, Forward-KL logit-scale contraction $\beta^*=v/(v+s)$ | [`Pillar9`](formal/receipts/Pillar9_receipt.txt) |
| **X** | [`Pillar10_CalibrationSupport_DonorTradeoff.lean`](formal/Pillar10_CalibrationSupport_DonorTradeoff.lean) | 7 | Calibration support overfitting, convex-knee donor asymmetry (`0` FFN raids), token-cap truncation loss | [`Pillar10`](formal/receipts/Pillar10_receipt.txt) |
| **XI** | [`Pillar11_InversionFree_CDQuant_DualOracle.lean`](formal/Pillar11_InversionFree_CDQuant_DualOracle.lean) | 7 | Inversion-free `CDQuant` rank-deficiency immunity, monotone descent, 3-stream dual-oracle safety | [`Pillar11`](formal/receipts/Pillar11_receipt.txt) |
| **XII** | [`Pillar12_MasterKL_Saturation_EIV.lean`](formal/Pillar12_MasterKL_Saturation_EIV.lean) | 8 | **Crown Jewel:** Exact perfect-square EIV optimum $\alpha^\star$, `T12d` variance restoration, `T12f` saturation floor | [`Pillar12`](formal/receipts/Pillar12_receipt.txt) |
| **XIII** | [`Pillar13_SchurCDQ_DeployedOracle_ZeroLeak.lean`](formal/Pillar13_SchurCDQ_DeployedOracle_ZeroLeak.lean) | 7 | **Schur-CDQ & Zero-Leak:** Exact diagonal energy loss $\|q_{\mathrm{diag}}-q^\star\|_H^2 \equiv \rho^2\|q^\star\|_H^2$ (`T13b`), Schur precision (`T13c`), deployed-stream `hv_q` optimality (`T13d`), `Q4_K` 2D KKT (`T13e`) | [`Pillar13`](formal/receipts/Pillar13_receipt.txt) |
| **XIV** | [`Pillar14_OODTail_Condorcet_PostNorm.lean`](formal/Pillar14_OODTail_Condorcet_PostNorm.lean) | 13 | **OOD Tail & Condorcet (`E19`):** Post-norm rotation obstruction (`T14e`), bounded Huber-tail slope `≤1.50` (`T14d`), `4.6×` Condorcet `n=3` compression, Ledoit-Wolf shrinkage & `Plan S1a` exact byte witnesses | [`Pillar14`](formal/receipts/Pillar14_receipt.txt) |
| **Total** | **14 modules (`1,276` declarations)** | **156** | **Machine-checked end-to-end (`0 sorry`, core axioms only)** | [`verify_all.sh`](formal/verify_all.sh) |

---

## 4. Fourteen Empirical Boundary Laws (What Breaks at 2-Bit & Why)

Every failed branch was isolated to its mathematical root cause instead of discarded—full details and JSON receipts in [`theory/01_EMPIRICAL_SYNTHESIS.md`](theory/01_EMPIRICAL_SYNTHESIS.md) and [`experiments/INDEX.md`](experiments/INDEX.md):

| # | Boundary Law | Observed Failure Mode | Proven Root Cause / Cure |
|---:|---|---|---|
| **1** | **W2A16 Rotation Paradox** | Exact FP64 R1+R2 rotation made 2-bit `Qwen3-8B` **`3.3×–3.6×` worse** | Folding FP32 `RMSNorm` gains into 2-bit weights destroys the outlier shield (`Pillar3 :: T6`) |
| **2** | **Silent `IQ4_NL` MoE Fallback** | `llama-quantize IQ3_XXS` silently left **`97%`** of Nemotron at `4.5 bpw` | Inner dims not divisible by `QK_K=256` fall back silently; always audit GGUF headers |
| **3** | **Uniform-Step STE Cliff** | `Lion` / `AdamW` on discrete 4-bit scales blew KL `0.115 → 1.733` | Synchronized rounding cliff; use efficiency-ranked Polyak sweeps with held-out backtracking |
| **4** | **Super-Scale KL Inversion** | Cutting KL `-12.8%` on sharp `30B` dropped `MATH-500` `-1.40 pp` | Softening logits without angular code updates erodes Top-2 greedy reasoning margins |
| **5** | **`226K`-Token Post-Hoc SNR Wall** | Post-hoc `226K`-tok patching plateaued at `-5.3%` KL (`6/6` lattice backtracks) | Cannot overcome structural allocation gaps; compile directly from `BF16` at `~512K–1M` tok |
| **6** | **Silent `output.weight` Omission** | Default `llama-imatrix` skips `output.weight` (`416/417`), corrupting EvoPress | Always pass `--collect-output-weight` (upstream docs PR [`#35810`](https://github.com/ggml-org/llama.cpp/pull/35810)) |
| **7** | **Non-Pareto FineWeb Law** | Beating aggregate KL while losing FineWeb `+13.7%` lost `-1.34 pp` live | Never gate on aggregate KL; enforce per-domain Pareto dominance (`Pillar7 :: T7d`) |
| **8** | **Harmony Control Covariate Shift** | Plain-text `val_64` missed live `--jinja` template failures (`id >= 200000`) | Evaluate and calibrate directly on exact native chat-template control tokens (`Pillar8`) |
| **9** | **Harmony Nullspace `4.66×` Blowup** | Plain-text `Stage 3` beat FineWeb `-13.3%` yet exploded **`4.66×`** on `--jinja` | Zero Hessian energy in Harmony control-token subspace (`Pillar9 :: T9a`); cured in `E16/E17` |
| **10** | **Forward-KL Shrinkage (`4/4` runs)** | `16/16` Harmony KL sweep STILL inflated `MATH` length (`trunc 20/250`) | Forward-KL uniquely forces $\beta^*=v/(v+s)\lt 1$, compressing `<\|end\|>` margins (`Pillar9 :: T9b`) |
| **11** | **Support Overfit & FFN Donor Raid** | `n_cal=160` + `14` FFN donors (`1.47B` params) dropped `MATH-64` `-4.7 pp` | Use `>=512` diverse + greedy `temp=0.0` seqs & zero FFN downgrades (`Pillar10 :: T10a–b`) |
| **12** | **`E17` EIV Attenuation Nuance** | `E17` won `87.25%` SOTA & `-38.3%` LM-head MSE, yet FineWeb KL `+10.6%` | Asymmetric L2 on noisy $x_q$ + Bug #1 `-α·λ·I` contraction; diagnosed in `E18a` (`p50` `-10.7%` win, `p99` `+24.4%` spikes) |
| **13** | **Saturation Wall & Guard Fragmentation** | `E18b` hit `0.0764` KL (beating `10.72 GiB` XS `4/4`), yet `MATH` stayed `78.8%` & `MMLU` dropped `-4.0 pp` | Confirms `Pillar XII :: T12f` saturation floor; rejecting `60/417` mid-layer matrices fragmented autoregressive coherence (`p90 +60 tok`) |
| **14** | **Counterfactual `hv_u` Regret & Boilerplate Over-Filtering** | Comparing `W_cand(hv_q)` vs `W_s2(hv_u)` caused `E18b`'s `60/417` false rejections; naive 12-gram dedup dropped `132/132` Harmony seqs via Meta's 655-char system prompt | Gate strictly on deployed stream `hv_q` (`Pillar XIII :: T13d`, lifting wins to `416/417`); mask `df>=4` 8-gram template boilerplate before leak filtering (rescues `83` clean Harmony seqs while catching all `54` real leaks) |

---

## 5. Repository Map & Reproducibility

```text
theory/          Unified 13-pillar monograph, empirical synthesis (E01–E18c, 14 Boundary Laws), roadmap & open problems
formal/          13 pure Lean 4.37.1 proof pillars (143 numbered theorems / 1,140 decls, 0 sorry) + verify_all.sh + axiom receipts
src/nagi_quant/  13-format bit-exact GPU GGML codecs, Block-Newton Schur Nagi-CDQ, zero-leak split, pooled dual-metric eval harness
tests/           111/111 pytest suite (all 15 GGML formats, Block-Newton Schur CDQ, NaN-hardening, zero-leak filter, dual-metric eval)
experiments/     Master ledger (INDEX.md), experiment plans (E18a/E18b/E18c), and all raw JSON benchmark & diagnostic receipts
paper/           Crown-Jewel Monograph PDF (Pillar XII, 3 pp.) + Technical Report PDF (v1.0.1, 8 pp.) + LaTeX sources
docs/            Technical reports, Hugging Face Model Card mirror & publication benchmark figures
```

### Run All 140 Unit Tests Locally
```bash
PYTHONPATH=src uv run --with torch --with numpy --with gguf --with jsonschema --with pytest pytest -v tests/
```

### Re-Verify All 156 Lean 4 Theorems (`0 sorry`, Core Axioms Only)
```bash
./formal/verify_all.sh
```

---

## 6. Citation & License

Released under the [Apache-2.0 License](LICENSE). If you build on the Lean 4 theorems, empirical boundary laws, or `Nagi-CDQ` GGUF compiler:

```bibtex
@techreport{duong2026nagiquanttheory,
  author      = {Duong, Quan},
  title       = {Why Extreme Sub-4-Bit Quantization Fails on Reasoning LLMs: 12 Empirical Boundary Laws, 128 Machine-Checked Lean 4 Theorems, and Inversion-Free Stock-GGUF Compilation (Nagi-CDQ)},
  institution = {Independent Research},
  year        = {2026},
  month       = dec,
  doi         = {10.5281/zenodo.25604534},
  url         = {https://github.com/nagisanzenin/nagi-quant}
}
```
