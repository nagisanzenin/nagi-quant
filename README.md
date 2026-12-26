# `nagi-quant`

**Sub-10 GiB 2-Bit Flagship LLM Quantization in Unmodified Stock `llama.cpp` — Open-Source `Nagi-CDQ` + Tail-Aware OPKL Compiler, 16 Lean 4 Proof Pillars & 22 Empirical Boundary Laws**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25604534.svg)](https://doi.org/10.5281/zenodo.25604534)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Lean 4.37.1](https://img.shields.io/badge/Lean%204.37.1-187%20Theorems%20%7C%200%20sorry-1D4ED8.svg)](formal/verify_all.sh)
[![Tests](https://img.shields.io/badge/pytest-174%2F174%20PASS-1D4ED8.svg)](tests/)

**Author:** Duong Quan (`nagisanzenin`)  
**Quick Links:** [**Hugging Face Flagship `E20` Weights (`9.9998 GiB`)**](https://huggingface.co/nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-GGUF) · [**Crown-Jewel Monograph PDF (`Pillar XII`, 3 pp.)**](paper/crown_jewel_pillar12_master_kl_eiv.pdf) · [**Technical Report PDF (`v1.0.1`, 8 pp.)**](paper/nagi_quant_theory_v1.pdf) · [**`llama.cpp` Discussion #35799**](https://github.com/ggml-org/llama.cpp/discussions/35799) · [**`llama.cpp` PR #35810**](https://github.com/ggml-org/llama.cpp/pull/35810) · [**Companion `Qwen3-8B` GGUF**](https://huggingface.co/nagisanzeninz/Qwen3-8B-Nagi-GGUF) · [**Research Protocol Skill**](https://github.com/nagisanzenin/formal-empirical-research)

![Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS E20 Gold n=3 Benchmark Overview](docs/figures/e20_nagi_iq2_xxs_benchmark.png)

> **Why this repository is open:** Most extreme GGUF quantization pipelines publish only cherry-picked weights without disclosing the mathematical theory, calibration recipe, failure modes, or negative results. This repository publishes the complete scientific record under Apache-2.0 — **16 self-contained pure Lean 4.37.1 proof pillars (`187` axiom-audited headline theorems / `1,666` declarations, `0 sorry`, core axioms only, `QField` non-vacuity witnesses)**, **all 23 experiment suites (`E01–E21`, including `E18a/b/c`) including every falsified branch and `22` Empirical Boundary Laws**, and the **bit-exact GPU GGML `Nagi-CDQ` + Tail-Aware OPKL compiler (`174/174 pytest PASS`)**.

---

## 1. Concluded `< 10.0000 GiB` Flagship Campaign (`Muse-Glimmer-1.5-30B`, Full Gold `n = 3`)

All Gold-Standard `n = 3` evaluations run identically on **unmodified stock `llama-server`** (`-ngl 99 -fa on --jinja`, `temp=0.6`, `top_p=0.95`, `top_k=40`, `reasoning_effort=low`, uniform `max_tokens=8192`, `ctx_size=10240`, `v2` canonical + symbolic grader, `0` C++ changes, `0` custom kernels) and pass **`3/3` bit-exact logit parity** against PyTorch (`verify-logits`).

> **Radical Honesty Summary (Zero Spin):** On `Muse-Glimmer-1.5-30B` `< 10.0000 GiB` under full `Gold n = 3` (`2,792/2,792` generations), **`Nagi E20` (`9.9998 GiB`, `3.084 bpw` at `27.855B` params vs `Unsloth` `3.085 bpw`)** is our cleanest shipped artifact: **`1/2,792` (`0.036%`) loops (`0/492` HumanEval loops)**, **`-18.5%` lower BF16 Teacher KL across `12/12` zero-leak `val_128` channels**, **`-8.4%` fewer completion tokens**, **`+2.00 pp` `MMLU-Pro STEM` `pass@1` & `maj@3`**, **pure 3-Bench Macro `maj@3` `96.17%` vs `95.63%` (`+0.53 pp`)**, and **`100.0%` Strict JSON-200**. On 3-Benchmark Macro `avg@3`, `E20` achieves **`94.64%` vs `Unsloth UD-IQ2_XXS` `95.08%` (`-0.44 pp`, `SE = 0.35 pp`, statistically tied: `perm p = 0.216`, `Wald z p = 0.213`; per-benchmark deltas MATH `-0.73 pp` [`perm p = 0.088`, `Wald z p = 0.062`], MMLU `-0.17 pp` [`perm p = 1.000`, `Wald z p = 0.842`], HE `-0.41 pp` [`perm p = 0.688`, `Wald z p = 0.415`]; [`e20_vs_unsloth_paired_audit.json`](experiments/receipts/e20_vs_unsloth_paired_audit.json))** — **we do NOT claim to have beaten Unsloth on Macro `avg@3`**. Prior `E19`'s paired `95.53%` headline was inflated by censored straggler survivorship bias (`38` missing deadline gens, **Boundary Law #18**), and `E21-C2` (`94.44%–94.57%`, `3/2,792` loops/runaways despite `-23.0%` KL and `4/4` non-long-tail STEM subject wins) was cleanly withheld from Hugging Face, proving **Boundary Laws #21–#22** (`~0.99 pp` BF16 saturation ceiling).

| Metric (Full Gold `n = 3`: `2,792` gens + `131K`-tok zero-leak `val_128`) | `BF16` Ref (`51.90 GiB`) | `Unsloth UD-IQ2_XXS` (`10.0029 GiB`) | `Nagi E18c` *(zero-leak CDQ)* | `Nagi E19` *(censored `2,754/2,792`)* | **`Nagi E20` LIVE (`9.9998 GiB`, Shipped)** | `Nagi E21-C2` *(withheld, `2,790/2,792`)* |
|---|---:|---:|---:|---:|---:|---:|
| **Exact Size / BPW (`27.855B`) / `< 10 GiB`?** | `51.90 GiB` | `10.0029 GiB` (`3.085 bpw`, *over*) | `9.9999 GiB` (`3.084 bpw`) | `9.9983 GiB` (`3.083 bpw`) | **`9.9998 GiB` (`3.084 bpw`, `-3.25 MiB`)** | `9.9996 GiB` (`3.084 bpw`, `-3.43 MiB`) |
| **GGUF `general.file_type` / Coverage** | `32` | `19` / `2,792/2,792` | `19` / `2,792/2,792` | `19` / `2,754/2,792` *(biased)* | **`19` / `2,792/2,792` (`100%`)** | `19` / `2,790/2,792` *(`2` `he_145` missing)* |
| **3-Bench Macro `avg@3` (Full)** | `~96.07%` *(ceiling est.)* | **`95.08%`** | `94.28%` | *`95.53%` paired (Law #18)* | **`94.64%`** *(`-0.44 pp`, `perm p = 0.216`, `z p = 0.213`)* | `94.44%–94.57%` |
| **Pure 3-Bench Macro `maj@3` / `pass@1`** *(HE `maj@3` ≥ 2/3)* | — | `95.63%` / `94.86%` | `94.86%` / `94.23%` | *`96.33%*` / `95.95%` paired* | **`96.17%` (`+0.53 pp`)** / `94.73%` | — |
| **MATH-500 (`500`, `avg@3` / `maj@3`)** | `~99.2%` *(4 `0/12` items, incl. 2 v2-grader artifacts)* | **`97.47%`** / `98.40%` | `96.53%` / `98.20%` | `97.38%` / `98.78%` *(paired)* | `96.73%` / `98.00%` | `96.33%` |
| **MMLU-Pro STEM (`200`, `avg@3` / `maj@3` / `pass@1`)** | `87.50%` *(n=1; Eng `86.67%`)* | **`88.17%`** / `88.50%` / `87.00%` *(Eng `80.0%`)* | `87.33%` / `87.00%` / `86.50%` | `90.62%` / `91.44%` / `91.71%` *(paired)* | `88.00%` / **`90.50%` (`+2.00 pp`)** / **`89.00%` (`+2.00 pp`)** *(Eng `77.8%`)* | `88.00%` *(**`4/4` non-Eng win `90.8% vs 89.7%`**, Eng `75.6%`)* |
| **HumanEval (`164`, `avg@3` / `maj@3` / `pass@1`)** | — | **`99.59%`** / `100.00%` / `99.39%` | `98.98%` / `99.39%` / `99.39%` | `98.58%` / `98.78%` / `98.17%` *(`3` loops)* | **`99.19%` / `100.00%` / `99.39%`** *(`0/492` loops!)* | `98.98%–99.39%` *(`2` `he_145` runaways)* |
| **Strict JSON-200 / Total Loops** | `0` loops | `100.0%` / **`0/2,792` (`0.000%`)** | `100.0%` / `6/2,792` (`0.215%`) | `100.0%` / `3/2,754` (`0.109%`) *(+4–7 censored)* | **`100.0%` / `1/2,792` (`0.036%`)** | `100.0%` / `3/2,792` |
| **Total Completion Tokens (vs Unsloth)** | `80,969` *(404.9/q, MMLU n=1)* | `1,064,291` (`2,127.5s`) | `1,051,399` (`-1.2%`) | *(incomplete)* | **`974,496` (`-8.4%`, `2,050.9s`)** | *(2,790 rows)* |
| **`val_128` 6-Channel Composite KL (`131K` tok)** | `0.000` | `0.15022` | — | **`0.11318` (`-24.7%`, 12/12)** | **`0.12250` (`-18.5%`, 12/12)** | **`0.11564` (`-23.0%`, 12/12)** |
| **`val_128` FineWeb Mean / `p99` / `max` / Margin** | `0` | `0.0821 / 0.931 / 8.63 / 0.303` | `+4.1%` *(val_64)* | **`0.0712 / 0.777 / 7.16 / 0.247`** | **`0.0726 / 0.813 / 8.43 / 0.259`** | **`0.0714 / 0.806 / 7.74 / 0.254`** |
| **`val_128` STEM / Math / Code / Sci / Ctrl KL** | `0` | `0.0387 / 0.0823 / 0.1113 / 0.1172 / 0.2839` | — | **`0.0352 / 0.0595 / 0.0741 / 0.0905 / 0.1677`** | **`0.0366 / 0.0611 / 0.0804 / 0.0977 / 0.1844`** | **`0.0360 / 0.0585 / 0.0750 / 0.0889 / 0.1832`** |
| **Legacy `val_64` Overall / FineWeb KL** | `0` | `0.09409 / 0.08238` | `0.08060 / 0.08569` | **`0.07586 / 0.07448`** | **`0.08313 / 0.07597`** | **`0.07981 / 0.07454`** |

### Verified Cross-Scale Wins & Methodological Breakthroughs (`1.7B → 30B`, Live Stock `llama.cpp`)

| Model & Format | Method | Key Verified Gain vs. Strongest Baseline | Receipts |
|---|---|---|---|
| **`Qwen3-8B` Native 2-Bit `IQ2_XXS`** (`2.319 GiB`) | `Nagi-OPKL` (`5.0m` H100) | **`+13.87 pp` GSM8K** (`66.57% → 80.44%`), **`+11.80 pp` MATH-500** (`26.0% → 37.8%`), `100%` JSON, `5.6×` fewer loops | [`experiments/receipts/gguf_opkl_qwen3_8b/`](experiments/receipts/gguf_opkl_qwen3_8b/) |
| **`Qwen3-8B` `Q2_K`** (`3.056 GiB`) | `GSQ + Nagi-OPKL` (`3.4m` H100) | Beats `ISTA-DASLab GSQ Q2_K` SOTA by **`+2.60 pp` MATH-500** (`49.8% → 52.4%`), `+1.22 pp` Avg Math | [`experiments/receipts/gguf_opkl_qwen3_8b/`](experiments/receipts/gguf_opkl_qwen3_8b/) |
| **`Muse-Glimmer-1.5-30B` `IQ2_XS`** (`10.235 GiB`) | `GSQ-RCO + Post-RCO OPKL` (`0 B` diff) | Beats `ISTA-DASLab GSQ-RCO` by **`+1.80 pp` MATH-500**, **`+3.66 pp` HumanEval** (`2.0×` faster), **`+1.32 pp` 3-Bench Avg** | [`experiments/receipts/post_rco_glimmer_30b/`](experiments/receipts/post_rco_glimmer_30b/) |
| **Dense `50/50` On-Policy `imatrix`** (`1.7B–30B`) | Byte-identical `llama-imatrix` scaling | **`4/4` wins:** `Qwen3-1.7B` `+3.70 pp`, `Qwen3-8B` `+2.55 pp`, `Glimmer-30B IQ3_XXS` `+0.80 pp` MATH-500 (`100%` JSON) | [`experiments/INDEX.md`](experiments/INDEX.md) |
| **`Muse-Glimmer-1.5-30B` `< 10 GiB` Compiler Milestones** (`E18c–E21`) | `Schur-CDQ`, `VO-gauge`, `T2b-HiSNR`, `Zero-Leak OOD Gate` | **`-18.5%` to `-24.7%` BF16 KL across `12/12` channels**, **`4/4` `VO-gauge` MSE accepts**, **`172` (`E20`) & `303` (`E21-C1`) accepted discrete `ls` flips**, **`4/4` non-long STEM subject wins (`E21-C2`)**, and **Zero-Leak `192`-gen OOD Gate** | [`theory/01_EMPIRICAL_SYNTHESIS.md`](theory/01_EMPIRICAL_SYNTHESIS.md) |

---

## 2. How `Nagi-CDQ` + Tail-Aware OPKL Works (`0` Format Changes, Stock `llama.cpp`)

1. **Zero-NoPE Surgical Bit Allocation (`Plan A1` in `E20`, `Pillar X/XV`):** Keeps all `13/13` Global NoPE layers (`L3, 7, ..., 51`) and all FFN/output tensors untouched, trimming strictly `< 10.0000 GiB` via `4` late SWA `attn_q` donors (`L30, 38, 44, 45`; `413/417` Unsloth tensors kept bit-exact). *(As `E21-Ultimate` proved in **Boundary Law #21**, expanding even to `12–18` SWA-only `attn_q` donors trades long-horizon math for short-context KL.)*
2. **Inversion-Free Block-Newton Schur `CDQuant` + Ledoit-Wolf Shrinkage (`apex_ldlq.py`, `Pillars XI, XIII, XIV`):** Directly minimizes the exact asymmetric quadratic objective $\mathrm{tr}(Q H_{\mathrm{obj}} Q^\top - 2 Q P^\top)$ over native GGML 256-weight super-blocks (`IQ2_XXS/XS/S`, `IQ3_XXS/S`, `IQ4_XS`, `Q4_K`) using FP64 block-inverted Schur precision (`T13a–T13c`), Ledoit-Wolf shrinkage ($\eta = 0.28$, `T14a`), Zero-QEP OOD protection, and deployed-stream (`hv_q`) gating (`T13d`).
3. **Scale-Locked Tail-Aware OPKL + Polyak `T2b` Discrete Sweeps (`run_sprint.py`, `Pillars XIV–XV`):** Single-pass `1.97M`-token (`1,920` seqs, `80%` zero-leak off-policy + `20%` filtered `T=0.6` on-policy) E2E scale/norm optimization combining policy-split `FKL + 4·JSD` / `SkewRKL`, symmetric `Huber-Tail`, scale-invariant Top-2 margin hinge (`T15b`), Huber-clipped per-sequence `beta_top10` floors, hard-frozen `104` `attn_q/k_norm` + `output_norm = 1.000000` + `output.weight`, and relative-gated Polyak `T2b` sub-scale flips (`172` accepted in `E20`, `303` in `E21-C1`).
4. **Zero-Leak Audit & Fail-Closed Evaluation (`eval_harness.py`, `Pillar XV`):** Boilerplate-aware 12-gram + 48-char substring deduplication against all `14,215` eval items (incl. all `12,032` `MMLU-Pro` test questions), 3-channel loop detection (`16-gram` + `???` motif + monotonic arithmetic spiral), `flush_every=4` + `SIGTERM` drain, and a Zero-Leak `192`-gen OOD Gate (`suite.json`).

---

## 3. Sixteen-Pillar Pure Lean 4 Proof Canon (`187` Theorems, `0 sorry`)

> **Crown-Jewel Monograph (3 pp., `0` warnings):** [`paper/crown_jewel_pillar12_master_kl_eiv.pdf`](paper/crown_jewel_pillar12_master_kl_eiv.pdf) · **Complete 16-Pillar Theory:** [`theory/00_UNIFIED_THEORY.md`](theory/00_UNIFIED_THEORY.md)

All 16 pillars unify into one constrained minimax multi-channel KL & horizon-fidelity framework over stock `llama.cpp` GGUF space $\mathcal{G}_{\mathrm{stock}}(\le B)$:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/figures/crown_jewel_pillar12_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/figures/crown_jewel_pillar12_light.png">
    <img alt="Pillar XII Crown-Jewel Master Constrained Multi-Channel KL Formulation, Exact EIV Optimum (T12c), and Finite-N Saturation Floor (T12f)" src="docs/figures/crown_jewel_pillar12_light.png" width="100%">
  </picture>
</p>

Every Lean 4 module is pure zero-dependency Lean 4.37.1 (`0` Mathlib, computable `QField` non-vacuity witnesses, verified `#print axioms` receipts):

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
| **XIII** | [`Pillar13_SchurCDQ_DeployedOracle_ZeroLeak.lean`](formal/Pillar13_SchurCDQ_DeployedOracle_ZeroLeak.lean) | 8 | **Schur-CDQ & Zero-Leak:** Diagonal loss $\|q_{\mathrm{diag}}-q^\star\|_H^2 = \rho^2\|q^\star\|_H^2$ (`T13b`), Schur precision (`T13c`), deployed `hv_q` gate (`T13d`), `Q4_K` 2D KKT (`T13e`) | [`Pillar13`](formal/receipts/Pillar13_receipt.txt) |
| **XIV** | [`Pillar14_OODTail_Condorcet_PostNorm.lean`](formal/Pillar14_OODTail_Condorcet_PostNorm.lean) | 13 | **OOD Tail & Condorcet (`E19`):** Post-norm rotation obstruction (`T14e`), Huber-tail slope `≤1.50` (`T14d`), `4.6×` Condorcet `n=3` compression, Ledoit-Wolf shrinkage | [`Pillar14`](formal/receipts/Pillar14_receipt.txt) |
| **XV** | [`Pillar15_ScaleBypass_ExposureBifurcation_Censoring.lean`](formal/Pillar15_ScaleBypass_ExposureBifurcation_Censoring.lean) | 15 | **Scale Bypass, Attractor & Censoring (`E19→E20`):** RMSNorm nullspace bypass (`T15a`), asymmetric Huber & `185×` flipped-margin collapse (`T15b`), DC-bias Pythagoras & NoPE amplification (`T15c`), $K$-step attractor trap (`T15d`), straggler survivorship bias (`T15e`) | [`Pillar15`](formal/receipts/Pillar15_receipt.txt) |
| **XVI** | [`Pillar16_HorizonAntiProxy_AttnQRouting_SaturationLimit.lean`](formal/Pillar16_HorizonAntiProxy_AttnQRouting_SaturationLimit.lean) | 15 | **Horizon Cliff & Anti-Proxy (`E20–E21`):** Premature-exit cliff (`T16a`, Law #19), bounded `4·JSD` secant decay & Stage-2 KV leverage (`T16b`, Law #20), `attn_q` donor horizon trade-off (`T16c`, Law #21), `seq_len=1024` Teacher-KL anti-proxy (`T16d`, Law #22), unbiased finite-$n$ Bernoulli variance & sharp Cantelli second-moment bound (`T16e`) | [`Pillar16`](formal/receipts/Pillar16_receipt.txt) |
| **Total** | **16 modules (`1,666` declarations)** | **187** | **Machine-checked end-to-end (`0 sorry`, core axioms only)** | [`verify_all.sh`](formal/verify_all.sh) |

---

## 4. Twenty-Two Empirical Boundary Laws (`#1–#22`: What Breaks at 2-Bit & Why)

Every failed or mixed branch was isolated to its mathematical root cause instead of buried — complete receipt-exact tables in [`theory/01_EMPIRICAL_SYNTHESIS.md`](theory/01_EMPIRICAL_SYNTHESIS.md) and [`experiments/INDEX.md`](experiments/INDEX.md):

| # | Boundary Law | Observed Failure Mode | Proven Root Cause / Cure |
|---:|---|---|---|
| **1** | **W2A16 Rotation Paradox** | Exact FP64 R1+R2 rotation made 2-bit `Qwen3-8B` **`3.3×–3.6×` worse** | Folding FP32 `RMSNorm` gains into 2-bit weights destroys the outlier shield (`Pillar III :: T6`) |
| **2** | **Silent `IQ4_NL` MoE Fallback** | `llama-quantize IQ3_XXS` silently left **`97%`** of Nemotron at `4.5 bpw` | Inner dims not divisible by `QK_K=256` fall back silently; always audit GGUF headers |
| **3** | **Uniform-Step STE Cliff** | `Lion` / `AdamW` on discrete 4-bit scales blew KL `0.115 → 1.733` | Synchronized rounding cliff; use efficiency-ranked Polyak sweeps with held-out backtracking |
| **4** | **Super-Scale KL Inversion** | Cutting KL `-12.8%` on sharp `30B` dropped `MATH-500` `-1.40 pp` | Softening logits without angular code updates erodes Top-2 greedy reasoning margins |
| **5** | **`226K`-Token Post-Hoc SNR Wall** | Post-hoc `226K`-tok patching plateaued at `-5.3%` KL (`6/6` lattice backtracks) | Cannot overcome structural allocation gaps; compile directly from `BF16` at `~1M–2M` tok |
| **6** | **Silent `output.weight` Omission** | Default `llama-imatrix` skips `output.weight` (`416/417`), corrupting EvoPress | Always pass `--collect-output-weight` (upstream docs PR [`#35810`](https://github.com/ggml-org/llama.cpp/pull/35810)) |
| **7** | **Non-Pareto FineWeb Law** | Beating aggregate KL while losing FineWeb `+13.7%` lost `-1.34 pp` live | Never gate on aggregate KL; enforce per-domain Pareto dominance (`Pillar VII :: T7d`) |
| **8** | **Harmony Control Covariate Shift** | Plain-text `val_64` missed live `--jinja` template failures (`id >= 200000`) | Evaluate and calibrate directly on exact native chat-template control tokens (`Pillar VIII`) |
| **9** | **Harmony Nullspace `4.66×` Blowup** | Plain-text `Stage 3` beat FineWeb `-13.3%` yet exploded **`4.66×`** on `--jinja` | Zero Hessian energy in Harmony control-token subspace (`Pillar IX :: T9a`); cured in `E16/E17` |
| **10** | **Forward-KL Shrinkage (`4/4` runs)** | `16/16` Harmony KL sweep STILL inflated `MATH` length (`trunc 20/250`) | Forward-KL uniquely forces $\beta^*=v/(v+s)<1$, compressing `<\|end\|>` margins (`Pillar IX :: T9b`) |
| **11** | **Support Overfit & FFN Donor Raid** | `n_cal=160` + `14` FFN donors (`1.47B` params) dropped `MATH-64` `-4.7 pp` | Use `>=512` diverse + greedy `temp=0.0` seqs & zero FFN downgrades (`Pillar X :: T10a–b`) |
| **12** | **`E17` EIV Attenuation Nuance** | `E17` won `-38.3%` LM-head MSE, yet FineWeb KL rose `+10.6%` | Asymmetric L2 on noisy $x_q$ + Bug #1 `-α·λ·I` contraction (`p50` `-10.7%` win, `p99` `+24.4%` spikes) |
| **13** | **Saturation Wall & Guard Fragmentation** | `E18b` hit `0.0764` KL (beating `10.72 GiB` XS `4/4`), yet `MMLU` dropped `-4.0 pp` | Confirms `Pillar XII :: T12f` saturation floor; `60/417` guard rejections fragmented mid-layer attention |
| **14** | **Counterfactual `hv_u` Regret & Boilerplate Filter** | Comparing `W_cand(hv_q)` vs `W_s2(hv_u)` caused `60/417` false rejections; naive 12-gram dedup dropped `132/132` Harmony seqs | Gate strictly on deployed `hv_q` (`Pillar XIII :: T13d`, `416/417` wins); mask `df>=4` 8-gram boilerplate (`E18c`, closing Issue #1) |
| **15** | **RMSNorm Bypass, `185×` Flipped-Margin & Asym Huber** | Even with frozen `output_norm=1.0`, `E19` `beta_top10` crashed `-0.014` on Harmony Math/Code | Upstream norms route energy into nullspace (`T15a`); un-normalized flipped margin (`185×` stronger on Code) + pure-FKL Huber shrink `β` (`T15b`); **cured in `E20`** |
| **16** | **Teacher-Forced KL vs. Attractor Bifurcation** | `E19` cut Code `p99 -40.1%` & `max -44.1%` yet hit `3` `8,192`-tok HE loops (`he_145`, `he_39` `+2` spiral) | $+0.06$ self-loop shift ($p = 0.85 \to 0.91$) amplifies 20-step trap `(0.91/0.85)^20 = 3.91×` while perturbing 1-step KL `< 10⁻⁵` nats (`T15d`); catch via 3-channel loop detector |
| **17** | **Late-NoPE `dmin` Stripping DC-Bias** | `S1a` alone (`4` late NoPE `attn_q` donors) had `4/12` `he_145` runaways (`1` motif loop) | `Q4_K → IQ4_XS` strips `dmin`, injecting block DC bias into RoPE-free Global NoPE layers (`T15c`); **cured in `E20`** (`0/492` HE loops!) |
| **18** | **Censored Straggler Survivorship Bias** | `E19` `38` missing gens & Canary `Arm C` `4/12` censored `>2,504`-tok slots inflated headlines `+0.7–1.8 pp` | Missing stragglers strictly underperform (`T15e`); require `100%` `2,792/2,792` single-pooled completion + `flush_every=4` + `SIGTERM` drain |
| **19** | **Over-Sharpening & `seq_len=1024` Premature-Exit Cliff** | `E20` lost `-7.1 pp` vs Unsloth (`-9.1 pp` vs `E19`) on `MATH [1024, 2048)`; completion density plunged `0.99× → 0.54×` | Pulling `β → 1.000` + `ctrl_weight=2.5` + `n_predict=1024` Math OP over-sharpened early `<\|end\|>` exits (`25/29 = 86.2%` of losses shorter, `25/28 = 89.3%` non-loop, `-37.5%` verification markers, `T16a`) |
| **20** | **Bounded `4·JSD` Saturation & Early-K/V Lever** | Dropping `S1a`'s `20` KV upgrades drove `71.1%` of `E20` KL gap (`166.2%` Math); Huber on `4·JSD` left `fw_max = 8.43` | `4·JSD ≤ 4 ln 2 ≈ 2.77` saturates on extreme flipped-token outliers (`105.6%` of `fw_max` gap, `T16b`) |
| **21** | **`attn_q` Donor Horizon Trade-Off** | Even with `0` NoPE donors & `4/4` VO-gauge, `12–18` SWA `attn_q` donors (`S2-L23`/`S2-18SWA`) cut Hard OOD Math `-6.2` to `-7.8 pp` BEFORE Stage 3 | `attn_q` precision governs multi-hop routing past `1,024` tok (`T16c`): boosts short Code (`92.2%`) while hurting Olympiad Math & reviving `he_145` |
| **22** | **Short-Horizon `seq_len=1024` Teacher-KL Anti-Proxy** | `E21-C2` cut `val_128` KL `-23.0%` & won `4/4` non-long STEM subjects (`+1.1 pp`), yet dropped `-22.2 pp` on `MATH [2048, ∞)` & `-4.4 pp` on `MMLU Eng` | Within `~0.99 pp` of BF16 (`96.07%` vs `95.08%`), `1024`-tok scale/norm optimization is an anti-proxy for `[2048, 8192]` self-verification (`T16d–T16e`) |

---

## 5. Repository Map, Acknowledgments & Reproducibility

```text
theory/          Unified 16-pillar monograph, empirical synthesis (E01–E21, 22 Boundary Laws), roadmap & open problems
formal/          16 pure Lean 4.37.1 proof pillars (187 axiom-audited headline theorems / 1,666 decls, 0 sorry) + verify_all.sh + axiom receipts
src/nagi_quant/  13-format bit-exact GPU GGML codecs, Schur Nagi-CDQ, Tail-Aware OPKL, zero-leak split, pooled v2 eval & OOD gate
tests/           174/174 pytest suite (all 15 GGML formats, Schur CDQ, VO-gauge, T2b-HiSNR, zero-leak filter, 3-ch loop detector)
experiments/     Master ledger (INDEX.md), experiment plans, and raw JSON benchmark & diagnostic receipts
paper/           Crown-Jewel Monograph PDF (Pillar XII, 3 pp.) + Technical Report PDF (v1.0.1, 8 pp.) + LaTeX sources
docs/            Technical reports, Hugging Face Model Cards & publication benchmark figures
```

### Community Acknowledgments
- Retroactive thanks to **Chris ([`@scientist42-lab`](https://github.com/scientist42-lab))** for filing [GitHub Issue #1](https://github.com/nagisanzenin/nagi-quant/issues/1), identifying the `E17` validation/inference mismatch issues (including `val_24 ⊂ val_64` overlap, counterfactual `hv_u` fallback, `general.file_type` metadata, and the `gguf_rotate.py` / inference mismatch audit trail) that directly catalyzed our zero-leak rebuild (`E18c`) and the full `v2` paired Gold `n = 3` audit pipeline.

### Run All 174 Unit Tests Locally
```bash
PYTHONPATH=src uv run --with torch --with numpy --with gguf --with jsonschema --with pytest pytest -v tests/
```

### Re-Verify All 187 Lean 4 Theorems (`16` Pillars, `0 sorry`, Core Axioms Only)
```bash
./formal/verify_all.sh
```

---

## 6. Citation & License

Released under the [Apache-2.0 License](LICENSE). If you build on the Lean 4 theorems, empirical boundary laws, or `Nagi-CDQ` + Tail-Aware OPKL compiler:

```bibtex
@techreport{duong2026nagiquanttheory,
  author      = {Duong, Quan},
  title       = {Why Extreme Sub-4-Bit Quantization Fails on Reasoning LLMs: 22 Empirical Boundary Laws, 187 Machine-Checked Lean 4 Theorems Across 16 Proof Pillars, and Stock-GGUF Compilation (Nagi-CDQ + Tail-Aware OPKL)},
  institution = {Independent Research},
  year        = {2026},
  month       = dec,
  doi         = {10.5281/zenodo.25604534},
  url         = {https://github.com/nagisanzenin/nagi-quant}
}
```
