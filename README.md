# `nagi-quant`

**Sub-10 GiB 2-Bit Flagship LLM Quantization in Unmodified Stock `llama.cpp` — Open-Source `Nagi-CDQ` Compiler, 136 Lean 4 Proofs & 13 Empirical Boundary Laws**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25604534.svg)](https://doi.org/10.5281/zenodo.25604534)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Lean 4.37.1](https://img.shields.io/badge/Lean%204.37.1-136%20Theorems%20%7C%200%20sorry-2ea44f.svg)](formal/verify_all.sh)
[![Tests](https://img.shields.io/badge/pytest-64%2F64%20PASS-2ea44f.svg)](tests/)

**Author:** Duong Quan (`nagisanzenin`)  
**Quick Links:** [**Hugging Face Flagship Weights (`<10 GiB`)**](https://huggingface.co/nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-GGUF) · [**Crown-Jewel Monograph PDF (`Pillar XII`, 3 pp.)**](paper/crown_jewel_pillar12_master_kl_eiv.pdf) · [**Technical Report PDF (`v1.0.1`, 8 pp.)**](paper/nagi_quant_theory_v1.pdf) · [**`llama.cpp` Discussion #35799**](https://github.com/ggml-org/llama.cpp/discussions/35799) · [**`llama.cpp` PR #35810**](https://github.com/ggml-org/llama.cpp/pull/35810) · [**Companion `Qwen3-8B` GGUF**](https://huggingface.co/nagisanzeninz/Qwen3-8B-Nagi-GGUF) · [**Research Protocol Skill**](https://github.com/nagisanzenin/formal-empirical-research)

![Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS Paired Benchmark Overview](docs/figures/e17_nagi_iq2_xxs_benchmark.png)

> **Why this repository is open:** Most extreme GGUF quantization pipelines ship only final weights without exposing the mathematical theory, calibration recipe, failure modes, or solver code. This repository publishes the complete scientific record under Apache-2.0—**12 self-contained Lean 4 proof pillars (`136` named theorems / `742` declarations, `0 sorry`, core axioms only)**, **18 full experiment suites (`E01–E18b`) including every negative result and `13` Empirical Boundary Laws**, and the **bit-exact GPU GGML `Nagi-CDQ` compiler (`64/64 pytest PASS`)**.

---

## 1. Flagship Result: New `< 10 GiB` 2-Bit Pareto Frontier (`Muse-Glimmer-1.5-30B`)

All benchmarks run identically on **unmodified stock `llama-server`** (`-ngl 999 -fa on --jinja`, greedy `temp=0.0`, `reasoning_effort=low`, `0` C++ changes, `0` custom kernels) and pass **`3/3` bit-exact logit parity** against PyTorch (`verify-logits`).

| Metric (`1,064`-Prompt Paired Suite + `65,536`-tok `val_64`) | `Unsloth UD-IQ2_XXS` (`10.0029 GiB`) | **`Nagi-CDQ E17` LIVE (`9.9983 GiB`, `-4.79 MiB`)** | `Nagi-CDQ v2 E18b` (`9.9983 GiB`, *withheld*) | `Unsloth UD-IQ2_XS` (`10.7179 GiB`, `+737 MiB`) |
|---|---:|---:|---:|---:|
| **Full 3-Bench Macro Average** | `86.68%` | **`87.25%` (`+0.57 pp` SOTA)** | `85.92%` *(guard fragmentation)* | `86.55%` *(1024-tok ref)* |
| **MMLU-Pro STEM (`200`, `max_tok=1024`)** | `83.50%` (`167/200`, `trunc=18`) | **`86.00%` (`172/200`, `+2.50 pp`, `17.5%` faster)** | `82.00%` (`164/200`, `trunc=20`) | `84.50%` (`169/200`) |
| **HumanEval (`164`)** | `96.95%` (`159/164`) | **`96.95%` (`159/164` ceiling tie)** | `96.95%` (`159/164`) | `96.95%` (`159/164`) |
| **Full MATH-500 (`500`, `max_tok=2048`)** | `79.60%` (`398/500`) | **`78.80%` (`394/500`, `2×` fewer loops)** | `78.80%` (`394/500`, `trunc=8`) | `78.20%` *(1024-tok ref)* |
| **Strict JSON Schema (`200`) / Loops** | `100.0%` / `0.000%` | **`100.0%` (`19.6%` faster) / `0.000%`** | `100.0%` / `0.188%` | `100.0%` / `0.0%` |
| **`val_64` Overall KL (`65,536` tok)** | `0.09434` | `0.08209` (`-12.98%`) | **`0.07637` (`-19.05%` vs XXS)** | `0.07378` |
| **`val_64` Math / Code / Sci / Ctrl KL** | `0.0743 / 0.1016 / 0.1313 / 0.2331` | `0.0454 / 0.0797 / 0.1192 / 0.1420` | **`0.0399 / 0.0756 / 0.1071 / 0.1307`** *(beats XS `4/4`!)* | `0.0606 / 0.0787 / 0.1074 / 0.2054` |
| **`val_64` FineWeb KL (`p50` median)** | `0.08233` (`0.0328`) | `0.09114` (`0.0292`, `-10.7%` median!) | `0.08771` (`0.0297`) | `0.06018` |

> **Why `E18b v2` was honestly withheld (Confirming the `<10 GiB` Frontier):** `E18b` fixed a Tikhonov contraction bug in `apex_ldlq.py`, added exact 16-level `IQ4_XS` codeword CDQ + `CMPQ` residual-variance damping, and crushed held-out KL down to **`0.07637` (`-19.05%`)**—even beating `+737 MiB` larger `Unsloth UD-IQ2_XS` on all 4 Harmony reasoning channels and overall margin (`-1.8%`). Yet on live execution, `MATH-500` stayed frozen at `78.80%` and `HumanEval` at `96.95%` (directly confirming our Lean 4 finite-$N$ saturation floor, **`Pillar XII :: T12f`**), while over-strict per-matrix rejections (`60/417` vs `4/417` in `E17`) fragmented mid-layer attention (`blk.16–28`) and dropped `MMLU-Pro STEM` via `+60` tok `p90` truncation drift (**Boundary Law #13**). **`E17` (`87.25%`) remains our verified live SOTA flagship.**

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

All 12 pillars unify into one constrained minimax multi-channel KL problem over stock `llama.cpp` GGUF space $\mathcal{G}_{\text{stock}}(\le B)$:

$$
\min_{Q \in \mathcal{G}_{\mathrm{stock}}(\le B)} \;\; \sup_{w \in \Delta^{C-1}} \sum_{c=1}^{C} w_c\, D_{\mathrm{KL}}(P_c \,\Vert\, Q_c)
\quad \text{s.t.} \quad
\begin{cases}
D_{\mathrm{KL}}(P_c \Vert Q_c) \le D_{\mathrm{KL}}(P_c \Vert Q_c^{\mathrm{ref}}) & \forall c \in \mathcal{C}_{\mathrm{guard}}, \\
\beta(Q) \ge 1 - \eta & (\text{no CoT length inflation}), \\
\mathrm{Acc}_{\mathrm{exec}}(Q) \ge \mathrm{Acc}_{\mathrm{exec}}(Q^{\mathrm{ref}}) - \varepsilon_{\mathrm{stat}}.
\end{cases}
$$

In **`Pillar XII`** (`T12a–T12h`), we prove the **exact perfect-square EIV bias–variance optimum** $R(u)-R^\star = \frac{(Bvu-V)^2}{(Bv^2+V)(v+u)^2} \ge 0$ at $u^\star = V/(Bv)$ (`T12c`), zero-byte `output_norm` variance restoration (`T12d`), and the **finite-$N$ Cantelli benchmark saturation floor** $\Delta^2 N r < \sigma^2 \implies \mathrm{Fail}(\Delta, N) > 1 - p_{\text{req}}$ (`T12f`)—which `E18b` directly confirmed on live 30B hardware.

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
| **Total** | **12 modules (`742` declarations)** | **136** | **Machine-checked end-to-end (`0 sorry`, core axioms only)** | [`verify_all.sh`](formal/verify_all.sh) |

---

## 4. Thirteen Empirical Boundary Laws (What Breaks at 2-Bit & Why)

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

---

## 5. Repository Map & Reproducibility

```text
theory/          Unified 12-pillar monograph, empirical synthesis (E01–E18b, 13 Boundary Laws), roadmap & open problems
formal/          12 pure Lean 4.37.1 proof pillars (136 theorems / 742 decls, 0 sorry) + verify_all.sh + axiom receipts
src/nagi_quant/  13-format bit-exact GPU GGML codecs, Inversion-Free Nagi-CDQ (w/ IQ4_XS codeword CDQ & CMPQ V_drift), eval harness
tests/           64/64 pytest suite (all 15 GGML formats, 262K/32K/8K lattices, CDQuant, AWQ invariance, Dual-Oracle, EB-MoE)
experiments/     Master ledger (INDEX.md), experiment plans (E18a/E18b), and all raw JSON benchmark & diagnostic receipts
paper/           Crown-Jewel Monograph PDF (Pillar XII, 3 pp.) + Technical Report PDF (v1.0.1, 8 pp.) + LaTeX sources
docs/            Technical reports, Hugging Face Model Card mirror & publication benchmark figures
```

### Run All 64 Unit Tests Locally
```bash
PYTHONPATH=src uv run --with torch --with numpy --with gguf --with jsonschema --with pytest pytest -v tests/
```

### Re-Verify All 136 Lean 4 Theorems (`0 sorry`, Core Axioms Only)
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
