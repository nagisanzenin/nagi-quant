# `nagi-quant-theory` — Formal Mathematical & Experimental Laboratory for Sub-4-Bit Flagship LLM Quantization

> **Private Research Monograph & Living Formal Canon**  
> **Author:** Duong Quan (`nagisanzenin`) · **Goal:** Build one cohesive, Lean 4 machine-checked body of quantization mathematics and systems science, and continuously extend it to achieve undisputed, reproducible **SOTA on flagship 30B+ local LLMs** (starting with `Muse-Glimmer-1.5-30B` at `<= 10.72 GiB` in unmodified stock `llama.cpp`).

---

## 1. The Cohesive 5-Pillar Mathematical Body (`80` Lean 4.37.1 Theorems, `0 sorry`, `0` Custom Axioms)

Every algorithmic decision in this repository is anchored to pure Lean 4 proofs (`0` Mathlib dependencies, explicit `QField` rational non-vacuity witnesses, verified `#print axioms` receipts):

| Pillar | Lean 4 Module | Theorems | Core Scientific Content | Verification Receipt |
|---|---|---:|---|---|
| **Pillar I** | [`formal/Pillar1_RateDistortion_LUT.lean`](formal/Pillar1_RateDistortion_LUT.lean) | 30 | Bennett non-uniform bit-gain, scale-sign mirror folding, Sylvester–Hadamard spike contraction, heterogeneous GPTQ-EM descent, branchless LUT / NEON exactness | [`Pillar1_receipt.txt`](formal/receipts/Pillar1_receipt.txt) |
| **Pillar II** | [`formal/Pillar2_Calibration_EBMoE.lean`](formal/Pillar2_Calibration_EBMoE.lean) | 16 | MSE-optimal Empirical-Bayes per-expert shrinkage (`EB-MoE`), exact stock GGUF imatrix quotient realizability, $E/k$ MoE union-bound risk, router-margin perturbation | [`Pillar2_receipt.txt`](formal/receipts/Pillar2_receipt.txt) |
| **Pillar III** | [`formal/Pillar3_PostRCO_Horizon_Gauge.lean`](formal/Pillar3_PostRCO_Horizon_Gauge.lean) | 15 | Long-horizon variance compounding, cross-layer scale stitching, 13-format GGML homogeneity/bi-homogeneity, `SalientRMSMomentum` selectivity, hysteresis, **W2A16 RMSNorm-folding blowup** | [`Pillar3_receipt.txt`](formal/receipts/Pillar3_receipt.txt) |
| **Pillar IV** | [`formal/Pillar4_SOTA_Breakthrough_T1_T4.lean`](formal/Pillar4_SOTA_Breakthrough_T1_T4.lean) | 11 | **T1** Embedding-vs-depth KKT exchange, **T2a/b/c** radial/angular Pythagoras floor + Cauchy–Schwarz sub-scale dominance + closed-form `IQ2_S` (`262,144`) & `IQ3_S` (`8,192`) lattice optimality, **T3** RMSNorm gauge & $2^{-2b}$ bottleneck concentration, **T4** diagonal `imatrix` blindness & Top-2 margin hinge (`M-OPKL`) | [`Pillar4_receipt.txt`](formal/receipts/Pillar4_receipt.txt) |
| **Pillar V** | [`formal/Pillar5_Polyak_Discrete_Descent.lean`](formal/Pillar5_Polyak_Discrete_Descent.lean) | 8 | **T5a** Polyak efficiency-ranked multi-flip descent, **T5b** exact quadratic-bowl $4 L_0$ overshoot explosion threshold, **T5c** exact odd-parity `IQ2_XXS` (`32,768`) singleton-flip optimality, **T5d** finite-sample calibration SNR generalization ceiling, **T5e** held-out backtracking invariance | [`Pillar5_receipt.txt`](formal/receipts/Pillar5_receipt.txt) |
| **Total** | **5 self-contained Lean 4 modules** | **80** | **Unified end-to-end theory (`0 sorry`, core axioms only)** | [`formal/verify_all.sh`](formal/verify_all.sh) |

Read the complete narrative synthesis in [`theory/00_UNIFIED_THEORY.md`](theory/00_UNIFIED_THEORY.md).

---

## 2. Empirical Highlights & Flagship SOTA Status (`1.5B → 30B`)

Full positive, negative, and boundary-law ledger in [`theory/01_EMPIRICAL_SYNTHESIS.md`](theory/01_EMPIRICAL_SYNTHESIS.md) and [`experiments/INDEX.md`](experiments/INDEX.md).

### Verified Wins (Live on Hugging Face & Stock `llama.cpp`, 0 Format Changes)
- **`Qwen3-8B` Native 2-Bit `IQ2_XXS` (`2.319 GiB`, `2.426 bpw`, 5.0m H100):** **`+13.87 pp` GSM8K** (`66.57% → 80.44%`), **`+11.80 pp` MATH-500** (`26.00% → 37.80%`), `100.0%` Strict JSON, `5.6×` fewer loops, `-42.5%` held-out KL.
- **`Qwen3-8B` `GSQ + Nagi-OPKL Q2_K` (`3.056 GiB`, `3.199 bpw`, 3.4m H100):** Beats `ISTA-DASLab GSQ Q2_K` SOTA by **`+2.60 pp` MATH-500** (`49.80% → 52.40%`), **`+1.22 pp` Avg Math** (`70.58% → 71.80%`), `0.89%` loops.
- **`Muse-Glimmer-1.5-30B` `GSQ-RCO + Post-RCO OPKL` (`10.2346 GiB`, `0 B` diff, 8.3m H200):** Beats `ISTA-DASLab GSQ-RCO IQ2_XS` by **`-28.04%` 3-domain KL** (`0.1590 → 0.1144`), **`+1.80 pp` MATH-500** (`73.80% → 75.60%`), **`+3.66 pp` HumanEval** (`92.07% → 95.73%`, **`2.0×` faster**), **`+1.32 pp` 3-Bench Avg** (`81.96% → 83.28%`).
- **Dense `50/50` On-Policy `llama-imatrix` Scaling Law (`4/4` byte-identical wins):** `Qwen3-1.7B` (`+3.70 pp`), `Qwen3-8B` (`+2.55 pp`), `Muse-Glimmer-1.5-30B IQ3_XXS` (`+0.80 pp` MATH-500, `100%` JSON).

### Current Flagship Target (`Muse-Glimmer-1.5-30B` at `<= 10.72 GiB`)
- **Current 2-bit benchmark to beat:** `Unsloth UD-IQ2_XS` (`10.7179 GiB`, `KL = 0.0483`, `MATH-500: 78.20%`, `HumanEval: 96.95%`, `MMLU-Pro STEM: 84.50%`, **`3-Bench Avg: 86.55%`**).
- **What our controlled diagnostics proved:** Patching `Unsloth UD-IQ2_XS` post-hoc with `226K` calibration tokens hits the **Theorem 5d SNR ceiling** (`-30.0%` train KL vs `-5.31%` held-out KL; `Math+Sci` Top-1 flip `-0.036 pp`; `6/6` lattice sweeps backtracked).
- **Next SOTA Attack (Track A in [`theory/02_SOTA_FLAGSHIP_ROADMAP.md`](theory/02_SOTA_FLAGSHIP_ROADMAP.md)):** Build a **Theorem-1 KKT Optimal Mixed-Precision Compiler** (`Pillar6_KKT_Allocation.lean`) directly from cached `Muse-Glimmer-1.5-30B-BF16.gguf` (`B_max = 10.65 GiB`, `Q3_K` embd, 0 1-bit tensors, exact Fisher-weighted per-tensor bit assignment) + `128×1024` On-Policy `imatrix` + gentle Post-RCO `M-OPKL` calibration!

---

## 3. Repository Map & Verification Commands

```text
theory/          Unified mathematical monograph, empirical synthesis, SOTA roadmap, open problems (P1–P7)
formal/          5 pure Lean 4.37.1 proof pillars (80 theorems, 0 sorry) + verify_all.sh + axiom receipts
src/nagi_quant/  13-format bit-exact GPU GGUF codecs, int8 IQ cache, Polyak T2b/c engine, M-OPKL trainer, EB-MoE, eval harness
tests/           Unit & brute-force optimality tests (all 13 formats, 262K/32K/8K lattices, checkpoint hooks, EB-MoE)
experiments/     Master experiment index & raw JSON receipts across 1.5B -> 30B
paper/           LaTeX technical report source
docs/figures/    Benchmark visual evidence plots
```

### Run All Tests Locally
```bash
PYTHONPATH=src uv run --with torch --with numpy --with gguf --with jsonschema --with pytest pytest -v tests/
```

### Re-Verify All 80 Lean 4 Theorems (`0 sorry`, Core Axioms Only)
```bash
./formal/verify_all.sh
```
