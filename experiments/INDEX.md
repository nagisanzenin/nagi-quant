# Master Experiment Registry (`1.5B → 30B`)

All raw JSON receipts are stored under [`experiments/receipts/`](receipts/).

| ID | Model | Bitrate / Size | Method / Hypothesis | Key Outcome | Verdict | Raw Receipt |
|---|---|---|---|---|---|---|
| **E01** | `Qwen2.5-1.5B` & `Qwen3-1.7B` | `3.125 bpw` (`SHq-OPKL`) | 50/50 On-Policy vs iso-step FineWeb KL | `+6.56 pp` reasoning on Qwen3-1.7B, `100%` Strict JSON | **WIN** | `shq_opkl_qwen3_1p7b.json`, `controls_1p7b_bal_v2.json` |
| **E02** | `Qwen3-1.7B` | `IQ3_XXS` (`846.9 MB`) / `IQ3_XS` (`923.1 MB`) | 50/50 On-Policy `llama-imatrix` vs FineWeb | `+3.70 pp` / `+2.87 pp` Avg Math, `100%` JSON (`IQ3_XXS`) | **WIN** | `llamacpp_qwen3_1p7b_nagi_opv2.json` |
| **E03** | `Qwen3-8B` | `IQ3_XXS` (`3.21 GB`, `3.285 bpw`) | 50/50 On-Policy `llama-imatrix` vs FineWeb | `+2.55 pp` Avg Math (`72.12% → 74.67%`), `100%` JSON | **WIN (HF Live)** | `llamacpp_qwen3_8b_nagi_opv2.json` |
| **E04** | `Nemotron-Cascade-3-30B-A3B` | Claimed `IQ3_XXS` (`16.69 GiB`) | Naive 50/50 `llama-imatrix` on 128-expert MoE | `-0.95 pp` Avg, JSON `100%→90%`; exposed `97%` silent `IQ4_NL` fallback + `368×` starvation | **BOUNDARY FINDING** | `phase0_nemotron_forensics.json`, `nemotron_30b_eval_*.json` |
| **E05** | `Qwen3-30B-A3B-Instruct-2507` | True `IQ3_XXS` (`11.04 GiB`, `3.103 bpw`) | Lean-verified `EB-MoE` shrinkage fusion | Cured starvation (`100%` JSON, `1.86%` loops); MATH-500 tie (`44.6%→44.0%`, MoE router ceiling) | **PARTIAL / BOUNDARY** | `qwen3_30b_ebmoe_pair_summary.json` |
| **E06** | `Muse-Glimmer-1.5-30B` | `IQ3_XXS` (`10.38 GiB`, `3.196 bpw`) | 50/50 On-Policy `llama-imatrix` vs FineWeb | **`+0.80 pp` MATH-500** (`74.80%→75.60%`), `100%` JSON, `0.43%` loops | **WIN (HF Live)** | `glimmer_30b_nagi_pair_summary.json` |
| **E07** | `Qwen3-8B` | `IQ2_XXS` (`2.319 GiB`) & `Q2_K` (`3.056 GiB`) | Offline `R1+R2` orthogonal rotation before W2A16 GGUF | **`3.32×–3.65×` WORSE KL** (`0.52→1.72`, `0.18→0.66`) — proved **W2A16 Rotation Paradox** | **NEGATIVE LAW** | `gguf_opkl_qwen3_8b/` |
| **E08** | `Qwen3-8B` | `IQ2_XXS` (`2.319 GiB`, `2.426 bpw`) | Native 2-bit `GGUF-OPKL` (`SalientRMSMomentum` + hysteresis, 5.0m H100) | **`+13.87 pp` GSM8K**, **`+11.80 pp` MATH-500**, `100%` JSON, `5.6×`↓ loops, `-42.5%` KL | **MAJOR WIN (HF Live)** | `gguf_opkl_qwen3_8b/` |
| **E09** | `Qwen3-8B` | `Q2_K` (`3.056 GiB`, `3.199 bpw`) | `GSQ + Nagi-OPKL` stacked on `ISTA-DASLab GSQ` (3.4m H100) | **`+2.60 pp` MATH-500** (`49.80%→52.40%`), **`+1.22 pp` Avg**, `0.89%` loops | **SOTA WIN (HF Live)** | `gguf_opkl_qwen3_8b/` |
| **E10** | `Muse-Glimmer-1.5-30B` | `10.2346 GiB` (`0 B` diff, 11 formats) | `GSQ-RCO + Post-RCO OPKL` (8.3m H200, `1.53%` bytes patched) | **`-28.04%` KL**, **`+1.80 pp` MATH-500**, **`+3.66 pp` HumanEval (`2.0×` faster)**, **`+1.32 pp` Avg** | **30B WIN (HF Live)** | `post_rco_glimmer_30b/train_v1_result.json`, `eval_*.json` |
| **E11** | `Muse-Glimmer-1.5-30B` | `10.7179 GiB` (`Unsloth UD-IQ2_XS`) | Super-scale-only Forward KL (`v1`) | `-12.76%` KL (`0.0483→0.0422`) yet `-1.40 pp` MATH-500 (`78.20%→76.80%`) — **KL-to-Reasoning Inversion** | **NEGATIVE LAW** | `post_rco_glimmer_30b/eval_unsloth_v1.json` |
| **E12** | `Muse-Glimmer-1.5-30B` | `10.7179 GiB` (`Unsloth UD-IQ2_XS`) | Polyak-Budgeted T2b/c + `q_int8` + `M-OPKL` + backtracking (`v2`, 226K tokens) | `0` divergence, `5,946` sub flips accepted, train KL `-30.0%`, held-out KL `-5.31%`, Math+Sci flip `-0.036 pp` — **Calibration SNR Wall** | **BOUNDARY LAW (Fail-Fast)** | `post_rco_glimmer_30b/post_rco_unsloth_t234_summary.json` |
