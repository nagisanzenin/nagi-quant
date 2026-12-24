# Complete Empirical Synthesis — Wins, Negative Results & Boundary Laws (`1.5B → 30B`)

All measurements below come from strictly contamination-free benchmarks (`0` normalized overlaps against test suites), greedy decoding (`temperature=0.0, top_k=1, top_p=1.0`), and exact byte-for-byte size verification. Raw JSON receipts are archived in [`experiments/receipts/`](../experiments/receipts/).

---

## 1. Master Leaderboard Across Scales

### A. 30B Flagship Dense — `Muse-Glimmer-1.5-30B` (`27.85B` text params, 52 layers, `1,064` greedy prompts each)

Evaluated on unmodified stock `llama-server` (`-ngl 999 -fa on --jinja`, `reasoning_effort=low`):

| Arm (`Muse-Glimmer-1.5-30B`) | Exact Size | Format / Allocation Summary | Held-Out KL ↓ | `MATH-500` (500) | `HumanEval` (164 exec) | `MMLU-Pro STEM` (200) | **3-Bench Avg** | `Strict JSON` (200) | Loop % | Status |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| `ISTA-DASLab GSQ-RCO IQ2_XS` | `10.2346 GiB` | `BF16` embd (`2.69 GiB`); `47 IQ1 + 21 Q2_0 + 176 IQ2 + 69 Q2_K/IQ3/Q3_K` | `0.159015` | `73.80%` (369) | `92.07%` (151, 283s) | `80.00%` (160) | `81.96%` | `100.0%` | `0.00%` | Baseline |
| **`GSQ-RCO + Post-RCO OPKL` (Ours, 8.3m)** | **`10.2346 GiB` (0 B diff)** | **Identical (`1.53%` bytes patched in-place)** | **`0.114425` (`-28.04%`)** | **`75.60%` (`+1.80 pp`)** | **`95.73%` (`+3.66 pp`, 141s = 2.0×)** | `78.50%` (157) | **`83.28%` (`+1.32 pp`)** | `99.5%` | `0.00%` | **WIN (Live on HF)** |
| `Stock FW IQ3_XXS` | `10.38 GiB` | `FineWeb` 64×512 `llama-imatrix` | — | `74.80%` (374) | — | — | — | `100.0%` | `0.43%` | 3-bit Control |
| **`Nagi 50/50 OP IQ3_XXS` (Ours)** | `10.38 GiB` (0 B diff) | `50/50` On-Policy `llama-imatrix` | — | **`75.60%` (`+0.80 pp`)** | — | — | — | **`100.0%`** | `0.43%` | **WIN (Live on HF)** |
| `Unsloth UD-IQ2_XS` *(current 2-bit SOTA)* | `10.7179 GiB` | `Q3_K` embd (`0.55 GiB`); `144 Q4_K + 12 Q5_K + 177 IQ3 + 84 IQ2 + 0 IQ1` | `0.048345` | **`78.20%` (391)** | **`96.95%` (159)** | **`84.50%` (169)** | **`86.55%`** | `100.0%` | `0.00%` | **Target to Beat** |
| `Unsloth + Post-RCO v1` *(super-scale KL only)* | `10.7179 GiB` | Super-scale + RMSNorm only (no T2/T4) | `0.042175` (`-12.76%`) | `76.80%` (`-1.40 pp`) | *(fail-fast stopped)* | — | — | — | — | **Inversion Finding** |
| `Unsloth + Polyak T234 v2` *(226K tokens)* | `10.7179 GiB` | `q_int8` + Polyak T2b/c (`5,946` sub flips) + `M-OPKL` | `0.045758` (`-5.31%`; train `-30.0%`) | *(fail-fast stopped; flip `8.16%→7.94%`, Math+Sci `-0.036pp`)* | — | — | — | — | — | **SNR Wall Finding** |
| **`Nagi-Apex v1` (Track A, `QEP+AWQ+LDLQ` + `Post-RCO`)** | **`10.6462 GiB`** (`-73.5 MB` vs Unsloth) | `Q3_K` embd + `IQ3_S` out; `417/417` LDLQ wins + `8,788` Polyak flips; EvoPress `blk.0..3` `IQ2_XXS` | `0.040078` (`val_64` overall; **`fineweb 0.05494`** vs Unsloth `0.04830`) | `76.80%` (384) | `96.34%` (158) | `82.50%` (165) | **`85.21%` (`+1.93 pp` vs v0.5.0)** | **`100.0%`** | **`0.00%`** | **MAJOR JUMP (`-1.34 pp` vs Unsloth -> Pareto Law)** |
| **`Nagi-Apex Pareto` (`A_U + 77 K/V Q8_0`, `QEP+AWQ+LDLQ` + Pareto `Post-RCO`)** | **`10.7023 GiB`** (`-16.05 MB` vs Unsloth) | `A_U` protected early/late + `77 Q8_0` K/V (`63/63` `IQ4_XS` wins vs `Q4_K`); **`417/417` LDLQ wins** + `178` Polyak flips | **`0.037251` plain-text (`-9.03%`; `10/10` Pareto); `0.204251` Harmony (`4.5×` nullspace!)** | `76.60%` (383, `600s` vs `511s`) | **`96.95%`** (159, **SOTA TIE**, `163s` vs `134s`) | `83.00%` (166, `241s` vs `201s`) | **`85.52%` (`+2.24 pp` vs v0.5.0)** | *(deadline at 1110s)* | — | **BEST FULL-3BENCH (`-1.03 pp` vs Unsloth -> Laws #8–9)** |
| **`E15 Harmony-Native Post-RCO` on `Unsloth UD-IQ2_XS`** | **`10.7179 GiB`** (`0 B` diff; `0.6536%` bytes patched) | Native `--jinja` Harmony (`200000–200023` `2.5×` weighted) + `M-OPKL` (`80` Polyak flips) | **`0.063333` Harmony (`-14.96%`; `16/16` Pareto sweep: Ctrl `-20.75%`, Math Margin `-48.20%`, Code Flip `-1.02 pp`)** | `77.20%` (`193/250` partial, `trunc=20`, `323s/250`, fail-fast stopped) | *(fail-fast stopped)* | — | — | — | — | **16/16 HARMONY SWEEP / LAW #10** |

#### Empirical Pinsker Generalization Scaling Law (`Muse-Glimmer-1.5-30B`, `4` Full 1,064-Prompt Arms)

Fitting downstream 3-bench greedy accuracy against out-of-distribution general-knowledge KL ($\text{KL}_{\text{gen}} \equiv \text{KL}_{\text{fineweb}}$) via Pinsker's TV scaling $\text{Acc}(\text{KL}_{\text{gen}}) = A - B \sqrt{\text{KL}_{\text{gen}}}$ across all four evaluated 30B checkpoints (`GSQ-RCO: 0.1590 → 81.96%`, `v0.5.0: 0.1144 → 83.28%`, `Nagi-Apex v1: 0.05494 → 85.21%`, `Unsloth UD-IQ2_XS: 0.04830 → 86.55%`) yields a remarkably tight empirical law:

| Benchmark (`Muse-Glimmer-1.5-30B`) | Fitted Law $A - B\sqrt{\text{KL}_{\text{gen}}}$ | $R^2$ | RMSE | Implied BF16 Ceiling ($\text{KL}=0$) |
|---|---:|---:|---:|---:|
| **3-Bench Avg (`1,064` prompts)** | **`91.18% − 23.28 × √KL_gen`** | **`0.9593`** | **`0.36 pp`** | **`~91.2%`** |
| `MATH-500` (500) | `82.35% − 21.00 × √KL_gen` | `0.9265` | `0.44 pp` | `~82.4%` |
| `HumanEval` (164 exec) | `102.11% − 22.94 × √KL_gen` | `0.8010` | `0.85 pp` | `~99–100%` |
| `MMLU-Pro STEM` (200) | `89.12% − 25.99 × √KL_gen` | `0.6997` | `1.26 pp` | `~89.1%` |

> **Critical Insight:** `Unsloth UD-IQ2_XS` (`86.55%`) already recovers `~94.9%` of the implied BF16 ceiling (`~91.2%`), leaving `~4.6 pp` total theoretical room between 2.8-bit and full 16-bit precision. Surpassing `86.55%` reliably therefore requires **Pareto-strict reduction in $\text{KL}_{\text{gen}}$ (`fineweb`) alongside `code` and `math_science`** (Pillar VII).

### B. 8B Dense — `Qwen/Qwen3-8B` (Full `2,019` greedy prompts each: `1,319 GSM8K + 500 MATH-500 + 200 Strict JSON`)

| Arm (`Qwen3-8B`, unmodified stock `llama.cpp`) | Size (`GiB`) | BPW | Held-Out KL ↓ | `GSM8K` | `MATH-500` | **Avg Math** | `Strict JSON` | Loops ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Stock llama.cpp FW IQ2_XXS` | `2.319` | `2.426` | `0.51959` | `66.57%` | `26.00%` | `46.28%` | `94.5%` | `10.20%` |
| **`Nagi-OPKL IQ2_XXS` (Ours, 5.0m H100)** | **`2.319`** | **`2.426`** | **`0.29862` (`-42.5%`)** | **`80.44%` (`+13.87 pp`)** | **`37.80%` (`+11.80 pp`)** | **`59.12%` (`+12.84 pp`)** | **`100.0%`** | **`1.83%` (`5.6×`↓)** |
| `ISTA-DASLab GSQ Q2_K` *(04/2026 SOTA)* | `3.056` | `3.199` | `0.11168` | `91.36%` | `49.80%` | `70.58%` | `100.0%` | `1.09%` |
| **`GSQ + Nagi-OPKL Q2_K` (Ours, 3.4m H100)** | **`3.056`** | **`3.199`** | **`0.10662` (`-4.5%`)** | `91.21%` | **`52.40%` (`+2.60 pp`)** | **`71.80%` (`+1.22 pp`)** | **`100.0%`** | **`0.89%`** |
| `Stock FW IQ3_XXS` → **`Nagi 50/50 OP IQ3_XXS`** | `2.993` | `3.285` | — | `86.43% → 89.54%` | `57.80% → 59.80%` | `72.12% → 74.67%` (**`+2.55 pp`**) | `100.0%` | `3.08%` |

### C. 1.7B Dense & 30B Sparse MoE (`128` Experts)

| Model | Regime | Control → Treatment | Result | Key Takeaway |
|---|---|---|---|---|
| `Qwen3-1.7B` (`IQ3_XXS` / `IQ3_XS`) | Dense `imatrix` | `FineWeb` → `Nagi 50/50 OP` | `+3.70 pp` / `+2.87 pp` Avg Math | Dense scales 4/4 from `1.7B → 30B` |
| `Qwen3-1.7B` (`3.125 bpw` SHq-OPKL) | End-to-end KL | `FineWeb` iso-control → `onpolicy_v2` | **`+6.56 pp`** reasoning, `100%` JSON | On-policy rollouts cure distribution shift |
| `Nemotron-Cascade-3-30B-A3B` (128-exp MoE) | Naive `50/50` `imatrix` | `FineWeb` → Naive `50/50` | `-0.95 pp` Avg, JSON `100% → 90%` | **Discovery:** `97%` silent `IQ4_NL` fallback + `368×` expert starvation |
| `Qwen3-30B-A3B-Instruct-2507` (128-exp MoE) | `EB-MoE` true `IQ3_XXS` | Diverse Base → `EB-MoE` shrinkage | `44.60% → 44.00%` (tie), **`100%` JSON** | `EB-MoE` completely cures starvation; local `imatrix` hits MoE router ceiling |

---

## 2. Ten Verified Negative Results & Boundary Laws (Never Repeat!)

Every failed hypothesis below was diagnosed to mathematical root cause and formalized in Lean 4 so future sessions never waste compute repeating them:

1. **The `W2A16` Rotation Paradox (`Pillar3 :: theorem6_rmsnorm_fold_blowup`):**
   - Exact FP64 `R1+R2` orthogonal rotation (`1.63e-7` error; BF16 KL `0.0015`) made 2-bit `Qwen3-8B` GGUFs **`3.32×–3.65×` WORSE** (`IQ2_XXS: 0.5196 → 1.7245`, `Q2_K: 0.1810 → 0.6607`) because folding FP32 `RMSNorm` gains into 2-bit weights destroys the FP32 outlier shield. **Never fold `RMSNorm` gains into weight-only `<3`-bit quantizers!**
2. **Silent `IQ4_NL` Fallback on Non-256-Divisible MoEs:**
   - `llama-quantize IQ3_XXS` silently falls back any tensor whose inner dimension is not divisible by `QK_K = 256` (e.g., Nemotron `1856/2688`) to `4.5 bpw IQ4_NL` (`97.0%` of file!). Always audit tensor qtypes via GGUF header inspection before claiming a bitrate.
3. **Uniform-Step Optimizers (`Lion` / `AdamW`) on Discrete STE Codes (`Pillar3 :: theorem5a`):**
   - `Lion` (`sign(m)`) flips ~50% of 8D lattice vectors (`KL 1.73 → 6.28`); `AdamW` on 4-bit integer sub-scales triggers a synchronized rounding cliff (`KL 0.115 → 1.733`). Use `SalientRMSMomentum` (high-KL regime) or **Polyak-Budgeted Efficiency-Ranked Sweeps with Held-Out Backtracking** (sharp regime).
4. **30B KL-to-Reasoning Inversion Under Super-Scale-Only Forward KL (`Pillar4 :: theorem2a + theorem4b`):**
   - On already-sharp `Unsloth UD-IQ2_XS` (`KL = 0.0483`), pure super-scale Forward KL cut KL `-12.76%` (`0.0483 → 0.0422`) yet dropped `MATH-500` by `-1.40 pp` (`78.20% → 76.80%`) and slowed generation `511s → 589s`. Lowering tail-probability KL without angular code updates or Top-2 margin protection softens sharp greedy reasoning margins.
5. **The `226K`-Token Calibration SNR Wall (`Pillar5 :: theorem5d`):**
   - On `Unsloth UD-IQ2_XS` (`KL = 0.0483`, `91.84%` exact BF16 Top-1 parity across 202,240 vocab), `Polyak T2b/c + M-OPKL` cut *train* KL `-30.0%` and *train* margin `-73.0%`, while *held-out* KL plateaued at `-5.31%` (`0.04576`), `Math+Sci` Top-1 flip moved only `-0.036 pp`, and `6/6` lattice sweeps (`1117 → 148` best tuples out of `1.125B`) degraded held-out val and backtracked. **Lesson:** Post-hoc 226K-token patching cannot overturn a structural allocation gap or beat a `KL = 0.048` quant — beating SOTA at `<= 10.72 GiB` requires **structural quantization from `BF16` (`QEP+AWQ+LDLQ`) + high-SNR (`~1M` tok `<1` epoch) Pareto-gated Post-RCO**!
6. **Silent `output.weight` Omission in Stock `llama-imatrix` (`416` vs `417` Entries — `Nagi-Apex v1` Stage 2 Forensics):**
   - Upstream `llama.cpp/tools/imatrix/imatrix.cpp` skips `output.weight` (`1.345B` params) by default unless `--collect-output-weight` is explicitly passed (`Unsloth UD-IQ2_XS` has `417` imatrix entries; default `llama-imatrix` produces `416`).
   - Omitting `output.weight` injected `~+0.018` spurious KL noise into Stage 2 EvoPress (`SEED B = 0.0592` vs `Unsloth = 0.0409`), causing EvoPress to assign ultra-aggressive 2-bit **`IQ2_XXS`/`IQ2_XS`** to early layers **`blk.0, blk.1, blk.3`** and late queries `blk.44..50.attn_q`. By `Pillar7 :: theorem7b`, early-layer errors compound exponentially across 52 layers. **Always verify `imatrix` covers `output.weight` (`417/417`) and protect `blk.0..5` & `blk.47..51`!**
7. **The Non-Pareto FineWeb Generalization Law (`Pillar7 :: theorem7a + theorem7c + theorem7d`):**
   - `Nagi-Apex v1` won **`417 / 417` (`100%`)** matrices in Stage 3 (`-10%` to `-62%` MSE; `-31.05%` LM head) and beat `Unsloth UD-IQ2_XS` on overall held-out `val_64` KL (`0.04008 vs 0.04095`), overall Top-1 Flip (`6.826% vs 7.188%`), `math_science` KL (`-15.47%`), and `code` KL (`-13.72%`), **yet trailed by `-1.34 pp` (`85.21% vs 86.55%`) on the 1,064-prompt eval** because `fineweb` KL remained `+13.7%` worse (`0.05494 vs 0.04830`).
   - **Rule (`theorem7d`):** Never gate a flagship release on aggregate KL alone! Require **strict 3-domain Pareto dominance** (`fineweb`, `code`, `math_science` ALL strictly below SOTA) so superiority holds across **every** unknown convex benchmark mixture $w_1+w_2+w_3=1$.
8. **The Plain-Text vs Chat-Template Special-Token Covariate Shift Law (`Pillar8 :: theorem8a + theorem8b + theorem8d`, E11 + E13 + E14 — `3/3` Controlled Reproduction!):**
   - In E14 (`Nagi-Apex Pareto`, `10.7023 GiB`), Stage 3 won **`417 / 417` (`100%`)** matrices on in-sample calibration Hessians and Stage 4 achieved a **`10/10` strict Pareto sweep** on plain-text `val_64` (`Overall KL -9.03%`, `fineweb -6.67%`, `code -5.89%`, `math_science -14.80%`, `Overall Flip -0.518 pp`, `Math+Sci Flip -0.797 pp`).
   - Yet at `--jinja reasoning_effort=low` inference time, **all three** plain-text Post-RCO runs on sharp 30B `Muse-Glimmer-1.5-30B` (`E11 Unsloth+Post-RCO v1`, `E13 Nagi-Apex v1`, `E14 Nagi-Apex Pareto`) inflated greedy generation runtime by **`+9%` to `+22%`** across every benchmark (`MATH-500: 511s → 554–600s`, `HumanEval: 134s → 163s`, `MMLU-Pro: 201s → 241s`) and dropped `MATH-500` by `-1.4` to `-1.6 pp` (`78.20% → 76.60–76.80%`) while `HumanEval` (which rarely hits token cap) tied SOTA at **`96.95%` (`159/164`)**!
   - **Exact Root Cause (`run_apex.py:324`):** `Muse-Glimmer-1.5-30B` uses the **Harmony multi-channel chat format** (`BOS = 200000`, special control tokens `200000–200023`: `<|start|>`, `<|channel|>`, `<|message|>`, `<|end|>`, `<|return|>`). `apex_prep` formatted rollouts as plain text `User: ...\n\nAssistant:\n...`, stripping 100% of Harmony control tokens `tid >= 200000`.
   - **Cured & Validated (`E15 Harmony-Native Post-RCO`, `sprint_jinja_postrco_v1`):** Training directly on native `--jinja` Harmony token streams with `2.5×` weighting on exact control emissions + top-4 stopping boundaries (`tid >= 200000`) + `M-OPKL` (`lambda_margin = 0.25`) + 5-channel Pareto guard swept **`16 / 16` metrics** (`Overall KL -14.96%`, `FineWeb -7.40%`, `Jinja-Code -18.07%`, `Jinja-Math -18.04%`, `Jinja-Sci -16.58%`, **`Jinja-Ctrl -20.75%`**, **`Jinja-Math Margin -48.20%`**, `Jinja-Code Flip -1.021 pp`, `Jinja-Math Flip -0.837 pp`, `verify-logits 3/3`) while restoring `MATH-64` `p90_tokens` directly to baseline (`628.3` vs Unsloth `623.2`, down from `729.0` on Stage 3)!
9. **The Zero-Hessian Harmony Nullspace Explosion Law (`E15` 3-Way 5-Channel Controlled Diagnostic — `4.66×` KL / `7.33×` Margin Blowup!):**
   - Measuring `Unsloth UD-IQ2_XS` vs `Nagi-Apex Stage 3` (`QEP+AWQ+LDLQ`, zero Post-RCO) vs `Stage 4` on our new 5-channel native Harmony `val_64` (`experiments/receipts/nagi_apex_sprint/jinja_prep_v2_summary.json`) exposed a dramatic structural failure mode:
     - On held-out **`FineWeb`** (plain text), `Stage 3` actually **beat `Unsloth` by `-13.3%`** (`0.05217 vs 0.06018`) and `Stage 4` beat `Unsloth` by **`-28.2%`** (`0.04320 vs 0.06018`).
     - Yet on **every native Harmony `--jinja` channel** (`tid >= 200000`), `Stage 3` **exploded by `2.66×` to `4.66×` in KL** (`Jinja-Code: 0.0787 → 0.3043 [3.87×]`, **`Jinja-Math: 0.0606 → 0.2828 [4.66×]`**, `Jinja-Sci: 0.1074 → 0.2861 [2.66×]`, `Jinja-Ctrl: 0.2054 → 0.4328 [2.11×]`) and **`6.24× – 7.33×` in Top-2 Margin** (`Jinja-Math Margin: 0.3565 → 2.6128`), causing `4×` more `MATH-64` truncations (`4 vs 1`, `p90: 623 → 729`) BEFORE Post-RCO ever touched it!
   - **Mechanism:** Computing Cholesky/LDLQ Hessians $H = X^T X$ and `QEP` drift compensation exclusively on plain-text calibration sequences (`0` occurrences of Harmony tokens `200000–200023`) leaves zero curvature weight on the high-norm Harmony control-token subspace, causing `LDLQ + QEP` to dump quantization error directly into that nullspace — AND simultaneously showing that **`Unsloth UD-IQ2_XS` itself is NOT at `0.0409` saturation on real Harmony `--jinja` prompts (`0.0745` KL, `0.2041` ctrl KL, `0.4164` margin, `9.20%` flip)**, unlocking huge high-SNR headroom for Harmony-native `Post-RCO`!
   - **Mandatory Rule for ALL Hessian-Based Quantizers (`GPTQ` / `LDLQ` / `QEP` / `AWQ` / `imatrix`):** **NEVER** compute second-order Hessians $H = X^T X$ on plain text alone for chat/reasoning models! Calibration batches for $H$ MUST include native `--jinja` formatted multi-channel chat rollouts covering **every special control token ID** (`tid >= 200000` on Harmony models) with `>= 25%` sequence share!
10. **The Forward-KL Logit-Scale Shrinkage & Reasoning-Length Inflation Law (`Pillar9 :: theorem9b + theorem9c + theorem9e`, `4/4` Controlled Reproduction: `E11, E13, E14, E15`!):**
    - Even after completely eliminating Stage-3 nullspace blowup AND switching to 100% native Harmony `--jinja` tokens (`E15`: `16/16` strict Harmony Pareto sweep — `Overall KL -14.96%`, `Jinja-Ctrl -20.75%`, `Jinja-Math Margin -48.20%`, `Jinja-Code Flip -1.021 pp`, `Jinja-Math Flip -0.837 pp`, `verify-logits 3/3`), **Forward-KL `Post-RCO`** STILL inflated `MATH-250` generation length and runtime (`323s/250 ≈ 646s/500` vs Unsloth `511s/500`, `mean_tok = 364.69`, `trunc1024 = 20/250 = 8.0%`, `193/250 = 77.20%`).
    - **Exact Mathematical Mechanism (`Pillar9 :: theorem9b`):** Under irreducible 2-bit angular quantization noise $s = \text{Var}(\varepsilon) > 0$, minimizing mass-covering **Forward KL** over global logit scaling $\beta$ (`output_norm` / `d_mult`) uniquely forces **strict logit-scale contraction** $\beta^* = \frac{v}{v + s} < 1$, compressing `<|end|>` stopping margins ($0 < \beta \Delta_z < \Delta_z$, `theorem9c`) and—compounded by off-greedy `temp=0.6` BF16 teacher rollouts—pushing hard reasoning problems over `max_tokens = 1024`.
    - **Mandatory Cure for Track B (`Pillar9 :: theorem9e`):** (1) Calibrate **Harmony-Native `Stage 3` (`50%` FineWeb + `50%` greedy `temp=0.0` Harmony `--jinja` for $H = X^T X$)** to capture Stage 3's proven `-13.3%` structural gain on **all** channels with **zero** Forward-KL logit softening; and (2) If applying Post-RCO to a sharp reasoning model, **lock `||output_norm||` / use mode-seeking Reverse-KL** on **greedy `temp=0.0`** teacher rollouts!
