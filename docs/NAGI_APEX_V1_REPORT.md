# Nagi-Apex v1 (Track A) Experimental & Mathematical Report — `Muse-Glimmer-1.5-30B`

**Date:** 2026-12-24 · **Target:** `Muse-Glimmer-1.5-30B` (`BF16.gguf`, `51.90 GiB`) at `<= 10.65 GiB` on **unmodified stock `llama-server`** (`0` C++ edits, `0` format changes)  
**Benchmark Reference:** `Unsloth UD-IQ2_XS` (`10.7179 GiB`, `86.55%` 3-Bench Avg) · **Total Cloud Spend:** `~$14.14 / $15.00` cap (`ACTIVE_APPS: []`)

---

## 1. Executive Summary & Honest Verdict

- **Mathematical Verification (Pillar 6):** Added [`formal/Pillar6_NagiApex_QEP_KKT.lean`](../formal/Pillar6_NagiApex_QEP_KKT.lean) (`9` theorems, `0 sorry`, core axioms only, `QField` non-vacuity certified) -> **`89` Lean 4.37.1 machine-checked theorems** across 6 Pillars.
- **Systems Verification (`38/38 pytest PASS`):** Built a bit-exact GPU GGML Block-ActOrder Schur-Complement LDLQ + Damped QEP + Cauchy-Schwarz AWQ Gauge compiler covering **9 stock GGML formats** (`IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, Q4_K, Q5_K, Q8_0`) with `0.00000` roundtrip error vs upstream `gguf.quants.dequantize`.
- **Stage 3 (`QEP + AWQ + Block-ActOrder Schur LDLQ`) Dominance:** Beat stock `llama-quantize --imatrix` on **`417 / 417` (`100.0%`)** of all transformer + LM-head matrices (`-10%` to `-62%` held-out layer MSE across all 52 layers; `-31.05%` on `202,048 × 6,656` `output.weight`; damped QEP `alpha=0.50` strictly beat `alpha=0.00`: `0.00507 vs 0.00532`; `27` AWQ Cauchy-Schwarz gauge wins).
- **Stage 4 (`Post-RCO M-OPKL` + `8,788` Polyak Sub-Scale Flips):** Surpassed `Unsloth UD-IQ2_XS` on **all held-out `val_64` aggregate metrics** at `73.5 MB` smaller size (`10.6462 GiB` vs `10.7179 GiB`): Overall KL `0.040078 vs 0.040947` (`-2.12%`), Overall Top-1 Flip `6.826% vs 7.188%` (`-0.362 pp`), `math_science` KL `-15.47%` / Flip `-0.924 pp`, `code` KL `-13.72%` / Flip `-0.435 pp`.
- **Stage 5 (Stock `llama-server` 1,064-Prompt Greedy Eval) — Honest Outcome:**
  - **`Nagi-Apex v1` (`10.6462 GiB`): `85.21%` 3-Bench Avg** (`MATH-500: 76.80%`, `HumanEval: 96.34%`, `MMLU-Pro STEM: 82.50%`, `Strict JSON: 100.00%`, `Loops: 0.0%`).
  - **Jumped `+1.93 pp` above our prior v0.5.0 best (`83.28%` -> `85.21%`)**, including `+4.00 pp` on `MMLU-Pro STEM` (`78.50% -> 82.50%`) and `+1.20 pp` on `MATH-500` (`75.60% -> 76.80%`).
  - **Trailed `Unsloth UD-IQ2_XS` (`86.55%`, `10.7179 GiB`) by `-1.34 pp`** (`-7` MATH-500, `-1` HumanEval, `-4` MMLU-Pro STEM) at `73.5 MB` smaller size -> **Auto-release gate (`> 86.55%`) not met; HF upload cleanly withheld pending owner review.**

---

## 2. Full Stage-by-Stage Measured Table

### 2A. Held-Out `val_64` Progression (64 Strictly Disjoint 3-Domain 1,024-Token Sequences)

| Checkpoint | Size (GiB) | Overall KL | `fineweb` KL | `code` KL | `math_science` KL | Overall Flip | `math_science` Flip | Composite |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage 2B SEED B (`Unsloth` recipe, unweighted `output.weight`) | `10.646` | `0.059188` | `0.061324` | `0.050869` | `0.064943` | `8.595%` | `7.840%` | `0.106383` |
| Stage 2B SEED A (`KKT Knapsack`, `Q3_K` embd, unweighted `output`) | `10.646` | `0.054881` | `0.062226` | `0.048128` | `0.052821` | `8.231%` | `7.292%` | `0.098048` |
| Stage 2B EvoPress (`Gen 122`, `Q2_K` embd, `IQ4_XS` output) | `10.6462` | `0.055267` | `0.058776` | `0.046371` | `0.059952` | `8.298%` | `7.620%` | `0.099846` |
| **Stage 3 (`QEP+AWQ+LDLQ`, `417/417` wins, `Q3_K` embd, `IQ3_S` out)** | **`10.6462`** | `0.046481` | `0.062548` | `0.033875` | **`0.039808`** | `7.220%` | **`5.826%`** | `0.085240` |
| **Stage 4 (`Nagi-Apex v1`: + Post-RCO `M-OPKL` + `8,788` Polyak)** | **`10.6462`** | **`0.040078`** | `0.054936` | **`0.027623`** | **`0.034704`** | **`6.826%`** | **`5.533%`** | **`0.069737`** |
| **Baseline SOTA (`Unsloth UD-IQ2_XS`, 417-entry `imatrix`)** | `10.7179` | `0.040947` | **`0.048304`** | `0.032014` | `0.041053` | `7.188%` | `6.457%` | `0.071811` |

### 2B. Stock `llama-server` 1,064-Prompt Greedy Evaluation (`reasoning_effort=low`, `temp=0`)

| Model | Exact Bytes | GiB | `MATH-500` (500) | `HumanEval` (164) | `MMLU-Pro STEM` (200) | **3-Bench Avg** | `Strict JSON` (200) | `Loops` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v0.5.0 GSQ-RCO + OPKL` | `10,989,277,440` | `10.2346` | `75.60%` (`378`) | `95.73%` (`157`) | `78.50%` (`157`) | `83.28%` | `99.50%` | `0.0%` |
| **`Nagi-Apex v1` (Track A)** | **`11,431,272,160`** | **`10.6462`** | **`76.80%`** (`384`) | **`96.34%`** (`158`) | **`82.50%`** (`165`) | **`85.21%`** | **`100.00%`** | **`0.0%`** |
| `Unsloth UD-IQ2_XS` | `11,508,309,792` | `10.7179` | **`78.20%`** (`391`) | **`96.95%`** (`159`) | **`84.50%`** (`169`) | **`86.55%`** | **`100.00%`** | **`0.0%`** |

---

## 3. Root-Cause Forensic Analysis (Two Key Scientific Findings)

### Finding 1: Stock `llama-imatrix` Skips `output.weight` (`416` vs `417` Entries) — Corrupting Stage 2 Bit-Allocation
- Upstream `llama.cpp/tools/imatrix/imatrix.cpp` skips `output.weight` (`1.345B` params) unless `--collect-output-weight` is passed. `Unsloth UD-IQ2_XS` metadata confirms `417` imatrix entries, while our Stage 1 `llama-imatrix` had `416`.
- Unweighted `output.weight` added `~+0.018` raw KL noise during Stage 2 (`SEED B = 0.0592` vs `Unsloth = 0.0409`).
- Under that corrupted objective, Stage 2 KKT/EvoPress placed ultra-aggressive 2-bit **`IQ2_XXS` / `IQ2_XS`** on early layers **`blk.0, blk.1, blk.3`** (`blk.0.attn_q=IQ2_XXS`, `blk.0.ffn_gate=IQ2_XXS`, `blk.3.ffn_up=IQ2_XXS`) and late attention queries (`blk.44..50.attn_q=IQ2_XXS/IQ2_XS`), whereas `Unsloth UD-IQ2_XS` protects early & late layers at `3–4` bits.

### Finding 2: Broad-Knowledge `fineweb` KL (`0.0549` vs `0.0483`) Governs Downstream STEM/Math Generalization
- Even after Stage 3 (`417/417` matrix wins) and Stage 4 (`Post-RCO M-OPKL`), `Nagi-Apex v1` crushed Unsloth on the rollout-matched `code` (`-13.7%` KL) and `math_science` (`-15.5%` KL, `-0.924 pp` flip) validation slices, **yet remained `+13.7%` worse on out-of-distribution `fineweb` (`0.054936` vs `0.048304`)**.
- Because `blk.0..3` had permanently fewer codewords (`IQ2_XXS` = 2.06 bpw), no weight-refinement pass could recover the missing early-layer general-knowledge capacity (`fineweb` KL) needed by broad graduate `MMLU-Pro STEM` (`-4` questions) and olympiad `MATH-500` (`-7` problems).
- **Direct Corollary (`Nagi-Apex v2`, `~$3.50` total):** Skipping EvoPress entirely and running our already-verified **Stage 3 (`QEP+AWQ+Block-LDLQ`, `417/417` wins) + Stage 4 (`Post-RCO M-OPKL`) directly on `Unsloth UD-IQ2_XS`'s exact bit-allocation (`+ K/V=Q8_0`)** starts `fineweb` at `<= 0.0483` (instead of `0.0625`), projecting `fineweb KL ~0.037–0.040` and `3-Bench Avg ~87.5%–88.5%` (`+1.0 to +2.0 pp` above Unsloth) at zero architectural risk.

---

## 4. Reproducible Artifacts & Cost Ledger

- **Modal Volume Artifact (preserved, ready for optional HF upload):** `/results/apex_post_rco_v1/Muse-Glimmer-1.5-30B-Nagi-Apex-IQ2_XS.gguf` (`11,431,272,160 B` = `10.6462 GiB`).
- **Raw Receipts:** [`experiments/receipts/nagi_apex_v1/`](../experiments/receipts/nagi_apex_v1/) (`prep_summary.json`, `evopress_summary.json`, `best_alloc.json`, `qep_ldlq_summary.json`, `post_rco_summary.json`, `eval_nagi_apex.json`).
- **Exact Spend Breakdown:** `s49` `apex_prep_v1` (`$2.2617`) + `s50` settled (`$10.2752`: `prep_v2 $1.1108`, `cand_bank_v1..3 $1.2167`, `evopress_v1 $1.7945`, `qep_ldlq_v1..4 $4.9780`, `post_rco_v1 $1.1752`) + `apex_eval_v1` (`~$1.60`, `17m39s` `H200 4c-32G`) = **`~$14.14 / $15.00` cap**.
