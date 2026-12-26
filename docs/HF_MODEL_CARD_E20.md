---
base_model:
- meta-models/Muse-Glimmer-1.5-30B
base_model_relation: quantized
quantized_by: nagisanzeninz
tags:
- gguf
- llama.cpp
- quantization
- 2-bit
- iq2_xxs
- nagi-quant
- math
- reasoning
license: other
---

# Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS (`E20`)

**Sub-10 GiB (`9.9998 GiB`, `10,737,172,256 B`, `3.084 BPW`) 2-Bit Stock-GGUF Quantization of [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (`27.855B` Text Parameters) — Upgraded from `E19` to `E20` for Full `2,792/2,792` Stability, `−18.5%` Lower BF16 Teacher KL (`12/12` `val_128` Channels), `−8.4%` Fewer Tokens, and `0/492` HumanEval Loops in Unmodified Stock `llama.cpp`**

[![Code & Proofs](https://img.shields.io/badge/GitHub-nagisanzenin%2Fnagi--quant-1D4ED8?logo=github)](https://github.com/nagisanzenin/nagi-quant)
[![Lean 4.37.1](https://img.shields.io/badge/Lean%204-16%20Pillars%20%7C%20187%20Theorems%20%7C%200%20sorry-0F4C81)](https://github.com/nagisanzenin/nagi-quant/tree/main/formal)
[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25604534.svg)](https://doi.org/10.5281/zenodo.25604534)
[![Stock llama.cpp](https://img.shields.io/badge/Runtime-100%25%20Stock%20llama.cpp-0B2545)](https://github.com/ggml-org/llama.cpp)

![E20 vs Unsloth Benchmark & KL Comparison](figures/e20_nagi_iq2_xxs_benchmark.png)

> **Canonical File & Release Upgrade:** `Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS.gguf` in this repository now serves **`Nagi E20`** (`9.9998 GiB`, `10,737,172,256 B`), superseding the earlier **`E19`** (`9.9983 GiB`, `10,735,628,064 B`) weights while keeping the exact filename and download links seamless for existing users.

---

## Radical-Honesty Summary: Where `E20` Wins vs. Where `Unsloth UD-IQ2_XXS` Edges Ahead

We report **both sides transparently** on identical unmodified stock `llama.cpp` with zero cherry-picking and zero censored stragglers. We explicitly do NOT claim to have beaten Unsloth UD-IQ2_XXS on 3-Bench Macro avg@3 (94.64% vs. 95.08%, −0.44 pp, statistically tied, paired perm p = 0.216).

### Where `Nagi E20` Wins
- **Strictly `< 10.0000 GiB`:** **`9.9998 GiB`** (`10,737,172,256 B`, **`3.084 BPW`** across `27.855B` text parameters) vs. `Unsloth UD-IQ2_XXS` `10.0029 GiB` (`10,740,580,128 B`, `3.085 BPW`) — **`−3.25 MiB` smaller** (`245,984 B` below the exact `10 GiB` ceiling).
- **BF16 Teacher Fidelity (`12/12` `val_128` channels, `131K` tok):** **`−18.5%` lower composite KL** (`0.1225` vs. `0.1502`), beating Unsloth on **every** held-out domain (`FineWeb −11.5%`, `FineWeb p99 −12.6%`, `FineWeb KL > 1 −19.6%`, `FineWeb Top-2 Margin −14.7%`, `College STEM −5.3%`, `Harmony Math −25.8%`, `Harmony Code −27.8%`, `Harmony Sci/Chat −16.7%`, `Harmony Control ≥200k −35.0%`).
- **Token Efficiency:** **`−8.4%` fewer total completion tokens** across full `Gold n=3` (`974,496` vs. `1,064,291`, saving `89,795` tokens; fewer `>2,048`-token contexts `40` vs. `48`; `27` vs. `31` `>2,048`-token completions).
- **MMLU-Pro STEM `pass@1` & Pure Majority Voting:** **`89.00%` vs. `87.00%` (`+2.00 pp`) `pass@1`** (`7–3` W/L), **`90.50%` vs. `88.50%` (`+2.00 pp`) `maj@3`** (`5–1` W/L), and **`96.17%` vs. `95.63%` (`+0.53 pp`, exact unrounded `+1.6/3 = +0.5333 pp`)** pure 3-Bench Macro `maj@3` (`>= 2/3` passing across `MATH-500 maj@3`, `MMLU-Pro STEM maj@3`, and `HumanEval maj@3 = 100.0%` [`164/164` on both models]).
- **Reliability & Stock Runtime:** **`100.0%` strict JSON-200** (`200/200`), **`0/492` HumanEval loops**, **`1/2,792` (`0.036%`)** total 3-channel loop rate (curing `E19`'s `3` confirmed `8,192`-tok HumanEval loops [`he_145`, `he_39`] on Gold `n=3`, `6/12` [`50%`] `he_145` runaways [`2` motif loops] in Step-0 stress canary, and `38` stragglers), **`3/3` `verify_logits` (`max_lp_diff = 0.0130`)**, **`8/8` Stage 3 kill gates**, **`132/132` hard-stress smoke (`0` loops, `0` truncs)**, and **100% unmodified stock `llama.cpp`** (zero custom kernels).

### Where `Unsloth UD-IQ2_XXS` Edges Ahead
- **Full Paired `Gold n=3` `avg@3` (`2,792/2,792`, `T=0.6`, `8,192` max tokens; `50,000` paired permutations, `e20_vs_unsloth_paired_audit.json`):** `Unsloth UD-IQ2_XXS` scores **`95.08%`** 3-Bench Macro `avg@3` vs. `E20` **`94.64%`** (**`−0.44 pp`**, statistically tied, `paired perm p = 0.216`, `Wald z p = 0.213`):
  - `MATH-500`: `96.73%` vs. `97.47%` `avg@3` (`−0.73 pp`, `perm p = 0.088`, `z p = 0.062`; `maj@3` `98.00%` vs. `98.40%`, `pass@1` `95.80%` vs. `98.20%`)
  - `MMLU-Pro STEM`: `88.00%` vs. `88.17%` `avg@3` (`−0.17 pp`, `perm p = 1.00`, `z p = 0.842`)
  - `HumanEval`: `99.19%` vs. `99.59%` `avg@3` (`−0.41 pp`, `perm p = 0.688`, `z p = 0.415`; `maj@3` tied at `100.0%` [`164/164`], `pass@1` tied at `99.39%`)
- **Zero-Loop Count:** `Unsloth` recorded `0/2,792` (`0.000%`) loops vs. `E20` `1/2,792` (`0.036%`, a single motif loop on `MATH-500 idx=168 sample=0` hitting `8,192` tokens).

---

## Quick Start (Unmodified Stock `llama.cpp`)

Fits comfortably inside **12 GB VRAM** (with FP16 KV cache) or **16 GB Apple Silicon unified memory** — zero custom forks, plugins, or C++ patches required:

```bash
# 1. Download canonical E20 weights (9.9998 GiB / 10,737,172,256 B)
huggingface-cli download nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-GGUF \
  Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS.gguf --local-dir .

# 2a. Launch stock llama-server (OpenAI-compatible API, native Jinja Harmony template)
llama-server \
  -m Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS.gguf \
  -ngl 99 -fa on --jinja \
  -c 10240 --temp 0.6 --top-p 0.95 --top-k 40 \
  --reasoning-effort low

# 2b. Or run interactive stock llama-cli
llama-cli \
  -m Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS.gguf \
  -ngl 99 -fa on --jinja \
  -c 10240 --temp 0.6 --top-p 0.95 --top-k 40 \
  --reasoning-effort low
```

*(On older `llama.cpp` builds that predate `--reasoning-effort`, pass `--chat-template-kwargs '{"reasoning_effort":"low"}'` instead.)*

---

## Full Paired `Gold n=3` Benchmark Results (`2,792 / 2,792`, Zero Censored Stragglers)

Evaluated head-to-head on identical **unmodified stock `llama-server`** (`-ngl 99 -fa on --jinja`, `temp=0.6`, `top_p=0.95`, `top_k=40`, `reasoning_effort="low"`, uniform `max_tokens=8192`, `ctx_size=10240`, canonical + symbolic `v2` grader, **100.0% completion coverage**):

| Metric | `BF16` Ref (`51.90 GiB`) | `Unsloth UD-IQ2_XXS` (`10.0029 GiB`) | **`Nagi E20 IQ2_XXS` (`9.9998 GiB`)** | Delta (`E20 − Unsloth`) |
|---|---:|---:|---:|---:|
| **Exact Disk / VRAM Size** | `51.90 GiB` | `10.0029 GiB` (`10,740,580,128 B`) | **`9.9998 GiB` (`10,737,172,256 B`)** | **`−3.25 MiB` (`< 10 GiB`)** |
| **3-Bench Macro (`avg@3`)** | — | **`95.08%`** | `94.64%` | `−0.44 pp` *(tied, perm `p = 0.216`)* |
| **3-Bench Macro (pure `maj@3`)*** | — | `95.63%` | **`96.17%`** | **`+0.53 pp`** *(unrounded `+1.6/3`)* |
| **3-Bench Macro (`pass@1`)** | — | `94.86%` | `94.73%` | `−0.13 pp` |
| **MMLU-Pro STEM (`200`, `avg@3`)** | `87.50%` *(n=1)* | `88.17%` | `88.00%` | `−0.17 pp` *(perm `p = 1.00`)* |
| **MMLU-Pro STEM (`maj@3` / `pass@1`)** | — | `88.50%` / `87.00%` | **`90.50%` / `89.00%`** | **`+2.00 pp` / `+2.00 pp`** |
| **MATH-500 (`500`, `avg@3`)** | — | **`97.47%`** | `96.73%` | `−0.73 pp` *(perm `p = 0.088`)* |
| **MATH-500 (`maj@3` / `pass@1`)** | — | **`98.40%` / `98.20%`** | `98.00%` / `95.80%` | `−0.40 pp` / `−2.40 pp` |
| **HumanEval (`164`, `avg@3` / `maj@3` / `pass@1`)** | — | **`99.59%`** / `100.0%` / `99.39%` | `99.19%` / **`100.0%`** / **`99.39%`** | `−0.41 pp` / **`0.00 pp`** / **`0.00 pp`** *(perm `p = 0.688`)* |
| **Strict JSON Schema (`200`, `n=1`)** | — | **`100.00%`** | **`100.00%`** | **`0.00 pp` (TIE)** |
| **Total Completion Tokens (`2,792` gens)** | — | `1,064,291` | **`974,496`** | **`−8.4%` (`−89,795` tok)** |
| **HumanEval / Total 3-Channel Loops** | — | **`0/492` / `0/2,792`** | **`0/492`** / `1/2,792` (`0.036%`) | `+1` MATH motif loop |
| **Stock `llama.cpp` Logit Parity** | Reference | Stock `file_type=19` | **`3/3` top-1 (`max_lp_diff = 0.0130`)** | **Zero custom kernels** |

*\*Pure 3-Bench Macro `maj@3` = mean of `>= 2/3` majority-vote accuracy across all three benchmarks (`MATH-500 maj@3` `98.00%` vs. `98.40%`, `MMLU-Pro STEM maj@3` `90.50%` vs. `88.50%`, and `HumanEval maj@3` `100.0%` [`164/164` `>= 2/3` passing on both models]); exact unrounded delta `+1.6/3 = +0.5333 pp` (`+0.53 pp`).*

---

## Held-Out BF16 Teacher Fidelity (`val_128` `12/12` Sweep & `val_64`, 100% Zero-Leak)

Every calibration and on-policy training sequence passed exact + 48-char substring + post-tokenization 12-gram deduplication against **all `14,215` evaluation items** (`MATH-500`, all `12,032` `MMLU-Pro` questions, `HumanEval`, `JSON-200`, `GSM8K`) plus `val_128` and `val_64` (`0` leaks).

| Held-Out Channel (`val_128`, `131,072` tok) | `Unsloth UD-IQ2_XXS` | **`Nagi E20 IQ2_XXS`** | Relative Gain |
|---|---:|---:|---:|
| **1. 6-Channel Composite KL** | `0.15022` | **`0.12250`** | **`−18.5%`** |
| **2. Overall Mean KL (`128` seqs)** | `0.07929` | **`0.06628`** | **`−16.4%`** |
| **3. FineWeb-Edu Mean KL (OOD)** | `0.08207` | **`0.07264`** | **`−11.5%`** |
| **4. FineWeb-Edu `p99` Heavy Tail** | `0.93066` | **`0.81300`** | **`−12.6%`** |
| **5. FineWeb-Edu Worst Token (`max`)** | `8.6342` | **`8.4274`** | **`−2.4%`** |
| **6. FineWeb-Edu `KL > 1` Fraction** | `0.882%` | **`0.709%`** | **`−19.6%`** |
| **7. FineWeb-Edu Top-2 Margin Error** | `0.30325` | **`0.25856`** | **`−14.7%`** |
| **8. College/Grad STEM KL (`Phys/Chem/Eng/Bio`)** | `0.03865` | **`0.03662`** | **`−5.3%`** |
| **9. Harmony Math KL** | `0.08231` | **`0.06111`** | **`−25.8%`** |
| **10. Harmony Code KL** | `0.11128` | **`0.08035`** | **`−27.8%`** |
| **11. Harmony Sci/Chat/JSON KL** | `0.11721` | **`0.09767`** | **`−16.7%`** |
| **12. Clean Harmony Control Tokens (`id ≥ 200000`)** | `0.28391` | **`0.18443`** | **`−35.0%`** |
| *Legacy `val_64` Overall / FineWeb / Composite KL* | `0.09409` / `0.08238` / `0.19559` | **`0.08313` / `0.07597` / `0.17844`** | **`−11.6%` / `−7.8%` / `−8.8%`** |
| *Logit Scale Slope (`β_top10` FW / STEM)* | `0.9737` / `0.9832` | **`0.9993` / `1.0079`** | **`output_norm = 1.000000` locked** |

---

## Why `E20` Replaced `E19` & Scientific Lessons (`Boundary Laws #15–#22`)

Full open-source compiler, reproducible receipts, and **`16` Pillars / `187` audited Lean 4 theorems (`0 sorry`)** are published at [`github.com/nagisanzenin/nagi-quant`](https://github.com/nagisanzenin/nagi-quant).

1. **Why We Replaced `E19`:** Although `E19` (`Plan S1a`, `36` modified tensors) achieved a lower 1-step teacher KL (`0.1132`), subsequent un-censored audits revealed **`38` missing straggler generations** (`14` MATH + `24` MMLU timeouts in its initial 4-way eval) and **`3` confirmed `8,192`-tok HumanEval loops (`he_145`, `he_39`) on Gold `n=3` plus `6/12` (`50%`) `he_145` runaways (`2` motif loops) in Step-0 stress canary**.
2. **How `E20` Cured It:**
   - **Minimal `Plan A1` Stage 2 (`413/417` Unsloth tensors kept bit-exact):** Converts only `4` safe late-layer `attn_q` tensors (`blk.{30,38,44,45}.attn_q.weight`, `Q4_K → IQ4_XS`, Ledoit-Wolf `η = 0.28`, 2-pass CDQ, `4/4` accepted) to save `3.25 MiB` (`10,737,172,256 B = 9.9998 GiB < 10 GiB`) with **zero FFN, zero `attn_output`, and zero NoPE/K-V structural perturbation**.
   - **On-Policy Tail-OPKL Stage 3 (`120` steps, `8/8` Kill Gates Passed):** Trains `492` super-scales + `208` layer norms (`output_norm = 1.000000` and all `104` QK norms hard-frozen) on `1,920` total sequences (`1,536` zero-leak off-policy + `384` zero-leak on-policy student rollouts: `160` Code / `128` Math / `96` Sci-Chat) with per-domain `β_top10` calibration floors, `C¹` Huber-tail & Top-2 margin control, `2.5×` clean control-token weighting, and `172` Polyak sub-scale flips — passing **`132/132` hard-stress smoke with `0` loops and `0` truncations**.
3. **Honest Lessons on Long-Horizon Quantization (`Boundary Laws #15–#22`):**
   - **Laws #15–#18 (Formalized in Lean 4):** Proved *RMSNorm Directional-Contraction Bypass & Domain-Selective Shrinkage* (`#15`), *`K`-Step Autoregressive Attractor-Trap Amplification* (`#16`), *Sub-Block DC-Bias Pythagoras & NoPE Repeated-Key Amplification* (`#17`), and *Censored Straggler Survivorship Bias* (`#18`, explaining why even `1.4%` missing timeouts can invert apparent `avg@3` rankings).
   - **Laws #19–#22 (Long-Horizon Trade-Offs):** Follow-up ablations (`E21`) using strictly **zero-NoPE SWA-only `attn_q` donors (`0` Global NoPE donors, `12–18` SWA `attn_q`)** plus `2048`-token rollouts pushed 1-step teacher KL down to `0.1156–0.1211`, yet dropped hard OOD AIME/Olympiad Math (`−6.2` to `−7.8 pp` before Stage 3), increased OOD truncations (`7–9` vs. `4`), and on Gold `n=3` (`E21-C2`, `2,790/2,792`) won `4/4` non-long STEM subjects (`+1.1 pp`) while dropping `−22.2 pp` on `MATH ≥ 2,048` and `−4.4 pp` on MMLU Engineering (`94.44%–94.57%` Macro `avg@3`, `3/2,792` loops/runaways) and was cleanly withheld — confirming that **teacher-forced KL alone cannot predict long-horizon autoregressive stability**, and establishing **`E20`** as our cleanest verified sub-10 GiB stock-GGUF release.

---

## File Details & Verification Receipt

| Field | Value |
|---|---|
| **Repository File** | `Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS.gguf` *(Release `E20`)* |
| **Exact Byte Size** | `10,737,172,256 B` (`9.9998 GiB`, `3.084 BPW` on `27.855B` params vs. Unsloth `3.085 BPW`, `−3,407,872 B`) |
| **GGUF Format** | `file_type = 19` (`IQ2_XXS`), `731` tensors total (`730` non-embedding tensors written; `0.6261%` of patched tensor bytes / `0.5916%` of total file bytes modified) |
| **Norm Integrity** | `output_norm.weight` ratio = `1.000000` (frozen); `104/104` QK norms frozen |
| **Runtime Parity** | `verify_logits`: `3/3` top-1 match, `max_lp_diff = 0.0130` (`< 0.05` gate) |
| **SHA-256 Checksum** | Verified automatically by Hugging Face Git LFS (see the **Files and versions** tab) |

---

## Citation

```bibtex
@misc{duong2026nagie20,
  author       = {Duong, Quan},
  title        = {Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS (E20): Sub-10 GiB Stock-GGUF 2-Bit Quantization via Minimal Plan A1 and On-Policy Tail-OPKL},
  year         = {2026},
  month        = dec,
  howpublished = {\url{https://huggingface.co/nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-GGUF}},
  doi          = {10.5281/zenodo.25604534}
}
```
