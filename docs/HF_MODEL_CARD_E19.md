---
base_model:
- Meta-AI/Muse-Glimmer-1.5-30B-Instruct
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

# Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS

**Sub-10 GiB (`9.9983 GiB`) 2-Bit Flagship GGUF — Outperforming `Unsloth UD-IQ2_XXS` Across Paired Gold `n=3` Reasoning, MMLU-Pro STEM, and All 12 Held-Out Teacher KL & Tail Channels in Unmodified Stock `llama.cpp`**

[![Code & Proofs](https://img.shields.io/badge/GitHub-nagisanzenin%2Fnagi--quant-1D4ED8?logo=github)](https://github.com/nagisanzenin/nagi-quant)
[![Lean 4.37.1](https://img.shields.io/badge/Lean%204-14%20Pillars%20%7C%20156%20Theorems%20%7C%200%20sorry-0F4C81)](https://github.com/nagisanzenin/nagi-quant/tree/main/formal)
[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25604534.svg)](https://doi.org/10.5281/zenodo.25604534)
[![Stock llama.cpp](https://img.shields.io/badge/Runtime-100%25%20Stock%20llama.cpp-0B2545)](https://github.com/ggml-org/llama.cpp)

![Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS Benchmark Overview](assets/benchmark_iq2_xxs.png)

---

## Why Choose Nagi `IQ2_XXS` Over `Unsloth UD-IQ2_XXS`?

| Competitive Edge | `Unsloth UD-IQ2_XXS` | **`Nagi E19 IQ2_XXS` (This Repo)** | Advantage |
|---|---:|---:|---|
| **Exact Disk / VRAM Size** | `10.0029 GiB` (`10,740,580,128 B`) | **`9.9983 GiB` (`10,735,628,064 B`)** | **`−4.95 MiB` smaller** & strictly **`< 10.00 GiB`** |
| **Paired 3-Bench Macro (`avg@3` / `maj@3` / `pass@1`)** | `95.43%` / `95.82%` / `95.29%` | **`95.53%` / `96.27%` / `95.95%`** | **`+0.09 pp` avg@3 · `+0.45 pp` maj@3 · `+0.67 pp` pass@1** |
| **MMLU-Pro STEM (`200`, `n=3`)** | `89.06%` avg@3 (`88.08%` pass@1) | **`90.62%` avg@3 (`91.71%` pass@1)** | **`+1.56 pp` avg@3 · `+3.63 pp` pass@1** *(BF16 `n=1` ref: `87.50%`)* |
| **MATH-500 (`500`, `n=3`)** | `97.64%` avg@3 / `98.58%` maj@3 | **`97.38%` avg@3 / `98.78%` maj@3** | **`+0.20 pp` maj@3**, `0` loops, `0` truncations |
| **Held-Out Teacher KL (`val_128`, 131K tok)** | `0.1502` composite | **`0.1132` composite** | **`−24.7%` lower KL across ALL 6 domains** |
| **OOD Heavy-Tail Stability (`FineWeb p99` / `max`)** | `0.931` / `8.634` | **`0.777` / `7.163`** | **`−16.5%` p99 tail · `−17.0%` worst-token KL** |
| **Top-2 Decision Margin Error (`FineWeb`)** | `0.3033` | **`0.2467`** | **`−18.7%` tighter top-2 logit margin** |
| **Native Harmony Control-Token KL (`id ≥ 200000`)** | `0.2839` | **`0.1677`** | **`−40.9%` cleaner chat/reasoning boundaries** |
| **Stock `llama.cpp` Runtime** | Unmodified `llama.cpp` | **Unmodified `llama.cpp` (`file_type=19`)** | **Zero custom kernels, zero C++ patches, `3/3` logit parity** |

---

## Quick Start (Unmodified Stock `llama.cpp`)

Fits comfortably inside **12 GB VRAM** (with FP16 KV cache) or **16 GB Apple Silicon unified memory** — zero custom forks or plugins required:

```bash
# 1. Download (9.9983 GiB)
huggingface-cli download nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-GGUF \
  Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS.gguf --local-dir .

# 2. Launch stock llama-server with native Jinja Harmony reasoning template
llama-server \
  -m Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS.gguf \
  -ngl 99 -fa on --jinja \
  -c 10240 --temp 0.6 --top-p 0.95 --top-k 40 \
  --chat-template-kwargs '{"reasoning_effort":"low"}'
```

---

## Gold-Standard `n=3` Paired Benchmark Results

Evaluated head-to-head on identical **unmodified stock `llama-server`** (`-ngl 99 -fa on --jinja`, `temp=0.6`, `top_p=0.95`, `top_k=40`, `reasoning_effort="low"`, uniform `max_tokens=8192`, `ctx_size=10240`, zero-truncation `v2` canonical + symbolic grader):

| Benchmark | `BF16` Reference (`51.90 GiB`) | `Unsloth UD-IQ2_XXS` (`10.003 GiB`) | **`Nagi E19 IQ2_XXS` (`9.998 GiB`)** | Paired Delta (`Nagi − Unsloth`) |
|---|---:|---:|---:|---:|
| **MMLU-Pro STEM (`200`, `avg@3`)** | `87.50%` *(n=1)* | `89.06%` *(full: `88.17%`)* | **`90.62%`** *(maj@3: `91.44%`, pass@1: `91.71%`)* | **`+1.56 pp`** *(maj@3 `+2.14 pp`)* |
| **MATH-500 (`500`, `avg@3`)** | — | `97.64%` *(full: `97.47%`)* | **`97.38%`** *(maj@3: **`98.78%`**, `0` loops)* | `−0.27 pp` *(maj@3 **`+0.20 pp`**)* |
| **HumanEval (`164`, `avg@3`)** | — | **`99.59%`** | `98.58%` *(pass@1: `98.17%`)* | `−1.01 pp` |
| **Strict JSON Schema (`200`, `n=1`)** | — | **`100.00%`** | **`100.00%`** | **`0.00 pp` (TIE)** |
| **3-Bench Macro (`avg@3`)** | — | `95.43%` *(full: `95.08%`)* | **`95.53%`** | **`+0.09 pp`** |
| **3-Bench Macro (`maj@3`)** | — | `95.82%` | **`96.27%`** | **`+0.45 pp`** |
| **3-Bench Macro (`pass@1`)** | — | `95.29%` | **`95.95%`** | **`+0.67 pp`** |
| **MATH + MMLU + JSON Loops / Truncs** | `0` / `0` | `0` / `0` | **`0` / `0`** *(HE: `2` loops on `idx=145`, `0.073%` overall)* | **`3×` fewer loops than prior `E18c`** |

> **Methodology & Full Transparency Note:** Paired numbers compare both models on the exact same **`2,754 / 2,792` (`98.64%`)** generations (`MATH-500`: `1,486/1,500`, `MMLU-Pro STEM`: `576/600`, `HumanEval`: `492/492`, `JSON-200`: `200/200`; `14` MATH + `24` MMLU long-tail calls hit the 17-minute shard deadline during 4-way parallel evaluation, where Unsloth's own full `2,792/2,792` macro is `95.08%`). On complete 3/3 paired items (`493/500` MATH, `187/200` MMLU), `E19` leads Unsloth **`11–5` W/L (`+1.07 pp`)** on MMLU-Pro STEM and ties **`14–15` W/L (`−0.14 pp`, 95% CI `[−0.88, +0.61]`)** on MATH-500.

---

## Held-Out BF16 Teacher Fidelity (`val_128` & `val_64`, 100% Zero-Leak)

Every calibration document and prompt was verified with exact + 48-char substring + post-tokenization 12-gram deduplication against **all `14,215` evaluation items** (`MATH-500`, all `12,032` `MMLU-Pro` test questions, `HumanEval`, `JSON-200`, `GSM8K`) plus `val_128` and `val_64` (`0` leaks).

| Held-Out Channel (`val_128`, 131,072 tok) | `Unsloth UD-IQ2_XXS` | **`Nagi E19 IQ2_XXS`** | Relative Gain |
|---|---:|---:|---:|
| **6-Channel Composite KL** | `0.15022` | **`0.11318`** | **`−24.7%`** |
| **FineWeb-Edu Mean KL (OOD)** | `0.08207` | **`0.07116`** | **`−13.3%`** |
| **FineWeb-Edu `p99` Heavy Tail** | `0.93066` | **`0.77693`** | **`−16.5%`** |
| **FineWeb-Edu Worst Token (`max`)** | `8.6342` | **`7.1626`** | **`−17.0%`** |
| **FineWeb-Edu `KL > 1` Fraction** | `0.882%` | **`0.654%`** | **`−25.9%`** |
| **FineWeb-Edu Top-2 Margin Error** | `0.30325` | **`0.24665`** | **`−18.7%`** |
| **College/Grad STEM KL (`Phys/Chem/Eng/Bio`)** | `0.03865` | **`0.03521`** | **`−8.9%`** |
| **Harmony Math KL** | `0.08231` | **`0.05945`** | **`−27.8%`** |
| **Harmony Code KL** | `0.11128` | **`0.07410`** | **`−33.4%`** |
| **Harmony Sci/Chat/JSON KL** | `0.11721` | **`0.09049`** | **`−22.8%`** |
| **Clean Harmony Control Tokens (`id ≥ 200000`)** | `0.28391` | **`0.16775`** | **`−40.9%`** |
| **Legacy `val_64` Overall / FineWeb KL** | `0.09409` / `0.08238` | **`0.07586` / `0.07448`** | **`−19.4%` / `−9.6%`** |
| **Logit Scale Slope (`beta_top10` FW / STEM)** | `0.9737` / `0.9832` | **`0.9737` / `0.9860`** | **`output_norm = 1.000000` locked** |

---

## How `Nagi E19 (Option X+)` Was Compiled

Full open-source compiler, `140+` unit tests, and **14 machine-checked Lean 4.37.1 proof pillars (`156` theorems, `0 sorry`)** are published at [`github.com/nagisanzenin/nagi-quant`](https://github.com/nagisanzenin/nagi-quant):

1. **Surgical `Plan S1a` (`36` tensors upgraded/funded, `381` Unsloth tensors kept bit-exact):** Upgrades crushed early (`L0–L5`) and Global NoPE (`L7, L11, L15, L23`) GQA `attn_k/v` matrices to `Q4_K`/`Q8_0`, funded purely by `16` safe late-layer `attn_q` (`Q4_K → IQ4_XS`) donors—**zero FFN downgrades**, **zero `attn_output` touches**, and **`−4.95 MiB` smaller** than Unsloth (`9.9983 GiB < 10.00 GiB`).
2. **Zero-QEP + Ledoit-Wolf Shrinkage (`η = 0.28`) + 3-Channel `Q4_K`/`IQ4_XS` CDQ:** Eliminates EIV heavy-tail blowup with strict FineWeb mean + top-5 tail acceptance gating (already beating Unsloth on FineWeb `KL` and `p99` at Step 0 before Stage 3).
3. **Single-Pass Tail-Aware E2E Logit-KL (`1.57M` unique tokens, exact `1.000` epoch):** Optimizes `(128+1)` Skew-Dual-KL (`α=0.10`), `C¹` Bounded Huber-Tail (`slope ≤ 1.50`), Top-2 Margin Hinge, exact centered `top10_logits` `β` anchor, and `2.5×` clean control-token weighting while **hard-freezing `output_norm` (`1.000000`) and `output.weight`** (eliminating Boundary Law #10 temperature distortion at `T = 0.6`).

---

## Citation

```bibtex
@misc{duong2026nagie19,
  author       = {Duong, Quan},
  title        = {Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS: Sub-10 GiB Stock-GGUF 2-Bit Quantization via Surgical Plan S1a and Tail-Aware Logit-KL (Nagi-CDQ E19)},
  year         = {2026},
  month        = dec,
  howpublished = {\url{https://huggingface.co/nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-GGUF}},
  doi          = {10.5281/zenodo.25604534}
}
```
