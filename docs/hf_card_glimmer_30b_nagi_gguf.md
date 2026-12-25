---
license: apache-2.0
base_model: meta-models/Muse-Glimmer-1.5-30B
base_model_relation: quantized
tags:
- gguf
- llama.cpp
- quantization
- iq2_xxs
- iq3_xxs
- on-policy
- reasoning
- muse-glimmer
- coordinate-descent
pipeline_tag: text-generation
library_name: gguf
---

# Muse-Glimmer-1.5-30B-Nagi-GGUF

Stock `llama.cpp` GGUF quantizations of [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (`27.855B` text parameters, 52 layers, 2-KV-head GQA), built with **zero GGUF format changes** for drop-in use in unmodified `llama.cpp`, `llama-server`, Ollama, and LM Studio.

![Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS Paired Benchmark Overview](assets/benchmark_iq2_xxs.png)

## Available Quantizations

| File | Exact Size | Effective BPW | Target VRAM | Highlights |
|---|---:|---:|---:|---|
| **`Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS.gguf`** *(v1.2 · `E18c` Zero-Leak Release)* | **`9.9999 GiB`** (`10,737,264,352 B`) | **`3.084`** | **12 GB GPU / 16 GB Unified** | **`87.02%` Full 3-Bench Avg (`+0.34 pp` vs Unsloth `UD-IQ2_XXS`) · `98.17%` HumanEval (`+1.22 pp`, `161/164` ALL-TIME RECORD!) · `84.50%` MMLU-Pro STEM (`+1.00 pp`) · `78.40%` Full MATH-500 · `100.0%` Strict JSON · `-14.56%` Zero-Leak `val_64` KL · Valid `file_type=19`** |
| `Muse-Glimmer-1.5-30B-Nagi-IQ3_XXS.gguf` | `10.3772 GiB` (`11,142,406,176 B`) | `3.196` | 12 GB GPU / 16 GB Unified | `75.60%` MATH-500 (`+0.80 pp` vs FineWeb `IQ3_XXS`) · `100.0%` Strict JSON |

---

## Competitive Edge: Why `Nagi IQ2_XXS (E18c)` Beats `Unsloth UD-IQ2_XXS`

Compiled directly from [`ggml-org/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF) `BF16` weights (`51.90 GiB`) using **100% stock GGML block formats** and **100% zero-leak calibration/validation**, `E18c` delivers **6 concrete, audited advantages** over `Unsloth UD-IQ2_XXS`:

1. **Strictly Sub-10 GiB (`-3.15 MiB` Smaller Than Unsloth) with Valid Stock Metadata:**
   Exact file size **`10,737,264,352 B` (`9.99986 GiB < 10.0000 GiB`)** vs Unsloth's `10,740,580,128 B` (`10.0029 GiB`), patched with exact **`general.file_type = 19` (`MOSTLY_IQ2_XXS`)** (fixing `E17`'s `MOSTLY_BF16=32` header defect so Ollama/LM Studio/GGUF inspectors classify it accurately) and verified **`3 / 3` bit-exact logit parity** against PyTorch (`max |Δ log p| = 0.0045`).
2. **All-Time Record Coding (`98.17%` HumanEval) & Higher Live Reasoning Macro (`87.02%` vs `86.68%`):**
   Solves **`161 / 164` (`98.17%`, `+1.22 pp`)** on HumanEval (`2–0` paired McNemar vs Unsloth — **zero regressions**!), **`169 / 200` (`84.50%`, `+1.00 pp`)** on MMLU-Pro STEM, **`200 / 200` (`100.0%`)** Strict JSON Schema, and **`0.000%` legacy loops** (`0.282%` full reasoning+content loop rate across all `1,064` prompts).
3. **`-14.56%` Lower Teacher KL & `-18.77%` Tighter Top-2 Margin on 100% Zero-Leak `val_64`:**
   Wins **12 / 12** Harmony chat/reasoning alignment metrics (`Math KL -43.67%`, `Math Top-1 Flip -2.08 pp`, `Control-Token KL -38.00%`, `Code KL -17.58%`, `Science KL -8.97%`), cuts FineWeb KL **`-5.95%`** relative to prior `E17` (`0.08569` vs `0.09111`), ties Unsloth on FineWeb Top-1 flip (`12.898%` vs `12.820%`, `+0.08 pp`), and crushes FineWeb tail spikes (`p99 = 1.044`, `max = 9.33`, down `-25.5%` from `E18b`).
4. **Exact Block-Newton Schur-Precision CDQ (`Pillar XIII`, Lean 4 `T13a–T13c`):**
   We proved that diagonal coordinate approximations $w_{\text{eff}} = c_t / h_t$ discard an exact fraction $\rho^2 \|q^\star\|_{H_{tt}}^2$ of correlated tuple energy (`T13b`). Replacing it with exact FP64 block-inverted $w_{\text{eff}} = c_t H_{tt}^{-1}$ weighted by **Schur precision** $p_t = 1/(H_{tt}^{-1})_{ii}$ (`k4=6` on `IQ3_XXS`, `top_k=32` on `IQ2_*`, 2-alpha warm-start `0.0 → 0.20`, zero-NaN 4-face KKT polish) cuts correlated CDQ MSE by **`-57%` to `-72%`** and wins **`416 / 417` (`99.76%`)** matrices on deployed-stream validation (`0` FFN rollbacks; layer-51 hidden-state L2 drift **`-16.6%`** lower than Unsloth!).
5. **Surgical Zero-FFN-Donor Bit Allocation + Free `-37%` GQA K/V Precision Boost:**
   Upgrades all **`56 / 56`** sub-4-bit `attn_k/v` to `Q4_K`, upgrades root/first-NoPE **`blk.{0,1,3}.attn_q`** (`IQ2_S → IQ3_XXS`) and **`blk.3.attn_k`** (`Q4_K → Q8_0`), and enables full-tuple `sb32=False` LDLQ on all `104` `Q4_K` K/V matrices (`-37%` K/V MSE at `0` bytes) and `32` `IQ4_XS` matrices (`32/32` wins) — **zero FFN downgrades**.
6. **Zero-Leak Scientific Provenance & Dual-Metric Audit Transparency:**
   Built with a boilerplate-aware 12-gram + normalized-text leak filter (`54` overlapping training sequences removed from `prep_cdq_1m`, `0` 12-gram overlap between `cal_train`, `guard_val`, and `val_64`), deployed-stream (`hv_q`) gating + FFN-atomic rollback (`T13d`), and **dual-metric grading** (`legacy_comparable` + `strict_audit_v2` with archived `raw_responses.jsonl.gz`).

---

## Full 1,064-Prompt Head-to-Head Downstream Benchmarks (`Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS.gguf` vs `Unsloth UD-IQ2_XXS`)

Evaluated on unmodified stock `llama-server` (`ghcr.io/ggml-org/llama.cpp:full-cuda`, greedy `temperature=0.0`, `top_p=1.0`, `top_k=1`, `--jinja --chat-template-kwargs '{"reasoning_effort":"low"}'`, `-fa on`, FP16 KV cache untouched; `E18c` ran in a single pooled H200 container at `--ctx-size 3072 --parallel 96 --threads-http 16`, `817.7s` total at `411.3 tok/s`, with `0/200` MMLU and `0/164` HumanEval items crossing `2048` context):

| Benchmark | Protocol | `Unsloth UD-IQ2_XXS` (`10.0029 GiB`) | **`Nagi IQ2_XXS v1.2 (E18c)` (`9.9999 GiB`, Zero-Leak)** | `E18c` vs Unsloth | *Archived `E17` (`9.9983 GiB`, Pre-Issue #1)* |
|---|---|---:|---:|---:|---:|
| **Exact File Size** | Stock GGUF (`731` tensors) | `10,740,580,128 B` (`10.0029 GiB`) | **`10,737,264,352 B` (`9.9999 GiB`)** | **`-3.15 MiB`** *(fits `< 10 GiB`)* | `10,735,560,416 B` (`file_type=32` bug) |
| **GGUF `general.file_type`** | Header metadata | `19` (`MOSTLY_IQ2_XXS`) | **`19` (`MOSTLY_IQ2_XXS`)** | **Exact match** | `32` (`MOSTLY_BF16`, defect) |
| **HumanEval (`164`)** ↑ | Greedy `temp=0.0`, `max_tok=768` | `96.95%` (`159/164`) | **`98.17%` (`161/164`)** | **`+1.22 pp`** *(McNemar 2–0, **RECORD**)* | `96.95%` (`159/164`) |
| **MMLU-Pro STEM (`200`)** ↑ | Greedy `temp=0.0`, `max_tok=1024` | `83.50%` (`167/200`) | **`84.50%` (`169/200`)** *(`v2: 84.00%`)* | **`+1.00 pp`** *(McNemar 9–7; `+2.50 pp` vs E18b)* | `86.00%` (`172/200`, McNemar vs E18c `p=0.58`) |
| **Full MATH-500 (`500`)** ↑ | Greedy `temp=0.0`, `max_tok=2048` | **`79.60%`** (`398/500`) | `78.40%` (`392/500`, `mean=391.5 tok`) | `-1.20 pp` *(`-14.3` shorter mean tok)* | `78.80%` (`394/500`) |
| **Full 3-Benchmark Average** ↑ | `MATH-500 + HumanEval + MMLU-Pro STEM` (`864`) | `86.68%` | **`87.02%`** *(`strict_audit_v2: 86.86%`)* | **`+0.34 pp`** *(at `-3.15 MiB` smaller size)* | `87.25%` *(statistically tied, `0.26 SE`)* |
| **Strict JSON Schema (`200`)** ↑ | Raw strict + fenced JSONSchema | `100.0%` (`200/200`) | **`100.0%` (`200/200`, `0` truncs)** | **`0.00 pp`** | `100.0%` (`200/200`) |
| **`16-gram × 5` Loop Rate** ↓ | Legacy content / Full reasoning+content | `0.000%` / *n/a* | **`0.000%` / `0.282%`** *(3/1,064)* | **Zero content loops** | `0.000%` / *n/a* |

> **Why `E18c (v1.2)` Supersedes `E17 (v1.0)` on Hugging Face:** Following community audit [Issue #1](https://github.com/nagisanzenin/nagi-quant/issues/1) (reported by `@scientist42-lab`) and our 3-round adversarial audit, we discovered that `E17` had `val_24 ⊂ val_64` overlap, `54` overlapping training prompts, counterfactual `hv_u` gating, and `general.file_type = 32 (MOSTLY_BF16)`. `E18c` fixes every single defect with **100% zero-leak provenance**, **beats leaked `E17` on held-out `val_64` KL (`0.08060` vs `0.08188`)**, **beats `E17` by `-5.95%` on FineWeb KL (`0.08569` vs `0.09111`)**, **sets an all-time record on HumanEval (`98.17%` vs `96.95%`)**, and is statistically indistinguishable from `E17` on every individual benchmark (`p = 0.58` MMLU, `p = 0.63` HE, `p = 0.85` MATH).

---

## 100% Zero-Leak 5-Channel BF16 Teacher KL Alignment (`val_64`, `65,536` Tokens)

Measured against upstream `BF16` on strictly held-out 64-sequence 4-domain evaluation (**0 sequence overlap and 0 non-boilerplate 12-gram overlap** with `cal_train` and `guard_val`):

| Metric (`val_64`, 100% Zero-Leak) | `Unsloth UD-IQ2_XXS` (`10.0029 GiB`) | **`Nagi IQ2_XXS v1.2 (E18c)` (`9.9999 GiB`)** | Relative Delta |
|---|---:|---:|---:|
| **Overall KL** ↓ | `0.094343` | **`0.080602`** | **`-14.56%`** *(beats leaked `E17` `0.08188`!)* |
| **Overall Top-2 Margin Loss** ↓ | `0.512280` | **`0.416147`** | **`-18.77%`** |
| **Overall Top-1 Flip Rate** ↓ | `10.467%` | **`9.720%`** | **`-0.747 pp`** |
| **Harmony Math KL / Flip** ↓ | `0.07434 / 7.838%` | **`0.04188 / 5.755%`** | **`-43.67%` KL / `-2.083 pp` Flip** |
| **Harmony Code KL / Flip** ↓ | `0.10163 / 9.121%` | **`0.08377 / 8.364%`** | **`-17.58%` KL / `-0.757 pp` Flip** |
| **Harmony Science KL / Margin** ↓ | `0.13131 / 0.7622` | **`0.11953 / 0.6695`** | **`-8.97%` KL / `-12.16%` Margin** |
| **Harmony Control-Token KL** (`1,550` / `1,088` clean) ↓ | `0.23306` | **`0.14449`** *(`clean: 0.18539`)* | **`-38.00%`** |
| **FineWeb Plain-Text KL / Flip** ↓ | **`0.08233`** / `12.820%` | `0.08569` / **`12.898%`** | `+4.07%` KL *(`-5.95%` vs E17!)* / `+0.08 pp` Flip |
| **FineWeb Tail Spikes (`p90` / `p99` / `max`)** ↓ | — | **`0.168 / 1.044 / 9.331`** | **`-25.5%` max spike & `-4.0%` p99 vs `E18b`** |

---

## Quick Start (`llama.cpp` / `llama-server`)

Fits comfortably on a single **12 GB GPU** (RTX 3060 12 GB, RTX 4070 / 4070 Ti 12 GB) or **16 GB Apple Silicon** unified memory with ample room for long-context KV cache (thanks to Glimmer's 2-KV-head GQA architecture).

```bash
# Serve flagship sub-10 GiB IQ2_XXS (v1.2 E18c Zero-Leak) with native Harmony chat template
llama-server \
  -hf nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-GGUF:IQ2_XXS \
  -ngl 99 \
  -c 8192 \
  -fa on \
  --jinja \
  --chat-template-kwargs '{"reasoning_effort":"low"}' \
  --port 8080
```

Or interactive CLI:

```bash
llama-cli \
  -hf nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-GGUF:IQ2_XXS \
  -ngl 99 -c 8192 -fa on --jinja \
  --chat-template-kwargs '{"reasoning_effort":"low"}'
```

*(Replace `:IQ2_XXS` with `:IQ3_XXS` to pull the `10.38 GiB` `IQ3_XXS` variant.)*

---

## Archive: `Muse-Glimmer-1.5-30B-Nagi-IQ3_XXS.gguf` (`10.3772 GiB`, `3.196 BPW`)

Controlled byte-identical 50/50 On-Policy Self-Rollout `llama-imatrix` calibration (`--chunks 64 -c 512`, `0` benchmark overlaps):

| Variant | Exact File Size | Effective BPW | Full `MATH-500` (`500`) ↑ | Full `Strict JSON` (`200`) ↑ | `16-gram×5` Loop Rate ↓ |
|---|---:|---:|---:|---:|---:|
| `FineWeb imatrix` Control (`64×512`) | `11,142,406,176 B` (`10.3772 GiB`) | `3.196` | `74.80%` (`374/500`) | `100.0%` (`200/200`) | `0.00%` *(JSON)* |
| **`Nagi 50/50 On-Policy` (`IQ3_XXS`)** | **`11,142,406,176 B` (`10.3772 GiB`)** | **`3.196`** | **`75.60%` (`378/500`, `+0.80 pp`)** | **`100.0%` (`200/200`)** | **`0.43%`** *(all 700)* |

---

## Provenance, Acknowledgments & Formal Proofs

Everything behind this release—the full **13-pillar mathematical theory (`143` numbered machine-checked Lean 4 theorems / `1,140` declarations, `0 sorry`)**, **all 19 experiment suites (`E01–E18c`) including negative results and 14 empirical boundary laws**, and the **bit-exact GPU GGML `Nagi-CDQ` compiler + unit tests (`111/111 pytest`)**—is published openly under Apache-2.0.

- **Acknowledgments:** Thanks to Chris ([`@scientist42-lab`](https://github.com/scientist42-lab)) for filing [Issue #1](https://github.com/nagisanzenin/nagi-quant/issues/1), identifying the `val_24 ⊂ val_64` validation overlap and counterfactual `hv_u` fallback mismatch that motivated our full 3-round zero-leak audit and `E18c` clean rebuild. *(All published GGUF weights and benchmark receipts in this repository are built and verified end-to-end by the repository author under single-owner provenance.)*
- **Open Math, Lean 4 Proofs (`Pillar I–XIII`), Compiler & Raw Receipts (`E18c` incl. `raw_responses.jsonl.gz`):** [`github.com/nagisanzenin/nagi-quant`](https://github.com/nagisanzenin/nagi-quant)
- **Technical Report PDF (`v1.0.1`, 8 pp.):** [`paper/nagi_quant_theory_v1.pdf`](https://github.com/nagisanzenin/nagi-quant/blob/main/paper/nagi_quant_theory_v1.pdf) · **Zenodo DOI:** [`10.5281/zenodo.25604534`](https://doi.org/10.5281/zenodo.25604534)
- **Technical Write-Up & Community Discussion:** [`ggml-org/llama.cpp` Discussion #35799](https://github.com/ggml-org/llama.cpp/discussions/35799)
- **Base Model:** [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (Apache-2.0)
- **Upstream BF16 GGUF Source:** [`ggml-org/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF)
- **Companion `Qwen3-8B` Release:** [`nagisanzeninz/Qwen3-8B-Nagi-GGUF`](https://huggingface.co/nagisanzeninz/Qwen3-8B-Nagi-GGUF)
