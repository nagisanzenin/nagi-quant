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
| **`Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS.gguf`** | **`9.9983 GiB`** (`10,735,560,416 B`) | **`3.083`** | **12 GB GPU / 16 GB Unified** | **`87.25%` Full 3-Bench Avg (`+0.57 pp` vs Unsloth `UD-IQ2_XXS`) · `86.00%` MMLU-Pro STEM (`+2.50 pp`, `17.5%` faster) · `96.95%` HumanEval · `78.80%` Full MATH-500 · `100.0%` Strict JSON** |
| `Muse-Glimmer-1.5-30B-Nagi-IQ3_XXS.gguf` | `10.3772 GiB` (`11,142,406,176 B`) | `3.196` | 12 GB GPU / 16 GB Unified | `75.60%` MATH-500 (`+0.80 pp` vs FineWeb `IQ3_XXS`) · `100.0%` Strict JSON |

---

## Flagship Release: `Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS.gguf` (`9.9983 GiB < 10.00 GiB`)

### Key Design & Optimization Summary
Constructed from the upstream [`ggml-org/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF) `BF16` weights (`51.90 GiB`) while staying **`-4.79 MiB` strictly smaller** than `Unsloth UD-IQ2_XXS` (`10.0029 GiB` / `10,740,580,128 B`):

1. **Zero-FFN-Donor Attention K/V Floor (`56/56` Upgraded to `Q4_K`)**: All 56 sub-4-bit attention `K`/`V` projection matrices are upgraded to `Q4_K` (`0` K/V matrices left below 4-bit across all 52 layers) with **zero FFN downgrades** (`0` `IQ3_S → IQ3_XXS` donor trades), funded by upgrading 27 eligible `Q4_K` matrices to `IQ4_XS` (`27/27` oracle wins).
2. **Inversion-Free Coordinate-Descent + Error-Compensated Block Quantization**: Every linear layer is optimized over a high-rank, zero-contamination calibration corpus (`512 × 1,024 = 524,288` tokens combining FineWeb-Edu, clean STEM/code prose, and strict-greedy `temp=0.0` native `--jinja` Harmony BF16 self-rollouts) using inversion-free GGML superblock coordinate descent with an exact **Dual-Oracle Acceptance Guard** (`413 / 417` matrices strictly improve activation reconstruction error; LM-Head `output.weight` achieves **`-38.34%` MSE reduction**).
3. **Bit-Exact `llama.cpp` Runtime Verification**: Verified `3 / 3` exact Top-1 next-token matches between our PyTorch dequantizer and stock `llama-server` (`max |Δ log p| = 0.0106`).

### Full 1,064-Prompt Head-to-Head Downstream Benchmarks (`Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS.gguf` vs `Unsloth UD-IQ2_XXS`)
Evaluated identically on unmodified stock `llama-server` (`ghcr.io/ggml-org/llama.cpp:full-cuda`, `parallel=64`, greedy `temperature=0.0`, `top_k=1`, `--jinja --chat-template-kwargs '{"reasoning_effort":"low"}'`, `-fa on`):

| Benchmark | Protocol | `Unsloth UD-IQ2_XXS` (`10.0029 GiB`) | **`Nagi IQ2_XXS` (`9.9983 GiB`)** | Delta |
|---|---|---:|---:|---:|
| **Exact File Size** | Stock GGUF (`731` tensors) | `10,740,580,128 B` (`10.0029 GiB`) | **`10,735,560,416 B` (`9.9983 GiB`)** | **`-4.79 MiB`** *(fits `< 10.00 GiB`)* |
| **MMLU-Pro STEM (`200`)** ↑ | Greedy `temp=0.0`, `max_tok=1024` | `83.50%` (`167/200`) | **`86.00%`** (`172/200`) | **`+2.50 pp`** *(+5 items, McNemar 11–6)* |
| ↳ *MMLU-Pro Conciseness & Speed* | *mean tok / p90 / trunc / wall* | `390.9` / `965.1` / `18` / `628.6s` | **`378.3` / `926.5` / `15` / `534.8s`** | **`-12.6` tok, `-3` truncs, `17.5%` faster** |
| **HumanEval (`164`)** ↑ | Greedy `temp=0.0`, `max_tok=768` | `96.95%` (`159/164`) | **`96.95%`** (`159/164`) | **`0.00 pp`** *(exact ceiling tie, McNemar 2–2)* |
| **Full MATH-500 (`500`)** ↑ | Greedy `temp=0.0`, `max_tok=2048`, `ctx=3072` | **`79.60%`** (`398/500`) | `78.80%` (`394/500`) | `-0.80 pp` *(`-2.0` shorter mean tok: `403.7 vs 405.8`; `2×` fewer loops: `0.41% vs 0.82%`)* |
| **Full 3-Benchmark Average** ↑ | `MATH-500 + HumanEval + MMLU-Pro STEM` (`864`) | `86.68%` | **`87.25%`** | **`+0.57 pp`** *(at `-4.79 MiB` smaller size)* |
| **Strict JSON Schema (`200`)** ↑ | Raw strict + fenced JSONSchema | `100.0%` (`200/200`, `160.7s`) | **`100.0%`** (`200/200`, `134.3s`) | **`0.00 pp`** *(`19.6%` faster, 0 errors)* |
| **`16-gram × 5` Loop Rate** ↓ | MMLU+JSON (`400`) / MATH `rem244` | `0.000%` / `0.82%` | **`0.000%` / `0.41%`** | **`2×` lower MATH loop rate** |

### Held-Out 5-Channel BF16 Teacher KL Alignment (`val_64`, `65,536` Tokens)
Measured against the exact upstream `BF16` teacher on strictly held-out 64-sequence 4-domain evaluation (FineWeb-Edu + native `--jinja` Harmony Code, Math, Science, and `1,550` Harmony control tokens `<|start|>`, `<|channel|>`, `<|message|>`, `<|end|>`, `<|return|>`):

| Metric (`val_64`) | `Unsloth UD-IQ2_XXS` (`10.0029 GiB`) | **`Nagi IQ2_XXS` (`9.9983 GiB`)** | Relative Delta |
|---|---:|---:|---:|
| **Overall KL** ↓ | `0.094089` | **`0.081875`** | **`-12.98%`** |
| **Overall Top-1 Flip Rate** ↓ | `10.469%` | **`9.687%`** | **`-0.782 pp`** |
| **Harmony Math KL** ↓ | `0.074360` | **`0.044876`** | **`-39.65%`** |
| **Harmony Math Top-1 Flip** ↓ | `7.826%` | **`6.030%`** | **`-1.796 pp`** |
| **Harmony Code KL** ↓ | `0.100650` | **`0.079311`** | **`-21.20%`** |
| **Harmony Code Top-1 Flip** ↓ | `9.128%` | **`7.857%`** | **`-1.271 pp`** |
| **Harmony Science KL** ↓ | `0.131170` | **`0.119236`** | **`-9.10%`** |
| **Harmony Control-Token KL** (`1,550` tok) ↓ | `0.233336` | **`0.140165`** | **`-39.93%`** |
| FineWeb Plain-Text KL ↓ | **`0.082376`** | `0.091108` | `+10.60%` |

*`Nagi IQ2_XXS` wins **12 / 12** Harmony chat/reasoning metrics (KL, Top-2 margin, and Top-1 flip across Math, Code, Science, and Control tokens), with a documented plain-text FineWeb KL trade-off (`+10.60%`, `+0.269 pp` FineWeb flip).*

---

## Quick Start (`llama.cpp` / `llama-server`)

Fits comfortably on a single **12 GB GPU** (RTX 3060 12 GB, RTX 4070 / 4070 Ti 12 GB) or **16 GB Apple Silicon** unified memory with ample room for long-context KV cache (thanks to Glimmer's 2-KV-head GQA architecture).

```bash
# Serve flagship sub-10 GiB IQ2_XXS with native Harmony chat template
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

## Provenance, Open Theory & Formal Proofs

Everything behind this release—the full **11-pillar mathematical theory (`128` machine-checked Lean 4 theorems, `0 sorry`)**, **all 17 experiment logs & raw JSON receipts (`E01–E17`, including negative results and 12 empirical boundary laws)**, and the **bit-exact GPU GGML `Nagi-CDQ` compiler + unit tests (`61/61 pytest`)**—is published openly under Apache-2.0:

- **Technical Report PDF (`v1.0.0`, 8 pp.):** [`paper/nagi_quant_theory_v1.pdf`](https://github.com/nagisanzenin/nagi-quant-theory/blob/main/paper/nagi_quant_theory_v1.pdf) · **Zenodo DOI:** [`10.5281/zenodo.25604535`](https://doi.org/10.5281/zenodo.25604535) (also mirrored at [`assets/nagi_quant_theory_v1.pdf`](assets/nagi_quant_theory_v1.pdf))
- **Open Math, Lean 4 Proofs, Compiler & Raw Receipts:** [`github.com/nagisanzenin/nagi-quant-theory`](https://github.com/nagisanzenin/nagi-quant-theory)
- **Technical Write-Up & Community Discussion:** [`ggml-org/llama.cpp` Discussion #35799](https://github.com/ggml-org/llama.cpp/discussions/35799)
- **Base Model:** [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (Apache-2.0)
- **Upstream BF16 GGUF Source:** [`ggml-org/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF)
- **Prior SHq-OPKL Study & Formal Proofs:** [`github.com/nagisanzenin/shq-opkl`](https://github.com/nagisanzenin/shq-opkl) · [DOI: 10.5281/zenodo.25540637](https://doi.org/10.5281/zenodo.25540637) · [`llama.cpp` Discussion #35575](https://github.com/ggml-org/llama.cpp/discussions/35575)
- **Companion `Qwen3-8B` Release:** [`nagisanzeninz/Qwen3-8B-Nagi-GGUF`](https://huggingface.co/nagisanzeninz/Qwen3-8B-Nagi-GGUF)
