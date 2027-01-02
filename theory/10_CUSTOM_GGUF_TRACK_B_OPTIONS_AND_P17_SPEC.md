# Track B Custom GGUF Options, Trade-Offs & `P17` (`IQ2_VCQ4`) Revisit Specification

**Date:** `2027-01-02` · **Status:** `PARKED / REVISIT LATER` (Stock-GGUF `P_res = I` remains the primary Hugging Face user-adoption track; activate Track B only when pursuing Paper #4 or an upstream `ggml-org/llama.cpp` RFC/PR).  
**Prerequisites & Context:** [`theory/09_V4_FRONTIER_NAGISIM_AND_TRUE_LIMITS.md`](09_V4_FRONTIER_NAGISIM_AND_TRUE_LIMITS.md), [`formal/Pillar25_V4_Frontier_Sim_Limits.lean`](../formal/Pillar25_V4_Frontier_Sim_Limits.lean) (`T25a`, `T25d`), and **Empirical Boundary Laws `#30`, `#36–#38`** ([`theory/01_EMPIRICAL_SYNTHESIS.md`](01_EMPIRICAL_SYNTHESIS.md)).

---

## 1. Why Revisit Custom GGUF? (The Stock-GGUF `P_res = I` Wall)

After closing both flagship architectures (`Muse-Glimmer-1.5-30B` at `7.72 / 10.03 / 14.57 GiB` and `Qwen4-35B-A3B` sweeping `3/3` at `11.55 / 15.05 / 19.11 GiB v2`), the V4 campaign established that **unmodified stock-GGUF `P_res = I` (`IQ2_XXS/XS/S`, `IQ3_*`, `IQ4_XS`, `Q4_K..Q8_0`) is practically saturated on both models**:
- **`T25a` Stock-GGUF Lattice Wall:** At `2.38 bpw` (`7.72 GiB` Glimmer), `50.5%` of total KL (`0.1610` of `0.3188` nats) is locked inside $D_{\mathrm{lat}}^\star(B) = D_{\mathrm{Zador\_Shannon}} + D_{\mathrm{GGML\_codec\_gap}}$ (scale metadata + 8D $E_8$ shell + finite superblock range).
- **`Law #30` Discrete Sink Re-Quantization Ceiling ($\delta_{S,\mathrm{req}}$):** In `E25`, `9/44` MSE-winning `attn_output` layers and `5/13` MSE-winning `ffn_down` layers (e.g. `L04 -7.47%`) were blocked strictly by `p99.9`/`L_max` tail spikes caused by re-quantizing the isolated virtual-constant sink sub-block back into 2-bit.
- **`Laws #37–#38` Falsifications (`glimmer_v4_canary6_v1`):** Stock-GGUF workarounds for $\delta_{S,\mathrm{req}}$ (`T25g P18` GQA-16 group-shared sink scaling) lost `0/6` real layers, and unweighted isotropic `IQ3_S` `token_embd` regressed `harmony_sci_chat +4.57%`.

Breaking past `WT2 PPL ~8.50 → ≤ 8.20` at `7.72 GiB` (`2.38 bpw`) therefore mathematically requires **crossing out of stock GGML formats (`Track B`)**.

---

## 2. Two Concrete Custom-GGUF Directions

| Dimension | **Option B1 (Recommended Minimal-PR Wedge): `P17` (`IQ2_VCQ4`)** | **Option B2 (Maximum Compression / Fork): `24D Leech` (`LLVQ`) or `256D Trellis` (`QTIP` / `IQ2_KT`) + Online RHT** |
|---|---|---|
| **Core Mechanism** | Hybrid 256-weight GGML superblock: `7/8` sub-blocks in standard 2-bit `E8` (`IQ2_XXS`/`IQ2_S`) + **`1/8` dedicated 4-bit (`IQ4_XS`/`Q4_0`) sink lane** (`0` online Hadamard/RHT; keeps `P_res = I`!). | Higher-dimensional lattice/trellis codebook + **online block-wise Randomized Hadamard Transform (RHT)** to Gaussianize `40.4%` heavy-tail $\kappa > 100$ SwiGLU activations. |
| **Bitrate Overhead** | `+0.0278 bpw` (`+92.4 MiB` on 30B, or `+0 B` via KKT reallocation). | Amortized over 256-weight blocks; pure shape gain `E8 → Leech24` is only `-8.25%` (`-0.37 dB`), `E8 → ∞D` is `-18.32%` (`-0.88 dB`); bulk `-3.5..-4.3 dB` comes from online RHT. |
| **Projected Glimmer `2.38 bpw` WT2 PPL** | **`~8.18 – 8.31`** (recovers **`94.52%`** of continuous FP32 `Q3a_Oracle` sink ceiling). | **`~7.45 – 7.70`** (with online RHT); `~8.11` without RHT. |
| **Runtime Speed (`tok/s`)** | Near-identical to stock `IQ2_XXS/S` (zero runtime rotation overhead; simple 1-of-8 sub-block branch/lane in vec_dot). | Online RHT adds activation-transform latency on prefill/decode; requires fused CUDA/Metal/AVX kernels. |
| **Upstream `llama.cpp` Merge Feasibility** | **Moderate-Low (hard but conceivable)** if multi-architecture `1.8–2.3 bpw` wins are large and kernel footprint is tiny (~`300–500` LOC/backend). | **Near-Zero for mainline** (already demonstrated by `ik_llama.cpp`'s `IQ2_KT` remaining a separate fork). |

---

## 3. Honest Pros & Cons Assessment

### Pros
1. **Only Mathematically Legal Path Past the Stock-GGUF Floor (`T25a`):** Eliminates $\delta_{S,\mathrm{req}}$ (`Law #30`) cleanly rather than fighting shared 2-bit superblock scales.
2. **High Academic & Open-Source Impact (Paper #4 + Upstream Standard):** An accepted mainline `ggml_type` backed by Lean 4 proofs (`Pillars XXI–XXII, XXV`) and multi-architecture benchmarks puts NAGI / INIT Labs natively inside Ollama, LM Studio, and `llama.cpp` worldwide.
3. **Defensible Technical Moat:** Unifies mathematical geometry (Virtual Constant + Block-Schur), compiler optimization, and low-level GGML/CUDA/Metal co-design.

### Cons (Critical Practical Risks)
1. **Near-Zero End-User Adoption Pre-Merge (`~1%–5%` vs Stock-GGUF):** `95%+` of local LLM users run Ollama, LM Studio, or stock `llama.cpp`. Any unrecognized `ggml_type` fails immediately with `unknown tensor type`. Even `ik_llama.cpp` (authored by the creator of `IQ2_XXS/S`) captures only a tiny fraction of HF downloads compared to stock-GGUF releases.
2. **Very High Upstream `ggml-org/llama.cpp` Merge Bar:** Every new `ggml_type` creates permanent maintenance across **6–7 hardware backends** (`CUDA`, `Metal`, `Vulkan`, `AVX2/AVX-512`, `ARM NEON/SME`, `HIP/ROCm`, `SYCL`). Maintainers routinely reject new formats unless multi-model gains are overwhelming without `tok/s` regressions.
3. **`3×–5×` Engineering & Maintenance Cost:** Requires writing and profiling bit-exact `CPU SIMD` + `CUDA MMQ/DP4A` + `Metal` vec_dot kernels plus conversion/dequant tests — not just Python weight compilation.
4. **Headroom Calibration Risk on `P17` Alone:** `~0.15–0.25` PPL on a single `30B` model (`8.50 → ~8.25`) is strong for a paper, **but may not be large enough on its own** to justify a new mainline `ggml_type` unless proven to deliver **`-5%..-10%` PPL** across multiple popular `1.5–2.2 bpw` models (Qwen3/4, Llama, Gemma).

---

## 4. Strategic Rule & 2-Stage Revisit Gate (Zero-Waste Protocol)

- **Hard Product Rule:** **NEVER ship a custom-fork GGUF as the primary consumer release.** Mainline HF user releases stay **100% Stock-GGUF** (`Nagi-Sim` + `Nagi-ACT` + `Nagi-VCQ` on Day-0 frontier models).
- **When Revisiting Custom GGUF (`P17` `IQ2_VCQ4`), Execute Strictly in 2 Gated Stages:**
  1. **Stage 1 — Pure-Python Bit-Exact Multi-Architecture Proof (`$0–$2` GPU, `0` lines of C++/CUDA/Metal):**
     - Simulate exact `IQ2_VCQ4` block packing (`7` `IQ2_XXS/S` body sub-blocks + `1` `IQ4_XS` sink sub-block, storing 3-bit sink-lane index per 256-weight superblock or fixed sub-block `0` via `(S_{128})^H` / FFN permutation) across **`3–4` popular architectures** (`Muse-Glimmer-1.5-30B`, `Qwen4-35B-A3B`, `Qwen3-8B`, `Llama/Gemma`) at **`1.6–2.3 bpw`**.
     - Measure exact full-model KL, WT2 PPL, and downstream `EvalPlus`/`IFEval` via fake-quantized PyTorch forward.
     - **Kill / Go Gate:** Proceed to Stage 2 **ONLY IF** `IQ2_VCQ4` achieves **`>= -5%` to `-10%` WT2 PPL** (or clear `>= +2–3 pp` downstream win) over equal-byte stock `IQ2_XXS/IQ2_S` on **`>= 3` distinct model families**.
  2. **Stage 2 — Upstream RFC First, Kernels Second (Paper #4 + `llama.cpp` PR):**
     - Open a technical **RFC Discussion** on `ggml-org/llama.cpp` with Stage-1 multi-architecture results, exact C struct layout (`sizeof(block_iq2_vcq4)` aligned to `32 B`), memory-bandwidth calculation, and Lean 4 formal guarantees **before** writing all backend kernels.
     - If maintainer feedback is positive (or for standalone Paper #4 artifact), implement minimal `CPU (NEON/AVX2)` + `CUDA` + `Metal` `vec_dot` kernels, verify exact parity (`< 1e-5` vs reference) and `>= 0.95×` `IQ2_S` `tok/s`, and submit PR + Paper #4.
