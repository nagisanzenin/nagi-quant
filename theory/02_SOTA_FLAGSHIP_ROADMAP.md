# Roadmap to Undisputed SOTA on Flagship 30B+ Models (`Muse-Glimmer-1.5-30B` & Beyond)

**Primary Objective:** Surpass the current 2-bit 30B SOTA (`Unsloth UD-IQ2_XS`, `10.7179 GiB`, `MATH-500: 78.20%`, `HumanEval: 96.95%`, `MMLU-Pro STEM: 84.50%`, **`3-Bench Avg: 86.55%`**) at **equal or smaller exact byte size (`<= 10.72 GiB`, ideally `10.23–10.65 GiB`)** on unmodified stock `llama.cpp`, with every algorithmic innovation proved in Lean 4 first and executed under indie Modal budget guardrails.

---

## Why Previous Attacks Hit a Wall — And Where the Real Headroom Lives

Our controlled experiments isolated **exactly** why `Unsloth UD-IQ2_XS` (`86.55%`) beats `GSQ-RCO IQ2_XS` (`81.96%`, `+ Post-RCO: 83.28%`), and why patching `Unsloth` in-place with `226K` tokens hit the Theorem 5d SNR wall:

| Dimension | `ISTA-DASLab GSQ-RCO` (`10.23 GiB`) | `Unsloth UD-IQ2_XS` (`10.72 GiB`) | **Untapped SOTA Headroom (`Nagi-SOTA v1`, Target `<= 10.65 GiB`)** |
|---|---|---|---|
| **Token Embedding (`1.345B`)** | `BF16` (`2.69 GiB` — wastes `26%` of file!) | `Q3_K` (`0.55 GiB`) | **`Q3_K` or `IQ3_S`** (`0.55 GiB`) — frees `+2.14 GiB` over GSQ-RCO (Theorem 1!) |
| **Transformer Bit Allocation** | `47 IQ1_S/M` (1-bit killers!) + `21 Q2_0` | Heuristic layer rules: `84 IQ2` (`6.31B`!) + `177 IQ3` + `156 Q4_K/Q5_K` | **Exact KKT Optimal Allocation Solver (Track A):** Measured per-tensor KL sensitivity $\chi_\ell = \Delta \text{KL}_\ell / \Delta B_\ell$ via 1 forward+backward Fisher/Hessian pass on `BF16.gguf`! |
| **Quantizer Quality per Tensor** | Global RCO (great codes, terrible bit-plan!) | Stock `llama-quantize` with heuristic `imatrix` (great bit-plan, **unoptimized greedy codes & diagonal imatrix — Theorem 4a!**) | **Combine BOTH:** Optimal KKT bit-plan (no 1-bit tensors, `Q3_K` embd) **+** On-Policy Multi-Domain `imatrix` **+** **Global Hessian-Weighted Code Refinement (RCO / Block-GPTQ)** **+** **Post-RCO `M-OPKL`!** |

**KEY INSIGHT:**
- `GSQ-RCO` had **superior optimization** (global RCO code refinement) on an **inferior structural bit-allocation** (`BF16` embd + 47 1-bit layers).
- `Unsloth UD-IQ2_XS` had a **superior heuristic bit-allocation** (`Q3_K` embd + 0 1-bit layers) using **basic stock `llama-quantize`** (diagonal `imatrix`, zero cross-layer scale/norm recalibration, heuristic layer rules rather than measured per-tensor KL-rate-distortion sensitivity!).
- **Nobody has yet combined a Theorem-1 KKT Optimal Bit-Allocation Plan + On-Policy Multi-Domain Calibration + Global Post-RCO `M-OPKL` on `Muse-Glimmer-1.5-30B` (or any 30B+ flagship)!**

---

## Three-Track Execution Plan (Lean-First, Fail-Fast, Indie Budget)

### Track A — Theorem-1 KKT Optimal Mixed-Precision Compiler + Post-RCO `M-OPKL` on `Muse-Glimmer-1.5-30B` *(Highest-EV Immediate SOTA Shot, Est. `~\$3.5–\$4.5`)*

1. **Step A0 — Formalize KKT Discrete Knapsack Allocation in Lean 4 (`Pillar6_KKT_Allocation.lean`, `\$0`):**
   - Prove exact optimality of the **Marginal Distortion-per-Byte Ratio** ($\rho_{\ell, q_1 \to q_2} = \frac{D_\ell(q_1) - D_\ell(q_2)}{B_\ell(q_2) - B_\ell(q_1)}$) convex-hull greedy allocator over discrete GGML formats (`IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, Q4_K, Q5_K`) subject to total file byte cap $B_{\max} = 10.65\text{ GiB}$ (strictly smaller than `Unsloth UD-IQ2_XS` `10.7179 GiB`!).
   - Prove why per-tensor **KL-weighted sensitivity** $\text{Tr}(F_\ell \Sigma_{\Delta W_\ell})$ strictly beats heuristic layer-index rules (e.g., Unsloth blindly assigns `IQ2_S` to `20 ffn_gate + 20 ffn_up + 24 attn_gate + 12 Q/K/V` regardless of actual per-layer Fisher sensitivity!).

2. **Step A1 — 1-Pass Exact Per-Tensor KL Sensitivity Profile on Cached `BF16.gguf` (`1× H200`, `~4 min`, `~\$0.40`):**
   - Load cached `/results/cache/glimmer_ggufs/Muse-Glimmer-1.5-30B-BF16.gguf` (`0s` download!).
   - Run **ONE** multi-domain forward+backward pass (`64 × 1024` tokens: FineWeb + Code + Math + Science) to measure exact per-tensor Fisher diagonal $F_\ell = \mathbb{E}[(\partial \mathcal{L}_{\text{M-OPKL}} / \partial W_\ell)^2]$ and exact quantization distortion $\Delta \text{KL}_\ell(q) = \frac{1}{2} \sum F_{\ell,ij} (W_{\ell,ij} - \hat{W}_{\ell,ij}^{(q)})^2$ for every candidate format $q \in \{\text{IQ2\_S}, \text{IQ3\_XXS}, \text{IQ3\_S}, \text{Q4\_K}, \text{Q5\_K}\}$ across all `417` linear tensors + `token_embd` (`Q3_K` vs `IQ3_S`)!
   - Solve the exact discrete KKT convex-hull knapsack for **`B_max = 10.65 GiB`** (smaller than `Unsloth`'s `10.72 GiB`!).
   - **Fail-Fast Gate A1 (`\$0.40`):** Verify that predicted total $\sum_\ell \Delta \text{KL}_\ell$ of our KKT plan is **`>= 25%` lower** than `Unsloth UD-IQ2_XS`'s exact format assignment under the same Fisher metric!

3. **Step A2 — Custom Stock `llama-quantize --tensor-type` Build + 50/50 On-Policy `imatrix` (`1× H200` / CPU, `~6 min`, `~\$0.40`):**
   - Generate a rich **`128×1024`** multi-domain On-Policy + FineWeb `imatrix` on `BF16.gguf` (note: Dense 30B won `+0.80 pp` MATH-500 from on-policy `imatrix` alone!).
   - Quantize `BF16.gguf` with stock `llama-quantize` passing our exact KKT `--tensor-type <name>=<qtype>` overrides (100% stock `llama.cpp` GGUF, zero C++ edits!).
   - **Fail-Fast Gate A2 (`\$0.80` cumulative):** Measure exact held-out 3-domain KL & Top-1 Argmax Flip Rate vs BF16 **BEFORE** any training!
     - Target to beat `Unsloth UD-IQ2_XS`: **`held-out KL < 0.042`** (vs Unsloth `0.0483`) and **`Top-1 Flip Rate < 7.5%`** (vs Unsloth `8.16%`) **straight out of quantization!**

4. **Step A3 — Fast Continuous + `M-OPKL` Post-RCO Calibration + Full `1,064`-Prompt Stock `llama-server` Benchmark (`~\$2.00`):**
   - Run 60 gentle steps of continuous FP16 super-scale + FP32 RMSNorm `M-OPKL` alignment (`~3.5 min`, `~\$0.35`, guaranteed zero divergence!).
   - Run full `1,064`-prompt stock `llama-server` eval (`MATH-500` + `HumanEval` + `MMLU-Pro STEM` + `Strict JSON`, `~16 min`, `~\$1.53`).
   - **Victory Condition:** Exact size **`<= 10.72 GiB`**, `3-Bench Avg > 86.55%` (target `87.5%+`), `MATH-500 >= 79.0%`, `Strict JSON >= 99.5%`, `0.0%` loops → **Undisputed #1 2-Bit 30B Flagship Crown!**

---

### Track B — Breaking the Calibration SNR Wall (Theorem 5d) for Large-Scale Post-Quantization Refinement
*Research track once Track A establishes the structural KKT baseline:*
1. **Streaming Zero-Cache On-Policy Distillation (`2M–8M` tokens instead of `226K`):** Instead of pre-caching 221 fixed sequences (where `27.85B` params memorize train KL `-30%` while val stalls at `-5%`), stream fresh teacher logits online or over `2,048` diverse multi-domain sequences (`2.1M` tokens = `10×` SNR boost by Theorem 5d, slashing noise variance $\sigma^2 / N$ by `10×`!).
2. **Block-Local Hessian-Aware Code Refinement (Sub-Block GPTQ / LDLQ on `IQ2_S` + `IQ3_S`):** Replace diagonal `imatrix` inside `llama-quantize` with off-diagonal Cholesky/LDLQ error feedback on the exact `84` `IQ2_S`/`IQ2_XXS` + `output.weight` bottleneck tensors (addressing Theorem 4a's `19×` off-diagonal blindness directly at quantization time — zero training-data overfitting!).

---

### Track C — Generalizing to Next-Gen 30B+ Flagships
Once Track A + Track B beat SOTA on `Muse-Glimmer-1.5-30B`:
1. **Dense Flagship Transfer:** `Gemma-4-31B` / `Qwen-32B` / next flagship dense models (zero MoE routing cliff, 4/4 proven dense scaling).
2. **Sparse MoE Breakthrough:** Combine `EB-MoE` (`Pillar II`) + **Router-Logit-Distilled Post-RCO** (explicitly preserving Top-$k$ router margins — `Pillar II :: theorem4b` — via end-to-end KL through router logits, solving the MoE local-`imatrix` ceiling!).
