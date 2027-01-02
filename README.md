<div align="center">

# Nagi Quant

**How much can we compress a language model before its decisions change?**

Nagi pairs Lean 4 proofs with experiments on six low-bit GGUF builds for stock llama.cpp.

[Math](#mathematics) · [Models](#choose-a-model) · [Quickstart](#quickstart) · [Results](#results) · [Papers](#papers) · [Verify](#verify)

</div>

## Mathematics

The [25 Lean modules](formal/) cover seven themes. Each number opens the corresponding proof source.

| Theme | Mathematical tools | Lean modules |
|:---|:---|:---|
| **Bit allocation** | Rate–distortion, discrete descent, KKT conditions | [01](formal/Pillar1_RateDistortion_LUT.lean) · [04](formal/Pillar4_SOTA_Breakthrough_T1_T4.lean) · [05](formal/Pillar5_Polyak_Discrete_Descent.lean) · [06](formal/Pillar6_NagiApex_QEP_KKT.lean) · [07](formal/Pillar7_ParetoSOTA_Dominance.lean) |
| **Calibration** | Shrinkage, prompt shifts, support gaps | [02](formal/Pillar2_Calibration_EBMoE.lean) · [08](formal/Pillar8_JinjaControlShift_Sprint.lean) · [09](formal/Pillar9_Nullspace_ForwardKL_Shrinkage.lean) · [10](formal/Pillar10_CalibrationSupport_DonorTradeoff.lean) |
| **Weight updates** | Coordinate descent, Schur complements, symmetries | [03](formal/Pillar3_PostRCO_Horizon_Gauge.lean) · [11](formal/Pillar11_InversionFree_CDQuant_DualOracle.lean) · [13](formal/Pillar13_SchurCDQ_DeployedOracle_ZeroLeak.lean) · [17](formal/Pillar17_GaugeEquivalence_HazardLock_ScaleRLVR_Power99.lean) · [19](formal/Pillar19_WreathMonomial_MarginHessian_EIVFreeQEP_MinimaxRD.lean) · [20](formal/Pillar20_TrueStockGGUFLimit_ResidualPerm_HessianRayCDQ_QATBarrier.lean) |
| **Prediction** | KL divergence, trajectory risk, proxy failures | [12](formal/Pillar12_MasterKL_Saturation_EIV.lean) · [14](formal/Pillar14_OODTail_Condorcet_PostNorm.lean) · [15](formal/Pillar15_ScaleBypass_ExposureBifurcation_Censoring.lean) · [16](formal/Pillar16_HorizonAntiProxy_AttnQRouting_SaturationLimit.lean) · [18](formal/Pillar18_PredictiveBridge_SurrogateIdentifiability.lean) |
| **VCQ** | Variance, bias absorption, block updates | [21](formal/Pillar21_SBDWR_VarianceDecomposition_BiasAbsorption_TailSafety.lean) · [22](formal/Pillar22_SBDWR_ShermanMorrison_BlockSchur_InPlace_Quant.lean) |
| **ACT** | Router null spaces, correlation transport | [23](formal/Pillar23_NagiMoE_RouterNullspace_RowCoupledCDQ.lean) · [24](formal/Pillar24_ImatrixAnchored_CorrelationTransport_KKTAllocation.lean) |
| **V4 Limits & Sim** | Five-channel floor, minimax waterbed, rank envelope, width-rate crossover | [25](formal/Pillar25_V4_Frontier_Sim_Limits.lean) |

[Unified theory](theory/00_UNIFIED_THEORY.md) · [333 axiom checks](formal/receipts/) · [Experiment registry](experiments/INDEX.md) · [38 empirical findings](#empirical-findings)

### When can lower mean KL hide higher risk?

A small rounding error can flip the next token when the two leading scores are close. A larger error can leave a clear winner unchanged. [Theorem 18a](formal/Pillar18_PredictiveBridge_SurrogateIdentifiability.lean#L816-L842) gives the exact condition for mean KL divergence and margin-weighted risk to rank two builds in opposite orders in a two-group model.

<details>
<summary>See the inequality and a worked example</summary>

Compare two builds on the same tokens. Let $m_s > m_c > 0$ be the score margins for safe and close decisions. Suppose a new build reduces total KL on safe decisions by $s > 0$ and increases it on close decisions by $c > 0$. Mean KL falls while risk weighted by inverse squared margin rises exactly when

$\displaystyle \left(\frac{m_c}{m_s}\right)^2 s < c < s$.

For $m_s = 2$, $m_c = 1$ and $s = 4$, the rankings disagree whenever $1 < c < 4$.

```text
              1                         4
   ───────────○━━━━━━━━━━━━━━━━━━━━━━━━━○───────────► c
    both fall     rankings disagree       both rise
```

At $c = 2$, total KL falls by $4 - 2 = 2$, while weighted risk rises by $2/1^2 - 4/2^2 = 1$.

The theorem compares two mathematical scores. [Task accuracy](#results) still requires measurement.

</details>

## Choose a model

### Muse-Glimmer 1.5 30B

Each build is a single GGUF file and runs without custom kernels. Choose **VCQ** for the smallest download or **Omega** for the closest match to the original BF16 model on WikiText-2.

| GGUF file | Size | Bits per weight | WikiText-2 PPL ↓ |
|:---|---:|---:|---:|
| [VCQ](https://huggingface.co/nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-GGUF/blob/main/Muse-Glimmer-1.5-30B-Nagi-VCQ-2p38bpw.gguf) | 7.72 GiB | 2.38 | 8.5054 |
| [v2 IQ2_XXS](https://huggingface.co/nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-GGUF/blob/main/Muse-Glimmer-1.5-30B-Nagi-v2-IQ2_XXS.gguf) | 10.03 GiB | 3.10 | 7.1419 |
| [v3 Omega](https://huggingface.co/nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-GGUF/blob/main/Muse-Glimmer-1.5-30B-Nagi-v3-Omega-NearLossless-4p50bpw.gguf) | 14.57 GiB | 4.49 | 6.7686 |

[Model card and hardware guide](https://huggingface.co/nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-GGUF) · [Compare all three builds](docs/figures/nagi_3tier_lineup.png)

### Qwen4 35B-A3B · Mixture of experts

Download **both files** in one tier folder. Each tier includes a 10.73 GiB embedding shard that can stay in CPU RAM. Across our complete **36/36 9-model benchmark matrix** (`BF16` + `ISTA-DASLab GSQ-RCO` + `Unsloth`, `0` dashes: `WT2`, `C4`, `16K` zero-truncation Google `IFEval`, and `EvalPlus n=3`), all three tiers rank **`#1, #2, #3` on Google `IFEval`**, preserve full `BF16` code & instruction parity, and sweep **4/4 suites** against both `Unsloth` and `ISTA IQ2_S` at 2-bit (`#1/9` `EvalPlus n=3` at `88.45%`) and `Unsloth` at 4-bit.

| Tier folder | Core | Both files | WT2 PPL ↓ | C4 PPL ↓ | IFEval Loose ↑ (0-trunc) | EvalPlus+ pass@3 ↑ (n=3) |
|:---|---:|---:|---:|---:|---:|---:|
| [ACT IQ2_XXS](https://huggingface.co/nagisanzeninz/Qwen4-35B-A3B-Nagi-GGUF/tree/main/Nagi-E27-IQ2_XXS) | 11.55 GiB | 22.28 GiB | **7.8577** | **11.2486** | **89.60%** (`#1/9`, `p=.0016` vs Unsloth) | **88.45%** (`#1/9`, `−28%` tok) |
| [ACT Q2_K_XL](https://huggingface.co/nagisanzeninz/Qwen4-35B-A3B-Nagi-GGUF/tree/main/Nagi-E27-Q2_K_XL) | 15.05 GiB | 25.78 GiB | **7.5509** | **10.9415** | **88.82%** (`#3/9`) | 86.99% (BF16 tie, `282` tok) |
| [ACT IQ4_XS (v2)](https://huggingface.co/nagisanzeninz/Qwen4-35B-A3B-Nagi-GGUF/tree/main/Nagi-E27-IQ4_XS) | 19.11 GiB | 29.84 GiB | **7.4748** | **10.8550** | **88.95%** (`#2/9`) | **87.25%** (`=BF16`, `+1.11 pp` vs Unsloth) |

[Model card and offload options](https://huggingface.co/nagisanzeninz/Qwen4-35B-A3B-Nagi-GGUF) · [Qwen3 8B companion](https://huggingface.co/nagisanzeninz/Qwen3-8B-Nagi-GGUF)

Sizes are rounded after summing the bytes for each build. Allow extra memory for the context window, KV cache and runtime buffers. Lower perplexity (PPL) is better within each model family.

## Quickstart

Install [llama.cpp](https://github.com/ggml-org/llama.cpp) and the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli). Run the following in a shell to start a local chat server with Muse-Glimmer VCQ.

```bash
MODEL=Muse-Glimmer-1.5-30B-Nagi-VCQ-2p38bpw.gguf
hf download nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-GGUF "$MODEL" --local-dir .

llama-server -m "$MODEL" -c 4096 -ngl 99 -fa on --jinja \
  --temp 0.6 --top-p 0.95 --top-k 40 --reasoning-effort low
```

Open [localhost:8080](http://localhost:8080) when the server is ready. Reduce `-ngl` to move more layers to CPU RAM if GPU memory is tight.

<details>
<summary>Run Qwen4 with the embedding shard in CPU RAM</summary>

Keep both shards in the same folder. Point the server at the first file and llama.cpp will load the second automatically.

```bash
TIER=Nagi-E27-IQ2_XXS
hf download nagisanzeninz/Qwen4-35B-A3B-Nagi-GGUF --include "${TIER}/*" --local-dir .

llama-server -m "${TIER}/Qwen4-35B-A3B-${TIER}-00001-of-00002.gguf" \
  -ot "per_layer_token_embd=CPU" -c 4096 -ngl 99 -fa on --jinja \
  --temp 0.6 --top-p 0.95 --top-k 20 \
  --chat-template-kwargs '{"reasoning_effort": "low"}'
```

For the other tiers, set `TIER` to `Nagi-E27-Q2_K_XL` or `Nagi-E27-IQ4_XS` before downloading.

</details>

## Results

### Muse-Glimmer at 14.6 GiB

Omega scored 6.7686 on WikiText-2, **0.89% above BF16** (6.7090). The paired benchmarks show where that improvement carried over and where it didn't.

| Metric | Nagi Omega | Unsloth UD-Q4_K_XL |
|:---|---:|---:|
| File size | 14.57 GiB | 14.61 GiB |
| WikiText-2 perplexity ↓ | **6.7686** | 6.8984 |
| LiveCodeBench ↑ | **88.56%** | 84.08% |
| IFEval strict prompt ↑ | **91.47%** | 90.72% |
| EvalPlus avg@3 ↑ | **84.47%** | 84.10% |
| EvalPlus pass@3 ↑ | 87.43% | **87.80%** |

LiveCodeBench used 201 paired problems, IFEval used 539 paired prompts and EvalPlus used 541 paired tasks with three samples each.

[Evaluation protocol](theory/06_NAGI_V3_OMEGA_EMPIRICAL_CLOSURE.md) · [Raw results](experiments/receipts/omega_v3/)

<details>
<summary>View the full Omega comparison across coding, language modeling and held-out tasks</summary>

![Paired results for Omega and Unsloth UD-Q4_K_XL, including accuracy, divergence from BF16 and throughput](docs/figures/omega45_paired.png)

</details>

### What changes at lower bitrates?

- **Muse-Glimmer v2** outscored Unsloth UD-IQ2_XXS on LiveCodeBench (77.54% vs 76.09%) and trailed on IFEval strict prompts (90.17% vs 91.12%). [Five-suite comparison](docs/figures/crown5_nagi_v2_benchmark.png)
- **Muse-Glimmer VCQ** reached 88.37% EvalPlus pass@3 against 87.13% for AtomicChat GSQ-RCO-7950M. The comparison covers the full compiler pipeline. [VCQ results](experiments/receipts/e25_nagi_vcq_2p38/)
- **Qwen4 ACT** sweeps **18/18 metrics** across all 3 tiers vs Unsloth (`WT2`, `C4`, and all 4 zero-truncation `16K`-audited Google `IFEval` metrics across `1,423` paired prompts — pooled strict `123–78` `p = 0.0018`, loose `108–70` `p = 0.0054`; flagship `IQ2_XXS` hits `4/4` `p < 0.008` with `+5.41 pp` loose `p = 0.0016`, `+5.20 pp` strict `p = 0.0041`, `−12.0%` tokens), holds full parity with `BF16` (`82.95%` strict / `87.02%` loose at `16K`, `0` truncations; `p = 0.11–0.39`) while `Unsloth IQ2_XXS` drops `−2.94 pp`, and beats `ISTA-DASLab GSQ-RCO` (`IQ2_S 7.9271 / 11.3744`, `IQ3_XXS 7.7690 / 11.1791`) at `8.96–10.46 GiB` smaller total footprint. [All three comparisons](experiments/receipts/e27_qwen4_3tier/) · [V4 campaign receipts](experiments/receipts/v4_campaign/) · [Full 9-model benchmark receipts](experiments/receipts/qwen4_reddit_bench/)
- **Nagi-Sim & V4 Canary (`src/nagi_sim/`):** Production Tier-0/Tier-1 zero-GPU pre-flight simulator (`22/22` pytest) plus Tier-2 6-layer Glimmer-30B V4 canary (`glimmer_v4_canary6_v1`) falsified GQA-16 group-shared `P18` (`0/6` layers, **Law #37**) and unweighted isotropic `IQ3_S` embeddings (`+4.57%` chat KL, **Law #38**), confirming `E25 Nagi-VCQ` (`7.72 GiB`) sits on the practical stock-GGUF `P_res=I` frontier while saving `~$12` in blind full-compile GPU spend.

> **Why we kept v2.** At 3.095 bits per weight, an experimental Omega build improved perplexity slightly but dropped from 85.41% to 83.61% on EvalPlus avg@3. We withheld that build. [Ablation results](docs/figures/omega45_3p095_ablation.png)

## Papers

Nagi uses calibration data to estimate where rounding weights will change model outputs most. The compiler allocates bits across layers and adjusts quantized weights before export. Inference uses the standard llama.cpp kernels.

| Method | What it does | Paper | Citation |
|:---|:---|:---|:---|
| [CDQ and Omega](theory/06_NAGI_V3_OMEGA_EMPIRICAL_CLOSURE.md) | Refine weights using an estimate of how sensitive the output distribution is to rounding. | [PDF](paper/nagi_quant_theory_v3.pdf) | [DOI](https://doi.org/10.5281/zenodo.25729028) |
| [VCQ](theory/07_NAGI_SBDWR_VARIANCE_DECOMPOSITION_AND_TAIL_SAFETY.md) | Isolate channels with unusually large activations to limit their effect on neighboring weights. | [PDF](paper/vcq_virtual_constant_paper.pdf) | [DOI](https://doi.org/10.5281/zenodo.25777247) |
| [ACT](theory/08_NAGI_MOE_QWEN4_ROUTER_NULLSPACE_AND_PLAN.md) | Combine activation importance and correlations to distribute a fixed bit budget across MoE layers. | [PDF](paper/nagi_act_moe_paper.pdf) | [DOI](https://doi.org/10.5281/zenodo.25834593) |

[Raw measurements](experiments/receipts/) · [Compiler source](src/)

### Empirical findings

- [Findings 1–38](theory/01_EMPIRICAL_SYNTHESIS.md), [Qwen4 Laws #35–#36](theory/08_NAGI_MOE_QWEN4_ROUTER_NULLSPACE_AND_PLAN.md), and [V4 Limits & `Nagi-Sim`](theory/09_V4_FRONTIER_NAGISIM_AND_TRUE_LIMITS.md)
- [Unified theory](theory/00_UNIFIED_THEORY.md) and [when proxy metrics fail](theory/04_PREDICTIVE_BRIDGE_AND_IDENTIFIABILITY.md)
- [Lean verification logs](formal/receipts/) and [source code](src/) (`src/nagi_quant/`, `src/nagi_sim/`)
- [Archived tables for earlier 24 proof modules, 36 findings and historical benchmarks](https://github.com/nagisanzenin/nagi-quant/blob/a6e4781c6aebcc77b19066a9ec758024f6900564/README.md)

## Verify

From the repository root, run the Python tests with [uv](https://docs.astral.sh/uv/).

```bash
PYTHONPATH=src uv run --with torch --with numpy --with gguf --with jsonschema --with pytest pytest -v tests/
```

With Lean 4.37.1 installed, recompile all 25 modules and refresh the logs for 333 axiom checks.

```bash
./formal/verify_all.sh
```

## Citation and support

[Duong Quan](https://orcid.org/0009-0008-1214-1528) · [INIT Labs](https://initlabs.si/) · [Apache-2.0](LICENSE)

Cite the paper for the method you use. Download BibTeX for [Nagi v3](https://nagisanzenin.github.io/research/nagi-quant/citation.bib), [VCQ](https://nagisanzenin.github.io/research/vcq/citation.bib) or [ACT](https://nagisanzenin.github.io/research/act/citation.bib).

Thanks to [Chris](https://github.com/scientist42-lab) for [reporting validation and inference mismatches](https://github.com/nagisanzenin/nagi-quant/issues/1) that led to the revised evaluation protocol.

Contributions help cover GPU time for experiments and model releases.

<details>
<summary>Funding addresses</summary>

**Bitcoin (BTC)**

```text
bc1qfzvtsvsrmgprqu0mh4stfsv6dszr0t9q8678q5
```

**Ethereum (ETH)**

```text
0x82d2FEb1B8C123961A021457007262022daa8d55
```

</details>

For compute sponsorships, hardware partnerships, or research collaborations, contact [duongquannn@gmail.com](mailto:duongquannn@gmail.com).
