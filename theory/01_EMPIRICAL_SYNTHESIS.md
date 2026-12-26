# Complete Empirical Synthesis — Wins, Negative Results & 22 Boundary Laws (`1.5B → 30B`)

All measurements below come from verified, contamination-audited benchmarks and exact byte-for-byte size verification on unmodified stock `llama-server`. Raw JSON receipts are archived in [`experiments/receipts/`](../experiments/receipts/) and the companion `nagi-quant-lab/receipts/` archive.

> **Provenance & Evaluation Era Note (Credit: Chris `@scientist42-lab`, GitHub Issue #1):** Following [GitHub Issue #1](https://github.com/nagisanzenin/nagi-quant/issues/1) (reported by Chris, `@scientist42-lab`), which flagged `E17` validation/inference mismatch defects (including `val_24 ⊂ val_64` overlap, counterfactual `hv_u` fallback, `general.file_type = 32`, and the `gguf_rotate.py` / inference mismatch audit), we upgraded our entire evaluation stack from **Legacy Greedy (`temp=0.0`, `1,064` prompts)** to **Gold-Standard Paired `n = 3` (`temp=0.6`, `top_p=0.95`, `top_k=40`, uniform `max_tokens=8192`, `ctx_size=10240`, `2,792` generations, canonical+symbolic `v2` grader, 100% boilerplate-aware zero-leak against `14,215` eval items)**. Both eras are reported transparently below without mixing metrics.

---

## 1. Gold-Standard Paired `n = 3` Campaign (`Muse-Glimmer-1.5-30B`, `< 10.0000 GiB`, `E18c → E21`)

Evaluated identically on unmodified stock `llama-server` (`-ngl 99 -fa on --jinja`, `reasoning_effort=low`, `temp=0.6`, `top_p=0.95`, `top_k=40`, `max_tokens=8192`, `ctx_size=10240`, `v2` grader):

### 1.1 Master Gold `n = 3` Leaderboard (`2,792` Generations + Zero-Leak `val_128` `131,072` Tokens)

| Model (`Muse-Glimmer-1.5-30B`) | Exact Bytes (`GiB` / BPW at `27.855B`) | Coverage | `MATH-500` (`500×3`) `avg@3 / maj@3 / p@1` | `MMLU-Pro STEM` (`200×3`) `avg@3 / maj@3 / p@1` | `HumanEval` (`164×3`) `avg@3 / maj@3 / p@1` | **3-Bench Macro `avg@3` (Pure `maj@3` / `p@1`)** | `JSON-200` | Loops (`3-ch`) | Total Tokens | `val_128` Comp KL (`Δ` vs U) | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`BF16` Reference** | `55,725,521,120` (`51.8984`) | `200` MMLU (`n=1`) | `~99.2%` *(ceiling est.)* | `87.50%` (`175/200`; Eng `86.67%`) | `~99.6–100%` | **`~96.07%` *(ceiling est.)*** | — | `0` | `80,969` *(404.9/q, MMLU n=1)* | `0.00000` | Upper Bound |
| **`Unsloth UD-IQ2_XXS`** | `10,740,580,128` (`10.0029`, `3.085 bpw`, *over*) | `2,792/2,792` | **`97.47%`** / `98.40%` / `98.20%` | **`88.17%`** / `88.50%` / `87.00%` *(Eng `80.0%`)* | **`99.59%`** / `100.00%` / `99.39%` | **`95.08%`** (`95.63%` / `94.86%`) | `100.0%` | **`0/2,792` (`0.000%`)** | `1,064,291` (`2,127.5s`) | `0.15022` (`0.0%`) | Baseline |
| **`Nagi E18c`** *(Schur-CDQ, 0 OPKL)* | `10,737,264,352` (`9.9999`, `3.084 bpw`) | `2,792/2,792` | `96.53%` / `98.20%` / `96.80%` | `87.33%` / `87.00%` / `86.50%` | `98.98%` / `99.39%` / `99.39%` | `94.28%` (`94.86%` / `94.23%`) | `100.0%` | `6/2,792` (`0.215%`) | `1,051,399` (`-1.2%`) | *(val_64: `0.08060`)* | Zero-Leak CDQ |
| **`Nagi E19`** *(Plan `S1a` + 92st OPKL)* | `10,735,628,064` (`9.9983`, `3.083 bpw`) | `2,754/2,792` *(censored)* | `97.38%` / `98.78%` / `97.98%` *(paired)* | `90.62%` / `91.44%` / `91.71%` *(paired)* | `98.58%` / `98.78%` / `98.17%` *(`3` loops)* | *`95.53%` paired (Law #18 bias; pure `maj@3` `96.33%*` / `p@1` `95.95%`)* | `100.0%` | `3/2,754` (`0.109%`, *+4–7 censored*) | *(incomplete)* | **`0.11318` (`-24.7%`)** | Superseded (Laws #15–#18) |
| **`Nagi E20`** *(Plan `A1` + 120st OPKL + `172` T2b flips)* | **`10,737,172,256` (`9.9998`, `3.084 bpw`)** | **`2,792/2,792`** | `96.73%` / `98.00%` / `95.80%` | `88.00%` / **`90.50%` (`+2.00 pp`)** / **`89.00%` (`+2.00 pp`)** *(Eng `77.8%`)* | `99.19%` / `100.00%` / `99.39%` *(`0/492` loops!)* | **`94.64%`** *(`-0.44 pp`, `perm p = 0.216`, `z p = 0.213`; pure `maj@3` **`96.17%` [`+0.53 pp`]** / `p@1` `94.73%`)* | **`100.0%`** | **`1/2,792` (`0.036%`)** | **`974,496` (`-8.4%`, `2,050.9s`)** | **`0.12250` (`-18.5%`, 12/12)** | **SHIPPED ARTIFACT (CLEANEST)** |
| **`Nagi E21-C2`** *(Plan `S2-18SWA` + 96st OPKL)* | `10,736,985,888` (`9.9996`, `3.084 bpw`) | `2,790/2,792` *(`2` `he_145` missing)* | `96.33%` (`1,445/1,500`) | `88.00%` (`528/600`; **4/4 non-Eng win**, Eng `75.6%`) | `98.98%–99.39%` (`487/490`, *2 runaways*) | `94.44%–94.57%` | `100.0%` | `3/2,792` | *(2,790 rows)* | **`0.11564` (`-23.0%`, 12/12)** | **WITHHELD (Laws #21–#22)** |

> **Radical Honesty Statement:** `E20` (`9.9998 GiB`, `3.084 bpw` vs `Unsloth` `3.085 bpw` at `27.855B` params) is our cleanest, highest-usability `< 10.0000 GiB` artifact (`1/2,792` loops, `0/492` HumanEval loops, `-18.5%` BF16 KL across `12/12` channels, `-8.4%` fewer tokens, `+2.00 pp` `MMLU-Pro STEM` `pass@1` & `maj@3`, pure 3-Bench Macro `maj@3` **`96.17%` vs `95.63%` [`+0.53 pp`]**, `100.0%` JSON-200). We **explicitly do NOT claim to have beaten `Unsloth UD-IQ2_XXS` on 3-Bench Macro `avg@3`** (`94.64%` vs `95.08%`, `-0.44 pp`, `SE = 0.35 pp`, statistically tied `perm p = 0.216`, `Wald z p = 0.213`; per-benchmark deltas: MATH-500 `-0.73 pp` [`SE = 0.39 pp`, `perm p = 0.088`, `Wald z p = 0.062`], MMLU-Pro STEM `-0.17 pp` [`SE = 0.84 pp`, `perm p = 1.000`, `Wald z p = 0.842`], HumanEval `-0.41 pp` [`SE = 0.50 pp`, `perm p = 0.688`, `Wald z p = 0.415`]; receipt: [`experiments/receipts/e20_vs_unsloth_paired_audit.json`](../experiments/receipts/e20_vs_unsloth_paired_audit.json)).

### 1.2 Full `BF16` Reference & Saturation Ceiling Proof (`~96.07%` = Only `+0.99 pp` Above Unsloth)

| Benchmark / Slice | `BF16` Reference (`51.90 GiB`) | `Unsloth UD-IQ2_XXS` (`10.0029 GiB`) | `Nagi E20` (`9.9998 GiB`) | Implication for `< 10 GiB` Ceiling |
|---|---:|---:|---:|---|
| **`MMLU-Pro STEM-200` (Full)** | **`175/200 = 87.50%`** *(`n=1`, `mean=404.85 tok`, `p90=807.9`, `0` truncs)* | `88.17%` `avg@3` (`87.00%` `pass@1`) | `88.00%` `avg@3` (`89.00%` `pass@1`) | `n=1` BF16 SE `= 2.34 pp`; true BF16 MMLU mean `~89.0%–89.5%` |
| **`MMLU-Pro Engineering` (`idx 170..199`, `N=30`)** | **`26/30 = 86.67%`** | `80.00%` (`avg@3`; `24/30` `pass@1`) | `77.78%` (`avg@3`; `26/30` `pass@1/maj@3`) | **Only non-saturated slice** (`+6.7 pp` BF16 headroom over Unsloth; `58.9%` trajectories `> 1,024` tok!) |
| **`MMLU-Pro Non-Engineering` (`idx 0..169`, `N=170`)** | `149/170 = 87.65%` | `89.61%` (`avg@3`) | `89.80%` (`avg@3`) | Already at/above BF16 `n=1` noise band! |
| **`MATH-500` Universally `0/12` Items** | `idx ∈ {25, 154, 284, 422}` *(4 items failed `0/12` across `U + E18c + E20 + E21-C2`, incl. `2` `v2`-grader set/formatting artifacts!)* | `97.47%` (`1,462/1,500`) | `96.73%` (`1,451/1,500`) | Effective `v2` ceiling `496/500 = 99.2%` (only `~1.7 pp` total headroom) |
| **`HumanEval` (`164`)** | `~99.6%–100.0%` | `99.59%` (`490/492`, only `2` fails!) | `99.19%` (`488/492`, `0` loops) | Saturated (`±1.4` Poisson fails = `±0.28 pp`) |
| **Central 3-Bench Macro `avg@3` Ceiling** | **`~96.07%`** | **`95.08%`** | `94.64%` | **Total BF16-to-Unsloth gap is only `~+0.99 pp` (`Pillar XVI :: T16e`)!** |

### 1.3 Step 0 Pre-Flight Causal Canary (`Arm A / B / C` — Exposing `S1a` Late-NoPE & `Arm C` Censoring Mirage)

Evaluated across `32` targeted stress generations (`he_145 × 12`, `he_39 × 12`, `mmlu {66, 140, 151, 170} × 2`; `temp=0.6`, `top_p=0.95`, `top_k=40`, `max_tokens=2560`, `ctx_size=3584`, `parallel=32`):

| Canary Arm | Model Description | Completed / Expected | Observed Loops (`motif`) | Observed Truncs (`@2560`) | `he_145` (`n=12`) True Outcome | Mean / `p90` / Max Tok | Wall Time | Scientific Verdict |
|---|---|---:|---:|---:|---|---:|---:|---|
| **Arm A (`s1a`)** | `E19` Stage 2 `Plan S1a` ALONE (`4` late Global NoPE `attn_q` donors, `0` OPKL) | `32 / 32` | `1` (`he_145`) | `4` (`he_145`) | **`4/12 (33.3%)` runaways (`1` motif loop)** | `1,185.7 / 2,499.5 / 2,560` | `327.2s` | **Proves Law #17:** `S1a`'s 4 late-NoPE donors ALREADY trigger `he_145` instability before Stage 3! |
| **Arm B (`e19_final`)** | `E19` Final (`S1a` + 92st OPKL, `beta_code = 0.9610`) | `32 / 32` | `2` (`he_145`) | `6` (`he_145`) | **`6/12 (50.0%)` runaways (`2` motif loops)** | `1,088.8 / 2,560.0 / 2,560` | `185.2s` | Confirms `beta_code` crash (`Law #15`) compounds `S1a` NoPE instability (`4/12 → 6/12`). |
| **Arm C (`e19_final_norm1015`)** | `E19` Final with `output_norm × 1.015` isotropic patch (`248.40 → 252.12`) | **`28 / 32`** *(`4` censored at `176.04s`!)* | *`0` logged* (**illusory!**) | *`0` logged* (**illusory!**) | **`4/12 (33.3%)` `>2,504`-tok censored runaways; only `5/12 (41.7%)` pass!** | `876.9 / 1,510.9 / 2,504` | `176.0s` | **Proves Law #18:** Deadline cutoff censored the `4` worst `he_145` slots; isotropic `output_norm` scaling CANNOT cure `S1a` NoPE corruption! |

### 1.4 `E20` Full `2,792/2,792` Certification, `MATH-500` Length-Stratified Cliff & Stage-2/3 KL Decomposition (`Laws #19 & #20`)

**`E20` Technical Highlights (`Plan A1`: `4` late SWA `attn_q` donors `L30,38,44,45`, `0` NoPE touched, `0` KV upgrades + `120`-step Tail-OPKL on `1,920` seqs [`1,536` `prep_v3` + `384` `T=0.6` OP] + `172` accepted Polyak `T2b` flips):**
- **Validated `Pillar XV` (`T15a–T15c`) 100%:** Locked ALL `5/5` domain `beta_top10` values into `[0.989, 1.008]` (`FW 0.9993`, `STEM 1.0079`, `Math 0.9919`, `Code 0.9914`, `Sci 0.9891`), passed **`8/8` Kill Gates**, `verify-logits 3/3` (`max_lp_diff = 0.0130`), **`132/132` Hard Smoke (`0` loops / `0` truncs)**, and achieved **`0/11` `he_145` loops/truncs** (`0/492` HumanEval loops, max `1,796` tok vs Unsloth `2,165`!).
- **Exposed Boundary Law #19 (`MATH-500` Stratified by Unsloth Length, `1,486` paired / `1,500` full):**

| Unsloth `MATH-500` Length Stratum | `n` (paired / full) | `Unsloth UD-IQ2_XXS` | `Nagi E19` | **`Nagi E20`** | `Nagi E21-C2` | Key Finding |
|---|---:|---:|---:|---:|---:|---|
| **`U_tok < 256`** | `682` | `99.6%` | `100.0%` | **`99.9%` (`+0.3 pp`)** | **`99.9%` (`+0.3 pp`)** | Short problems improve! |
| **`U_tok [256, 512)`** | `479` | `98.5%` | `97.5%` | `98.1%` | — | Statistically tied |
| **`U_tok [512, 1024)`** | `215` | `95.8%` | `94.4%` | `94.0%` | — | Slight erosion near `1,024` |
| **`U_tok [1024, 2048)`** | `99` / `106` | `86.9%` (`85.8%`) | **`88.9%`** | **`79.8%` (`80.2%`, `-7.1 pp` vs U / `-9.1 pp` vs E19!)** | — | **Law #19 Smoking Gun:** completion density plunged `0.99× → 0.54×` (`43 vs 80` on paired `1,486`; `1.00× → 0.60×`, `49 vs 82` on full `1,500`) across `1,024` tok! |
| **`U_tok [2048, ∞)`** | `18` | **`77.8%`** (`3,007 tok`) | `66.7%` (`2,106 tok`) | `72.2%` (`1,960 tok`) | **`55.6%` (`2,203 tok`, `-22.2 pp`!!)** | **Law #22 Smoking Gun:** `1024`-tok scale tuning collapses `[2048, 8192]` deep self-verification! |

  - Across `29` `Unsloth > E20` MATH losses (`28` non-loop + `1` loop): **`86.2%` (`25/29`)** were shorter than Unsloth (**`25/28 = 89.3%`** of non-loop losses; `tok_ratio = 0.712`, `rc_chars = 0.635`) with **`-37.5%` fewer self-verification markers** (`"wait/check/verify/actually"`).
- **Exposed Boundary Law #20 (`E20 − E19` Stage 2 vs Stage 3 `val_128` Decomposition):**
  - Dropping `S1a`'s `20` early K/V upgrades (`Plan A1`, `0` KV upgrades) accounted for **`71.1%`** of `E20`'s overall KL deficit (`+0.00198 / +0.00279`), **`166.2%`** of `harmony_math KL`, **`77.1%`** of `harmony_code KL`, and **`100.9%`** of `ctrl_clean_kl`.
  - Applying `Huber-Tail` solely to bounded **`4·JSD ≤ 4 ln 2 ≈ 2.77`** accounted for **`105.6%`** of `E20`'s `fw_max` gap (`8.43` vs `E19 7.16`; `ov_max 12.47` vs `E19 7.87`).
  - Starving `208` pre/post RMSNorms (`lr_norm = 1.5e-5`, `wd_prox = 50`, `±2%` clamp) + forcing `STEM beta = 1.0079` drove **`85.8%`** of `college_stem KL` gap and halved legacy `val_64` compression (`-19.4% → -11.6%`).

### 1.5 `E21-Ultimate` Complete Empirical Record (`S2-L23` vs `S2-18SWA`, Long-CoT `2048`, `C1` vs `C2`, Zero-Leak `192`-Gen OOD Suite & `E21-C2` Gold `n=3` — Proving Laws #21 & #22)

> **Reconciled Compute Spend:** **`$22.94 / $25.00` cap** (`13/13` jobs reconciled, `$2.06` unused).

1. **Zero-NoPE Stage 2 A/B (`enable_vo_gauge = True` on `L0..3`, `0` Global NoPE donors, `0` `attn_output` donors):**
   - **`S2-L23` (`Plan S2-ZeroNoPE+L23`):** `10,737,332,000 B` (`9.99992 GiB`), `12` late SWA `attn_q` donors (`L28..30, 32..34, 36..38, 44..46`), `20` KV `Q4_K` upgrades (`L0..5, 7, 11, 15, 23`), `cdq = 32/32`, **`vo_gauge = 4/4 ACCEPT`** (`L0..3`).
   - **`S2-18SWA` (`Plan S2-18SWA-AllNoPE+L3Q8`):** `10,736,985,888 B` (`9.99960 GiB`), `18` SWA `attn_q`-only donors (`+ L16..18, 24..26`), `28` KV `Q4_K` + `L3 K/V Q8_0` (`30` KV total; ALL `13/13` Global NoPE K/V `≥ Q4_K`), `cdq = 46/46`, **`vo_gauge = 4/4 ACCEPT`** (`L0..3`).
2. **Zero-Leak Long-CoT `2048` Prep (`e21_longcot_v3`):** `169` train (`82` Math, `57` Eng/Sci, `30` Code, `mean_valid_len = 1,781.1`, `73.9%` fill in `[1024, 2048)`) + `56` held-out `val_long_2048` (`28` Math, `21` Sci, `7` Code, `107,528` valid tokens, `50,184` in `[1024, 2048)` = `87.6%` tail fill), `0` leaks against `14,215` eval items + `val_128` + `val_64` + `prep_v3_train`.
3. **Stage 3 `C1` vs `C2` & Frozen Zero-Leak `192`-Gen OOD Gate (`suite.json`, `0` leaks, `192/192` completed, `max_tokens=4096`):**

| Model (`E21-Ultimate`) | Size (`GiB`) | `val_128 comp` (`Δ` vs U) | `fw_max` | `val_long_2048` (`ov / tail`) | OOD Math (`64`, AIME/Olympiad) | OOD Code (`64`, MBPP+) | OOD Loops / Truncs | Key Milestone / Law Proved |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`Unsloth UD-IQ2_XXS`** | `10.0029` *(over)* | `0.15022` (`0.0%`) | `8.634` | `0.09771 / 0.08133` | **`75.0%`** (`48/64`, `1,396 tok`) | `87.5%` (`56/64`, `586 tok`) | `1 / 4` | Intact `Q4_K` `attn_q` reference |
| **`S2-L23`** *(Stage 2 only, `12` SWA `attn_q`)* | `9.9999` | `0.14365` (`-4.4%`) | `8.431` | `0.09709 / 0.08065` | `67.2%` (`43/64`, `1,454 tok`, **`-7.8 pp`!**) | `90.6%` (`58/64`) | `2 / 8` | **Law #21:** `-7.8 pp` OOD Math BEFORE Stage 3! |
| **`S2-18SWA`** *(Stage 2 only, `18` SWA `attn_q`)* | `9.9996` | `0.14305` (`-4.8%`) | `7.946` | `0.09700 / 0.08080` | `68.8%` (`44/64`, `1,343 tok`, **`-6.2 pp`!**) | **`92.2%`** (`59/64`, `+4.7 pp`) | `2 / 3` | **Law #21:** Short-code gain vs long-math drop! |
| **`E21-C1`** *(`S2-18SWA` + `2048` + `160` Code OP, `best_step=40`, **`303` `T2b-HiSNR` flips**)* | `9.9996` | `0.12107` (`-19.4%`) | `7.997` | **`0.08772 / 0.07808`** | `62.5%` (`40/64`, `1,444 tok`) | `89.1%` (`57/64`) | `3 / 9` | `303` accepted discrete `ls` flips; best `val_long_2048` KL, yet `169` seqs too small to fix Stage 2! |
| **`E21-C2`** *(`S2-18SWA` + Pure `1024` + `160` Code OP, `step=96`, `max_lp=0.0091`)* | `9.9996` | **`0.11564` (`-23.0%`)** | **`7.744`** | `0.08895 / 0.08051` | `70.3%` (`45/64`, `1,440 tok`) | `87.5%` (`56/64`, `482 tok`) | **`1 / 7`** (`0` math/probe loops) | Best `J_OOD` (`0.643`); promoted to Gold `n=3` |

4. **`E21-C2` Gold `n = 3` (`2,790/2,792` flushed cleanly on SIGTERM — missing ONLY `he_145 s0, s2` runaways) — Subject-by-Subject Proof of Law #22:**

| `MMLU-Pro STEM` Subject Slice | `Unsloth UD-IQ2_XXS` (`avg@3`) | **`Nagi E21-C2` (`avg@3`)** | Delta (`E21-C2 − U`) | Horizon Character |
|---|---:|---:|---:|---|
| **Biology** | `92.0%` | **`93.3%`** | **`+1.3 pp` (WIN)** | Short/medium (`< 1,024` tok) |
| **Chemistry** | `88.9%` | **`90.6%`** | **`+1.7 pp` (WIN)** | Short/medium (`< 1,024` tok) |
| **Mathematics** | `90.8%` | **`91.5%`** | **`+0.7 pp` (WIN)** | Short/medium (`< 1,024` tok) |
| **Physics** | `88.1%` | **`88.9%`** | **`+0.8 pp` (WIN)** | Short/medium (`< 1,024` tok) |
| **All 4 Non-Long-Tail STEM Subjects (`156/200` = `78%`; remaining `14/200` = CS)** | `89.7%` | **`90.8%`** | **`+1.1 pp` (`4/4` SWEEP!)** | Matches `seq_len = 1024` calibration |
| **Engineering (`N=30`, `58.9%` trajectories `> 1,024` tok)** | **`80.0%`** | `75.6%` | **`-4.4 pp` (LOSS)** | **Law #22:** Long-tail reasoning erosion |
| **`MATH-500 [2048, ∞)` (`n=18`)** | **`77.8%`** (`3,007 tok`) | `55.6%` (`2,203 tok`) | **`-22.2 pp` (LOSS)** | **`70.8%` (`17/24`)** of `E21-C2` MATH losses shorter than Unsloth! |

---

## 2. Historical Cross-Scale & Legacy Greedy (`temp = 0.0`) Leaderboards (`1.5B → 30B`)

### A. 30B Flagship Dense — `Muse-Glimmer-1.5-30B` Legacy Greedy Era (`E06–E18c`, `1,064` Greedy Prompts Each)

Evaluated on unmodified stock `llama-server` (`-ngl 999 -fa on --jinja`, `reasoning_effort=low`, `temp=0.0`, `top_k=1`, `top_p=1.0`):

| Arm (`Muse-Glimmer-1.5-30B`) | Exact Size | Format / Allocation Summary | Held-Out KL ↓ | `MATH-500` (500) | `HumanEval` (164 exec) | `MMLU-Pro STEM` (200) | **3-Bench Avg** | `Strict JSON` (200) | Loop % | Status |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| `ISTA-DASLab GSQ-RCO IQ2_XS` | `10.2346 GiB` | `BF16` embd (`2.69 GiB`); `47 IQ1 + 21 Q2_0 + 176 IQ2 + 69 Q2_K/IQ3/Q3_K` | `0.159015` | `73.80%` (369) | `92.07%` (151, 283s) | `80.00%` (160) | `81.96%` | `100.0%` | `0.00%` | Baseline |
| **`GSQ-RCO + Post-RCO OPKL` (Ours, 8.3m)** | **`10.2346 GiB` (0 B diff)** | **Identical (`1.53%` bytes patched in-place)** | **`0.114425` (`-28.04%`)** | **`75.60%` (`+1.80 pp`)** | **`95.73%` (`+3.66 pp`, 141s = 2.0×)** | `78.50%` (157) | **`83.28%` (`+1.32 pp`)** | `99.5%` | `0.00%` | **WIN (Live on HF)** |
| `Stock FW IQ3_XXS` | `10.38 GiB` | `FineWeb` 64×512 `llama-imatrix` | — | `74.80%` (374) | — | — | — | `100.0%` | `0.43%` | 3-bit Control |
| **`Nagi 50/50 OP IQ3_XXS` (Ours)** | `10.38 GiB` (0 B diff) | `50/50` On-Policy `llama-imatrix` | — | **`75.60%` (`+0.80 pp`)** | — | — | — | **`100.0%`** | `0.43%` | **WIN (Live on HF)** |
| `Unsloth UD-IQ2_XS` | `10.7179 GiB` | `Q3_K` embd (`0.55 GiB`); `144 Q4_K + 12 Q5_K + 177 IQ3 + 84 IQ2 + 0 IQ1` | `0.048345` | **`78.20%` (391)** | **`96.95%` (159)** | **`84.50%` (169)** | **`86.55%`** | `100.0%` | `0.00%` | `10.72 GiB` Ref |
| `Unsloth + Post-RCO v1` *(E11)* | `10.7179 GiB` | Super-scale + RMSNorm only (no T2/T4) | `0.042175` (`-12.76%`) | `76.80%` (`-1.40 pp`) | *(fail-fast)* | — | — | — | — | **Law #4** |
| `Unsloth + Polyak T234 v2` *(E12, 226K tok)* | `10.7179 GiB` | `q_int8` + Polyak T2b/c (`5,946` sub flips) + `M-OPKL` | `0.045758` (`-5.31%`) | *(fail-fast; Math+Sci flip `-0.036 pp`)* | — | — | — | — | — | **Law #5** |
| `Nagi-Apex v1` *(E13)* | `10.6462 GiB` | `Q3_K` embd + `IQ3_S` out; `417/417` LDLQ wins; EvoPress `blk.0..3` `IQ2_XXS` | `0.040078` (`FW 0.05494`) | `76.80%` (384) | `96.34%` (158) | `82.50%` (165) | `85.21%` | `100.0%` | `0.00%` | **Laws #6–#7** |
| `Nagi-Apex Pareto` *(E14)* | `10.7023 GiB` | `A_U + 77 Q8_0` K/V; `417/417` LDLQ wins; plain-text `10/10` Pareto | `0.037251` plain / `0.2043` Harmony | `76.60%` (383) | `96.95%` (159) | `83.00%` (166) | `85.52%` | — | — | **Laws #8–#9** |
| `E15 Harmony-Native Post-RCO` | `10.7179 GiB` | Native `--jinja` Harmony (`2.5×` ctrl) + `M-OPKL` (`80` flips) | `0.063333` Harmony (`16/16` sweep) | `77.20%` (`193/250`, `trunc=20`) | *(fail-fast)* | — | — | — | — | **Law #10** |
| `Unsloth UD-IQ2_XXS` *(legacy greedy)* | `10.0029 GiB` | `80 Q4_K + 73 IQ3_S + 160 IQ3_XXS + 88 IQ2_S + 16 IQ2_XXS` | `0.094089` Harmony | `79.60%` (398) | `96.95%` (159) | `83.50%` (167) | `86.68%` | `100.0%` | `0.00%` | `<10 GiB` Greedy Ref |
| `E16 Nagi-IQ2_XXS Stage 3` | `9.9964 GiB` | `104/104` K/V `→ Q8_0` + `14` FFN donors, `n_cal=160` | `0.085139` Harmony (`FW +8.79%`) | `MATH-64: 75.00%` (`trunc=4`) | *(fail-fast)* | — | — | — | — | **Law #11** |
| `E17 Nagi-CDQ IQ2_XXS` *(pre-Issue #1)* | `9.9983 GiB` | `56/56` K/V `→ Q4_K`, `0` FFN donors, `413/417` wins (`file_type=32` bug) | `0.081875` (`val_24 ⊂ val_64`) | `78.80%` (394) | `96.95%` (159) | `86.00%` (172) | `87.25%` | `100.0%` | `0.00%` | **Law #12 / Issue #1** |
| `E18b Nagi-CDQ v2` | `9.9983 GiB` | Bug #1 fix + `IQ4_XS` CDQ + `fw_tol=1.000` (`60/417` rejected) | `0.076368` (`-19.05%` vs `0.09434` E18b ref) | `78.80%` (394) | `96.95%` (159) | `82.00%` (164) | `85.92%` | `100.0%` | `0.19%` | **Law #13 (Withheld)** |
| **`E18c Nagi-CDQ v1.2` *(Zero-Leak Greedy)*** | **`9.9999 GiB`** | Block-Newton Schur-CDQ, deployed `hv_q` (`416/417` wins), `file_type=19` | **`0.080602` (`-14.56%` vs `0.09434` E18b ref, 0-leak)** | `78.40%` (392) | **`98.17%` (161, RECORD)** | **`84.50%`** (`v2: 84.0%`) | **`87.02%`** (`v2: 86.86%`) | **`100.0%`** | `0.00%` / `0.28%` | **Law #14 (Closes Issue #1)** |

#### Empirical Pinsker Generalization Scaling Law (`Muse-Glimmer-1.5-30B`, Greedy Era)

Fitting downstream 3-bench greedy accuracy against out-of-distribution `FineWeb` KL via $\mathrm{Acc}(\mathrm{KL}_{\mathrm{gen}}) = A - B\sqrt{\mathrm{KL}_{\mathrm{gen}}}$ across the four `1,064`-prompt greedy arms (`GSQ-RCO`, `v0.5.0`, `Nagi-Apex v1`, `Unsloth UD-IQ2_XS`):

| Benchmark (`Muse-Glimmer-1.5-30B`, Greedy) | Fitted Law $A - B\sqrt{\mathrm{KL}_{\mathrm{gen}}}$ | $R^2$ | RMSE |
|---|---:|---:|---:|
| **3-Bench Avg (`1,064` prompts)** | **`91.18% − 23.28 × √KL_gen`** | **`0.9593`** | **`0.36 pp`** |
| `MATH-500` (500) | `82.35% − 21.00 × √KL_gen` | `0.9265` | `0.44 pp` |
| `HumanEval` (164 exec) | `102.11% − 22.94 × √KL_gen` | `0.8010` | `0.85 pp` |
| `MMLU-Pro STEM` (200) | `89.12% − 25.99 × √KL_gen` | `0.6997` | `1.26 pp` |

### B. 8B Dense — `Qwen/Qwen3-8B` (Full `2,019` Greedy Prompts Each)

| Arm (`Qwen3-8B`, unmodified stock `llama.cpp`) | Size (`GiB`) | BPW | Held-Out KL ↓ | `GSM8K` | `MATH-500` | **Avg Math** | `Strict JSON` | Loops ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Stock llama.cpp FW IQ2_XXS` | `2.319` | `2.426` | `0.51959` | `66.57%` | `26.00%` | `46.28%` | `94.5%` | `10.20%` |
| **`Nagi-OPKL IQ2_XXS` (Ours, 5.0m H100)** | **`2.319`** | **`2.426`** | **`0.29862` (`-42.5%`)** | **`80.44%` (`+13.87 pp`)** | **`37.80%` (`+11.80 pp`)** | **`59.12%` (`+12.84 pp`)** | **`100.0%`** | **`1.83%` (`5.6×`↓)** |
| `ISTA-DASLab GSQ Q2_K` *(SOTA baseline)* | `3.056` | `3.199` | `0.11168` | `91.36%` | `49.80%` | `70.58%` | `100.0%` | `1.09%` |
| **`GSQ + Nagi-OPKL Q2_K` (Ours, 3.4m H100)** | **`3.056`** | **`3.199`** | **`0.10662` (`-4.5%`)** | `91.21%` | **`52.40%` (`+2.60 pp`)** | **`71.80%` (`+1.22 pp`)** | **`100.0%`** | **`0.89%`** |
| `Stock FW IQ3_XXS` → **`Nagi 50/50 OP IQ3_XXS`** | `2.993` | `3.285` | — | `86.43% → 89.54%` | `57.80% → 59.80%` | `72.12% → 74.67%` (**`+2.55 pp`**) | `100.0%` | `3.08%` |

### C. 1.7B Dense & 30B Sparse MoE (`128` Experts)

| Model | Regime | Control → Treatment | Result | Key Takeaway |
|---|---|---|---|---|
| `Qwen3-1.7B` (`IQ3_XXS` / `IQ3_XS`) | Dense `imatrix` | `FineWeb` → `Nagi 50/50 OP` | `+3.70 pp` / `+2.87 pp` Avg Math | Dense scales `4/4` from `1.7B → 30B` |
| `Qwen3-1.7B` (`3.125 bpw` SHq-OPKL) | End-to-end KL | `FineWeb` iso-control → `onpolicy_v2` | **`+6.56 pp`** reasoning, `100%` JSON | On-policy rollouts cure distribution shift |
| `Nemotron-Cascade-3-30B-A3B` (128-exp MoE) | Naive `50/50` `imatrix` | `FineWeb` → Naive `50/50` | `-0.95 pp` Avg, JSON `100% → 90%` | **Law #2:** `97%` silent `IQ4_NL` fallback + `368×` expert starvation |
| `Qwen3-30B-A3B-Instruct-2507` (128-exp MoE) | `EB-MoE` true `IQ3_XXS` | Diverse Base → `EB-MoE` shrinkage | `44.60% → 44.00%` (tie), **`100%` JSON** | `EB-MoE` completely cures starvation; local `imatrix` hits MoE router ceiling |

---

## 3. Twenty-Two Verified Empirical Boundary Laws (`#1–#22`, Never Repeat!)

Every failed or constrained branch was isolated to its exact mathematical mechanism and machine-checked in Lean 4:

1. **The `W2A16` Rotation Paradox (`Pillar III :: theorem6_rmsnorm_fold_blowup`, `E07`):** Exact FP64 `R1+R2` rotation made 2-bit `Qwen3-8B` **`3.32×–3.65×` worse** (`IQ2_XXS: 0.5196 → 1.7245`, `Q2_K: 0.1810 → 0.6607`) because folding FP32 `RMSNorm` gains into 2-bit weights destroys the FP32 outlier shield.
2. **Silent `IQ4_NL` Fallback on Non-256-Divisible MoEs (`E04`):** `llama-quantize IQ3_XXS` silently left `97.0%` of Nemotron (`d = 1856/2688`) at `4.5 bpw IQ4_NL`. Always audit tensor qtypes via GGUF header inspection.
3. **Uniform-Step STE Rounding Cliff (`Pillar III :: theorem5a`, `Pillar V :: theorem5b`):** `Lion` (`KL 1.73 → 6.28`) and `AdamW` on 4-bit integer sub-scales (`0.115 → 1.733`) trigger synchronized rounding cliffs. Use efficiency-ranked Polyak sweeps with held-out backtracking.
4. **30B Super-Scale Forward-KL Inversion (`Pillar IV :: theorem2a + 4b`, `E11`):** On sharp `Unsloth UD-IQ2_XS` (`KL = 0.0483`), super-scale-only Forward KL cut KL `-12.76%` yet dropped `MATH-500` `-1.40 pp` (`78.20% → 76.80%`).
5. **The `226K`-Token Post-Hoc SNR Wall (`Pillar V :: theorem5d`, `E12`):** At `KL = 0.048`, `226K`-token patching cut train KL `-30.0%` while held-out KL plateaued at `-5.31%` (`6/6` lattice backtracks); breaking the SNR wall required `~1.5M–2.0M` unique tokens (`18×` SNR in `E19/E20`).
6. **Silent `output.weight` Omission in `llama-imatrix` (`E13`, PR `#35810`):** Stock `llama-imatrix` skips `output.weight` (`416/417`) unless `--collect-output-weight` is passed, injecting `+0.018` spurious KL noise into EvoPress.
7. **Non-Pareto FineWeb Generalization Law (`Pillar VII :: theorem7a + 7c + 7d`, `E13`):** `Nagi-Apex v1` won `417/417` matrices and beat aggregate KL (`0.0401 vs 0.0410`), yet lost `-1.34 pp` live because `FineWeb` KL stayed `+13.7%` worse (`blk.0..3` `IQ2_XXS`).
8. **Plain-Text vs. Chat-Template Special-Token Covariate Shift (`Pillar VIII :: theorem8a–8d`, `E11/E13/E14/E15`):** Stripping Harmony control tokens (`tid >= 200000`) inflated reasoning runtime `+9%–22%` across `3/3` runs even after `10/10` plain-text Pareto sweeps.
9. **Zero-Hessian Harmony Nullspace `4.66×` Explosion (`Pillar IX :: theorem9a`, `E15`):** Computing second-order Hessians $H = X^\top X$ on plain text alone beat `FineWeb -13.3%` while exploding `3.87×–4.66×` KL / `7.33×` Margin on native Harmony `--jinja`; **cured 100%** in `E16/E17`.
10. **Forward-KL Logit-Scale Shrinkage (`Pillar IX :: theorem9b–9e`, `4/4` runs `E11, E13, E14, E15`):** Mass-covering Forward KL uniquely contracts global scale $\beta^* = v/(v+s) < 1$ under irreducible angular noise $s > 0$, compressing `<|end|>` margins and inflating `MATH` length (`trunc 20/250` in `E15` despite `16/16` Harmony Pareto sweep).
11. **Calibration Support Overfitting & Convex-Knee FFN Donor Raid (`Pillar X :: theorem10a–10e`, `E16`):** Even with **zero** Forward-KL, `n_cal=160` (`4.0` tok/channel vs `d_ff = 20,480`) + downgrading `14` mid-layer `ffn_gate/up` (`1.47B` params `IQ3_S → IQ3_XXS`) degraded `FineWeb +8.79%` and dropped `MATH-64` `-4.69 pp` (`trunc 1→4`).
12. **`E17` Errors-in-Variables (`EIV`) Attenuation Nuance (`Pillar XII :: theorem12a–12d`, `E17/E18a`):** Asymmetric L2 on noisy $x_q = x_{\mathrm{bf}} + \epsilon$ plus Bug #1 (`-α·λ·I`) cut LM-head MSE `-38.3%` and won median `FineWeb p50 -10.7%`, yet caused `+10.6%` mean FineWeb KL via top-1% tail spikes (`p99 +24.4%`, `max +62.7%`, `95.2%` from `blk.0..51`).
13. **30B Saturation Wall & Guard-Fragmentation Drift (`Pillar XII :: theorem12f`, `E18b`):** Slashing `val_64` KL to `0.07637` (`-19.05%`, beating `+737 MiB` larger `UD-IQ2_XS` on `4/4` Harmony channels) left `MATH-500` frozen (`78.80%`) while overly strict `fw_tol=1.000` rejected `60/417` matrices, fragmenting mid-layer attention and dropping `MMLU-Pro STEM` `-4.0 pp` (`86.0% → 82.0%`, `p90 +60 tok`).
14. **Counterfactual `hv_u` Regret & Boilerplate Over-Filtering (`Pillar XIII :: theorem13d`, `E18c`, closing GitHub Issue #1 — credit Chris `@scientist42-lab`):** Comparing `W_cand(hv_q)` against counterfactual `W_s2(hv_u)` caused `E18b`'s `60/417` false rejections; gating strictly on deployed `hv_q` lifted wins to `416/417` (`0` FFN rollbacks). Masking `df >= 4` 8-gram template boilerplate rescued `83` clean Harmony seqs while catching all `54` real leaks.
15. **RMSNorm Directional-Contraction Bypass, `185×` Flipped-Margin Collapse & Asymmetric Huber-Tail Shrinkage (`Pillar XV :: T15a–T15b`, `E19 → E20`):** Even with `output_norm ≡ 1.000000` and `output.weight` hard-frozen, upstream norms rotated hidden states into the unembedding nullspace (`T15a`), crashing `E19` `beta_top10` by `-0.0141` selectively on `Harmony Math` (`0.9536`) and `Code` (`0.9610`). Root causes: un-normalized flipped-token margin hinge (`dL/dβ = +0.3158` on Code = **`185×`** STEM's `+0.0017`) + asymmetric pure-FKL Huber-Tail (`T15b`). **100% cured in `E20`** (`5/5` domains locked to `0.989–1.008`, `172` Polyak `T2b` flips accepted).
16. **Teacher-Forced Single-Step KL vs. Autoregressive Attractor Bifurcation (`Pillar XV :: T15d`, `E19`):** Slashing `Harmony Code` `p99 -40.1%` and `max -44.1%` did NOT prevent `3` `8,192`-tok `HumanEval` loops (`he_145 s1/s2` `???` motif + `he_39 s2` monotonic `+2` odd-integer counting spiral missed by 16-gram detector). A $+0.06$ self-transition shift ($p = 0.85 \to 0.91$) multiplies 20-step trap probability by **`(0.91/0.85)^20 = 3.91×`** while perturbing single-step KL by `< 10⁻⁵` nats.
17. **Late-NoPE `Q4_K → IQ4_XS` `dmin` Stripping DC-Bias & Drift-Masked MSE (`Pillar XV :: T15c`, `E19 → E20`):** Stripping `dmin` into zero-free `IQ4_XS` (`KVALUES_IQ4NL`, mean `-5.875`) injected block DC bias into RoPE-free Global NoPE layers (`L31, 35, 39, 47`), causing `4/12` (`33.3%`) `he_145` runaways on `S1a` ALONE (Step 0 Canary Arm A). **100% cured in `E20`** by leaving all `13/13` Global NoPE layers untouched (`0/11` `he_145` loops, `0/492` HE loops!).
18. **Censored Straggler Survivorship Bias & `n=3` vs. `n=1` BF16 Mirage (`Pillar XV :: T15e`, `E19` & Canary `Arm C`):** Deadline-missing items are strictly the hardest/longest trajectories (`Unsloth` scored `16/24 = 66.7%` on `E19`'s 24 missing MMLU gens vs `89.06%` on `576`, inflating headlines by `+0.896 pp`; Canary `Arm C` censored `4/12` `he_145` slots past `2,504` tok, creating an illusory `"0 loops / 0 truncs"` headline while true pass rate was `5/12 = 41.7%`). Comparing `n=3` against `n=1` BF16 (`SE = 2.34 pp`) also creates spurious `+2–3 pp` mirages.
19. **Over-Sharpening & Truncated-Horizon (`seq_len = 1024`) Premature-Exit Cliff (`Pillar XVI :: T16a`, `E20`):** Pulling `beta_top10 → 1.000` (`STEM = 1.0079`) + `ctrl_weight = 2.5` + `n_predict = 1024` Math/Sci on-policy rollouts (`mean_valid_len = 630`) with `0.75` `SkewRKL` was safe for `HumanEval` (`p99 = 992 < 1024`, `0/492` loops!) but toxic for long math: `MATH [1024, 2048)` dropped **`-7.1 pp`** vs Unsloth (`-9.1 pp` vs `E19`), completion density fell `0.99× → 0.54×` (`43 vs 80` on paired `1,486`; `1.00× → 0.60×`, `49 vs 82` on full `1,500`) across `1,024` tok, and across `29` `Unsloth > E20` MATH losses (`28` non-loop + `1` loop), **`86.2%` (`25/29`)** were shorter than Unsloth (**`25/28 = 89.3%`** of non-loop losses) with **`-37.5%`** fewer self-verification markers.
20. **Bounded `4·JSD` Extreme-Tail Saturation & Stage-2 Early-K/V Lever Dominance (`Pillar XVI :: T16b`, `E20`):** Dropping `S1a`'s `20` early K/V upgrades (`Plan A1`) caused `71.1%` of `E20`'s overall KL deficit (`166.2%` Math, `100.9%` Ctrl), while putting `Huber-Tail` exclusively on saturating `4·JSD ≤ 4 ln 2 ≈ 2.77` caused `105.6%` of `E20`'s `fw_max` gap (`8.43` vs `7.16`).
21. **The `attn_q` Donor Horizon Trade-Off Law (`Pillar XVI :: T16c`, `E21-Ultimate`):** Even with **0 Global NoPE donors**, **0 `attn_output` donors**, `4/4` accepted `VO-gauge` on `L0..3`, and all `13/13` Global NoPE K/V `≥ Q4_K` (`L3 = Q8_0`), downgrading `12` (`S2-L23`) or `18` (`S2-18SWA`) SWA `attn_q` matrices `Q4_K → IQ4_XS` immediately cut Hard OOD AIME/Olympiad Math by **`-6.2` to `-7.8 pp` (`75.0% → 68.8% / 67.2%`) BEFORE Stage 3**, while boosting short OOD Code (`92.2%`), and revived `2/3` `he_145` runaways in `E21-C2`.
22. **The Short-Horizon (`seq_len = 1024`) Teacher-KL Anti-Proxy Law Under `< 10 GiB` BF16 Saturation (`Pillar XVI :: T16d–T16e`, `E21-Ultimate`):** When a `3.085 bpw` (`27.855B` params) baseline (`Unsloth UD-IQ2_XXS`, `95.08%`, `0/2,792` loops, intact `Q4_K` `attn_q`) already sits within **`~0.99 pp` of the BF16 ceiling (`~96.07%`)**, optimizing `506` continuous scales + `208` RMSNorms on `seq_len = 1024` teacher KL cuts `val_128` KL `-23.0%` and wins **`4/4` non-long-tail STEM subjects (`90.8% vs 89.7%`, `+1.1 pp`)** and short `MATH <256` (`99.9% vs 99.6%`), yet acts as an **anti-proxy for `[2048, 8192]` multi-step self-verification** (`MATH [2048, ∞)`: `55.6%` vs `77.8%` [`-22.2 pp`]; `MMLU Eng`: `75.6%` vs `80.0%` [`-4.4 pp`]).
