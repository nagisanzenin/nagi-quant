# Formal Verification Canon (`Lean 4.37.1`, `0 sorry`, `0` Custom Axioms)

Every `.lean` file in this directory is **100% self-contained in pure Lean 4 core** (zero Mathlib downloads, fast `<5s` compilation per file on arm64/x86_64) and includes:
1. Abstract algebraic proofs over an explicit `OrderedField` typeclass,
2. Exact rational `QField` instance proving **non-vacuity** (axioms are consistent and inhabited),
3. Concrete integer / rational numerical witnesses (`by decide`) matching our empirical system constants,
4. Explicit `#print axioms` audit lines for every major theorem.

## Modules

| File | Namespace | Theorems | Receipt |
|---|---|---:|---|
| [`Pillar1_RateDistortion_LUT.lean`](Pillar1_RateDistortion_LUT.lean) | `UniLUT3` | 30 | [`receipts/Pillar1_receipt.txt`](receipts/Pillar1_receipt.txt) |
| [`Pillar2_Calibration_EBMoE.lean`](Pillar2_Calibration_EBMoE.lean) | `EBMoEImatrix` | 16 | [`receipts/Pillar2_receipt.txt`](receipts/Pillar2_receipt.txt) |
| [`Pillar3_PostRCO_Horizon_Gauge.lean`](Pillar3_PostRCO_Horizon_Gauge.lean) | `PostRCOHybridSSM` | 15 | [`receipts/Pillar3_receipt.txt`](receipts/Pillar3_receipt.txt) |
| [`Pillar4_SOTA_Breakthrough_T1_T4.lean`](Pillar4_SOTA_Breakthrough_T1_T4.lean) | `SOTABreakthrough` | 11 | [`receipts/Pillar4_receipt.txt`](receipts/Pillar4_receipt.txt) |
| [`Pillar5_Polyak_Discrete_Descent.lean`](Pillar5_Polyak_Discrete_Descent.lean) | `PolyakDiscreteDescent` | 8 | [`receipts/Pillar5_receipt.txt`](receipts/Pillar5_receipt.txt) |
| [`Pillar6_NagiApex_QEP_KKT.lean`](Pillar6_NagiApex_QEP_KKT.lean) | `NagiApexTheory` | 9 | [`receipts/Pillar6_receipt.txt`](receipts/Pillar6_receipt.txt) |
| [`Pillar7_ParetoSOTA_Dominance.lean`](Pillar7_ParetoSOTA_Dominance.lean) | `ParetoSOTADominance` | 10 | [`receipts/Pillar7_receipt.txt`](receipts/Pillar7_receipt.txt) |
| [`Pillar8_JinjaControlShift_Sprint.lean`](Pillar8_JinjaControlShift_Sprint.lean) | `JinjaControlShiftSprint` | 8 | [`receipts/Pillar8_receipt.txt`](receipts/Pillar8_receipt.txt) |
| [`Pillar9_Nullspace_ForwardKL_Shrinkage.lean`](Pillar9_Nullspace_ForwardKL_Shrinkage.lean) | `NullspaceForwardKLShrinkage` | 7 | [`receipts/Pillar9_receipt.txt`](receipts/Pillar9_receipt.txt) |
| [`Pillar10_CalibrationSupport_DonorTradeoff.lean`](Pillar10_CalibrationSupport_DonorTradeoff.lean) | `CalibrationSupportDonorTradeoff` | 7 | [`receipts/Pillar10_receipt.txt`](receipts/Pillar10_receipt.txt) |
| [`Pillar11_InversionFree_CDQuant_DualOracle.lean`](Pillar11_InversionFree_CDQuant_DualOracle.lean) | `InversionFreeCDQuantDualOracle` | 7 | [`receipts/Pillar11_receipt.txt`](receipts/Pillar11_receipt.txt) |
| [`Pillar12_MasterKL_Saturation_EIV.lean`](Pillar12_MasterKL_Saturation_EIV.lean) | `MasterKLSaturationEIV` | 8 | [`receipts/Pillar12_receipt.txt`](receipts/Pillar12_receipt.txt) |
| [`Pillar13_SchurCDQ_DeployedOracle_ZeroLeak.lean`](Pillar13_SchurCDQ_DeployedOracle_ZeroLeak.lean) | `SchurCDQDeployedOracle` | 8 | [`receipts/Pillar13_receipt.txt`](receipts/Pillar13_receipt.txt) |
| [`Pillar14_OODTail_Condorcet_PostNorm.lean`](Pillar14_OODTail_Condorcet_PostNorm.lean) | `Pillar14` | 13 | [`receipts/Pillar14_receipt.txt`](receipts/Pillar14_receipt.txt) |
| [`Pillar15_ScaleBypass_ExposureBifurcation_Censoring.lean`](Pillar15_ScaleBypass_ExposureBifurcation_Censoring.lean) | `Pillar15` | 15 | [`receipts/Pillar15_receipt.txt`](receipts/Pillar15_receipt.txt) |
| [`Pillar16_HorizonAntiProxy_AttnQRouting_SaturationLimit.lean`](Pillar16_HorizonAntiProxy_AttnQRouting_SaturationLimit.lean) | `Pillar16` | 15 | [`receipts/Pillar16_receipt.txt`](receipts/Pillar16_receipt.txt) |
| **Total (16/16 Pillars)** | **Pure Lean 4.37.1 core** | **187** | **1,225 total `theorem` decls (1,666 total decls); `0 sorry`, `0` custom axioms** |

## Pillar XVI Highlights (`E20`–`E21` Boundary Laws #19–#22 & Finite-`n` Saturation Certificate)

- **`theorem16a_truncated_horizon_premature_exit_cliff` & `theorem16a_oversharpening_exit_pressure`** (Boundary Law #19): Two-segment accuracy & continuation-margin cliff under truncated horizon `L_tr < L_ev`, critical threshold `Delta*`, short-vs-long divergence, and pooled inversion iff.
- **`theorem16b_bounded_divergence_tail_saturation` & `theorem16b_stage2_stage3_kl_attribution`** (Boundary Law #20): Global `delta`-Lipschitz Huber bound yielding the **Bounded-Range Secant Decay Theorem** (`<= (lam*delta)*(M - D(x1))/(x2 - x1) <= (lam*delta)*(M - tau0)/(x2 - x1)`, strictly `< lam*delta` whenever `M - tau0 < x2 - x1`, and asymptotic vanishing `< eps` for large `x2 - x1`) for *any* bounded divergence `D <= M` (faithfully covering smooth sub-ceiling `4*JSD < 4 ln 2` as well as capped divergences), contrasted against constant restoring slope `lam*delta > 0` for Huber-FKL; plus exact Stage-2 + Stage-3 `ov_kl` attribution (`1984/2791 = 71.086% > 71%`).
- **`theorem16c_query_routing_horizon_tradeoff`** (Boundary Law #21): Budget-neutral `attn_q -> KV` reallocation trade-off, exact Pareto-inversion threshold `lambda* in (0, 1)`, constructive inversion window, and Stage-3 partial recovery persistence (`43/64 < 44/64 < 45/64 < 48/64` on OOD AIME Math).
- **`theorem16d_short_horizon_kl_antiproxy_under_saturation`** (Boundary Law #22): Weighted multi-horizon anti-proxy bifurcation under full-precision headroom saturation, certified on exact `MMLU-STEM-200 avg@3` (`78%` non-Eng/CS `48/468 -> 43/468` + `22%` Eng+CS `23/132 -> 29/132`, total `71/600 < 72/600`).
- **`theorem16e_unbiased_bernoulli_variance_and_n3_exact` & `theorem16e_cantelli_saturation_win_ceiling`**: Exact unbiased finite-`n` Bernoulli variance (`n = 3` four-term expansion and `2/3` naive plug-in factor) plus the **sharp distribution-free (2-point minimax) second-moment Cantelli certificate** (`cantelliWorstCaseFailBound = sigma^2/(sigma^2 + Delta^2)`, `cantelliMaxCertifiableWinProb = Delta^2/(sigma^2 + Delta^2)`): proves no distribution-free second-moment certificate can certify `P(win) > Delta^2/(sigma^2 + Delta^2)` (nor `100.0%`), while light-tailed distributions (Gaussian/Binomial) can have smaller tail failure probability.

## Re-Verify Everything

```bash
LEAN_BIN=lean ./formal/verify_all.sh
```
