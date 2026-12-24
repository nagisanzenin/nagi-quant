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
| **Total (11 Pillars)** | **Pure Lean 4.37.1 core** | **128** | **All `0 sorry`, `0` custom axioms** |

## Re-Verify Everything

```bash
LEAN_BIN=lean ./formal/verify_all.sh
```
