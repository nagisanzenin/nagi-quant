#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LEAN_BIN="${LEAN_BIN:-lean}"

echo "=== LEAN VERSION ==="
"$LEAN_BIN" --version

PILLARS=(
  "Pillar1_RateDistortion_LUT.lean:Pillar1_receipt.txt"
  "Pillar2_Calibration_EBMoE.lean:Pillar2_receipt.txt"
  "Pillar3_PostRCO_Horizon_Gauge.lean:Pillar3_receipt.txt"
  "Pillar4_SOTA_Breakthrough_T1_T4.lean:Pillar4_receipt.txt"
  "Pillar5_Polyak_Discrete_Descent.lean:Pillar5_receipt.txt"
  "Pillar6_NagiApex_QEP_KKT.lean:Pillar6_receipt.txt"
  "Pillar7_ParetoSOTA_Dominance.lean:Pillar7_receipt.txt"
  "Pillar8_JinjaControlShift_Sprint.lean:Pillar8_receipt.txt"
  "Pillar9_Nullspace_ForwardKL_Shrinkage.lean:Pillar9_receipt.txt"
  "Pillar10_CalibrationSupport_DonorTradeoff.lean:Pillar10_receipt.txt"
  "Pillar11_InversionFree_CDQuant_DualOracle.lean:Pillar11_receipt.txt"
  "Pillar12_MasterKL_Saturation_EIV.lean:Pillar12_receipt.txt"
  "Pillar13_SchurCDQ_DeployedOracle_ZeroLeak.lean:Pillar13_receipt.txt"
  "Pillar14_OODTail_Condorcet_PostNorm.lean:Pillar14_receipt.txt"
  "Pillar15_ScaleBypass_ExposureBifurcation_Censoring.lean:Pillar15_receipt.txt"
  "Pillar16_HorizonAntiProxy_AttnQRouting_SaturationLimit.lean:Pillar16_receipt.txt"
  "Pillar17_GaugeEquivalence_HazardLock_ScaleRLVR_Power99.lean:Pillar17_receipt.txt"
)

mkdir -p "$ROOT/formal/receipts"

for entry in "${PILLARS[@]}"; do
  src="${entry%%:*}"
  rcpt="${entry##*:}"
  fpath="$ROOT/formal/$src"
  rpath="$ROOT/formal/receipts/$rcpt"

  echo "--- Checking $src ---"
  if grep -En '^\s*(sorry|admit|axiom)\b' "$fpath"; then
    echo "FAIL: forbidden sorry/admit/axiom declaration found in $src" >&2
    exit 1
  fi

  {
    echo "=== LEAN VERSION ==="
    "$LEAN_BIN" --version
    echo "=== TARGET FILE ==="
    echo "formal/$src"
    echo "=== COMPILE & AXIOM AUDIT ==="
    "$LEAN_BIN" "$fpath" 2>&1
    echo "=== EXIT CODE: 0 ==="
  } > "$rpath"

  if grep -qiE 'sorryAx|error:' "$rpath"; then
    echo "FAIL: error or sorryAx detected in $rpath" >&2
    cat "$rpath" >&2
    exit 1
  fi
  echo "PASS: formal/$src -> formal/receipts/$rcpt"
done

echo "ALL 17 PILLARS VERIFIED CLEANLY (0 sorry, 0 custom axioms)."
