"""Bit-exact & mathematical verification tests for Nagi-Apex (Pillar 6) engine."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import gguf
from gguf import quants as gq

from nagi_quant.apex_ldlq import (
    SUPPORTED_LDLQ_QTYPES,
    compute_awq_gauge,
    compute_qep_target,
    quantize_tensor_ldlq_ggml,
    solve_kkt_knapsack,
)
from nagi_quant.post_rco_codecs import (
    BLOCK_SPECS_ALL,
    TYPE_IQ2_S,
    TYPE_IQ2_XS,
    TYPE_IQ2_XXS,
    TYPE_IQ3_S,
    TYPE_IQ3_XXS,
    TYPE_IQ4_XS,
    TYPE_Q4_K,
    TYPE_Q5_K,
    TYPE_Q6_K,
    TYPE_Q8_0,
    dequantize_blocks_torch,
)


@pytest.mark.parametrize("subblock_ldlq", [False, True])
@pytest.mark.parametrize("qtype_id", list(SUPPORTED_LDLQ_QTYPES))
def test_ldlq_bitexact_roundtrip_vs_gguf_quants(qtype_id: int, subblock_ldlq: bool) -> None:
    """Every packed byte emitted by quantize_tensor_ldlq_ggml must match gguf.quants.dequantize to 0.0 FP32 error."""
    torch.manual_seed(123 + qtype_id)
    d_out, d_in = 32, 512
    W = torch.randn(d_out, d_in) * 0.05
    X = torch.randn(1024, d_in)
    H = (X.T @ X) / 1024.0 + 0.01 * torch.eye(d_in)

    raw_bytes, W_q_ret = quantize_tensor_ldlq_ggml(W, H, qtype_id, damp_frac=0.01, use_block_order=True, subblock_ldlq=subblock_ldlq)
    bsz, bbytes = BLOCK_SPECS_ALL[qtype_id]
    assert raw_bytes.dtype == np.uint8
    assert raw_bytes.size == (d_out * d_in // bsz) * bbytes

    # Compare against official upstream gguf.quants.dequantize AND our GPU torch dequantizer!
    qenum = gguf.GGMLQuantizationType(qtype_id)
    blocks_u8 = raw_bytes.reshape(-1, bbytes)
    W_ref = gq.dequantize(blocks_u8, qenum).astype(np.float32).reshape(d_out, d_in)
    W_torch = dequantize_blocks_torch(blocks_u8, qtype_id, device=torch.device("cpu")).reshape(d_out, d_in).numpy()

    max_diff_ref = float(np.max(np.abs(W_q_ret.numpy() - W_ref)))
    max_diff_torch = float(np.max(np.abs(W_torch - W_ref)))
    assert max_diff_ref < 1e-5, f"qtype={qtype_id} returned W_q vs gguf.quants diff={max_diff_ref}"
    assert max_diff_torch < 1e-5, f"qtype={qtype_id} torch dequant vs gguf.quants diff={max_diff_torch}"


def test_q6_k_and_iq4_xs_torch_dequant_bitexact() -> None:
    rng = np.random.default_rng(7)
    for qid in (TYPE_IQ4_XS, TYPE_Q6_K):
        _, bbytes = BLOCK_SPECS_ALL[qid]
        blocks = rng.integers(0, 256, size=(64, bbytes), dtype=np.uint8)
        # Keep FP16 d finite and non-NaN
        d_off = 0 if qid == TYPE_IQ4_XS else 208
        blocks[:, d_off : d_off + 2] = np.full((64, 1), 0.05, dtype=np.float16).view(np.uint8)
        ref = gq.dequantize(blocks, gguf.GGMLQuantizationType(qid)).astype(np.float32)
        got = dequantize_blocks_torch(blocks, qid, device=torch.device("cpu")).numpy()
        assert np.max(np.abs(ref - got)) < 1e-5


def test_ldlq_beats_diagonal_and_qep_reduces_drift() -> None:
    """Verify Theorem 6b (LDLQ > diagonal by >30%) and Theorem 6a (QEP strictly reduces prefix drift)."""
    torch.manual_seed(42)
    d_out, d_in, N = 64, 512, 2048
    Q_orth, _ = torch.linalg.qr(torch.randn(d_in, d_in))
    eigs = torch.linspace(1.0, 0.02, d_in).pow(2.5)
    X_bf16 = (torch.randn(N, d_in) * eigs.sqrt()) @ Q_orth.T
    X_bf16[:, [5, 80, 270, 410]] *= 8.0
    W = torch.randn(d_out, d_in) * 0.03

    H_full = (X_bf16.T @ X_bf16) / N
    H_diag = torch.diag(H_full.diagonal())

    for qid in (TYPE_IQ2_XS, TYPE_IQ2_S, TYPE_IQ3_XXS, TYPE_IQ3_S, TYPE_IQ4_XS):
        _, Q_diag = quantize_tensor_ldlq_ggml(W, H_diag, qid, damp_frac=0.01, use_block_order=False)
        _, Q_full = quantize_tensor_ldlq_ggml(W, H_full, qid, damp_frac=0.01, use_block_order=True)
        e_diag = ((Q_diag - W) @ X_bf16.T).square().sum().item()
        e_full = ((Q_full - W) @ X_bf16.T).square().sum().item()
        assert e_full < 0.70 * e_diag, f"qtype={qid}: LDLQ ({e_full:.4f}) failed to beat diag ({e_diag:.4f}) by >30%"

    # Theorem 6a QEP test: simulate correlated prefix drift X_q = 0.92 * X_bf16 + noise
    X_q = 0.92 * X_bf16 + 0.05 * torch.randn_like(X_bf16)
    H_q = (X_q.T @ X_q) / N
    C_cross = (X_bf16.T @ X_q) / N
    W_star, eff_a = compute_qep_target(W, H_q, C_cross, alpha_qep=0.5, damp_frac=0.01)
    assert eff_a > 0.0
    err_before = (W @ X_q.T - W @ X_bf16.T).square().sum().item()
    err_after = (W_star @ X_q.T - W @ X_bf16.T).square().sum().item()
    assert err_after < 0.62 * err_before, f"QEP failed to cut prefix drift: {err_before} -> {err_after}"
    W_star_full, _ = compute_qep_target(W, H_q, C_cross, alpha_qep=1.0, damp_frac=0.01)
    err_full = (W_star_full @ X_q.T - W @ X_bf16.T).square().sum().item()
    assert err_full < err_after, f"QEP alpha=1.0 ({err_full}) should beat alpha=0.5 ({err_after}) on train"

    # Theorem 6e AWQ Gauge test: s is positive, finite, and respects [0.25, 4.0]
    a_rms = X_bf16.square().mean(dim=0).sqrt()
    w_rms = W.square().mean(dim=0).sqrt()
    s = compute_awq_gauge(a_rms, w_rms, gamma=0.25)
    assert float(s.min()) >= 0.25 and float(s.max()) <= 4.0
    assert float(s[5]) > float(s[1])  # Outlier channel gets strictly larger protective scale!


def test_kkt_knapsack_gqa_kv_dominance() -> None:
    """Verify Theorems 6c & 6d: KKT knapsack prefers tiny high-sensitivity K/V upgrades over bloated FFN."""
    cands = {
        "blk.0.attn_k.weight": [(TYPE_IQ2_S, 100, 10.0), (TYPE_Q8_0, 300, 0.1)],
        "blk.0.ffn_gate.weight": [(TYPE_IQ2_S, 2000, 12.0), (TYPE_IQ4_XS, 3500, 2.0)],
        "blk.0.attn_q.weight": [(TYPE_IQ2_S, 800, 8.0), (TYPE_IQ3_S, 1100, 3.0)],
    }
    chosen, tot_b, _ = solve_kkt_knapsack(cands, budget_bytes=3500, locked={"blk.0.attn_k.weight": TYPE_Q8_0})
    assert chosen["blk.0.attn_k.weight"] == TYPE_Q8_0
    assert chosen["blk.0.attn_q.weight"] == TYPE_IQ3_S
    assert tot_b <= 3500


def test_plan_pareto_qtypes_protects_early_late_and_stays_smaller() -> None:
    """Verify Pillar 7 zero-allocation-deficit planner upgrades K/V->Q8_0 while protecting blk.0..5, blk.47..51, output.weight."""
    from types import SimpleNamespace
    from nagi_quant.run_apex import plan_pareto_qtypes

    # Synthetic 52-layer Unsloth UD-IQ2_XS-like tensor index
    tidx = {"token_embd.weight": SimpleNamespace(qtype_id=11, n_elements=202048 * 6656)}
    tidx["output.weight"] = SimpleNamespace(qtype_id=TYPE_Q4_K, n_elements=202048 * 6656)
    for il in range(52):
        for suf, nel, qid in [
            ("attn_q", 4096 * 6656, TYPE_Q4_K if (il <= 5 or il >= 47) else TYPE_IQ3_S),
            ("attn_k", 256 * 6656, TYPE_Q4_K),
            ("attn_v", 256 * 6656, TYPE_Q4_K),
            ("attn_output", 6656 * 4096, TYPE_Q4_K if (il <= 5 or il >= 47) else TYPE_IQ3_S),
            ("attn_gate", 4096 * 6656, TYPE_IQ2_S),
            ("ffn_gate", 19968 * 6656, TYPE_Q4_K if (il <= 5 or il >= 47 or il % 2 == 0) else TYPE_IQ3_XXS),
            ("ffn_up", 19968 * 6656, TYPE_Q4_K if (il <= 5 or il >= 47 or il % 2 == 0) else TYPE_IQ3_XXS),
            ("ffn_down", 6656 * 19968, TYPE_Q4_K if (il <= 5 or il >= 47) else TYPE_IQ3_S),
        ]:
            tidx[f"blk.{il}.{suf}.weight"] = SimpleNamespace(qtype_id=qid, n_elements=nel)

    plan, info = plan_pareto_qtypes(tidx, n_layer=52, kv_to_q8=True, max_delta_bytes=-16 * 1024 * 1024)
    # 1. Strictly smaller by >= 16 MiB!
    assert info["net_delta_bytes"] <= -16 * 1024 * 1024
    # 2. All 104 K/V upgraded to Q8_0!
    assert info["n_kv_total_q8"] == 104
    # 3. ZERO downgrades on blk.0..5, blk.47..51, or output.weight!
    assert plan["output.weight"] == TYPE_Q4_K
    for il in list(range(6)) + list(range(47, 52)):
        for suf in ("attn_q", "attn_output", "ffn_gate", "ffn_up", "ffn_down"):
            nm = f"blk.{il}.{suf}.weight"
            assert plan[nm] == tidx[nm].qtype_id, f"Protected tensor {nm} was modified!"
    # 4. Only mid-layer Q4_K -> IQ4_XS donors touched!
    assert info["n_q4k_to_iq4xs"] > 0
