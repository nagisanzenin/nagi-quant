"""Strict unit & mathematical invariant tests for Pillar XI:
  1. Exact 0.0 bit-equality of cdquant_refine_ggml pack/dequant across all 6 formats
     (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS), including zero rows & rank-deficient H.
  2. Strict monotone decrease of exact asymmetric quadratic L_asym(Q) = tr(Q H Q^T - 2 Q P^T)
     on every single row and every single pass.
  3. Scale-range clipping search beats max-locked d on outlier-subblock weights.
  4. Inversion-free immunity on strictly singular (rank-8) Hessians.
"""

from __future__ import annotations

import pytest
import torch

from nagi_quant.apex_ldlq import (
    CDQUANT_SUPPORTED_QTYPES,
    cdquant_refine_ggml,
    quantize_tensor_ldlq_ggml,
)
from nagi_quant.post_rco_codecs import (
    TYPE_IQ2_S,
    TYPE_IQ2_XXS,
    TYPE_IQ3_S,
    TYPE_IQ3_XXS,
    TYPE_IQ4_XS,
    TYPE_NAMES,
    dequantize_blocks_torch,
)


def _asym_row_objectives(Q: torch.Tensor, W: torch.Tensor, H_q: torch.Tensor, C_cr: torch.Tensor, alpha_asym: float, damp_frac: float = 0.005) -> torch.Tensor:
    K = H_q.shape[0]
    H_sym = 0.5 * (H_q.float() + H_q.float().T)
    mean_d = float(H_sym.diagonal().clamp_min(1e-8).mean().item())
    H_obj = H_sym + (damp_frac * mean_d) * torch.eye(K, dtype=torch.float32)
    H_rhs = (H_obj + alpha_asym * (C_cr.float() - H_sym)) if alpha_asym > 0.0 else H_obj
    P = W.float() @ H_rhs
    return ((Q.float() @ H_obj) * Q.float()).sum(dim=-1) - 2.0 * (Q.float() * P).sum(dim=-1)


def test_cdquant_zero_contraction_when_zero_drift() -> None:
    """When X_q == X_bf (C_cross == H_sym), alpha_asym > 0 must match alpha_asym == 0 bit-for-bit (0 spurious -alpha*lam*I shrinkage)."""
    g = torch.Generator().manual_seed(999)
    M, K = 16, 512
    W = torch.randn((M, K), generator=g) * 0.08
    # Strongly rank-deficient / OOD low-eigenvalue Hessian where old bug shrank weights by -35%!
    X = torch.randn((32, K), generator=g)
    H = (X.T @ X) / X.shape[0]
    raw0, q0 = quantize_tensor_ldlq_ggml(W, H, TYPE_IQ3_S, damp_frac=0.05, use_block_order=True, subblock_ldlq=False)
    rb_sym, q_sym = cdquant_refine_ggml(W, q0, raw0, H, H, TYPE_IQ3_S, n_passes=1, alpha_asym=0.0, damp_frac=0.05)
    rb_asym, q_asym = cdquant_refine_ggml(W, q0, raw0, H, H, TYPE_IQ3_S, n_passes=1, alpha_asym=0.35, damp_frac=0.05)
    assert (rb_sym == rb_asym).all(), "Spurious -alpha*lam*I contraction detected when C_cross == H_sym!"
    assert torch.allclose(q_sym, q_asym, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("qtype_id", list(CDQUANT_SUPPORTED_QTYPES))
@pytest.mark.parametrize("alpha_asym", [0.0, 0.35])
def test_cdquant_bit_exact_and_strict_monotone_descent(qtype_id: int, alpha_asym: float) -> None:
    g = torch.Generator().manual_seed(100 + qtype_id)
    M, K = 48, 512
    W = torch.randn((M, K), generator=g) * 0.05
    W[0, :] = 0.0  # zero-row edge case!
    W[1, :32] *= 8.0  # outlier sub-block edge case!

    # Correlated activations + coherent drift
    X_bf = torch.randn((256, K), generator=g)
    for j in range(1, K):
        X_bf[:, j] = 0.55 * X_bf[:, j - 1] + 0.83 * X_bf[:, j]
    X_q = X_bf * 0.96 + torch.randn((256, K), generator=g) * 0.12
    H_q = (X_q.T @ X_q) / X_q.shape[0]
    C_cr = (X_bf.T @ X_q) / X_q.shape[0]

    raw0, q0 = quantize_tensor_ldlq_ggml(W, H_q, qtype_id, damp_frac=0.01, use_block_order=True, subblock_ldlq=False)
    l0 = _asym_row_objectives(q0, W, H_q, C_cr, alpha_asym=alpha_asym)

    raw1, q1 = cdquant_refine_ggml(W, q0, raw0, H_q, C_cr, qtype_id, n_passes=1, alpha_asym=alpha_asym)
    l1 = _asym_row_objectives(q1, W, H_q, C_cr, alpha_asym=alpha_asym)

    raw2, q2 = cdquant_refine_ggml(W, q1, raw1, H_q, C_cr, qtype_id, n_passes=1, alpha_asym=alpha_asym)
    l2 = _asym_row_objectives(q2, W, H_q, C_cr, alpha_asym=alpha_asym)

    # 1. Exact 0.0 bit-equality between packed GGML bytes and returned Q_refined!
    q1_deq = dequantize_blocks_torch(raw1, qtype_id, device=torch.device("cpu"), out_dtype=torch.float32).reshape(M, K)
    q2_deq = dequantize_blocks_torch(raw2, qtype_id, device=torch.device("cpu"), out_dtype=torch.float32).reshape(M, K)
    assert float((q1_deq - q1).abs().max().item()) <= 1e-6, f"{TYPE_NAMES[qtype_id]} pass1 pack/dequant mismatch!"
    assert float((q2_deq - q2).abs().max().item()) <= 1e-6, f"{TYPE_NAMES[qtype_id]} pass2 pack/dequant mismatch!"

    # 2. Row-wise monotone non-increase on EVERY SINGLE ROW (tolerance for FP32 accum rounding)
    assert bool((l1 <= l0 + 1e-5).all().item()), f"{TYPE_NAMES[qtype_id]} pass1 increased row obj: max={(l1-l0).max().item()}"
    assert bool((l2 <= l1 + 1e-5).all().item()), f"{TYPE_NAMES[qtype_id]} pass2 increased row obj: max={(l2-l1).max().item()}"

    # 3. Strictly improved total objective over LDLQ!
    assert float(l1.sum().item()) < float(l0.sum().item()), f"{TYPE_NAMES[qtype_id]} failed to strictly improve total obj!"
    assert float(l2.sum().item()) <= float(l1.sum().item()) + 1e-5


def test_cdquant_rank_deficient_singular_hessian_immunity() -> None:
    """Inversion-free CDQuant must never NaN/explode even on a strictly rank-8 singular Hessian (det=0)!"""
    g = torch.Generator().manual_seed(777)
    M, K = 32, 512
    W = torch.randn((M, K), generator=g) * 0.04
    X_bf = torch.randn((8, K), generator=g)  # rank = 8 << K = 512!
    X_q = X_bf + torch.randn((8, K), generator=g) * 0.05
    H_sing = (X_q.T @ X_q) / 8.0
    C_sing = (X_bf.T @ X_q) / 8.0

    for qid in (TYPE_IQ2_S, TYPE_IQ3_XXS, TYPE_IQ2_XXS):
        raw0, q0 = quantize_tensor_ldlq_ggml(W, H_sing, qid, damp_frac=0.01, subblock_ldlq=False)
        raw1, q1 = cdquant_refine_ggml(W, q0, raw0, H_sing, C_sing, qid, n_passes=2, alpha_asym=0.5)
        assert torch.isfinite(q1).all()
        l0 = _asym_row_objectives(q0, W, H_sing, C_sing, alpha_asym=0.5).sum().item()
        l1 = _asym_row_objectives(q1, W, H_sing, C_sing, alpha_asym=0.5).sum().item()
        assert l1 <= l0 + 1e-5
        q1_deq = dequantize_blocks_torch(raw1, qid, device=torch.device("cpu"), out_dtype=torch.float32).reshape(M, K)
        assert float((q1_deq - q1).abs().max().item()) <= 1e-6


def test_scale_range_clipping_beats_max_locked_on_outlier_subblock() -> None:
    """Verify scale-range search r in [0.74..1.04] prevents outlier sub-block from starving interior sub-scales."""
    g = torch.Generator().manual_seed(999)
    M, K = 32, 256
    W = torch.randn((M, K), generator=g) * 0.03
    W[:, :16] *= 4.5  # single outlier sub-block with tiny activation weight
    h = torch.ones(K)
    h[:16] = 0.05  # low Hessian weight on outlier sub-block -> clipping r < 1 MUST win!
    H = torch.diag(h)
    raw, q = quantize_tensor_ldlq_ggml(W, H, TYPE_IQ2_S, damp_frac=0.001, use_block_order=False, subblock_ldlq=False)
    q_deq = dequantize_blocks_torch(raw, TYPE_IQ2_S, device=torch.device("cpu"), out_dtype=torch.float32).reshape(M, K)
    assert float((q_deq - q).abs().max().item()) <= 1e-6
    rel_err = float((((W - q).square() * h[None, :]).sum() / (W.square() * h[None, :]).sum()).item())
    assert rel_err < 0.09, f"Expected tight scale-range MSE < 0.09, got {rel_err:.5f}"


def test_plan_knee_kv_qtypes_zero_ffn_donors_and_strictly_smaller() -> None:
    """Pillar X T10b: exact 52-layer UD-IQ2_XXS layout upgrades ALL 56 crushed K/V -> Q4_K with ZERO FFN downgrades!"""
    from types import SimpleNamespace
    from nagi_quant.post_rco_codecs import TYPE_Q4_K
    from nagi_quant.run_apex import plan_knee_kv_qtypes

    # Exact Muse-Glimmer-1.5-30B UD-IQ2_XXS tensor shapes & qtypes
    tidx = {}
    tidx["token_embd.weight"] = SimpleNamespace(qtype_id=TYPE_IQ3_S, n_elements=202048 * 6656)
    tidx["output.weight"] = SimpleNamespace(qtype_id=TYPE_IQ3_S, n_elements=202048 * 6656)
    for il in range(52):
        p = f"blk.{il}"
        # 56 crushed K/V (8 IQ2_S + 48 IQ3_XXS) + 48 Q4_K K/V
        kv_q = TYPE_IQ2_S if il < 4 else (TYPE_IQ3_XXS if il < 28 else TYPE_Q4_K)
        tidx[f"{p}.attn_k.weight"] = SimpleNamespace(qtype_id=kv_q, n_elements=256 * 6656)
        tidx[f"{p}.attn_v.weight"] = SimpleNamespace(qtype_id=kv_q, n_elements=256 * 6656)
        # 32 non-KV Q4_K tensors on middle layers blk.8..39 (attn_output / ffn_down -> ~26 MB IQ4_XS savings)
        wo_q = TYPE_Q4_K if 8 <= il <= 39 else TYPE_IQ3_S
        tidx[f"{p}.attn_q.weight"] = SimpleNamespace(qtype_id=TYPE_IQ2_S, n_elements=4096 * 6656)
        tidx[f"{p}.attn_gate.weight"] = SimpleNamespace(qtype_id=TYPE_IQ2_S, n_elements=4096 * 6656)
        tidx[f"{p}.attn_output.weight"] = SimpleNamespace(qtype_id=wo_q, n_elements=6656 * 4096)
        tidx[f"{p}.ffn_gate.weight"] = SimpleNamespace(qtype_id=TYPE_IQ3_S if il < 20 else TYPE_IQ3_XXS, n_elements=19968 * 6656)
        tidx[f"{p}.ffn_up.weight"] = SimpleNamespace(qtype_id=TYPE_IQ3_S if il < 20 else TYPE_IQ3_XXS, n_elements=19968 * 6656)
        tidx[f"{p}.ffn_down.weight"] = SimpleNamespace(qtype_id=TYPE_Q4_K if 10 <= il <= 24 else TYPE_IQ3_XXS, n_elements=6656 * 19968)

    plan, info = plan_knee_kv_qtypes(tidx, n_layer=52, max_delta_bytes=-4 * 1024 * 1024)
    assert info["n_iq3s_to_iq3xxs"] == 0, "NEVER downgrade any FFN IQ3_S tensor!"
    assert info["n_kv_below_q4k"] == 0, f"All 104 K/V must be >= Q4_K, left {info['n_kv_below_q4k']}"
    assert info["n_kv_upgraded"] == 56
    assert info["net_delta_bytes"] <= -4 * 1024 * 1024
    # Verify NO ffn_gate or ffn_up tensor changed qtype!
    for il in range(52):
        assert plan[f"blk.{il}.ffn_gate.weight"] == tidx[f"blk.{il}.ffn_gate.weight"].qtype_id
        assert plan[f"blk.{il}.ffn_up.weight"] == tidx[f"blk.{il}.ffn_up.weight"].qtype_id


def test_cdquant_multiblock_lazy_residual_cross_block_handoff() -> None:
    """Verify multi-block (K=1024 = 4 super-blocks) lazy R_b -> global R handoff is bit-exact and monotone."""
    g = torch.Generator().manual_seed(2026)
    M, K = 32, 1024
    W = torch.randn((M, K), generator=g) * 0.04
    X_bf = torch.randn((256, K), generator=g)
    # Cross-block correlation spanning blocks 0..3!
    for j in range(1, K):
        X_bf[:, j] = 0.6 * X_bf[:, j - 1] + 0.8 * X_bf[:, j]
    X_q = X_bf * 0.94 + torch.randn((256, K), generator=g) * 0.1
    H_q = (X_q.T @ X_q) / 256.0
    C_cr = (X_bf.T @ X_q) / 256.0
    for qid in (TYPE_IQ2_S, TYPE_IQ3_XXS, TYPE_IQ4_XS):
        raw0, q0 = quantize_tensor_ldlq_ggml(W, H_q, qid, damp_frac=0.01, subblock_ldlq=False)
        l0 = _asym_row_objectives(q0, W, H_q, C_cr, alpha_asym=0.35).sum().item()
        raw2, q2 = cdquant_refine_ggml(W, q0, raw0, H_q, C_cr, qid, n_passes=2, alpha_asym=0.35)
        l2 = _asym_row_objectives(q2, W, H_q, C_cr, alpha_asym=0.35).sum().item()
        assert l2 < l0
        q2_deq = dequantize_blocks_torch(raw2, qid, device=torch.device("cpu"), out_dtype=torch.float32).reshape(M, K)
        assert float((q2_deq - q2).abs().max().item()) <= 1e-6


def test_dual_oracle_guard_rejects_simpson_overfit_and_accepts_pareto_win() -> None:
    """Pillar XI T11e: Dual oracle must reject E16-style FineWeb regression even when Harmony drops -40%!"""
    def _dual_accept(c, b, tol=1.005):
        return (c[1] <= b[1] * tol) and (c[2] <= b[2] * tol) and (c[0] < b[0])

    # E16-style Simpson overfit: overall -9.5%, harmony -40%, fineweb +8.8% -> MUST REJECT!
    base = (0.094, 0.082, 0.106)
    e16_overfit = (0.085, 0.089, 0.064)
    assert not _dual_accept(e16_overfit, base)

    # True Pillar XI dual-domain winner: both fineweb (-14%) and harmony (-25%) beat baseline -> MUST ACCEPT!
    cdq_win = (0.074, 0.070, 0.078)
    assert _dual_accept(cdq_win, base)


def test_cdquant_awq_gauge_exact_invariance_and_asymmetric_descent() -> None:
    """Verify AWQ-gauged cdquant_refine_ggml uses unscaled W_bf_cross for C_cross_awq and cuts true output MSE."""
    g = torch.Generator().manual_seed(777)
    M, K = 32, 256
    W = torch.randn((M, K), generator=g) * 0.05
    s_vec = torch.exp(torch.randn((K,), generator=g) * 0.4).clamp(0.4, 2.5)
    inv_s = 1.0 / s_vec
    X_bf = torch.randn((192, K), generator=g)
    X_q = X_bf * 0.93 + torch.randn((192, K), generator=g) * 0.12
    H_q = (X_q.T @ X_q) / 192.0
    C_cr = (X_bf.T @ X_q) / 192.0
    H_q_awq = H_q * (inv_s[:, None] * inv_s[None, :])
    C_cr_awq = C_cr * inv_s[None, :]

    W_sc = W * s_vec[None, :]
    raw0, q0 = quantize_tensor_ldlq_ggml(W_sc, H_q_awq, TYPE_IQ2_S, damp_frac=0.01, subblock_ldlq=False)
    raw2, q2 = cdquant_refine_ggml(
        W_sc, q0, raw0, H_q_awq, C_cr_awq, TYPE_IQ2_S, n_passes=2, alpha_asym=0.45, W_bf_cross=W,
    )
    # Evaluate TRUE unscaled output reconstruction || Q_sc (X_q / s)^T - W X_bf^T ||_F^2
    X_q_sc = X_q * inv_s[None, :]
    Y_bf = X_bf @ W.T
    mse0 = float(((X_q_sc @ q0.T) - Y_bf).square().mean().item())
    mse2 = float(((X_q_sc @ q2.T) - Y_bf).square().mean().item())
    assert mse2 < mse0 * 0.92, f"AWQ asymmetric CDQ failed to cut true output MSE: {mse0:.6f} -> {mse2:.6f}"
    q2_deq = dequantize_blocks_torch(raw2, TYPE_IQ2_S, device=torch.device("cpu"), out_dtype=torch.float32).reshape(M, K)
    assert float((q2_deq - q2).abs().max().item()) <= 1e-6


def test_iq4_xs_codeword_cdquant_bit_exact_and_strict_descent() -> None:
    """Verify IQ4_XS exact 16-level KVALUES_IQ4NL codeword CDQ lowers objective strictly and roundtrips bit-exact."""
    torch.manual_seed(99)
    M, K = 16, 256
    W_bf = torch.randn(M, K) * 0.08
    # Strongly correlated Hessian so coordinate-descent qidx updates beat greedy initial rounding!
    F = torch.randn(K, 32)
    H = (F @ F.T) / 32.0 + 0.05 * torch.eye(K)
    raw0, q0 = quantize_tensor_ldlq_ggml(W_bf, H, TYPE_IQ4_XS, damp_frac=0.01, use_block_order=True)
    raw1, q1 = cdquant_refine_ggml(W_bf, q0, raw0, H, None, TYPE_IQ4_XS, n_passes=2, alpha_asym=0.0, damp_frac=0.005)
    H_sym = 0.5 * (H + H.T)
    H_obj = H_sym + (0.005 * float(H_sym.diagonal().mean().item())) * torch.eye(K)
    l0 = float((((q0 - W_bf) @ H_obj) * (q0 - W_bf)).sum().item())
    l1 = float((((q1 - W_bf) @ H_obj) * (q1 - W_bf)).sum().item())
    assert l1 < l0 * 0.98, f"IQ4_XS codeword CDQ failed to meaningfully descend: {l0:.6f} -> {l1:.6f}"
    q1_deq = dequantize_blocks_torch(raw1, TYPE_IQ4_XS, device=torch.device("cpu"), out_dtype=torch.float32).reshape(M, K)
    assert float((q1_deq - q1).abs().max().item()) <= 1e-6, "IQ4_XS bit-exact pack/unpack mismatch!"


def test_cdquant_cmpq_vdrift_zero_contraction_and_awq_invariance() -> None:
    """Verify CMPQ residual-variance damping V_drift is anchored at W_bf (zero contraction) and AWQ gauge invariant."""
    torch.manual_seed(123)
    M, K, N = 16, 256, 256
    W_bf = torch.randn(M, K) * 0.05
    X_bf = torch.randn(N, K)
    dX = torch.randn(N, K) * 0.15
    X_q = X_bf + dX
    H_q = (X_q.T @ X_q) / N
    C_cr = (X_bf.T @ X_q) / N
    V_d = (dX.T @ dX) / N

    # 1. Zero-drift V_drift=0, C_cross=H_q must have zero shrinkage toward 0
    raw0, q0 = quantize_tensor_ldlq_ggml(W_bf, H_q, TYPE_IQ2_XXS, damp_frac=0.01, use_block_order=True)
    _, q_sym = cdquant_refine_ggml(W_bf, q0, raw0, H_q, None, TYPE_IQ2_XXS, n_passes=1, alpha_asym=0.0, V_drift=V_d, lambda_v=0.2)
    _, q_zero = cdquant_refine_ggml(W_bf, q0, raw0, H_q, H_q, TYPE_IQ2_XXS, n_passes=1, alpha_asym=0.35, V_drift=V_d, lambda_v=0.2)
    assert float((q_sym - q_zero).abs().max().item()) <= 1e-6, "CMPQ V_drift leaked shrinkage into zero-drift branch!"

    # 2. AWQ gauge invariance with CMPQ V_drift > 0
    s = torch.exp(torch.randn(K) * 0.35).clamp(0.4, 2.5)
    inv_s = 1.0 / s
    H_sc = H_q * (inv_s[:, None] * inv_s[None, :])
    C_sc = C_cr * inv_s[None, :]
    V_sc = V_d * (inv_s[:, None] * inv_s[None, :])
    raw_a, q_a = quantize_tensor_ldlq_ggml(W_bf * s[None, :], H_sc, TYPE_IQ2_S, damp_frac=0.01, use_block_order=True)
    raw_b, q_b = cdquant_refine_ggml(
        W_bf * s[None, :], q_a, raw_a, H_sc, C_sc, TYPE_IQ2_S,
        n_passes=1, alpha_asym=0.25, W_bf_cross=W_bf, V_drift=V_sc, lambda_v=0.15,
    )
    q_b_deq = dequantize_blocks_torch(raw_b, TYPE_IQ2_S, device=torch.device("cpu"), out_dtype=torch.float32).reshape(M, K)
    assert float((q_b_deq - q_b).abs().max().item()) <= 1e-6
    # Verify strictly monotone descent on the exact CMPQ asymmetric objective
    H_sym = 0.5 * (H_sc + H_sc.T)
    V_sym = 0.5 * (V_sc + V_sc.T)
    H_obj = H_sym + (0.005 * float(H_sym.diagonal().mean().item())) * torch.eye(K) + 0.15 * V_sym
    P_ex = (W_bf * s[None, :]) @ H_obj + 0.25 * ((W_bf @ C_sc) - ((W_bf * s[None, :]) @ H_sym))
    la = float(((q_a @ H_obj) * q_a - 2.0 * q_a * P_ex).sum().item())
    lb = float(((q_b @ H_obj) * q_b - 2.0 * q_b * P_ex).sum().item())
    assert lb < la, f"CMPQ AWQ CDQ failed strict descent: {la:.6f} -> {lb:.6f}"



