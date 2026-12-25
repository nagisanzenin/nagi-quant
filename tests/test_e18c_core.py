"""Comprehensive E18C Core Quantizer & Codec verification suite.

Covers:
  1. [P0-4] All 8 adversarial NaN/sign/overflow edge cases across all 9 GGML formats
     (Q8_0, Q4_K, Q5_K, IQ4_XS, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S) -> finite + bit-exact vs gguf.quants.
  2. IQ4_XS signed sub-scale preservation (`ls < 0` / negative `dl`) & packer `& 0x7F` mask safety.
  3. [P0-1] Exact Block-Newton FIX_P (`use_exact_weff=True`, Schur precision `p_t`, `k4=6`)
     vs biased diagonal (`use_exact_weff=False`) across all 5 IQ2/IQ3 formats -> strict monotonicity,
     zero NaNs, and substantial MSE cut on correlated + outlier Hessians.
  4. Warm-start 2-alpha CDQ (`a=0.0` -> `n_passes=1, a=0.20`) & fresh unpack consistency across all 6 CDQ formats (incl. IQ4_XS).
  5. Branchless zero-sync IQ4_XS CDQ Step B strict monotonicity & bit-exact parity.
  6. Q4_K & IQ4_XS `subblock_ldlq=False` vs `subblock_ldlq=True` on correlated Hessians.
  7. `assemble_mixed_gguf(..., patch_file_type=19)` verified with `gguf.GGUFReader` + missing-key `ValueError`.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import gguf
import numpy as np
import pytest
import torch
from gguf import quants as gq

from nagi_quant.apex_ldlq import (
    CDQUANT_SUPPORTED_QTYPES,
    SUPPORTED_LDLQ_QTYPES,
    assemble_mixed_gguf,
    cdquant_refine_ggml,
    pack_iq2_xxs_bytes,
    pack_iq3_xxs_bytes,
    quantize_tensor_ldlq_ggml,
)
from nagi_quant.post_rco_codecs import (
    BLOCK_SPECS_ALL,
    TYPE_IQ2_S,
    TYPE_IQ2_XS,
    TYPE_IQ2_XXS,
    TYPE_IQ3_S,
    TYPE_IQ3_XXS,
    TYPE_IQ4_XS,
    TYPE_NAMES,
    TYPE_Q4_K,
    TYPE_Q5_K,
    TYPE_Q8_0,
    dequantize_blocks_torch,
)

IQ_FIVE_QTYPES = (
    TYPE_IQ2_XXS,
    TYPE_IQ2_XS,
    TYPE_IQ2_S,
    TYPE_IQ3_XXS,
    TYPE_IQ3_S,
)


def _build_adversarial_weights(K: int = 512, seed: int = 2026) -> torch.Tensor:
    """Build 12-row adversarial test matrix covering all 8 edge cases."""
    g = torch.Generator().manual_seed(seed)
    W = torch.randn((12, K), generator=g) * 0.05
    # 0: zero_row
    W[0, :] = 0.0
    # 1: all_positive
    W[1, :] = torch.rand((K,), generator=g) * 0.4 + 0.05
    # 2: all_negative
    W[2, :] = -(torch.rand((K,), generator=g) * 0.4 + 0.05)
    # 3: const_subblk (constant positive / negative / zero sub-blocks of width 32)
    W[3, :] = 0.0
    for s in range(K // 32):
        val = 0.37 if s % 3 == 0 else (-0.42 if s % 3 == 1 else 0.0)
        W[3, s * 32 : (s + 1) * 32] = val
    # 4: const_all_pos (every entry identical positive)
    W[4, :] = 0.25
    # 5: const_all_neg (every entry identical negative)
    W[5, :] = -0.25
    # 6: single_nz (positive & negative single non-zero weight per 256-block)
    W[6, :] = 0.0
    W[6, 0] = 1.5
    if K >= 512:
        W[6, 256] = -1.5
    # 7: tiny_1e-8 (below FP16 subnormal)
    W[7, :] = torch.randn((K,), generator=g) * 1e-8
    # 8: huge_1e5
    W[8, :] = torch.randn((K,), generator=g) * 1e5
    # 9: huge_1e7 (forces FP16 clamp at 65504)
    W[9, :] = torch.randn((K,), generator=g) * 1e7
    # 10: iq4_neg_dl (one large sub-block + small negative sub-blocks triggering negative ls < 0)
    W[10, :] = -0.001
    W[10, :32] = torch.linspace(-1.2, 1.2, 32)
    if K >= 512:
        W[10, 256:288] = torch.linspace(-1.2, 1.2, 32)
    # 11: normal mixed row
    return W


def _build_correlated_outlier_hessian(K: int = 512, N: int = 2048, rho: float = 0.92, seed: int = 77) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate strongly correlated activations with outlier channels -> ill-conditioned intra-tuple H_tt."""
    g = torch.Generator().manual_seed(seed)
    Z = torch.randn((N, K), generator=g)
    X = torch.empty_like(Z)
    X[:, 0] = Z[:, 0]
    s = (1.0 - rho * rho) ** 0.5
    for j in range(1, K):
        X[:, j] = rho * X[:, j - 1] + s * Z[:, j]
    # Inject strong outlier channels inside multiple 8-col tuples
    outlier_cols = [0, 3, 17, 41, 129, 257, 300, 411]
    outlier_cols = [c for c in outlier_cols if c < K]
    X[:, outlier_cols] *= 10.0
    H = (X.T @ X) / float(N)
    return X, H


def _row_quad_obj(Q: torch.Tensor, W: torch.Tensor, H_q: torch.Tensor, C_cr: torch.Tensor | None, alpha_asym: float, damp_frac: float = 0.005) -> torch.Tensor:
    K = H_q.shape[0]
    H_sym = 0.5 * (H_q.float() + H_q.float().T)
    mean_d = float(H_sym.diagonal().clamp_min(1e-8).mean().item())
    H_obj = H_sym + (damp_frac * mean_d) * torch.eye(K, dtype=torch.float32)
    H_rhs = (H_obj + alpha_asym * (C_cr.float() - H_sym)) if (C_cr is not None and alpha_asym > 0.0) else H_obj
    P = W.float() @ H_rhs
    return ((Q.float() @ H_obj) * Q.float()).sum(dim=-1) - 2.0 * (Q.float() * P).sum(dim=-1)


@pytest.mark.parametrize("subblock_ldlq", [False, True])
@pytest.mark.parametrize("qtype_id", list(SUPPORTED_LDLQ_QTYPES))
def test_adversarial_edge_cases_finite_and_bitexact(qtype_id: int, subblock_ldlq: bool) -> None:
    """All 8 adversarial NaN/sign/overflow edge cases must produce finite Q and bit-exact gguf.quants parity."""
    K = 512
    W = _build_adversarial_weights(K=K, seed=300 + qtype_id)
    g = torch.Generator().manual_seed(400 + qtype_id)
    X = torch.randn((512, K), generator=g)
    H = (X.T @ X) / 512.0 + 0.01 * torch.eye(K)

    raw_bytes, W_q = quantize_tensor_ldlq_ggml(
        W, H, qtype_id, damp_frac=0.01, use_block_order=True, subblock_ldlq=subblock_ldlq
    )
    assert torch.isfinite(W_q).all(), f"{TYPE_NAMES[qtype_id]} (sb32={subblock_ldlq}) produced NaN/Inf!"

    bsz, bbytes = BLOCK_SPECS_ALL[qtype_id]
    blocks_u8 = raw_bytes.reshape(-1, bbytes)
    W_ref = gq.dequantize(blocks_u8, gguf.GGMLQuantizationType(qtype_id)).astype(np.float32).reshape(W.shape)
    W_torch = dequantize_blocks_torch(blocks_u8, qtype_id, device=torch.device("cpu")).reshape(W.shape).numpy()

    assert np.isfinite(W_ref).all(), f"{TYPE_NAMES[qtype_id]} gguf.quants dequant has NaN/Inf!"
    assert np.isfinite(W_torch).all(), f"{TYPE_NAMES[qtype_id]} torch dequant has NaN/Inf!"

    # Relative tolerance for 1e7 huge rows (FP32 rounding of 1e7 product), strict 0.0 / 1e-6 for normal/zero/tiny rows
    W_q_np = W_q.numpy()
    normal_rows = [0, 1, 2, 3, 4, 5, 6, 7, 10, 11]
    assert float(np.max(np.abs(W_q_np[normal_rows] - W_ref[normal_rows]))) <= 1e-6
    assert float(np.max(np.abs(W_torch[normal_rows] - W_ref[normal_rows]))) <= 1e-6
    # Huge rows: bit-exact relative error <= 1e-6
    scale_huge = np.maximum(np.abs(W_ref[[8, 9]]), 1.0)
    assert float(np.max(np.abs(W_q_np[[8, 9]] - W_ref[[8, 9]]) / scale_huge)) <= 1e-6
    assert float(np.max(np.abs(W_torch[[8, 9]] - W_ref[[8, 9]]) / scale_huge)) <= 1e-6
    # Zero row must reconstruct to exact 0.0
    assert float(np.max(np.abs(W_q_np[0]))) == 0.0
    assert float(np.max(np.abs(W_ref[0]))) == 0.0

    # Also verify CDQuant on adversarial rows for all CDQ-supported formats (no NaN, bit-exact parity)
    if qtype_id in CDQUANT_SUPPORTED_QTYPES and not subblock_ldlq:
        raw_cdq, W_cdq = cdquant_refine_ggml(W, W_q, raw_bytes, H, None, qtype_id, n_passes=1, alpha_asym=0.0)
        assert torch.isfinite(W_cdq).all(), f"{TYPE_NAMES[qtype_id]} CDQ produced NaN/Inf on adversarial rows!"
        ref_cdq = gq.dequantize(raw_cdq.reshape(-1, bbytes), gguf.GGMLQuantizationType(qtype_id)).astype(np.float32).reshape(W.shape)
        assert np.isfinite(ref_cdq).all()
        scale_all = np.maximum(np.abs(ref_cdq), 1.0)
        assert float(np.max(np.abs(W_cdq.numpy() - ref_cdq) / scale_all)) <= 1e-6


def test_iq4_xs_preserves_negative_subscale_dl() -> None:
    """Verify IQ4_XS sign-preserving dl guard keeps negative ls sub-scales intact (no dl.clamp_min(1e-12) corruption)."""
    K = 256
    W = torch.full((4, K), -0.001, dtype=torch.float32)
    W[:, :32] = torch.linspace(-1.2, 1.2, 32)
    H = torch.eye(K, dtype=torch.float32)

    raw_bytes, W_q = quantize_tensor_ldlq_ggml(W, H, TYPE_IQ4_XS, damp_frac=0.001, use_block_order=False, subblock_ldlq=False)
    assert torch.isfinite(W_q).all()

    # Unpack ls from IQ4_XS bytes and verify negative sub-scales were preserved
    blk = raw_bytes.reshape(4, 136)
    sh = np.ascontiguousarray(blk[:, 2:4]).view(np.uint16).reshape(4)
    sl = blk[:, 4:8]
    sl8 = np.stack([sl & 0x0F, (sl >> 4) & 0x0F], axis=-1).reshape(4, 8)
    sh8 = (sh[:, None] >> (np.arange(8, dtype=np.uint16)[None, :] * 2)) & 0x03
    ls = (sl8.astype(np.int32) | (sh8.astype(np.int32) << 4)) - 32
    assert (ls[:, 1:] < 0).all(), f"Expected negative ls sub-scales on small negative sub-blocks, got ls={ls[0]}"

    # Small negative sub-blocks should accurately approximate -0.001 via ls=-3 * kvals[+1] (not corrupted by +1e-12 clamp!)
    err_neg_sub = float((W_q[:, 32:] - W[:, 32:]).abs().max().item())
    assert err_neg_sub < 2e-4, f"Negative-dl sub-block error too large: {err_neg_sub}"

    W_ref = gq.dequantize(blk, gguf.GGMLQuantizationType.IQ4_XS).astype(np.float32).reshape(4, K)
    assert float(np.max(np.abs(W_q.numpy() - W_ref))) <= 1e-6


def test_q4k_q5k_kkt_2d_polish_all_positive_and_const() -> None:
    """Verify Q4_K/Q5_K KKT 2D polish accurately polishes all-positive (mn==0) and constant negative blocks."""
    K = 256
    g = torch.Generator().manual_seed(55)
    W = torch.zeros((4, K), dtype=torch.float32)
    W[0] = torch.rand((K,), generator=g) * 0.5 + 0.1  # all positive
    W[1] = 0.42  # constant positive
    W[2] = -0.37  # constant negative
    W[3] = 0.0  # zero
    H = torch.eye(K)
    for qid in (TYPE_Q4_K, TYPE_Q5_K):
        raw, Q = quantize_tensor_ldlq_ggml(W, H, qid, damp_frac=0.001, use_block_order=False, subblock_ldlq=False)
        assert torch.isfinite(Q).all()
        assert float((Q[0] - W[0]).square().mean().item()) < 2e-4
        assert float((Q[1] - 0.42).abs().max().item()) < 1e-2
        assert float((Q[2] - (-0.37)).abs().max().item()) < 1e-2
        assert float(Q[3].abs().max().item()) == 0.0
        ref = gq.dequantize(raw.reshape(-1, BLOCK_SPECS_ALL[qid][1]), gguf.GGMLQuantizationType(qid)).astype(np.float32).reshape(4, K)
        assert float(np.max(np.abs(Q.numpy() - ref))) <= 1e-6


def test_packers_sidx_7bit_mask_safety() -> None:
    """Verify pack_iq2_xxs_bytes and pack_iq3_xxs_bytes mask sidx with & 0x7F so bit 7 never corrupts ls/neighbors."""
    d = np.array([0.05], dtype=np.float32)
    ls = np.array([[5, 7, 9, 11, 3, 1, 14, 15]], dtype=np.uint8)
    sidx_clean = np.arange(32, dtype=np.uint8).reshape(1, 8, 4) % 128
    sidx_dirty = (sidx_clean | 0x80).astype(np.uint8)  # set spurious bit 7!

    g2 = np.arange(32, dtype=np.uint8).reshape(1, 8, 4)
    assert np.array_equal(pack_iq2_xxs_bytes(d, ls, g2, sidx_clean), pack_iq2_xxs_bytes(d, ls, g2, sidx_dirty))

    g3 = np.arange(64, dtype=np.uint8).reshape(1, 64)
    assert np.array_equal(pack_iq3_xxs_bytes(d, ls, g3, sidx_clean), pack_iq3_xxs_bytes(d, ls, g3, sidx_dirty))


@pytest.mark.parametrize("qtype_id", list(IQ_FIVE_QTYPES))
def test_fix_p_exact_weff_beats_diagonal_all_5_iq_formats(qtype_id: int) -> None:
    """[P0-1] FIX_P (use_exact_weff=True, Schur p_t, k4=6) must strictly descend, stay finite/bit-exact,
    and achieve a substantial MSE cut vs old biased diagonal (use_exact_weff=False) on correlated+outlier H."""
    g = torch.Generator().manual_seed(1800 + qtype_id)
    M, K = 32, 512
    W = torch.randn((M, K), generator=g) * 0.04
    X, H = _build_correlated_outlier_hessian(K=K, N=2048, rho=0.92, seed=1900 + qtype_id)

    # Start from diagonal-H initial quant so intra-tuple correlation is stressed strongly in CDQ
    H_diag = torch.diag(H.diagonal())
    raw0, q0 = quantize_tensor_ldlq_ggml(W, H_diag, qtype_id, damp_frac=0.01, use_block_order=False, subblock_ldlq=True)

    l_init = _row_quad_obj(q0, W, H, None, alpha_asym=0.0)
    raw_old, q_old = cdquant_refine_ggml(
        W, q0, raw0, H, None, qtype_id, n_passes=2, alpha_asym=0.0, use_exact_weff=False, k4=4, top_k_quad=16,
    )
    raw_fix, q_fix = cdquant_refine_ggml(
        W, q0, raw0, H, None, qtype_id, n_passes=2, alpha_asym=0.0, use_exact_weff=True, k4=6, top_k_quad=None,
    )

    assert torch.isfinite(q_fix).all(), f"{TYPE_NAMES[qtype_id]} FIX_P produced NaN/Inf!"
    # Bit-exact parity vs gguf.quants
    bbytes = BLOCK_SPECS_ALL[qtype_id][1]
    q_ref = gq.dequantize(raw_fix.reshape(-1, bbytes), gguf.GGMLQuantizationType(qtype_id)).astype(np.float32).reshape(M, K)
    assert float(np.max(np.abs(q_fix.numpy() - q_ref))) <= 1e-6

    # Strict row-wise monotonic decrease on every single row
    l_old = _row_quad_obj(q_old, W, H, None, alpha_asym=0.0)
    l_fix = _row_quad_obj(q_fix, W, H, None, alpha_asym=0.0)
    assert bool((l_fix <= l_init + 1e-4).all().item()), f"{TYPE_NAMES[qtype_id]} FIX_P violated monotonicity: max={(l_fix - l_init).max().item()}"

    # True output reconstruction MSE = ||(Q - W) X^T||_F^2 / (M * N)
    mse_init = float(((q0 - W) @ X.T).square().mean().item())
    mse_old = float(((q_old - W) @ X.T).square().mean().item())
    mse_fix = float(((q_fix - W) @ X.T).square().mean().item())
    cut_pct = 100.0 * (1.0 - mse_fix / mse_old)
    print(f"[FIX_P {TYPE_NAMES[qtype_id]}] init={mse_init:.6f} old_diag={mse_old:.6f} fix_p={mse_fix:.6f} cut_vs_old={cut_pct:.2f}%")
    assert mse_fix < mse_old * 0.90, (
        f"{TYPE_NAMES[qtype_id]} FIX_P failed to substantially beat old diagonal: old={mse_old:.6f}, fix={mse_fix:.6f} ({cut_pct:.2f}%)"
    )


def test_iq3_xxs_k4_generalization_and_validation() -> None:
    """Verify IQ3_XXS generalized k4 works for k4=4, 6, 8 and rejects invalid odd/tiny k4."""
    g = torch.Generator().manual_seed(606)
    M, K = 16, 256
    W = torch.randn((M, K), generator=g) * 0.05
    _, H = _build_correlated_outlier_hessian(K=K, N=512, rho=0.88, seed=607)
    raw0, q0 = quantize_tensor_ldlq_ggml(W, H, TYPE_IQ3_XXS, damp_frac=0.01, subblock_ldlq=True)

    for bad_k4 in (0, 1, 3, 5, -2):
        with pytest.raises(AssertionError):
            cdquant_refine_ggml(W, q0, raw0, H, None, TYPE_IQ3_XXS, n_passes=1, k4=bad_k4)

    losses = {}
    bbytes = BLOCK_SPECS_ALL[TYPE_IQ3_XXS][1]
    for k4 in (4, 6, 8):
        rb, q = cdquant_refine_ggml(W, q0, raw0, H, None, TYPE_IQ3_XXS, n_passes=1, use_exact_weff=True, k4=k4)
        assert torch.isfinite(q).all()
        q_ref = gq.dequantize(rb.reshape(-1, bbytes), gguf.GGMLQuantizationType.IQ3_XXS).astype(np.float32).reshape(M, K)
        assert float(np.max(np.abs(q.numpy() - q_ref))) <= 1e-6
        losses[k4] = float(_row_quad_obj(q, W, H, None, alpha_asym=0.0).sum().item())
    assert losses[6] <= losses[4] + 1e-4
    assert losses[8] <= losses[6] + 1e-4


def test_fix_p_cholesky_ex_adaptive_jitter_on_rank_deficient_and_indefinite_h() -> None:
    """Verify float64 cholesky_ex adaptive jitter never fails or NaNs even on strictly singular/indefinite blocks."""
    g = torch.Generator().manual_seed(919)
    M, K = 16, 256
    W = torch.randn((M, K), generator=g) * 0.04
    # Rank-4 Hessian + tiny negative perturbation on one tuple block (forces jitter escalation!)
    X = torch.randn((4, K), generator=g)
    H = (X.T @ X) / 4.0
    H[0, 0] = -1e-4  # forces non-PD block even after tiny damp_frac=1e-7
    raw0, q0 = quantize_tensor_ldlq_ggml(W, (X.T @ X) / 4.0 + 0.01 * torch.eye(K), TYPE_IQ2_S, subblock_ldlq=True)
    rb, q = cdquant_refine_ggml(W, q0, raw0, H, None, TYPE_IQ2_S, n_passes=1, damp_frac=1e-7, use_exact_weff=True)
    assert torch.isfinite(q).all()
    q_ref = gq.dequantize(rb.reshape(-1, BLOCK_SPECS_ALL[TYPE_IQ2_S][1]), gguf.GGMLQuantizationType.IQ2_S).astype(np.float32).reshape(M, K)
    assert float(np.max(np.abs(q.numpy() - q_ref))) <= 1e-6


@pytest.mark.parametrize("qtype_id", list(CDQUANT_SUPPORTED_QTYPES))
def test_warm_start_two_alpha_cdq_and_fresh_unpack(qtype_id: int) -> None:
    """Warm-start 2-alpha CDQ (a=0.0 -> n_passes=1, a=0.20) must be bit-exact and freshly unpack Q from raw_init."""
    g = torch.Generator().manual_seed(2200 + qtype_id)
    M, K = 24, 512
    W = torch.randn((M, K), generator=g) * 0.05
    X_bf, _ = _build_correlated_outlier_hessian(K=K, N=512, rho=0.75, seed=2300 + qtype_id)
    X_q = X_bf * 0.94 + torch.randn((512, K), generator=g) * 0.10
    H_q = (X_q.T @ X_q) / 512.0
    C_cr = (X_bf.T @ X_q) / 512.0

    raw_init, q_init = quantize_tensor_ldlq_ggml(W, H_q, qtype_id, damp_frac=0.01, subblock_ldlq=True)
    rb_0, wq_0 = cdquant_refine_ggml(W, q_init, raw_init, H_q, C_cr, qtype_id, n_passes=1, alpha_asym=0.0)
    rb_1, wq_1 = cdquant_refine_ggml(W, wq_0, rb_0, H_q, C_cr, qtype_id, n_passes=1, alpha_asym=0.20)

    # Passing deliberately stale/corrupted Q_init alongside rb_0 must produce IDENTICAL output (fresh unpack!)
    rb_1_stale, wq_1_stale = cdquant_refine_ggml(
        W, torch.full_like(wq_0, 999.0), rb_0, H_q, C_cr, qtype_id, n_passes=1, alpha_asym=0.20
    )
    assert np.array_equal(rb_1, rb_1_stale), f"{TYPE_NAMES[qtype_id]} warm-start used stale Q_init instead of raw_init!"
    assert torch.allclose(wq_1, wq_1_stale, atol=0.0, rtol=0.0)

    # Bit-exact parity & strict monotonic descent on alpha=0.20 objective from wq_0 -> wq_1
    bbytes = BLOCK_SPECS_ALL[qtype_id][1]
    q_ref = gq.dequantize(rb_1.reshape(-1, bbytes), gguf.GGMLQuantizationType(qtype_id)).astype(np.float32).reshape(M, K)
    assert float(np.max(np.abs(wq_1.numpy() - q_ref))) <= 1e-6

    l0 = _row_quad_obj(wq_0, W, H_q, C_cr, alpha_asym=0.20)
    l1 = _row_quad_obj(wq_1, W, H_q, C_cr, alpha_asym=0.20)
    assert bool((l1 <= l0 + 1e-4).all().item())
    assert float(l1.sum().item()) < float(l0.sum().item())


def test_iq4_xs_cdq_zero_item_sync_and_monotonicity() -> None:
    """Verify IQ4_XS CDQ Step B has zero `.item()` calls in its column loop and maintains strict monotonicity."""
    src = inspect.getsource(cdquant_refine_ggml)
    # Extract the is_iq4 branch and assert zero `.item()` calls inside it!
    iq4_start = src.index("if is_iq4:")
    iq4_end = src.index("continue\n", iq4_start)
    iq4_body = src[iq4_start:iq4_end]
    assert ".item()" not in iq4_body, "Found forbidden `.item()` GPU-CPU sync inside IQ4_XS CDQ loop!"

    g = torch.Generator().manual_seed(808)
    M, K = 24, 512
    W = torch.randn((M, K), generator=g) * 0.06
    X, H = _build_correlated_outlier_hessian(K=K, N=1024, rho=0.85, seed=809)
    raw0, q0 = quantize_tensor_ldlq_ggml(W, H, TYPE_IQ4_XS, damp_frac=0.01, subblock_ldlq=True)
    raw1, q1 = cdquant_refine_ggml(W, q0, raw0, H, None, TYPE_IQ4_XS, n_passes=2, alpha_asym=0.0)

    l0 = _row_quad_obj(q0, W, H, None, alpha_asym=0.0)
    l1 = _row_quad_obj(q1, W, H, None, alpha_asym=0.0)
    assert bool((l1 <= l0 + 1e-4).all().item())
    assert float(l1.sum().item()) < float(l0.sum().item())
    q_ref = gq.dequantize(raw1.reshape(-1, 136), gguf.GGMLQuantizationType.IQ4_XS).astype(np.float32).reshape(M, K)
    assert float(np.max(np.abs(q1.numpy() - q_ref))) <= 1e-6


@pytest.mark.parametrize("qtype_id", [TYPE_Q4_K, TYPE_IQ4_XS])
def test_q4k_and_iq4xs_sb32_false_beats_sb32_true_on_correlated_hessian(qtype_id: int) -> None:
    """Q4_K and IQ4_XS with sb32=False (exact scalar LDLQ) must work cleanly and beat sb32=True on correlated H."""
    g = torch.Generator().manual_seed(3100 + qtype_id)
    M, K = 32, 512
    W = torch.randn((M, K), generator=g) * 0.05
    X, H = _build_correlated_outlier_hessian(K=K, N=1024, rho=0.90, seed=3200 + qtype_id)

    raw_sb, q_sb = quantize_tensor_ldlq_ggml(W, H, qtype_id, damp_frac=0.01, use_block_order=True, subblock_ldlq=True)
    raw_sc, q_sc = quantize_tensor_ldlq_ggml(W, H, qtype_id, damp_frac=0.01, use_block_order=True, subblock_ldlq=False)

    assert torch.isfinite(q_sb).all() and torch.isfinite(q_sc).all()
    bbytes = BLOCK_SPECS_ALL[qtype_id][1]
    qenum = gguf.GGMLQuantizationType(qtype_id)
    assert float(np.max(np.abs(q_sb.numpy() - gq.dequantize(raw_sb.reshape(-1, bbytes), qenum).astype(np.float32).reshape(M, K)))) <= 1e-6
    assert float(np.max(np.abs(q_sc.numpy() - gq.dequantize(raw_sc.reshape(-1, bbytes), qenum).astype(np.float32).reshape(M, K)))) <= 1e-6

    mse_sb = float(((q_sb - W) @ X.T).square().mean().item())
    mse_sc = float(((q_sc - W) @ X.T).square().mean().item())
    assert mse_sc < mse_sb * 0.90, f"{TYPE_NAMES[qtype_id]} sb32=False ({mse_sc:.6f}) failed to beat sb32=True ({mse_sb:.6f})"


def _write_minimal_gguf_v3(path: Path, include_file_type: bool = True, file_type: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Create a valid minimal GGUF v3 binary using gguf.GGUFWriter."""
    writer = gguf.GGUFWriter(str(path), arch="llama")
    writer.add_name("e18c-test-model")
    if include_file_type:
        writer.add_file_type(file_type)
    writer.add_array("test.int_arr", [1, 2, 3, 4])
    writer.add_array("test.str_arr", ["alpha", "beta"])

    rng = np.random.default_rng(42)
    w_norm = rng.standard_normal(256).astype(np.float32)
    w_proj = (rng.standard_normal((16, 256)) * 0.05).astype(np.float32)
    writer.add_tensor("blk.0.attn_norm.weight", w_norm)
    writer.add_tensor("blk.0.attn_q.weight", w_proj)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return w_norm, w_proj


def test_assemble_mixed_gguf_patch_file_type(tmp_path: Path) -> None:
    """Verify assemble_mixed_gguf(..., patch_file_type=19) patches uint32 general.file_type cleanly & bit-exacts tensors."""
    tmpl = tmp_path / "template.gguf"
    dst_patched = tmp_path / "patched.gguf"
    dst_unpatched = tmp_path / "unpatched.gguf"
    w_norm, w_proj = _write_minimal_gguf_v3(tmpl, include_file_type=True, file_type=1)

    # Quantize blk.0.attn_q.weight to Q8_0 and assemble with patch_file_type=19
    W_t = torch.from_numpy(w_proj)
    H_t = torch.eye(256, dtype=torch.float32)
    raw_q8, q8_ref = quantize_tensor_ldlq_ggml(W_t, H_t, TYPE_Q8_0, damp_frac=0.01)

    assemble_mixed_gguf(tmpl, dst_unpatched, {"blk.0.attn_q.weight": (TYPE_Q8_0, raw_q8)})
    assemble_mixed_gguf(tmpl, dst_patched, {"blk.0.attn_q.weight": (TYPE_Q8_0, raw_q8)}, patch_file_type=19)

    # File sizes must be 100% identical (KV prefix length & tensor offsets unchanged!)
    assert dst_patched.stat().st_size == dst_unpatched.stat().st_size

    r_un = gguf.GGUFReader(str(dst_unpatched))
    assert int(r_un.fields["general.file_type"].parts[-1][0]) == 1

    r_pa = gguf.GGUFReader(str(dst_patched))
    assert int(r_pa.fields["general.file_type"].parts[-1][0]) == 19
    assert str(bytes(r_pa.fields["general.name"].parts[-1]), "utf-8") == "e18c-test-model"

    tmap = {t.name: t for t in r_pa.tensors}
    assert np.array_equal(np.asarray(tmap["blk.0.attn_norm.weight"].data, dtype=np.float32), w_norm)
    q8_bytes_read = np.asarray(tmap["blk.0.attn_q.weight"].data, dtype=np.uint8).reshape(-1)
    assert np.array_equal(q8_bytes_read, raw_q8)
    q8_deq = gq.dequantize(q8_bytes_read.reshape(-1, 34), gguf.GGMLQuantizationType.Q8_0).astype(np.float32).reshape(16, 256)
    assert float(np.max(np.abs(q8_deq - q8_ref.numpy()))) <= 1e-6

    # Missing general.file_type MUST raise ValueError (never silently skip!)
    tmpl_no_ft = tmp_path / "template_no_ft.gguf"
    _write_minimal_gguf_v3(tmpl_no_ft, include_file_type=False)
    with pytest.raises(ValueError, match="general.file_type"):
        assemble_mixed_gguf(tmpl_no_ft, tmp_path / "should_fail.gguf", {}, patch_file_type=19)
