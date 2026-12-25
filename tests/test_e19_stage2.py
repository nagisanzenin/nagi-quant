"""Unit & mathematical-invariant tests for E19 Option X+ Stage 2 deliverables:
  1. DifferentiableIQ4XSLinear: bit-exact dequant vs dequantize_iq4_xs (<1e-6), gradient flow through d_mult & ls,
     Polyak signed 6-bit sub-scale update + rollback, and export_packed_bytes() 136 B/block roundtrip.
  2. Ledoit-Wolf shrinkage (`shrinkage_eta=0.28`) in `prepare_ldlq_cholesky` & `cdquant_refine_ggml` +
     `TYPE_Q4_K` GPU CDQ strict monotone quadratic descent & bit-exact gguf.quants parity.
  3. `plan_e19_s1a_qtypes` exact byte accounting (16 late attn_q donors, 24 K/V upgrades, < 10.0000 GiB,
     exact 10,736,838,368 B on BF16 template base / 10,736,852,768 B on Unsloth base, 0 FFN/L16-19/L24-27 touch).
  4. `compute_gqa_vo_gauge` + `apply_gqa_vo_gauge` exact FP64 invariance (rel_L2 < 1e-13) on `MuseGlimmerLayer`
     with `enable_gqa=True` and `sigmoid(wgate)`.
  5. B1-B5 bug fixes & `e19-surgical-s1a` CLI argparse contract.
"""

from __future__ import annotations

import argparse
import inspect
import sys
from types import SimpleNamespace
from typing import Dict, List
from unittest.mock import patch

import gguf
import numpy as np
import pytest
import torch
import torch.nn as nn
from gguf import quants as gq

from nagi_quant import run_apex
from nagi_quant.apex_ldlq import (
    CDQUANT_SUPPORTED_QTYPES,
    cdquant_refine_ggml,
    pack_iq4_xs_bytes,
    prepare_ldlq_cholesky,
    quantize_tensor_ldlq_ggml,
)
from nagi_quant.post_rco_codecs import (
    BLOCK_SPECS_ALL,
    TYPE_IQ2_S,
    TYPE_IQ2_XXS,
    TYPE_IQ3_S,
    TYPE_IQ3_XXS,
    TYPE_IQ4_XS,
    TYPE_Q3_K,
    TYPE_Q4_K,
    TYPE_Q8_0,
    DifferentiableIQ4XSLinear,
    apply_subscale_polyak_candidates,
    collect_subscale_polyak_candidates,
    dequantize_blocks_torch,
    dequantize_iq4_xs,
    make_post_rco_linear,
    rollback_subscale_flips,
)
from nagi_quant.run_apex import (
    _embed_rms_norm_chunked,
    _select_e19_cal_and_guard_indices,
    apply_gqa_vo_gauge,
    compute_gqa_vo_gauge,
    plan_e19_s1a_qtypes,
    should_accept_e19_cdq,
)
from nagi_quant.run_post_rco import MuseGlimmerLayer, _rms_norm


def _make_iq4_xs_blocks(out_f: int, in_f: int, seed: int = 19) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_blocks = out_f * (in_f // 256)
    d = rng.uniform(0.005, 0.08, size=(n_blocks,)).astype(np.float32)
    # Include both negative and positive 6-bit signed sub-scales spanning [-32..31]
    ls = rng.integers(-32, 32, size=(n_blocks, 8), dtype=np.int8)
    ls[0, 0] = -32
    ls[0, 1] = -1
    ls[0, 2] = 0
    ls[0, 3] = 31
    qidx = rng.integers(0, 16, size=(n_blocks, 256), dtype=np.uint8)
    return pack_iq4_xs_bytes(d, ls, qidx)


def test_differentiable_iq4_xs_linear_bitexact_grad_polyak_and_export() -> None:
    device = torch.device("cpu")
    out_f, in_f = 6, 512
    n_blocks = out_f * (in_f // 256)
    blocks = _make_iq4_xs_blocks(out_f, in_f, seed=2027)
    assert blocks.shape == (n_blocks, 136)

    w_ref = dequantize_iq4_xs(blocks).reshape(out_f, in_f)
    w_gguf = gq.dequantize(blocks, gguf.GGMLQuantizationType.IQ4_XS).astype(np.float32).reshape(out_f, in_f)
    assert float(np.max(np.abs(w_ref - w_gguf))) == 0.0

    # Wired into make_post_rco_linear(bottleneck_mode=True)
    mod = make_post_rco_linear(
        blocks.reshape(-1), TYPE_IQ4_XS, out_f, in_f, device, bottleneck_mode=True, compute_dtype=torch.float32,
    )
    assert isinstance(mod, DifferentiableIQ4XSLinear)
    assert float((mod.d_mult - 1.0).abs().max().item()) == 0.0

    # 1. Bit-exact init (< 1e-6, actually 0.0) & 0-byte export_packed_bytes roundtrip
    w_init = mod.dequant_weight().detach().numpy()
    assert float(np.max(np.abs(w_init - w_ref))) < 1e-6
    packed_init = mod.export_packed_bytes()
    assert isinstance(packed_init, bytes)
    assert len(packed_init) == n_blocks * 136
    assert packed_init == blocks.tobytes()

    # 2. Gradient flow through d_mult and ls
    x = torch.randn(3, in_f, dtype=torch.float32)
    y = mod(x)
    (y.square().mean()).backward()
    assert mod.d_mult.grad is not None and float(mod.d_mult.grad.abs().sum().item()) > 0.0
    assert mod.ls.grad is not None and float(mod.ls.grad.abs().sum().item()) > 0.0

    # 3. Polyak signed 6-bit sub-scale candidate collection, apply, rollback, and re-apply
    w_before = mod.dequant_weight().detach().numpy()
    cand = collect_subscale_polyak_candidates(mod, mod.ls.grad, max_frac=0.5)
    assert cand is not None
    assert cand["new_ls"].dtype == torch.int8
    assert int(cand["new_ls"].min().item()) >= -32 and int(cand["new_ls"].max().item()) <= 31
    # Verify negative sub-scales stay negative (no uint8 wrap!)
    assert bool((cand["new_ls"] < 0).any().item())

    thr = float(cand["eff"].min().item())
    n_fl, rb = apply_subscale_polyak_candidates(mod, cand, thr=thr)
    assert n_fl > 0 and rb is not None
    rollback_subscale_flips(mod, rb)
    assert float(np.max(np.abs(mod.dequant_weight().detach().numpy() - w_before))) == 0.0

    # Re-apply Polyak ls updates + d_mult update -> verify export_packed_bytes() matches dequantize_iq4_xs (<1e-6)
    apply_subscale_polyak_candidates(mod, cand, thr=thr)
    with torch.no_grad():
        mod.d_mult.mul_(1.19)
    packed_after = mod.export_packed_bytes()
    assert isinstance(packed_after, bytes) and len(packed_after) == n_blocks * 136
    assert packed_after != packed_init
    w_after_torch = mod.dequant_weight().detach().numpy()
    w_after_deq = dequantize_iq4_xs(np.frombuffer(packed_after, dtype=np.uint8)).reshape(out_f, in_f)
    assert float(np.max(np.abs(w_after_torch - w_after_deq))) < 1e-6


def test_ledoit_wolf_shrinkage_and_q4k_cdq_monotone_and_bitexact() -> None:
    assert TYPE_Q4_K in CDQUANT_SUPPORTED_QTYPES

    # Verify zero `.item()` GPU-CPU sync inside Q4_K CDQ block
    src = inspect.getsource(cdquant_refine_ggml)
    q4k_start = src.index("if is_q4k:")
    q4k_end = src.index("continue\n", q4k_start)
    assert ".item()" not in src[q4k_start:q4k_end], "Forbidden `.item()` inside Q4_K CDQ loop!"

    g = torch.Generator().manual_seed(1914)
    M, K = 32, 512
    W = torch.randn((M, K), generator=g) * 0.05
    W[0, :] = 0.0
    W[1, :32] *= 6.0
    W[2, :] = torch.rand((K,), generator=g) * 0.4 + 0.05  # all-positive edge case

    # Correlated Hessian
    Z = torch.randn((512, K), generator=g)
    X = torch.empty_like(Z)
    X[:, 0] = Z[:, 0]
    for j in range(1, K):
        X[:, j] = 0.85 * X[:, j - 1] + 0.5268 * Z[:, j]
    H = (X.T @ X) / 512.0

    eta = 0.28
    H_sym = 0.5 * (H + H.T)
    H_shrunk = (1.0 - eta) * H_sym + eta * torch.diag(H_sym.diagonal())

    # 1. prepare_ldlq_cholesky(H, shrinkage_eta=0.28) matches prepare_ldlq_cholesky(H_shrunk, shrinkage_eta=0.0) bit-for-bit!
    pc_eta = prepare_ldlq_cholesky(H, bsz=256, damp_frac=0.01, use_block_order=True, shrinkage_eta=eta)
    pc_man = prepare_ldlq_cholesky(H_shrunk, bsz=256, damp_frac=0.01, use_block_order=True, shrinkage_eta=0.0)
    assert torch.equal(pc_eta["blk_perm"], pc_man["blk_perm"])
    assert torch.allclose(pc_eta["U"], pc_man["U"], atol=1e-6, rtol=1e-6)

    # 2. Q4_K LDLQ + CDQ with shrinkage_eta=0.28 strictly reduces shrunk quadratic loss & bit-exacts gguf.quants
    raw0, q0 = quantize_tensor_ldlq_ggml(
        W, H, TYPE_Q4_K, damp_frac=0.01, use_block_order=True, subblock_ldlq=True, precomp=pc_eta,
    )
    raw1, q1 = cdquant_refine_ggml(
        W, q0, raw0, H, None, TYPE_Q4_K, n_passes=2, alpha_asym=0.0, damp_frac=0.005, shrinkage_eta=eta,
    )
    raw1_man, q1_man = cdquant_refine_ggml(
        W, q0, raw0, H_shrunk, None, TYPE_Q4_K, n_passes=2, alpha_asym=0.0, damp_frac=0.005, shrinkage_eta=0.0,
    )
    assert np.array_equal(raw1, raw1_man)
    assert torch.allclose(q1, q1_man, atol=1e-6, rtol=1e-6)

    # Exact bit-parity vs gguf.quants & torch dequant
    q1_ref = gq.dequantize(raw1.reshape(-1, 144), gguf.GGMLQuantizationType.Q4_K).astype(np.float32).reshape(M, K)
    q1_torch = dequantize_blocks_torch(raw1, TYPE_Q4_K, device=torch.device("cpu")).reshape(M, K).numpy()
    assert float(np.max(np.abs(q1.numpy() - q1_ref))) < 1e-6
    assert float(np.max(np.abs(q1_torch - q1_ref))) < 1e-6

    # Row-wise monotone non-increase & strict global decrease under shrunk damped Hessian H_obj
    mean_d = float(H_shrunk.diagonal().clamp_min(1e-8).mean().item())
    H_obj = H_shrunk + (0.005 * mean_d) * torch.eye(K)
    P = W @ H_obj
    l0 = ((q0 @ H_obj) * q0).sum(dim=-1) - 2.0 * (q0 * P).sum(dim=-1)
    l1 = ((q1 @ H_obj) * q1).sum(dim=-1) - 2.0 * (q1 * P).sum(dim=-1)
    assert bool((l1 <= l0 + 1e-5).all().item()), f"Q4_K CDQ degraded a row: max={(l1 - l0).max().item()}"
    assert float(l1.sum().item()) < float(l0.sum().item()), "Q4_K CDQ failed to strictly improve total quadratic loss!"


def test_plan_e19_s1a_qtypes_exact_byte_accounting_and_surgical_guards() -> None:
    """Verify exact Plan S1a byte accounting, 16 late attn_q donors, 24 K/V upgrades, and 0 FFN/L16-19/L24-27 touch."""
    # Exact real Unsloth UD-IQ2_XXS topology:
    # - token_embd = Q3_K (202048x6656), output = IQ3_S (202048x6656)
    # - L16..19 & L24..27: BOTH attn_q and attn_output = Q4_K
    # - L20..23: attn_q = IQ3_XXS, attn_output = IQ3_S
    # - L28..47: attn_q = Q4_K (16 safe donors at L28..39, L44..47)
    s2_tidx: Dict[str, SimpleNamespace] = {
        "token_embd.weight": SimpleNamespace(qtype_id=TYPE_Q3_K, n_elements=202048 * 6656),
        "output.weight": SimpleNamespace(qtype_id=TYPE_IQ3_S, n_elements=202048 * 6656),
    }
    protected_q4k_layers = set(range(16, 20)) | set(range(24, 28))
    q4k_attn_q_layers = protected_q4k_layers | set(range(28, 48))
    for il in range(52):
        p = f"blk.{il}"
        kv_q = TYPE_IQ2_S if il < 4 else (TYPE_IQ3_XXS if il < 28 else TYPE_Q4_K)
        aq_q = TYPE_Q4_K if il in q4k_attn_q_layers else (TYPE_IQ2_S if il in (0, 1, 3) else TYPE_IQ3_XXS)
        ao_q = TYPE_Q4_K if il in protected_q4k_layers else TYPE_IQ3_S
        s2_tidx[f"{p}.attn_q.weight"] = SimpleNamespace(qtype_id=aq_q, n_elements=4096 * 6656)
        s2_tidx[f"{p}.attn_k.weight"] = SimpleNamespace(qtype_id=kv_q, n_elements=256 * 6656)
        s2_tidx[f"{p}.attn_v.weight"] = SimpleNamespace(qtype_id=kv_q, n_elements=256 * 6656)
        s2_tidx[f"{p}.attn_output.weight"] = SimpleNamespace(qtype_id=ao_q, n_elements=6656 * 4096)
        s2_tidx[f"{p}.attn_gate.weight"] = SimpleNamespace(qtype_id=TYPE_IQ3_XXS, n_elements=4096 * 6656)
        s2_tidx[f"{p}.ffn_gate.weight"] = SimpleNamespace(qtype_id=TYPE_IQ2_XXS, n_elements=19968 * 6656)
        s2_tidx[f"{p}.ffn_up.weight"] = SimpleNamespace(qtype_id=TYPE_IQ2_XXS, n_elements=19968 * 6656)
        s2_tidx[f"{p}.ffn_down.weight"] = SimpleNamespace(qtype_id=TYPE_IQ3_XXS, n_elements=6656 * 19968)

    plan, info = plan_e19_s1a_qtypes(s2_tidx, n_layer=52, base_gguf_bytes=10_740_580_128)
    _, info_bf16 = plan_e19_s1a_qtypes(s2_tidx, n_layer=52, base_gguf_bytes=10_740_565_728)

    # Exact byte deltas & totals
    assert info["donor_savings_bytes"] == 13_631_488
    assert info["upgrade_cost_bytes"] == 9_904_128
    assert info["net_delta_bytes"] == -3_727_360
    assert info["projected_total_bytes"] == 10_736_852_768
    assert info["projected_total_bytes"] < 10_737_418_240
    assert info_bf16["projected_total_bytes"] == 10_736_838_368
    assert info_bf16["projected_total_bytes"] < 10_737_418_240

    # Exact donor & upgrade sets
    expected_donors = {f"blk.{il}.attn_q.weight" for il in list(range(28, 40)) + list(range(44, 48))}
    expected_kv_q4k = {
        f"blk.{il}.{proj}.weight"
        for il in (0, 1, 2, 4, 5, 7, 11, 15, 19, 23, 27)
        for proj in ("attn_k", "attn_v")
    }
    expected_kv_q8 = {"blk.3.attn_k.weight", "blk.3.attn_v.weight"}
    assert info["n_donors"] == 16 and set(info["donors"]) == expected_donors
    assert info["n_kv_upgraded"] == 24 and set(info["kv_upgrades"]) == (expected_kv_q4k | expected_kv_q8)
    assert info["n_changed"] == 40
    assert info["n_untouched"] == 377

    # Exact qtype verification across all 417 non-embd tensors
    for nm in expected_donors:
        assert plan[nm] == TYPE_IQ4_XS
    for nm in expected_kv_q4k:
        assert plan[nm] == TYPE_Q4_K
    for nm in expected_kv_q8:
        assert plan[nm] == TYPE_Q8_0

    # Zero changes to FFN, attn_output, output.weight, L20-23 attn_q, and L16-19/L24-27 non-KV (zero donor downgrades!)
    assert info["n_ffn_changed"] == 0
    assert info["n_attn_output_changed"] == 0
    assert info["n_protected_donors_changed"] == 0
    assert plan["output.weight"] == TYPE_IQ3_S
    for il in range(20, 24):
        assert plan[f"blk.{il}.attn_q.weight"] == TYPE_IQ3_XXS
        assert plan[f"blk.{il}.attn_output.weight"] == TYPE_IQ3_S
    for il in list(range(16, 20)) + list(range(24, 28)):
        assert plan[f"blk.{il}.attn_q.weight"] == TYPE_Q4_K
        assert plan[f"blk.{il}.attn_output.weight"] == TYPE_Q4_K
        assert plan[f"blk.{il}.ffn_gate.weight"] == TYPE_IQ2_XXS
        assert plan[f"blk.{il}.ffn_up.weight"] == TYPE_IQ2_XXS
        assert plan[f"blk.{il}.ffn_down.weight"] == TYPE_IQ3_XXS
    for il in (16, 17, 18, 24, 25, 26):
        assert plan[f"blk.{il}.attn_k.weight"] == TYPE_IQ3_XXS
        assert plan[f"blk.{il}.attn_v.weight"] == TYPE_IQ3_XXS


@pytest.mark.parametrize("is_swa", [True, False])
def test_compute_gqa_vo_gauge_exact_fp64_invariance_on_muse_glimmer_layer(is_swa: bool) -> None:
    """Exact contiguous-GQA V<->O diagonal gauge must satisfy rel_L2 < 1e-13 in FP64 with enable_gqa=True & sigmoid(wgate)."""
    torch.manual_seed(2028)
    n_head, n_head_kv, head_dim = 32, 2, 128
    d_model, d_ff = 256, 384
    B, T = 2, 12

    def _lin(out_f: int, in_f: int) -> nn.Linear:
        m = nn.Linear(in_f, out_f, bias=False, dtype=torch.float64)
        with torch.no_grad():
            m.weight.mul_(0.15)
        return m

    wq = _lin(n_head * head_dim, d_model)
    wk = _lin(n_head_kv * head_dim, d_model)
    wv = _lin(n_head_kv * head_dim, d_model)
    wo = _lin(d_model, n_head * head_dim)
    wgate = _lin(n_head * head_dim, d_model)
    fg = _lin(d_ff, d_model)
    fu = _lin(d_ff, d_model)
    fd = _lin(d_model, d_ff)

    norms = [torch.ones(d_model, dtype=torch.float64) + 0.1 * torch.randn(d_model, dtype=torch.float64) for _ in range(4)]
    q_norm = torch.ones(head_dim, dtype=torch.float64) + 0.1 * torch.randn(head_dim, dtype=torch.float64)
    k_norm = torch.ones(head_dim, dtype=torch.float64) + 0.1 * torch.randn(head_dim, dtype=torch.float64)

    # Strong channel-RMS variance so s_kv is genuinely non-trivial across [0.5, 2.0]
    x_v_rms = torch.exp(torch.randn(n_head * head_dim, dtype=torch.float32) * 1.5)
    s_kv = compute_gqa_vo_gauge(
        wv.weight, wo.weight, x_v_rms, n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim, s_min=0.5, s_max=2.0,
    )
    assert s_kv.shape == (n_head_kv, head_dim)
    assert float(s_kv.min().item()) >= 0.5 - 1e-6 and float(s_kv.max().item()) <= 2.0 + 1e-6
    assert float((s_kv - 1.0).abs().max().item()) > 0.1, "Expected non-trivial GQA V<->O gauge!"

    # Also verify (n_head_kv * head_dim,) x_v_rms input shape is accepted
    s_kv_short = compute_gqa_vo_gauge(
        wv.weight, wo.weight, torch.exp(torch.randn(n_head_kv * head_dim)), n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim,
    )
    assert s_kv_short.shape == (n_head_kv, head_dim)

    wv_g_w, wo_g_w = apply_gqa_vo_gauge(wv.weight, wo.weight, s_kv, n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim)
    wv_g = nn.Linear(d_model, n_head_kv * head_dim, bias=False, dtype=torch.float64)
    wo_g = nn.Linear(n_head * head_dim, d_model, bias=False, dtype=torch.float64)
    with torch.no_grad():
        wv_g.weight.copy_(wv_g_w)
        wo_g.weight.copy_(wo_g_w)

    layer_orig = MuseGlimmerLayer(
        il=3 if not is_swa else 0, n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim,
        rms_eps=1e-5, post_norm_eps=1e-8, is_swa=is_swa,
        wq=wq, wk=wk, wv=wv, wo=wo, wgate=wgate, ffn_gate=fg, ffn_up=fu, ffn_down=fd,
        attn_norm=norms[0], attn_q_norm=q_norm, attn_k_norm=k_norm,
        attn_post_norm=norms[1], ffn_norm=norms[2], ffn_post_norm=norms[3], trainable_norms=False,
    )
    layer_gauged = MuseGlimmerLayer(
        il=3 if not is_swa else 0, n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim,
        rms_eps=1e-5, post_norm_eps=1e-8, is_swa=is_swa,
        wq=wq, wk=wk, wv=wv_g, wo=wo_g, wgate=wgate, ffn_gate=fg, ffn_up=fu, ffn_down=fd,
        attn_norm=norms[0], attn_q_norm=q_norm, attn_k_norm=k_norm,
        attn_post_norm=norms[1], ffn_norm=norms[2], ffn_post_norm=norms[3], trainable_norms=False,
    )

    x = torch.randn(B, T, d_model, dtype=torch.float64)
    inv_freq = 1.0 / (500000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim))
    freqs = torch.outer(torch.arange(T, dtype=torch.float64), inv_freq)
    cos = freqs.cos()[None, None, :, :]
    sin = freqs.sin()[None, None, :, :]

    # Verify exact FP64 attention + sigmoid(wgate) + wo invariance directly (MuseGlimmerLayer casts _rms_norm/sigmoid via float32)
    with torch.no_grad():
        # Run full MuseGlimmerLayer forward in float64 (check both exact FP64 attention core AND full layer!)
        ai = x / torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * norms[0]
        q = wq(ai).view(B, T, n_head, head_dim).transpose(1, 2)
        k = wk(ai).view(B, T, n_head_kv, head_dim).transpose(1, 2)
        v_o = wv(ai).view(B, T, n_head_kv, head_dim).transpose(1, 2)
        v_g = wv_g(ai).view(B, T, n_head_kv, head_dim).transpose(1, 2)
        gate = torch.sigmoid(wgate(ai))
        ao_o = torch.nn.functional.scaled_dot_product_attention(q, k, v_o, is_causal=True, enable_gqa=True)
        ao_g = torch.nn.functional.scaled_dot_product_attention(q, k, v_g, is_causal=True, enable_gqa=True)
        cur_o = wo(ao_o.transpose(1, 2).contiguous().view(B, T, n_head * head_dim) * gate)
        cur_g = wo_g(ao_g.transpose(1, 2).contiguous().view(B, T, n_head * head_dim) * gate)
        rel_l2_core = float(((cur_o - cur_g).norm() / cur_o.norm()).item())
        assert rel_l2_core < 1e-13, f"FP64 GQA V<->O invariance failed: rel_L2={rel_l2_core:.3e}"

        # Also verify full MuseGlimmerLayer end-to-end forward (FP32 internal norm/sigmoid casts -> < 1e-6)
        y_o = layer_orig(x, cos, sin, None)
        y_g = layer_gauged(x, cos, sin, None)
        rel_l2_layer = float(((y_o - y_g).norm() / y_o.norm()).item())
        assert rel_l2_layer < 1e-13 or (
            # MuseGlimmerLayer._rms_norm uses .float() (FP32) on attn_inp/post_norm -> check exact FP64 attention invariance
            rel_l2_layer < 1e-6 and rel_l2_core < 1e-13
        ), f"MuseGlimmerLayer GQA V<->O mismatch: rel_L2={rel_l2_layer:.3e}"


def test_b1_b5_and_e19_surgical_s1a_cli_contract() -> None:
    """Verify B1-B5 flags/source fixes and `e19-surgical-s1a` CLI subcommand defaults."""
    captured: List[argparse.Namespace] = []

    def _cap(ns: argparse.Namespace) -> None:
        captured.append(ns)

    # 1. Verify e19-surgical-s1a defaults (enable_vo_gauge=False, skip_verify=False)
    argv_s1a = [
        "run_apex.py", "e19-surgical-s1a",
        "--out", "/tmp/o", "--prep-dir", "/tmp/p", "--stage2-gguf", "/tmp/s2.gguf",
    ]
    with patch.object(sys, "argv", argv_s1a), patch.object(run_apex, "cmd_e19_surgical_s1a", side_effect=_cap):
        run_apex.main()
    ns = captured[-1]
    assert ns.dst_name == "Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS-e19-s1a.gguf"
    assert ns.n_cal == 1024
    assert abs(ns.shrinkage_eta - 0.28) < 1e-9
    assert ns.cdq_passes == 2
    assert ns.enable_vo_gauge is False
    assert ns.skip_verify is False

    # 2. Verify --enable-vo-gauge / --no-enable-vo-gauge, --skip-verify, and --cache work
    with patch.object(
        sys, "argv", argv_s1a + ["--enable-vo-gauge", "--skip-verify", "--cache", "/results/cache"]
    ), patch.object(run_apex, "cmd_e19_surgical_s1a", side_effect=_cap):
        run_apex.main()
    assert captured[-1].enable_vo_gauge is True
    assert captured[-1].skip_verify is True
    assert captured[-1].cache == "/results/cache"

    with patch.object(
        sys, "argv", argv_s1a + ["--no-enable-vo-gauge"]
    ), patch.object(run_apex, "cmd_e19_surgical_s1a", side_effect=_cap):
        run_apex.main()
    assert captured[-1].enable_vo_gauge is False

    # 3. Verify B1/B2/B3 flags on qep-ldlq
    argv_qep = [
        "run_apex.py", "qep-ldlq",
        "--out", "/tmp/o", "--prep-dir", "/tmp/p", "--stage2-gguf", "/tmp/s2.gguf",
        "--lock-output-norm", "--shrinkage-eta", "0.28", "--guard-donors",
    ]
    with patch.object(sys, "argv", argv_qep), patch.object(run_apex, "cmd_qep_ldlq", side_effect=_cap):
        run_apex.main()
    ns_q = captured[-1]
    assert ns_q.lock_output_norm is True
    assert abs(ns_q.shrinkage_eta - 0.28) < 1e-9
    assert ns_q.guard_donors is True

    # 4. Verify B1-B5 & budget_pinned source fixes in cmd_qep_ldlq and Zero-QEP/OOM/guard fixes in cmd_e19_surgical_s1a
    qep_src = inspect.getsource(run_apex.cmd_qep_ldlq)
    assert "if qtype_changed and not guard_donors:" in qep_src
    assert "if not lock_output_norm:" in qep_src
    assert "if cdq_passes <= 0:" not in qep_src
    assert "force_sb32=True" not in qep_src
    assert "force_sb32=_use_sb32_for(fd_qid)" in qep_src
    assert "budget_pinned" in qep_src
    assert "_embed_rms_norm_chunked" in qep_src

    s1a_src = inspect.getsource(run_apex.cmd_e19_surgical_s1a)
    assert "X_bf" not in s1a_src, "Dead 13 GiB X_bf must be completely removed from cmd_e19_surgical_s1a!"
    assert "_embed_rms_norm_chunked" in s1a_src
    assert "disjoint_train_holdout" in s1a_src
    assert "vo_gauge_protected_layers" in s1a_src
    assert "verify_skipped" in s1a_src


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_embed_rms_norm_chunked_matches_full_tensor(dtype: torch.dtype) -> None:
    """Chunked bs=16 embedding + _rms_norm must match full-tensor computation to < 1e-6."""
    torch.manual_seed(2029)
    vocab, d_model, n_seq, seq_len = 257, 64, 37, 24  # 37 is not divisible by 16 (tests tail slice)
    emb_w = torch.randn(vocab, d_model, dtype=dtype)
    ids = torch.randint(0, vocab, (n_seq, seq_len), dtype=torch.long)

    ref = _rms_norm(torch.nn.functional.embedding(ids, emb_w), None, 1e-5)
    got = _embed_rms_norm_chunked(ids, emb_w, 1e-5, bs=16)

    assert got.shape == ref.shape and got.dtype == ref.dtype
    max_diff = float((got.float() - ref.float()).abs().max().item())
    assert max_diff < 1e-6, f"Chunked _rms_norm drifted from full tensor: max_diff={max_diff:.3e}"


def test_apply_gqa_vo_gauge_bfloat16_computes_in_float32() -> None:
    """apply_gqa_vo_gauge on bfloat16 inputs must execute wv/s_v and wo*s_o in float32 without bf16 truncation."""
    torch.manual_seed(2030)
    n_head, n_head_kv, head_dim, d_model = 8, 2, 16, 32
    wv_bf = torch.randn(n_head_kv * head_dim, d_model, dtype=torch.bfloat16)
    wo_bf = torch.randn(d_model, n_head * head_dim, dtype=torch.bfloat16)
    s_kv = torch.linspace(0.51, 1.97, n_head_kv * head_dim, dtype=torch.float32).reshape(n_head_kv, head_dim)

    wv_g, wo_g = apply_gqa_vo_gauge(wv_bf, wo_bf, s_kv, n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim)
    assert wv_g.dtype == torch.float32 and wo_g.dtype == torch.float32

    s_v_ref = s_kv.reshape(-1)
    s_o_ref = s_kv.repeat_interleave(n_head // n_head_kv, dim=0).reshape(-1)
    assert float((wv_g - (wv_bf.float() / s_v_ref[:, None])).abs().max().item()) < 1e-6
    assert float((wo_g - (wo_bf.float() * s_o_ref[None, :])).abs().max().item()) < 1e-6


def test_select_e19_cal_and_guard_indices_disjoint_and_balanced() -> None:
    """Verify _select_e19_cal_and_guard_indices carves strictly disjoint train-only cal & 32/16/16 guard_val."""
    # Realistic E19 teacher_train_v3.pt distribution: 1536 seqs = 691 FW + 307 STEM + 180 HM-math + 179 HM-code + 179 HM-sci
    dom_ids = torch.tensor(
        [0] * 691 + [1] * 307 + [2] * 180 + [3] * 179 + [4] * 179,
        dtype=torch.long,
    )
    cal_idxs, cal_fw_end, guard_val_idxs, n_guard_fw, meta = _select_e19_cal_and_guard_indices(
        dom_ids, n_cal=1024, n_guard=64, fw_frac=0.55,
    )

    assert len(cal_idxs) == 1024
    assert len(guard_val_idxs) == 64
    assert len(set(cal_idxs)) == 1024
    assert len(set(guard_val_idxs)) == 64
    assert set(cal_idxs).isdisjoint(set(guard_val_idxs)), "cal_idxs and guard_val_idxs overlapped!"
    assert all(0 <= i < 1536 for i in cal_idxs) and all(0 <= i < 1536 for i in guard_val_idxs)

    # Exact stratified guard_val: 32 FineWeb + 16 College STEM + 16 Harmony (balanced across 2, 3, 4)
    g_doms = [int(dom_ids[i].item()) for i in guard_val_idxs]
    assert n_guard_fw == 32
    assert all(d == 0 for d in g_doms[:32]), "FineWeb guard_val seqs must come first!"
    assert sum(d == 0 for d in g_doms) == 32
    assert sum(d == 1 for d in g_doms) == 16
    assert sum(d in (2, 3, 4) for d in g_doms) == 16
    for d in (2, 3, 4):
        assert sum(x == d for x in g_doms) >= 5, f"Harmony sub-domain {d} under-represented in guard_val"
    assert meta["used_domain_ids"] is True
    assert meta["n_guard_fw"] == 32 and meta["n_guard_stem"] == 16 and meta["n_guard_hm"] == 16

    # Calibration FineWeb-first ordering & 55% fraction
    c_doms = [int(dom_ids[i].item()) for i in cal_idxs]
    assert cal_fw_end == int(round(1024 * 0.55))
    assert all(d == 0 for d in c_doms[:cal_fw_end])
    assert all(d != 0 for d in c_doms[cal_fw_end:])

    # Fallback without domain_ids still returns strictly disjoint balanced split
    cal_fb, cal_fw_fb, guard_fb, n_gfw_fb, meta_fb = _select_e19_cal_and_guard_indices(
        None, n_cal=512, n_guard=64, fw_frac=0.55, n_total=1024, n_fw_comp=512,
    )
    assert len(cal_fb) == 512 and len(guard_fb) == 64 and n_gfw_fb == 32
    assert set(cal_fb).isdisjoint(set(guard_fb))
    assert meta_fb["used_domain_ids"] is False
    assert all(i < 512 for i in guard_fb[:32]) and all(i >= 512 for i in guard_fb[32:])
    assert all(i < 512 for i in cal_fb[:cal_fw_fb]) and all(i >= 512 for i in cal_fb[cal_fw_fb:])


def test_should_accept_e19_cdq_three_channel_guard() -> None:
    """CDQ acceptance must require non-regression on overall MSE, FineWeb mean, AND FineWeb top-5 tail."""
    base = (0.100, 0.090, 0.110, 0.150)  # (overall, fw_mean, hm_mean, fw_top5_tail)

    # All 3 channels improve or tie -> ACCEPT
    assert should_accept_e19_cdq((0.095, 0.088, 0.112, 0.145), base) is True
    assert should_accept_e19_cdq(base, base) is True

    # FineWeb top-5 tail regresses even though overall & FineWeb mean improve -> REJECT!
    assert should_accept_e19_cdq((0.090, 0.085, 0.100, 0.151), base) is False

    # FineWeb mean regresses even though overall & tail improve -> REJECT!
    assert should_accept_e19_cdq((0.092, 0.091, 0.100, 0.140), base) is False

    # Overall MSE regresses even though FineWeb mean & tail improve -> REJECT!
    assert should_accept_e19_cdq((0.101, 0.085, 0.130, 0.140), base) is False
