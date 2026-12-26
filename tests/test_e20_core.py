"""Fast CPU unit tests for E20 Stage 2 (Plan S2-ZeroNoPE / A1-Minimal / 4-channel CDQ guard)
and E20 Stage 3 Core Engine (R2A loss, scale-invariant margin, Huber beta floor, post-teacher
copying mask, decoupled norm prox, relative 5-domain G7/Polyak gates, stratified batching).
"""

from __future__ import annotations

import argparse
import inspect
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from nagi_quant import run_apex
from nagi_quant.e20_core import (
    DOMAIN_ID_TO_NAME,
    DOMAIN_NAME_TO_ID,
    DOMAIN_ORDER,
    UNSLOTH_VAL128_BETA_FLOORS,
    apply_decoupled_norm_prox_and_clamp,
    build_stratified_batch_order,
    check_e20_kill_gates,
    cmd_e20_tail_opkl,
    compute_post_teacher_copy_mask,
    e20_loss_and_metrics,
    load_and_merge_e20_datasets,
    partition_e20_params,
    polyak_accepts_e20,
    register_e20_tail_opkl_parser,
)
from nagi_quant.post_rco_codecs import (
    TYPE_IQ2_S,
    TYPE_IQ2_XXS,
    TYPE_IQ3_S,
    TYPE_IQ3_XXS,
    TYPE_IQ4_XS,
    TYPE_Q3_K,
    TYPE_Q4_K,
    TYPE_Q8_0,
)
from nagi_quant.run_apex import (
    plan_e20_a1_minimal_qtypes,
    plan_e20_s2_zeronope_qtypes,
    should_accept_e20_cdq,
)


def _make_unsloth_topology() -> Dict[str, SimpleNamespace]:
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
    return s2_tidx


def test_e20_plan_s2_zeronope_and_a1_minimal_exact_bytes() -> None:
    s2_tidx = _make_unsloth_topology()

    plan_s2, info_s2 = plan_e20_s2_zeronope_qtypes(s2_tidx, n_layer=52, base_gguf_bytes=10_740_580_128)
    assert info_s2["donor_savings_bytes"] == 10_223_616
    assert info_s2["upgrade_cost_bytes"] == 6_363_136
    assert info_s2["net_delta_bytes"] == -3_860_480
    assert info_s2["projected_total_bytes"] == 10_736_719_648
    assert info_s2["margin_bytes"] == 698_592
    assert info_s2["projected_total_bytes"] < 10_737_418_240
    assert info_s2["n_donors"] == 12
    assert info_s2["n_kv_upgraded"] == 18
    assert info_s2["n_changed"] == 30
    assert info_s2["n_untouched"] == 387
    assert info_s2["n_nope_attn_q_changed"] == 0
    assert info_s2["kv_q8_tensors"] == []

    expected_donors_s2 = {f"blk.{il}.attn_q.weight" for il in (28, 29, 30, 32, 33, 34, 36, 37, 38, 44, 45, 46)}
    expected_kv_s2 = {
        f"blk.{il}.{proj}.weight"
        for il in (0, 1, 2, 3, 4, 5, 7, 11, 15)
        for proj in ("attn_k", "attn_v")
    }
    assert set(info_s2["donors"]) == expected_donors_s2
    assert set(info_s2["kv_upgrades"]) == expected_kv_s2
    for nm in expected_donors_s2:
        assert plan_s2[nm] == TYPE_IQ4_XS
    for nm in expected_kv_s2:
        assert plan_s2[nm] == TYPE_Q4_K
        assert plan_s2[nm] != TYPE_Q8_0
    # Late Global NoPE L31, L35, L39, L47 MUST remain untouched at Q4_K!
    for il in (31, 35, 39, 47):
        assert plan_s2[f"blk.{il}.attn_q.weight"] == TYPE_Q4_K
        assert f"blk.{il}.attn_q.weight" not in info_s2["changed_tensors"]

    plan_a1, info_a1 = plan_e20_a1_minimal_qtypes(s2_tidx, n_layer=52, base_gguf_bytes=10_740_580_128)
    assert info_a1["donor_savings_bytes"] == 3_407_872
    assert info_a1["upgrade_cost_bytes"] == 0
    assert info_a1["net_delta_bytes"] == -3_407_872
    assert info_a1["projected_total_bytes"] == 10_737_172_256
    assert info_a1["margin_bytes"] == 245_984
    assert info_a1["projected_total_bytes"] < 10_737_418_240
    assert info_a1["n_donors"] == 4
    assert info_a1["n_kv_upgraded"] == 0
    assert info_a1["n_changed"] == 4
    assert info_a1["n_untouched"] == 413
    assert set(info_a1["donors"]) == {f"blk.{il}.attn_q.weight" for il in (45, 38, 44, 30)}
    for il in (31, 35, 39, 47):
        assert plan_a1[f"blk.{il}.attn_q.weight"] == TYPE_Q4_K

    # Also verify tuple-style tensor_info input works seamlessly
    tuple_tidx = {
        f"blk.{il}.attn_q.weight": (4096, 6656, "Q4_K")
        for il in (28, 29, 30, 32, 33, 34, 36, 37, 38, 44, 45, 46, 31, 35, 39, 47)
    }
    p_tup, info_tup = plan_e20_a1_minimal_qtypes(tuple_tidx, n_layer=52, base_gguf_bytes=10_740_580_128)
    assert info_tup["projected_total_bytes"] == 10_737_172_256
    assert p_tup["blk.45.attn_q.weight"] == TYPE_IQ4_XS


def test_should_accept_e20_cdq_guards_hm_mse_and_weight_only_mse() -> None:
    ref = (0.100, 0.090, 0.110, 0.150)  # (overall, fw_mse, hm_mse, fw_top5)

    # Strict improvement across all channels -> accept
    ok, reason = should_accept_e20_cdq((0.095, 0.089, 0.109, 0.148), ref, wo_cand=0.050, wo_ref=0.052)
    assert ok is True and reason == "accept"

    # hm_mse regresses > 1.005x EVEN WHEN overall & fw_mse & fw_top5 improve -> REJECT!
    ok_hm, r_hm = should_accept_e20_cdq((0.092, 0.082, 0.1110, 0.140), ref, wo_cand=0.048, wo_ref=0.052)
    assert ok_hm is False and "hm_mse_regress" in r_hm

    # fw_mse regresses > 1.005x -> REJECT
    ok_fw, r_fw = should_accept_e20_cdq((0.095, 0.0910, 0.105, 0.145), ref)
    assert ok_fw is False and "fw_mse_regress" in r_fw

    # fw_top5 regresses > 1.010x -> REJECT
    ok_t5, r_t5 = should_accept_e20_cdq((0.095, 0.088, 0.108, 0.1520), ref)
    assert ok_t5 is False and "fw_top5_regress" in r_t5

    # overall tie (overall >= ref_overall) -> REJECT
    ok_eq, r_eq = should_accept_e20_cdq((0.100, 0.088, 0.108, 0.145), ref)
    assert ok_eq is False and "overall_no_improve" in r_eq

    # weight-only MSE regresses > 1.005x -> REJECT
    ok_wo, r_wo = should_accept_e20_cdq((0.095, 0.088, 0.108, 0.145), ref, wo_cand=0.053, wo_ref=0.052)
    assert ok_wo is False and "wo_mse_regress" in r_wo


def test_e20_surgical_s2_cli_and_memory_hygiene() -> None:
    captured: List[argparse.Namespace] = []
    argv = [
        "run_apex.py", "e20-surgical-s2",
        "--out", "/tmp/e20_s2", "--prep-dir", "/tmp/prep", "--stage2-gguf", "/tmp/s2.gguf",
        "--plan", "a1_minimal", "--skip-verify",
    ]
    with patch.object(sys, "argv", argv), patch.object(run_apex, "cmd_e20_surgical_s2", side_effect=captured.append):
        run_apex.main()
    ns = captured[-1]
    assert ns.plan == "a1_minimal"
    assert ns.skip_verify is True
    assert ns.shrinkage_eta == 0.28 and ns.cdq_passes == 2

    src = inspect.getsource(run_apex.cmd_e20_surgical_s2)
    assert "X_bf" not in src, "Dead X_bf must never exist in cmd_e20_surgical_s2!"
    assert "_embed_rms_norm_chunked" in src
    assert "should_accept_e20_cdq" in src
    assert "prewrite_expected_bytes <= max_total_bytes" in src


def test_e20_scale_invariant_margin_hinge_exact_on_flipped_tokens() -> None:
    torch.manual_seed(2026)
    B, T, V, K = 2, 12, 64, 16
    z_t = torch.randn(B, T, V) * 2.2
    probs_t = F.softmax(z_t, dim=-1)
    top_prob, top_idx = torch.topk(probs_t, k=K, dim=-1)
    tail_prob = (1.0 - top_prob.sum(dim=-1)).clamp_min(1e-7)
    z_t10 = z_t.gather(-1, top_idx[..., :10])
    top10_c = z_t10 - z_t10.mean(dim=-1, keepdim=True)

    # Deliberately construct student logits with FLIPPED top-1 on every token
    z_s = z_t.clone()
    v1 = top_idx[..., 0]
    v2 = top_idx[..., 1]
    z_v1 = z_s.gather(-1, v1.unsqueeze(-1))
    z_v2 = z_s.gather(-1, v2.unsqueeze(-1))
    z_s.scatter_(-1, v1.unsqueeze(-1), z_v2 - 1.5)
    z_s.scatter_(-1, v2.unsqueeze(-1), z_v1 + 1.5)

    # Isolate margin term: disable KL/tail/beta
    def _margin_only(beta_val: float, use_top10: bool = True) -> torch.Tensor:
        beta = torch.tensor(beta_val, requires_grad=True)
        loss, metrics = e20_loss_and_metrics(
            beta * z_s,
            top_idx,
            top_prob,
            tail_prob,
            top10_logits=top10_c if use_top10 else None,
            fkl_off_weight=0.0,
            jsd4_off_weight=0.0,
            beta_tail=0.0,
            lambda_margin=1.0,
            margin_cap=6.0,
            lambda_beta_tgt=0.0,
            lambda_beta_floor=0.0,
        )
        loss.backward()
        assert abs(float(beta.grad.item())) < 5e-6, f"d(L_margin)/d(beta) != 0: {beta.grad.item()}"
        return metrics["loss_margin"]

    lm_09 = _margin_only(0.9, use_top10=True)
    lm_11 = _margin_only(1.1, use_top10=True)
    assert float(lm_09) > 0.5, "Expected active margin loss on flipped tokens"
    assert abs(float(lm_09) - float(lm_11)) < 1e-6

    # Verify fallback (top10_logits=None) also has exact zero d(L_margin)/d(beta)
    lm_09_fb = _margin_only(0.9, use_top10=False)
    lm_11_fb = _margin_only(1.1, use_top10=False)
    assert abs(float(lm_09_fb) - float(lm_11_fb)) < 1e-5


def test_e20_loss_curvature_crushed_grad_huber_cap_copy_mask_and_pad_zero_grad() -> None:
    torch.manual_seed(77)

    # 1. Local curvature c = 1.00 sanity around p == q for BOTH off-policy and on-policy bases
    V, K = 32, 16
    z0 = torch.randn(1, 4, V, dtype=torch.float64) * 1.5
    p_full = F.softmax(z0, dim=-1)
    tp, ti = torch.topk(p_full, k=K, dim=-1)
    tl = (1.0 - tp.sum(dim=-1)).clamp_min(1e-12)
    dz = torch.randn_like(z0)
    eps = 1e-2
    z_pert = (z0 + eps * dz).float()

    # Exact FKL reference at eps
    _, m_fkl = e20_loss_and_metrics(
        z_pert, ti, tp.float(), tl.float(),
        is_on_policy=torch.tensor([False]),
        beta_tail=0.0, lambda_margin=0.0, lambda_beta_tgt=0.0, lambda_beta_floor=0.0,
    )
    loss_off, _ = e20_loss_and_metrics(
        z_pert, ti, tp.float(), tl.float(),
        is_on_policy=torch.tensor([False]),
        beta_tail=0.0, lambda_margin=0.0, lambda_beta_tgt=0.0, lambda_beta_floor=0.0,
    )
    loss_on, _ = e20_loss_and_metrics(
        z_pert, ti, tp.float(), tl.float(),
        is_on_policy=torch.tensor([True]),
        beta_tail=0.0, lambda_margin=0.0, lambda_beta_tgt=0.0, lambda_beta_floor=0.0,
    )
    fkl_ref = float(m_fkl["fkl"].item())
    assert fkl_ref > 0.0
    assert abs(float(loss_off.item()) / fkl_ref - 1.0) < 0.02, f"Off-policy curvature != 1.0: {loss_off.item()/fkl_ref}"
    assert abs(float(loss_on.item()) / fkl_ref - 1.0) < 0.02, f"On-policy curvature != 1.0: {loss_on.item()/fkl_ref}"

    # 2. Crushed-token restorative gradient (q=0.001, p=0.10): E20 blend strictly stronger than pure 4*JSD
    # Build 2-mass toy dist where token 0 has p=0.10, q=0.001
    p_vec = torch.full((1, 1, K), 0.89 / (K - 1))
    p_vec[0, 0, 0] = 0.10
    tail_v = torch.tensor([[0.01]])
    idx_v = torch.arange(K).view(1, 1, K)
    # Set student logits so softmax[0] == 0.001
    q_target = torch.full((V,), (1.0 - 0.001) / (V - 1))
    q_target[0] = 0.001
    z_crushed = torch.log(q_target).view(1, 1, V)

    z_e20 = z_crushed.clone().requires_grad_(True)
    l_e20, _ = e20_loss_and_metrics(
        z_e20, idx_v, p_vec, tail_v, is_on_policy=torch.tensor([False]),
        beta_tail=0.0, lambda_margin=0.0, lambda_beta_tgt=0.0, lambda_beta_floor=0.0,
    )
    l_e20.backward()
    g_e20 = abs(float(z_e20.grad[0, 0, 0].item()))

    z_jsd = z_crushed.clone().requires_grad_(True)
    l_jsd, _ = e20_loss_and_metrics(
        z_jsd, idx_v, p_vec, tail_v, is_on_policy=torch.tensor([False]),
        fkl_off_weight=0.0, jsd4_off_weight=1.0,
        beta_tail=0.0, lambda_margin=0.0, lambda_beta_tgt=0.0, lambda_beta_floor=0.0,
    )
    l_jsd.backward()
    g_jsd = abs(float(z_jsd.grad[0, 0, 0].item()))
    assert g_e20 > 3.0 * g_jsd, f"Expected E20 crushed-token grad ({g_e20:.5f}) >> pure 4*JSD ({g_jsd:.5f})"

    # 3. Huber-clipped beta_top10 gradient strictly capped <= 0.56 (exact 0.55) even at beta_seq = 0.50!
    z_t = torch.randn(2, 16, V) * 2.0
    pt = F.softmax(z_t, dim=-1)
    tp2, ti2 = torch.topk(pt, k=K, dim=-1)
    tl2 = (1.0 - tp2.sum(dim=-1)).clamp_min(1e-7)
    z_t10 = z_t.gather(-1, ti2[..., :10])
    t10_c = z_t10 - z_t10.mean(dim=-1, keepdim=True)

    beta_var = torch.tensor(0.50, requires_grad=True)
    loss_b, m_b = e20_loss_and_metrics(
        beta_var * z_t, ti2, tp2, tl2,
        domain_ids=torch.tensor([0, 3]),
        top10_logits=t10_c,
        fkl_off_weight=0.0, jsd4_off_weight=0.0,
        beta_tail=0.0, lambda_margin=0.0,
        lambda_beta_tgt=6.0, lambda_beta_floor=16.0, delta_beta=0.025,
    )
    loss_b.backward()
    grad_beta = abs(float(beta_var.grad.item()))
    assert abs(float(m_b["beta_top10"].item()) - 0.50) < 1e-4
    assert 0.54 <= grad_beta <= 0.56, f"Expected Huber beta grad ~= 0.55, got {grad_beta}"

    # 4. Post-teacher copying zero-mask zeroes repeating top_prob > 0.70 ONLY on is_on_policy == 1
    # Sequence length T=20; token id 5 repeats at positions 10, 12, 14, 16, 17 -> at t=17, last 4 prefix is [14,15,16,17]
    # and count of 5 in last 16 prefix [2..17] is 5 >= 3!
    T_cp = 20
    inp = torch.arange(T_cp + 1).unsqueeze(0).repeat(2, 1)  # shape (2, 21)
    inp[:, [10, 12, 14, 16, 17]] = 5
    top1_ids = torch.full((2, T_cp), 7, dtype=torch.long)
    top1_ids[:, 17] = 5  # repeating token in recent-4 AND count>=3 in hist-16
    top1_ids[:, 18] = 5  # also in recent-4 ([15,16,17,18]) and count>=3 in hist-16
    top1_p = torch.full((2, T_cp), 0.40)
    top1_p[:, 17] = 0.85  # > 0.70 -> MUST mask on seq 1 (on-policy), MUST NOT mask on seq 0 (off-policy)
    top1_p[:, 18] = 0.65  # <= 0.70 -> MUST NOT mask even on on-policy!

    cmask = compute_post_teacher_copy_mask(top1_ids, top1_p, inp, torch.tensor([False, True]))
    assert bool(cmask[0].any().item()) is False, "Off-policy sequence must NEVER be copy-masked!"
    assert bool(cmask[1, 17].item()) is True, "On-policy repeating high-prob token must be copy-masked!"
    assert bool(cmask[1, 18].item()) is False, "Token with top_prob <= 0.70 must NOT be copy-masked!"

    # Verify zero gradient on copy-masked token when beta loss is disabled
    z_cp = torch.randn(2, T_cp, V, requires_grad=True)
    ti_cp = torch.arange(K).view(1, 1, K).expand(2, T_cp, K).clone()
    ti_cp[:, :, 0] = top1_ids
    # Ensure no duplicate index in top_idx row
    ti_cp[:, :, 5] = K
    ti_cp[:, :, 7] = K + 1
    tp_cp = torch.full((2, T_cp, K), 0.10 / (K - 1))
    tp_cp[:, :, 0] = top1_p
    tl_cp = (1.0 - tp_cp.sum(dim=-1)).clamp_min(1e-5)
    l_cp, m_cp = e20_loss_and_metrics(
        z_cp, ti_cp, tp_cp, tl_cp,
        is_on_policy=torch.tensor([False, True]),
        input_ids=inp,
        lambda_beta_tgt=0.0, lambda_beta_floor=0.0,
    )
    l_cp.backward()
    assert float(z_cp.grad[1, 17].abs().max().item()) == 0.0, "Copy-masked on-policy token must have exact 0 grad!"
    assert float(z_cp.grad[0, 17].abs().max().item()) > 0.0, "Off-policy token at same position must keep non-zero grad!"
    assert float(m_cp["copy_masked_frac"].item()) > 0.0

    # 5. valid_mask == 0 pad tokens produce EXACT ZERO gradient (even with full E20 loss including beta!)
    z_pad = torch.randn(2, 16, V, requires_grad=True)
    vm = torch.ones((2, 16), dtype=torch.bool)
    vm[0, 10:] = False
    vm[1, 12:] = False
    l_pad, _ = e20_loss_and_metrics(
        z_pad, ti2, tp2, tl2,
        valid_mask=vm,
        is_on_policy=torch.tensor([False, True]),
        domain_ids=torch.tensor([0, 2]),
        top10_logits=t10_c,
    )
    assert torch.isfinite(l_pad)
    l_pad.backward()
    assert torch.isfinite(z_pad.grad).all()
    assert float(z_pad.grad[0, 10:].abs().max().item()) == 0.0
    assert float(z_pad.grad[1, 12:].abs().max().item()) == 0.0
    assert float(z_pad.grad[0, :10].abs().sum().item()) > 0.0
    assert float(z_pad.grad[1, :12].abs().sum().item()) > 0.0

    # 6. Degenerate all-pad batch must still be finite (zero NaN/Inf)
    z_allpad = torch.randn(2, 16, V, requires_grad=True)
    l_ap, _ = e20_loss_and_metrics(
        z_allpad, ti2, tp2, tl2, valid_mask=torch.zeros((2, 16), dtype=torch.bool), top10_logits=t10_c,
    )
    assert torch.isfinite(l_ap)
    l_ap.backward()
    assert torch.isfinite(z_allpad.grad).all()
    assert float(z_allpad.grad.abs().max().item()) == 0.0


def test_apply_decoupled_norm_prox_and_clamp_enforces_2pct_drift_ceiling() -> None:
    p0 = torch.tensor([1.0, 2.5, -0.5, 0.01, -0.02], dtype=torch.float32)
    p = nn.Parameter(torch.tensor([1.30, 2.00, -0.70, 0.25, -0.25], dtype=torch.float32))
    apply_decoupled_norm_prox_and_clamp([p], [p0], lr_norm=1.5e-5, wd_prox=50.0, max_rel_drift=0.02)

    expected_bound = 0.02 * p0.abs().clamp_min(0.1)
    diff = (p.detach() - p0).abs()
    assert bool((diff <= expected_bound + 1e-6).all().item()), f"Drift exceeded 2% bound: {diff} vs {expected_bound}"

    # Verify proximal pull strictly shrinks a small in-bounds perturbation toward p0
    p_small = nn.Parameter(p0 + 0.001)
    apply_decoupled_norm_prox_and_clamp([p_small], [p0], lr_norm=1e-3, wd_prox=50.0, max_rel_drift=0.02)
    assert torch.allclose(p_small.detach() - p0, torch.full_like(p0, 0.001 * (1.0 - 0.05)), atol=1e-6)


def test_check_e20_kill_gates_relative_5domain_beta_and_g8_hard_smoke() -> None:
    def _make_val128(scale: float = 1.0, betas: Dict[str, float] | None = None) -> Dict[str, Any]:
        b = betas if betas is not None else dict(UNSLOTH_VAL128_BETA_FLOORS)
        return {
            "channels": {
                "fineweb": {"n_seqs": 48, "kl": 0.14 * scale, "p99": 1.4 * scale, "max": 8.0 * scale, "frac_gt1": 0.025 * scale, "margin": 0.05 * scale, "beta_top10": b["fineweb"]},
                "college_stem": {"n_seqs": 32, "kl": 0.15 * scale, "p99": 1.5 * scale, "beta_top10": b["college_stem"]},
                "harmony_math": {"n_seqs": 16, "kl": 0.12 * scale, "beta_top10": b["harmony_math"]},
                "harmony_code": {"n_seqs": 16, "kl": 0.11 * scale, "beta_top10": b["harmony_code"]},
                "harmony_sci_chat": {"n_seqs": 16, "kl": 0.13 * scale, "beta_top10": b["harmony_sci_chat"]},
            },
            "fw_kl": 0.14 * scale,
            "fw_p99": 1.4 * scale,
            "fw_max": 8.0 * scale,
            "fw_frac_gt1": 0.025 * scale,
            "fw_margin": 0.05 * scale,
            "stem_kl": 0.15 * scale,
            "stem_p99": 1.5 * scale,
            "math_kl": 0.12 * scale,
            "code_kl": 0.11 * scale,
            "sci_kl": 0.13 * scale,
            "ctrl_clean_kl": 0.08 * scale,
            "ctrl_tokens_eval": 120,
            "beta_top10_fw": b["fineweb"],
            "beta_top10_stem": b["college_stem"],
        }

    u_val = _make_val128(1.0, UNSLOTH_VAL128_BETA_FLOORS)
    # Realistic E20 metrics where beta_fw = 0.974 (< 0.992 from old broken E19 gate!) MUST PASS!
    cand_betas = {
        "fineweb": 0.97400,
        "college_stem": 0.98400,
        "harmony_math": 0.96850,
        "harmony_code": 0.97550,
        "harmony_sci_chat": 0.95400,
    }
    cand = _make_val128(0.84, cand_betas)
    verify_ok = {"top1_matches": 3, "total": 3, "max_lp_diff": 0.012}
    smoke_ok = {"total_loops": 0, "total_truncs": 0, "pass": True}

    passed, rep = check_e20_kill_gates(cand, u_val, verify_ok, smoke_ok, gguf_bytes=10_736_719_648, output_norm_ratio=1.0002)
    assert passed is True, f"Expected realistic E20 candidate to pass: {rep}"
    assert rep["n_passed"] == 8 and rep["failed_gates"] == []

    # harmony_code beta_top10 drops -0.005 below Unsloth -> G7 FAILS!
    bad_code_betas = {**cand_betas, "harmony_code": UNSLOTH_VAL128_BETA_FLOORS["harmony_code"] - 0.005}
    p_b, r_b = check_e20_kill_gates(_make_val128(0.84, bad_code_betas), u_val, verify_ok, smoke_ok, 10_736_719_648, 1.000)
    assert p_b is False and r_b["failed_gates"] == ["G7"]
    assert r_b["gates"]["G7"]["domains"]["harmony_code"]["passed"] is False

    # output_norm_ratio drifts > 1.002 -> G7 FAILS!
    p_n, r_n = check_e20_kill_gates(cand, u_val, verify_ok, smoke_ok, 10_736_719_648, 1.0025)
    assert p_n is False and r_n["failed_gates"] == ["G7"]

    # smoke_loops > 0 -> G8 FAILS!
    p_l, r_l = check_e20_kill_gates(cand, u_val, verify_ok, {"total_loops": 1, "total_truncs": 0, "pass": True}, 10_736_719_648, 1.000)
    assert p_l is False and r_l["failed_gates"] == ["G8"]

    # smoke pass=False -> G8 FAILS!
    p_sp, r_sp = check_e20_kill_gates(cand, u_val, verify_ok, {"total_loops": 0, "total_truncs": 0, "pass": False}, 10_736_719_648, 1.000)
    assert p_sp is False and r_sp["failed_gates"] == ["G8"]

    # max_lp_diff >= 0.05 -> G8 FAILS!
    p_lp, r_lp = check_e20_kill_gates(cand, u_val, {"top1_matches": 3, "total": 3, "max_lp_diff": 0.05}, smoke_ok, 10_736_719_648, 1.000)
    assert p_lp is False and r_lp["failed_gates"] == ["G8"]

    # gguf_bytes >= 10_737_418_240 -> G8 FAILS!
    p_sz, r_sz = check_e20_kill_gates(cand, u_val, verify_ok, smoke_ok, 10_737_418_240, 1.000)
    assert p_sz is False and r_sz["failed_gates"] == ["G8"]

    # Polyak relative 5-domain acceptance gate allows beta_fw=0.974 and blocks harmony_code drop
    vb_poly = {**cand, "composite": 0.130}
    va_good = {**cand, "composite": 0.125}
    ok_p, _ = polyak_accepts_e20(va_good, vb_poly, u_val)
    assert ok_p is True
    va_bad_code = {**_make_val128(0.84, bad_code_betas), "composite": 0.125}
    ok_pb, reason_pb = polyak_accepts_e20(va_bad_code, vb_poly, u_val)
    assert ok_pb is False and "beta_harmony_code" in reason_pb


def test_build_stratified_batch_order_covers_all_5_domains_and_onpolicy() -> None:
    # Realistic E20 mix: 1536 off-policy (5 domains) + 256 on-policy (spread across Harmony + STEM) = 1792 = 112 * 16
    dom_ids = (
        [0] * 691 + [1] * 307 + [2] * 180 + [3] * 179 + [4] * 179
        + [1] * 64 + [2] * 64 + [3] * 64 + [4] * 64
    )
    is_on = [0] * 1536 + [1] * 256
    assert len(dom_ids) == 1792

    order = build_stratified_batch_order(dom_ids, is_on, macro_bs=16, seed=42)
    assert len(order) == 1792
    assert sorted(order) == list(range(1792))

    for b in range(0, 1792, 16):
        batch = order[b : b + 16]
        batch_doms = {dom_ids[i] for i in batch}
        batch_on = sum(is_on[i] for i in batch)
        assert batch_doms == {0, 1, 2, 3, 4}, f"Batch {b//16} missing domains: {batch_doms}"
        assert 2 <= batch_on <= 3, f"Batch {b//16} unbalanced on-policy count: {batch_on}"


def test_partition_e20_params_freezes_qk_and_output_norms_and_dataset_varlen_merge(tmp_path: Path) -> None:
    # 1. Verify exact 52-layer norm freeze partition: 104 QK norms + 1 output_norm frozen, 208 pre/post RMSNorms trainable
    n_layer = 52
    norm_map: Dict[str, nn.Parameter] = {"output_norm.weight": nn.Parameter(torch.ones(8))}
    for il in range(n_layer):
        p = f"blk.{il}"
        for k in ("attn_norm", "attn_q_norm", "attn_k_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"):
            norm_map[f"{p}.{k}.weight"] = nn.Parameter(torch.ones(8))

    lin_map = {
        "output.weight": SimpleNamespace(d_mult=nn.Parameter(torch.ones(4)), sc=nn.Parameter(torch.ones(4)), ls=nn.Parameter(torch.ones(4))),
        "blk.0.ffn_down.weight": SimpleNamespace(d_mult=nn.Parameter(torch.ones(4)), ls=nn.Parameter(torch.ones(4))),
        "blk.51.attn_k.weight": SimpleNamespace(d_mult=nn.Parameter(torch.ones(4)), dmin_mult=nn.Parameter(torch.ones(4))),
    }
    mock_model = SimpleNamespace(
        n_layer=n_layer,
        tok_embd=torch.ones(8, 8, requires_grad=True),
        gguf_norm_map=norm_map,
        gguf_linear_map=lin_map,
    )
    scales, norms, iq_sub, meta = partition_e20_params(mock_model)
    assert meta["n_frozen_qk_norms"] == 104
    assert meta["n_frozen_output_norms"] == 1
    assert meta["n_trainable_norms"] == 208
    assert len(norms) == 208
    assert len(scales) == 3  # blk.0 d_mult + blk.51 d_mult + dmin_mult
    assert [nm for nm, _ in iq_sub] == ["blk.0.ffn_down.weight"]
    assert not mock_model.tok_embd.requires_grad
    assert not norm_map["output_norm.weight"].requires_grad
    assert not lin_map["output.weight"].d_mult.requires_grad
    assert not lin_map["output.weight"].sc.requires_grad
    assert not lin_map["output.weight"].ls.requires_grad
    for il in range(n_layer):
        assert not norm_map[f"blk.{il}.attn_q_norm.weight"].requires_grad
        assert not norm_map[f"blk.{il}.attn_k_norm.weight"].requires_grad
        assert norm_map[f"blk.{il}.attn_norm.weight"].requires_grad
        assert norm_map[f"blk.{il}.post_attention_norm.weight"].requires_grad
        assert norm_map[f"blk.{il}.ffn_norm.weight"].requires_grad
        assert norm_map[f"blk.{il}.post_ffw_norm.weight"].requires_grad

    # 2. Verify DOMAIN_NAME_TO_ID / DOMAIN_ID_TO_NAME match E19 prep_v3_gpu
    assert DOMAIN_NAME_TO_ID == {"fineweb": 0, "college_stem": 1, "harmony_math": 2, "harmony_code": 3, "harmony_sci_chat": 4}
    assert all(DOMAIN_ID_TO_NAME[DOMAIN_NAME_TO_ID[d]] == d for d in DOMAIN_ORDER)

    # 3. Verify variable-length dataset merge pads cleanly with exact valid_mask
    prep_d = tmp_path / "prep"
    op_d = tmp_path / "onpolicy"
    prep_d.mkdir()
    op_d.mkdir()
    torch.save({
        "input_ids": torch.randint(0, 50, (3, 12)),
        "domain_ids": torch.tensor([0, 1, 2]),
        "top_idx": torch.randint(0, 50, (3, 11, 8), dtype=torch.int32),
        "top_prob": torch.full((3, 11, 8), 0.1, dtype=torch.float16),
        "tail_prob": torch.full((3, 11), 0.2, dtype=torch.float16),
        "top10_logits": torch.randn(3, 11, 8).half(),
    }, prep_d / "teacher_train_v3.pt")
    torch.save({
        "input_ids": torch.randint(0, 50, (2, 18)),
        "domain_ids": torch.tensor([3, 4]),
        "top_idx": torch.randint(0, 50, (2, 17, 8), dtype=torch.int32),
        "top_prob": torch.full((2, 17, 8), 0.1, dtype=torch.float16),
        "tail_prob": torch.full((2, 17), 0.2, dtype=torch.float16),
        "top10_logits": torch.randn(2, 17, 8).half(),
        "seq_lens": torch.tensor([14, 18]),
    }, op_d / "teacher_train_onpolicy.pt")

    merged = load_and_merge_e20_datasets(prep_d, op_d)
    assert merged["input_ids"].shape == (5, 18)
    assert merged["valid_mask"].shape == (5, 17)
    assert bool(merged["valid_mask"][:3, :11].all().item())
    assert not bool(merged["valid_mask"][:3, 11:].any().item())
    assert bool(merged["valid_mask"][3, :13].all().item())
    assert not bool(merged["valid_mask"][3, 13:].any().item())
    assert bool(merged["valid_mask"][4, :17].all().item())
    assert merged["is_on_policy"].tolist() == [False, False, False, True, True]
    assert merged["domain_ids"].tolist() == [0, 1, 2, 3, 4]

    # 4. Also verify e20_pipeline.py's exact `onpolicy_targets.pt` filename & uint8 is_on_policy schema
    op_d2 = tmp_path / "onpolicy_pipe"
    op_d2.mkdir()
    torch.save({
        "input_ids": torch.randint(0, 50, (2, 12)),
        "domain_ids": torch.tensor([2, 3]),
        "top_idx": torch.randint(0, 50, (2, 11, 8), dtype=torch.int32),
        "top_prob": torch.full((2, 11, 8), 0.1, dtype=torch.float16),
        "tail_prob": torch.full((2, 11), 0.2, dtype=torch.float16),
        "top10_logits": torch.randn(2, 11, 8).half(),
        "valid_mask": torch.ones((2, 11), dtype=torch.bool),
        "is_on_policy": torch.ones((2,), dtype=torch.uint8),
    }, op_d2 / "onpolicy_targets.pt")
    merged2 = load_and_merge_e20_datasets(prep_d, op_d2)
    assert merged2["input_ids"].shape == (5, 12)
    assert merged2["is_on_policy"].dtype == torch.bool
    assert merged2["is_on_policy"].tolist() == [False, False, False, True, True]


def test_e20_rev1a_regressions_flat_logits_copy_beta_leak_polyak_gates_and_parser() -> None:
    torch.manual_seed(2027)
    B, T, V, K = 2, 20, 64, 16
    z_t = torch.randn(B, T, V) * 2.2
    probs_t = F.softmax(z_t, dim=-1)
    top_prob, top_idx = torch.topk(probs_t, k=K, dim=-1)
    tail_prob = (1.0 - top_prob.sum(dim=-1)).clamp_min(1e-7)
    z_t10 = z_t.gather(-1, top_idx[..., :10])
    top10_c = z_t10 - z_t10.mean(dim=-1, keepdim=True)

    # 1. [P1-2] Flat student logits (z = 0) & near-zero logits produce finite bounded loss/grad (no 1e14 explosion!)
    for z_flat in (
        torch.zeros((B, T, V), dtype=torch.float32, requires_grad=True),
        (1e-6 * torch.randn(B, T, V)).detach().requires_grad_(True),
    ):
        loss_flat, m_flat = e20_loss_and_metrics(
            z_flat, top_idx, top_prob, tail_prob, top10_logits=top10_c,
        )
        assert torch.isfinite(loss_flat) and float(loss_flat.item()) < 100.0
        assert torch.isfinite(m_flat["loss_margin"]) and float(m_flat["loss_margin"].item()) <= 36.0 + 1e-4
        loss_flat.backward()
        assert torch.isfinite(z_flat.grad).all()
        assert float(z_flat.grad.abs().max().item()) < 100.0, f"Flat-logit grad exploded: {z_flat.grad.abs().max().item()}"

    # Normal tokens (0.8 <= s_p/s_q <= 1.2) keep exact d(L_margin)/d(beta) == 0
    z_flip = z_t.clone()
    v1, v2 = top_idx[..., 0], top_idx[..., 1]
    z_v1, z_v2 = z_flip.gather(-1, v1.unsqueeze(-1)), z_flip.gather(-1, v2.unsqueeze(-1))
    z_flip.scatter_(-1, v1.unsqueeze(-1), z_v2 - 1.2)
    z_flip.scatter_(-1, v2.unsqueeze(-1), z_v1 + 1.2)
    for b_val in (0.85, 1.0, 1.15):
        beta = torch.tensor(b_val, requires_grad=True)
        lm, _ = e20_loss_and_metrics(
            beta * z_flip, top_idx, top_prob, tail_prob, top10_logits=top10_c,
            fkl_off_weight=0.0, jsd4_off_weight=0.0, beta_tail=0.0,
            lambda_margin=1.0, lambda_beta_tgt=0.0, lambda_beta_floor=0.0,
        )
        lm.backward()
        assert abs(float(beta.grad.item())) < 5e-6, f"Scale invariance broken at beta={b_val}: {beta.grad.item()}"

    # 2. [P1-4] Copy-masked on-policy tokens have EXACT 0.0 grad even with lambda_beta_tgt=6.0, lambda_beta_floor=16.0!
    inp = torch.arange(T + 1).unsqueeze(0).repeat(2, 1)
    inp[:, [10, 12, 14, 16, 17]] = 5
    ti_cp = torch.arange(K).view(1, 1, K).expand(2, T, K).clone()
    ti_cp[:, :, 0] = 7
    ti_cp[:, 17, 0] = 5
    ti_cp[:, :, 5] = K
    ti_cp[:, :, 7] = K + 1
    tp_cp = torch.full((2, T, K), 0.10 / (K - 1))
    tp_cp[:, :, 0] = 0.40
    tp_cp[:, 17, 0] = 0.85
    tl_cp = (1.0 - tp_cp.sum(dim=-1)).clamp_min(1e-5)
    t10_cp = torch.linspace(3.0, -3.0, 10).view(1, 1, 10).expand(2, T, 10).clone()

    z_cp = (torch.randn(2, T, V) * 0.6).requires_grad_(True)
    l_cp, m_cp = e20_loss_and_metrics(
        z_cp, ti_cp, tp_cp, tl_cp,
        is_on_policy=torch.tensor([False, True]),
        domain_ids=torch.tensor([0, 3]),
        input_ids=inp,
        top10_logits=t10_cp,
        lambda_beta_tgt=6.0,
        lambda_beta_floor=16.0,
    )
    assert float(m_cp["loss_beta"].item()) > 0.0, "Expected active beta loss"
    l_cp.backward()
    assert float(z_cp.grad[1, 17].abs().max().item()) == 0.0, (
        f"Copy-masked token leaked grad through loss_beta: {z_cp.grad[1, 17].abs().max().item()}"
    )
    assert float(z_cp.grad[0, 17].abs().max().item()) > 0.0

    # 3. [P1-3] polyak_accepts_e20 rejects composite improvement that regresses G1..G7 count OR fw_frac_gt1
    def _mk(scale: float = 0.84, **overrides: Any) -> Dict[str, Any]:
        b = dict(UNSLOTH_VAL128_BETA_FLOORS)
        d: Dict[str, Any] = {
            "composite": 0.125 * scale,
            "channels": {
                "fineweb": {"n_seqs": 48, "kl": 0.14 * scale, "p99": 1.4 * scale, "max": 8.0 * scale, "frac_gt1": 0.025 * scale, "margin": 0.05 * scale, "beta_top10": b["fineweb"]},
                "college_stem": {"n_seqs": 32, "kl": 0.15 * scale, "p99": 1.5 * scale, "beta_top10": b["college_stem"]},
                "harmony_math": {"n_seqs": 16, "kl": 0.12 * scale, "beta_top10": b["harmony_math"]},
                "harmony_code": {"n_seqs": 16, "kl": 0.11 * scale, "beta_top10": b["harmony_code"]},
                "harmony_sci_chat": {"n_seqs": 16, "kl": 0.13 * scale, "beta_top10": b["harmony_sci_chat"]},
            },
            "fw_kl": 0.14 * scale, "fw_p99": 1.4 * scale, "fw_max": 8.0 * scale,
            "fw_frac_gt1": 0.025 * scale, "fw_margin": 0.05 * scale,
            "stem_kl": 0.15 * scale, "stem_p99": 1.5 * scale,
            "math_kl": 0.12 * scale, "code_kl": 0.11 * scale, "sci_kl": 0.13 * scale,
            "ctrl_clean_kl": 0.08 * scale, "ctrl_tokens_eval": 120,
            "beta_top10_fw": b["fineweb"], "beta_top10_stem": b["college_stem"],
        }
        d.update(overrides)
        return d

    u_ref = _mk(1.0)
    vb_all7 = _mk(0.84, composite=0.120)
    # Regresses G5 (math_kl > 0.90 * u_math_kl) while lowering composite -> REJECT!
    va_reg_g5 = _mk(0.84, composite=0.118, math_kl=0.12 * 0.92)
    va_reg_g5["channels"]["harmony_math"]["kl"] = 0.12 * 0.92
    ok_g5, r_g5 = polyak_accepts_e20(va_reg_g5, vb_all7, u_ref)
    assert ok_g5 is False and "g1_g7_regress" in r_g5

    # Regresses fw_frac_gt1 > u_fw_frac_gt1 while lowering composite (even if vb already failed G2!) -> REJECT!
    vb_g2_fail = _mk(0.84, composite=0.120, fw_frac_gt1=0.026)
    vb_g2_fail["channels"]["fineweb"]["frac_gt1"] = 0.026
    va_gt1_bad = _mk(0.84, composite=0.118, fw_frac_gt1=0.026)
    va_gt1_bad["channels"]["fineweb"]["frac_gt1"] = 0.026
    ok_gt1, r_gt1 = polyak_accepts_e20(va_gt1_bad, vb_g2_fail, u_ref)
    assert ok_gt1 is False and "fw_frac_gt1_exceeds_unsloth" in r_gt1

    # 4. [P1-1, P1-5, P1-6, P1-7] Parser contract (steps=120, eval_every=30, aliases) & trainer source guards
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = register_e20_tail_opkl_parser(sub)
    assert p is not None
    ns = ap.parse_args([
        "e20-tail-opkl", "--output-dir", "/tmp/o", "--prep-dir", "/tmp/p", "--src-gguf", "/tmp/s.gguf",
        "--out-gguf", "/tmp/out.gguf", "--bench-cache-dir", "/tmp/c", "--llama-server-bin", "/tmp/ls",
        "--skip-polyak", "--skip-smoke", "--skip-verify", "--allow-gate-fail",
    ])
    assert ns.func is cmd_e20_tail_opkl
    assert ns.out == "/tmp/o" and ns.out_gguf == "/tmp/out.gguf" and ns.cache == "/tmp/c"
    assert ns.llama_server_bin == "/tmp/ls"
    assert ns.steps == 120 and ns.eval_every == 30 and ns.work_s == 2880
    assert ns.skip_polyak is True and ns.skip_smoke is True and ns.skip_verify is True and ns.allow_gate_fail is True

    ns_alias = ap.parse_args([
        "e20-tail-opkl", "--out-dir", "/tmp/o2", "--prep-dir", "/tmp/p", "--stage2-gguf", "/tmp/s.gguf",
        "--cache", "/tmp/c2",
    ])
    assert ns_alias.out == "/tmp/o2" and ns_alias.src_gguf == "/tmp/s.gguf" and ns_alias.cache == "/tmp/c2"

    src = inspect.getsource(cmd_e20_tail_opkl)
    assert "Path(ref_norm_str).is_file()" in src
    assert "head.ls.grad is None" in src
    assert "best_snap = None" in src
    assert "del _snap, _restore, _polyak_val128_sweep, _forward_e20_batch, _next_batch, _rank_key, _maybe_update_best" in src
    assert '"running"' in src and "dst_bytes < MAX_GGUF_BYTES" in src
    assert "best_sub_flips" in src
