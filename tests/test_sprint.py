"""Unit tests for Pillar 8 Jinja-Native control-token weighted M-OPKL & sprint engine."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from nagi_quant.run_sprint import _build_ctrl_boundary_mask, _weighted_mopkl_loss_and_metrics


def test_ctrl_boundary_mask_captures_exact_and_top4_stopping_hazard() -> None:
    next_tok = torch.tensor([[10, 99, 12, 13]])
    top_idx = torch.tensor([[[10, 11, 12, 13], [99, 1, 2, 3], [12, 14, 99, 15], [13, 14, 15, 16]]])
    ctrl_t = torch.tensor([99])
    exact_m, bound_m = _build_ctrl_boundary_mask(next_tok, top_idx, ctrl_t)
    assert exact_m is not None and bound_m is not None
    assert exact_m.tolist() == [[False, True, False, False]]
    # Position 2 has ctrl token 99 in top-4 stopping candidates!
    assert bound_m.tolist() == [[False, True, True, False]]


def test_weighted_mopkl_ctrl_mask_amplifies_ctrl_grad_and_reports_exact_ctrl_kl() -> None:
    torch.manual_seed(7)
    B, T, V, K = 2, 16, 64, 8
    teacher_logits = torch.randn(B, T, V) * 2.0
    t_probs = F.softmax(teacher_logits, dim=-1)
    top_prob, top_idx = torch.topk(t_probs, k=K, dim=-1)
    tail_prob = (1.0 - top_prob.sum(dim=-1)).clamp_min(1e-7)

    # Identical student -> zero KL & zero ctrl KL & zero flip
    tot0, kl0, m0, fl0, ckl0 = _weighted_mopkl_loss_and_metrics(
        teacher_logits, top_idx, top_prob, tail_prob,
        ctrl_mask=torch.zeros((B, T), dtype=torch.bool).index_fill_(1, torch.tensor([3, 12]), True),
        ctrl_weight=2.0,
    )
    assert float(kl0) < 1e-5 and float(ckl0) < 1e-5 and float(fl0) == 0.0 and float(m0) < 1e-5

    # Perturb ONLY control-token positions -> ctrl_weight=3.0 must strictly increase loss over ctrl_weight=1.0!
    student = teacher_logits.clone()
    student[:, [3, 12], :] += torch.randn(B, 2, V) * 1.5
    cm = torch.zeros((B, T), dtype=torch.bool)
    cm[:, [3, 12]] = True

    tot_w1, kl_w1, _, _, ckl_w1 = _weighted_mopkl_loss_and_metrics(student, top_idx, top_prob, tail_prob, ctrl_mask=cm, ctrl_weight=1.0)
    tot_w3, kl_w3, _, _, ckl_w3 = _weighted_mopkl_loss_and_metrics(student, top_idx, top_prob, tail_prob, ctrl_mask=cm, ctrl_weight=3.0)
    assert float(ckl_w1) > 0.05
    assert abs(float(ckl_w1) - float(ckl_w3)) < 1e-6
    assert abs(float(kl_w1) - float(kl_w3)) < 1e-6
    assert float(tot_w3) > float(tot_w1) * 1.5


def test_plan_pareto_qtypes_xxs_upgrades_lowbit_kv_and_protects_boundaries() -> None:
    from types import SimpleNamespace
    from nagi_quant.post_rco_codecs import TYPE_IQ2_S, TYPE_IQ3_S, TYPE_IQ3_XXS, TYPE_Q4_K, TYPE_Q8_0
    from nagi_quant.run_apex import plan_pareto_qtypes

    s2_tidx = {"output.weight": SimpleNamespace(qtype_id=TYPE_IQ3_S, n_elements=202240 * 6656)}
    for il in range(52):
        p = f"blk.{il}"
        kv_q = TYPE_IQ2_S if il < 4 else (TYPE_IQ3_XXS if il < 28 else TYPE_Q4_K)
        s2_tidx[f"{p}.attn_q.weight"] = SimpleNamespace(qtype_id=TYPE_IQ3_S, n_elements=4096 * 6656)
        s2_tidx[f"{p}.attn_k.weight"] = SimpleNamespace(qtype_id=kv_q, n_elements=256 * 6656)
        s2_tidx[f"{p}.attn_v.weight"] = SimpleNamespace(qtype_id=kv_q, n_elements=256 * 6656)
        s2_tidx[f"{p}.attn_output.weight"] = SimpleNamespace(qtype_id=TYPE_Q4_K if 10 <= il <= 40 else TYPE_IQ3_S, n_elements=6656 * 4096)
        s2_tidx[f"{p}.attn_gate.weight"] = SimpleNamespace(qtype_id=TYPE_IQ3_S, n_elements=4096 * 6656)
        s2_tidx[f"{p}.ffn_gate.weight"] = SimpleNamespace(qtype_id=TYPE_IQ3_S if 14 <= il <= 38 else TYPE_IQ3_XXS, n_elements=19968 * 6656)
        s2_tidx[f"{p}.ffn_up.weight"] = SimpleNamespace(qtype_id=TYPE_IQ3_S if 14 <= il <= 38 else TYPE_IQ3_XXS, n_elements=19968 * 6656)
        s2_tidx[f"{p}.ffn_down.weight"] = SimpleNamespace(qtype_id=TYPE_IQ3_S, n_elements=6656 * 19968)

    plan, info = plan_pareto_qtypes(s2_tidx, n_layer=52, kv_to_q8=True, allow_mid_iq3s_donors=True)
    assert info["net_delta_bytes"] <= -4 * 1024 * 1024
    assert info["n_kv_upgraded"] >= 8
    # All 8 catastrophic IQ2_S K/V (blk.0..3) MUST be upgraded to lossless Q8_0!
    for il in range(4):
        assert plan[f"blk.{il}.attn_k.weight"] == TYPE_Q8_0
        assert plan[f"blk.{il}.attn_v.weight"] == TYPE_Q8_0
    # Early/late layers and ALL ffn_down MUST remain untouched!
    for il in range(52):
        assert plan[f"blk.{il}.ffn_down.weight"] == TYPE_IQ3_S
    assert plan["output.weight"] == TYPE_IQ3_S


def test_symmetric_reverse_kl_mode_seeking_zero_at_match_and_penalizes_spurious_mass() -> None:
    torch.manual_seed(11)
    B, T, V, K = 2, 8, 64, 8
    teacher_logits = torch.randn(B, T, V) * 2.5
    t_probs = F.softmax(teacher_logits, dim=-1)
    top_prob, top_idx = torch.topk(t_probs, k=K, dim=-1)
    tail_prob = (1.0 - top_prob.sum(dim=-1)).clamp_min(1e-7)

    # Zero loss when student == teacher under rkl_weight=0.5 and 1.0
    tot_sym, kl0, _, _, _ = _weighted_mopkl_loss_and_metrics(
        teacher_logits, top_idx, top_prob, tail_prob, lambda_margin=0.0, rkl_weight=0.5
    )
    tot_rkl, _, _, _, _ = _weighted_mopkl_loss_and_metrics(
        teacher_logits, top_idx, top_prob, tail_prob, lambda_margin=0.0, rkl_weight=1.0
    )
    assert float(tot_sym) < 1e-5 and float(tot_rkl) < 1e-5 and float(kl0) < 1e-5

    # Perturbed student -> strictly positive finite loss under rkl_weight=0.5 and 1.0
    student = teacher_logits * 0.6 + torch.randn_like(teacher_logits) * 0.5
    tot_fkl, _, _, _, _ = _weighted_mopkl_loss_and_metrics(student, top_idx, top_prob, tail_prob, lambda_margin=0.0, rkl_weight=0.0)
    tot_rkl_p, _, _, _, _ = _weighted_mopkl_loss_and_metrics(student, top_idx, top_prob, tail_prob, lambda_margin=0.0, rkl_weight=1.0)
    assert float(tot_fkl) > 0.05 and float(tot_rkl_p) > 0.05 and torch.isfinite(tot_rkl_p)
