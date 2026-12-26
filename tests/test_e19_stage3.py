"""Unit tests for E19 Stage 1/3 (Bug B8, Pillar XIV T14d Tail-Aware OPKL, Kill Gates G1..G8, Zero-Leak Dedup)."""

from __future__ import annotations

import importlib.util
import shlex
import struct
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Dict, List, Tuple
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from nagi_quant import run_sprint
from nagi_quant.post_rco_codecs import patch_gguf_inplace, read_gguf_index
from nagi_quant.run_sprint import (
    TextDedupIndex,
    _eval_val128,
    _huber_tail_penalty,
    _map_stem_subject,
    _partition_postrco_params,
    _patch_gguf_file_type_inplace,
    _weighted_mopkl_loss_and_metrics,
    _weighted_tail_opkl_loss_and_metrics,
    evaluate_e19_kill_gates,
    stream_export_patched_gguf,
)


def _legacy_scatter_margin(
    z: torch.Tensor,
    top_idx: torch.Tensor,
    top_prob: torch.Tensor,
    margin_cap: float = 2.0,
) -> torch.Tensor:
    v1 = top_idx[..., 0]
    p1 = top_prob[..., 0].float().clamp_min(1e-7)
    p2 = top_prob[..., 1].float().clamp_min(1e-7)
    m_p = torch.log(p1 / p2).clamp(0.0, margin_cap)
    zf = z.float()
    z_v1 = torch.gather(zf, dim=-1, index=v1.unsqueeze(-1)).squeeze(-1)
    z_masked = zf.scatter(-1, v1.unsqueeze(-1), -1e9)
    z_runner = z_masked.max(dim=-1).values
    m_q = z_v1 - z_runner
    return F.relu(m_p - m_q).square().mean()


def test_tail_opkl_skew_dual_kl_finite_and_bounded_under_extreme_tails() -> None:
    torch.manual_seed(42)
    B, T, V, K = 2, 8, 64, 8
    top_idx = torch.arange(K).view(1, 1, K).expand(B, T, K).clone()

    # Case 1: Student puts almost 0 mass in tail (q_tail = 1e-12), while teacher puts 0.50 mass in tail
    z_q_tiny_tail = torch.full((B, T, V), -40.0)
    z_q_tiny_tail[..., :K] = 2.0 + torch.linspace(0.5, -0.5, K)
    p_top_big_tail = torch.full((B, T, K), 0.50 / K)
    p_tail_big = torch.full((B, T), 0.50)

    # Isolate Skew-Dual-KL (beta_tail=0, lambda_margin=0, lambda_beta=0)
    tot1, fkl1, srkl1, _, _, _, _ = _weighted_tail_opkl_loss_and_metrics(
        z_q_tiny_tail, top_idx, p_top_big_tail, p_tail_big,
        alpha_skew=0.10, rkl_weight=0.35, beta_tail=0.0, lambda_margin=0.0, lambda_beta=0.0,
    )
    bound = float(torch.log(torch.tensor(10.0)))  # ln(1/alpha_skew) = 2.302585
    assert torch.isfinite(tot1) and torch.isfinite(fkl1) and torch.isfinite(srkl1)
    assert 0.0 <= float(tot1) <= bound + 1e-5
    assert 0.0 <= float(srkl1) <= bound + 1e-5

    # Case 2: Teacher puts tiny tail (p_tail = 1e-12), while student puts >0.85 mass in tail!
    z_q_big_tail = torch.full((B, T, V), 1.0)
    z_q_big_tail[..., :K] = -6.0
    p_top_tiny_tail = torch.full((B, T, K), (1.0 - 1e-12) / K)
    p_tail_tiny = torch.full((B, T), 1e-12)

    tot2, fkl2, srkl2, _, _, _, _ = _weighted_tail_opkl_loss_and_metrics(
        z_q_big_tail, top_idx, p_top_tiny_tail, p_tail_tiny,
        alpha_skew=0.10, rkl_weight=0.35, beta_tail=0.0, lambda_margin=0.0, lambda_beta=0.0,
    )
    assert torch.isfinite(tot2) and torch.isfinite(fkl2) and torch.isfinite(srkl2)
    assert 0.0 <= float(tot2) <= bound + 1e-5
    assert 0.0 <= float(srkl2) <= bound + 1e-5

    # Case 3: Exact match -> zero Skew-Dual-KL, zero FKL, zero margin, beta_top10 == 1.0
    z_t = torch.randn(B, T, V) * 2.0
    probs_t = F.softmax(z_t, dim=-1)
    tp, ti = torch.topk(probs_t, k=K, dim=-1)
    tl = (1.0 - tp.sum(dim=-1)).clamp_min(1e-12)
    tot0, fkl0, srkl0, marg0, beta0, p990, gt10 = _weighted_tail_opkl_loss_and_metrics(z_t, ti, tp, tl)
    assert float(tot0) < 1e-5 and float(fkl0) < 1e-5 and float(srkl0) < 1e-5 and float(marg0) < 1e-5
    assert abs(float(beta0) - 1.0) < 1e-5
    assert float(p990) < 1e-5 and float(gt10) == 0.0


def test_huber_tail_slope_strictly_capped_at_1p50_and_c1_smooth() -> None:
    tau0, huber_delta, beta_tail = 0.25, 1.0, 0.50
    ks = torch.tensor([0.0, 0.10, 0.25, 0.75, 1.25, 2.5, 10.0, 100.0], requires_grad=True)
    obj = ks + beta_tail * _huber_tail_penalty(ks, tau0=tau0, huber_delta=huber_delta)
    obj.sum().backward()
    slopes = ks.grad.detach()
    assert torch.isfinite(slopes).all()
    # Below tau0 -> slope = 1.0
    assert abs(float(slopes[0]) - 1.0) < 1e-6
    assert abs(float(slopes[1]) - 1.0) < 1e-6
    # Mid quadratic zone (k=0.75 -> u=0.5 -> 1 + 0.5*0.5 = 1.25)
    assert abs(float(slopes[3]) - 1.25) < 1e-6
    # Boundary k = tau0 + huber_delta = 1.25 -> continuous slope = 1.50
    assert abs(float(slopes[4]) - 1.50) < 1e-6
    # Outliers k = 2.5, 10.0, 100.0 -> strictly capped at 1.50!
    assert abs(float(slopes[5]) - 1.50) < 1e-6
    assert abs(float(slopes[6]) - 1.50) < 1e-6
    assert abs(float(slopes[7]) - 1.50) < 1e-6
    assert float(slopes.max()) <= 1.50 + 1e-6


def test_tail_opkl_exact_beta_top10_reconstruction() -> None:
    torch.manual_seed(123)
    B, T, V, K = 2, 16, 128, 32
    z_teacher = torch.randn(B, T, V) * 2.5
    t_probs = F.softmax(z_teacher, dim=-1)
    top_prob, top_idx = torch.topk(t_probs, k=K, dim=-1)
    tail_prob = (1.0 - top_prob.sum(dim=-1)).clamp_min(1e-12)

    # Constant shift per token -> exact beta_top10 == 1.000
    shift = torch.randn(B, T, 1) * 7.3
    _, _, _, _, beta_eq, _, _ = _weighted_tail_opkl_loss_and_metrics(
        z_teacher + shift, top_idx, top_prob, tail_prob
    )
    assert abs(float(beta_eq) - 1.000) < 1e-5, f"Expected 1.000, got {float(beta_eq)}"

    # Linear contraction 0.97 * z_teacher + const -> exact beta_top10 == 0.970
    _, _, _, _, beta_97, _, _ = _weighted_tail_opkl_loss_and_metrics(
        0.97 * z_teacher + shift, top_idx, top_prob, tail_prob
    )
    assert abs(float(beta_97) - 0.970) < 1e-5, f"Expected 0.970, got {float(beta_97)}"


def test_topk_k2_margin_matches_legacy_scatter_exactly_and_backward_clean() -> None:
    torch.manual_seed(99)
    B, T, V, K = 3, 24, 96, 16
    z_t = torch.randn(B, T, V) * 2.0
    t_probs = F.softmax(z_t, dim=-1)
    top_prob, top_idx = torch.topk(t_probs, k=K, dim=-1)
    tail_prob = (1.0 - top_prob.sum(dim=-1)).clamp_min(1e-7)

    # Mix matching top-1, flipped top-1, and exact tie on runner-up!
    z_s = z_t + torch.randn(B, T, V) * 1.2
    # Force an exact tie between v1 and another index at (0, 0)
    v1_00 = int(top_idx[0, 0, 0])
    other_00 = (v1_00 + 1) % V
    z_s[0, 0, :] = -5.0
    z_s[0, 0, v1_00] = 3.5
    z_s[0, 0, other_00] = 3.5

    ref_margin = _legacy_scatter_margin(z_s, top_idx, top_prob, margin_cap=2.0)

    # Check Bug B8 fix in _weighted_mopkl_loss_and_metrics
    _, _, mopkl_margin, _, _ = _weighted_mopkl_loss_and_metrics(z_s, top_idx, top_prob, tail_prob, margin_cap=2.0)
    assert abs(float(mopkl_margin) - float(ref_margin)) < 1e-6

    # Check _weighted_tail_opkl_loss_and_metrics margin & full backward pass with ctrl_mask
    z_req = z_s.clone().detach().requires_grad_(True)
    cm = torch.zeros((B, T), dtype=torch.bool)
    cm[:, [1, 7, 15]] = True
    tot, fkl, srkl, tail_margin, beta, p99, gt1 = _weighted_tail_opkl_loss_and_metrics(
        z_req, top_idx, top_prob, tail_prob, ctrl_mask=cm, margin_cap=2.0
    )
    assert abs(float(tail_margin.detach()) - float(ref_margin)) < 1e-6
    tot.backward()
    assert z_req.grad is not None
    assert torch.isfinite(z_req.grad).all(), "NaN/Inf detected in backward gradient!"
    assert float(z_req.grad.abs().sum()) > 0.0

    # Also verify backward pass is NaN/Inf-free under extreme q_tail=1e-12 & p_tail=1e-12
    for extreme_z, extreme_pt, extreme_tl in [
        (torch.full((1, 4, V), -40.0).index_fill_(2, torch.arange(K), 3.0), torch.full((1, 4, K), 0.5 / K), torch.full((1, 4), 0.5)),
        (torch.full((1, 4, V), 1.0).index_fill_(2, torch.arange(K), -6.0), torch.full((1, 4, K), (1.0 - 1e-12) / K), torch.full((1, 4), 1e-12)),
    ]:
        z_ext = extreme_z.clone().detach().requires_grad_(True)
        ti_ext = torch.arange(K).view(1, 1, K).expand(1, 4, K)
        t_ext, *_ = _weighted_tail_opkl_loss_and_metrics(z_ext, ti_ext, extreme_pt, extreme_tl)
        assert torch.isfinite(t_ext)
        t_ext.backward()
        assert z_ext.grad is not None and torch.isfinite(z_ext.grad).all()


def test_evaluate_e19_kill_gates_pass_and_individual_gate_failures() -> None:
    u_val128: Dict[str, Any] = {
        "fw_kl": 0.1400,
        "fw_p99": 1.4000,
        "fw_max": 8.0000,
        "fw_frac_gt1": 0.0250,
        "fw_margin": 0.0500,
        "stem_kl": 0.1500,
        "stem_p99": 1.5000,
        "math_kl": 0.1200,
        "code_kl": 0.1100,
        "sci_kl": 0.1300,
        "ctrl_clean_kl": 0.0800,
        "beta_top10_fw": 1.000,
        "beta_top10_stem": 1.000,
    }
    good_cand: Dict[str, Any] = {
        "fw_kl": 0.1380,       # 0.9857 <= 0.990
        "fw_p99": 1.3800,      # <= 1.000
        "fw_max": 8.2000,      # 1.025 <= 1.050
        "fw_frac_gt1": 0.0240, # <= 1.000
        "fw_margin": 0.0490,   # <= 1.000
        "stem_kl": 0.1450,     # 0.9667 <= 0.970
        "stem_p99": 1.4800,    # <= 1.000
        "math_kl": 0.1050,     # 0.875 <= 0.900
        "code_kl": 0.0980,     # 0.891 <= 0.920
        "sci_kl": 0.1200,      # 0.923 <= 0.950
        "ctrl_clean_kl": 0.0650,  # 0.8125 <= 0.850
        "beta_top10_fw": 1.003,
        "beta_top10_stem": 0.998,
    }
    base_kwargs = dict(
        file_bytes=10_736_000_000,
        verify_ok=True,
        max_lp_diff=0.005,
        smoke_loops=0,
        smoke_truncs=0,
        smoke_skipped=False,
        output_norm_ratio=1.001,
    )

    res_ok = evaluate_e19_kill_gates(good_cand, u_val128, **base_kwargs)
    assert res_ok["all_passed"] is True
    assert res_ok["n_passed"] == 8
    assert res_ok["failed_gates"] == []

    # Violate each single gate G1..G8 (including every sub-clause!) and verify exact isolation
    cases = [
        ("G1", {"fw_kl": 0.1390}, {}),  # 0.9928 > 0.990
        ("G2", {"fw_p99": 1.4100}, {}),
        ("G2", {"fw_max": 8.4500}, {}),  # 1.056 > 1.050
        ("G2", {"fw_frac_gt1": 0.0260}, {}),
        ("G3", {"fw_margin": 0.0505}, {}),
        ("G4", {"stem_kl": 0.1460}, {}),  # 0.973 > 0.970
        ("G4", {"stem_p99": 1.5100}, {}),
        ("G5", {"math_kl": 0.1090}, {}),  # 0.908 > 0.900
        ("G5", {"code_kl": 0.1020}, {}),  # 0.927 > 0.920
        ("G5", {"sci_kl": 0.1240}, {}),   # 0.954 > 0.950
        ("G6", {"ctrl_clean_kl": 0.0690}, {}),  # 0.8625 > 0.850
        ("G7", {"beta_top10_fw": 0.994}, {}),
        ("G7", {"beta_top10_fw": 1.016}, {}),
        ("G7", {"beta_top10_stem": 0.994}, {}),
        ("G7", {}, {"output_norm_ratio": 1.003}),
        ("G8", {}, {"verify_ok": False}),
        ("G8", {}, {"file_bytes": 10_737_418_241}),
        ("G8", {}, {"smoke_loops": 1}),
        ("G8", {}, {"smoke_truncs": 1}),
    ]
    for exp_gate, cand_patch, kw_patch in cases:
        c = {**good_cand, **cand_patch}
        kw = {**base_kwargs, **kw_patch}
        r = evaluate_e19_kill_gates(c, u_val128, **kw)
        assert r["all_passed"] is False, f"Expected {exp_gate} to fail for {cand_patch} {kw_patch}"
        assert r["failed_gates"] == [exp_gate], f"Expected [{exp_gate}], got {r['failed_gates']}"
        assert r["gates"][exp_gate]["passed"] is False


def test_b8_output_weight_ls_excluded_when_freeze_output_norm_enabled() -> None:
    def _make_mock_model() -> SimpleNamespace:
        mod_head = SimpleNamespace(
            d_mult=nn.Parameter(torch.ones(16)),
            ls=nn.Parameter(torch.ones(16, 8)),
            sc=nn.Parameter(torch.ones(16, 16)),
        )
        mod_body_iq = SimpleNamespace(
            d_mult=nn.Parameter(torch.ones(16)),
            ls=nn.Parameter(torch.ones(16, 8)),
        )
        mod_body_q4k = SimpleNamespace(
            d_mult=nn.Parameter(torch.ones(16)),
            dmin_mult=nn.Parameter(torch.ones(16)),
        )
        return SimpleNamespace(
            gguf_norm_map={
                "output_norm.weight": nn.Parameter(torch.ones(32)),
                "blk.0.attn_norm.weight": nn.Parameter(torch.ones(32)),
            },
            gguf_linear_map={
                "output.weight": mod_head,
                "blk.0.ffn_down.weight": mod_body_iq,
                "blk.0.attn_k.weight": mod_body_q4k,
            },
        )

    # freeze_output_norm=True -> output_norm, output.weight.d_mult, output.weight.sc, AND output.weight.ls ALL excluded!
    m_frozen = _make_mock_model()
    scales, norms, iq_sub = _partition_postrco_params(m_frozen, freeze_output_norm=True)
    assert not m_frozen.gguf_norm_map["output_norm.weight"].requires_grad
    assert not m_frozen.gguf_linear_map["output.weight"].d_mult.requires_grad
    assert not m_frozen.gguf_linear_map["output.weight"].sc.requires_grad
    assert not m_frozen.gguf_linear_map["output.weight"].ls.requires_grad
    assert len(norms) == 1 and norms[0] is m_frozen.gguf_norm_map["blk.0.attn_norm.weight"]
    assert all(p is not m_frozen.gguf_linear_map["output.weight"].d_mult for p in scales)
    assert [nm for nm, _ in iq_sub] == ["blk.0.ffn_down.weight"]

    # freeze_output_norm=False -> output_norm, output.weight.d_mult, AND output.weight.ls included!
    m_unfrozen = _make_mock_model()
    scales_u, norms_u, iq_sub_u = _partition_postrco_params(m_unfrozen, freeze_output_norm=False)
    assert len(norms_u) == 2
    assert any(p is m_unfrozen.gguf_linear_map["output.weight"].d_mult for p in scales_u)
    assert [nm for nm, _ in iq_sub_u] == ["output.weight", "blk.0.ffn_down.weight"]


def test_text_dedup_index_eval_val128_and_file_type_patch(tmp_path: Path) -> None:
    # 1. TextDedupIndex catches exact and >=48-char shifted substring leaks
    forbidden = [
        "Find all positive integers n such that n squared plus three n plus seven is divisible by eleven.",
        "short exact question",
    ]
    idx = TextDedupIndex(forbidden, min_match_chars=48)
    assert idx.is_contaminated("SHORT   EXACT   QUESTION!!!") is True
    assert idx.is_contaminated(
        "Intro wrapper: Find all positive integers n such that n squared plus three n plus seven is divisible by eleven. Extra tail."
    ) is True
    assert idx.is_contaminated("Completely unrelated physics derivation about Maxwell equations in vacuum.") is False

    # 2. _eval_val128 produces full 6-channel telemetry compatible with evaluate_e19_kill_gates
    torch.manual_seed(5)
    V, K, T = 64, 12, 16
    N = 10

    class _TinyModel(nn.Module):
        def __init__(self, scale: float) -> None:
            super().__init__()
            self.emb = nn.Embedding(V, V)
            nn.init.normal_(self.emb.weight, std=1.5)
            self.scale = scale

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.emb(x.clamp(max=V - 1)) * self.scale

    m_teacher = _TinyModel(1.0)
    ids = torch.randint(0, V, (N, T))
    with torch.no_grad():
        zt = m_teacher(ids)[:, :-1, :]
        pt = F.softmax(zt, dim=-1)
        tp, ti = torch.topk(pt, k=K, dim=-1)
        tl = (1.0 - tp.sum(dim=-1)).clamp_min(1e-7)
    targets = {"input_ids": ids, "top_idx": ti.to(torch.int32), "top_prob": tp.half(), "tail_prob": tl.half()}
    slices = {
        "fineweb": [0, 2], "college_stem": [2, 4],
        "harmony_math": [4, 6], "harmony_code": [6, 8], "harmony_sci_chat": [8, 10],
    }
    res = _eval_val128(m_teacher, targets, slices, ctrl_ids=[], device=torch.device("cpu"), bs=4)
    assert res["fw_kl"] < 1e-3 and abs(res["beta_top10_fw"] - 1.0) < 1e-3
    assert set(res["channels"].keys()) == set(slices.keys())

    # 3. _patch_gguf_file_type_inplace overwrites uint32 general.file_type with 0-byte size delta
    p = tmp_path / "mini.gguf"
    k_ft = b"general.file_type"
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, 0, 1)  # version=3, n_tensors=0, n_kv=1
    buf += struct.pack("<Q", len(k_ft)) + k_ft + struct.pack("<II", 4, 32)  # UINT32 = 32 (BF16)
    p.write_bytes(bytes(buf))
    sz_before = p.stat().st_size
    old_v = _patch_gguf_file_type_inplace(p, file_type=19)
    assert old_v == 32
    assert p.stat().st_size == sz_before
    kv, _ = read_gguf_index(p)
    assert kv["general.file_type"] == 19


def test_e19_cli_subcommands_parse_cleanly() -> None:
    captured: List[Any] = []

    def _cap(ns: Any) -> None:
        captured.append(ns)

    for argv, fn_name in [
        (["run_sprint.py", "prep-v3-cpu", "--out", "/tmp/c"], "cmd_prep_v3_cpu"),
        (["run_sprint.py", "prep-v3-gpu", "--out", "/tmp/g", "--cpu-dir", "/tmp/c"], "cmd_prep_v3_gpu"),
        (["run_sprint.py", "e19-tail-opkl", "--out", "/tmp/o", "--prep-dir", "/tmp/g", "--src-gguf", "/tmp/s.gguf"], "cmd_e19_tail_opkl"),
    ]:
        captured.clear()
        with patch.object(sys, "argv", argv), patch.object(run_sprint, fn_name, side_effect=_cap):
            run_sprint.main()
        assert len(captured) == 1
    ns3 = captured[0]
    assert ns3.steps == 92 and ns3.grad_accum == 8 and ns3.micro_bs == 2
    assert ns3.alpha_skew == 0.10 and ns3.rkl_weight == 0.35
    assert ns3.tau0 == 0.25 and ns3.huber_delta == 1.0 and ns3.beta_tail == 0.50
    assert ns3.lambda_margin == 0.20 and ns3.lambda_beta == 0.50 and ns3.ctrl_weight == 2.5


def test_beta_top10_underflow_immunity_top10_logits_and_masked_fallback() -> None:
    torch.manual_seed(2026)
    B, T, V, K = 2, 16, 64, 16

    # Build severe FP16 probability underflow (z_0 - z_k = 20 -> exp(-20) = 2.06e-9 -> 0.0 in FP16!)
    # Case A: ALL k>=1 underflow to 0.0 in FP16 (only top10_logits can recover exact slope)
    z_t_all_uf = torch.full((B, T, V), -5.0)
    z_t_all_uf[..., 0] = 20.0
    z_t_all_uf[..., 1:10] = torch.linspace(2.5, 0.0, 9)  # z_0 - z_k in [17.5, 20.0] -> p_k <= 2.5e-8 -> FP16 0.0!
    probs_a = F.softmax(z_t_all_uf, dim=-1)
    tp_a, ti_a = torch.topk(probs_a, k=K, dim=-1)
    tp_a_fp16 = tp_a.to(torch.float16)
    tl_a_fp16 = (1.0 - tp_a.sum(dim=-1)).clamp_min(1e-7).to(torch.float16)
    assert (tp_a_fp16[..., 1:10] == 0.0).all(), "Expected severe FP16 underflow for k=1..9"

    z_t10_a = z_t_all_uf.gather(-1, ti_a[..., :10]).float()
    top10_c_a = (z_t10_a - z_t10_a.mean(dim=-1, keepdim=True)).to(torch.float16)

    true_beta = 0.97
    shift = torch.randn(B, T, 1) * 3.7
    z_s_a = true_beta * z_t_all_uf + shift

    _, _, _, _, beta_t10, _, _ = _weighted_tail_opkl_loss_and_metrics(
        z_s_a, ti_a, tp_a_fp16, tl_a_fp16, top10_logits=top10_c_a
    )
    assert abs(float(beta_t10) - true_beta) < 1e-3, f"top10_logits beta error too large: {float(beta_t10)}"

    # Case B: Mixed underflow (k=0..2 have p > 1e-6, k=3..9 have z_0 - z_k = 20 -> p_k underflows to 0.0 in FP16!)
    z_t_mix = torch.full((B, T, V), -5.0)
    z_t_mix[..., 0] = 20.0
    z_t_mix[..., 1] = 18.4
    z_t_mix[..., 2] = 16.9
    z_t_mix[..., 3:10] = torch.linspace(1.0, 0.0, 7)  # z_0 - z_k in [19.0, 20.0] -> underflows!
    probs_b = F.softmax(z_t_mix, dim=-1)
    tp_b, ti_b = torch.topk(probs_b, k=K, dim=-1)
    tp_b_fp16 = tp_b.to(torch.float16)
    tl_b_fp16 = (1.0 - tp_b.sum(dim=-1)).clamp_min(1e-7).to(torch.float16)
    assert (tp_b_fp16[..., 3:10] == 0.0).all(), "Expected FP16 underflow on k=3..9"
    assert (tp_b_fp16[..., :3] > 1e-6).all()

    z_t10_b = z_t_mix.gather(-1, ti_b[..., :10]).float()
    top10_c_b = (z_t10_b - z_t10_b.mean(dim=-1, keepdim=True)).to(torch.float16)
    z_s_b = true_beta * z_t_mix + shift

    # With top10_logits -> err < 1e-3
    _, _, _, _, beta_mix_t10, _, _ = _weighted_tail_opkl_loss_and_metrics(
        z_s_b, ti_b, tp_b_fp16, tl_b_fp16, top10_logits=top10_c_b
    )
    assert abs(float(beta_mix_t10) - true_beta) < 1e-3

    # Legacy fallback (top10_logits=None): strictly masks out underflowed k=3..9 (<= 1e-6) -> exact OLS err < 1e-4!
    tp_b_uf_f32 = torch.where(tp_b > 1e-6, tp_b, torch.zeros_like(tp_b))
    _, _, _, _, beta_fb_f32, _, _ = _weighted_tail_opkl_loss_and_metrics(
        z_s_b, ti_b, tp_b_uf_f32, tl_b_fp16, top10_logits=None
    )
    assert abs(float(beta_fb_f32) - true_beta) < 1e-4, f"Masked fallback beta error: {float(beta_fb_f32)}"

    # Also verify _eval_val128 uses top10_logits under severe FP16 underflow
    class _FixedLogitsModel(nn.Module):
        def __init__(self, out_logits: torch.Tensor) -> None:
            super().__init__()
            self._z = out_logits

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            pad = torch.zeros((x.shape[0], 1, self._z.shape[-1]))
            return torch.cat([self._z[: x.shape[0]], pad], dim=1)

    dummy_ids = torch.zeros((B, T + 1), dtype=torch.long)
    targets_t10 = {
        "input_ids": dummy_ids,
        "top_idx": ti_a.to(torch.int32),
        "top_prob": tp_a_fp16,
        "tail_prob": tl_a_fp16,
        "top10_logits": top10_c_a,
    }
    slices_1 = {"fineweb": [0, B]}
    res_ev = _eval_val128(_FixedLogitsModel(z_s_a), targets_t10, slices_1, ctrl_ids=[], device=torch.device("cpu"), bs=2)
    assert abs(float(res_ev["beta_top10_fw"]) - true_beta) < 1e-3


def test_evaluate_e19_kill_gates_fail_closed_invariants() -> None:
    def _make_full_metrics(scale: float = 1.0) -> Dict[str, Any]:
        return {
            "channels": {
                "fineweb": {"n_seqs": 48, "kl": 0.14 * scale, "p99": 1.4 * scale, "max": 8.0 * scale, "frac_gt1": 0.025 * scale, "margin": 0.05 * scale, "beta_top10": 1.0},
                "college_stem": {"n_seqs": 32, "kl": 0.15 * scale, "p99": 1.5 * scale, "beta_top10": 1.0},
                "harmony_math": {"n_seqs": 16, "kl": 0.12 * scale},
                "harmony_code": {"n_seqs": 16, "kl": 0.11 * scale},
                "harmony_sci_chat": {"n_seqs": 16, "kl": 0.13 * scale},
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
            "beta_top10_fw": 1.002,
            "beta_top10_stem": 0.999,
        }

    u_ref = _make_full_metrics(1.0)
    cand_ok = _make_full_metrics(0.80)
    good_kw = dict(
        file_bytes=10_730_000_000,
        verify_ok=True,
        max_lp_diff=0.004,
        smoke_loops=0,
        smoke_truncs=0,
        smoke_skipped=False,
        output_norm_ratio=1.0005,
    )
    assert evaluate_e19_kill_gates(cand_ok, u_ref, **good_kw)["all_passed"] is True

    # 1. Omitted kwargs MUST fail closed (no unsafe fail-open defaults!)
    res_defaults = evaluate_e19_kill_gates(cand_ok, u_ref)
    assert res_defaults["all_passed"] is False
    assert "G7" in res_defaults["failed_gates"] and "G8" in res_defaults["failed_gates"]

    # 2. Missing keys -> fail closed without crashing
    cand_missing = dict(cand_ok)
    cand_missing.pop("fw_kl")
    cand_missing["channels"] = {k: dict(v) for k, v in cand_ok["channels"].items()}
    cand_missing["channels"]["fineweb"].pop("kl")
    r_miss = evaluate_e19_kill_gates(cand_missing, u_ref, **good_kw)
    assert r_miss["all_passed"] is False and "G1" in r_miss["failed_gates"]

    # 3. 0.0 / non-finite baselines -> fail closed
    for bad_u in (
        {**u_ref, "fw_kl": 0.0},
        {**u_ref, "stem_kl": 0.0},
        {**u_ref, "ctrl_clean_kl": 0.0},
        {**u_ref, "fw_p99": float("nan")},
    ):
        r_bu = evaluate_e19_kill_gates(cand_ok, bad_u, **good_kw)
        assert r_bu["all_passed"] is False

    # 4. n_seqs == 0 on any required domain -> fail closed
    cand_zero_dom = _make_full_metrics(0.80)
    cand_zero_dom["channels"]["harmony_code"]["n_seqs"] = 0
    r_zd = evaluate_e19_kill_gates(cand_zero_dom, u_ref, **good_kw)
    assert r_zd["all_passed"] is False and r_zd["failed_gates"] == ["G5"]

    # 5. ctrl_tokens_eval == 0 -> G6 fails closed
    cand_zero_ctrl = {**cand_ok, "ctrl_tokens_eval": 0}
    r_zc = evaluate_e19_kill_gates(cand_zero_ctrl, u_ref, **good_kw)
    assert r_zc["all_passed"] is False and r_zc["failed_gates"] == ["G6"]

    # 6. max_lp_diff >= 0.02 or missing -> G8 fails closed
    for bad_lp in (0.025, 0.02, None, float("nan")):
        r_lp = evaluate_e19_kill_gates(cand_ok, u_ref, **{**good_kw, "max_lp_diff": bad_lp})
        assert r_lp["all_passed"] is False and r_lp["failed_gates"] == ["G8"]

    # 7. smoke_skipped=True -> G8 fails closed even with smoke_loops=0, smoke_truncs=0
    r_sk = evaluate_e19_kill_gates(cand_ok, u_ref, **{**good_kw, "smoke_skipped": True})
    assert r_sk["all_passed"] is False and r_sk["failed_gates"] == ["G8"]

    # 8. file_bytes <= 0 or None -> G8 fails closed
    for bad_fb in (0, -100, None):
        r_fb = evaluate_e19_kill_gates(cand_ok, u_ref, **{**good_kw, "file_bytes": bad_fb})
        assert r_fb["all_passed"] is False and r_fb["failed_gates"] == ["G8"]


def test_map_stem_subject_rejects_non_stem_and_maps_stats_and_cs() -> None:
    # Non-STEM / trap subjects must NEVER map to engineering (or any STEM bucket!)
    for bad in (
        "Economics",
        "Macroeconomics",
        "Ethics",
        "Business",
        "Law",
        "Philosophy",
        "Psychology",
        "History",
        "Health",
        "Other",
        "",
    ):
        assert _map_stem_subject(bad) is None, f"Expected None for {bad!r}, got {_map_stem_subject(bad)!r}"

    # Statistics -> math (NEVER engineering!)
    assert _map_stem_subject("Statistics") == "math"
    assert _map_stem_subject("Probability and Statistics") == "math"
    assert _map_stem_subject("Mathematics") == "math"

    # CS / Computer Science -> engineering
    assert _map_stem_subject("CS") == "engineering"
    assert _map_stem_subject("cs") == "engineering"
    assert _map_stem_subject("Computer Science") == "engineering"
    assert _map_stem_subject("Electrical Engineering") == "engineering"

    # Other STEM buckets
    assert _map_stem_subject("Physics") == "physics"
    assert _map_stem_subject("Biochemistry") == "chemistry"
    assert _map_stem_subject("Molecular Biology") == "biology"


def _write_tiny_synthetic_gguf(path: Path, tensors: List[Tuple[str, np.ndarray]]) -> None:
    """Build a minimal valid GGUF v3 file with F32 tensors aligned to 32 bytes."""
    align = 32
    header = bytearray()
    header += b"GGUF"
    header += struct.pack("<IQQ", 3, len(tensors), 1)
    k_align = b"general.alignment"
    header += struct.pack("<Q", len(k_align)) + k_align + struct.pack("<II", 4, align)

    rel_off = 0
    raw_blobs: List[bytes] = []
    for name, arr in tensors:
        raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        nb = name.encode("utf-8")
        header += struct.pack("<Q", len(nb)) + nb
        header += struct.pack("<I", len(arr.shape))
        for d in arr.shape:
            header += struct.pack("<Q", int(d))
        header += struct.pack("<I", 0)  # GGML_TYPE_F32 = 0
        header += struct.pack("<Q", rel_off)
        pad = (-len(raw)) % align
        raw_blobs.append(raw + b"\x00" * pad)
        rel_off += len(raw) + pad

    hdr_pad = (-len(header)) % align
    with open(path, "wb") as f:
        f.write(header)
        f.write(b"\x00" * hdr_pad)
        for blob in raw_blobs:
            f.write(blob)


def test_stream_export_patched_gguf_bit_exact_and_releases_cpu_cache(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    w0_orig = rng.standard_normal((16, 8)).astype(np.float32)
    w1_orig = rng.standard_normal((8, 8)).astype(np.float32)
    n0_orig = rng.standard_normal((16,)).astype(np.float32)

    src_gguf = tmp_path / "tiny_src.gguf"
    _write_tiny_synthetic_gguf(
        src_gguf,
        [
            ("blk.0.attn_k.weight", w0_orig),
            ("blk.0.ffn_down.weight", w1_orig),
            ("blk.0.attn_norm.weight", n0_orig),
        ],
    )

    w0_new = (w0_orig * 1.125 + 0.05).astype(np.float32)
    w1_new = (w1_orig * 0.875 - 0.02).astype(np.float32)
    n0_new = (n0_orig + 0.25).astype(np.float32)

    class _MockLin:
        def __init__(self, out_arr: np.ndarray) -> None:
            self._out = np.ascontiguousarray(out_arr).view(np.uint8).reshape(-1).copy()
            self._raw_blocks_cpu = self._out.copy()
            self._gidx_cpu = np.zeros(4, dtype=np.int16)
            self._signs_cpu = np.zeros(4, dtype=np.uint8)

        def export_raw_bytes(self) -> np.ndarray:
            return self._out.copy()

    class _MockModel:
        def __init__(self) -> None:
            self.gguf_linear_map = {
                "blk.0.attn_k.weight": _MockLin(w0_new),
                "blk.0.ffn_down.weight": _MockLin(w1_new),
            }
            self.gguf_norm_map = {
                "blk.0.attn_norm.weight": nn.Parameter(torch.from_numpy(n0_new.copy())),
            }

        def export_patched_tensors(self) -> Dict[str, np.ndarray]:
            out = {k: m.export_raw_bytes() for k, m in self.gguf_linear_map.items()}
            for k, p in self.gguf_norm_map.items():
                out[k] = p.detach().cpu().numpy().astype(np.float32)
            return out

    m_ref = _MockModel()
    dst_ref = tmp_path / "dst_ref.gguf"
    stats_ref = patch_gguf_inplace(src_gguf, dst_ref, m_ref.export_patched_tensors())

    m_stream = _MockModel()
    dst_stream = tmp_path / "dst_stream.gguf"
    stats_stream = stream_export_patched_gguf(m_stream, src_gguf, dst_stream)

    assert dst_stream.read_bytes() == dst_ref.read_bytes(), "Streaming export differs from patch_gguf_inplace!"
    assert stats_stream == stats_ref
    for mod in m_stream.gguf_linear_map.values():
        assert mod._raw_blocks_cpu is None
        assert mod._gidx_cpu is None
        assert mod._signs_cpu is None


def test_modal_sprint_e19_cli_flag_parity_and_container_specs() -> None:
    # Build minimal stub for `modal` so scripts/modal_sprint.py imports cleanly in local venv
    fn_specs: Dict[str, Dict[str, Any]] = {}

    class _FakeImage:
        def entrypoint(self, *_a: Any, **_kw: Any) -> "_FakeImage":
            return self

        def pip_install(self, *_a: Any, **_kw: Any) -> "_FakeImage":
            return self

        def env(self, *_a: Any, **_kw: Any) -> "_FakeImage":
            return self

        def run_commands(self, *_a: Any, **_kw: Any) -> "_FakeImage":
            return self

    class _FakeApp:
        def __init__(self, name: str) -> None:
            self.name = name

        def function(self, **kwargs: Any):
            def _dec(fn: Any) -> Any:
                fn_specs[fn.__name__] = kwargs
                fn.remote = fn
                return fn
            return _dec

        def local_entrypoint(self):
            def _dec(fn: Any) -> Any:
                return fn
            return _dec

    fake_modal = ModuleType("modal")
    fake_modal.App = _FakeApp  # type: ignore[attr-defined]
    fake_modal.Volume = SimpleNamespace(from_name=lambda *a, **kw: SimpleNamespace(commit=lambda: None))  # type: ignore[attr-defined]
    fake_modal.Image = SimpleNamespace(from_registry=lambda *a, **kw: _FakeImage())  # type: ignore[attr-defined]

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "modal_sprint.py"
    spec = importlib.util.spec_from_file_location("_test_modal_sprint", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"modal": fake_modal}):
        spec.loader.exec_module(mod)

    # 1. Verify exact Modal container resource specs & split Stage 2 / Stage 3
    assert not hasattr(mod, "sprint_e19_compile_h100")
    assert fn_specs["sprint_prep_v3_cpu"]["cpu"] == 4.0
    assert fn_specs["sprint_prep_v3_cpu"]["memory"] == 16384
    assert fn_specs["sprint_prep_v3_cpu"]["timeout"] == 1200

    assert fn_specs["sprint_prep_v3_gpu_h200"]["gpu"] == "H200"
    assert fn_specs["sprint_prep_v3_gpu_h200"]["cpu"] == 4.0
    assert fn_specs["sprint_prep_v3_gpu_h200"]["memory"] == 49152
    assert fn_specs["sprint_prep_v3_gpu_h200"]["timeout"] == 2700

    assert fn_specs["sprint_e19_stage2_h100"]["gpu"] == "H100"
    assert fn_specs["sprint_e19_stage2_h100"]["cpu"] == 4.0
    assert fn_specs["sprint_e19_stage2_h100"]["memory"] == 49152
    assert fn_specs["sprint_e19_stage2_h100"]["timeout"] == 1500

    assert fn_specs["sprint_e19_stage3_h200"]["gpu"] == "H200"
    assert fn_specs["sprint_e19_stage3_h200"]["cpu"] == 4.0
    assert fn_specs["sprint_e19_stage3_h200"]["memory"] == 49152
    assert fn_specs["sprint_e19_stage3_h200"]["timeout"] == 3000

    # 2. Intercept _exec_bounded & test all 4 E19 actions + fail-closed required args + override preservation
    recorded: List[Dict[str, Any]] = []

    def _fake_exec(job: str, bundle_b64: str, cmd: str, work_s: int, hw_label: str, omp_threads: int = 4) -> Dict[str, object]:
        recorded.append({"job": job, "cmd": cmd, "work_s": work_s, "hw_label": hw_label, "omp_threads": omp_threads})
        return {"status": "ok"}

    def _parse_run_sprint_cmd(cmd: str) -> Any:
        toks = shlex.split(cmd.replace("$OUT", "/results/out"))
        assert toks[:3] == ["python", "-m", "nagi_quant.run_sprint"], f"Unexpected cmd prefix: {toks[:4]}"
        cap: List[Any] = []
        subcmd_fn = {
            "prep-v3-cpu": "cmd_prep_v3_cpu",
            "prep-v3-gpu": "cmd_prep_v3_gpu",
            "e19-tail-opkl": "cmd_e19_tail_opkl",
        }[toks[3]]
        with patch.object(sys, "argv", ["run_sprint.py"] + toks[3:]), patch.object(run_sprint, subcmd_fn, side_effect=cap.append):
            run_sprint.main()
        assert len(cap) == 1
        return cap[0]

    with patch.object(mod, "_exec_bounded", side_effect=_fake_exec), patch.object(mod, "_build_bundle", return_value=b"x"):
        # Fail-closed required arg checks BEFORE .remote()
        with pytest.raises(ValueError, match="cpu-dir"):
            mod.main(action="prep_v3_gpu_h200", job="j0")
        with pytest.raises(ValueError, match="prep-dir"):
            mod.main(action="e19_stage2_h100", job="j0")
        with pytest.raises(ValueError, match="prep-dir"):
            mod.main(action="e19_stage3_h200", job="j0", s1a_gguf="s2/model.gguf")
        with pytest.raises(ValueError, match="s1a-gguf"):
            mod.main(action="e19_stage3_h200", job="j0", prep_dir="p1")
        assert len(recorded) == 0

        # Action 1: prep_v3_cpu (verify fw_docs & fw_skip forwarding + work_s=1050)
        mod.main(action="prep_v3_cpu", job="e19_cpu", fw_docs=2200, fw_skip=4500)
        r1 = recorded[-1]
        assert r1["work_s"] == 1050
        ns1 = _parse_run_sprint_cmd(r1["cmd"])
        assert ns1.fw_docs == 2200 and ns1.fw_skip == 4500

        # Action 2: prep_v3_gpu_h200 (verify work_s=2550 & default cal_seqs=1536)
        mod.main(action="prep_v3_gpu_h200", job="e19_gpu", cpu_dir="e19_cpu")
        r2 = recorded[-1]
        assert r2["work_s"] == 2550
        ns2 = _parse_run_sprint_cmd(r2["cmd"])
        assert ns2.cpu_dir == "/results/e19_cpu" and ns2.cal_seqs == 1536

        # Action 3: e19_stage2_h100 (verify work_s=1320, --skip-verify present, NO --enable-vo-gauge!)
        mod.main(action="e19_stage2_h100", job="e19_s2", prep_dir="e19_gpu")
        r3 = recorded[-1]
        assert r3["work_s"] == 1320
        toks3 = shlex.split(r3["cmd"].replace("$OUT", "/results/out"))
        assert toks3[:4] == ["python", "-m", "nagi_quant.run_apex", "e19-surgical-s1a"]
        assert "--enable-vo-gauge" not in toks3
        assert "--skip-verify" in toks3
        assert "--n-cal" in toks3 and toks3[toks3.index("--n-cal") + 1] == "1024"
        assert "--shrinkage-eta" in toks3 and toks3[toks3.index("--shrinkage-eta") + 1] == "0.28"
        assert "--cdq-passes" in toks3 and toks3[toks3.index("--cdq-passes") + 1] == "2"
        assert "--fw-frac" in toks3 and toks3[toks3.index("--fw-frac") + 1] == "0.55"

        # Action 4a: e19_stage3_h200 defaults (work_s=2800, steps=92, rkl_weight=0.35, unsloth XXS)
        mod.main(action="e19_stage3_h200", job="e19_s3", prep_dir="e19_gpu", s1a_gguf="e19_s2/Muse-E19-S1a.gguf")
        r4 = recorded[-1]
        assert r4["work_s"] == 2800
        ns4 = _parse_run_sprint_cmd(r4["cmd"])
        assert ns4.src_gguf == "/results/e19_s2/Muse-E19-S1a.gguf"
        assert ns4.steps == 92 and ns4.rkl_weight == 0.35
        assert ns4.unsloth_gguf.endswith("UD-IQ2_XXS.gguf")

        # Action 4b: intentional --steps 80 and --rkl-weight 0.0 must NEVER be silently clobbered!
        mod.main(
            action="e19_stage3_h200",
            job="e19_s3_ovr",
            prep_dir="e19_gpu",
            s1a_gguf="/results/e19_s2/Muse-E19-S1a.gguf",
            steps=80,
            rkl_weight=0.0,
        )
        r4b = recorded[-1]
        ns4b = _parse_run_sprint_cmd(r4b["cmd"])
        assert ns4b.steps == 80 and ns4b.rkl_weight == 0.0
        assert ns4b.src_gguf == "/results/e19_s2/Muse-E19-S1a.gguf"


def test_disjoint_json_templates_zero_cross_contamination() -> None:
    from nagi_quant.run_sprint import _build_disjoint_train_json_prompts

    val_p = _build_disjoint_train_json_prompts(18, template_ids=(0, 1, 2))
    tr_p = _build_disjoint_train_json_prompts(60, template_ids=(3, 4, 5))
    idx = TextDedupIndex(val_p, min_match_chars=48)
    assert all(not idx.is_contaminated(p) for p in tr_p)


def test_e19_stage23_and_sharded_pooled_eval_cli_parity() -> None:
    import importlib.util
    import types
    from unittest.mock import patch

    fn_specs: Dict[str, Dict[str, Any]] = {}

    class _FakeImage:
        @staticmethod
        def from_registry(*a, **k):
            return _FakeImage()

        def pip_install(self, *a, **k):
            return self

        def entrypoint(self, *a, **k):
            return self

        def env(self, *a, **k):
            return self

        def run_commands(self, *a, **k):
            return self

    class _FakeApp:
        def __init__(self, *a, **k):
            pass

        def function(self, **kwargs):
            def _dec(fn):
                fn_specs[fn.__name__] = kwargs
                fn.remote = fn
                return fn

            return _dec

        def local_entrypoint(self):
            return lambda fn: fn

    fake_modal = types.SimpleNamespace(
        Image=_FakeImage,
        App=_FakeApp,
        Volume=types.SimpleNamespace(from_name=lambda *a, **k: object()),
    )
    ms_path = Path(__file__).resolve().parents[1] / "scripts" / "modal_sprint.py"
    spec = importlib.util.spec_from_file_location("modal_sprint_e19_s23_test", ms_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"modal": fake_modal}):
        spec.loader.exec_module(mod)

    assert fn_specs["sprint_e19_stage23_h200"]["gpu"] == "H200"
    assert fn_specs["sprint_e19_stage23_h200"]["cpu"] == 4.0
    assert fn_specs["sprint_e19_stage23_h200"]["memory"] == 49152
    assert fn_specs["sprint_e19_stage23_h200"]["timeout"] == 3000
    assert fn_specs["sprint_pooled_eval_v2_h200"]["max_containers"] == 4

    recorded_steps: List[Any] = []
    recorded_eval: List[Any] = []
    mod._exec_bounded_steps = lambda job, b64, steps_cmds, work_s, hw_label, omp_threads=4: (
        recorded_steps.append({"steps": steps_cmds, "work_s": work_s, "hw": hw_label}) or {"status": "ok"}
    )
    mod._exec_bounded = lambda job, b64, cmd, work_s, hw_label, omp_threads=4: (
        recorded_eval.append({"cmd": cmd, "work_s": work_s, "hw": hw_label}) or {"status": "ok"}
    )
    mod.main(action="e19_stage23_h200", job="e19_s23", prep_dir="e19_prep_v3_gpu")
    assert len(recorded_steps) == 1 and len(recorded_steps[0]["steps"]) == 2
    s2_cmd = recorded_steps[0]["steps"][0][1]
    s3_cmd = recorded_steps[0]["steps"][1][1]
    assert "--skip-verify" in s2_cmd and "--enable-vo-gauge" not in s2_cmd
    assert "$OUT/stage2_s1a/'Muse-Glimmer-1.5-30B-Nagi-E19-S1a.gguf'" in s3_cmd
    assert "--steps 92" in s3_cmd

    mod.main(
        action="pooled_eval_v2_h200",
        job="e19_sh1",
        gguf="/results/x.gguf",
        tasks="math",
        math_start=250,
        math_end=500,
        n_samples=3,
        temperature=0.6,
        top_p=0.95,
    )
    assert "--math-start 250 --math-end 500" in recorded_eval[0]["cmd"]
    assert "--top-k 40" in recorded_eval[0]["cmd"]



