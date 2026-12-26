"""Fast CPU-only unit tests for E21 Ultimate:
1. Stage 2 surgical plans (`plan_e21_s2_zeronope_l23_qtypes`, `plan_e21_s2_18swa_allnope_l3q8_qtypes`)
2. Huber(FKL) and hybrid tail penalties vs 4*JSD saturation + legacy jsd4 parity
3. Per-domain `beta_targets_by_domain` cap (`0.986`), `--beta-upper 0.994` G7/Polyak rejection, and `fw_max` Polyak acceptance
4. `--onpolicy-domains harmony_code` filtering & length-bucketed `micro_bs=2` pairing
5. `_run_chat_and_health_batch` censoring (`n_missing > 0`, `complete_ok=False`, `require_complete=True`)
6. Synthetic adversarial OOD loop probes (16 unique prompts, 0 overlap, 192-gen budget, `J_OOD` ranking)
7. `pooled-eval-v2` seed continuity (`0..4` vs `0..2` + `3..4`) & `merge_pooled_eval_v2_receipts` exact `n=5` merge + disjoint check
8. `scripts/modal_sprint.py` AST/syntax check, `max_containers=4`, `retries=0`, and new E21 modes/flags
"""

from __future__ import annotations

import argparse
import ast
import gzip
import importlib.util
import inspect
import json
import shlex
import sys
import threading
import time
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from nagi_quant import e20_core, e20_pipeline, run_apex, run_sprint
from nagi_quant.e20_core import (
    DOMAIN_NAME_TO_ID,
    DOMAIN_ORDER,
    UNSLOTH_VAL128_BETA_FLOORS,
    build_stratified_batch_order,
    check_e20_kill_gates,
    compute_beta_targets_by_domain,
    compute_polyak_sweep_steps,
    e20_loss_and_metrics,
    load_and_merge_e20_datasets,
    polyak_accepts_e20,
    register_e20_tail_opkl_parser,
    sort_macro_batch_by_length,
)
from nagi_quant.eval_harness import merge_pooled_eval_v2_receipts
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
from nagi_quant.run_sprint import TextDedupIndex, cmd_pooled_eval_v2


MAX_GGUF_BYTES = 10_737_418_240
BASE_UNSLOTH_BYTES = 10_740_580_128


def _make_unsloth_topology() -> Dict[str, SimpleNamespace]:
    """Exact 52-layer Muse-Glimmer-1.5-30B Unsloth UD-IQ2_XXS tensor qtype topology."""
    s2_tidx: Dict[str, SimpleNamespace] = {
        "token_embd.weight": SimpleNamespace(qtype_id=TYPE_Q3_K, n_elements=202048 * 6656),
        "output.weight": SimpleNamespace(qtype_id=TYPE_IQ3_S, n_elements=202048 * 6656),
    }
    protected_q4k_layers = set(range(16, 20)) | set(range(24, 28))
    q4k_attn_q_layers = protected_q4k_layers | set(range(28, 48))
    for il in range(52):
        p = f"blk.{il}"
        # Real Unsloth UD-IQ2_XXS KV layout: L0-3=IQ2_S, L16-19 & L24-27 & L28-50 (excl. L43, L51)=Q4_K, rest=IQ3_XXS
        kv_q = (
            TYPE_IQ2_S
            if il < 4
            else (TYPE_Q4_K if (il in protected_q4k_layers or (il >= 28 and il not in (43, 51))) else TYPE_IQ3_XXS)
        )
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


def _make_val128(scale: float = 1.0, betas: Optional[Dict[str, float]] = None, **overrides: Any) -> Dict[str, Any]:
    b = dict(UNSLOTH_VAL128_BETA_FLOORS) if betas is None else dict(betas)
    d: Dict[str, Any] = {
        "composite": 0.125 * scale,
        "channels": {
            "fineweb": {
                "n_seqs": 48,
                "kl": 0.14 * scale,
                "p99": 1.4 * scale,
                "max": 8.0 * scale,
                "frac_gt1": 0.025 * scale,
                "margin": 0.05 * scale,
                "beta_top10": b["fineweb"],
            },
            "college_stem": {
                "n_seqs": 32,
                "kl": 0.15 * scale,
                "p99": 1.5 * scale,
                "beta_top10": b["college_stem"],
            },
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
    d.update(overrides)
    if "fw_max" in overrides:
        d["channels"]["fineweb"]["max"] = overrides["fw_max"]
    return d


def _load_modal_sprint_mocked() -> Tuple[Any, Dict[str, Dict[str, Any]]]:
    fn_specs: Dict[str, Dict[str, Any]] = {}

    class _FakeImage:
        @staticmethod
        def from_registry(*a: Any, **k: Any) -> "_FakeImage":
            return _FakeImage()

        def pip_install(self, *a: Any, **k: Any) -> "_FakeImage":
            return self

        def entrypoint(self, *a: Any, **k: Any) -> "_FakeImage":
            return self

        def env(self, *a: Any, **k: Any) -> "_FakeImage":
            return self

        def run_commands(self, *a: Any, **k: Any) -> "_FakeImage":
            return self

    class _FakeApp:
        def __init__(self, *a: Any, **k: Any) -> None:
            pass

        def function(self, **kwargs: Any) -> Callable[[Any], Any]:
            def _dec(fn: Any) -> Any:
                fn_specs[fn.__name__] = kwargs
                fn.remote = fn
                return fn

            return _dec

        def local_entrypoint(self) -> Callable[[Any], Any]:
            return lambda fn: fn

    fake_modal = types.SimpleNamespace(
        Image=_FakeImage,
        App=_FakeApp,
        Volume=types.SimpleNamespace(from_name=lambda *a, **k: object()),
    )
    ms_path = Path(__file__).resolve().parents[1] / "scripts" / "modal_sprint.py"
    spec = importlib.util.spec_from_file_location("modal_sprint_e21_test", ms_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"modal": fake_modal}):
        spec.loader.exec_module(mod)
    return mod, fn_specs


# ---------------------------------------------------------------------------
# 1. Stage 2 E21 Plans: Exact Bytes & Structural Invariants
# ---------------------------------------------------------------------------

def test_e21_stage2_plans_exact_bytes_and_invariants() -> None:
    s2_tidx = _make_unsloth_topology()
    orig_q = {nm: entry.qtype_id for nm, entry in s2_tidx.items()}

    # Plan 1: plan_e21_s2_zeronope_l23_qtypes
    plan_l23, info_l23 = run_apex.plan_e21_s2_zeronope_l23_qtypes(
        s2_tidx, n_layer=52, base_gguf_bytes=BASE_UNSLOTH_BYTES
    )
    assert info_l23["projected_total_bytes"] == 10_737_332_000
    assert info_l23["projected_total_bytes"] < MAX_GGUF_BYTES
    assert info_l23["margin_bytes"] == MAX_GGUF_BYTES - 10_737_332_000 == 86_240
    assert info_l23["donor_savings_bytes"] == 10_223_616
    assert info_l23["upgrade_cost_bytes"] == 6_975_488
    assert info_l23["net_delta_bytes"] == -3_248_128
    assert info_l23["n_donors"] == 12
    assert info_l23["n_nope_attn_q_changed"] == 0
    assert info_l23["n_attn_output_changed"] == 0
    assert info_l23["n_ffn_changed"] == 0
    assert info_l23["n_kv_upgraded"] == 20
    assert info_l23["kv_q8_tensors"] == []
    assert plan_l23["blk.23.attn_k.weight"] == TYPE_Q4_K
    assert plan_l23["blk.23.attn_v.weight"] == TYPE_Q4_K

    donors_l23 = [nm for nm, q in plan_l23.items() if orig_q.get(nm) == TYPE_Q4_K and q == TYPE_IQ4_XS]
    assert len(donors_l23) == 12
    for nm in donors_l23:
        assert ".attn_q." in nm
        assert int(nm.split(".")[1]) % 4 != 3, f"Global NoPE donor forbidden: {nm}"
    kv_q4k_l23 = [
        nm for nm, q in plan_l23.items()
        if (".attn_k." in nm or ".attn_v." in nm) and q == TYPE_Q4_K and orig_q[nm] != TYPE_Q4_K
    ]
    assert len(kv_q4k_l23) == 20
    assert "blk.23.attn_k.weight" in kv_q4k_l23 and "blk.23.attn_v.weight" in kv_q4k_l23

    # Plan 2: plan_e21_s2_18swa_allnope_l3q8_qtypes
    plan_18, info_18 = run_apex.plan_e21_s2_18swa_allnope_l3q8_qtypes(
        s2_tidx, n_layer=52, base_gguf_bytes=BASE_UNSLOTH_BYTES
    )
    assert info_18["projected_total_bytes"] == 10_736_985_888
    assert info_18["projected_total_bytes"] < MAX_GGUF_BYTES
    assert info_18["margin_bytes"] == MAX_GGUF_BYTES - 10_736_985_888 == 432_352
    assert info_18["donor_savings_bytes"] == 15_335_424
    assert info_18["upgrade_cost_bytes"] == 11_741_184
    assert info_18["net_delta_bytes"] == -3_594_240
    assert info_18["n_donors"] == 18
    assert info_18["n_nope_attn_q_changed"] == 0
    assert info_18["n_attn_output_changed"] == 0
    assert info_18["n_ffn_changed"] == 0
    assert info_18["n_kv_upgraded"] == 30

    donors_18 = [nm for nm, q in plan_18.items() if orig_q.get(nm) == TYPE_Q4_K and q == TYPE_IQ4_XS]
    assert len(donors_18) == 18
    for nm in donors_18:
        assert ".attn_q." in nm, f"Expected attn_q-only donors, got {nm}"
        assert ".attn_output." not in nm
        assert int(nm.split(".")[1]) % 4 != 3, f"Global NoPE donor forbidden: {nm}"
    assert all(plan_18[f"blk.{il}.attn_output.weight"] == orig_q[f"blk.{il}.attn_output.weight"] for il in range(52))

    kv_q4k_18 = [
        nm for nm, q in plan_18.items()
        if (".attn_k." in nm or ".attn_v." in nm) and q == TYPE_Q4_K and orig_q[nm] != TYPE_Q4_K
    ]
    kv_q8_18 = [
        nm for nm, q in plan_18.items()
        if (".attn_k." in nm or ".attn_v." in nm) and q == TYPE_Q8_0
    ]
    assert len(kv_q4k_18) == 28
    assert set(kv_q8_18) == {"blk.3.attn_k.weight", "blk.3.attn_v.weight"}
    assert set(info_18["kv_q8_tensors"]) == {"blk.3.attn_k.weight", "blk.3.attn_v.weight"}

    # ALL 13/13 Global NoPE layers (il % 4 == 3) MUST have K/V >= Q4_K (Q4_K or Q8_0)
    nope_layers = list(range(3, 52, 4))
    assert len(nope_layers) == 13
    for il in nope_layers:
        for proj in ("attn_k", "attn_v"):
            nm = f"blk.{il}.{proj}.weight"
            assert plan_18[nm] in (TYPE_Q4_K, TYPE_Q8_0), f"Global NoPE {nm} below Q4_K: {plan_18[nm]}"
    assert plan_18["output.weight"] == orig_q["output.weight"]


# ---------------------------------------------------------------------------
# 2. Huber(FKL) and Hybrid Tail Penalties vs 4*JSD Saturation + Legacy Parity
# ---------------------------------------------------------------------------

def test_e21_huber_fkl_and_hybrid_tail_penalties_vs_jsd4_saturation() -> None:
    torch.manual_seed(202621)
    B, T, V, K = 2, 10, 64, 16
    z_t = torch.randn(B, T, V) * 2.0
    p_t = F.softmax(z_t, dim=-1)
    tp, ti = torch.topk(p_t, k=K, dim=-1)
    tl = (1.0 - tp.sum(dim=-1)).clamp_min(1e-7)

    # 1. Exact parity with legacy "jsd4" mode
    z_a = (z_t + 0.4 * torch.randn_like(z_t)).detach().requires_grad_(True)
    z_b = z_a.detach().clone().requires_grad_(True)
    l_def, m_def = e20_loss_and_metrics(z_a, ti, tp, tl, beta_tail=0.35, tau0=0.25, huber_delta=1.0)
    l_jsd, m_jsd = e20_loss_and_metrics(
        z_b, ti, tp, tl, beta_tail=0.35, tau0=0.25, huber_delta=1.0, tail_target="jsd4"
    )
    l_def.backward()
    l_jsd.backward()
    assert torch.allclose(l_def, l_jsd, atol=1e-7, rtol=1e-6)
    assert torch.allclose(m_def["loss_tail"], m_jsd["loss_tail"], atol=1e-7, rtol=1e-6)
    assert torch.allclose(z_a.grad, z_b.grad, atol=1e-7, rtol=1e-6)

    # 2. Extreme outlier token (p_0 = 0.90, student q_0 = 1e-4 -> fkl > 3.0 where 4*JSD saturates)
    p_out = torch.full((1, 1, K), 0.09 / (K - 1), dtype=torch.float32)
    p_out[0, 0, 0] = 0.90
    tl_out = torch.tensor([[0.01]], dtype=torch.float32)
    ti_out = torch.arange(K, dtype=torch.long).view(1, 1, K)
    q_out = torch.full((V,), (1.0 - 1e-4) / (V - 1), dtype=torch.float32)
    q_out[0] = 1e-4
    z_out_base = torch.log(q_out).view(1, 1, V)

    def _run_tail_only(**tail_kw: Any) -> Tuple[float, float, float, float]:
        z_in = z_out_base.clone().requires_grad_(True)
        loss, m = e20_loss_and_metrics(
            z_in, ti_out, p_out, tl_out,
            fkl_off_weight=0.0, jsd4_off_weight=0.0,
            lambda_margin=0.0, lambda_beta_tgt=0.0, lambda_beta_floor=0.0,
            huber_delta=1.0,
            **tail_kw,
        )
        loss.backward()
        # Restorative gradient on crushed token 0 is -dL/dz_0 > 0 (pushes z_0 upward)
        restorative = float(-z_in.grad[0, 0, 0].item())
        return restorative, float(m["loss_tail"].item()), float(m["fkl"].item()), float(m["jsd4"].item())

    g_jsd4, lt_jsd4, fkl_v, jsd4_v = _run_tail_only(tail_target="jsd4", beta_tail=0.50, tau0=0.25)
    assert fkl_v > 3.0, f"Expected extreme outlier fkl > 3.0, got {fkl_v}"
    assert jsd4_v < 2.78, f"Expected 4*JSD bounded by 4*ln(2), got {jsd4_v}"
    assert g_jsd4 < 0.01, f"Expected 4*JSD tail gradient to saturate on extreme outlier, got {g_jsd4}"

    g_fkl, lt_fkl, _, _ = _run_tail_only(
        tail_target="fkl", beta_tail=0.50, tau0=0.35, beta_tail_fkl=0.50, tau0_fkl=0.35
    )
    assert lt_fkl > 0.0
    assert g_fkl > 0.25, f"Expected strong positive Huber(FKL) restorative gradient, got {g_fkl}"
    assert g_fkl > 50.0 * max(g_jsd4, 1e-9), f"Huber(FKL) grad ({g_fkl}) must dominate saturated 4*JSD ({g_jsd4})"

    g_hyb, lt_hyb, _, _ = _run_tail_only(
        tail_target="hybrid",
        beta_tail=0.0,
        beta_tail_fkl=0.35,
        tau0_fkl=0.35,
        beta_tail_jsd4=0.20,
        tau0_jsd4=0.25,
    )
    assert lt_hyb > 0.0 and lt_hyb > lt_jsd4 * 0.4
    assert g_hyb > 0.15, f"Expected strong positive hybrid restorative gradient, got {g_hyb}"
    assert g_hyb > 20.0 * max(g_jsd4, 1e-9)

    # 3. Exact match p == q produces 0 tail penalty in all 3 modes
    for kw in (
        {"tail_target": "jsd4", "beta_tail": 0.50, "tau0": 0.25},
        {"tail_target": "fkl", "beta_tail": 0.50, "tau0": 0.35, "beta_tail_fkl": 0.50, "tau0_fkl": 0.35},
        {"tail_target": "hybrid", "beta_tail": 0.0, "beta_tail_fkl": 0.35, "tau0_fkl": 0.35, "beta_tail_jsd4": 0.20, "tau0_jsd4": 0.25},
    ):
        _, m0 = e20_loss_and_metrics(
            z_t, ti, tp, tl,
            fkl_off_weight=0.0, jsd4_off_weight=0.0,
            lambda_margin=0.0, lambda_beta_tgt=0.0, lambda_beta_floor=0.0,
            **kw,
        )
        assert float(m0["loss_tail"].item()) == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# 3. Per-Domain beta_targets_by_domain Cap, --beta-upper 0.994, & Polyak fw_max
# ---------------------------------------------------------------------------

def test_e21_beta_targets_cap_beta_upper_g7_and_polyak_fw_max_improvement() -> None:
    torch.manual_seed(1337)
    B, T, V, K = 1, 16, 64, 16
    z_t = torch.randn(B, T, V) * 2.0
    pt = F.softmax(z_t, dim=-1)
    tp, ti = torch.topk(pt, k=K, dim=-1)
    tl = (1.0 - tp.sum(dim=-1)).clamp_min(1e-7)
    z_t10 = z_t.gather(-1, ti[..., :10])
    t10_c = z_t10 - z_t10.mean(dim=-1, keepdim=True)

    # Per-domain target formula: min(floor_d + offset, cap) via compute_beta_targets_by_domain
    offset = 0.008
    cap = 0.986
    targets = compute_beta_targets_by_domain(
        UNSLOTH_VAL128_BETA_FLOORS, offset=offset, cap=cap
    )
    assert targets is not None
    # college_stem floor = 0.98318 -> 0.98318 + 0.008 = 0.99118 MUST be capped at 0.986
    assert targets["college_stem"] == pytest.approx(0.986, abs=1e-9)
    assert targets["fineweb"] == pytest.approx(UNSLOTH_VAL128_BETA_FLOORS["fineweb"] + offset, abs=1e-9)
    assert all(v <= cap + 1e-12 for v in targets.values())
    # Legacy offset < 0 disables per-domain target capping (falls back to 1.0)
    assert compute_beta_targets_by_domain(UNSLOTH_VAL128_BETA_FLOORS, offset=-1.0, cap=0.986) is None
    # Periodic Polyak sweep schedule check (168 steps, every 34 -> 5 sweeps incl. final)
    assert compute_polyak_sweep_steps(168, polyak_every=34, skip_polyak=False) == {34, 68, 102, 136, 168}
    assert compute_polyak_sweep_steps(120, polyak_every=0, skip_polyak=False) == {60, 120}

    loss_sig = inspect.signature(e20_loss_and_metrics).parameters

    def _beta_grad_at(beta_val: float, use_targets: bool) -> Tuple[float, float]:
        b_var = torch.tensor(beta_val, requires_grad=True)
        extra_kw: Dict[str, Any] = {}
        if use_targets:
            if "beta_targets_by_domain" in loss_sig:
                extra_kw["beta_targets_by_domain"] = targets
            if "beta_target_offset" in loss_sig:
                extra_kw["beta_target_offset"] = offset
            if "beta_target_cap" in loss_sig:
                extra_kw["beta_target_cap"] = cap
        loss_b, m_b = e20_loss_and_metrics(
            b_var * z_t, ti, tp, tl,
            domain_ids=torch.tensor([DOMAIN_NAME_TO_ID["college_stem"]]),
            top10_logits=t10_c,
            beta_floors_by_domain=UNSLOTH_VAL128_BETA_FLOORS,
            fkl_off_weight=0.0, jsd4_off_weight=0.0,
            beta_tail=0.0, lambda_margin=0.0,
            lambda_beta_tgt=6.0, lambda_beta_floor=0.0,
            **extra_kw,
        )
        loss_b.backward()
        return float(m_b["loss_beta"].item()), float(b_var.grad.item())

    # At beta == cap (0.986): zero pull above cap!
    lb_cap, g_cap = _beta_grad_at(0.986, use_targets=True)
    assert lb_cap < 1e-6 and abs(g_cap) < 1e-4

    # At beta == 0.992 (> 0.986): dL/dbeta > 0 (pulls DOWN to 0.986, NEVER up toward 1.0!)
    lb_hi, g_hi = _beta_grad_at(0.992, use_targets=True)
    assert lb_hi > 0.0 and g_hi > 0.0, f"Expected positive dL/dbeta pulling down to cap 0.986, got {g_hi}"

    # Legacy mode (no cap/targets): at beta == 0.992, dL/dbeta < 0 (pulls UP toward 1.0)
    _, g_leg = _beta_grad_at(0.992, use_targets=False)
    assert g_leg < 0.0

    # G7 & polyak_accepts_e20 rejection under beta_upper=0.994 when any domain hits 1.0079
    u_val = _make_val128(1.0)
    clean_betas = {
        "fineweb": 0.97400,
        "college_stem": 0.98400,
        "harmony_math": 0.96850,
        "harmony_code": 0.97550,
        "harmony_sci_chat": 0.95400,
    }
    cand_ok = _make_val128(0.84, clean_betas)
    verify_ok = {"top1_matches": 3, "total": 3, "max_lp_diff": 0.012}
    smoke_ok = {"total_loops": 0, "total_truncs": 0, "pass": True}

    p_ok, r_ok = check_e20_kill_gates(
        cand_ok, u_val, verify_ok, smoke_ok,
        gguf_bytes=10_736_719_648, output_norm_ratio=1.0, beta_upper=0.994,
    )
    assert p_ok is True, f"Clean candidate should pass under beta_upper=0.994: {r_ok}"

    poly_sig = inspect.signature(polyak_accepts_e20).parameters
    poly_upper_kw = "beta_upper" if "beta_upper" in poly_sig else "beta_max"

    for dom in DOMAIN_ORDER:
        bad_betas = {**clean_betas, dom: 1.0079}
        cand_hi = _make_val128(0.84, bad_betas, composite=0.120)
        p_bad, r_bad = check_e20_kill_gates(
            cand_hi, u_val, verify_ok, smoke_ok,
            gguf_bytes=10_736_719_648, output_norm_ratio=1.0, beta_upper=0.994,
        )
        assert p_bad is False and "G7" in r_bad["failed_gates"]
        assert r_bad["gates"]["G7"]["domains"][dom]["passed"] is False

        vb_clean = _make_val128(0.84, clean_betas, composite=0.130)
        ok_p, reason_p = polyak_accepts_e20(cand_hi, vb_clean, u_val, **{poly_upper_kw: 0.994})
        assert ok_p is False and dom in reason_p

    # polyak_accepts_e20 ACCEPTS strict fw_max improvement even when starting above u_val128["fw_max"] (8.0)
    vb_hi_max = _make_val128(0.84, clean_betas, composite=0.130, fw_max=10.5)
    va_imp_max = _make_val128(0.84, clean_betas, composite=0.125, fw_max=8.3)
    ok_imp, reason_imp = polyak_accepts_e20(va_imp_max, vb_hi_max, u_val, **{poly_upper_kw: 0.994})
    assert ok_imp is True, f"Expected Polyak to accept strict fw_max 10.5->8.3 improvement, got {reason_imp}"

    # Still REJECTS fw_max regression when already above u_val128["fw_max"]
    va_reg_max = _make_val128(0.84, clean_betas, composite=0.125, fw_max=10.8)
    ok_reg, _ = polyak_accepts_e20(va_reg_max, vb_hi_max, u_val, **{poly_upper_kw: 0.994})
    assert ok_reg is False

    # Parser wiring check for all new E21 Stage 3 flags
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    register_e20_tail_opkl_parser(sub)
    ns = ap.parse_args([
        "e20-tail-opkl", "--out", "/tmp/o", "--prep-dir", "/tmp/p", "--src-gguf", "/tmp/s.gguf",
        "--tail-target", "hybrid", "--beta-tail-fkl", "0.35", "--tau0-fkl", "0.35",
        "--beta-tail-jsd4", "0.20", "--tau0-jsd4", "0.25",
        "--beta-target-offset", "0.008", "--beta-target-cap", "0.986", "--beta-upper", "0.994",
        "--onpolicy-domains", "harmony_code", "--longcot-dir", "/tmp/lc", "--val-long-dir", "/tmp/vl",
        "--polyak-every", "24", "--polyak-sweep-seqs", "32", "--polyak-mults", "1.0,0.33,0.10",
    ])
    assert ns.tail_target == "hybrid"
    assert ns.beta_tail_fkl == pytest.approx(0.35)
    assert ns.tau0_fkl == pytest.approx(0.35)
    assert ns.beta_tail_jsd4 == pytest.approx(0.20)
    assert ns.tau0_jsd4 == pytest.approx(0.25)
    assert ns.beta_target_offset == pytest.approx(0.008)
    assert ns.beta_target_cap == pytest.approx(0.986)
    assert ns.beta_upper == pytest.approx(0.994)
    assert ns.onpolicy_domains == "harmony_code"
    assert ns.longcot_dir == "/tmp/lc"
    assert ns.val_long_dir == "/tmp/vl"
    assert ns.polyak_every == 24
    assert ns.polyak_sweep_seqs == 32
    assert ns.polyak_mults == "1.0,0.33,0.10"


# ---------------------------------------------------------------------------
# 4. --onpolicy-domains Filtering & Length-Bucketed micro_bs=2 Pairing
# ---------------------------------------------------------------------------

def test_e21_onpolicy_domain_filtering_and_length_bucketed_micro_batches(tmp_path: Path) -> None:
    prep_d = tmp_path / "prep"
    op_d = tmp_path / "onpolicy"
    prep_d.mkdir()
    op_d.mkdir()

    def _save_ds(path: Path, doms: List[int], seq_len: int, is_on: bool) -> None:
        n = len(doms)
        torch.save({
            "input_ids": torch.randint(1, 50, (n, seq_len)),
            "domain_ids": torch.tensor(doms, dtype=torch.long),
            "top_idx": torch.randint(0, 50, (n, seq_len - 1, 8), dtype=torch.int32),
            "top_prob": torch.full((n, seq_len - 1, 8), 0.1, dtype=torch.float16),
            "tail_prob": torch.full((n, seq_len - 1), 0.2, dtype=torch.float16),
            "top10_logits": torch.randn(n, seq_len - 1, 8).half(),
            "valid_mask": torch.ones((n, seq_len - 1), dtype=torch.bool),
            "is_on_policy": torch.full((n,), 1 if is_on else 0, dtype=torch.uint8),
        }, path)

    _save_ds(prep_d / "teacher_train_v3.pt", [0, 1, 2, 3, 4], seq_len=12, is_on=False)
    _save_ds(op_d / "onpolicy_targets.pt", [2, 2, 3, 3, 4, 4], seq_len=12, is_on=True)

    merged = load_and_merge_e20_datasets(prep_d, op_d, onpolicy_domains="harmony_code")
    on_mask = merged["is_on_policy"]
    off_mask = ~on_mask
    assert int(off_mask.sum().item()) == 5
    assert int(on_mask.sum().item()) == 2
    on_doms = merged["domain_ids"][on_mask].tolist()
    assert on_doms == [DOMAIN_NAME_TO_ID["harmony_code"]] * 2
    assert DOMAIN_NAME_TO_ID["harmony_math"] not in on_doms
    assert DOMAIN_NAME_TO_ID["harmony_sci_chat"] not in on_doms
    # Off-policy math & sci_chat remain untouched
    assert sorted(merged["domain_ids"][off_mask].tolist()) == [0, 1, 2, 3, 4]

    # Requesting a domain absent from on-policy targets MUST raise
    with pytest.raises((ValueError, RuntimeError)):
        load_and_merge_e20_datasets(prep_d, op_d, onpolicy_domains="fineweb")

    # Length-bucketed micro_bs=2 via sort_macro_batch_by_length pairs 2048 seqs together inside every macro-batch
    n_macro = 10
    macro_bs = 16
    dom_ids = ([0] * 60 + [1] * 30 + [2] * 20 + [3] * 20 + [4] * 10) + ([2] * 10 + [3] * 10)
    is_on = [0] * 140 + [1] * 20
    seq_lens = [1024] * 140 + [2048] * 20
    assert len(dom_ids) == n_macro * macro_bs == 160

    order = build_stratified_batch_order(dom_ids, is_on, macro_bs=macro_bs, seed=42)
    assert sorted(order) == list(range(160))

    mixed_pairs = 0
    long_pairs = 0
    for b in range(0, 160, macro_bs):
        raw_batch = order[b : b + macro_bs]
        batch = sort_macro_batch_by_length(raw_batch, seq_lens)
        assert sorted(batch) == sorted(raw_batch)
        n_long_in_batch = sum(1 for idx in batch if seq_lens[idx] == 2048)
        assert n_long_in_batch == 2, f"Expected 2 long (2048) seqs in macro-batch {b//macro_bs}, got {n_long_in_batch}"
        for k in range(0, macro_bs, 2):
            l0, l1 = seq_lens[batch[k]], seq_lens[batch[k + 1]]
            if l0 == 2048 and l1 == 2048:
                long_pairs += 1
            elif (l0 == 2048) != (l1 == 2048):
                mixed_pairs += 1
    assert long_pairs == 10 and mixed_pairs == 0, (
        f"Expected all 2048 seqs paired together in micro_bs=2 (long_pairs={long_pairs}, mixed_pairs={mixed_pairs})"
    )


# ---------------------------------------------------------------------------
# 5. _run_chat_and_health_batch Censoring & require_complete=True
# ---------------------------------------------------------------------------

def test_e21_run_chat_and_health_batch_censoring_and_require_complete() -> None:
    jobs = [("he", i, 0, f"Prompt {i}") for i in range(6)]
    gate = threading.Event()

    def _fake_chat(port: int, prompt: str, max_tokens: int, **kw: Any) -> Tuple[str, str, int, int]:
        idx = int(prompt.split()[-1])
        if idx >= 4:
            gate.wait(timeout=3.0)
            raise TimeoutError("Simulated slot timeout")
        return (f"def f{idx}(): return {idx}", "quick check", 20, 40)

    def _fake_tok(port: int, text: str, add_special: bool = False) -> List[int]:
        return list(range(1, 30))

    # Case A: 2/6 missing slots with require_complete=True -> n_missing==2, complete_ok=False, counted as failures
    try:
        with (
            patch.object(e20_pipeline, "_chat_one_full", side_effect=_fake_chat),
            patch.object(e20_pipeline, "_tokenize_server", side_effect=_fake_tok),
        ):
            recs, stats = e20_pipeline._run_chat_and_health_batch(
                18999,
                jobs,
                arm_name="censor_test",
                max_tokens=512,
                temperature=0.6,
                top_p=0.95,
                top_k=40,
                seed_base=42,
                parallel=6,
                deadline_ts=time.time() + 0.15,
                require_complete=True,
                return_stats=True,
            )
    finally:
        gate.set()

    assert len(recs) == 4
    assert stats["n_expected"] == 6 and stats["n_completed"] == 4
    assert stats["n_missing"] == 2 and stats["missing_runaways"] == 2
    assert stats["complete_ok"] is False
    assert stats["require_complete"] is True
    assert stats["n_loops_completed"] == 0 and stats["n_truncs_completed"] == 0
    assert stats["n_loops"] == 2 and stats["n_truncs"] == 2
    assert stats["loop_reasons"]["missing_runaway"] == 2
    assert len(stats["missing_jobs"]) == 2

    # Same missing slots with require_complete=False -> still complete_ok=False & n_missing==2, not added to n_loops
    sum_relaxed = e20_pipeline._summarize_arm_recs(
        list(recs), n_expected=6, require_complete=False, missing_jobs=stats["missing_jobs"]
    )
    assert sum_relaxed["n_missing"] == 2 and sum_relaxed["complete_ok"] is False
    assert sum_relaxed["n_loops"] == 0 and sum_relaxed["n_truncs"] == 0

    # Hard gate MUST fail on incomplete batch (n_missing > 0)
    ok_gate, reasons_gate, checks_gate = e20_pipeline.evaluate_e21_ood_hard_gate(
        file_bytes=10_736_985_888,
        n_completed=4,
        n_missing=2,
        total_loops_3ch=0,
        total_truncs=0,
        n_expected=6,
    )
    assert ok_gate is False and checks_gate["complete_ok"] is False
    assert any("incomplete_batch" in r for r in reasons_gate)

    # Case B: All 6/6 slots succeed -> n_missing == 0 and complete_ok is True
    with (
        patch.object(e20_pipeline, "_chat_one_full", return_value=("def ok(): return 1", "fine", 20, 40)),
        patch.object(e20_pipeline, "_tokenize_server", side_effect=_fake_tok),
    ):
        recs_ok, stats_ok = e20_pipeline._run_chat_and_health_batch(
            18999,
            jobs,
            arm_name="complete_test",
            max_tokens=512,
            temperature=0.6,
            top_p=0.95,
            top_k=40,
            seed_base=42,
            parallel=6,
            require_complete=True,
            return_stats=True,
        )
    assert len(recs_ok) == 6
    assert stats_ok["n_missing"] == 0 and stats_ok["complete_ok"] is True
    assert stats_ok["n_loops"] == 0 and stats_ok["n_truncs"] == 0


# ---------------------------------------------------------------------------
# 6. Synthetic Adversarial OOD Loop Probes (16 Prompts, 0 Overlap, 192 Gens, J_OOD)
# ---------------------------------------------------------------------------

def test_e21_adversarial_ood_probes_zero_overlap_budget_192_and_j_ood_ranking() -> None:
    raw_probes = e20_pipeline._E21_SYNTHETIC_ADVERSARIAL_PROBES
    assert len(raw_probes) == 16, f"Expected exactly 16 adversarial OOD loop probes, got {len(raw_probes)}"
    probe_ids = [p["id"] for p in raw_probes]
    probes = [str(p["prompt"]) for p in raw_probes]
    assert len(set(probe_ids)) == 16, "All 16 probe IDs must be unique"
    normed = [" ".join(p.lower().split()) for p in probes]
    assert len(set(normed)) == 16, "All 16 adversarial OOD loop prompts must be unique"
    assert all(len(p.strip()) >= 80 for p in probes), "Every OOD probe must be a substantial original prompt"

    # Zero 12-gram & 48-char overlap against mock benchmark items
    mock_benchmarks = [
        "Solve the following math problem: Find the number of ordered pairs of positive integers (a, b) such that a^2 + b^2 = 2025.",
        "Complete the following Python function `def order_by_points(nums)` which sorts a given list of integers in ascending order according to the sum of their digits.",
        "Complete the following Python function `def prime_fib(n: int)` that returns the n-th number that is both a Fibonacci number and a prime number.",
        "Determine the exact thermodynamic Gibbs free energy change of an ideal gas expanding isothermally at 298 K from 1.0 L to 4.5 L.",
        "Return a valid JSON object matching the schema with required keys user_id, timestamp_iso, items, and total_cents.",
    ]
    dedup_idx = TextDedupIndex(mock_benchmarks, min_match_chars=48)
    bm_12grams = set().union(*(e20_pipeline._word_12grams(bm) for bm in mock_benchmarks))
    for idx, probe in enumerate(probes):
        assert not dedup_idx.is_contaminated(probe), f"OOD probe #{idx} overlapped mock benchmark (48-char)!"
        assert not (e20_pipeline._word_12grams(probe) & bm_12grams), f"OOD probe #{idx} shared a 12-gram with benchmark!"

    # Verify exact 192-gen total budget (Bucket1 32*2 + Bucket2 32*2 + Bucket3 16*4 = 192)
    b1 = [f"math_{i}" for i in range(32)]
    b2 = [f"code_{i}" for i in range(32)]
    b3 = list(raw_probes)
    jobs_192 = (
        [("ood_probe", i, sid, p["prompt"]) for i, p in enumerate(b3) for sid in range(4)]
        + [("ood_math", i, sid, p) for i, p in enumerate(b1) for sid in range(2)]
        + [("ood_code", i, sid, p) for i, p in enumerate(b2) for sid in range(2)]
    )
    assert len(jobs_192) == 32 * 2 + 32 * 2 + 16 * 4 == 192

    # Hard gate + continuous J_OOD ranking: clean lower-KL non-truncated candidate strictly beats dirty/higher-KL
    u_val128 = _make_val128(1.0)
    u_val_long = {"tail_1024_2048_kl": 0.160}
    clean_betas = {
        "fineweb": 0.97400,
        "college_stem": 0.98400,
        "harmony_math": 0.96850,
        "harmony_code": 0.97550,
        "harmony_sci_chat": 0.95400,
    }
    clean_val128 = _make_val128(0.84, clean_betas, fw_max=7.2)
    clean_val128["overall"] = {"kl": 0.115}
    u_val128["overall"] = {"kl": 0.138}
    clean_val_long = {"tail_1024_2048_kl": 0.130}

    worse_betas = {**clean_betas, "college_stem": 0.99200}
    worse_val128 = _make_val128(0.95, worse_betas, fw_max=8.5)
    worse_val128["overall"] = {"kl": 0.132}
    worse_val_long = {"tail_1024_2048_kl": 0.175}

    # Hard gate passes clean non-truncated candidate and disqualifies truncated/looping candidate
    ok_clean, reasons_clean, _ = e20_pipeline.evaluate_e21_ood_hard_gate(
        file_bytes=10_736_985_888,
        n_completed=192,
        n_missing=0,
        total_loops_3ch=0,
        total_truncs=0,
        val_128=clean_val128,
        unsloth_val_128=u_val128,
        beta_upper=0.994,
        n_expected=192,
    )
    assert ok_clean is True, f"Clean candidate should pass hard gate: {reasons_clean}"

    ok_trunc, reasons_trunc, _ = e20_pipeline.evaluate_e21_ood_hard_gate(
        file_bytes=10_736_985_888,
        n_completed=192,
        n_missing=0,
        total_loops_3ch=0,
        total_truncs=2,
        val_128=clean_val128,
        unsloth_val_128=u_val128,
        beta_upper=0.994,
        n_expected=192,
    )
    assert ok_trunc is False and any("total_truncs" in r for r in reasons_trunc)

    j_clean, comp_clean = e20_pipeline.compute_e21_j_ood_score(
        val_128=clean_val128,
        unsloth_val_128=u_val128,
        val_long_2048=clean_val_long,
        unsloth_val_long_2048=u_val_long,
        ood_math_mean_tok=1100.0,
        unsloth_ood_math_mean_tok=1150.0,
        ood_acc_128=0.82,
    )
    j_worse, comp_worse = e20_pipeline.compute_e21_j_ood_score(
        val_128=worse_val128,
        unsloth_val_128=u_val128,
        val_long_2048=worse_val_long,
        unsloth_val_long_2048=u_val_long,
        ood_math_mean_tok=900.0,
        unsloth_ood_math_mean_tok=1150.0,
        ood_acc_128=0.72,
    )
    assert j_clean is not None and j_worse is not None
    assert j_clean < j_worse, f"Expected J_OOD to rank clean lower-KL candidate better: {j_clean} >= {j_worse}"
    assert comp_clean["len_penalty"] == 0.0 and comp_worse["len_penalty"] > 0.0


# ---------------------------------------------------------------------------
# 7. pooled-eval-v2 Seed Continuity & merge_pooled_eval_v2_receipts
# ---------------------------------------------------------------------------

def test_e21_pooled_eval_v2_seed_continuity_and_merge_receipts(tmp_path: Path) -> None:
    gguf = tmp_path / "dummy.gguf"
    gguf.write_bytes(b"GGUF" + b"\x00" * 64)

    fake_benches = {
        "math500": [
            {"problem": "Compute 2 + 2.", "answer": "4"},
            {"problem": "Compute 3 * 5.", "answer": "15"},
        ],
        "mmlu_pro_stem": [
            {"question": "Atomic number of carbon?", "options": ["4", "6", "8", "12"], "answer": "B", "category": "chemistry"},
            {"question": "SI unit of force?", "options": ["Joule", "Newton", "Watt", "Pascal"], "answer": "B", "category": "physics"},
        ],
        "humaneval": [
            {
                "task_id": "HumanEval/0",
                "prompt": "def add_one(x: int) -> int:\n    \"\"\"Return x + 1.\"\"\"\n",
                "test": "def check(candidate):\n    assert candidate(2) == 3\n",
                "entry_point": "add_one",
            },
            {
                "task_id": "HumanEval/1",
                "prompt": "def double(x: int) -> int:\n    \"\"\"Return 2 * x.\"\"\"\n",
                "test": "def check(candidate):\n    assert candidate(4) == 8\n",
                "entry_point": "double",
            },
        ],
        "json200": [
            {
                "prompt": "Return JSON with key a as integer.",
                "schema": {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]},
            },
            {
                "prompt": "Return JSON with key b as string.",
                "schema": {"type": "object", "properties": {"b": {"type": "string"}}, "required": ["b"]},
            },
        ],
    }

    def _run_eval(out_dir: Path, n_samples: int, seed_start: int, skip_json: bool) -> Tuple[Dict[str, Any], Dict[Tuple[str, int, int], int]]:
        seen_seeds: Dict[Tuple[str, int, int], int] = {}

        def _fake_chat(port: int, prompt: str, max_tokens: int, **kw: Any) -> Tuple[str, str, int, int]:
            sd = int(kw["seed"])
            # Deterministic response keyed strictly by (prompt, seed) so seed parity guarantees byte-exact output!
            if "2 + 2" in prompt:
                ans = "\\boxed{4}" if (sd % 2 == 0) else "\\boxed{5}"
                return (ans, f"seed={sd}", 15, 25)
            if "3 * 5" in prompt:
                return ("\\boxed{15}", f"seed={sd}", 15, 25)
            if "carbon" in prompt:
                ans = "Answer: B" if (sd % 3 != 0) else "Answer: A"
                return (ans, f"seed={sd}", 18, 22)
            if "force" in prompt:
                return ("Answer: B", f"seed={sd}", 18, 22)
            if "add_one" in prompt:
                code = "```python\ndef add_one(x: int) -> int:\n    return x + 1\n```"
                return (code, f"seed={sd}", 20, 30)
            if "double" in prompt:
                code = "```python\ndef double(x: int) -> int:\n    return 2 * x\n```"
                return (code, f"seed={sd}", 20, 30)
            if "key a" in prompt:
                return ('{"a": 7}', "", 12, 10)
            return ('{"b": "ok"}', "", 12, 10)

        def _fake_tok(port: int, text: str, add_special: bool = False) -> List[int]:
            return [1, 2, 3, 4, 5]

        args = argparse.Namespace(
            out=str(out_dir),
            cache=str(tmp_path / "cache"),
            gguf=str(gguf),
            parallel=4,
            threads_http=2,
            ctx_size=2048,
            max_tokens=1024,
            tasks="math,mmlu,he,json",
            math_start=0,
            math_end=0,
            n_samples=n_samples,
            seed_start=seed_start,
            skip_json=skip_json,
            temperature=0.6,
            top_p=0.95,
            top_k=40,
            seed_base=42,
            reasoning_effort="low",
            port=18997,
        )
        with (
            patch.object(run_sprint, "_load_eval_benchmarks", return_value=fake_benches),
            patch.object(run_sprint, "_start_llama_server_v2", return_value=(object(), tmp_path / "s.log")),
            patch.object(run_sprint, "_stop_llama_server"),
            patch.object(run_sprint, "_chat_one_full", side_effect=_fake_chat),
            patch.object(run_sprint, "_tokenize_server", side_effect=_fake_tok),
        ):
            cmd_pooled_eval_v2(args)

        summary = json.loads((out_dir / "pooled_eval_v2_summary.json").read_text(encoding="utf-8"))
        with gzip.open(out_dir / "raw_responses.jsonl.gz", "rt", encoding="utf-8") as gf:
            for line in gf:
                rec = json.loads(line)
                key = (rec["task"], rec["idx"], rec["sample_id"])
                rc = rec["reasoning_content"]
                seen_seeds[key] = int(rc.split("=")[1]) if rc.startswith("seed=") else -1
        return summary, seen_seeds

    full_dir = tmp_path / "full_n5"
    shard_a_dir = tmp_path / "shard_0_2"
    shard_b_dir = tmp_path / "shard_3_4"
    merged_dir = tmp_path / "merged_n5"

    full_sum, full_seeds = _run_eval(full_dir, n_samples=5, seed_start=0, skip_json=False)
    sum_a, seeds_a = _run_eval(shard_a_dir, n_samples=3, seed_start=0, skip_json=False)
    sum_b, seeds_b = _run_eval(shard_b_dir, n_samples=2, seed_start=3, skip_json=True)

    # Exact seed continuity & disjoint shards
    assert sum_a["sample_ids"] == [0, 1, 2]
    assert sum_b["sample_ids"] == [3, 4] and sum_b["skip_json"] is True
    assert not any(k[0] == "json" for k in seeds_b)
    assert set(seeds_a.keys()).isdisjoint(set(seeds_b.keys()))
    combined_seeds = {**seeds_a, **seeds_b}
    assert combined_seeds == full_seeds, "Split shard seeds (0..2 + 3..4) must exactly match contiguous n=5 seeds!"

    # Exact n=5 merge parity
    merged_sum = merge_pooled_eval_v2_receipts(
        [shard_a_dir, shard_b_dir],
        out_dir=merged_dir,
        benches=fake_benches,
        expected_samples=5,
        strict_coverage=True,
        grade_he=True,
    )
    assert merged_sum["n_samples"] == 5
    assert merged_sum["sample_ids"] == [0, 1, 2, 3, 4]
    assert merged_sum["n_total"] == full_sum["n_total"] == 32
    assert (merged_dir / "raw_responses.jsonl.gz").exists()
    assert (merged_dir / "pooled_eval_v2_summary.json").exists()

    for key in (
        "math500_v2_pct",
        "math500_avg_k_pct",
        "math500_maj_k_pct",
        "mmlu_pro_stem_v2_pct",
        "mmlu_pro_stem_avg_k_pct",
        "mmlu_pro_stem_maj_k_pct",
        "humaneval_pct",
        "humaneval_avg_k_pct",
        "strict_json_pct",
        "macro_3bench_v2_pct",
    ):
        assert merged_sum["strict_audit_v2"][key] == full_sum["strict_audit_v2"][key], (
            f"Merged vs contiguous n=5 mismatch on {key}: {merged_sum['strict_audit_v2'][key]} != {full_sum['strict_audit_v2'][key]}"
        )
    assert merged_sum["strict_audit_v2"]["math500_pass_k_pct"] == 100.0
    assert merged_sum["flags"] == full_sum["flags"]

    # Disjoint assertion: overlapping receipts MUST raise ValueError
    with pytest.raises(ValueError, match="(?i)overlap|disjoint"):
        merge_pooled_eval_v2_receipts(
            [shard_a_dir, shard_a_dir],
            benches=fake_benches,
            expected_samples=5,
            strict_coverage=False,
            grade_he=False,
        )


# ---------------------------------------------------------------------------
# 8. modal_sprint.py AST/Syntax Check, Parallel Limits, & New E21 Modes
# ---------------------------------------------------------------------------

def test_e21_modal_sprint_ast_parallel_limits_and_new_modes() -> None:
    ms_path = Path(__file__).resolve().parents[1] / "scripts" / "modal_sprint.py"
    source = ms_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(ms_path))

    # Pure AST verification of @app.function decorator kwargs (max_containers, retries, scaledown_window, timeout)
    dec_kwargs: Dict[str, Dict[str, Any]] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute) and dec.func.attr == "function":
                    kw_map: Dict[str, Any] = {}
                    for kw in dec.keywords:
                        if kw.arg is not None and isinstance(kw.value, ast.Constant):
                            kw_map[kw.arg] = kw.value.value
                    dec_kwargs[node.name] = kw_map

    expected_limits = {
        "sprint_e20_stage2_h200": {"max_containers": 4, "retries": 0, "scaledown_window": 2, "min_containers": 0, "buffer_containers": 0, "timeout": 1320},
        "sprint_e20_stage3_h200": {"max_containers": 4, "retries": 0, "scaledown_window": 2, "min_containers": 0, "buffer_containers": 0, "timeout": 3120},
        "sprint_pooled_eval_v2_h200": {"max_containers": 4, "retries": 0, "scaledown_window": 2, "min_containers": 0, "buffer_containers": 0, "timeout": 2700},
        "sprint_e21_longcot_prep_h200": {"max_containers": 2, "retries": 0, "scaledown_window": 2, "min_containers": 0, "buffer_containers": 0, "timeout": 1800},
        "sprint_e21_ood_gate_h200": {"max_containers": 4, "retries": 0, "scaledown_window": 2, "min_containers": 0, "buffer_containers": 0, "timeout": 1320},
    }
    for fn_name, exp in expected_limits.items():
        assert fn_name in dec_kwargs, f"Missing Modal function {fn_name} in modal_sprint.py"
        for k, v in exp.items():
            assert dec_kwargs[fn_name].get(k) == v, f"{fn_name} decorator {k}={dec_kwargs[fn_name].get(k)} != {v}"

    # Dynamic wiring verification with mocked modal
    mod, _ = _load_modal_sprint_mocked()
    recorded: List[Dict[str, Any]] = []
    mod._exec_bounded = lambda job, b64, cmd, work_s, hw_label, omp_threads=4: (
        recorded.append({"job": job, "cmd": cmd, "work_s": work_s, "hw": hw_label}) or {"status": "ok"}
    )

    # Stage 2 with V-O gauge enabled + new E21 plan
    mod.main(
        action="e20_stage2_h200", job="e21_s2_vo", prep_dir="e19_prep_v3_gpu",
        plan="s2_18swa_allnope_l3q8", enable_vo_gauge=True, vo_gauge_layers="0,1,2,3",
    )
    assert recorded[-1]["work_s"] == 1050
    cmd_s2 = recorded[-1]["cmd"]
    assert "--plan 's2_18swa_allnope_l3q8'" in cmd_s2
    assert "--enable-vo-gauge --vo-gauge-layers '0,1,2,3'" in cmd_s2

    # Stage 2 with V-O gauge disabled omits flag
    mod.main(action="e20_stage2_h200", job="e21_s2_plain", prep_dir="e19_prep_v3_gpu", plan="s2_zeronope_l23")
    assert "--enable-vo-gauge" not in recorded[-1]["cmd"]
    assert "--plan 's2_zeronope_l23'" in recorded[-1]["cmd"]

    # Stage 3 with ALL new E21 args & relative path resolution under /results/
    mod.main(
        action="e20_stage3_h200", job="e21_s3_run", prep_dir="e19_prep_v3_gpu",
        s1a_gguf="e21_s2/s2.gguf", onpolicy_dir="e20_op",
        tail_target="hybrid", beta_tail_fkl=0.35, tau0_fkl=0.35,
        beta_tail_jsd4=0.20, tau0_jsd4=0.25,
        beta_target_offset=0.008, beta_target_cap=0.986, beta_upper=0.994,
        onpolicy_domains="harmony_code", longcot_dir="e21_lc_v1", val_long_dir="e21_lc_v1",
        polyak_every=24, polyak_sweep_seqs=32, polyak_mults="1.0,0.33,0.10",
        skip_smoke=True,
    )
    assert recorded[-1]["work_s"] == 2850
    cmd_s3 = recorded[-1]["cmd"]
    for frag in (
        "--tail-target 'hybrid'",
        "--beta-tail-fkl 0.35",
        "--tau0-fkl 0.35",
        "--beta-tail-jsd4 0.2",
        "--tau0-jsd4 0.25",
        "--beta-target-offset 0.008",
        "--beta-target-cap 0.986",
        "--beta-upper 0.994",
        "--onpolicy-domains 'harmony_code'",
        "--longcot-dir '/results/e21_lc_v1'",
        "--val-long-dir '/results/e21_lc_v1'",
        "--polyak-every 24",
        "--polyak-sweep-seqs 32",
        "--polyak-mults '1.0,0.33,0.10'",
        "--skip-smoke",
    ):
        assert frag in cmd_s3, f"Missing '{frag}' in Stage 3 cmd: {cmd_s3}"

    # pooled_eval_v2 with seed_start & skip_json
    mod.main(
        action="pooled_eval_v2_h200", job="e21_eval_s34", gguf="e21_s3/out.gguf",
        n_samples=2, seed_start=3, skip_json=True, temperature=0.6,
    )
    assert recorded[-1]["work_s"] == 2460
    cmd_ev = recorded[-1]["cmd"]
    assert "--seed-start 3" in cmd_ev and "--skip-json" in cmd_ev and "--n-samples 2" in cmd_ev

    # New mode: e21_longcot_prep
    mod.main(
        mode="e21_longcot_prep", job="e21_lc_prep", gguf="e21_s2/s2.gguf",
        prep_dir="e19_prep_v3_gpu", n_train=192, n_val=64, seq_len=2048,
        min_gen_tok=700, temperature=0.2, parallel=64, unsloth_gguf="/results/u.gguf",
        ood_suite="/results/e21_ood_suite_v1/suite.json",
    )
    assert recorded[-1]["work_s"] == 1620
    cmd_lc = recorded[-1]["cmd"]
    assert "python -m nagi_quant.run_sprint e21-longcot-prep" in cmd_lc
    for frag in (
        "--gguf '/results/e21_s2/s2.gguf'",
        "--bf16-dir '/results/cache/glimmer_ggufs'",
        "--prep-dir '/results/e19_prep_v3_gpu'",
        "--out-dir $OUT",
        "--n-train 192",
        "--n-val 64",
        "--seq-len 2048",
        "--min-gen-tok 700",
        "--temperature 0.2",
        "--parallel 64",
        "--work-s 1620",
        "--unsloth-gguf '/results/u.gguf'",
        "--ood-suite '/results/e21_ood_suite_v1/suite.json'",
    ):
        assert frag in cmd_lc, f"Missing '{frag}' in e21-longcot-prep cmd: {cmd_lc}"

    # New mode: e21_ood_gate
    mod.main(
        mode="e21_ood_gate", job="e21_ood_run", gguf="e21_s3/out.gguf",
        prep_dir="e19_prep_v3_gpu", val_long_dir="e21_lc_prep",
        unsloth_ood_summary="e21_ood_u/summary.json", s3_summary="e21_s3/summary.json",
        suite_cache="/results/e21_ood_suite_v1/suite.json", longcot_prompts="e21_lc_prep/prompts.json",
        bf16_dir="/results/cache/glimmer_ggufs", skip_val_eval=True,
        beta_upper=0.994, parallel=48, max_tokens=4096,
    )
    assert recorded[-1]["work_s"] == 1050
    cmd_ood = recorded[-1]["cmd"]
    assert "python -m nagi_quant.run_sprint e21-ood-gate" in cmd_ood
    for frag in (
        "--gguf '/results/e21_s3/out.gguf'",
        "--prep-dir '/results/e19_prep_v3_gpu'",
        "--val-long-dir '/results/e21_lc_prep'",
        "--out-dir $OUT",
        "--unsloth-ood-summary '/results/e21_ood_u/summary.json'",
        "--s3-summary '/results/e21_s3/summary.json'",
        "--suite-cache '/results/e21_ood_suite_v1/suite.json'",
        "--longcot-prompts '/results/e21_lc_prep/prompts.json'",
        "--bf16-dir '/results/cache/glimmer_ggufs'",
        "--skip-val-eval",
        "--beta-upper 0.994",
        "--parallel 48",
        "--max-tokens 4096",
        "--work-s 1050",
    ):
        assert frag in cmd_ood, f"Missing '{frag}' in e21-ood-gate cmd: {cmd_ood}"

    # CLI parser parity check for ALL 5 E21 Modal commands against real run_apex & run_sprint parsers!
    toks_s2 = shlex.split(cmd_s2.replace("$OUT", "/results/out"))
    parsed_s2: List[argparse.Namespace] = []
    with (
        patch.object(sys, "argv", ["run_apex"] + toks_s2[3:]),
        patch.object(run_apex, "cmd_e20_surgical_s2", side_effect=parsed_s2.append),
    ):
        run_apex.main()
    assert len(parsed_s2) == 1
    assert parsed_s2[0].plan == "s2_18swa_allnope_l3q8"
    assert parsed_s2[0].enable_vo_gauge is True
    assert parsed_s2[0].vo_gauge_layers == "0,1,2,3"

    for cmd_str, target_fn in (
        (cmd_s3, "nagi_quant.e20_core.cmd_e20_tail_opkl"),
        (cmd_lc, "nagi_quant.e20_pipeline.cmd_e21_longcot_prep"),
        (cmd_ood, "nagi_quant.e20_pipeline.cmd_e21_ood_gate"),
        (cmd_ev, "nagi_quant.run_sprint.cmd_pooled_eval_v2"),
    ):
        toks = shlex.split(cmd_str.replace("$OUT", "/results/out"))
        parsed: List[argparse.Namespace] = []
        with (
            patch.object(sys, "argv", ["run_sprint"] + toks[3:]),
            patch(target_fn, side_effect=lambda a: parsed.append(a)),
        ):
            run_sprint.main()
        assert len(parsed) == 1, f"CLI parser failed for: {cmd_str}"


# ---------------------------------------------------------------------------
# 9. Rev1B Regression Tests: MBPP Test Split & Multi-Def Signature,
#    exit_prob_mean Prompt-Header Masking, & Merged BPE Shard Loop Union
# ---------------------------------------------------------------------------

def test_e21_rev1b_mbpp_split_filter_and_multidef_signature() -> None:
    base_desc = "Write a Python function that simplifies rational pairs and returns the reduced denominator sum."
    multi_ref = (
        "def _gcd_helper(a: int, b: int) -> int:\n"
        "    while b:\n"
        "        a, b = b, a % b\n"
        "    return a\n\n"
        "def sum_reduced_denoms(pairs: list) -> int:\n"
        "    return sum(d // _gcd_helper(n, d) for n, d in pairs)\n"
    )
    row_ok = {
        "task_id": 11,
        "prompt": base_desc,
        "code": multi_ref,
        "test_list": ["assert sum_reduced_denoms([(2, 4), (3, 9)]) == 5"],
    }
    spec = e20_pipeline._extract_mbpp_ood_spec(row_ok)
    assert spec is not None
    assert spec["sig_block"].startswith("def sum_reduced_denoms(pairs: list) -> int:")
    assert "_gcd_helper" not in spec["sig_block"]
    assert "# Example: assert sum_reduced_denoms(" in spec["sig_block"]

    # Official MBPP test split bounds: [11..510] inclusive (supports both int and "Mbpp/<id>")
    assert e20_pipeline._extract_mbpp_ood_spec({**row_ok, "task_id": 510}) is not None
    assert e20_pipeline._extract_mbpp_ood_spec({**row_ok, "task_id": "Mbpp/250"}) is not None
    assert e20_pipeline._extract_mbpp_ood_spec({**row_ok, "task_id": None}) is not None
    for bad_tid in (2, 10, 511, 974, "Mbpp/10", "Mbpp/511"):
        assert e20_pipeline._extract_mbpp_ood_spec({**row_ok, "task_id": bad_tid}) is None, (
            f"Expected task_id={bad_tid!r} outside [11..510] to be rejected"
        )

    # No matching def signature -> must return None (never emit example-only block)
    row_nomatch = {
        **row_ok,
        "test_list": ["assert nonexistent_entrypoint([(2, 4)]) == 5"],
    }
    assert e20_pipeline._extract_mbpp_ood_spec(row_nomatch) is None


def test_e21_rev1b_exit_prob_mean_prompt_header_masking() -> None:
    V, T_seq, K = 16, 10, 8
    exit_ids = [14, 15]
    # prompt_len=5 -> positions 0..3 predict prompt tokens x[:, 1..4]; positions 4..8 predict completion x[:, 5..9]
    input_ids = torch.tensor([[1, 2, 14, 3, 4, 5, 6, 15, 7, 8]], dtype=torch.long)
    # Build deterministic logits: at pos=1 (predicting prompt exit tok 14) prob ~0.99;
    # at pos=6 (predicting completion exit tok 15) prob ~0.25.
    logits_fixed = torch.zeros((1, T_seq, V), dtype=torch.float32)
    logits_fixed[0, 1, 14] = 8.0
    logits_fixed[0, 6, 15] = float(torch.log(torch.tensor(5.0)).item())  # exp(ln 5) / (15 + 5) = 0.25

    class _ConstLogitModel(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return logits_fixed[:, : x.shape[1], :].to(x.device)

    p_t = F.softmax(logits_fixed[:, :-1, :], dim=-1)
    tp, ti = torch.topk(p_t, k=K, dim=-1)
    tl = (1.0 - tp.sum(dim=-1)).clamp_min(1e-7)
    val_long_raw = {
        "input_ids": input_ids,
        "top_idx": ti.to(torch.int32),
        "top_prob": tp.to(torch.float16),
        "tail_prob": tl.to(torch.float16),
        "valid_mask": torch.ones((1, T_seq - 1), dtype=torch.bool),
        "prompt_len": torch.tensor([5], dtype=torch.int32),
        "exit_token_ids": exit_ids,
    }
    res = e20_core.eval_val_long_2048(_ConstLogitModel(), val_long_raw, device=torch.device("cpu"), bs=1)
    # Must count ONLY completion exit token at pos=6 (prob=0.25), ignoring prompt header exit token at pos=1 (~0.99)!
    assert res["exit_tokens_eval"] == 1
    assert res["exit_prob_mean"] == pytest.approx(0.25, abs=1e-3)


def test_e21_rev1b_merge_receipts_bpe_shard_loop_union_and_metadata(tmp_path: Path) -> None:
    fake_benches = {
        "math500": [{"problem": "Compute 2 + 2.", "answer": "4"}],
        "mmlu_pro_stem": [],
        "humaneval": [],
        "json200": [],
    }
    s0 = tmp_path / "shard0"
    s1 = tmp_path / "shard1"
    merged_dir = tmp_path / "merged"
    s0.mkdir()
    s1.mkdir()

    # Shard 0: short content with repeated "ab" interspersed with unique labels (~240 chars):
    # passing completion_tokens=900 would falsely flag content-only legacy_loops (80/240 > 0.30),
    # while completion_tokens=None checks len(c) >= 1500; in full_txt[-512:] it is 80/512 < 0.30.
    rec0 = {
        "task": "math",
        "idx": 0,
        "sample_id": 0,
        "prompt_tokens": 20,
        "completion_tokens": 900,
        "reasoning_content": (
            " ".join(f"step{i}_check_bound" for i in range(45))
        ),
        "content": " ".join(f"abcd {chr(97 + i % 26)}{i}" for i in range(25)) + " \\boxed{4}",
    }
    from nagi_quant.eval_harness import analyze_generation_health as _agh
    assert _agh(rec0["content"], completion_tokens=900, max_tokens=8192)["is_loop"] is True
    assert _agh(rec0["content"], completion_tokens=None, max_tokens=8192)["is_loop"] is False
    # Shard 1: clean-looking text that offline word/char checks do NOT flag,
    # but shard summary recorded an exact BPE /tokenize 16-gram loop!
    rec1 = {
        "task": "math",
        "idx": 0,
        "sample_id": 1,
        "prompt_tokens": 20,
        "completion_tokens": 1200,
        "reasoning_content": "Subtle BPE subword loop caught online by /tokenize.",
        "content": "\\boxed{4}",
    }

    with gzip.open(s0 / "raw_responses.jsonl.gz", "wt", encoding="utf-8") as gf:
        gf.write(json.dumps(rec0) + "\n")
    (s0 / "pooled_eval_v2_summary.json").write_text(json.dumps({
        "gguf": "/results/cand.gguf",
        "temperature": 0.6,
        "top_p": 0.95,
        "reasoning_effort": "low",
        "strict_audit_v2": {"flagged_loops": []},
    }), encoding="utf-8")

    with gzip.open(s1 / "raw_responses.jsonl.gz", "wt", encoding="utf-8") as gf:
        gf.write(json.dumps(rec1) + "\n")
    (s1 / "pooled_eval_v2_summary.json").write_text(json.dumps({
        "gguf": "/results/cand.gguf",
        "temperature": 0.6,
        "top_p": 0.95,
        "reasoning_effort": "low",
        "strict_audit_v2": {
            "flagged_loops": [
                {"task": "math", "idx": 0, "sample_id": 1, "completion_tokens": 1200, "loop_reason": "16gram"}
            ]
        },
    }), encoding="utf-8")

    merged = merge_pooled_eval_v2_receipts(
        [s0, s1],
        out_dir=merged_dir,
        benches=fake_benches,
        expected_samples=2,
        strict_coverage=True,
        grade_he=False,
    )
    assert merged["legacy_comparable"]["loop_rate_legacy_pct"] == 0.0
    assert merged["strict_audit_v2"]["total_loops_full"] == 1
    assert merged["strict_audit_v2"]["loop_reasons_full"]["16gram"] == 1
    assert merged["strict_audit_v2"]["per_task_stats"]["math"]["n_loops"] == 1
    assert [(x["task"], x["idx"], x["sample_id"], x["loop_reason"]) for x in merged["strict_audit_v2"]["flagged_loops"]] == [
        ("math", 0, 1, "16gram")
    ]
    assert (merged_dir / "raw_responses.jsonl.gz").exists()
    assert (merged_dir / "pooled_eval_v2_summary.json").exists()

    # Cross-shard metadata mismatch MUST raise ValueError
    s_bad = tmp_path / "shard_bad_temp"
    s_bad.mkdir()
    with gzip.open(s_bad / "raw_responses.jsonl.gz", "wt", encoding="utf-8") as gf:
        gf.write(json.dumps(rec1) + "\n")
    (s_bad / "pooled_eval_v2_summary.json").write_text(json.dumps({
        "gguf": "/results/cand.gguf",
        "temperature": 0.2,
        "top_p": 0.95,
        "reasoning_effort": "low",
        "strict_audit_v2": {"flagged_loops": []},
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="metadata mismatch"):
        merge_pooled_eval_v2_receipts(
            [s0, s_bad], benches=fake_benches, expected_samples=2, strict_coverage=True, grade_he=False
        )
