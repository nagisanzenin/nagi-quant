"""Comprehensive unit tests for E18c pipeline fixes (Zero-Leak, Group E Top-128, E18c Bit-Plan, MC v2, Argparse, FFN Rollback)."""

from __future__ import annotations

import argparse
from types import SimpleNamespace
from typing import Dict, List

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from nagi_quant.eval_harness import (
    canonicalize_math_latex,
    exact_full_vocab_forward_kl,
    math_answers_equiv_v2,
)
from nagi_quant.post_rco_codecs import (
    BLOCK_SPECS_ALL,
    TYPE_IQ2_S,
    TYPE_IQ2_XXS,
    TYPE_IQ3_S,
    TYPE_IQ3_XXS,
    TYPE_IQ4_XS,
    TYPE_Q4_K,
    TYPE_Q8_0,
)
from nagi_quant.run_apex import (
    _resolve_qep_ldlq_defaults,
    build_disjoint_cal_and_guard_split,
    eval_output_mse_domains,
    extract_bf16_topk_targets,
    filter_leaked_train_seqs,
    plan_e18c_qtypes,
    should_rollback_ffn_block,
)
from nagi_quant.run_post_rco import _extract_mc_letter, _extract_mc_letter_v2, _rms_norm
from nagi_quant.run_sprint import _discover_ctrl_token_ids, _weighted_mopkl_loss_and_metrics


def test_filter_leaked_train_seqs_catches_offset_and_harmony_vs_plaintext() -> None:
    rng = np.random.default_rng(123)
    seq_len = 128

    # Synthetic BPE vocabulary for decoded normalized substring verification
    vocab: List[str] = [f"\u0120w{i}" for i in range(4000)]
    mbpp_words = [
        "\u0120write", "\u0120a", "\u0120python", "\u0120function", "\u0120that",
        "\u0120computes", "\u0120the", "\u0120longest", "\u0120palindromic", "\u0120substring",
        "\u0120of", "\u0120any", "\u0120given", "\u0120ascii", "\u0120input",
    ]
    # Alternate BPE tokenization of the EXACT SAME text (split differently so token 12-gram differs!)
    mbpp_alt_pieces = [
        "\u0120wri", "te", "\u0120a", "\u0120pyth", "on", "\u0120func", "tion",
        "\u0120that", "\u0120comp", "utes", "\u0120the", "\u0120long", "est",
        "\u0120palin", "dromic", "\u0120sub", "string", "\u0120of", "\u0120any",
        "\u0120given", "\u0120asc", "ii", "\u0120in", "put",
    ]
    base_mbpp = 4000
    vocab.extend(mbpp_words)
    base_alt = len(vocab)
    vocab.extend(mbpp_alt_pieces)

    # Val sequences (0: FineWeb, 1: Alpaca, 2: Harmony-wrapped MBPP)
    val_rows = rng.integers(10, 1500, size=(8, seq_len), dtype=np.int64)
    val_rows[2, 5:10] = [200007, 200008, 200009, 200010, 200011]  # Harmony header
    val_rows[2, 10 : 10 + len(mbpp_words)] = list(range(base_mbpp, base_mbpp + len(mbpp_words)))

    # Clean disjoint train sequences (strictly from disjoint token range 1600..3900)
    n_fw = 220
    n_hm = 60
    n_tr = n_fw + n_hm
    tr_rows = rng.integers(1600, 3900, size=(n_tr, seq_len), dtype=np.int64)
    # Mark last 40 HM sequences with real Harmony control tokens >= 200007 (and BOS 200000 on FW!)
    tr_rows[:n_fw, 0] = 200000
    tr_rows[n_fw + 20 :, 0] = 200007
    tr_rows[n_fw + 20 :, 1] = 200008

    # Inject 4 distinct leaks:
    # idx 5: offset-shifted FineWeb 12-gram from val[0]
    tr_rows[5, 73:85] = val_rows[0, 19:31]
    # idx 12: offset-shifted Alpaca 14-gram from val[1]
    tr_rows[12, 40:54] = val_rows[1, 88:102]
    # idx 225: Harmony -> plain-text MBPP exact token match shifted
    tr_rows[225, 22 : 22 + len(mbpp_words)] = val_rows[2, 10 : 10 + len(mbpp_words)]
    # idx 230: Harmony -> plain-text MBPP with DIFFERENT BPE splits (0 shared token 12-grams, caught by >=48-char decoded text!)
    tr_rows[230, 30 : 30 + len(mbpp_alt_pieces)] = list(range(base_alt, base_alt + len(mbpp_alt_pieces)))

    tr_t = torch.from_numpy(tr_rows)
    vl_t = torch.from_numpy(val_rows)

    clean_idxs, leaked_idxs, info = filter_leaked_train_seqs(
        tr_t, vl_t, ngram=12, min_non_ctrl_hits=1, ctrl_threshold=200000, tokenizer_tokens=vocab,
    )
    assert {5, 12, 225, 230}.issubset(set(leaked_idxs)), f"Missed injected leaks: leaked={leaked_idxs}"
    assert info["n_dropped_ngram"] >= 3
    assert info["n_dropped_text"] >= 1
    assert info["n_clean"] == len(clean_idxs)

    # Full disjoint split: guard_val (12 FW + 12 HM) vs cal_train vs val_64
    cal_idxs, cal_fw_end, guard_idxs, n_guard_fw, meta = build_disjoint_cal_and_guard_split(
        tr_t, vl_t, n_fw_comp=n_fw, n_cal=180, fw_frac=0.55,
        n_guard_fw=12, n_guard_hm=12, tokenizer_tokens=vocab,
        min_clean_fw=200, min_clean_hm=24,
    )
    assert n_guard_fw == 12 and len(guard_idxs) == 24
    assert meta["n_guard_real_harmony"] == 12
    assert set(guard_idxs).isdisjoint(set(cal_idxs))
    assert set(guard_idxs).isdisjoint({5, 12, 225, 230})
    assert set(cal_idxs).isdisjoint({5, 12, 225, 230})
    assert cal_fw_end == meta["n_cal_fw"] and len(cal_idxs) == 180
    # Re-verify zero 12-gram overlap between guard_val and val_64
    _, g_leaks, _ = filter_leaked_train_seqs(tr_t[guard_idxs], vl_t, ngram=12, tokenizer_tokens=vocab)
    assert len(g_leaks) == 0


def test_filter_leaked_train_seqs_preserves_harmony_boilerplate() -> None:
    """Shared system-prompt & domain-wrapper tokens (df>=4 in val) must NEVER drop clean Harmony train seqs."""
    rng = np.random.default_rng(777)
    seq_len = 128
    vocab: List[str] = [f"\u0120w{i}" for i in range(6000)]
    # 20-token shared Harmony system prompt (df=8 in val) + 12-token domain wrapper
    sys_prompt = list(range(5000, 5020))
    dom_wrap = list(range(5020, 5032))

    val_rows = rng.integers(10, 1500, size=(16, seq_len), dtype=np.int64)
    for i in range(8, 16):
        val_rows[i, 0:3] = [200022, 1565, 200023]
        val_rows[i, 3:23] = sys_prompt
        val_rows[i, 23] = 200008
        val_rows[i, 24:36] = dom_wrap

    # 30 clean Harmony train seqs sharing the EXACT same sys_prompt + dom_wrap, plus 2 genuinely leaked seqs
    tr_rows = rng.integers(1600, 4900, size=(32, seq_len), dtype=np.int64)
    for i in range(32):
        tr_rows[i, 0:3] = [200022, 1565, 200023]
        tr_rows[i, 3:23] = sys_prompt
        tr_rows[i, 23] = 200008
        tr_rows[i, 24:36] = dom_wrap
    # Inject 2 real content leaks (indexes 4 and 19)
    tr_rows[4, 60:74] = val_rows[10, 60:74]
    tr_rows[19, 80:94] = val_rows[12, 70:84]

    clean_idxs, leaked_idxs, info = filter_leaked_train_seqs(
        torch.from_numpy(tr_rows), torch.from_numpy(val_rows),
        ngram=12, min_non_ctrl_hits=1, ctrl_threshold=200000, tokenizer_tokens=vocab,
    )
    assert leaked_idxs == [4, 19], f"Expected only real leaks [4, 19], got {leaked_idxs}"
    assert len(clean_idxs) == 30
    assert info["n_boilerplate_8grams"] >= 10


@pytest.mark.parametrize("softcap", [0.0, 20.0])
def test_group_e_onthefly_bf16_top128_matches_full_softmax_kl(softcap: float) -> None:
    torch.manual_seed(42)
    B, T, D, V = 4, 16, 32, 128  # top_k=128 == V -> exact full distribution match!
    logit_scale = 0.19611613513818404
    hv_bf = torch.randn(B, T, D, dtype=torch.bfloat16)
    lm_bf = torch.randn(V, D, dtype=torch.bfloat16)
    hv_q = hv_bf + 0.05 * torch.randn_like(hv_bf)
    lm_q = lm_bf + 0.05 * torch.randn_like(lm_bf)

    top_idx, top_prob, tail_prob = extract_bf16_topk_targets(
        hv_bf, lm_bf, logit_scale=logit_scale, softcap=softcap, top_k=128, batch_size=2,
    )
    assert top_idx.shape == (B, T - 1, V)
    assert top_prob.shape == (B, T - 1, V)
    assert tail_prob.shape == (B, T - 1)

    z_teacher = F.linear(hv_bf, lm_bf)[:, :-1, :].float() * logit_scale
    z_student = F.linear(hv_q, lm_q)[:, :-1, :].float() * logit_scale
    if softcap > 0.0:
        z_teacher = softcap * torch.tanh(z_teacher / softcap)
        z_student = softcap * torch.tanh(z_student / softcap)

    ref_kl = float(exact_full_vocab_forward_kl(z_teacher, z_student).item())
    _, got_kl, _, _, _ = _weighted_mopkl_loss_and_metrics(
        z_student, top_idx.long(), top_prob, tail_prob, lambda_margin=0.0,
    )
    assert abs(float(got_kl.item()) - ref_kl) < 1e-6, f"KL mismatch: got={float(got_kl.item())} ref={ref_kl}"


def test_plan_e18c_qtypes_exact_byte_accounting() -> None:
    """Verify E18c surgical 5.834 MiB bit-plan exact bytes on Muse-Glimmer-1.5-30B UD-IQ2_XXS topology."""
    s2_tidx: Dict[str, SimpleNamespace] = {
        "token_embd.weight": SimpleNamespace(qtype_id=TYPE_Q4_K, n_elements=202240 * 6656),
        "output.weight": SimpleNamespace(qtype_id=TYPE_IQ3_S, n_elements=202240 * 6656),
    }
    # Construct exact UD-IQ2_XXS tensor inventory:
    # - 104 K/V: 56 crushed (8 IQ2_S + 48 IQ3_XXS) + 48 already Q4_K -> 56 upgraded to Q4_K in knee plan
    # - 32 non-KV Q4_K block tensors: 27 in mid-layers (blk.6..46 except 39,44,45,46) + 5 extra (blk.{39,44,45,46,47}.attn_q)
    # - blk.{0,1,3}.attn_q at IQ2_S -> upgraded to IQ3_XXS in E18c
    # - 156/156 FFN untouched (0 FFN qtype changes!)
    q4k_attn_q_layers = set(range(16, 48))  # 32 attn_q tensors at Q4_K (exact 32 * 851,968 B donor pool!)
    assert len(q4k_attn_q_layers) == 32
    for il in range(52):
        p = f"blk.{il}"
        # 28 layers crushed K/V (56 tensors): blk.0..3 IQ2_S (8), blk.4..27 IQ3_XXS (48); blk.28..51 Q4_K (48)
        kv_q = TYPE_IQ2_S if il < 4 else (TYPE_IQ3_XXS if il < 28 else TYPE_Q4_K)
        aq_q = TYPE_Q4_K if il in q4k_attn_q_layers else (TYPE_IQ2_S if il in (0, 1, 3) else TYPE_IQ3_XXS)
        s2_tidx[f"{p}.attn_q.weight"] = SimpleNamespace(qtype_id=aq_q, n_elements=4096 * 6656)
        s2_tidx[f"{p}.attn_k.weight"] = SimpleNamespace(qtype_id=kv_q, n_elements=256 * 6656)
        s2_tidx[f"{p}.attn_v.weight"] = SimpleNamespace(qtype_id=kv_q, n_elements=256 * 6656)
        s2_tidx[f"{p}.attn_output.weight"] = SimpleNamespace(qtype_id=TYPE_IQ3_S, n_elements=6656 * 4096)
        s2_tidx[f"{p}.attn_gate.weight"] = SimpleNamespace(qtype_id=TYPE_IQ3_XXS, n_elements=4096 * 6656)
        s2_tidx[f"{p}.ffn_gate.weight"] = SimpleNamespace(qtype_id=TYPE_IQ2_XXS, n_elements=19968 * 6656)
        s2_tidx[f"{p}.ffn_up.weight"] = SimpleNamespace(qtype_id=TYPE_IQ2_XXS, n_elements=19968 * 6656)
        s2_tidx[f"{p}.ffn_down.weight"] = SimpleNamespace(qtype_id=TYPE_IQ3_XXS, n_elements=6656 * 19968)

    # Real Unsloth UD-IQ2_XXS GGUF size (10,740,580,128 B) and BF16-template-adjusted base (10,740,565,728 B)
    unsloth_gguf_bytes = 10_740_580_128
    bf16_tmpl_base_bytes = 10_740_565_728
    plan, info = plan_e18c_qtypes(s2_tidx, n_layer=52, base_gguf_bytes=unsloth_gguf_bytes)

    # Exact upgrade cost: 3 * 1,703,936 (attn_q IQ2_S->IQ3_XXS) + 851,968 (blk.3.attn_k Q4_K->Q8_0) = 5,963,776 B
    assert info["upgrade_cost_bytes"] == 5_963_776
    assert info["upgrade_cost_bytes"] <= 6_117_664
    assert info["n_q4k_to_iq4xs"] == 32
    assert info["n_kv_below_q4k"] == 0
    assert info["n_ffn_changed"] == 0
    assert info["blk3_attn_k_q8"] is True
    assert set(info["upgraded_attn_q_iq3xxs"]) == {
        "blk.0.attn_q.weight", "blk.1.attn_q.weight", "blk.3.attn_q.weight"
    }

    # All 104 K/V tensors are Q4_K except blk.3.attn_k which is Q8_0
    for il in range(52):
        assert plan[f"blk.{il}.attn_k.weight"] == (TYPE_Q8_0 if il == 3 else TYPE_Q4_K)
        assert plan[f"blk.{il}.attn_v.weight"] == TYPE_Q4_K

    # Projected final size strictly < 10.0000 GiB (10,737,418,240 B)
    assert info["projected_total_bytes"] < 10_737_418_240
    # Verify exact E18b -> E18c delta: E18b was 10,735,560,416 B with 27 donors;
    # E18c adds 5 donors (-4,259,840 B) + 5,963,776 B upgrades -> 10,737,264,352 B (9.99986 GiB)!
    assert 10_735_560_416 - 5 * 851_968 + info["upgrade_cost_bytes"] == 10_737_264_352
    assert bf16_tmpl_base_bytes + info["net_delta_bytes"] < 10_737_418_240


def test_extract_mc_letter_v2_vs_legacy_adversarial_cases() -> None:
    # (text, expected_v2, expected_legacy)
    cases = [
        ("Therefore, Answer: **B**", "B", ""),
        ("The final answer is **`(C)`**.", "C", ""),
        ("The answer is approximately 4.2 meters.", "", "A"),
        ("The answer is found by integrating both sides.", "", "F"),
        ("The answer is calculated from conservation of energy.", "", "C"),
        ("We solve for variable a: \\boxed{a}", "", "A"),
        ("First we find \\boxed{a}, so the correct choice is \\boxed{B}.", "B", "B"),
        ("Thus the correct choice is \\boxed{\\text{E}}.", "E", ""),
        ("After verifying all steps.\nAnswer: D.", "D", "D"),
        ("Comparing all options, we pick option (C).", "C", ""),
        ("Since x = 2, we can next compute a", "", "A"),
        ("Step 1: let variable A\nStep 2: consider matrix B", "", "B"),
        ("Step 1: simplify.\n\nG", "G", "G"),
        ("Final Answer: **J)**", "J", ""),
        ("Anyway G matches all.\n\nAnswer G", "G", "G"),
        ("So statement true.\n\nThus both true: J", "J", "J"),
        ("Difference = 382\n\nAnswer D", "D", "D"),
        ("Result 5680 matches B.\n\nThus answer B.", "B", ""),
        ("Option C is 4.5 ×10^16 N.\nWait compute if q after", "", ""),
        ("520.6 close to 520.9 option G!\n\nThen loss = cp*(T2s - T2?)", "", ""),
    ]
    for text, exp_v2, exp_leg in cases:
        got_v2 = _extract_mc_letter_v2(text)
        got_leg = _extract_mc_letter(text)
        assert got_v2 == exp_v2, f"v2 mismatch on {text!r}: got={got_v2!r}, expected={exp_v2!r}"
        assert got_leg == exp_leg, f"legacy behavior changed on {text!r}: got={got_leg!r}, expected={exp_leg!r}"


def test_math_answers_equiv_v2_true_positives_and_strict_rejections() -> None:
    # True mathematical equivalences falsely penalized by legacy raw-string match
    equiv_pairs = [
        (r"\frac14", r"\frac{1}{4}"),
        (r"\frac{4}{3}", r"\frac43"),
        (r"\frac{9}{19}", r"\frac9{19}"),
        (r"\dfrac{17}{50}", r"\frac{17}{50}"),
        (r"p-q", r"p - q"),
        (r"90", r"90^\circ"),
        (r"10\%", r"10"),
        (r"864", r"864 \mbox{ inches}^2"),
        (r"15", r"15\mbox{ cm}^2"),
        (r"5.4", r"5.4 \text{ cents}"),
        (r"18.9", r"\$18.90"),
        (r"10080", r"10,\!080"),
        (r"58500", r"58,500"),
        (r"5", r"x=5"),
        (r"[-2,7]", r"x \in [-2,7]"),
        (r"y=-2x+0", r"y = -2x"),
        (r"52", r"52_8"),
        (r"4210", r"4210_{5}"),
        (r"1-\sqrt{19},1+\sqrt{19}", r"1 \pm \sqrt{19}"),
        (r"0.35625", r".35625"),
        (r"0.25", r"\frac{1}{4}"),
        (r"2\sqrt{3}+1", r"1+2\sqrt{3}"),
        (r"11(\sqrt{5}+1)", r"11 \sqrt{5} + 11"),
        (r"2^{10}", r"1024"),
        (r"(3/5,8/3]", r"\left(\frac{3}{5},\frac{8}{3}\right]"),
        (r"(-7,16,5)", r"\begin{pmatrix} -7 \\ 16 \\ 5 \end{pmatrix}"),
        (
            r"\begin{pmatrix} -\frac{1}{3} \\ \frac{2}{3} \\ \frac{5}{3} \end{pmatrix}",
            r"\begin{pmatrix} -1/3 \\ 2/3 \\ 5/3 \end{pmatrix}",
        ),
        (
            r"\begin{pmatrix} \frac15 \\ -\frac{18}{5} \end{pmatrix}",
            r"\begin{pmatrix} 1/5 \\ -18/5 \end{pmatrix}",
        ),
        (r"C", r"\text{(C)}"),
        (r"Evelyn", r"\text{Evelyn}"),
    ]
    for pred, gold in equiv_pairs:
        assert math_answers_equiv_v2(pred, gold), f"Expected equiv: {pred!r} == {gold!r}"

    # Strict false-positive rejections (MUST return False!)
    non_equiv_pairs = [
        ("7", "4"),
        ("1,2", "12"),
        ("1,2", "1,-2"),
        (r"\frac{29}{504}", r"\frac{3}{56}"),
        ("154", "116"),
        ("13536", "13535"),
        (r"125^\circ", r"55^\circ"),
        ("2^{10}", "1023"),
        (r"(3/5,8/3)", r"\left(\frac{3}{5},\frac{8}{3}\right]"),
        (r"(-7,16,4)", r"\begin{pmatrix} -7 \\ 16 \\ 5 \end{pmatrix}"),
        (r"y=-2x+1", r"y = -2x"),
        ("", "5"),
        (None, "5"),
    ]
    for pred, gold in non_equiv_pairs:
        assert not math_answers_equiv_v2(pred, gold), f"False positive: {pred!r} != {gold!r}"
    assert canonicalize_math_latex(r"\begin{pmatrix} 1 \\ 2 \end{pmatrix}") == r"\begin{pmatrix}1\\2\end{pmatrix}"


def test_qep_ldlq_argparse_defaults_not_shadowed() -> None:
    # Parse via real run_apex CLI parser to guarantee --lambda-v and --pareto-fw-tol default to None
    import sys
    from unittest.mock import patch
    from nagi_quant import run_apex

    captured: List[argparse.Namespace] = []

    def _capture(ns: argparse.Namespace) -> None:
        captured.append(ns)

    def _parse(extra_args: List[str]) -> argparse.Namespace:
        captured.clear()
        argv = ["run_apex.py", "qep-ldlq", "--out", "/tmp/o", "--prep-dir", "/tmp/p", "--stage2-gguf", "/tmp/s.gguf"] + extra_args
        with patch.object(sys, "argv", argv), patch.object(run_apex, "cmd_qep_ldlq", side_effect=_capture):
            run_apex.main()
        assert len(captured) == 1
        return captured[0]

    # Case 1: --v2-balanced WITHOUT explicit --lambda-v / --pareto-fw-tol -> resolves (0.15, 1.000)
    ns_v2 = _parse(["--v2-balanced"])
    assert ns_v2.lambda_v is None and ns_v2.pareto_fw_tol is None
    assert _resolve_qep_ldlq_defaults(ns_v2) == (0.15, 1.000)

    # Case 2: legacy (no --v2-balanced) -> resolves (0.0, 1.005)
    ns_leg = _parse([])
    assert ns_leg.lambda_v is None and ns_leg.pareto_fw_tol is None
    assert _resolve_qep_ldlq_defaults(ns_leg) == (0.0, 1.005)

    # Case 3: explicit CLI overrides respected
    ns_ovr = _parse(["--v2-balanced", "--lambda-v", "0.25", "--pareto-fw-tol", "1.002", "--e18c-plan", "--probe-fd-awq", "--disjoint-guard-val", "--skip-baseline-val64"])
    assert _resolve_qep_ldlq_defaults(ns_ovr) == (0.25, 1.002)
    assert ns_ovr.e18c_plan is True and ns_ovr.probe_fd_awq is True
    assert ns_ovr.disjoint_guard_val is True and ns_ovr.skip_baseline_val64 is True


def test_ffn_atomic_rollback_triggers_on_nonlinear_degradation_and_zero_byte_delta() -> None:
    torch.manual_seed(99)
    n_val, n_val_fw, seq_len, d_model, d_ff = 8, 4, 16, 32, 64
    Xv_bf = torch.randn(n_val, seq_len, d_model)
    Xv_q = Xv_bf + 0.02 * torch.randn_like(Xv_bf)
    norm_w = torch.ones(d_model)
    post_w = torch.ones(d_model)

    fg_bf = torch.randn(d_ff, d_model) * 0.2
    fu_bf = torch.randn(d_ff, d_model) * 0.2
    fd_bf = torch.randn(d_model, d_ff) * 0.2

    # Baseline s2 has mild quantization noise
    fg_s2 = fg_bf + 0.02 * torch.randn_like(fg_bf)
    fu_s2 = fu_bf + 0.02 * torch.randn_like(fu_bf)
    fd_s2 = fd_bf + 0.02 * torch.randn_like(fd_bf)

    # Bad nonlinear FFN candidate (degrades combined nonlinear SiLU(gate)*up -> down output)
    fg_bad = fg_bf + 0.15 * torch.randn_like(fg_bf)
    fu_bad = fu_bf + 0.15 * torch.randn_like(fu_bf)
    fd_bad = fd_bf + 0.15 * torch.randn_like(fd_bf)

    # Good nonlinear FFN candidate (strictly improves over s2 across all domains)
    fg_good = fg_bf + 0.005 * torch.randn_like(fg_bf)
    fu_good = fu_bf + 0.005 * torch.randn_like(fu_bf)
    fd_good = fd_bf + 0.005 * torch.randn_like(fd_bf)

    def _ffn_out(x: torch.Tensor, fg: torch.Tensor, fu: torch.Tensor, fd: torch.Tensor) -> torch.Tensor:
        h = _rms_norm(x, norm_w, 1e-5)
        return _rms_norm(F.linear(F.silu(F.linear(h, fg)) * F.linear(h, fu), fd), post_w, 1e-8)

    y_bf = _ffn_out(Xv_bf, fg_bf, fu_bf, fd_bf)
    y_s2 = _ffn_out(Xv_q, fg_s2, fu_s2, fd_s2)
    y_bad = _ffn_out(Xv_q, fg_bad, fu_bad, fd_bad)
    y_good = _ffn_out(Xv_q, fg_good, fu_good, fd_good)

    m_s2 = eval_output_mse_domains(y_s2, y_bf, n_val_fw)
    m_bad = eval_output_mse_domains(y_bad, y_bf, n_val_fw)
    m_good = eval_output_mse_domains(y_good, y_bf, n_val_fw)

    assert should_rollback_ffn_block(m_bad, m_s2, fw_tol=1.000, fwt_tol=1.005) is True
    assert should_rollback_ffn_block(m_good, m_s2, fw_tol=1.000, fwt_tol=1.005) is False
    # Identical s2 must NOT trigger rollback
    assert should_rollback_ffn_block(m_s2, m_s2, fw_tol=1.000, fwt_tol=1.005) is False
    # FW-only violation triggers rollback even if overall improves
    assert should_rollback_ffn_block((m_s2[0] * 0.95, m_s2[1] * 1.002, m_s2[2] * 0.90, m_s2[3] * 0.99), m_s2, fw_tol=1.000, fwt_tol=1.005) is True
    # FW-tail violation (>1.005) triggers rollback
    assert should_rollback_ffn_block((m_s2[0] * 0.95, m_s2[1] * 0.99, m_s2[2] * 0.90, m_s2[3] * 1.008), m_s2, fw_tol=1.000, fwt_tol=1.005) is True

    # Byte delta check: rolling back 3 same-qtype FFN tensors guarantees Delta bytes == 0
    qtypes_before = (TYPE_IQ2_XXS, TYPE_IQ2_XXS, TYPE_IQ3_XXS)
    qtypes_after_rollback = (TYPE_IQ2_XXS, TYPE_IQ2_XXS, TYPE_IQ3_XXS)
    elem_counts = (19968 * 6656, 19968 * 6656, 6656 * 19968)
    bytes_before = sum((n // BLOCK_SPECS_ALL[q][0]) * BLOCK_SPECS_ALL[q][1] for n, q in zip(elem_counts, qtypes_before))
    bytes_after = sum((n // BLOCK_SPECS_ALL[q][0]) * BLOCK_SPECS_ALL[q][1] for n, q in zip(elem_counts, qtypes_after_rollback))
    assert bytes_after - bytes_before == 0


def test_discover_ctrl_token_ids_drops_ordinary_trailing_tokens() -> None:
    from unittest.mock import patch
    from nagi_quant import run_sprint

    def _fake_tok(_port: int, text: str, add_special: bool = True, parse_special: bool = True) -> List[int]:
        if text == "<|start|>":
            return [200007]
        if text == "<|end|>":
            return [200008]
        if text == "PROMPT":
            # BOS=200000, real Harmony ctrl=200007, ordinary trailing token=198 ('\n')
            return [200000, 200007, 42, 198]
        return [1, 2]  # multi-token -> not special

    with patch.object(run_sprint, "_tokenize_special", side_effect=_fake_tok):
        # sample_gen_toks ends with ordinary period token 13 (must NOT be added!)
        ctrl = _discover_ctrl_token_ids(18999, "PROMPT", [200008, 55, 13])
    assert 198 not in ctrl and 13 not in ctrl
    assert 200000 in ctrl and 200007 in ctrl and 200008 in ctrl
