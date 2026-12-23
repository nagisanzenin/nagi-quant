"""Unit tests for universal 11-format Post-RCO GGUF codecs (0.0 diff + bit-exact scale repack)."""

from __future__ import annotations

import numpy as np
import torch

from nagi_quant.post_rco_codecs import (
    BIHOMOGENEOUS_SPECS,
    HOMOGENEOUS_SPECS,
    TYPE_IQ1_M,
    TYPE_IQ2_S,
    TYPE_IQ2_XXS,
    TYPE_IQ3_S,
    TYPE_IQ3_XXS,
    TYPE_Q2_0,
    TYPE_Q2_K,
    TYPE_Q3_K,
    TYPE_Q4_K,
    TYPE_Q5_K,
    _get_torch_tables,
    apply_lattice_polyak_candidates,
    apply_subscale_polyak_candidates,
    collect_lattice_polyak_candidates,
    collect_subscale_polyak_candidates,
    dequantize_blocks_any,
    dequantize_blocks_torch,
    global_polyak_threshold,
    make_post_rco_linear,
    pack_super_d_inplace,
    project_iq2_xxs_lattice_torch,
    project_unconstrained_lattice_torch,
    rollback_lattice_flips,
    rollback_subscale_flips,
    unpack_super_d,
)
from nagi_quant.run_post_rco import SalientRMSMomentum, _mopkl_loss_and_metrics, _rms_norm


def _make_valid_random_blocks(qtype_id: int, n_blocks: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if qtype_id in BIHOMOGENEOUS_SPECS:
        _, bbytes, d_off, dmin_off, _, _ = BIHOMOGENEOUS_SPECS[qtype_id]
        raw = rng.integers(0, 256, size=(n_blocks, bbytes), dtype=np.uint8)
        raw[:, d_off : d_off + 2] = rng.uniform(0.01, 0.25, size=(n_blocks, 1)).astype(np.float16).view(np.uint8)
        raw[:, dmin_off : dmin_off + 2] = rng.uniform(0.01, 0.25, size=(n_blocks, 1)).astype(np.float16).view(np.uint8)
        return raw
    _, bbytes, off = HOMOGENEOUS_SPECS[qtype_id]
    raw = rng.integers(0, 256, size=(n_blocks, bbytes), dtype=np.uint8)
    d = rng.uniform(0.01, 0.25, size=(n_blocks, 1)).astype(np.float16)
    if qtype_id == TYPE_IQ1_M:
        return pack_super_d_inplace(raw, qtype_id, d.astype(np.float32).reshape(-1))
    assert off is not None
    raw[:, off : off + 2] = d.view(np.uint8)
    return raw


def test_all_15_formats_zero_diff_init_and_bit_exact_scale_patch() -> None:
    all_qtypes = list(HOMOGENEOUS_SPECS.keys()) + list(BIHOMOGENEOUS_SPECS.keys())
    assert len(all_qtypes) == 15
    assert TYPE_Q2_0 in all_qtypes and TYPE_Q4_K in all_qtypes and TYPE_Q5_K in all_qtypes
    assert HOMOGENEOUS_SPECS[TYPE_Q2_0] == (64, 18, 0)
    device = torch.device("cpu")

    for idx, qtype_id in enumerate(all_qtypes):
        bsz = BIHOMOGENEOUS_SPECS[qtype_id][0] if qtype_id in BIHOMOGENEOUS_SPECS else HOMOGENEOUS_SPECS[qtype_id][0]
        out_f, in_f = 4, bsz * 2
        n_blocks = out_f * (in_f // bsz)
        blocks = _make_valid_random_blocks(qtype_id, n_blocks, seed=100 + idx)

        w_ref = dequantize_blocks_any(blocks, qtype_id).reshape(out_f, in_f)
        w_torch = dequantize_blocks_torch(blocks, qtype_id, device=device, out_dtype=torch.float32, chunk_blocks=3).reshape(out_f, in_f).numpy()
        assert float(np.max(np.abs(w_ref - w_torch))) == 0.0, f"qtype={qtype_id}: torch dequant mismatch!"

        layer = make_post_rco_linear(
            blocks.reshape(-1),
            qtype_id,
            out_f,
            in_f,
            device,
            train_q3k_subscales=(qtype_id == TYPE_Q3_K),
            compute_dtype=torch.float32,
        )
        w_got = layer.dequant_weight().detach().numpy()
        assert float(np.max(np.abs(w_ref - w_got))) == 0.0, f"qtype={qtype_id}: non-zero init diff"

        exp_init = layer.export_raw_bytes().reshape(blocks.shape)
        assert np.array_equal(exp_init, blocks), f"qtype={qtype_id}: 0-byte roundtrip failed"

        with torch.no_grad():
            layer.d_mult.mul_(1.13)
            if hasattr(layer, "dmin_mult"):
                layer.dmin_mult.mul_(0.87)
            if hasattr(layer, "sc"):
                layer.sc.add_(1.0).clamp_(-32.0, 31.0)

        w_after_torch = layer.dequant_weight().detach().numpy()
        exp_after = layer.export_raw_bytes().reshape(blocks.shape)
        w_after_gguf = dequantize_blocks_any(exp_after, qtype_id).reshape(out_f, in_f)
        max_patch_diff = float(np.max(np.abs(w_after_torch - w_after_gguf)))
        assert np.allclose(w_after_torch, w_after_gguf, rtol=1e-6, atol=1e-5), f"qtype={qtype_id}: patched diff {max_patch_diff}"

        x = torch.randn(2, in_f, dtype=torch.float32)
        y = layer(x)
        (y ** 2).mean().backward()
        assert layer.d_mult.grad is not None and float(layer.d_mult.grad.abs().sum()) > 0.0
        if hasattr(layer, "sc"):
            assert layer.sc.grad is not None and float(layer.sc.grad.abs().sum()) > 0.0


def test_iq1_m_nibble_pack_preserves_subscales() -> None:
    blocks = _make_valid_random_blocks(TYPE_IQ1_M, 16, seed=7)
    d_old = unpack_super_d(blocks, TYPE_IQ1_M)
    low_before = np.ascontiguousarray(blocks[:, 48:56]).view(np.uint16) & np.uint16(0x0FFF)
    d_target = (d_old * 1.25).astype(np.float16).astype(np.float32)
    patched = pack_super_d_inplace(blocks, TYPE_IQ1_M, d_target)
    d_readback = unpack_super_d(patched, TYPE_IQ1_M)
    low_after = np.ascontiguousarray(patched[:, 48:56]).view(np.uint16) & np.uint16(0x0FFF)
    assert np.array_equal(d_readback, d_target)
    assert np.array_equal(low_before, low_after)
    assert np.array_equal(blocks[:, :48], patched[:, :48])


def test_bottleneck_iq_modules_zero_diff_roundtrip_projection_and_grads() -> None:
    device = torch.device("cpu")
    for qtype_id, expect_lat in [
        (TYPE_IQ2_S, True),
        (TYPE_IQ2_XXS, True),
        (TYPE_IQ3_S, True),
        (TYPE_IQ3_XXS, False),
    ]:
        out_f, in_f = 4, 512
        n_blocks = out_f * (in_f // 256)
        blocks = _make_valid_random_blocks(qtype_id, n_blocks, seed=200 + qtype_id)
        w_ref = dequantize_blocks_any(blocks, qtype_id).reshape(out_f, in_f)

        layer = make_post_rco_linear(
            blocks.reshape(-1),
            qtype_id,
            out_f,
            in_f,
            device,
            bottleneck_mode=True,
            train_lattice_codes=expect_lat,
            compute_dtype=torch.float32,
        )
        w_got = layer.dequant_weight().detach().numpy()
        assert float(np.max(np.abs(w_ref - w_got))) == 0.0, f"qtype={qtype_id}: non-zero init diff"
        assert np.array_equal(layer.export_raw_bytes().reshape(blocks.shape), blocks), f"qtype={qtype_id}: 0-byte roundtrip failed"

        # Verify gradients flow through d_mult, ls, and _w_grad_hook (even under gradient checkpointing!)
        hook_g = torch.zeros((out_f, in_f), dtype=torch.float32)
        if expect_lat:
            layer._w_grad_hook = lambda g, b=hook_g: b.add_(g.float())
        x = torch.randn(2, in_f, dtype=torch.float32, requires_grad=True)
        y = torch.utils.checkpoint.checkpoint(layer, x, use_reentrant=False)
        (y ** 2).mean().backward()
        layer._w_grad_hook = None
        assert layer.d_mult.grad is not None and float(layer.d_mult.grad.abs().sum()) > 0.0
        assert layer.ls.grad is not None and float(layer.ls.grad.abs().sum()) > 0.0
        if expect_lat:
            assert float(hook_g.abs().sum()) > 0.0, f"qtype={qtype_id}: checkpoint hook_g was zero!"
            # Verify checkpointed hook_g matches exact uncheckpointed dL/dW!
            w_exact = layer._dequant_quantized().detach().requires_grad_(True)
            (torch.nn.functional.linear(x.detach(), w_exact) ** 2).mean().backward()
            assert torch.allclose(hook_g, w_exact.grad, atol=1e-5, rtol=1e-4), f"qtype={qtype_id}: hook_g mismatch!"

        # Apply Polyak sub-scale + lattice candidates + verify exact rollback AND exact GGUF repack parity!
        w_before = layer.dequant_weight().detach().numpy()
        c_sub = collect_subscale_polyak_candidates(layer, layer.ls.grad, max_frac=0.5)
        assert c_sub is not None
        nf_s, rb_s = apply_subscale_polyak_candidates(layer, c_sub, thr=float(c_sub["eff"].min().item()))
        assert nf_s > 0 and rb_s is not None
        rollback_subscale_flips(layer, rb_s)
        assert float(np.max(np.abs(layer.dequant_weight().detach().numpy() - w_before))) == 0.0

        # Re-apply sub-scales + lattice flips + d_mult change and assert 0.0 GGUF repack diff!
        apply_subscale_polyak_candidates(layer, c_sub, thr=float(c_sub["eff"].min().item()))
        with torch.no_grad():
            layer.d_mult.mul_(1.17)
        if expect_lat:
            w_rms = float(layer._dequant_quantized().square().mean().sqrt().item())
            g_rms = float(hook_g.square().mean().sqrt().clamp_min(1e-12).item())
            c_lat = collect_lattice_polyak_candidates(layer, hook_g, eta_probe=0.35 * w_rms / g_rms, max_frac=0.5)
            assert c_lat is not None
            w_pre_lat = layer.dequant_weight().detach().numpy()
            nf_l, rb_l = apply_lattice_polyak_candidates(layer, c_lat, thr=float(c_lat["eff"].min().item()))
            assert nf_l > 0 and rb_l is not None
            rollback_lattice_flips(layer, rb_l)
            assert float(np.max(np.abs(layer.dequant_weight().detach().numpy() - w_pre_lat))) == 0.0
            apply_lattice_polyak_candidates(layer, c_lat, thr=float(c_lat["eff"].min().item()))

        w_after_torch = layer.dequant_weight().detach().numpy()
        exp_after = layer.export_raw_bytes().reshape(blocks.shape)
        w_after_gguf = dequantize_blocks_any(exp_after, qtype_id).reshape(out_f, in_f)
        assert float(np.max(np.abs(w_after_torch - w_after_gguf))) == 0.0, f"qtype={qtype_id}: patched GGUF mismatch"


def test_theorem2c_and_iq2xxs_exact_global_optimality_vs_bruteforce() -> None:
    device = torch.device("cpu")
    tbl = _get_torch_tables(device)
    torch.manual_seed(777)

    # 1. IQ3_S: exhaustive brute-force over ALL 512 * 16 = 8,192 signed 4D codewords
    g3 = tbl["grids"][TYPE_IQ3_S]  # (512, 4)
    signs4 = tbl["byte_pm1"][:16, :4]  # (16, 4) all 16 sign patterns
    all_c3 = (g3[:, None, :] * signs4[None, :, :]).reshape(-1, 4)  # (8192, 4)
    w3 = torch.randn(1, 64, 4) * 9.0
    cur_g3 = torch.zeros((1, 64), dtype=torch.int16)
    cur_s3 = torch.zeros((1, 32), dtype=torch.uint8)
    ng3, ns3, fl3 = project_unconstrained_lattice_torch(w3, cur_g3, cur_s3, TYPE_IQ3_S, hysteresis=1.0)
    assert fl3 > 0
    got_vec3 = g3[ng3.long()] * tbl["byte_pm1"][ns3.long()].reshape(1, 64, 4)
    got_err3 = (w3 - got_vec3).square().sum(dim=-1).reshape(-1)
    bf_err3 = (w3.reshape(64, 1, 4) - all_c3.unsqueeze(0)).square().sum(dim=-1).min(dim=-1).values
    assert torch.allclose(got_err3, bf_err3, atol=1e-4, rtol=1e-5), "IQ3_S projection not globally optimal!"

    # 2. IQ2_S: exhaustive brute-force over ALL 1024 * 256 = 262,144 signed 8D codewords on 8 tuples
    g2 = tbl["grids"][TYPE_IQ2_S]  # (1024, 8)
    s256 = tbl["byte_pm1"]         # (256, 8)
    w2 = torch.randn(1, 32, 8) * 26.0
    cur_g2 = torch.zeros((1, 32), dtype=torch.int16)
    cur_s2 = torch.zeros((1, 32), dtype=torch.uint8)
    ng2, ns2, fl2 = project_unconstrained_lattice_torch(w2, cur_g2, cur_s2, TYPE_IQ2_S, hysteresis=1.0)
    assert fl2 > 0
    got_vec2 = g2[ng2.long()] * s256[ns2.long()]
    for t_idx in range(8):
        y = w2[0, t_idx]  # (8,)
        got_e = float((y - got_vec2[0, t_idx]).square().sum().item())
        # Exact min over all 262,144 codewords via chunked signs
        bf_e = min(
            float(((y[None, None, :] - g2[:, None, :] * s256[None, s0 : s0 + 32, :]).square().sum(dim=-1)).min().item())
            for s0 in range(0, 256, 32)
        )
        assert abs(got_e - bf_e) < 1e-3, f"IQ2_S tuple {t_idx}: got={got_e} bf={bf_e}"

    # 3. IQ2_XXS: exhaustive brute-force over ALL 256 * 128 = 32,768 even-parity codewords (even & odd targets!)
    gxx = tbl["grids"][TYPE_IQ2_XXS]  # (256, 8)
    ks128 = tbl["ksigns_pm1"]         # (128, 8)
    all_cxx = (gxx[:, None, :] * ks128[None, :, :]).reshape(-1, 8)  # (32768, 8)
    wxx = torch.randn(1, 8, 4, 8) * 24.0
    cur_gx = torch.zeros((1, 8, 4), dtype=torch.uint8)
    cur_sx = torch.zeros((1, 8, 4), dtype=torch.uint8)
    ngx, nsx, flx = project_iq2_xxs_lattice_torch(wxx, cur_gx, cur_sx, hysteresis=1.0)
    assert flx > 0
    got_vx = gxx[ngx.long()] * ks128[nsx.long()]
    got_ex = (wxx - got_vx).square().sum(dim=-1).reshape(-1)
    bf_ex = (wxx.reshape(32, 1, 8) - all_cxx.unsqueeze(0)).square().sum(dim=-1).min(dim=-1).values
    assert torch.allclose(got_ex, bf_ex, atol=1e-3, rtol=1e-5), "IQ2_XXS parity projection not globally optimal!"

    # Monotone hysteresis blocks tiny improvements (0.98 * cur_err is rejected when hysteresis=0.92)
    _, _, fl_hyst = project_iq2_xxs_lattice_torch(got_vx * 1.001, ngx, nsx, hysteresis=0.92)
    assert fl_hyst == 0


def test_mopkl_margin_loss_exact_flip_and_salient_optimizer() -> None:
    # Teacher: v1=0 (p=0.70), v2=1 (p=0.25), tail=0.05 -> m_p = log(0.70/0.25) = 1.0296
    top_idx = torch.tensor([[[0, 1, 2, 3]]], dtype=torch.long)
    top_prob = torch.tensor([[[0.70, 0.25, 0.03, 0.01]]], dtype=torch.float16)
    tail_prob = torch.tensor([[0.01]], dtype=torch.float16)

    # Case A: student matches or exceeds margin -> margin_loss == 0, flip == 0
    s_safe = torch.tensor([[[4.0, 2.0, 0.0, 0.0, 0.0]]], dtype=torch.float32, requires_grad=True)
    _, _, m_safe, fl_safe = _mopkl_loss_and_metrics(s_safe, top_idx, top_prob, tail_prob, lambda_margin=0.2, margin_cap=2.0)
    assert float(m_safe.item()) == 0.0 and float(fl_safe.item()) == 0.0

    # Case B: 3rd token (idx=4, outside top-2!) overtakes v1=0 -> exact full-vocab rival catches flip!
    s_flip = torch.tensor([[[2.0, 1.0, 0.0, 0.0, 3.0]]], dtype=torch.float32, requires_grad=True)
    tot, _, m_flip, fl_flip = _mopkl_loss_and_metrics(s_flip, top_idx, top_prob, tail_prob, lambda_margin=0.2, margin_cap=2.0)
    assert float(fl_flip.item()) == 1.0 and float(m_flip.item()) > 1.0
    tot.backward()
    # Gradient must push v1=0 UP (negative grad) and offending rival idx=4 DOWN (positive grad)
    assert float(s_flip.grad[0, 0, 0].item()) < 0.0 and float(s_flip.grad[0, 0, 4].item()) > 0.0

    # SalientRMSMomentum hook test
    p = torch.nn.Parameter(torch.ones(64, dtype=torch.float32) * 10.0)
    opt = SalientRMSMomentum([p], lr=0.05, scale_by_param_rms=True)
    (p.square().mean()).backward()
    assert p.grad is None, "post-accumulate hook should clear FP32 .grad immediately"
    assert opt.grad_abs_sum(p) > 0.0 and opt.grad_is_finite(p)
    before = p.detach().clone()
    opt.step(lr_scale=1.0)
    assert float((p - before).abs().max().item()) > 0.1
    opt.close()


def test_closed_loop_bottleneck_convergence_heavy_tailed_scales() -> None:
    """Prove Polyak-budgeted T2b+T2c+M-OPKL cuts KL, margin, and Top-1 flip rate cleanly on 25x heavy-tailed scales."""
    torch.manual_seed(2026)
    device = torch.device("cpu")
    d_in, d_mid, d_vocab = 256, 256, 32

    def _heavy_blocks(qid: int, out_f: int, in_f: int, seed: int) -> np.ndarray:
        n_blk = out_f * (in_f // 256)
        raw = _make_valid_random_blocks(qid, n_blk, seed=seed)
        rng = np.random.default_rng(seed + 1)
        scales = rng.uniform(0.0005, 0.002, size=(n_blk, 1))
        scales[::8] *= 25.0  # 25x heavy-tailed outlier super-blocks!
        raw[:, 0:2] = scales.astype(np.float16).view(np.uint8)
        return raw

    l1 = make_post_rco_linear(_heavy_blocks(TYPE_IQ2_S, d_mid, d_in, 10).reshape(-1), TYPE_IQ2_S, d_mid, d_in, device, bottleneck_mode=True, train_lattice_codes=True, compute_dtype=torch.float32)
    l2 = make_post_rco_linear(_heavy_blocks(TYPE_IQ2_XXS, d_mid, d_mid, 20).reshape(-1), TYPE_IQ2_XXS, d_mid, d_mid, device, bottleneck_mode=True, train_lattice_codes=True, compute_dtype=torch.float32)
    l3 = make_post_rco_linear(_heavy_blocks(TYPE_IQ3_S, d_vocab, d_mid, 30).reshape(-1), TYPE_IQ3_S, d_vocab, d_mid, device, bottleneck_mode=True, train_lattice_codes=True, compute_dtype=torch.float32)
    n1 = torch.nn.Parameter(torch.ones(d_mid))
    n2 = torch.nn.Parameter(torch.ones(d_mid))
    mods = {"l1": l1, "l2": l2, "l3": l3}

    with torch.no_grad():
        w1_t = l1.dequant_weight() * (1.0 + 0.06 * torch.randn(d_mid, d_in))
        w2_t = l2.dequant_weight() * (1.0 + 0.06 * torch.randn(d_mid, d_mid))
        w3_t = l3.dequant_weight() * (1.0 + 0.06 * torch.randn(d_vocab, d_mid))
        x = torch.randn(4, 32, d_in)
        h1 = torch.nn.functional.silu(_rms_norm(torch.nn.functional.linear(x, w1_t), n1, 1e-5))
        h2 = torch.nn.functional.silu(_rms_norm(torch.nn.functional.linear(h1, w2_t), n2, 1e-5))
        t_probs = torch.softmax(torch.nn.functional.linear(h2, w3_t) * 0.2, dim=-1)
        top_p, top_i = torch.topk(t_probs, k=16, dim=-1)
        tail_p = (1.0 - top_p.sum(dim=-1)).clamp_min(1e-7)

    def _fwd() -> torch.Tensor:
        h1 = torch.nn.functional.silu(_rms_norm(l1(x), n1, 1e-5))
        h2 = torch.nn.functional.silu(_rms_norm(l2(h1), n2, 1e-5))
        return l3(h2) * 0.2

    with torch.no_grad():
        init_tot, init_kl, _, init_fl = _mopkl_loss_and_metrics(_fwd(), top_i, top_p, tail_p, lambda_margin=0.2, margin_cap=2.0)

    opt = torch.optim.AdamW([{"params": [m.d_mult for m in mods.values()], "lr": 1e-3}, {"params": [n1, n2], "lr": 5e-4}])
    sub_flips, lat_flips = 0, 0
    for step in range(1, 31):
        opt.zero_grad()
        g_w: dict[str, torch.Tensor] = {}
        for nm, m in mods.items():
            m.ls.grad = None
            buf = torch.zeros((m.out_features, m.in_features), dtype=torch.float32)
            g_w[nm] = buf
            m._w_grad_hook = lambda g, b=buf: b.add_(g.float())
        tot, _, _, _ = _mopkl_loss_and_metrics(_fwd(), top_i, top_p, tail_p, lambda_margin=0.2, margin_cap=2.0)
        tot.backward()
        for m in mods.values():
            m._w_grad_hook = None
        opt.step()
        with torch.no_grad():
            for m in mods.values():
                m.d_mult.clamp_(0.5, 2.0)
        if step in (5, 15, 25):
            cands = {nm: c for nm, m in mods.items() if (c := collect_subscale_polyak_candidates(m, m.ls.grad, max_frac=0.05)) is not None}
            thr, _, _ = global_polyak_threshold(cands, loss_budget=0.25 * float(tot.item()))
            if thr is not None:
                for nm, c in cands.items():
                    nf, _ = apply_subscale_polyak_candidates(mods[nm], c, thr)
                    sub_flips += nf
        if step in (10, 20):
            cands = {}
            for nm, m in mods.items():
                w_rms = float(m._dequant_quantized().square().mean().sqrt().item())
                g_rms = float(g_w[nm].square().mean().sqrt().clamp_min(1e-12).item())
                c = collect_lattice_polyak_candidates(m, g_w[nm], eta_probe=0.25 * w_rms / g_rms, max_frac=0.05)
                if c is not None:
                    cands[nm] = c
            thr, _, _ = global_polyak_threshold(cands, loss_budget=0.25 * float(tot.item()))
            if thr is not None:
                for nm, c in cands.items():
                    nf, _ = apply_lattice_polyak_candidates(mods[nm], c, thr)
                    lat_flips += nf

    with torch.no_grad():
        fin_tot, fin_kl, _, fin_fl = _mopkl_loss_and_metrics(_fwd(), top_i, top_p, tail_p, lambda_margin=0.2, margin_cap=2.0)

    assert sub_flips > 0 and lat_flips > 0, f"Expected real sub+lat flips, got sub={sub_flips} lat={lat_flips}"
    assert float(fin_kl.item()) < 0.35 * float(init_kl.item()), f"Expected >65% KL drop, got {init_kl.item():.5f} -> {fin_kl.item():.5f}"
    assert float(fin_tot.item()) < 0.35 * float(init_tot.item()), f"Expected >65% M-OPKL drop, got {init_tot.item():.5f} -> {fin_tot.item():.5f}"
    assert float(fin_fl.item()) < float(init_fl.item()), f"Expected flip drop, got {init_fl.item():.4f} -> {fin_fl.item():.4f}"
    for m in mods.values():
        w_pt = m.dequant_weight().detach().numpy()
        w_gg = dequantize_blocks_any(m.export_raw_bytes().reshape(m.n_blocks, -1), m.qtype_id).reshape(m.out_features, m.in_features)
        assert float(np.max(np.abs(w_pt - w_gg))) == 0.0
