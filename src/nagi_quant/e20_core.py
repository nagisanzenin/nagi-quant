"""E20 Stage 3 Mathematical Engine: R2A-verified loss, QK-norm freeze, decoupled norm prox,
relative 5-domain beta_top10 G7/Polyak gates, stratified batching, and streaming Stage 3 trainer.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_GGUF_BYTES = 10_737_418_240

DOMAIN_NAME_TO_ID: Dict[str, int] = {
    "fineweb": 0,
    "college_stem": 1,
    "harmony_math": 2,
    "harmony_code": 3,
    "harmony_sci_chat": 4,
}
DOMAIN_ID_TO_NAME: Dict[int, str] = {v: k for k, v in DOMAIN_NAME_TO_ID.items()}
DOMAIN_ORDER: Tuple[str, ...] = (
    "fineweb",
    "college_stem",
    "harmony_math",
    "harmony_code",
    "harmony_sci_chat",
)

UNSLOTH_VAL128_BETA_FLOORS: Dict[str, float] = {
    "fineweb": 0.97367,
    "college_stem": 0.98318,
    "harmony_math": 0.96768,
    "harmony_code": 0.97514,
    "harmony_sci_chat": 0.95309,
}

_DOMAIN_BETA_FLAT_KEYS: Dict[str, Tuple[str, ...]] = {
    "fineweb": ("beta_top10_fw", "beta_top10_fineweb"),
    "college_stem": ("beta_top10_stem", "beta_top10_college_stem"),
    "harmony_math": ("beta_top10_math", "beta_top10_harmony_math"),
    "harmony_code": ("beta_top10_code", "beta_top10_harmony_code"),
    "harmony_sci_chat": ("beta_top10_sci", "beta_top10_harmony_sci_chat"),
}


def _huber_half(u: torch.Tensor, delta: float) -> torch.Tensor:
    return torch.where(u <= delta, 0.5 * u * u, delta * (u - 0.5 * delta))


def _resolve_beta_floors_tensor(
    beta_floors_by_domain: Optional[Union[torch.Tensor, Mapping[str, float], Mapping[int, float]]],
    device: torch.device,
) -> torch.Tensor:
    if isinstance(beta_floors_by_domain, torch.Tensor):
        return beta_floors_by_domain.to(device=device, dtype=torch.float32).reshape(-1)
    vals: List[float] = []
    if isinstance(beta_floors_by_domain, Mapping):
        for idx, dname in enumerate(DOMAIN_ORDER):
            if dname in beta_floors_by_domain:
                vals.append(float(beta_floors_by_domain[dname]))  # type: ignore[index]
            elif idx in beta_floors_by_domain:
                vals.append(float(beta_floors_by_domain[idx]))  # type: ignore[index]
            else:
                vals.append(float(UNSLOTH_VAL128_BETA_FLOORS[dname]))
    else:
        vals = [float(UNSLOTH_VAL128_BETA_FLOORS[d]) for d in DOMAIN_ORDER]
    return torch.tensor(vals, device=device, dtype=torch.float32)


def _resolve_beta_targets_tensor(
    beta_targets_by_domain: Optional[Union[torch.Tensor, Mapping[str, float], Mapping[int, float]]],
    device: torch.device,
) -> torch.Tensor:
    if isinstance(beta_targets_by_domain, torch.Tensor):
        return beta_targets_by_domain.to(device=device, dtype=torch.float32).reshape(-1)
    vals: List[float] = []
    if isinstance(beta_targets_by_domain, Mapping):
        for idx, dname in enumerate(DOMAIN_ORDER):
            if dname in beta_targets_by_domain:
                vals.append(float(beta_targets_by_domain[dname]))  # type: ignore[index]
            elif idx in beta_targets_by_domain:
                vals.append(float(beta_targets_by_domain[idx]))  # type: ignore[index]
            else:
                vals.append(1.0)
    else:
        vals = [1.0 for _ in DOMAIN_ORDER]
    return torch.tensor(vals, device=device, dtype=torch.float32)


def compute_beta_targets_by_domain(
    beta_floors: Mapping[str, float],
    offset: float,
    cap: float = 0.986,
) -> Optional[Dict[str, float]]:
    """Compute per-domain sweet-spot beta_top10 targets `min(unsloth_beta_d + offset, cap)` when offset >= 0."""
    if float(offset) < 0.0:
        return None
    out: Dict[str, float] = {}
    for dom in DOMAIN_ORDER:
        base_b = float(beta_floors.get(dom, UNSLOTH_VAL128_BETA_FLOORS[dom]))
        out[dom] = min(base_b + float(offset), float(cap))
    return out


def _extract_domain_beta(d: Mapping[str, Any], dom: str) -> Optional[float]:
    if not isinstance(d, Mapping):
        return None
    chans = d.get("channels")
    if isinstance(chans, Mapping):
        ch = chans.get(dom)
        if isinstance(ch, Mapping) and "beta_top10" in ch:
            raw = ch["beta_top10"]
            if raw is not None and not isinstance(raw, bool):
                try:
                    v = float(raw)
                    if math.isfinite(v):
                        return v
                except (TypeError, ValueError):
                    pass
    for fk in _DOMAIN_BETA_FLAT_KEYS.get(dom, ()):
        if fk in d:
            raw = d[fk]
            if raw is not None and not isinstance(raw, bool):
                try:
                    v = float(raw)
                    if math.isfinite(v):
                        return v
                except (TypeError, ValueError):
                    pass
    return None


def extract_beta_floors_from_val128(unsloth_val: Optional[Mapping[str, Any]]) -> Dict[str, float]:
    out = dict(UNSLOTH_VAL128_BETA_FLOORS)
    if isinstance(unsloth_val, Mapping):
        for dom in DOMAIN_ORDER:
            v = _extract_domain_beta(unsloth_val, dom)
            if v is not None:
                out[dom] = v
    return out


def compute_post_teacher_copy_mask(
    top1_ids: torch.Tensor,
    top1_prob: torch.Tensor,
    input_ids: torch.Tensor,
    is_on_policy: torch.Tensor,
    prob_thresh: float = 0.70,
    recent_window: int = 4,
    hist_window: int = 16,
    min_count: int = 3,
) -> torch.Tensor:
    """Boolean mask (B, T) marking on-policy copying tokens to zero-weight.

    Alignment: `logits[:, t]` predicts token `t + 1` given prefix `input_ids[:, :t + 1]`
    (works for both `(B, T)` pre-sliced prefixes and full `(B, T + 1)` sequences).
    """
    bsz, seq_t = top1_ids.shape
    device = top1_ids.device
    on_b = is_on_policy.to(device=device, dtype=torch.bool).view(bsz, 1)
    if seq_t == 0 or not bool(on_b.any().item()):
        return torch.zeros((bsz, seq_t), dtype=torch.bool, device=device)

    pref = input_ids[:, :seq_t].to(device=device, dtype=torch.long)
    pref_pad = F.pad(pref, (hist_window - 1, 0), value=-1)
    win_hist = pref_pad.unfold(dimension=1, size=hist_window, step=1)
    t1 = top1_ids.to(device=device, dtype=torch.long).unsqueeze(-1)
    matches_hist = (win_hist == t1) & (t1 >= 0)
    in_recent = matches_hist[..., -recent_window:].any(dim=-1)
    count_hist = matches_hist.sum(dim=-1)
    high_prob = top1_prob.to(device=device, dtype=torch.float32) > float(prob_thresh)
    return on_b & in_recent & high_prob & (count_hist >= int(min_count))


def _beta_top10_cov_var_e20(
    z_f32: torch.Tensor,
    top_idx_l: torch.Tensor,
    top_prob: torch.Tensor,
    top10_logits: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    k10 = min(10, top_idx_l.shape[-1])
    if top10_logits is not None:
        k10 = min(k10, top10_logits.shape[-1])
    zs = torch.gather(z_f32, dim=-1, index=top_idx_l[..., :k10])

    if top10_logits is not None:
        zt_raw = top10_logits[..., :k10].float()
        tok_valid = torch.isfinite(zt_raw).all(dim=-1) & (top_prob[..., :k10].float().sum(dim=-1) > 0.0)
        zt_safe = torch.where(tok_valid.unsqueeze(-1), zt_raw, torch.zeros_like(zt_raw))
        zt_c = zt_safe - zt_safe.mean(dim=-1, keepdim=True)
        zs_c = zs - zs.mean(dim=-1, keepdim=True)
        m = tok_valid.float().unsqueeze(-1)
        zt_c = zt_c * m
        zs_c = zs_c * m
        return (zs_c * zt_c).sum(dim=-1), zt_c.square().sum(dim=-1)

    tp10 = top_prob[..., :k10].float()
    valid = tp10 > 1e-6
    tok_ok = valid.sum(dim=-1, keepdim=True) >= 2
    valid_entry = valid & tok_ok
    mask = valid_entry.float()
    denom = mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
    safe_tp10 = torch.where(valid_entry, tp10, torch.ones_like(tp10))
    zt = torch.log(safe_tp10) * mask
    zt_mean = zt.sum(dim=-1, keepdim=True) / denom
    zt_c = (zt - zt_mean) * mask
    zs_mean = (zs * mask).sum(dim=-1, keepdim=True) / denom
    zs_c = (zs - zs_mean) * mask
    return (zs_c * zt_c).sum(dim=-1), zt_c.square().sum(dim=-1)


def e20_loss_and_metrics(
    logits: torch.Tensor,
    top_idx: torch.Tensor,
    top_prob: torch.Tensor,
    tail_prob: torch.Tensor,
    ctrl_mask: Optional[torch.Tensor] = None,
    valid_mask: Optional[torch.Tensor] = None,
    is_on_policy: Optional[torch.Tensor] = None,
    domain_ids: Optional[torch.Tensor] = None,
    input_ids: Optional[torch.Tensor] = None,
    top10_logits: Optional[torch.Tensor] = None,
    beta_floors_by_domain: Optional[Union[torch.Tensor, Mapping[str, float], Mapping[int, float]]] = None,
    beta_targets_by_domain: Optional[Union[torch.Tensor, Mapping[str, float], Mapping[int, float]]] = None,
    fkl_off_weight: float = 0.30,
    jsd4_off_weight: float = 0.70,
    fkl_on_weight: float = 0.25,
    srkl_on_weight: float = 0.75,
    alpha_skew: float = 0.10,
    beta_tail: float = 0.35,
    tau0: float = 0.25,
    tail_target: str = "jsd4",
    beta_tail_fkl: float = 0.0,
    tau0_fkl: float = 0.35,
    beta_tail_jsd4: float = 0.0,
    tau0_jsd4: float = 0.25,
    huber_delta: float = 1.0,
    lambda_margin: float = 0.20,
    margin_cap: float = 6.0,
    lambda_beta_tgt: float = 6.0,
    lambda_beta_floor: float = 16.0,
    delta_beta: float = 0.025,
    ctrl_weight: float = 2.5,
    copy_prob_thresh: float = 0.70,
    copy_recent_window: int = 4,
    copy_hist_window: int = 16,
    copy_min_count: int = 3,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """R2A-verified E20 composite loss over Top-K + residual tail targets."""
    z = logits.float()
    bsz, seq_t, _ = z.shape
    device = z.device
    top_idx_l = top_idx.to(device=device, dtype=torch.long)
    top_prob_f = top_prob.to(device=device, dtype=torch.float32)
    tail_prob_f = tail_prob.to(device=device, dtype=torch.float32)

    lsm = F.log_softmax(z, dim=-1)
    q_top_lp = torch.gather(lsm, dim=-1, index=top_idx_l)
    q_top = torch.exp(q_top_lp)

    # Exact (K + 1) normalized distributions
    p_all = torch.cat([top_prob_f.clamp_min(0.0), tail_prob_f.clamp_min(0.0).unsqueeze(-1)], dim=-1).clamp_min(1e-12)
    p_all = p_all / p_all.sum(dim=-1, keepdim=True)
    q_tail = (1.0 - q_top.sum(dim=-1)).clamp_min(1e-12)
    q_all = torch.cat([q_top, q_tail.unsqueeze(-1)], dim=-1).clamp_min(1e-12)
    q_all = q_all / q_all.sum(dim=-1, keepdim=True)

    log_p = torch.log(p_all)
    log_q = torch.log(q_all)

    # 1. Exact Forward KL (safe log_q_fkl avoids 1-sum cancellation spikes)
    q_top_sum = q_top.sum(dim=-1).clamp(0.0, 1.0 - 1e-7)
    q_tail_lp = torch.log((1.0 - q_top_sum).clamp_min(1e-7))
    log_q_fkl = torch.cat([q_top_lp, q_tail_lp.unsqueeze(-1)], dim=-1)
    fkl_tok = (p_all * (log_p - log_q_fkl)).sum(dim=-1).clamp_min(0.0)

    # 2. Exact 4 * JSD(p, q) (Fisher curvature c = 1.00)
    m_js = (0.5 * (p_all + q_all)).clamp_min(1e-12)
    log_m_js = torch.log(m_js)
    kl_pm = (p_all * (log_p - log_m_js)).sum(dim=-1).clamp_min(0.0)
    kl_qm = (q_all * (log_q - log_m_js)).sum(dim=-1).clamp_min(0.0)
    jsd4_tok = 2.0 * (kl_pm + kl_qm)

    # 3. Curvature-normalized Skew-RKL: SkewRKL_alpha / (1 - alpha)^2 (c = 1.00; 0.81 at alpha=0.10)
    m_r = (alpha_skew * q_all + (1.0 - alpha_skew) * p_all).clamp_min(1e-12)
    srkl_raw_tok = (q_all * (log_q - torch.log(m_r))).sum(dim=-1).clamp_min(0.0)
    srkl_norm_denom = max((1.0 - float(alpha_skew)) ** 2, 1e-6)
    srkl_norm_tok = srkl_raw_tok / srkl_norm_denom

    # 4. Off-policy vs On-policy base + flexible Huber tail penalty (`jsd4`, `fkl`, or `hybrid`)
    if is_on_policy is None:
        on_mask_b = torch.zeros((bsz,), dtype=torch.bool, device=device)
    else:
        on_mask_b = is_on_policy.to(device=device, dtype=torch.bool).view(bsz)
    base_off_tok = fkl_off_weight * fkl_tok + jsd4_off_weight * jsd4_tok
    base_on_tok = fkl_on_weight * fkl_tok + srkl_on_weight * srkl_norm_tok
    base_tok = torch.where(on_mask_b.view(bsz, 1), base_on_tok, base_off_tok)
    if tail_target == "jsd4":
        tail_pen_tok = beta_tail * _huber_half(F.relu(jsd4_tok - tau0), huber_delta)
    elif tail_target == "fkl":
        b_fkl = beta_tail_fkl if beta_tail_fkl > 0.0 else beta_tail
        tail_pen_tok = b_fkl * _huber_half(F.relu(fkl_tok - tau0_fkl), huber_delta)
    elif tail_target == "hybrid":
        if beta_tail_fkl <= 0.0 and beta_tail_jsd4 <= 0.0:
            raise ValueError(
                "tail_target='hybrid' requires beta_tail_fkl > 0 or beta_tail_jsd4 > 0 (got both <= 0.0)"
            )
        tail_pen_tok = (
            beta_tail_fkl * _huber_half(F.relu(fkl_tok - tau0_fkl), huber_delta)
            + beta_tail_jsd4 * _huber_half(F.relu(jsd4_tok - tau0_jsd4), huber_delta)
        )
    else:
        raise ValueError(f"Unsupported tail_target: {tail_target!r} (expected 'jsd4', 'fkl', or 'hybrid')")
    per_tok_kl = base_tok + tail_pen_tok

    # 5. Scale-Invariant Top-2 Margin Hinge: exact d(margin_tok)/d(beta) == 0
    k10 = min(10, top_idx_l.shape[-1])
    if top10_logits is not None:
        k10 = min(k10, top10_logits.shape[-1])
    z_s_top10 = torch.gather(z, dim=-1, index=top_idx_l[..., :k10])
    zs_c = z_s_top10 - z_s_top10.mean(dim=-1, keepdim=True)
    # +1e-12 inside sqrt guarantees finite zero grad even for flat logits
    s_q = torch.sqrt(zs_c.square().mean(dim=-1) + 1e-12)

    p1 = p_all[..., 0].clamp_min(1e-7)
    p2 = p_all[..., 1].clamp_min(1e-7) if p_all.shape[-1] >= 2 else p1
    m_p_prob = torch.log(p1 / p2).clamp(0.0, float(margin_cap))

    if top10_logits is not None:
        zt_raw = top10_logits[..., :k10].to(device=device, dtype=torch.float32)
        t10_fin = torch.isfinite(zt_raw).all(dim=-1)
        zt_safe = torch.where(t10_fin.unsqueeze(-1), zt_raw, torch.zeros_like(zt_raw))
        zt_c = zt_safe - zt_safe.mean(dim=-1, keepdim=True)
        zt_var = zt_c.square().mean(dim=-1)
        s_p = torch.where(t10_fin & (zt_var > 1e-12), torch.sqrt(zt_var.clamp_min(1e-12)), s_q.detach())
        if k10 >= 2:
            m_p_t10 = (zt_safe[..., 0] - zt_safe[..., 1]).clamp(0.0, float(margin_cap))
            m_p_cap = torch.where(t10_fin, m_p_t10, m_p_prob)
        else:
            m_p_cap = m_p_prob
    else:
        tp10 = top_prob_f[..., :k10]
        all_p_ok = (tp10 > 1e-6).all(dim=-1)
        safe_tp = torch.where(all_p_ok.unsqueeze(-1), tp10.clamp_min(1e-6), torch.ones_like(tp10))
        lp_c = torch.log(safe_tp)
        lp_c = lp_c - lp_c.mean(dim=-1, keepdim=True)
        lp_var = lp_c.square().mean(dim=-1)
        s_p = torch.where(all_p_ok & (lp_var > 1e-12), torch.sqrt(lp_var.clamp_min(1e-12)), s_q.detach())
        m_p_cap = m_p_prob

    v1 = top_idx_l[..., 0]
    z_v1 = torch.gather(z, dim=-1, index=v1.unsqueeze(-1)).squeeze(-1)
    top2_v, top2_i = torch.topk(z, k=2, dim=-1)
    z_runner = torch.where(top2_i[..., 0] == v1, top2_v[..., 1], top2_v[..., 0])
    s_ratio = (s_p / s_q).clamp(0.1, 10.0)
    m_q_norm = (z_v1 - z_runner) * s_ratio
    margin_tok = F.relu(m_p_cap - m_q_norm).square()

    # 6. Token masks: valid_mask (pad zeroing) + post-teacher copying zero-mask + ctrl_weight
    if valid_mask is None:
        v_mask = torch.ones((bsz, seq_t), dtype=torch.bool, device=device)
    else:
        v_mask = valid_mask.to(device=device, dtype=torch.bool)

    if input_ids is not None and bool(on_mask_b.any().item()):
        copy_mask = compute_post_teacher_copy_mask(
            top_idx_l[..., 0],
            top_prob_f[..., 0],
            input_ids,
            on_mask_b,
            prob_thresh=copy_prob_thresh,
            recent_window=copy_recent_window,
            hist_window=copy_hist_window,
            min_count=copy_min_count,
        )
    else:
        copy_mask = torch.zeros((bsz, seq_t), dtype=torch.bool, device=device)

    active_mask = v_mask & (~copy_mask)
    if ctrl_mask is not None:
        c_mask = ctrl_mask.to(device=device, dtype=torch.bool) & active_mask
        w = torch.where(
            active_mask,
            1.0 + (float(ctrl_weight) - 1.0) * c_mask.float(),
            torch.zeros((bsz, seq_t), dtype=torch.float32, device=device),
        )
    else:
        w = active_mask.float()

    w_sum = w.sum()
    has_w = w_sum > 0.0
    denom_w = w_sum.clamp_min(1.0)
    loss_base = torch.where(has_w, (base_tok * w).sum() / denom_w, torch.zeros((), device=device))
    loss_tail = torch.where(has_w, (tail_pen_tok * w).sum() / denom_w, torch.zeros((), device=device))
    loss_kl = torch.where(has_w, (per_tok_kl * w).sum() / denom_w, torch.zeros((), device=device))
    loss_margin = torch.where(has_w, (margin_tok * w).sum() / denom_w, torch.zeros((), device=device))

    # 7. Per-Sequence Huber-Clipped beta_top10 Floor (hard grad cap <= 6.0*0.025 + 16.0*0.025 = 0.55)
    cov_tok, var_tok = _beta_top10_cov_var_e20(
        z, top_idx_l, top_prob_f, top10_logits=top10_logits.to(device=device) if top10_logits is not None else None,
    )
    vm_f = v_mask.float()
    active_f = active_mask.float()
    cov_seq = (cov_tok * active_f).sum(dim=-1)
    var_seq = (var_tok * active_f).sum(dim=-1)
    seq_valid = var_seq > 1e-6
    beta_seq = torch.where(seq_valid, cov_seq / var_seq.clamp_min(1e-6), torch.ones_like(cov_seq))

    floors_tbl = _resolve_beta_floors_tensor(beta_floors_by_domain, device=device)
    if domain_ids is None:
        dom_idx = torch.zeros((bsz,), dtype=torch.long, device=device)
    else:
        dom_idx = domain_ids.to(device=device, dtype=torch.long).view(bsz).clamp(0, floors_tbl.numel() - 1)
    floor_seq = floors_tbl[dom_idx]

    if beta_targets_by_domain is not None:
        targets_tbl = _resolve_beta_targets_tensor(beta_targets_by_domain, device=device)
        dom_idx_tgt = (
            torch.zeros((bsz,), dtype=torch.long, device=device)
            if domain_ids is None
            else domain_ids.to(device=device, dtype=torch.long).view(bsz).clamp(0, targets_tbl.numel() - 1)
        )
        target_seq = targets_tbl[dom_idx_tgt]
    else:
        target_seq = torch.ones_like(beta_seq)
    diff_tgt = target_seq - beta_seq
    abs_diff_tgt = diff_tgt.abs()
    h_tgt = torch.where(
        abs_diff_tgt <= delta_beta,
        0.5 * diff_tgt * diff_tgt,
        delta_beta * (abs_diff_tgt - 0.5 * delta_beta),
    )
    u_floor = F.relu(floor_seq - beta_seq)
    h_floor = _huber_half(u_floor, delta_beta)
    l_beta_seq = lambda_beta_tgt * h_tgt + lambda_beta_floor * h_floor

    n_seq_valid = seq_valid.float().sum()
    loss_beta = torch.where(
        n_seq_valid > 0.0,
        (l_beta_seq * seq_valid.float()).sum() / n_seq_valid.clamp_min(1.0),
        torch.zeros((), device=device),
    )

    total_loss = loss_kl + float(lambda_margin) * loss_margin + loss_beta

    # Diagnostics (computed over valid non-pad tokens)
    v_sum = vm_f.sum()
    has_v = v_sum > 0.0
    v_den = v_sum.clamp_min(1.0)
    fkl_mean = torch.where(has_v, (fkl_tok.detach() * vm_f).sum() / v_den, torch.zeros((), device=device))
    jsd4_mean = torch.where(has_v, (jsd4_tok.detach() * vm_f).sum() / v_den, torch.zeros((), device=device))
    srkl_mean = torch.where(has_v, (srkl_raw_tok.detach() * vm_f).sum() / v_den, torch.zeros((), device=device))
    marg_mean = torch.where(has_v, (margin_tok.detach() * vm_f).sum() / v_den, torch.zeros((), device=device))
    cov_tot = (cov_tok.detach() * vm_f).sum()
    var_tot = (var_tok.detach() * vm_f).sum()
    beta_top10 = torch.where(var_tot > 1e-6, cov_tot / var_tot.clamp_min(1e-6), torch.ones((), device=device))
    fkl_valid_flat = fkl_tok.detach()[v_mask]
    p99_fkl = torch.quantile(fkl_valid_flat, 0.99) if fkl_valid_flat.numel() > 0 else torch.zeros((), device=device)
    frac_gt1 = (fkl_valid_flat > 1.0).float().mean() if fkl_valid_flat.numel() > 0 else torch.zeros((), device=device)
    copy_masked_frac = torch.where(has_v, (copy_mask & v_mask).float().sum() / v_den, torch.zeros((), device=device))

    metrics: Dict[str, torch.Tensor] = {
        "total_loss": total_loss.detach(),
        "loss_base": loss_base.detach(),
        "loss_tail": loss_tail.detach(),
        "loss_margin": loss_margin.detach(),
        "loss_beta": loss_beta.detach(),
        "fkl": fkl_mean,
        "jsd4": jsd4_mean,
        "srkl": srkl_mean,
        "margin": marg_mean,
        "beta_top10": beta_top10,
        "beta_seq": beta_seq.detach(),
        "p99_fkl": p99_fkl,
        "frac_gt1": frac_gt1,
        "copy_masked_frac": copy_masked_frac,
        "valid_frac": vm_f.mean().detach(),
    }
    return total_loss, metrics


@torch.no_grad()
def apply_decoupled_norm_prox_and_clamp(
    norm_params: Union[Sequence[nn.Parameter], Mapping[str, nn.Parameter]],
    init_norms: Union[Sequence[torch.Tensor], Mapping[str, torch.Tensor]],
    lr_norm: float,
    wd_prox: float = 50.0,
    max_rel_drift: float = 0.02,
) -> None:
    """Apply decoupled proximal pull toward initial RMSNorm weights and hard relative drift clamp."""
    alpha = float(lr_norm) * float(wd_prox)
    drift = float(max_rel_drift)
    if isinstance(norm_params, Mapping):
        assert isinstance(init_norms, Mapping), "init_norms must be a Mapping when norm_params is a Mapping"
        pairs = [(norm_params[k], init_norms[k]) for k in norm_params]
    else:
        assert not isinstance(init_norms, Mapping), "init_norms must be a Sequence when norm_params is a Sequence"
        assert len(norm_params) == len(init_norms), f"Length mismatch: {len(norm_params)} != {len(init_norms)}"
        pairs = list(zip(norm_params, init_norms))

    for p, p0 in pairs:
        p0_d = p0.to(device=p.device, dtype=p.dtype)
        p.add_(p - p0_d, alpha=-alpha)
        bound = drift * p0_d.abs().clamp_min(0.1)
        p.copy_(torch.clamp(p, p0_d - bound, p0_d + bound))


def build_stratified_batch_order(
    domain_ids: Sequence[int],
    is_on_policy: Sequence[int],
    macro_bs: int = 16,
    seed: int = 42,
) -> List[int]:
    """Build a permutation of indices where every macro-batch of `macro_bs` carries a proportional
    mix of all present domains AND on-policy sequences.
    """
    n_total = len(domain_ids)
    assert len(is_on_policy) == n_total, f"Length mismatch: {len(domain_ids)} != {len(is_on_policy)}"
    if n_total == 0:
        return []
    macro_bs = max(1, int(macro_bs))
    rng = np.random.default_rng(int(seed))

    n_full = n_total // macro_bs
    rem = n_total % macro_bs
    caps: List[int] = [macro_bs] * n_full + ([rem] if rem > 0 else [])
    n_batches = len(caps)
    if n_batches <= 1:
        perm = rng.permutation(n_total).tolist()
        return [int(i) for i in perm]

    # Group indices by (domain_id, is_on_policy) and shuffle within each bucket
    dom_vals = [int(d) for d in domain_ids]
    on_vals = [1 if bool(op) else 0 for op in is_on_policy]
    unique_doms = sorted(set(dom_vals))

    on_buckets: Dict[int, List[int]] = {d: [] for d in unique_doms}
    off_buckets: Dict[int, List[int]] = {d: [] for d in unique_doms}
    for i, (d, op) in enumerate(zip(dom_vals, on_vals)):
        (on_buckets if op else off_buckets)[d].append(i)
    for d in unique_doms:
        rng.shuffle(on_buckets[d])
        rng.shuffle(off_buckets[d])

    batches: List[List[int]] = [[] for _ in range(n_batches)]
    dom_counts: List[Dict[int, int]] = [{d: 0 for d in unique_doms} for _ in range(n_batches)]
    on_counts: List[int] = [0 for _ in range(n_batches)]

    # Pass 1: Spread on-policy items evenly across batches (grouped by domain so on-policy domains also disperse)
    on_flat: List[Tuple[int, int]] = []
    for d in unique_doms:
        for idx in on_buckets[d]:
            on_flat.append((idx, d))
    if on_flat:
        n_on = len(on_flat)
        tail_on_quota = int(round(n_on * (rem / float(n_total)))) if rem > 0 else 0
        tail_on_quota = min(tail_on_quota, rem)
        full_on = on_flat[: n_on - tail_on_quota]
        tail_on = on_flat[n_on - tail_on_quota :]
        start_b = int(rng.integers(0, max(1, n_full))) if n_full > 0 else 0
        for pos, (idx, d) in enumerate(full_on):
            b = (start_b + pos) % n_full
            while len(batches[b]) >= caps[b]:
                b = (b + 1) % n_full
            batches[b].append(idx)
            dom_counts[b][d] += 1
            on_counts[b] += 1
        for idx, d in tail_on:
            b = n_batches - 1
            batches[b].append(idx)
            dom_counts[b][d] += 1
            on_counts[b] += 1

    # Pass 2: Assign off-policy items domain-by-domain to batches with lowest normalized domain count & fill
    # Process rarer domains first so they always find open slots in every batch
    dom_order_off = sorted(unique_doms, key=lambda d: len(off_buckets[d]))
    tie_order = rng.random((len(unique_doms) + 1, n_batches))
    for di, d in enumerate(dom_order_off):
        t_row = tie_order[di]
        for idx in off_buckets[d]:
            best_b = -1
            best_key: Optional[Tuple[float, float, float]] = None
            for b in range(n_batches):
                if len(batches[b]) >= caps[b]:
                    continue
                # Normalize by batch capacity so full batches receive exact integer parity (max diff <= 1)
                c_norm = dom_counts[b][d] / float(caps[b])
                fill_norm = len(batches[b]) / float(caps[b])
                key = (c_norm, fill_norm, float(t_row[b]))
                if best_key is None or key < best_key:
                    best_key = key
                    best_b = b
            assert best_b >= 0
            batches[best_b].append(idx)
            dom_counts[best_b][d] += 1

    # Shuffle inside each macro-batch and shuffle the order of full macro-batches (keep partial tail last)
    full_order = rng.permutation(n_full).tolist() if n_full > 0 else []
    out: List[int] = []
    for b in full_order:
        rng.shuffle(batches[b])
        out.extend(batches[b])
    if rem > 0:
        rng.shuffle(batches[-1])
        out.extend(batches[-1])
    return out


def sort_macro_batch_by_length(indices: Sequence[int], seq_lens: Sequence[int]) -> List[int]:
    """Sort a macro-batch by descending `valid_len` so micro-batches pair matching lengths (e.g. 2048 with 2048)."""
    return sorted((int(i) for i in indices), key=lambda idx: int(seq_lens[idx]), reverse=True)


def compute_polyak_sweep_steps(
    total_steps: int,
    polyak_every: int = 0,
    skip_polyak: bool = False,
) -> set[int]:
    """Compute step schedule for T2b Polyak sweeps (`polyak_every > 0` runs periodic + final; `0` keeps legacy half/final)."""
    if skip_polyak or total_steps <= 0:
        return set()
    if polyak_every > 0:
        steps = set(range(int(polyak_every), int(total_steps) + 1, int(polyak_every)))
        steps.add(int(total_steps))
        return steps
    return {total_steps // 2, total_steps} if total_steps >= 4 else set()


def check_e20_kill_gates(
    val_metrics: Mapping[str, Any],
    unsloth_val: Mapping[str, Any],
    verify_res: Optional[Mapping[str, Any]] = None,
    smoke_res: Optional[Mapping[str, Any]] = None,
    gguf_bytes: Optional[int] = None,
    output_norm_ratio: Optional[float] = None,
    beta_floors: Optional[Mapping[str, float]] = None,
    beta_upper: float = 1.015,
) -> Tuple[bool, Dict[str, Any]]:
    """Fail-closed evaluation of all 8 E20/E21 Hard Kill Gates (G1..G8).

    - G1..G6: All E19 strict val_128 KL & tail gates against Unsloth UD-IQ2_XXS.
    - G7 (FIXED): Relative 5-domain beta_top10 gate `unsloth_beta_d - 0.002 <= beta_d <= beta_upper`
      for all 5 domains AND `0.998 <= output_norm_ratio <= 1.002`.
    - G8 (FIXED): Strictly `< 10,737,418,240 B`, `top1_matches == total`, `max_lp_diff < 0.05`,
      `smoke_res["total_loops"] == 0`, `smoke_res["total_truncs"] == 0`, and `smoke_res["pass"] is True`.
    """
    max_bytes = MAX_GGUF_BYTES
    max_lp_diff_limit = 0.05
    beta_margin = 0.002
    beta_upper_v = float(beta_upper)
    eps = 1e-12

    def _val(d: Mapping[str, Any], flat_key: str, chan: Optional[str] = None, sub_key: Optional[str] = None) -> Optional[float]:
        if not isinstance(d, Mapping):
            return None
        raw: Any = None
        if flat_key in d:
            raw = d[flat_key]
        elif chan is not None and sub_key is not None:
            ch = (d.get("channels") or {}).get(chan)
            if isinstance(ch, Mapping) and sub_key in ch:
                raw = ch[sub_key]
        if raw is None or isinstance(raw, bool):
            return None
        try:
            v = float(raw)
        except (TypeError, ValueError):
            return None
        return v if math.isfinite(v) else None

    def _pos(v: Optional[float]) -> bool:
        return v is not None and math.isfinite(v) and v > 0.0

    def _nonneg(v: Optional[float]) -> bool:
        return v is not None and math.isfinite(v) and v >= 0.0

    def _dom_ok(d: Mapping[str, Any], chan: str) -> bool:
        if not isinstance(d, Mapping):
            return False
        chans = d.get("channels")
        if chans is None:
            return True
        if not isinstance(chans, Mapping):
            return False
        ch = chans.get(chan)
        if not isinstance(ch, Mapping):
            return False
        n = ch.get("n_seqs")
        if n is None:
            return True
        return isinstance(n, (int, float)) and not isinstance(n, bool) and int(n) > 0

    def _ctrl_ok(d: Mapping[str, Any]) -> bool:
        if not isinstance(d, Mapping):
            return False
        if "ctrl_tokens_eval" in d:
            n = d["ctrl_tokens_eval"]
            return isinstance(n, (int, float)) and not isinstance(n, bool) and int(n) > 0
        return True

    def _r(v: Optional[float], nd: int = 6) -> Optional[float]:
        return round(v, nd) if (v is not None and math.isfinite(v)) else None

    def _ratio(num: Optional[float], den: Optional[float]) -> Optional[float]:
        if _nonneg(num) and _pos(den):
            return round(float(num) / float(den), 5)  # type: ignore[arg-type]
        return None

    fw_kl = _val(val_metrics, "fw_kl", "fineweb", "kl")
    u_fw_kl = _val(unsloth_val, "fw_kl", "fineweb", "kl")
    fw_p99 = _val(val_metrics, "fw_p99", "fineweb", "p99")
    u_fw_p99 = _val(unsloth_val, "fw_p99", "fineweb", "p99")
    fw_max = _val(val_metrics, "fw_max", "fineweb", "max")
    u_fw_max = _val(unsloth_val, "fw_max", "fineweb", "max")
    fw_frac_gt1 = _val(val_metrics, "fw_frac_gt1", "fineweb", "frac_gt1")
    u_fw_frac_gt1 = _val(unsloth_val, "fw_frac_gt1", "fineweb", "frac_gt1")
    fw_margin = _val(val_metrics, "fw_margin", "fineweb", "margin")
    u_fw_margin = _val(unsloth_val, "fw_margin", "fineweb", "margin")

    stem_kl = _val(val_metrics, "stem_kl", "college_stem", "kl")
    u_stem_kl = _val(unsloth_val, "stem_kl", "college_stem", "kl")
    stem_p99 = _val(val_metrics, "stem_p99", "college_stem", "p99")
    u_stem_p99 = _val(unsloth_val, "stem_p99", "college_stem", "p99")

    math_kl = _val(val_metrics, "math_kl", "harmony_math", "kl")
    u_math_kl = _val(unsloth_val, "math_kl", "harmony_math", "kl")
    code_kl = _val(val_metrics, "code_kl", "harmony_code", "kl")
    u_code_kl = _val(unsloth_val, "code_kl", "harmony_code", "kl")
    sci_kl = _val(val_metrics, "sci_kl", "harmony_sci_chat", "kl")
    u_sci_kl = _val(unsloth_val, "sci_kl", "harmony_sci_chat", "kl")

    ctrl_clean_kl = _val(val_metrics, "ctrl_clean_kl")
    u_ctrl_clean_kl = _val(unsloth_val, "ctrl_clean_kl")

    fw_present = _dom_ok(val_metrics, "fineweb") and _dom_ok(unsloth_val, "fineweb")
    stem_present = _dom_ok(val_metrics, "college_stem") and _dom_ok(unsloth_val, "college_stem")
    hm_present = all(
        _dom_ok(val_metrics, d) and _dom_ok(unsloth_val, d)
        for d in ("harmony_math", "harmony_code", "harmony_sci_chat")
    )
    ctrl_present = _ctrl_ok(val_metrics) and _ctrl_ok(unsloth_val)

    g1_ok = bool(fw_present and _nonneg(fw_kl) and _pos(u_fw_kl) and fw_kl <= 0.990 * u_fw_kl + eps)  # type: ignore[operator]
    g2_ok = bool(
        fw_present
        and _nonneg(fw_p99) and _pos(u_fw_p99) and fw_p99 <= 1.000 * u_fw_p99 + eps  # type: ignore[operator]
        and _nonneg(fw_max) and _pos(u_fw_max) and fw_max <= 1.050 * u_fw_max + eps  # type: ignore[operator]
        and _nonneg(fw_frac_gt1) and _pos(u_fw_frac_gt1) and fw_frac_gt1 <= 1.000 * u_fw_frac_gt1 + eps  # type: ignore[operator]
    )
    g3_ok = bool(fw_present and _nonneg(fw_margin) and _pos(u_fw_margin) and fw_margin <= 1.000 * u_fw_margin + eps)  # type: ignore[operator]
    g4_ok = bool(
        stem_present
        and _nonneg(stem_kl) and _pos(u_stem_kl) and stem_kl <= 0.970 * u_stem_kl + eps  # type: ignore[operator]
        and _nonneg(stem_p99) and _pos(u_stem_p99) and stem_p99 <= 1.000 * u_stem_p99 + eps  # type: ignore[operator]
    )
    g5_ok = bool(
        hm_present
        and _nonneg(math_kl) and _pos(u_math_kl) and math_kl <= 0.900 * u_math_kl + eps  # type: ignore[operator]
        and _nonneg(code_kl) and _pos(u_code_kl) and code_kl <= 0.920 * u_code_kl + eps  # type: ignore[operator]
        and _nonneg(sci_kl) and _pos(u_sci_kl) and sci_kl <= 0.950 * u_sci_kl + eps  # type: ignore[operator]
    )
    g6_ok = bool(
        ctrl_present
        and _nonneg(ctrl_clean_kl) and _pos(u_ctrl_clean_kl)
        and ctrl_clean_kl <= 0.850 * u_ctrl_clean_kl + eps  # type: ignore[operator]
    )

    # G7: Relative 5-domain beta_top10 gate + output_norm_ratio in [0.998, 1.002]
    fallback_floors = dict(UNSLOTH_VAL128_BETA_FLOORS)
    if beta_floors is not None:
        for dom in DOMAIN_ORDER:
            if dom in beta_floors and beta_floors[dom] is not None:
                fallback_floors[dom] = float(beta_floors[dom])

    beta_details: Dict[str, Dict[str, Any]] = {}
    all_beta_ok = True
    for dom in DOMAIN_ORDER:
        cand_b = _extract_domain_beta(val_metrics, dom)
        u_b = _extract_domain_beta(unsloth_val, dom)
        if u_b is None:
            u_b = fallback_floors.get(dom)
        low = (u_b - beta_margin) if u_b is not None else None
        dom_ok = bool(
            _dom_ok(val_metrics, dom)
            and cand_b is not None
            and low is not None
            and (low - eps) <= cand_b <= (beta_upper_v + eps)
        )
        if not dom_ok:
            all_beta_ok = False
        beta_details[dom] = {
            "passed": dom_ok,
            "beta_top10": _r(cand_b, 5),
            "unsloth_beta_top10": _r(u_b, 5),
            "min_allowed": _r(low, 5),
            "max_allowed": beta_upper_v,
        }

    norm_ratio_v = (
        float(output_norm_ratio)
        if (output_norm_ratio is not None and not isinstance(output_norm_ratio, bool) and math.isfinite(float(output_norm_ratio)))
        else None
    )
    norm_ok = bool(norm_ratio_v is not None and (0.998 - eps) <= norm_ratio_v <= (1.002 + eps))
    g7_ok = bool(all_beta_ok and norm_ok)

    # G8: Sub-10 GiB + verify_logits parity (< 0.05) + hard smoke (0 loops, 0 truncs, pass is True)
    fb_v = int(gguf_bytes) if (gguf_bytes is not None and not isinstance(gguf_bytes, bool)) else None
    size_ok = bool(fb_v is not None and 0 < fb_v < max_bytes)

    v_skipped = bool(verify_res.get("skipped", False)) if isinstance(verify_res, Mapping) else True
    v_ok_flag = verify_res.get("ok", True) if isinstance(verify_res, Mapping) else False
    raw_matches = (
        verify_res.get("top1_matches")
        if (isinstance(verify_res, Mapping) and "top1_matches" in verify_res)
        else (verify_res.get("matches") if isinstance(verify_res, Mapping) else None)
    )
    raw_total = verify_res.get("total") if isinstance(verify_res, Mapping) else None
    raw_lp = verify_res.get("max_lp_diff") if isinstance(verify_res, Mapping) else None
    v_matches = int(raw_matches) if (raw_matches is not None and not isinstance(raw_matches, bool)) else None
    v_total = int(raw_total) if (raw_total is not None and not isinstance(raw_total, bool)) else None
    v_lp_diff = (
        float(raw_lp)
        if (raw_lp is not None and not isinstance(raw_lp, bool) and math.isfinite(float(raw_lp)))
        else None
    )
    verify_ok = bool(
        isinstance(verify_res, Mapping)
        and not v_skipped
        and v_ok_flag is not False
        and v_matches is not None and v_total is not None
        and v_total > 0 and v_matches == v_total
        and v_lp_diff is not None and v_lp_diff < max_lp_diff_limit
    )

    s_skipped = bool(smoke_res.get("skipped", False)) if isinstance(smoke_res, Mapping) else True
    raw_loops = (
        smoke_res.get("total_loops")
        if (isinstance(smoke_res, Mapping) and "total_loops" in smoke_res)
        else (smoke_res.get("smoke_loops") if isinstance(smoke_res, Mapping) else None)
    )
    raw_truncs = (
        smoke_res.get("total_truncs")
        if (isinstance(smoke_res, Mapping) and "total_truncs" in smoke_res)
        else (smoke_res.get("smoke_truncs") if isinstance(smoke_res, Mapping) else None)
    )
    s_loops = int(raw_loops) if (raw_loops is not None and not isinstance(raw_loops, bool)) else None
    s_truncs = int(raw_truncs) if (raw_truncs is not None and not isinstance(raw_truncs, bool)) else None
    s_pass = smoke_res.get("pass") if isinstance(smoke_res, Mapping) else None
    smoke_ok = bool(
        isinstance(smoke_res, Mapping)
        and not s_skipped
        and s_loops is not None and s_loops == 0
        and s_truncs is not None and s_truncs == 0
        and s_pass is True
    )
    g8_ok = bool(size_ok and verify_ok and smoke_ok)

    gates: Dict[str, Dict[str, Any]] = {
        "G1": {"passed": g1_ok, "fw_kl": _r(fw_kl), "u_fw_kl": _r(u_fw_kl), "ratio": _ratio(fw_kl, u_fw_kl), "threshold": 0.990},
        "G2": {
            "passed": g2_ok,
            "fw_p99": _r(fw_p99), "u_fw_p99": _r(u_fw_p99), "fw_p99_ratio": _ratio(fw_p99, u_fw_p99),
            "fw_max": _r(fw_max), "u_fw_max": _r(u_fw_max), "fw_max_ratio": _ratio(fw_max, u_fw_max),
            "fw_frac_gt1": _r(fw_frac_gt1), "u_fw_frac_gt1": _r(u_fw_frac_gt1), "fw_frac_gt1_ratio": _ratio(fw_frac_gt1, u_fw_frac_gt1),
        },
        "G3": {"passed": g3_ok, "fw_margin": _r(fw_margin), "u_fw_margin": _r(u_fw_margin), "ratio": _ratio(fw_margin, u_fw_margin), "threshold": 1.000},
        "G4": {
            "passed": g4_ok,
            "stem_kl": _r(stem_kl), "u_stem_kl": _r(u_stem_kl), "stem_kl_ratio": _ratio(stem_kl, u_stem_kl),
            "stem_p99": _r(stem_p99), "u_stem_p99": _r(u_stem_p99), "stem_p99_ratio": _ratio(stem_p99, u_stem_p99),
        },
        "G5": {
            "passed": g5_ok,
            "math_kl": _r(math_kl), "u_math_kl": _r(u_math_kl), "math_ratio": _ratio(math_kl, u_math_kl),
            "code_kl": _r(code_kl), "u_code_kl": _r(u_code_kl), "code_ratio": _ratio(code_kl, u_code_kl),
            "sci_kl": _r(sci_kl), "u_sci_kl": _r(u_sci_kl), "sci_ratio": _ratio(sci_kl, u_sci_kl),
        },
        "G6": {
            "passed": g6_ok,
            "ctrl_clean_kl": _r(ctrl_clean_kl), "u_ctrl_clean_kl": _r(u_ctrl_clean_kl),
            "ratio": _ratio(ctrl_clean_kl, u_ctrl_clean_kl), "threshold": 0.850,
            "ctrl_tokens_eval": val_metrics.get("ctrl_tokens_eval") if isinstance(val_metrics, Mapping) else None,
        },
        "G7": {
            "passed": g7_ok,
            "domains": beta_details,
            "output_norm_ratio": _r(norm_ratio_v),
            "output_norm_ok": norm_ok,
        },
        "G8": {
            "passed": g8_ok,
            "size_ok": size_ok,
            "gguf_bytes": fb_v,
            "max_bytes": max_bytes,
            "verify_ok": verify_ok,
            "top1_matches": v_matches,
            "total": v_total,
            "max_lp_diff": _r(v_lp_diff),
            "max_lp_diff_limit": max_lp_diff_limit,
            "smoke_ok": smoke_ok,
            "total_loops": s_loops,
            "total_truncs": s_truncs,
            "smoke_pass": s_pass,
        },
    }
    failed = [k for k, v in gates.items() if not v["passed"]]
    all_passed = len(failed) == 0
    report: Dict[str, Any] = {
        "all_passed": all_passed,
        "n_passed": len(gates) - len(failed),
        "n_total": len(gates),
        "failed_gates": failed,
        "gates": gates,
    }
    return all_passed, report


def _count_g1_g7_pass(
    val_metrics: Mapping[str, Any],
    unsloth_val: Mapping[str, Any],
    beta_floors: Optional[Mapping[str, float]] = None,
    output_norm_ratio: float = 1.0,
    beta_upper: float = 1.015,
) -> int:
    _, rep = check_e20_kill_gates(
        val_metrics,
        unsloth_val,
        verify_res=None,
        smoke_res=None,
        gguf_bytes=None,
        output_norm_ratio=output_norm_ratio,
        beta_floors=beta_floors,
        beta_upper=beta_upper,
    )
    return sum(1 for k in ("G1", "G2", "G3", "G4", "G5", "G6", "G7") if rep["gates"][k]["passed"])


def polyak_accepts_e20(
    va_d: Mapping[str, Any],
    vb_d: Mapping[str, Any],
    u_val128: Mapping[str, Any],
    beta_tol: float = 0.002,
    beta_max: float = 1.015,
    beta_floors: Optional[Mapping[str, float]] = None,
    beta_upper: Optional[float] = None,
) -> Tuple[bool, str]:
    """E20/E21 relative-gated T2b Polyak acceptance check across composite, FW tails, all 5 domain betas, and G1..G7."""
    eps = 1e-12
    beta_lim = float(beta_upper) if beta_upper is not None else float(beta_max)
    if va_d.get("composite") is None or vb_d.get("composite") is None:
        return False, "missing_composite"
    if not (float(va_d["composite"]) < float(vb_d["composite"])):
        return False, f"composite_no_improve:{va_d['composite']}>={vb_d['composite']}"
    for k in ("fw_kl", "fw_p99", "fw_margin"):
        cv, uv = va_d.get(k), u_val128.get(k)
        if cv is None or uv is None or float(cv) > float(uv) + eps:
            return False, f"{k}_exceeds_unsloth:{cv}>{uv}"
    # fw_max: accept if <= u_val128["fw_max"] OR strictly improves over vb_d["fw_max"] within max(u, vb)
    cv_max, bv_max, uv_max = va_d.get("fw_max"), vb_d.get("fw_max"), u_val128.get("fw_max")
    if cv_max is None or uv_max is None:
        return False, f"fw_max_exceeds_unsloth:{cv_max}>{uv_max}"
    cv_max_f, uv_max_f = float(cv_max), float(uv_max)
    bv_max_f = float(bv_max) if bv_max is not None else None
    fw_max_ok = (cv_max_f <= uv_max_f + eps) or (
        bv_max_f is not None
        and cv_max_f < bv_max_f - eps
        and cv_max_f <= max(uv_max_f, bv_max_f) + eps
    )
    if not fw_max_ok:
        return False, f"fw_max_exceeds_unsloth:{cv_max}>{uv_max}"
    cv_gt1 = va_d.get("fw_frac_gt1")
    if cv_gt1 is None and isinstance(va_d.get("channels"), Mapping):
        fw_ch = va_d["channels"].get("fineweb")
        if isinstance(fw_ch, Mapping):
            cv_gt1 = fw_ch.get("frac_gt1")
    uv_gt1 = u_val128.get("fw_frac_gt1")
    if uv_gt1 is None and isinstance(u_val128.get("channels"), Mapping):
        u_fw_ch = u_val128["channels"].get("fineweb")
        if isinstance(u_fw_ch, Mapping):
            uv_gt1 = u_fw_ch.get("frac_gt1")
    if cv_gt1 is not None and uv_gt1 is not None and float(cv_gt1) > float(uv_gt1) + eps:
        return False, f"fw_frac_gt1_exceeds_unsloth:{cv_gt1}>{uv_gt1}"
    floors = extract_beta_floors_from_val128(u_val128)
    if beta_floors is not None:
        for d in DOMAIN_ORDER:
            if d in beta_floors and beta_floors[d] is not None:
                floors[d] = float(beta_floors[d])
    for d in DOMAIN_ORDER:
        bd = _extract_domain_beta(va_d, d)
        lo = floors[d] - float(beta_tol)
        if bd is None or not ((lo - eps) <= bd <= (beta_lim + eps)):
            return False, f"beta_{d}_out_of_band:{bd} not in [{lo:.5f}, {beta_lim:.3f}]"
    g_after = _count_g1_g7_pass(va_d, u_val128, beta_floors=floors, beta_upper=beta_lim)
    g_before = _count_g1_g7_pass(vb_d, u_val128, beta_floors=floors, beta_upper=beta_lim)
    if g_after < g_before:
        return False, f"g1_g7_regress:{g_after}<{g_before}"
    return True, "accept"


def partition_e20_params(
    model: nn.Module,
) -> Tuple[List[nn.Parameter], List[nn.Parameter], List[Tuple[str, nn.Module]], Dict[str, Any]]:
    """Hard-freeze 104 QK norms + 1 output_norm + output.weight + token_embd; train super-block scales + 208 pre/post RMSNorms."""
    scale_params: List[nn.Parameter] = []
    norm_params: List[nn.Parameter] = []
    frozen_qk_norms: List[str] = []
    frozen_out_norms: List[str] = []
    trainable_norm_names: List[str] = []

    if hasattr(model, "tok_embd") and isinstance(model.tok_embd, torch.Tensor):
        model.tok_embd.requires_grad_(False)
    if hasattr(model, "token_embd") and isinstance(model.token_embd, torch.Tensor):
        model.token_embd.requires_grad_(False)

    for nm, p in model.gguf_norm_map.items():
        if nm == "output_norm.weight":
            p.requires_grad_(False)
            frozen_out_norms.append(nm)
        elif nm.endswith(".attn_q_norm.weight") or nm.endswith(".attn_k_norm.weight"):
            p.requires_grad_(False)
            frozen_qk_norms.append(nm)
        else:
            p.requires_grad_(True)
            norm_params.append(p)
            trainable_norm_names.append(nm)

    iq_sub_mods: List[Tuple[str, nn.Module]] = []
    for nm, mod in model.gguf_linear_map.items():
        if nm == "output.weight":
            mod.d_mult.requires_grad_(False)
            if hasattr(mod, "dmin_mult"):
                mod.dmin_mult.requires_grad_(False)
            if hasattr(mod, "sc"):
                mod.sc.requires_grad_(False)
            if hasattr(mod, "ls"):
                mod.ls.requires_grad_(False)
            continue
        mod.d_mult.requires_grad_(True)
        scale_params.append(mod.d_mult)
        if hasattr(mod, "dmin_mult"):
            mod.dmin_mult.requires_grad_(True)
            scale_params.append(mod.dmin_mult)
        if hasattr(mod, "ls"):
            mod.ls.requires_grad_(False)
            iq_sub_mods.append((nm, mod))

    n_layer = int(getattr(model, "n_layer", len(frozen_qk_norms) // 2))
    assert len(frozen_out_norms) == 1, f"Expected 1 frozen output_norm, got {len(frozen_out_norms)}"
    assert len(frozen_qk_norms) == 2 * n_layer, (
        f"Expected {2 * n_layer} frozen attn_q_norm/attn_k_norm, got {len(frozen_qk_norms)}"
    )
    assert len(norm_params) == 4 * n_layer, (
        f"Expected {4 * n_layer} trainable pre/post RMSNorms, got {len(norm_params)}"
    )
    assert all(nm != "output.weight" for nm, _ in iq_sub_mods), "output.weight must never enter Polyak iq_sub_mods!"
    meta = {
        "n_layer": n_layer,
        "n_scale_params": len(scale_params),
        "n_trainable_norms": len(norm_params),
        "n_frozen_qk_norms": len(frozen_qk_norms),
        "n_frozen_output_norms": len(frozen_out_norms),
        "n_polyak_iq_sub": len(iq_sub_mods),
        "frozen_qk_norm_names": frozen_qk_norms,
        "trainable_norm_names": trainable_norm_names,
    }
    return scale_params, norm_params, iq_sub_mods, meta


def _resolve_onpolicy_pt(onpolicy_path: Path) -> Path:
    if onpolicy_path.is_file():
        return onpolicy_path
    for cand in (
        "teacher_train_onpolicy.pt",
        "e20_onpolicy_train.pt",
        "e20_onpolicy_targets.pt",
        "onpolicy_targets.pt",
        "e20_onpolicy.pt",
        "train_onpolicy.pt",
    ):
        p = onpolicy_path / cand
        if p.exists():
            return p
    pts = sorted(onpolicy_path.glob("*.pt"))
    if len(pts) == 1:
        return pts[0]
    raise FileNotFoundError(f"Could not resolve on-policy target .pt file under {onpolicy_path} (found {[p.name for p in pts]})")


def _resolve_longcot_pt(longcot_path: Path) -> Path:
    if longcot_path.is_file():
        return longcot_path
    for cand in (
        "longcot_targets.pt",
        "teacher_train_longcot.pt",
        "e21_longcot_targets.pt",
    ):
        p = longcot_path / cand
        if p.exists():
            return p
    pts = sorted(longcot_path.glob("*.pt"))
    if len(pts) == 1:
        return pts[0]
    raise FileNotFoundError(f"Could not resolve long-CoT target .pt file under {longcot_path} (found {[p.name for p in pts]})")


def _resolve_val_long_pt(val_long_path: Path) -> Path:
    if val_long_path.is_file():
        return val_long_path
    for cand in (
        "val_long_2048.pt",
        "teacher_val_long_2048.pt",
        "e21_val_long_2048.pt",
    ):
        p = val_long_path / cand
        if p.exists():
            return p
    pts = sorted(val_long_path.glob("*.pt"))
    if len(pts) == 1:
        return pts[0]
    raise FileNotFoundError(f"Could not resolve val_long_2048 .pt file under {val_long_path} (found {[p.name for p in pts]})")


def _parse_domain_filter(spec: Optional[Union[str, Sequence[Union[str, int]]]]) -> List[int]:
    if spec is None:
        return []
    raw_items: List[Union[str, int]]
    if isinstance(spec, str):
        s = spec.strip()
        if not s:
            return []
        raw_items = [tok.strip() for tok in s.split(",") if tok.strip()]
    else:
        raw_items = list(spec)
    out: List[int] = []
    seen: set[int] = set()
    for item in raw_items:
        if isinstance(item, bool):
            raise ValueError(f"Invalid domain filter item: {item!r}")
        if isinstance(item, int):
            did = int(item)
        else:
            st = str(item).strip()
            if not st:
                continue
            if st.lstrip("-").isdigit():
                did = int(st)
            elif st in DOMAIN_NAME_TO_ID:
                did = DOMAIN_NAME_TO_ID[st]
            else:
                raise ValueError(f"Unknown domain name in --onpolicy-domains: {st!r} (valid: {list(DOMAIN_ORDER)})")
        if did not in DOMAIN_ID_TO_NAME:
            raise ValueError(f"Unknown domain id in --onpolicy-domains: {did} (valid: {sorted(DOMAIN_ID_TO_NAME.keys())})")
        if did not in seen:
            seen.add(did)
            out.append(did)
    return out


def _normalize_dataset_dict(raw: Dict[str, torch.Tensor], default_on_policy: bool) -> Dict[str, Any]:
    ids = raw["input_ids"].to(dtype=torch.long)
    n_seq, seq_len = ids.shape
    t_len = seq_len - 1
    top_idx = raw["top_idx"].to(dtype=torch.int32)
    top_prob = raw["top_prob"].to(dtype=torch.float16)
    tail_prob = raw["tail_prob"].to(dtype=torch.float16)
    assert top_idx.shape[:2] == (n_seq, t_len), f"top_idx shape {top_idx.shape} incompatible with input_ids {ids.shape}"

    if "valid_mask" in raw and raw["valid_mask"] is not None:
        vm = raw["valid_mask"].to(dtype=torch.bool)
        if vm.shape[1] == seq_len:
            vm = vm[:, :-1] & vm[:, 1:]
        assert vm.shape == (n_seq, t_len), f"valid_mask shape {vm.shape} != {(n_seq, t_len)}"
    elif "attention_mask" in raw and raw["attention_mask"] is not None:
        am = raw["attention_mask"].to(dtype=torch.bool)
        vm = am[:, :-1] & am[:, 1:]
    elif "seq_lens" in raw and raw["seq_lens"] is not None:
        sl = raw["seq_lens"].to(dtype=torch.long).view(n_seq, 1)
        pos = torch.arange(t_len, dtype=torch.long).view(1, t_len)
        vm = pos < (sl - 1).clamp_min(0)
    elif "valid_len" in raw and raw["valid_len"] is not None:
        sl = raw["valid_len"].to(dtype=torch.long).view(n_seq, 1)
        pos = torch.arange(t_len, dtype=torch.long).view(1, t_len)
        vm = pos < (sl - 1).clamp_min(0)
    elif "valid_lens" in raw and raw["valid_lens"] is not None:
        sl = raw["valid_lens"].to(dtype=torch.long).view(n_seq, 1)
        pos = torch.arange(t_len, dtype=torch.long).view(1, t_len)
        vm = pos < (sl - 1).clamp_min(0)
    else:
        vm = torch.ones((n_seq, t_len), dtype=torch.bool)

    if "domain_ids" in raw and raw["domain_ids"] is not None:
        doms = raw["domain_ids"].to(dtype=torch.long).view(n_seq)
    elif "domains" in raw and raw["domains"] is not None:
        doms = torch.tensor(
            [DOMAIN_NAME_TO_ID.get(str(d), 0) if isinstance(d, str) else int(d) for d in raw["domains"]],
            dtype=torch.long,
        )
    else:
        doms = torch.zeros((n_seq,), dtype=torch.long)

    if "is_on_policy" in raw and raw["is_on_policy"] is not None:
        on_pol = raw["is_on_policy"].to(dtype=torch.bool).view(n_seq)
    else:
        on_pol = torch.full((n_seq,), bool(default_on_policy), dtype=torch.bool)

    top10 = raw.get("top10_logits")
    if top10 is not None:
        top10 = top10.to(dtype=torch.float16)

    return {
        "input_ids": ids,
        "top_idx": top_idx,
        "top_prob": top_prob,
        "tail_prob": tail_prob,
        "valid_mask": vm,
        "domain_ids": doms,
        "is_on_policy": on_pol,
        "top10_logits": top10,
    }


def _pad_dataset_to_len(
    ds: Dict[str, Any],
    target_seq_len: int,
    target_k: int,
    target_k10: Optional[int] = None,
) -> Dict[str, Any]:
    ids = ds["input_ids"]
    n_seq, cur_len = ids.shape
    cur_t = cur_len - 1
    tgt_t = target_seq_len - 1
    top_idx = ds["top_idx"]
    top_prob = ds["top_prob"]
    tail_prob = ds["tail_prob"]
    cur_k = top_idx.shape[-1]

    if cur_k > target_k:
        dropped_mass = top_prob[..., target_k:].float().sum(dim=-1)
        top_idx = top_idx[..., :target_k]
        top_prob = top_prob[..., :target_k]
        tail_prob = (tail_prob.float() + dropped_mass).clamp_min(1e-7).to(dtype=torch.float16)
    elif cur_k < target_k:
        pad_k = target_k - cur_k
        top_idx = F.pad(top_idx, (0, pad_k), value=0)
        top_prob = F.pad(top_prob, (0, pad_k), value=0.0)

    t10 = ds["top10_logits"]
    if t10 is not None and target_k10 is not None and t10.shape[-1] > target_k10:
        t10 = t10[..., :target_k10]

    if cur_len == target_seq_len:
        return {**ds, "top_idx": top_idx, "top_prob": top_prob, "tail_prob": tail_prob, "top10_logits": t10}

    pad_t = tgt_t - cur_t
    assert pad_t > 0
    ids_p = F.pad(ids, (0, pad_t), value=0)
    ti_p = F.pad(top_idx, (0, 0, 0, pad_t), value=0)
    tp_p = F.pad(top_prob, (0, 0, 0, pad_t), value=0.0)
    tl_p = F.pad(tail_prob, (0, pad_t), value=1.0)
    vm_p = F.pad(ds["valid_mask"], (0, pad_t), value=False)
    t10_p = F.pad(t10, (0, 0, 0, pad_t), value=0.0) if t10 is not None else None
    return {
        "input_ids": ids_p,
        "top_idx": ti_p,
        "top_prob": tp_p,
        "tail_prob": tl_p,
        "valid_mask": vm_p,
        "domain_ids": ds["domain_ids"],
        "is_on_policy": ds["is_on_policy"],
        "top10_logits": t10_p,
    }


def load_and_merge_e20_datasets(
    prep_dir: Union[str, Path],
    onpolicy_dir: Optional[Union[str, Path]] = None,
    *,
    onpolicy_domains: Optional[Union[str, Sequence[Union[str, int]]]] = None,
    longcot_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Load `prep_v3_gpu` train targets and optionally merge domain-filtered `e20_onpolicy` and `longcot` (up to 2048) pools."""
    prep_path = Path(prep_dir)
    base_raw = torch.load(prep_path / "teacher_train_v3.pt", map_location="cpu", weights_only=True)
    ds_base = _normalize_dataset_dict(base_raw, default_on_policy=False)
    del base_raw

    datasets: List[Dict[str, Any]] = [ds_base]

    op_str = str(onpolicy_dir).strip() if onpolicy_dir else ""
    if op_str:
        op_pt = _resolve_onpolicy_pt(Path(op_str))
        op_raw = torch.load(op_pt, map_location="cpu", weights_only=True)
        ds_op = _normalize_dataset_dict(op_raw, default_on_policy=True)
        del op_raw

        req_dom_ids = _parse_domain_filter(onpolicy_domains)
        if req_dom_ids:
            kept_counts: Dict[str, int] = {}
            for did in req_dom_ids:
                cnt = int((ds_op["domain_ids"] == did).sum().item())
                dname = DOMAIN_ID_TO_NAME[did]
                if cnt == 0:
                    raise RuntimeError(
                        f"Requested on-policy domain {dname!r} (id={did}) has 0 sequences in {op_pt}!"
                    )
                kept_counts[dname] = cnt
            keep_mask = torch.isin(ds_op["domain_ids"], torch.tensor(req_dom_ids, dtype=torch.long))
            ds_op = {
                "input_ids": ds_op["input_ids"][keep_mask],
                "top_idx": ds_op["top_idx"][keep_mask],
                "top_prob": ds_op["top_prob"][keep_mask],
                "tail_prob": ds_op["tail_prob"][keep_mask],
                "valid_mask": ds_op["valid_mask"][keep_mask],
                "domain_ids": ds_op["domain_ids"][keep_mask],
                "is_on_policy": ds_op["is_on_policy"][keep_mask],
                "top10_logits": ds_op["top10_logits"][keep_mask] if ds_op["top10_logits"] is not None else None,
            }
            print(
                f"[e20-data] Filtered on-policy targets ({op_pt.name}) by domains={list(kept_counts.keys())}: "
                f"kept={int(keep_mask.sum().item())} counts={kept_counts}",
                flush=True,
            )
        else:
            kept_counts = {
                DOMAIN_ID_TO_NAME[did]: int((ds_op["domain_ids"] == did).sum().item())
                for did in sorted(DOMAIN_ID_TO_NAME.keys())
                if int((ds_op["domain_ids"] == did).sum().item()) > 0
            }
            print(
                f"[e20-data] Loaded on-policy targets ({op_pt.name}): "
                f"n={int(ds_op['input_ids'].shape[0])} counts={kept_counts}",
                flush=True,
            )
        datasets.append(ds_op)

    lc_str = str(longcot_dir).strip() if longcot_dir else ""
    if lc_str:
        lc_pt = _resolve_longcot_pt(Path(lc_str))
        lc_raw = torch.load(lc_pt, map_location="cpu", weights_only=True)
        ds_lc = _normalize_dataset_dict(lc_raw, default_on_policy=False)
        del lc_raw
        # Strictly enforce off-policy BF16 teacher targets (`is_on_policy = False`)
        ds_lc["is_on_policy"] = torch.zeros((ds_lc["input_ids"].shape[0],), dtype=torch.bool)
        print(
            f"[e20-data] Loaded long-CoT off-policy targets ({lc_pt.name}): "
            f"n={int(ds_lc['input_ids'].shape[0])}, seq_len={int(ds_lc['input_ids'].shape[1])}",
            flush=True,
        )
        datasets.append(ds_lc)

    if len(datasets) == 1:
        return datasets[0]

    tgt_len = max(int(d["input_ids"].shape[1]) for d in datasets)
    tgt_k = min(int(d["top_idx"].shape[-1]) for d in datasets)
    has_t10 = all(d["top10_logits"] is not None for d in datasets)
    tgt_k10 = min(int(d["top10_logits"].shape[-1]) for d in datasets) if has_t10 else None
    padded = [_pad_dataset_to_len(d, tgt_len, tgt_k, target_k10=tgt_k10) for d in datasets]

    merged: Dict[str, Any] = {
        "input_ids": torch.cat([d["input_ids"] for d in padded], dim=0),
        "top_idx": torch.cat([d["top_idx"] for d in padded], dim=0),
        "top_prob": torch.cat([d["top_prob"] for d in padded], dim=0),
        "tail_prob": torch.cat([d["tail_prob"] for d in padded], dim=0),
        "valid_mask": torch.cat([d["valid_mask"] for d in padded], dim=0),
        "domain_ids": torch.cat([d["domain_ids"] for d in padded], dim=0),
        "is_on_policy": torch.cat([d["is_on_policy"] for d in padded], dim=0),
        "top10_logits": (
            torch.cat([d["top10_logits"] for d in padded], dim=0) if has_t10 else None
        ),
    }
    return merged


def _extract_harmony_exit_token_ids(gguf_path: Optional[Union[str, Path]]) -> List[int]:
    if not gguf_path:
        return []
    p = Path(gguf_path)
    if not p.is_file():
        return []
    try:
        from nagi_quant.run_apex import _read_gguf_tokenizer_tokens
        toks = _read_gguf_tokenizer_tokens(p)
    except Exception:
        return []
    if not toks:
        return []
    targets = {"<|channel|>", "<|end|>", "<|return|>"}
    return sorted(i for i, s in enumerate(toks) if s in targets)


@torch.no_grad()
def eval_val_long_2048(
    model: nn.Module,
    val_long_raw: Mapping[str, Any],
    device: torch.device,
    bs: int = 2,
    exit_token_ids: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Deterministically evaluate a long-CoT `val_long_2048.pt` bundle.

    Reports `ov_kl`, `tail_1024_2048_kl` (mean KL strictly over valid positions `t >= 1024`),
    `beta_top10`, and `exit_prob_mean` (mean probability on `<|channel|>` / `<|end|>` / `<|return|>`
    exit tokens when `exit_mask` or `exit_token_ids` are provided).
    """
    model.eval()
    t_dict = (
        val_long_raw["val"]
        if (isinstance(val_long_raw.get("val"), Mapping) and "input_ids" in val_long_raw["val"])
        else val_long_raw
    )
    ds = _normalize_dataset_dict(t_dict, default_on_policy=False)
    ids_all = ds["input_ids"]
    top_idx_all = ds["top_idx"]
    top_prob_all = ds["top_prob"]
    tail_prob_all = ds["tail_prob"]
    vm_all = ds["valid_mask"]
    top10_all = ds["top10_logits"]
    n_seqs, seq_len = ids_all.shape
    t_len = seq_len - 1

    raw_exit_mask = t_dict.get("exit_mask") if isinstance(t_dict, Mapping) else None
    if raw_exit_mask is None and isinstance(val_long_raw, Mapping):
        raw_exit_mask = val_long_raw.get("exit_mask")
    exit_mask_all: Optional[torch.Tensor] = None
    if raw_exit_mask is not None:
        em = raw_exit_mask.to(dtype=torch.bool)
        if em.shape == (n_seqs, seq_len):
            em = em[:, 1:]
        assert em.shape == (n_seqs, t_len), f"exit_mask shape {em.shape} != {(n_seqs, t_len)}"
        exit_mask_all = em

    raw_prompt_len = t_dict.get("prompt_len") if isinstance(t_dict, Mapping) else None
    if raw_prompt_len is None and isinstance(val_long_raw, Mapping):
        raw_prompt_len = val_long_raw.get("prompt_len")
    prompt_len_all: Optional[torch.Tensor] = None
    if raw_prompt_len is not None:
        pl_t = (
            raw_prompt_len.to(dtype=torch.long)
            if isinstance(raw_prompt_len, torch.Tensor)
            else torch.tensor(list(raw_prompt_len), dtype=torch.long)
        ).view(-1)
        if pl_t.numel() == n_seqs:
            prompt_len_all = pl_t

    raw_exit_ids = exit_token_ids
    if not raw_exit_ids:
        for key in ("exit_token_ids", "exit_ids"):
            cand = t_dict.get(key) if isinstance(t_dict, Mapping) else None
            if cand is None and isinstance(val_long_raw, Mapping):
                cand = val_long_raw.get(key)
            if cand is not None:
                vals = cand.tolist() if isinstance(cand, torch.Tensor) else list(cand)
                if vals:
                    raw_exit_ids = vals
                    break
    exit_ids_clean = sorted({int(t) for t in (raw_exit_ids or []) if int(t) >= 0})

    ov_fkl_chunks: List[np.ndarray] = []
    tail_kl_sum = 0.0
    tail_kl_cnt = 0
    cov_tot = 0.0
    var_tot = 0.0
    tail_cov_tot = 0.0
    tail_var_tot = 0.0
    exit_prob_sum = 0.0
    exit_prob_cnt = 0
    exit_all_valid_mass_sum = 0.0
    exit_all_valid_cnt = 0

    for pos in range(0, n_seqs, max(1, int(bs))):
        end = min(n_seqs, pos + max(1, int(bs)))
        vm_cpu = vm_all[pos:end]
        any_valid_col = vm_cpu.any(dim=0)
        if bool(any_valid_col.any().item()):
            last_t = int(torch.nonzero(any_valid_col, as_tuple=False)[-1].item()) + 1
        else:
            continue

        x = ids_all[pos:end, : last_t + 1].to(device, non_blocking=True)
        z = model(x)[:, :-1, :].float()
        vocab_size = int(z.shape[-1])
        t_idx = top_idx_all[pos:end, :last_t].to(device, dtype=torch.long, non_blocking=True)
        t_prob = top_prob_all[pos:end, :last_t].to(device, non_blocking=True).float()
        t_tail = tail_prob_all[pos:end, :last_t].to(device, non_blocking=True).float()
        vm_b = vm_cpu[:, :last_t].to(device, non_blocking=True)
        t_top10 = top10_all[pos:end, :last_t].to(device, non_blocking=True) if top10_all is not None else None
        next_tok = x[:, 1:]

        lsm = F.log_softmax(z, dim=-1)
        q_top_lp = torch.gather(lsm, dim=-1, index=t_idx)
        q_top = torch.exp(q_top_lp)

        p_all = torch.cat([t_prob.clamp_min(0.0), t_tail.clamp_min(0.0).unsqueeze(-1)], dim=-1).clamp_min(1e-12)
        p_all = p_all / p_all.sum(dim=-1, keepdim=True)
        log_p = torch.log(p_all)
        s_top_sum = q_top.sum(dim=-1).clamp(0.0, 1.0 - 1e-7)
        s_tail_lp = torch.log((1.0 - s_top_sum).clamp_min(1e-7))
        log_q_fkl = torch.cat([q_top_lp, s_tail_lp.unsqueeze(-1)], dim=-1)
        fkl_tok = (p_all * (log_p - log_q_fkl)).sum(dim=-1).clamp_min(0.0)

        valid_fkl = fkl_tok[vm_b]
        if valid_fkl.numel() > 0:
            ov_fkl_chunks.append(valid_fkl.detach().cpu().numpy())

        pos_idx = torch.arange(last_t, device=device).view(1, last_t)
        tail_mask = vm_b & (pos_idx >= 1024)
        if bool(tail_mask.any().item()):
            tail_kl_sum += float(fkl_tok[tail_mask].sum().item())
            tail_kl_cnt += int(tail_mask.sum().item())

        cov_tok, var_tok = _beta_top10_cov_var_e20(z, t_idx, t_prob, top10_logits=t_top10)
        vm_f = vm_b.float()
        cov_tot += float((cov_tok * vm_f).sum().item())
        var_tot += float((var_tok * vm_f).sum().item())
        if bool(tail_mask.any().item()):
            tm_f = tail_mask.float()
            tail_cov_tot += float((cov_tok * tm_f).sum().item())
            tail_var_tot += float((var_tok * tm_f).sum().item())

        valid_exit_ids = [t for t in exit_ids_clean if t < vocab_size]
        exit_ids_t = torch.tensor(valid_exit_ids, dtype=torch.long, device=device) if valid_exit_ids else None

        if exit_mask_all is not None:
            em_b = exit_mask_all[pos:end, :last_t].to(device, non_blocking=True) & vm_b
            if bool(em_b.any().item()):
                if exit_ids_t is not None and exit_ids_t.numel() > 0:
                    p_ex = torch.exp(lsm.index_select(-1, exit_ids_t)).sum(dim=-1)
                else:
                    p_ex = torch.exp(torch.gather(lsm, dim=-1, index=next_tok.unsqueeze(-1)).squeeze(-1))
                exit_prob_sum += float(p_ex[em_b].sum().item())
                exit_prob_cnt += int(em_b.sum().item())
        elif exit_ids_t is not None and exit_ids_t.numel() > 0:
            if prompt_len_all is not None:
                prompt_len_b = prompt_len_all[pos:end].to(device, non_blocking=True)
                gen_mask = vm_b & (pos_idx >= (prompt_len_b.unsqueeze(1) - 1))
            else:
                gen_mask = vm_b
            ex_pos = gen_mask & torch.isin(next_tok, exit_ids_t)
            if bool(ex_pos.any().item()):
                p_ex = torch.exp(torch.gather(lsm, dim=-1, index=next_tok.unsqueeze(-1)).squeeze(-1))
                exit_prob_sum += float(p_ex[ex_pos].sum().item())
                exit_prob_cnt += int(ex_pos.sum().item())
            p_ex_mass = torch.exp(lsm.index_select(-1, exit_ids_t)).sum(dim=-1)
            exit_all_valid_mass_sum += float(p_ex_mass[gen_mask].sum().item())
            exit_all_valid_cnt += int(gen_mask.sum().item())

    if ov_fkl_chunks:
        arr = np.concatenate(ov_fkl_chunks)
        ov_kl = round(float(np.mean(arr)), 6)
        p50 = round(float(np.percentile(arr, 50)), 6)
        p90 = round(float(np.percentile(arr, 90)), 6)
        p99 = round(float(np.percentile(arr, 99)), 6)
        mx = round(float(np.max(arr)), 4)
        gt1 = round(float((arr > 1.0).mean()), 6)
        n_valid_toks = int(arr.size)
    else:
        ov_kl = p50 = p90 = p99 = mx = gt1 = None
        n_valid_toks = 0

    if exit_prob_cnt > 0:
        exit_prob_mean: Optional[float] = round(exit_prob_sum / exit_prob_cnt, 6)
    elif exit_mask_all is None and exit_all_valid_cnt > 0:
        exit_prob_mean = round(exit_all_valid_mass_sum / exit_all_valid_cnt, 6)
    else:
        exit_prob_mean = None

    return {
        "n_seqs": int(n_seqs),
        "n_valid_tokens": n_valid_toks,
        "ov_kl": ov_kl,
        "p50": p50,
        "p90": p90,
        "p99": p99,
        "max": mx,
        "frac_gt1": gt1,
        "tail_1024_2048_kl": round(tail_kl_sum / tail_kl_cnt, 6) if tail_kl_cnt > 0 else None,
        "tail_1024_2048_tokens": int(tail_kl_cnt),
        "beta_top10": round(cov_tot / var_tot, 6) if var_tot > 1e-12 else None,
        "tail_1024_2048_beta_top10": round(tail_cov_tot / tail_var_tot, 6) if tail_var_tot > 1e-12 else None,
        "exit_prob_mean": exit_prob_mean,
        "exit_tokens_eval": int(exit_prob_cnt),
    }


def evaluate_gguf_on_val_sets(
    gguf_path: Union[str, Path],
    prep_dir: Union[str, Path],
    val_long_dir: Optional[Union[str, Path]] = None,
    bf16_dir: Optional[Union[str, Path]] = None,
    device: str = "cuda",
    *,
    bs_val128: int = 4,
    bs_val_long: int = 2,
    alpha_skew: float = 0.10,
    lambda_margin: float = 0.20,
    margin_cap: float = 2.0,
) -> Dict[str, Any]:
    """Load a GGUF once into `MuseGlimmerGGUFModel` (eval mode) and evaluate `val_128` + optional `val_long_2048`."""
    from nagi_quant.run_post_rco import MuseGlimmerGGUFModel
    from nagi_quant.run_sprint import _eval_val128

    gguf_p = Path(gguf_path)
    prep_p = Path(prep_dir)
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")

    vb = torch.load(prep_p / "teacher_val_128.pt", map_location="cpu", weights_only=True)
    val_t, val_slices = vb["val"], vb["slices"]
    ctrl_ids = sorted({int(t) for t in vb["ctrl_ids"] if int(t) >= 200000})

    val_long_raw: Optional[Mapping[str, Any]] = None
    if val_long_dir is not None and str(val_long_dir).strip():
        vl_pt = _resolve_val_long_pt(Path(val_long_dir))
        val_long_raw = torch.load(vl_pt, map_location="cpu", weights_only=True)

    exit_ids = _extract_harmony_exit_token_ids(gguf_p)
    if not exit_ids and bf16_dir is not None and str(bf16_dir).strip():
        bp = Path(bf16_dir)
        if bp.is_file():
            exit_ids = _extract_harmony_exit_token_ids(bp)
        elif bp.is_dir():
            for cand in sorted(bp.glob("*.gguf")):
                exit_ids = _extract_harmony_exit_token_ids(cand)
                if exit_ids:
                    break

    model = MuseGlimmerGGUFModel(gguf_p, device=dev, trainable=False)
    try:
        val_128_res = _eval_val128(
            model, val_t, val_slices, ctrl_ids, device=dev, bs=bs_val128,
            alpha_skew=alpha_skew, lambda_margin=lambda_margin, margin_cap=margin_cap,
        )
        val_long_res = (
            eval_val_long_2048(model, val_long_raw, device=dev, bs=bs_val_long, exit_token_ids=exit_ids)
            if val_long_raw is not None
            else None
        )
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        "gguf_path": str(gguf_p),
        "gguf_bytes": int(gguf_p.stat().st_size),
        "val_128": val_128_res,
        "val_long_2048": val_long_res,
    }


def cmd_e20_tail_opkl(args: argparse.Namespace) -> None:
    """E20 Stage 3 Trainer: R2A loss + QK-norm freeze + decoupled norm prox + stratified batching
    + 2 relative-gated T2b Polyak sweeps + streaming GGUF export + verify_logits + E20 hard smoke + G1..G8 gates.
    """
    from nagi_quant.post_rco_codecs import (
        apply_subscale_polyak_candidates,
        collect_subscale_polyak_candidates,
        global_polyak_threshold,
        read_gguf_index,
        read_tensor_raw,
        rollback_subscale_flips,
    )
    from nagi_quant.run_post_rco import MuseGlimmerGGUFModel, _find_bin, _verify_pytorch_vs_llamacpp
    from nagi_quant.run_sprint import (
        _build_ctrl_boundary_mask,
        _eval_4domain,
        _eval_val128,
        _patch_gguf_file_type_inplace,
        stream_export_patched_gguf,
    )

    t0 = time.time()
    tail_target = str(getattr(args, "tail_target", "jsd4") or "jsd4")
    beta_tail_fkl = float(getattr(args, "beta_tail_fkl", 0.0))
    tau0_fkl = float(getattr(args, "tau0_fkl", 0.35))
    beta_tail_jsd4 = float(getattr(args, "beta_tail_jsd4", 0.0))
    tau0_jsd4 = float(getattr(args, "tau0_jsd4", 0.25))
    if tail_target == "hybrid" and beta_tail_fkl <= 0.0 and beta_tail_jsd4 <= 0.0:
        raise ValueError(
            "tail_target='hybrid' requires beta_tail_fkl > 0 or beta_tail_jsd4 > 0 (got both <= 0.0)"
        )
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(getattr(args, "out", None) or getattr(args, "output_dir", None))
    prep_dir = Path(args.prep_dir)
    src_gguf = Path(args.src_gguf)
    cache_dir = Path(getattr(args, "cache", "") or getattr(args, "bench_cache_dir", "") or "/results/cache")
    out_dir.mkdir(parents=True, exist_ok=True)

    prep_meta = json.loads((prep_dir / "prep_v3_summary.json").read_text(encoding="utf-8"))
    u_val128_override = str(getattr(args, "unsloth_val128_json", "") or "")
    if u_val128_override and Path(u_val128_override).exists():
        u_val128 = json.loads(Path(u_val128_override).read_text(encoding="utf-8"))
    else:
        u_val128 = prep_meta["unsloth_val_128"]
    u_val64 = prep_meta.get("unsloth_val_64")
    beta_floors_dict = extract_beta_floors_from_val128(u_val128)
    beta_floors_t = _resolve_beta_floors_tensor(beta_floors_dict, device=device)

    beta_target_offset = float(getattr(args, "beta_target_offset", -1.0))
    beta_target_cap = float(getattr(args, "beta_target_cap", 0.986))
    beta_targets_dict = compute_beta_targets_by_domain(
        beta_floors_dict, offset=beta_target_offset, cap=beta_target_cap,
    )
    beta_targets_t = (
        _resolve_beta_targets_tensor(beta_targets_dict, device=device)
        if beta_targets_dict is not None
        else None
    )
    beta_upper = float(getattr(args, "beta_upper", 1.015))

    onpolicy_dir = str(getattr(args, "onpolicy_dir", "") or "")
    onpolicy_domains = str(getattr(args, "onpolicy_domains", "") or "")
    longcot_dir = str(getattr(args, "longcot_dir", "") or "")
    val_long_dir = str(getattr(args, "val_long_dir", "") or "")
    train_t = load_and_merge_e20_datasets(
        prep_dir,
        onpolicy_dir=onpolicy_dir or None,
        onpolicy_domains=onpolicy_domains or None,
        longcot_dir=longcot_dir or None,
    )
    op_mask_all = train_t["is_on_policy"]
    op_dom_all = train_t["domain_ids"][op_mask_all]
    onpolicy_kept_by_domain = {
        dom: int((op_dom_all == DOMAIN_NAME_TO_ID[dom]).sum().item())
        for dom in DOMAIN_ORDER
        if int((op_dom_all == DOMAIN_NAME_TO_ID[dom]).sum().item()) > 0
    }
    vm_train_all = train_t["valid_mask"]
    pos_grid_all = torch.arange(1, int(vm_train_all.shape[1]) + 1, dtype=torch.int32).unsqueeze(0)
    seq_last_t: List[int] = (vm_train_all.to(torch.int32) * pos_grid_all).max(dim=1).values.tolist()
    del pos_grid_all

    vb = torch.load(prep_dir / "teacher_val_128.pt", map_location="cpu", weights_only=True)
    val_t, val_slices = vb["val"], vb["slices"]
    ctrl_ids = sorted({int(t) for t in vb["ctrl_ids"] if int(t) >= 200000})
    ctrl_t = torch.tensor(ctrl_ids, dtype=torch.long, device=device)

    val_long_raw: Optional[Mapping[str, Any]] = None
    if val_long_dir.strip():
        vl_pt = _resolve_val_long_pt(Path(val_long_dir.strip()))
        val_long_raw = torch.load(vl_pt, map_location="cpu", weights_only=True)
    exit_token_ids = _extract_harmony_exit_token_ids(src_gguf)

    val64_bundle: Optional[Dict[str, Any]] = None
    val64_dir = Path(getattr(args, "val64_dir", "") or "/results/sprint_jinja_prep_v2")
    if (val64_dir / "teacher_val_jinja_64.pt").exists():
        val64_bundle = torch.load(val64_dir / "teacher_val_jinja_64.pt", map_location="cpu", weights_only=True)

    fkl_off_weight = float(getattr(args, "fkl_off_weight", 0.30))
    jsd4_off_weight = float(getattr(args, "jsd4_off_weight", 0.70))
    fkl_on_weight = float(getattr(args, "fkl_on_weight", 0.25))
    srkl_on_weight = float(getattr(args, "srkl_on_weight", 0.75))
    alpha_skew = float(getattr(args, "alpha_skew", 0.10))
    beta_tail = float(getattr(args, "beta_tail", 0.35))
    tau0 = float(getattr(args, "tau0", 0.25))
    huber_delta = float(getattr(args, "huber_delta", 1.0))
    lambda_margin = float(getattr(args, "lambda_margin", 0.20))
    margin_cap = float(getattr(args, "margin_cap", 6.0))
    lambda_beta_tgt = float(getattr(args, "lambda_beta_tgt", 6.0))
    lambda_beta_floor = float(getattr(args, "lambda_beta_floor", 16.0))
    delta_beta = float(getattr(args, "delta_beta", 0.025))
    ctrl_weight = float(getattr(args, "ctrl_weight", 2.5))
    lr_scale = float(getattr(args, "lr_scale", 1.5e-4))
    lr_norm = float(getattr(args, "lr_norm", 1.5e-5))
    wd_prox = float(getattr(args, "wd_prox", 50.0))
    max_rel_drift = float(getattr(args, "max_rel_drift", 0.02))
    grad_clip = float(getattr(args, "grad_clip", 1.0))
    total_steps = int(getattr(args, "steps", 120))
    grad_accum = int(getattr(args, "grad_accum", 8))
    micro_bs = int(getattr(args, "micro_bs", 2))
    eval_every = max(1, int(getattr(args, "eval_every", 30)))
    polyak_every = int(getattr(args, "polyak_every", 0))
    raw_polyak_sw = getattr(args, "polyak_sweep_seqs", None)
    sweep_seqs = int(raw_polyak_sw) if raw_polyak_sw is not None else int(getattr(args, "sweep_seqs", 32))
    polyak_mults_str = str(getattr(args, "polyak_mults", "1.0,0.33,0.10") or "1.0,0.33,0.10")
    polyak_mults = tuple(float(x.strip()) for x in polyak_mults_str.split(",") if x.strip())
    assert polyak_mults and all(m > 0.0 for m in polyak_mults), f"Invalid --polyak-mults: {polyak_mults_str!r}"
    skip_polyak = bool(getattr(args, "skip_polyak", False))
    work_s = getattr(args, "work_s", None)
    deadline_ts = (t0 + float(work_s) - 60.0) if (work_s is not None and float(work_s) > 120.0) else None
    post_loop_grace_s = 360.0 if val_long_raw is not None else 280.0
    polyak_reserve_s = max(180.0, 2.0 * float(sweep_seqs))
    seed = int(getattr(args, "seed", 42))
    # Match Unsloth val_128 baseline protocol (margin_cap=2.0) when evaluating val_128 against u_val128!
    eval_margin_cap = 2.0

    # Reference output_norm L2 norm (Unsloth UD-IQ2_XXS if available, else src_gguf)
    ref_norm_str = str(getattr(args, "unsloth_gguf", "") or prep_meta.get("unsloth_xxs_path", "")).strip()
    ref_norm_path = Path(ref_norm_str) if (ref_norm_str and Path(ref_norm_str).is_file()) else src_gguf
    _, ref_tidx = read_gguf_index(ref_norm_path)
    with open(ref_norm_path, "rb") as fr:
        ref_out_norm = read_tensor_raw(fr, ref_tidx["output_norm.weight"]).view(np.float32).copy()
    ref_out_norm_l2 = float(np.linalg.norm(ref_out_norm))

    # train_lattice_codes=False (KILLED T2c!)
    model = MuseGlimmerGGUFModel(
        src_gguf, device=device, trainable=True, train_lmhead_subscales=True,
        bottleneck_mode=True, train_lattice_codes=False,
    )
    model.gradient_checkpointing = True

    scale_params, norm_params, iq_sub_mods, part_meta = partition_e20_params(model)
    init_norms = [p.detach().clone() for p in norm_params]
    init_out_norm_l2 = float(model.gguf_norm_map["output_norm.weight"].detach().float().norm().item())
    out_norm_ratio = init_out_norm_l2 / max(ref_out_norm_l2, 1e-12)
    has_train_top10 = train_t["top10_logits"] is not None
    n_train = int(train_t["input_ids"].shape[0])
    n_onpolicy = int(train_t["is_on_policy"].sum().item())
    print(
        f"[e20-tail-opkl] Model={src_gguf.name} seqs={n_train} (onpolicy={n_onpolicy} {onpolicy_kept_by_domain}, "
        f"seq_len={train_t['input_ids'].shape[1]}) | "
        f"scales={part_meta['n_scale_params']} trainable_norms={part_meta['n_trainable_norms']} "
        f"frozen_qk_norms={part_meta['n_frozen_qk_norms']} frozen_out_norm={part_meta['n_frozen_output_norms']} "
        f"polyak_iq_sub={part_meta['n_polyak_iq_sub']} out_norm_ratio={out_norm_ratio:.6f} "
        f"tail={tail_target} beta_upper={beta_upper} beta_floors={beta_floors_dict} "
        f"beta_targets={beta_targets_dict}",
        flush=True,
    )

    def _fmt(v: Any, spec: str = ".6f") -> str:
        return format(float(v), spec) if v is not None else "N/A"

    init_val128 = _eval_val128(
        model, val_t, val_slices, ctrl_ids, device=device, bs=4,
        alpha_skew=alpha_skew, lambda_margin=lambda_margin, margin_cap=eval_margin_cap,
    )
    init_val_long: Optional[Dict[str, Any]] = None
    if val_long_raw is not None:
        init_val_long = eval_val_long_2048(
            model, val_long_raw, device=device, bs=2, exit_token_ids=exit_token_ids,
        )
        print(f"[e20-tail-opkl] INIT val_long_2048: {init_val_long}", flush=True)
    _, init_gates = check_e20_kill_gates(
        init_val128, u_val128, verify_res=None, smoke_res=None,
        gguf_bytes=src_gguf.stat().st_size, output_norm_ratio=out_norm_ratio,
        beta_floors=beta_floors_dict, beta_upper=beta_upper,
    )
    init_g1_g7 = sum(1 for k in ("G1", "G2", "G3", "G4", "G5", "G6", "G7") if init_gates["gates"][k]["passed"])
    print(
        f"[e20-tail-opkl] INIT val_128: comp={_fmt(init_val128['composite'])} fw_kl={_fmt(init_val128['fw_kl'])} "
        f"fw_p99={_fmt(init_val128['fw_p99'], '.5f')} stem_kl={_fmt(init_val128['stem_kl'])} "
        f"ctrl={_fmt(init_val128['ctrl_clean_kl'])} beta_fw={_fmt(init_val128['beta_top10_fw'], '.5f')} "
        f"G1-G7={init_g1_g7}/7 failed={init_gates['failed_gates']}",
        flush=True,
    )

    opt = torch.optim.AdamW(
        [
            {"params": scale_params, "lr": lr_scale, "weight_decay": 0.0},
            {"params": norm_params, "lr": lr_norm, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.98),
        eps=1e-6,
    )

    seqs_per_step = grad_accum * micro_bs
    epoch_idx = 0
    order = build_stratified_batch_order(
        train_t["domain_ids"].tolist(),
        train_t["is_on_policy"].to(dtype=torch.int64).tolist(),
        macro_bs=seqs_per_step,
        seed=seed,
    )
    cursor = 0

    def _next_batch(k: int) -> List[int]:
        nonlocal cursor, order, epoch_idx
        out_i: List[int] = []
        while len(out_i) < k:
            if cursor >= len(order):
                epoch_idx += 1
                order = build_stratified_batch_order(
                    train_t["domain_ids"].tolist(),
                    train_t["is_on_policy"].to(dtype=torch.int64).tolist(),
                    macro_bs=seqs_per_step,
                    seed=seed + 1009 * epoch_idx,
                )
                cursor = 0
            take = min(k - len(out_i), len(order) - cursor)
            out_i.extend(order[cursor : cursor + take])
            cursor += take
        return out_i

    def _forward_e20_batch(bi: List[int]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        vm_cpu = train_t["valid_mask"][bi]
        # Trim all-pad right tail for variable-length sequences without affecting valid tokens
        any_valid_col = vm_cpu.any(dim=0)
        if bool(any_valid_col.any().item()):
            last_t = int(torch.nonzero(any_valid_col, as_tuple=False)[-1].item()) + 1
        else:
            last_t = int(vm_cpu.shape[1])
        x = train_t["input_ids"][bi, : last_t + 1].to(device)
        logits = model(x)[:, :-1, :]
        t_idx_b = train_t["top_idx"][bi, :last_t].to(device, dtype=torch.long)
        t_prob_b = train_t["top_prob"][bi, :last_t].to(device)
        t_tail_b = train_t["tail_prob"][bi, :last_t].to(device)
        vm_b = vm_cpu[:, :last_t].to(device)
        dom_b = train_t["domain_ids"][bi].to(device)
        on_b = train_t["is_on_policy"][bi].to(device)
        t10_b = train_t["top10_logits"][bi, :last_t].to(device) if has_train_top10 else None
        _, cm = _build_ctrl_boundary_mask(x[:, 1:], t_idx_b, ctrl_t)
        return e20_loss_and_metrics(
            logits,
            t_idx_b,
            t_prob_b,
            t_tail_b,
            ctrl_mask=cm,
            valid_mask=vm_b,
            is_on_policy=on_b,
            domain_ids=dom_b,
            input_ids=x,
            top10_logits=t10_b,
            beta_floors_by_domain=beta_floors_t,
            beta_targets_by_domain=beta_targets_t,
            fkl_off_weight=fkl_off_weight,
            jsd4_off_weight=jsd4_off_weight,
            fkl_on_weight=fkl_on_weight,
            srkl_on_weight=srkl_on_weight,
            alpha_skew=alpha_skew,
            beta_tail=beta_tail,
            tau0=tau0,
            tail_target=tail_target,
            beta_tail_fkl=beta_tail_fkl,
            tau0_fkl=tau0_fkl,
            beta_tail_jsd4=beta_tail_jsd4,
            tau0_jsd4=tau0_jsd4,
            huber_delta=huber_delta,
            lambda_margin=lambda_margin,
            margin_cap=margin_cap,
            lambda_beta_tgt=lambda_beta_tgt,
            lambda_beta_floor=lambda_beta_floor,
            delta_beta=delta_beta,
            ctrl_weight=ctrl_weight,
        )

    def _snap() -> Dict[str, torch.Tensor]:
        return {k: p.detach().cpu().clone() for k, p in model.named_parameters()}

    def _restore(sn: Dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            for k, p in model.named_parameters():
                if k in sn:
                    p.copy_(sn[k].to(device))

    def _rank_key(vm: Dict[str, Any], g_res: Dict[str, Any]) -> Tuple[int, int, float]:
        g1_g7_pass = sum(1 for k in ("G1", "G2", "G3", "G4", "G5", "G6", "G7") if g_res["gates"][k]["passed"])
        fw_safe = int(
            vm["fw_kl"] is not None
            and vm["fw_p99"] is not None
            and vm["fw_kl"] <= u_val128["fw_kl"]
            and vm["fw_p99"] <= u_val128["fw_p99"]
        )
        comp_v = float(vm["composite"]) if vm["composite"] is not None else 1e9
        return (g1_g7_pass, fw_safe, -comp_v)

    val32_idxs: List[int] = []
    for _dom, _q in (
        ("fineweb", 12),
        ("college_stem", 8),
        ("harmony_math", 4),
        ("harmony_code", 4),
        ("harmony_sci_chat", 4),
    ):
        _b = val_slices.get(_dom)
        if not _b or len(_b) < 2:
            continue
        _a0, _b0 = int(_b[0]), int(_b[1])
        _nav = max(0, _b0 - _a0)
        if _nav == 0:
            continue
        _take = min(_q, _nav)
        val32_idxs.extend(_a0 + int(i * _nav // _take) for i in range(_take))
    val32_idxs = sorted(set(val32_idxs))

    def _polyak_val128_sweep(
        cur_step: int,
        vb_d: Optional[Dict[str, Any]] = None,
        deadline_ts: Optional[float] = None,
    ) -> Tuple[int, Optional[Dict[str, Any]]]:
        if not iq_sub_mods:
            return 0, vb_d
        t_sw = time.time()
        opt.zero_grad(set_to_none=True)
        g_acc: Dict[str, torch.Tensor] = {}
        handles = []
        for nm, mod in iq_sub_mods:
            mod.ls.requires_grad_(True)
            buf = torch.zeros_like(mod.ls, dtype=torch.float32)
            g_acc[nm] = buf

            def _mk(b_t: torch.Tensor):
                def _hk(param: torch.Tensor) -> None:
                    if param.grad is not None:
                        b_t.add_(param.grad.to(torch.float32))
                        param.grad = None
                return _hk

            handles.append(mod.ls.register_post_accumulate_grad_hook(_mk(buf)))

        sw_idxs = sort_macro_batch_by_length(_next_batch(sweep_seqs), seq_last_t)
        n_chunks = max(1, (len(sw_idxs) + micro_bs - 1) // micro_bs)
        loss_sw = 0.0
        for si in range(0, len(sw_idxs), micro_bs):
            bi = sw_idxs[si : si + micro_bs]
            tot, m_sw = _forward_e20_batch(bi)
            (tot / n_chunks).backward()
            loss_sw += float(tot.item()) / n_chunks
            del tot, m_sw

        for h in handles:
            h.remove()
        opt.zero_grad(set_to_none=True)
        for _, mod in iq_sub_mods:
            mod.ls.grad = None
            mod.ls.requires_grad_(False)

        cands: Dict[str, Dict[str, torch.Tensor]] = {}
        for nm, mod in iq_sub_mods:
            c = collect_subscale_polyak_candidates(mod, g_acc.pop(nm), max_frac=0.015)
            if c is not None:
                cands[nm] = c
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if vb_d is None:
            vb_d = _eval_val128(
                model, val_t, val_slices, ctrl_ids, device=device, bs=4,
                alpha_skew=alpha_skew, lambda_margin=lambda_margin, margin_cap=eval_margin_cap,
            )
        vb_32 = _eval_val128(
            model, val_t, val_slices, ctrl_ids, device=device, indices=val32_idxs, bs=4,
            alpha_skew=alpha_skew, lambda_margin=lambda_margin, margin_cap=eval_margin_cap,
        )
        model.train()

        stop_before_ts = (deadline_ts - post_loop_grace_s) if deadline_ts is not None else None
        best_trial: Optional[Tuple[float, float, float, int]] = None
        for mult in polyak_mults:
            if stop_before_ts is not None and time.time() >= stop_before_ts:
                print(
                    f"[e20-polyak] step={cur_step} DEADLINE BREAK before mult={mult} "
                    f"(rem_to_deadline={deadline_ts - time.time():.1f}s <= grace={post_loop_grace_s:.1f}s)",
                    flush=True,
                )
                break
            alpha_try = 0.25 * mult
            thr, _, _ = global_polyak_threshold(cands, loss_budget=alpha_try * loss_sw)
            if thr is None:
                continue
            rbs, fl_try = [], 0
            for nm, c in cands.items():
                mod = model.gguf_linear_map[nm]
                nf, rb = apply_subscale_polyak_candidates(mod, c, thr)
                fl_try += nf
                if rb is not None:
                    rbs.append((mod, rb))
            if fl_try == 0:
                continue
            va_32 = _eval_val128(
                model, val_t, val_slices, ctrl_ids, device=device, indices=val32_idxs, bs=4,
                alpha_skew=alpha_skew, lambda_margin=lambda_margin, margin_cap=eval_margin_cap,
            )
            for mod, rb in rbs:
                rollback_subscale_flips(mod, rb)
            model.train()
            if (
                va_32["composite"] is not None
                and vb_32["composite"] is not None
                and va_32["composite"] < vb_32["composite"]
            ):
                if best_trial is None or va_32["composite"] < best_trial[0]:
                    best_trial = (float(va_32["composite"]), alpha_try, float(thr), fl_try)
            print(
                f"[e20-polyak] step={cur_step} screen32 alpha={alpha_try:.3f} flips={fl_try} "
                f"comp32={_fmt(va_32['composite'])} (base={_fmt(vb_32['composite'])})",
                flush=True,
            )

        if best_trial is None:
            print(f"[e20-polyak] step={cur_step} REJECTED all trials on val32 ({time.time()-t_sw:.1f}s)", flush=True)
            return 0, vb_d

        _, alpha_best, thr_best, _ = best_trial
        rbs_best, fl_best = [], 0
        for nm, c in cands.items():
            mod = model.gguf_linear_map[nm]
            nf, rb = apply_subscale_polyak_candidates(mod, c, thr_best)
            fl_best += nf
            if rb is not None:
                rbs_best.append((mod, rb))

        va_d = _eval_val128(
            model, val_t, val_slices, ctrl_ids, device=device, bs=4,
            alpha_skew=alpha_skew, lambda_margin=lambda_margin, margin_cap=eval_margin_cap,
        )
        model.train()
        strict_ok, reason = polyak_accepts_e20(
            va_d, vb_d, u_val128, beta_max=beta_upper, beta_floors=beta_floors_dict,
        )
        if strict_ok:
            print(
                f"[e20-polyak] step={cur_step} ACCEPTED flips={fl_best} alpha={alpha_best:.3f} "
                f"comp {_fmt(vb_d['composite'])}->{_fmt(va_d['composite'])} "
                f"fw_kl {_fmt(vb_d['fw_kl'])}->{_fmt(va_d['fw_kl'])} "
                f"beta_fw={_fmt(va_d['beta_top10_fw'], '.5f')} ({time.time()-t_sw:.1f}s)",
                flush=True,
            )
            return fl_best, va_d

        for mod, rb in rbs_best:
            rollback_subscale_flips(mod, rb)
        print(
            f"[e20-polyak] step={cur_step} REJECTED ({reason}) alpha={alpha_best:.3f} flips={fl_best} "
            f"comp={_fmt(va_d['composite'])} fw_kl={_fmt(va_d['fw_kl'])} ({time.time()-t_sw:.1f}s)",
            flush=True,
        )
        return 0, vb_d

    best_key = _rank_key(init_val128, init_gates)
    best_step = 0
    best_sub_flips = 0
    best_val128: Dict[str, Any] = init_val128
    best_snap: Optional[Dict[str, torch.Tensor]] = _snap()

    def _maybe_update_best(cur_step: int, vm: Dict[str, Any], g_cur: Dict[str, Any], cur_flips: int) -> bool:
        nonlocal best_key, best_step, best_sub_flips, best_val128, best_snap
        rk = _rank_key(vm, g_cur)
        if (
            rk > best_key
            and vm["fw_kl"] is not None
            and vm["fw_kl"] <= max(float(init_val128["fw_kl"]), float(u_val128["fw_kl"])) + 0.001
        ):
            best_key = rk
            best_step = cur_step
            best_sub_flips = cur_flips
            best_val128 = vm
            best_snap = None
            gc.collect()
            best_snap = _snap()
            return True
        return False

    history: List[Dict[str, Any]] = [{"step": 0, "val128": init_val128, "gates_passed": init_g1_g7}]
    total_sub_flips = 0
    sweep_steps = compute_polyak_sweep_steps(total_steps, polyak_every=polyak_every, skip_polyak=skip_polyak)
    warmup_steps = min(8, max(1, total_steps // 12))
    stopped_early_deadline = False
    completed_steps = 0

    model.train()
    for step in range(1, total_steps + 1):
        if deadline_ts is not None and time.time() >= deadline_ts - post_loop_grace_s:
            stopped_early_deadline = True
            print(
                f"[e20-tail-opkl] DEADLINE GRACE TRIGGERED before step {step}/{total_steps} "
                f"(elapsed={time.time() - t0:.1f}s, rem_to_deadline={deadline_ts - time.time():.1f}s, "
                f"grace={post_loop_grace_s:.0f}s); "
                f"breaking cleanly to restore best_snap (step={best_step}), export GGUF + verify_logits, and write summary.",
                flush=True,
            )
            break

        if step <= warmup_steps:
            lr_mult = step / float(warmup_steps)
        else:
            prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            lr_mult = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))
        cur_lr_scale = lr_scale * lr_mult
        cur_lr_norm = lr_norm * lr_mult
        opt.param_groups[0]["lr"] = cur_lr_scale
        opt.param_groups[1]["lr"] = cur_lr_norm
        opt.zero_grad(set_to_none=True)

        step_idxs = sort_macro_batch_by_length(_next_batch(seqs_per_step), seq_last_t)
        n_mb = max(1, (len(step_idxs) + micro_bs - 1) // micro_bs)
        fkl_acc = jsd4_acc = srkl_acc = marg_acc = beta_acc = p99_acc = gt1_acc = copy_acc = 0.0
        for mb_s in range(0, len(step_idxs), micro_bs):
            bi = step_idxs[mb_s : mb_s + micro_bs]
            tot, m = _forward_e20_batch(bi)
            (tot / n_mb).backward()
            fkl_acc += float(m["fkl"].item()) / n_mb
            jsd4_acc += float(m["jsd4"].item()) / n_mb
            srkl_acc += float(m["srkl"].item()) / n_mb
            marg_acc += float(m["margin"].item()) / n_mb
            beta_acc += float(m["beta_top10"].item()) / n_mb
            p99_acc += float(m["p99_fkl"].item()) / n_mb
            gt1_acc += float(m["frac_gt1"].item()) / n_mb
            copy_acc += float(m["copy_masked_frac"].item()) / n_mb
            del tot, m

        # Step-1 Non-Zero Gradient Gate + Frozen QK/Output-Norm Zero-Grad Assertion
        if step == 1:
            assert model.gguf_norm_map["output_norm.weight"].grad is None, "Frozen output_norm received grad!"
            for qk_nm in part_meta["frozen_qk_norm_names"]:
                assert model.gguf_norm_map[qk_nm].grad is None, f"Frozen QK norm {qk_nm} received grad!"
            head = model.gguf_linear_map["output.weight"]
            assert head.d_mult.grad is None, "Frozen output.weight received grad!"
            assert getattr(head, "dmin_mult", None) is None or head.dmin_mult.grad is None, "Frozen output.weight.dmin_mult received grad!"
            assert getattr(head, "sc", None) is None or head.sc.grad is None, "Frozen output.weight.sc received grad!"
            assert getattr(head, "ls", None) is None or head.ls.grad is None, "Frozen output.weight.ls received grad!"
            del head
            g_first = model.gguf_linear_map["blk.0.ffn_down.weight"].d_mult.grad
            g_last = model.gguf_linear_map[f"blk.{model.n_layer - 1}.ffn_down.weight"].d_mult.grad
            g_n0 = model.gguf_norm_map["blk.0.attn_norm.weight"].grad
            g_nl = model.gguf_norm_map[f"blk.{model.n_layer - 1}.post_ffw_norm.weight"].grad
            for label, g_t in (
                ("blk.0.ffn_down.d_mult", g_first),
                (f"blk.{model.n_layer - 1}.ffn_down.d_mult", g_last),
                ("blk.0.attn_norm", g_n0),
                (f"blk.{model.n_layer - 1}.post_ffw_norm", g_nl),
            ):
                assert g_t is not None and torch.isfinite(g_t).all() and float(g_t.abs().sum()) > 0.0, (
                    f"Step-1 gradient gate failed on {label}!"
                )
            print(
                f"[e20-tail-opkl] Step-1 Grad Gate PASS: blk.0={float(g_first.abs().sum()):.4f} "
                f"blk.{model.n_layer - 1}={float(g_last.abs().sum()):.4f} "
                f"norm0={float(g_n0.abs().sum()):.4f} normL={float(g_nl.abs().sum()):.4f} | "
                f"frozen {part_meta['n_frozen_qk_norms']} QK norms + output_norm + output.weight grad=None",
                flush=True,
            )
            del g_first, g_last, g_n0, g_nl, g_t

        torch.nn.utils.clip_grad_norm_(scale_params + norm_params, max_norm=grad_clip)
        opt.step()
        with torch.no_grad():
            for nm, mod in model.gguf_linear_map.items():
                if nm == "output.weight":
                    continue
                mod.d_mult.clamp_(0.5, 2.0)
                if hasattr(mod, "dmin_mult"):
                    mod.dmin_mult.clamp_(0.5, 2.0)
            mod = None
        apply_decoupled_norm_prox_and_clamp(
            norm_params, init_norms, lr_norm=cur_lr_norm, wd_prox=wd_prox, max_rel_drift=max_rel_drift,
        )
        completed_steps = step

        if step % eval_every == 0 or step == total_steps or step in sweep_steps:
            vb_d = _eval_val128(
                model, val_t, val_slices, ctrl_ids, device=device, bs=4,
                alpha_skew=alpha_skew, lambda_margin=lambda_margin, margin_cap=eval_margin_cap,
            )
            model.train()
            _, g_pre = check_e20_kill_gates(
                vb_d, u_val128, verify_res=None, smoke_res=None,
                gguf_bytes=src_gguf.stat().st_size, output_norm_ratio=out_norm_ratio,
                beta_floors=beta_floors_dict, beta_upper=beta_upper,
            )
            g1_g7_pre = sum(1 for k in ("G1", "G2", "G3", "G4", "G5", "G6", "G7") if g_pre["gates"][k]["passed"])
            # Update best_snap from clean pre-sweep AdamW state BEFORE any Polyak sweep
            _maybe_update_best(step, vb_d, g_pre, total_sub_flips)
            if (
                vb_d["overall"]["kl"] is None
                or vb_d["overall"]["kl"] > max(1.5 * float(init_val128["overall"]["kl"]), float(init_val128["overall"]["kl"]) + 0.03)
            ):
                raise RuntimeError(f"Fail-fast divergence at step {step}: {vb_d['overall']}")

            vm = vb_d
            g_cur = g_pre
            g1_g7_cur = g1_g7_pre
            if step in sweep_steps:
                if deadline_ts is not None and time.time() >= deadline_ts - (post_loop_grace_s + polyak_reserve_s):
                    print(
                        f"[e20-polyak] step={step} SKIPPED (deadline guard: rem_to_deadline={deadline_ts - time.time():.1f}s "
                        f"< reserve={post_loop_grace_s + polyak_reserve_s:.1f}s)",
                        flush=True,
                    )
                else:
                    vb_for_polyak = vb_d
                    flips_base = total_sub_flips
                    # Before running the final Polyak sweep, ALWAYS restore best_snap if best_step != step (respects 7/7-gate _rank_key)
                    if step == total_steps and best_snap is not None and best_step != step:
                        print(
                            f"[e20-tail-opkl] Restoring best_snap (step={best_step}, comp={_fmt(best_val128['composite'])}; "
                            f"step={step} comp={_fmt(vb_d['composite'])}) BEFORE final Polyak sweep",
                            flush=True,
                        )
                        _restore(best_snap)
                        vb_for_polyak = best_val128
                        flips_base = best_sub_flips
                    nfl, va_d = _polyak_val128_sweep(step, vb_d=vb_for_polyak, deadline_ts=deadline_ts)
                    if nfl > 0 and va_d is not None:
                        total_sub_flips = flips_base + nfl
                        vm = va_d
                        _, g_cur = check_e20_kill_gates(
                            vm, u_val128, verify_res=None, smoke_res=None,
                            gguf_bytes=src_gguf.stat().st_size, output_norm_ratio=out_norm_ratio,
                            beta_floors=beta_floors_dict, beta_upper=beta_upper,
                        )
                        g1_g7_cur = sum(1 for k in ("G1", "G2", "G3", "G4", "G5", "G6", "G7") if g_cur["gates"][k]["passed"])
                        _maybe_update_best(step, vm, g_cur, total_sub_flips)

            history.append({
                "step": step,
                "train_fkl": round(fkl_acc, 6),
                "train_jsd4": round(jsd4_acc, 6),
                "train_srkl": round(srkl_acc, 6),
                "train_margin": round(marg_acc, 6),
                "train_beta_top10": round(beta_acc, 5),
                "train_p99": round(p99_acc, 5),
                "train_frac_gt1": round(gt1_acc, 5),
                "train_copy_masked_frac": round(copy_acc, 5),
                "cum_sub_flips": total_sub_flips,
                "best_sub_flips": best_sub_flips,
                "gates_passed": g1_g7_cur,
                "failed_gates": g_cur["failed_gates"],
                "val128": vm,
            })
            print(
                f"[e20-tail-opkl] step={step}/{total_steps} tr_fkl={fkl_acc:.5f} tr_beta={beta_acc:.4f} "
                f"copy_mask={copy_acc:.4f} | val128 comp={_fmt(vm['composite'])} fw={_fmt(vm['fw_kl'])} "
                f"p99={_fmt(vm['fw_p99'], '.5f')} stem={_fmt(vm['stem_kl'])} ctrl={_fmt(vm['ctrl_clean_kl'])} "
                f"beta_fw={_fmt(vm['beta_top10_fw'], '.5f')} G1-G7={g1_g7_cur}/7 failed={g_cur['failed_gates']}",
                flush=True,
            )

    assert best_snap is not None
    _restore(best_snap)
    if stopped_early_deadline and best_val128 is not None:
        final_val128 = best_val128
        print(
            f"[e20-tail-opkl] Reusing best_val128 (step={best_step}) for final_val128 after deadline stop.",
            flush=True,
        )
    else:
        final_val128 = _eval_val128(
            model, val_t, val_slices, ctrl_ids, device=device, bs=4,
            alpha_skew=alpha_skew, lambda_margin=lambda_margin, margin_cap=eval_margin_cap,
        )
    final_val_long: Optional[Dict[str, Any]] = None
    if val_long_raw is not None:
        final_val_long = eval_val_long_2048(
            model, val_long_raw, device=device, bs=2, exit_token_ids=exit_token_ids,
        )
        print(f"[e20-tail-opkl] FINAL val_long_2048: {final_val_long}", flush=True)
    final_val64: Optional[Dict[str, Any]] = None
    if val64_bundle is not None:
        final_val64 = _eval_4domain(
            model, val64_bundle["val"], val64_bundle["slices"], val64_bundle["ctrl_ids"], device=device, bs=4,
            lambda_margin=lambda_margin, margin_cap=eval_margin_cap,
        )

    # Free ALL training state BEFORE streaming GGUF export (<0.6 GiB RAM)
    del best_snap, train_t, val_t, vb, val64_bundle, opt, scale_params, norm_params, init_norms, ctrl_t, beta_floors_t
    del val_long_raw, beta_targets_t, op_mask_all, op_dom_all, vm_train_all, seq_last_t
    del _snap, _restore, _polyak_val128_sweep, _forward_e20_batch, _next_batch, _rank_key, _maybe_update_best
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    out_gguf_arg = str(getattr(args, "out_gguf", "") or "").strip()
    if out_gguf_arg:
        dst_gguf = Path(out_gguf_arg)
        dst_gguf.parent.mkdir(parents=True, exist_ok=True)
    else:
        dst_gguf = out_dir / (getattr(args, "dst_name", "") or "Muse-Glimmer-1.5-30B-Nagi-E20-IQ2_XXS.gguf")
    p_stats = stream_export_patched_gguf(model, src_gguf, dst_gguf)
    old_ft = _patch_gguf_file_type_inplace(dst_gguf, file_type=19)
    p_stats["file_type_patched"] = {"old": old_ft, "new": 19}

    dst_bytes = int(dst_gguf.stat().st_size)
    assert dst_bytes < MAX_GGUF_BYTES, f"Exported E20 GGUF must be strictly < 10.0000 GiB: {dst_bytes} >= {MAX_GGUF_BYTES}"

    _, dst_tidx = read_gguf_index(dst_gguf)
    with open(dst_gguf, "rb") as fd:
        dst_out_norm = read_tensor_raw(fd, dst_tidx["output_norm.weight"]).view(np.float32).copy()
    final_out_norm_ratio = float(np.linalg.norm(dst_out_norm)) / max(ref_out_norm_l2, 1e-12)

    # Free PyTorch GPU VRAM completely before verify_logits + E20 hard smoke
    del model, iq_sub_mods
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        alloc_mb = torch.cuda.memory_allocated(device) / (1024**2)
        print(f"[e20-tail-opkl] Post-export GPU memory_allocated={alloc_mb:.2f} MB", flush=True)
        assert alloc_mb < 100.0, f"GPU VRAM leak before verify_logits: {alloc_mb:.2f} MB >= 100 MB"

    verify_skipped = bool(getattr(args, "skip_verify", False))
    if verify_skipped:
        verify_res: Dict[str, Any] = {"skipped": True, "top1_matches": None, "total": None, "max_lp_diff": None}
    else:
        verify_res = _verify_pytorch_vs_llamacpp(dst_gguf, device=device, port=18956)
        if "top1_matches" not in verify_res and "matches" in verify_res:
            verify_res["top1_matches"] = verify_res["matches"]

    summary_path = out_dir / "e20_tail_opkl_summary.json"

    def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_path, path)

    def _build_summary(
        smoke_obj: Dict[str, Any],
        gates_ok_flag: bool,
        kill_gates_obj: Dict[str, Any],
        smoke_status: str,
    ) -> Dict[str, Any]:
        return {
            "stage": "e20_tail_opkl",
            "smoke_status": smoke_status,
            "src_gguf": str(src_gguf),
            "dst_gguf": str(dst_gguf),
            "dst_bytes": dst_bytes,
            "dst_gib": round(dst_bytes / (1024**3), 5),
            "best_step": best_step,
            "completed_steps": completed_steps,
            "stopped_early_deadline": stopped_early_deadline,
            "best_sub_flips": best_sub_flips,
            "total_sub_flips": total_sub_flips,
            "output_norm_ratio": round(final_out_norm_ratio, 6),
            "onpolicy_dir": onpolicy_dir,
            "onpolicy_domains": onpolicy_domains,
            "onpolicy_kept_by_domain": onpolicy_kept_by_domain,
            "longcot_dir": longcot_dir,
            "val_long_dir": val_long_dir,
            "n_train_seqs": n_train,
            "n_onpolicy_seqs": n_onpolicy,
            "param_partition": {
                k: v for k, v in part_meta.items() if not k.endswith("_names")
            },
            "beta_floors": beta_floors_dict,
            "beta_targets_by_domain": (
                {d: round(v, 6) for d, v in beta_targets_dict.items()} if beta_targets_dict is not None else None
            ),
            "hyperparams": {
                "steps": total_steps, "eval_every": eval_every, "grad_accum": grad_accum, "micro_bs": micro_bs,
                "lr_scale": lr_scale, "lr_norm": lr_norm, "wd_prox": wd_prox,
                "max_rel_drift": max_rel_drift, "grad_clip": grad_clip,
                "fkl_off_weight": fkl_off_weight, "jsd4_off_weight": jsd4_off_weight,
                "fkl_on_weight": fkl_on_weight, "srkl_on_weight": srkl_on_weight,
                "alpha_skew": alpha_skew, "beta_tail": beta_tail, "tau0": tau0,
                "tail_target": tail_target, "beta_tail_fkl": beta_tail_fkl, "tau0_fkl": tau0_fkl,
                "beta_tail_jsd4": beta_tail_jsd4, "tau0_jsd4": tau0_jsd4,
                "huber_delta": huber_delta, "lambda_margin": lambda_margin, "margin_cap": margin_cap,
                "lambda_beta_tgt": lambda_beta_tgt, "lambda_beta_floor": lambda_beta_floor,
                "beta_target_offset": beta_target_offset, "beta_target_cap": beta_target_cap,
                "beta_upper": beta_upper,
                "delta_beta": delta_beta, "ctrl_weight": ctrl_weight,
                "polyak_every": polyak_every, "polyak_sweep_seqs": sweep_seqs,
                "polyak_mults": list(polyak_mults), "seed": seed,
            },
            "init_val128": init_val128,
            "final_val128": final_val128,
            "unsloth_val128": u_val128,
            "init_val_long_2048": init_val_long,
            "final_val_long_2048": final_val_long,
            "final_val64": final_val64,
            "unsloth_val64": u_val64,
            "patch_stats": p_stats,
            "verify_logits": verify_res,
            "smoke": smoke_obj,
            "kill_gates_passed": bool(gates_ok_flag),
            "kill_gates": kill_gates_obj,
            "history": history,
            "wall_s": round(time.time() - t0, 2),
        }

    smoke_skipped = bool(getattr(args, "skip_smoke", False))
    if smoke_skipped:
        smoke_res: Dict[str, Any] = {"skipped": True, "total_loops": None, "total_truncs": None, "pass": False}
        smoke_status = "skipped"
    elif deadline_ts is not None and time.time() >= deadline_ts - 180.0:
        smoke_res = {
            "skipped": True,
            "reason": "deadline",
            "total_loops": None,
            "total_truncs": None,
            "pass": False,
        }
        smoke_status = "skipped_deadline"
        print(
            f"[e20-tail-opkl] SKIPPING E20 HARD SMOKE (deadline guard: rem_to_deadline={deadline_ts - time.time():.1f}s <= 180.0s)",
            flush=True,
        )
    else:
        pre_smoke_res: Dict[str, Any] = {
            "skipped": False, "status": "running", "total_loops": None, "total_truncs": None, "pass": False,
        }
        pre_gates_pass, pre_kill_gates = check_e20_kill_gates(
            val_metrics=final_val128,
            unsloth_val=u_val128,
            verify_res=verify_res,
            smoke_res=pre_smoke_res,
            gguf_bytes=dst_bytes,
            output_norm_ratio=final_out_norm_ratio,
            beta_floors=beta_floors_dict,
            beta_upper=beta_upper,
        )
        _write_json_atomic(
            summary_path,
            _build_summary(pre_smoke_res, pre_gates_pass, pre_kill_gates, smoke_status="running"),
        )
        print(
            f"[e20-tail-opkl] Pre-smoke summary saved ({summary_path.name}); launching E20 HARD SMOKE (132-gen)...",
            flush=True,
        )

        from nagi_quant import e20_pipeline

        smoke_fn = e20_pipeline.run_e20_hard_smoke
        sig = inspect.signature(smoke_fn)
        kw: Dict[str, Any] = {}
        llama_srv_arg = str(getattr(args, "llama_server_bin", "") or "").strip()
        if "llama_server_bin" in sig.parameters:
            kw["llama_server_bin"] = llama_srv_arg if llama_srv_arg else str(_find_bin("llama-server"))
        if "out_dir" in sig.parameters:
            kw["out_dir"] = str(out_dir / "hard_smoke")
        if "bench_cache_dir" in sig.parameters:
            kw["bench_cache_dir"] = str(cache_dir)
        elif "cache_dir" in sig.parameters:
            kw["cache_dir"] = cache_dir
        if "seed" in sig.parameters:
            kw["seed"] = seed
        if "deadline_ts" in sig.parameters:
            kw["deadline_ts"] = deadline_ts
        if "port" in sig.parameters:
            kw["port"] = 18957
        if "parallel" in sig.parameters:
            kw["parallel"] = int(getattr(args, "smoke_parallel", 64))
        smoke_res = smoke_fn(str(dst_gguf), **kw)
        smoke_status = "passed" if smoke_res.get("pass") is True else "failed"
        print(f"[e20-tail-opkl] E20 HARD SMOKE (132-gen): {smoke_res}", flush=True)

    gates_pass, kill_gates = check_e20_kill_gates(
        val_metrics=final_val128,
        unsloth_val=u_val128,
        verify_res=verify_res,
        smoke_res=smoke_res,
        gguf_bytes=dst_bytes,
        output_norm_ratio=final_out_norm_ratio,
        beta_floors=beta_floors_dict,
        beta_upper=beta_upper,
    )
    summary = _build_summary(smoke_res, gates_pass, kill_gates, smoke_status=smoke_status)
    _write_json_atomic(summary_path, summary)
    print(
        f"[e20-tail-opkl] COMPLETE in {summary['wall_s']}s | best_step={best_step} "
        f"(best_sub_flips={best_sub_flips}, total_sub_flips={total_sub_flips}) | "
        f"bytes={dst_bytes} ({summary['dst_gib']} GiB) | "
        f"KILL_GATE_PASS={gates_pass} ({kill_gates['n_passed']}/8 failed={kill_gates['failed_gates']})",
        flush=True,
    )


def register_e20_tail_opkl_parser(subparsers: Any) -> argparse.ArgumentParser:
    p = subparsers.add_parser("e20-tail-opkl")
    p.add_argument("--out", "--out-dir", "--output-dir", dest="out", required=True)
    p.add_argument("--prep-dir", required=True)
    p.add_argument("--onpolicy-dir", default="")
    p.add_argument("--onpolicy-domains", default="")
    p.add_argument("--longcot-dir", default="")
    p.add_argument("--val-long-dir", default="")
    p.add_argument("--src-gguf", "--stage2-gguf", dest="src_gguf", required=True)
    p.add_argument("--dst-name", default="Muse-Glimmer-1.5-30B-Nagi-E20-IQ2_XXS.gguf")
    p.add_argument("--out-gguf", default="")
    p.add_argument("--cache", "--bench-cache-dir", dest="cache", default="/results/cache")
    p.add_argument("--val64-dir", default="/results/sprint_jinja_prep_v2")
    p.add_argument("--unsloth-gguf", default="")
    p.add_argument("--unsloth-val128-json", default="")
    p.add_argument("--llama-server-bin", default="")
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--eval-every", type=int, default=30)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--micro-bs", type=int, default=2)
    p.add_argument("--lr-scale", type=float, default=1.5e-4)
    p.add_argument("--lr-norm", type=float, default=1.5e-5)
    p.add_argument("--wd-prox", type=float, default=50.0)
    p.add_argument("--max-rel-drift", type=float, default=0.02)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--fkl-off-weight", type=float, default=0.30)
    p.add_argument("--jsd4-off-weight", type=float, default=0.70)
    p.add_argument("--fkl-on-weight", type=float, default=0.25)
    p.add_argument("--srkl-on-weight", type=float, default=0.75)
    p.add_argument("--alpha-skew", type=float, default=0.10)
    p.add_argument("--beta-tail", type=float, default=0.35)
    p.add_argument("--tau0", type=float, default=0.25)
    p.add_argument("--tail-target", choices=["jsd4", "fkl", "hybrid"], default="jsd4")
    p.add_argument("--beta-tail-fkl", type=float, default=0.0)
    p.add_argument("--tau0-fkl", type=float, default=0.35)
    p.add_argument("--beta-tail-jsd4", type=float, default=0.0)
    p.add_argument("--tau0-jsd4", type=float, default=0.25)
    p.add_argument("--huber-delta", type=float, default=1.0)
    p.add_argument("--lambda-margin", type=float, default=0.20)
    p.add_argument("--margin-cap", type=float, default=6.0)
    p.add_argument("--lambda-beta-tgt", type=float, default=6.0)
    p.add_argument("--lambda-beta-floor", type=float, default=16.0)
    p.add_argument("--beta-target-offset", type=float, default=-1.0)
    p.add_argument("--beta-target-cap", type=float, default=0.986)
    p.add_argument("--beta-upper", type=float, default=1.015)
    p.add_argument("--delta-beta", type=float, default=0.025)
    p.add_argument("--ctrl-weight", type=float, default=2.5)
    p.add_argument("--polyak-every", type=int, default=0)
    p.add_argument("--polyak-sweep-seqs", "--sweep-seqs", dest="polyak_sweep_seqs", type=int, default=32)
    p.add_argument("--polyak-mults", default="1.0,0.33,0.10")
    p.add_argument("--smoke-parallel", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--work-s", type=int, default=2880)
    p.add_argument("--skip-polyak", action="store_true")
    p.add_argument("--skip-smoke", action="store_true")
    p.add_argument("--skip-verify", action="store_true")
    p.add_argument("--allow-gate-fail", action="store_true")
    p.set_defaults(func=cmd_e20_tail_opkl)
    return p
