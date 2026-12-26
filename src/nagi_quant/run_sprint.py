"""Nagi-Apex Wall-Clock Sprint Engine (Pillar 8: Jinja-Native Control-Token Alignment & 4-Shard Eval).

Subcommands:
  1. `gate0`         — 3-way surgical diagnostic (Unsloth vs Stage 3 vs Stage 4) on MATH-64
                       (exact score, mean_tokens, n_truncated_1024, tok/s) + exact Jinja `</thought>`/`<|im_end|>` KL.
  2. `jinja-prep`    — Native `--jinja reasoning_effort=low` BF16 self-rollouts (preserving exact special control
                       token IDs via `/apply-template` + `/completion return_tokens=true`) + 50% FineWeb +
                       4-domain teacher targets (incl. `ctrl_mask` for `<thought>`/`</thought>`/`<|im_end|>`).
  3. `jinja-postrco` — 4-domain Pareto-guarded Post-RCO on cached Stage 3 GGUF with `2.0x` control-token KL weight
                       + `verify-logits 3/3` + live MATH-64 truncation/length gate.
  4. `eval-shard`    — Parallel 4-shard stock `llama-server` greedy evaluator (`math_a`, `math_b`, `he_json`, `mmlu`)
                       for 4x faster wall-clock 1,064-prompt SOTA certification.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import gzip
import http.client
import json
import math
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nagi_quant.eval_harness import (
    analyze_generation_health,
    evaluate_json_schema_compliance,
    extract_math_boxed,
    math_answers_equiv_v2,
)
from nagi_quant.post_rco_codecs import (
    apply_subscale_polyak_candidates,
    collect_subscale_polyak_candidates,
    global_polyak_threshold,
    patch_gguf_inplace,
    read_gguf_index,
    rollback_subscale_flips,
)
from nagi_quant.run_apex import _smoke_test_llama_server
from nagi_quant.run_post_rco import (
    BF16_FILE,
    BF16_REPO,
    UNSLOTH_FILE,
    UNSLOTH_REPO,
    MuseGlimmerGGUFModel,
    _chat_batch,
    _download_cached,
    _extract_mc_letter,
    _extract_mc_letter_v2,
    _find_bin,
    _grade_humaneval_one,
    _load_eval_benchmarks,
    _mopkl_loss_and_metrics,
    _norm_text,
    _start_llama_server,
    _stop_llama_server,
    _tokenize_server,
    _verify_pytorch_vs_llamacpp,
    _wait_server,
)


def _tokenize_special(port: int, text: str, add_special: bool = True, parse_special: bool = True) -> List[int]:
    payload = json.dumps({"content": text, "add_special": add_special, "parse_special": parse_special}).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/tokenize", data=payload, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return [int(x) for x in json.loads(resp.read().decode("utf-8")).get("tokens", [])]


class _KeepAliveClient:
    """Thread-local HTTP/1.1 keep-alive client for localhost llama-server (/tokenize without ephemeral port exhaustion)."""

    def __init__(self, port: int, timeout: float = 120.0) -> None:
        self.port = int(port)
        self.timeout = float(timeout)
        self._local = threading.local()
        self._lock = threading.Lock()
        self._conns: List[http.client.HTTPConnection] = []

    def _get_conn(self) -> http.client.HTTPConnection:
        conn: Optional[http.client.HTTPConnection] = getattr(self._local, "conn", None)
        if conn is None:
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)
            self._local.conn = conn
            with self._lock:
                self._conns.append(conn)
        return conn

    def _reset_conn(self) -> http.client.HTTPConnection:
        old: Optional[http.client.HTTPConnection] = getattr(self._local, "conn", None)
        if old is not None:
            try:
                old.close()
            except Exception:
                pass
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)
        self._local.conn = conn
        with self._lock:
            self._conns.append(conn)
        return conn

    def post_json(self, path: str, body: Dict[str, Any]) -> Dict[str, Any]:
        payload = json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json", "Connection": "keep-alive"}
        last_err: Optional[Exception] = None
        for attempt in range(3):
            conn = self._get_conn() if attempt == 0 else self._reset_conn()
            try:
                conn.request("POST", path, body=payload, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
                if resp.status != 200:
                    raise RuntimeError(f"HTTP {resp.status} on {path}: {raw[:200]!r}")
                return json.loads(raw.decode("utf-8"))
            except Exception as exc:
                last_err = exc
        raise RuntimeError(f"POST {path} failed after 3 attempts: {last_err}")

    def tokenize(self, text: str, add_special: bool = True, parse_special: bool = False) -> List[int]:
        data = self.post_json(
            "/tokenize",
            {"content": text, "add_special": add_special, "parse_special": parse_special},
        )
        return [int(x) for x in data.get("tokens", [])]

    def close_all(self) -> None:
        with self._lock:
            for c in self._conns:
                try:
                    c.close()
                except Exception:
                    pass
            self._conns.clear()


def _get_bos_id(port: int) -> Optional[int]:
    """Detect model's BOS token ID via /tokenize on empty string with add_special=True."""
    toks = _tokenize_special(port, "", add_special=True, parse_special=False)
    return int(toks[0]) if len(toks) == 1 else None


def _apply_template_server(port: int, user_msg: str, reasoning_effort: str = "low") -> str:
    """Apply server's native Jinja template, gracefully falling back if kwargs are server-global."""
    payloads = [
        {"messages": [{"role": "user", "content": user_msg}], "chat_template_kwargs": {"reasoning_effort": reasoning_effort}},
        {"messages": [{"role": "user", "content": user_msg}]},
    ]
    last_err: Optional[Exception] = None
    for body in payloads:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/apply-template",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            p_str = str(data.get("prompt", ""))
            if p_str:
                return p_str
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"/apply-template failed: {last_err}")


def _complete_tokens_one(
    port: int,
    prompt_str: str,
    n_predict: int = 800,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 64,
    bos_id: Optional[int] = None,
) -> Tuple[List[int], List[int], str]:
    """Run `/completion` with `return_tokens=true` & `special=true` so exact raw special token IDs are preserved."""
    p_toks = _tokenize_special(port, prompt_str, add_special=False, parse_special=True)
    if bos_id is not None and (not p_toks or p_toks[0] != bos_id):
        p_toks = [bos_id] + p_toks
    payload = json.dumps({
        "prompt": p_toks,
        "n_predict": n_predict,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "return_tokens": True,
        "special": True,
        "cache_prompt": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion", data=payload, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=240) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    raw_toks = data.get("tokens") or []
    gen_toks = [int(t["id"] if isinstance(t, dict) else t) for t in raw_toks]
    content = str(data.get("content") or "")
    if not gen_toks and content:
        gen_toks = _tokenize_special(port, content, add_special=False, parse_special=True)
    # Append EOS stop token if llama-server stopped on an EOS token not echoed in `tokens`
    if data.get("stopped_eos") and data.get("stopping_word"):
        sw_toks = _tokenize_special(port, str(data["stopping_word"]), add_special=False, parse_special=True)
        if sw_toks and (not gen_toks or gen_toks[-len(sw_toks):] != sw_toks):
            gen_toks.extend(sw_toks)
    return p_toks, gen_toks, content


def _discover_ctrl_token_ids(
    port: int,
    sample_prompt: str,
    sample_gen_toks: Sequence[int],
    gguf_path: Optional[Path] = None,
    extra_toks: Optional[Sequence[int]] = None,
) -> List[int]:
    """Identify exact special control token IDs (Harmony <|start|>/<|end|>/<|channel|>/<|message|>/<|return|>, etc.)."""
    found: set[int] = set()
    p_toks = _tokenize_special(port, sample_prompt, add_special=False, parse_special=True)
    observed = set(p_toks) | {int(t) for t in sample_gen_toks}
    if extra_toks:
        observed.update(int(t) for t in extra_toks)

    # On Muse-Glimmer / Harmony vocab (202,240), ALL special control tokens live at tid >= 200000
    for tid in observed:
        if tid >= 200000:
            found.add(int(tid))

    candidates = [
        "<|start|>", "<|end|>", "<|message|>", "<|channel|>", "<|return|>",
        "<|call|>", "<|constrain|>", "<|begin_of_text|>", "<|end_of_text|>",
        "<|im_start|>", "<|im_end|>", "<thought>", "</thought>",
        "<|thought|>", "<|/thought|>", "<think>", "</think>",
        "<start_of_turn>", "<end_of_turn>", "<|turn>", "<turn|>",
        "<|eot_id|>", "<eos>", "<bos>",
    ]
    for tok_s in candidates:
        ids = _tokenize_special(port, tok_s, add_special=False, parse_special=True)
        if len(ids) == 1 and int(ids[0]) >= 200000:
            found.add(int(ids[0]))
    if p_toks and int(p_toks[0]) >= 200000:
        found.add(int(p_toks[0]))
    return sorted(found)


def _build_ctrl_boundary_mask(
    next_tok: torch.Tensor,
    top_idx: torch.Tensor,
    ctrl_t: Optional[torch.Tensor],
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Return (exact_ctrl_mask, boundary_mask) covering exact control emissions AND top-4 stopping decision points."""
    if ctrl_t is None or ctrl_t.numel() == 0:
        return None, None
    exact_m = torch.isin(next_tok, ctrl_t)
    top4_m = torch.isin(top_idx[..., : min(4, top_idx.shape[-1])], ctrl_t).any(dim=-1)
    return exact_m, (exact_m | top4_m)


def _eval_math_subset(
    port: int,
    rows: Sequence[Dict[str, Any]],
    max_tokens: int = 1024,
    concurrency: int = 32,
) -> Dict[str, Any]:
    t0 = time.time()
    prompts = [
        f"Solve the following math problem step by step and put your final answer in \\boxed{{}}.\n\n{r['problem']}"
        for r in rows
    ]
    cs, rs, nts = _chat_batch(port, prompts, max_tokens=max_tokens, concurrency=concurrency, temperature=0.0)
    dt = time.time() - t0
    flags: List[bool] = []
    n_trunc = 0
    n_no_boxed = 0
    for c, r, nt, row in zip(cs, rs, nts, rows):
        pred = extract_math_boxed(c) or extract_math_boxed(r)
        gold = extract_math_boxed(f"\\boxed{{{row['answer']}}}")
        ok = bool(pred == gold)
        flags.append(ok)
        if nt >= max_tokens - 4:
            n_trunc += 1
        if not pred:
            n_no_boxed += 1
    tot_toks = sum(nts)
    n = len(rows)
    n_ok = sum(1 for f in flags if f)
    return {
        "n": n,
        "ok": n_ok,
        "pct": round(100.0 * n_ok / max(1, n), 2),
        "wall_s": round(dt, 2),
        "mean_tokens": round(float(np.mean(nts)), 2) if nts else 0.0,
        "p90_tokens": round(float(np.percentile(nts, 90)), 1) if nts else 0.0,
        "tot_tokens": int(tot_toks),
        "tok_per_s": round(tot_toks / max(dt, 1e-3), 1),
        "n_truncated_1024": n_trunc,
        "n_no_boxed": n_no_boxed,
        "flags": flags,
        "tokens_per_item": [int(x) for x in nts],
        "texts": [f"{r}\n{c}" if r else c for c, r in zip(cs, rs)],
    }


def _weighted_mopkl_loss_and_metrics(
    student_logits: torch.Tensor,
    top_idx: torch.Tensor,
    top_prob: torch.Tensor,
    tail_prob: torch.Tensor,
    ctrl_mask: Optional[torch.Tensor] = None,
    ctrl_weight: float = 2.0,
    lambda_margin: float = 0.20,
    margin_cap: float = 2.0,
    rkl_weight: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute M-OPKL (Forward KL + optional Mode-Seeking Reverse KL on Top-K+Tail) with control-token protection."""
    lsm = F.log_softmax(student_logits.float(), dim=-1)  # (B, T, V)
    top_lp = torch.gather(lsm, dim=-1, index=top_idx)  # (B, T, K)
    tp = top_prob.float()
    tl = tail_prob.float().clamp_min(1e-7)
    s_top_sum = torch.exp(top_lp).sum(dim=-1).clamp(0.0, 1.0 - 1e-7)
    s_tail_lp = torch.log((1.0 - s_top_sum).clamp_min(1e-7))

    fkl_tok = (tp * (torch.log(tp.clamp_min(1e-7)) - top_lp)).sum(dim=-1) + tl * (torch.log(tl) - s_tail_lp)
    if rkl_weight > 0.0:
        q_top = torch.exp(top_lp).clamp_min(1e-7)
        q_tail = (1.0 - s_top_sum).clamp_min(1e-7)
        rkl_tok = (q_top * (top_lp - torch.log(tp.clamp_min(1e-7)))).sum(dim=-1) + q_tail * (s_tail_lp - torch.log(tl))
        kl_obj_tok = (1.0 - rkl_weight) * fkl_tok + rkl_weight * rkl_tok
    else:
        kl_obj_tok = fkl_tok
    kl_tok = fkl_tok

    # Top-2 margin hinge
    v1 = top_idx[..., 0]
    p1 = tp[..., 0].clamp_min(1e-7)
    p2 = tp[..., 1].clamp_min(1e-7)
    m_p = torch.log(p1 / p2).clamp(0.0, margin_cap)
    z = student_logits.float()
    z_v1 = torch.gather(z, dim=-1, index=v1.unsqueeze(-1)).squeeze(-1)
    top2_v, top2_i = torch.topk(z, k=2, dim=-1)
    z_runner = torch.where(top2_i[..., 0] == v1, top2_v[..., 1], top2_v[..., 0])
    m_q = z_v1 - z_runner
    margin_tok = F.relu(m_p - m_q).square()
    flip_tok = (m_q <= 0.0).float()

    if ctrl_mask is not None and ctrl_mask.any():
        cm = ctrl_mask.float()
        w = 1.0 + (ctrl_weight - 1.0) * cm
        loss_kl = (kl_obj_tok * w).sum() / w.sum().clamp_min(1.0)
        loss_m = (margin_tok * w).sum() / w.sum().clamp_min(1.0)
        ctrl_kl = (kl_tok * cm).sum() / cm.sum().clamp_min(1.0)
    else:
        loss_kl = kl_obj_tok.mean()
        loss_m = margin_tok.mean()
        ctrl_kl = torch.zeros((), device=student_logits.device)

    total = loss_kl + lambda_margin * loss_m
    return total, kl_tok.mean(), margin_tok.mean(), flip_tok.mean(), ctrl_kl


def _partition_postrco_params(
    model: nn.Module,
    freeze_output_norm: bool = False,
) -> Tuple[List[nn.Parameter], List[nn.Parameter], List[Tuple[str, nn.Module]]]:
    """Partition trainable Post-RCO parameters and Polyak sub-scale modules with Law #10 head freeze."""
    scale_params: List[nn.Parameter] = []
    norm_params: List[nn.Parameter] = []
    for nm, p in model.gguf_norm_map.items():
        if freeze_output_norm and nm == "output_norm.weight":
            p.requires_grad_(False)
            continue
        norm_params.append(p)
    iq_sub_mods: List[Tuple[str, nn.Module]] = []
    for nm, mod in model.gguf_linear_map.items():
        is_frozen_head = freeze_output_norm and nm == "output.weight"
        if is_frozen_head:
            mod.d_mult.requires_grad_(False)
            if hasattr(mod, "dmin_mult"):
                mod.dmin_mult.requires_grad_(False)
            if hasattr(mod, "sc"):
                mod.sc.requires_grad_(False)
        else:
            scale_params.append(mod.d_mult)
            if hasattr(mod, "dmin_mult"):
                scale_params.append(mod.dmin_mult)
        if hasattr(mod, "ls"):
            mod.ls.requires_grad_(False)
            if not is_frozen_head:
                iq_sub_mods.append((nm, mod))
    return scale_params, norm_params, iq_sub_mods


def _huber_tail_penalty(
    fkl_tok: torch.Tensor,
    tau0: float = 0.25,
    huber_delta: float = 1.0,
) -> torch.Tensor:
    """Smooth C^1 bounded-slope Huber-Tail excess penalty (Pillar XIV T14d)."""
    u = F.relu(fkl_tok - tau0)
    return torch.where(u <= huber_delta, 0.5 * u * u, huber_delta * (u - 0.5 * huber_delta))


def _compute_beta_top10_cov_var(
    z_student_f32: torch.Tensor,
    top_idx: torch.Tensor,
    top_prob: torch.Tensor,
    top10_logits: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-token exact OLS (cov, var) for beta_top10, immune to FP16 probability underflow.

    When `top10_logits` is provided, uses centered BF16-derived teacher logits directly over valid non-pad tokens.
    When `top10_logits` is None (legacy caches), strictly masks to `top_prob > 1e-6` requiring `>= 2` valid entries
    per token (NEVER clamping underflowed probabilities to `1e-12`).
    """
    k10 = min(10, top_idx.shape[-1])
    if top10_logits is not None:
        k10 = min(k10, top10_logits.shape[-1])
    zs = torch.gather(z_student_f32, dim=-1, index=top_idx[..., :k10])

    if top10_logits is not None:
        zt_raw = top10_logits[..., :k10].float()
        zt_c = zt_raw - zt_raw.mean(dim=-1, keepdim=True)
        zs_c = zs - zs.mean(dim=-1, keepdim=True)
        tok_valid = torch.isfinite(zt_c).all(dim=-1) & (top_prob[..., :k10].float().sum(dim=-1) > 0.0)
        m = tok_valid.float().unsqueeze(-1)
        zt_c = torch.where(tok_valid.unsqueeze(-1), zt_c, torch.zeros_like(zt_c))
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


def _weighted_tail_opkl_loss_and_metrics(
    z_student: torch.Tensor,
    top_idx: torch.Tensor,
    top_prob: torch.Tensor,
    tail_prob: torch.Tensor,
    ctrl_mask: Optional[torch.Tensor] = None,
    alpha_skew: float = 0.10,
    rkl_weight: float = 0.35,
    tau0: float = 0.25,
    huber_delta: float = 1.0,
    beta_tail: float = 0.50,
    lambda_margin: float = 0.20,
    margin_cap: float = 2.0,
    lambda_beta: float = 0.50,
    ctrl_weight: float = 2.5,
    top10_logits: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pillar XIV T14d Composite Tail-Aware OPKL Loss over cached Top-128+Tail targets.

    Returns (total_loss, mean_fkl, mean_skew_rkl, mean_margin, beta_top10, p99_fkl, frac_gt1).
    """
    z = z_student.float()
    lsm = F.log_softmax(z, dim=-1)
    q_top_lp = torch.gather(lsm, dim=-1, index=top_idx)
    q_top = torch.exp(q_top_lp)

    # Exact (K + 1) teacher & student distributions
    p_all = torch.cat([top_prob.float(), tail_prob.float().unsqueeze(-1)], dim=-1).clamp_min(1e-12)
    p_all = p_all / p_all.sum(dim=-1, keepdim=True)
    q_tail = (1.0 - q_top.sum(dim=-1)).clamp_min(1e-12)
    q_all = torch.cat([q_top, q_tail.unsqueeze(-1)], dim=-1).clamp_min(1e-12)
    q_all = q_all / q_all.sum(dim=-1, keepdim=True)

    log_p = torch.log(p_all)
    log_q = torch.log(q_all)

    # 1. Skew-Dual-KL (bounded <= ln(1/alpha_skew) = 2.3026, zero log(1e-7) blowup)
    m_f = (alpha_skew * p_all + (1.0 - alpha_skew) * q_all).clamp_min(1e-12)
    m_r = (alpha_skew * q_all + (1.0 - alpha_skew) * p_all).clamp_min(1e-12)
    skew_fkl_tok = (p_all * (log_p - torch.log(m_f))).sum(dim=-1).clamp_min(0.0)
    skew_rkl_tok = (q_all * (log_q - torch.log(m_r))).sum(dim=-1).clamp_min(0.0)
    skew_dual_tok = (1.0 - rkl_weight) * skew_fkl_tok + rkl_weight * skew_rkl_tok

    # True per-token Forward KL (safe log_q_fkl avoids FP32 1-sum cancellation spikes in backward)
    s_top_sum = q_top.sum(dim=-1).clamp(0.0, 1.0 - 1e-7)
    s_tail_lp = torch.log((1.0 - s_top_sum).clamp_min(1e-7))
    log_q_fkl = torch.cat([q_top_lp, s_tail_lp.unsqueeze(-1)], dim=-1)
    fkl_tok = (p_all * (log_p - log_q_fkl)).sum(dim=-1).clamp_min(0.0)

    # 2. Bounded Huber-Tail (smooth C^1, slope hard-capped <= 1 + beta_tail * huber_delta = 1.50)
    huber_tail = _huber_tail_penalty(fkl_tok, tau0=tau0, huber_delta=huber_delta)
    per_tok_kl = skew_dual_tok + beta_tail * huber_tail

    # 3. Top-2 Margin Hinge (exact runner-up via torch.topk k=2, zero z.scatter allocation)
    v1 = top_idx[..., 0]
    p1 = p_all[..., 0].clamp_min(1e-7)
    p2 = p_all[..., 1].clamp_min(1e-7)
    m_p = torch.log(p1 / p2).clamp(0.0, margin_cap)
    z_v1 = torch.gather(z, dim=-1, index=v1.unsqueeze(-1)).squeeze(-1)
    top2_v, top2_i = torch.topk(z, k=2, dim=-1)
    z_runner = torch.where(top2_i[..., 0] == v1, top2_v[..., 1], top2_v[..., 0])
    m_q = z_v1 - z_runner
    margin_tok = F.relu(m_p - m_q).square()

    # 4. Exact underflow-immune beta_top10 OLS anchor (uses exact top10_logits if cached, else strict >1e-6 mask)
    cov_tok, var_tok = _compute_beta_top10_cov_var(z, top_idx, top_prob, top10_logits=top10_logits)
    cov_sum = cov_tok.sum()
    var_sum = var_tok.sum()
    beta_top10 = torch.where(
        var_sum > 1e-6,
        cov_sum / var_sum.clamp_min(1e-6),
        torch.ones_like(cov_sum),
    )
    loss_beta = lambda_beta * (beta_top10 - 1.0).square()

    # 5. Clean control-token weighting
    if ctrl_mask is not None and ctrl_mask.any():
        w = 1.0 + (ctrl_weight - 1.0) * ctrl_mask.float()
        w_sum = w.sum().clamp_min(1.0)
        loss_kl = (per_tok_kl * w).sum() / w_sum
        loss_margin = (margin_tok * w).sum() / w_sum
    else:
        loss_kl = per_tok_kl.mean()
        loss_margin = margin_tok.mean()

    total_loss = loss_kl + lambda_margin * loss_margin + loss_beta
    fkl_det = fkl_tok.detach().reshape(-1)
    p99_fkl = torch.quantile(fkl_det, 0.99) if fkl_det.numel() > 0 else torch.zeros((), device=z.device)
    frac_gt1 = (fkl_det > 1.0).float().mean() if fkl_det.numel() > 0 else torch.zeros((), device=z.device)
    return (
        total_loss,
        fkl_tok.mean(),
        skew_rkl_tok.mean(),
        margin_tok.mean(),
        beta_top10,
        p99_fkl,
        frac_gt1,
    )


def evaluate_e19_kill_gates(
    cand_val128: Dict[str, Any],
    unsloth_val128: Dict[str, Any],
    cand_val64: Optional[Dict[str, Any]] = None,
    unsloth_val64: Optional[Dict[str, Any]] = None,
    file_bytes: Optional[int] = None,
    verify_ok: Optional[bool] = None,
    max_lp_diff: Optional[float] = None,
    smoke_loops: Optional[int] = None,
    smoke_truncs: Optional[int] = None,
    smoke_skipped: bool = False,
    output_norm_ratio: Optional[float] = None,
) -> Dict[str, Any]:
    """Fail-closed evaluation of all 8 Hard Kill Gates (G1..G8) for E19 Option X+ against Unsloth UD-IQ2_XXS."""
    max_bytes = 10_737_418_240
    max_lp_diff_limit = 0.02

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

    fw_kl = _val(cand_val128, "fw_kl", "fineweb", "kl")
    u_fw_kl = _val(unsloth_val128, "fw_kl", "fineweb", "kl")
    fw_p99 = _val(cand_val128, "fw_p99", "fineweb", "p99")
    u_fw_p99 = _val(unsloth_val128, "fw_p99", "fineweb", "p99")
    fw_max = _val(cand_val128, "fw_max", "fineweb", "max")
    u_fw_max = _val(unsloth_val128, "fw_max", "fineweb", "max")
    fw_frac_gt1 = _val(cand_val128, "fw_frac_gt1", "fineweb", "frac_gt1")
    u_fw_frac_gt1 = _val(unsloth_val128, "fw_frac_gt1", "fineweb", "frac_gt1")
    fw_margin = _val(cand_val128, "fw_margin", "fineweb", "margin")
    u_fw_margin = _val(unsloth_val128, "fw_margin", "fineweb", "margin")

    stem_kl = _val(cand_val128, "stem_kl", "college_stem", "kl")
    u_stem_kl = _val(unsloth_val128, "stem_kl", "college_stem", "kl")
    stem_p99 = _val(cand_val128, "stem_p99", "college_stem", "p99")
    u_stem_p99 = _val(unsloth_val128, "stem_p99", "college_stem", "p99")

    math_kl = _val(cand_val128, "math_kl", "harmony_math", "kl")
    u_math_kl = _val(unsloth_val128, "math_kl", "harmony_math", "kl")
    code_kl = _val(cand_val128, "code_kl", "harmony_code", "kl")
    u_code_kl = _val(unsloth_val128, "code_kl", "harmony_code", "kl")
    sci_kl = _val(cand_val128, "sci_kl", "harmony_sci_chat", "kl")
    u_sci_kl = _val(unsloth_val128, "sci_kl", "harmony_sci_chat", "kl")

    ctrl_clean_kl = _val(cand_val128, "ctrl_clean_kl")
    u_ctrl_clean_kl = _val(unsloth_val128, "ctrl_clean_kl")

    beta_top10_fw = _val(cand_val128, "beta_top10_fw", "fineweb", "beta_top10")
    beta_top10_stem = _val(cand_val128, "beta_top10_stem", "college_stem", "beta_top10")

    fw_present = _dom_ok(cand_val128, "fineweb") and _dom_ok(unsloth_val128, "fineweb")
    stem_present = _dom_ok(cand_val128, "college_stem") and _dom_ok(unsloth_val128, "college_stem")
    hm_present = (
        _dom_ok(cand_val128, "harmony_math")
        and _dom_ok(unsloth_val128, "harmony_math")
        and _dom_ok(cand_val128, "harmony_code")
        and _dom_ok(unsloth_val128, "harmony_code")
        and _dom_ok(cand_val128, "harmony_sci_chat")
        and _dom_ok(unsloth_val128, "harmony_sci_chat")
    )
    ctrl_present = _ctrl_ok(cand_val128) and _ctrl_ok(unsloth_val128)

    g1_ok = bool(fw_present and _nonneg(fw_kl) and _pos(u_fw_kl) and fw_kl <= 0.990 * u_fw_kl)  # type: ignore[operator]
    g2_ok = bool(
        fw_present
        and _nonneg(fw_p99) and _pos(u_fw_p99) and fw_p99 <= 1.000 * u_fw_p99  # type: ignore[operator]
        and _nonneg(fw_max) and _pos(u_fw_max) and fw_max <= 1.050 * u_fw_max  # type: ignore[operator]
        and _nonneg(fw_frac_gt1) and _pos(u_fw_frac_gt1) and fw_frac_gt1 <= 1.000 * u_fw_frac_gt1  # type: ignore[operator]
    )
    g3_ok = bool(fw_present and _nonneg(fw_margin) and _pos(u_fw_margin) and fw_margin <= 1.000 * u_fw_margin)  # type: ignore[operator]
    g4_ok = bool(
        stem_present
        and _nonneg(stem_kl) and _pos(u_stem_kl) and stem_kl <= 0.970 * u_stem_kl  # type: ignore[operator]
        and _nonneg(stem_p99) and _pos(u_stem_p99) and stem_p99 <= 1.000 * u_stem_p99  # type: ignore[operator]
    )
    g5_ok = bool(
        hm_present
        and _nonneg(math_kl) and _pos(u_math_kl) and math_kl <= 0.900 * u_math_kl  # type: ignore[operator]
        and _nonneg(code_kl) and _pos(u_code_kl) and code_kl <= 0.920 * u_code_kl  # type: ignore[operator]
        and _nonneg(sci_kl) and _pos(u_sci_kl) and sci_kl <= 0.950 * u_sci_kl  # type: ignore[operator]
    )
    g6_ok = bool(
        ctrl_present
        and _nonneg(ctrl_clean_kl) and _pos(u_ctrl_clean_kl)
        and ctrl_clean_kl <= 0.850 * u_ctrl_clean_kl  # type: ignore[operator]
    )
    norm_ratio_v = (
        float(output_norm_ratio)
        if (output_norm_ratio is not None and not isinstance(output_norm_ratio, bool) and math.isfinite(float(output_norm_ratio)))
        else None
    )
    norm_dev = abs(norm_ratio_v - 1.0) if norm_ratio_v is not None else None
    g7_ok = bool(
        _dom_ok(cand_val128, "fineweb")
        and _dom_ok(cand_val128, "college_stem")
        and beta_top10_fw is not None and 0.995 <= beta_top10_fw <= 1.015
        and beta_top10_stem is not None and 0.995 <= beta_top10_stem <= 1.015
        and norm_dev is not None and norm_dev <= 0.002 + 1e-12
    )
    lp_diff_v = (
        float(max_lp_diff)
        if (max_lp_diff is not None and not isinstance(max_lp_diff, bool) and math.isfinite(float(max_lp_diff)))
        else None
    )
    fb_v = (
        int(file_bytes)
        if (file_bytes is not None and not isinstance(file_bytes, bool))
        else None
    )
    sl_v = (
        int(smoke_loops)
        if (smoke_loops is not None and not isinstance(smoke_loops, bool))
        else None
    )
    st_v = (
        int(smoke_truncs)
        if (smoke_truncs is not None and not isinstance(smoke_truncs, bool))
        else None
    )
    g8_ok = bool(
        verify_ok is True
        and lp_diff_v is not None and lp_diff_v < max_lp_diff_limit
        and fb_v is not None and 0 < fb_v <= max_bytes
        and not bool(smoke_skipped)
        and sl_v is not None and sl_v == 0
        and st_v is not None and st_v == 0
    )

    gates: Dict[str, Dict[str, Any]] = {
        "G1": {
            "passed": g1_ok,
            "fw_kl": _r(fw_kl),
            "u_fw_kl": _r(u_fw_kl),
            "ratio": _ratio(fw_kl, u_fw_kl),
            "threshold": 0.990,
        },
        "G2": {
            "passed": g2_ok,
            "fw_p99": _r(fw_p99),
            "u_fw_p99": _r(u_fw_p99),
            "fw_p99_ratio": _ratio(fw_p99, u_fw_p99),
            "fw_max": _r(fw_max),
            "u_fw_max": _r(u_fw_max),
            "fw_max_ratio": _ratio(fw_max, u_fw_max),
            "fw_frac_gt1": _r(fw_frac_gt1),
            "u_fw_frac_gt1": _r(u_fw_frac_gt1),
            "fw_frac_gt1_ratio": _ratio(fw_frac_gt1, u_fw_frac_gt1),
        },
        "G3": {
            "passed": g3_ok,
            "fw_margin": _r(fw_margin),
            "u_fw_margin": _r(u_fw_margin),
            "ratio": _ratio(fw_margin, u_fw_margin),
            "threshold": 1.000,
        },
        "G4": {
            "passed": g4_ok,
            "stem_kl": _r(stem_kl),
            "u_stem_kl": _r(u_stem_kl),
            "stem_kl_ratio": _ratio(stem_kl, u_stem_kl),
            "stem_p99": _r(stem_p99),
            "u_stem_p99": _r(u_stem_p99),
            "stem_p99_ratio": _ratio(stem_p99, u_stem_p99),
        },
        "G5": {
            "passed": g5_ok,
            "math_kl": _r(math_kl),
            "u_math_kl": _r(u_math_kl),
            "math_ratio": _ratio(math_kl, u_math_kl),
            "code_kl": _r(code_kl),
            "u_code_kl": _r(u_code_kl),
            "code_ratio": _ratio(code_kl, u_code_kl),
            "sci_kl": _r(sci_kl),
            "u_sci_kl": _r(u_sci_kl),
            "sci_ratio": _ratio(sci_kl, u_sci_kl),
        },
        "G6": {
            "passed": g6_ok,
            "ctrl_clean_kl": _r(ctrl_clean_kl),
            "u_ctrl_clean_kl": _r(u_ctrl_clean_kl),
            "ratio": _ratio(ctrl_clean_kl, u_ctrl_clean_kl),
            "threshold": 0.850,
            "ctrl_tokens_eval": cand_val128.get("ctrl_tokens_eval") if isinstance(cand_val128, Mapping) else None,
        },
        "G7": {
            "passed": g7_ok,
            "beta_top10_fw": _r(beta_top10_fw),
            "beta_top10_stem": _r(beta_top10_stem),
            "output_norm_ratio": _r(norm_ratio_v),
            "output_norm_dev": _r(norm_dev),
        },
        "G8": {
            "passed": g8_ok,
            "verify_ok": bool(verify_ok) if verify_ok is not None else None,
            "max_lp_diff": _r(lp_diff_v),
            "max_lp_diff_limit": max_lp_diff_limit,
            "file_bytes": fb_v,
            "max_bytes": max_bytes,
            "smoke_skipped": bool(smoke_skipped),
            "smoke_loops": sl_v,
            "smoke_truncs": st_v,
        },
    }
    failed = [k for k, v in gates.items() if not v["passed"]]
    out: Dict[str, Any] = {
        "all_passed": len(failed) == 0,
        "n_passed": len(gates) - len(failed),
        "n_total": len(gates),
        "failed_gates": failed,
        "gates": gates,
    }
    if cand_val64 is not None and unsloth_val64 is not None:
        c_kl = cand_val64.get("kl") or {}
        u_kl = unsloth_val64.get("kl") or {}
        out["val64_comparison"] = {
            k: {
                "cand": round(float(c_kl[k]), 6),
                "unsloth": round(float(u_kl[k]), 6),
                "ratio": round(float(c_kl[k]) / max(float(u_kl[k]), 1e-12), 5),
            }
            for k in u_kl
            if k in c_kl
        }
    return out


class TextDedupIndex:
    """Lossless normalized exact + >=48-char substring contamination index using 24-char anchors."""

    def __init__(self, texts: Sequence[str], min_match_chars: int = 48) -> None:
        self.min_match_chars = int(min_match_chars)
        self.anchor_len = max(8, self.min_match_chars // 2)
        self.exact: set[str] = set()
        self.corpus: List[str] = []
        self.anchors: Dict[str, List[Tuple[int, int]]] = {}
        self.add_many(texts)

    def add_many(self, texts: Sequence[str]) -> None:
        a_len = self.anchor_len
        for raw in texts:
            nt = _norm_text(raw)
            if not nt:
                continue
            self.exact.add(nt)
            if len(nt) < self.min_match_chars:
                continue
            idx = len(self.corpus)
            self.corpus.append(nt)
            for pos in range(0, len(nt) - a_len + 1, a_len):
                anc = nt[pos : pos + a_len]
                if len(set(anc)) <= 2:
                    continue
                bucket = self.anchors.setdefault(anc, [])
                if len(bucket) < 512:
                    bucket.append((idx, pos))

    def is_contaminated(self, raw: str) -> bool:
        nt = _norm_text(raw)
        if not nt:
            return True
        if nt in self.exact:
            return True
        ln = len(nt)
        a_len = self.anchor_len
        if ln < self.min_match_chars or not self.anchors:
            return False
        for tpos in range(0, ln - a_len + 1):
            hits = self.anchors.get(nt[tpos : tpos + a_len])
            if not hits:
                continue
            for si, vpos in hits:
                vtxt = self.corpus[si]
                lv = len(vtxt)
                left = 0
                max_left = min(tpos, vpos)
                while left < max_left and nt[tpos - left - 1] == vtxt[vpos - left - 1]:
                    left += 1
                right = a_len
                max_right = min(ln - tpos, lv - vpos)
                while right < max_right and nt[tpos + right] == vtxt[vpos + right]:
                    right += 1
                if left + right >= self.min_match_chars:
                    return True
        return False


def _patch_gguf_file_type_inplace(gguf_path: Path, file_type: int = 19) -> int:
    """In-place patch of uint32 `general.file_type` in GGUF KV header (0-byte size change); returns old value."""
    from nagi_quant.post_rco_codecs import _read_kv_val, _read_str, _read_u32, _read_u64

    ft_u32 = int(file_type)
    if not (0 <= ft_u32 <= 0xFFFFFFFF):
        raise ValueError(f"file_type={file_type} out of uint32 range")
    with open(gguf_path, "r+b") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"Invalid GGUF magic in {gguf_path}")
        version = _read_u32(f)
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version in {gguf_path}: {version}")
        _ = _read_u64(f)  # n_tensors
        n_kv = _read_u64(f)
        for _ in range(n_kv):
            key = _read_str(f)
            vtype = _read_u32(f)
            if key == "general.file_type":
                if vtype != 4:
                    raise ValueError(f"Key 'general.file_type' has vtype={vtype}, expected UINT32 (4)")
                val_off = f.tell()
                old_val = _read_u32(f)
                f.seek(val_off)
                f.write(struct.pack("<I", ft_u32))
                return int(old_val)
            _read_kv_val(f, vtype, keep_arrays=False)
    raise ValueError(f"Key 'general.file_type' not found in {gguf_path}")


@torch.no_grad()
def stream_export_patched_gguf(
    model: nn.Module,
    src_gguf: Path,
    dst_gguf: Path,
    release_cpu_cache: bool = True,
) -> Dict[str, object]:
    """Stream-export patched tensors one at a time directly into dst_gguf (< 0.6 GiB peak CPU RAM).

    100% bit-exact equivalent of `patch_gguf_inplace(src_gguf, dst_gguf, model.export_patched_tensors())`.
    """
    src_gguf = Path(src_gguf)
    dst_gguf = Path(dst_gguf)
    dst_gguf.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_gguf, dst_gguf)

    _, tensor_index = read_gguf_index(dst_gguf)
    n_written = 0
    total_bytes = 0
    changed_bytes = 0
    chunk_sz = 16 * 1024 * 1024

    def _write_one(f: Any, name: str, arr: np.ndarray) -> None:
        nonlocal n_written, total_bytes, changed_bytes
        if name not in tensor_index:
            raise KeyError(f"GGUF tensor not found: {name}")
        info = tensor_index[name]
        new_bytes = np.ascontiguousarray(arr).view(np.uint8).reshape(-1)
        if new_bytes.nbytes != info.n_bytes:
            raise ValueError(f"{name}: byte size mismatch {new_bytes.nbytes} != {info.n_bytes}")
        f.seek(info.data_offset)
        pos = 0
        n_tot = info.n_bytes
        while pos < n_tot:
            take = min(chunk_sz, n_tot - pos)
            old_chunk = np.frombuffer(f.read(take), dtype=np.uint8)
            changed_bytes += int(np.count_nonzero(old_chunk != new_bytes[pos : pos + take]))
            pos += take
        total_bytes += n_tot
        f.seek(info.data_offset)
        f.write(memoryview(new_bytes))
        n_written += 1

    with open(dst_gguf, "r+b") as f:
        for name, mod in model.gguf_linear_map.items():
            arr = mod.export_raw_bytes()
            _write_one(f, name, arr)
            del arr
            if release_cpu_cache:
                for attr in ("_raw_blocks_cpu", "_gidx_cpu", "_signs_cpu"):
                    if hasattr(mod, attr):
                        setattr(mod, attr, None)
        for name, param in model.gguf_norm_map.items():
            arr = param.detach().cpu().numpy().astype(np.float32)
            _write_one(f, name, arr)
            del arr

    assert src_gguf.stat().st_size == dst_gguf.stat().st_size, "GGUF size changed!"
    return {
        "src_bytes": src_gguf.stat().st_size,
        "dst_bytes": dst_gguf.stat().st_size,
        "tensors_patched": n_written,
        "patched_total_bytes": total_bytes,
        "changed_bytes": changed_bytes,
        "changed_bytes_pct": round(100.0 * changed_bytes / max(1, total_bytes), 4),
    }


@torch.no_grad()
def _eval_val128(
    model: nn.Module,
    targets: Dict[str, torch.Tensor],
    slices: Dict[str, Sequence[int]],
    ctrl_ids: Sequence[int],
    device: torch.device,
    indices: Optional[Sequence[int]] = None,
    bs: int = 4,
    alpha_skew: float = 0.10,
    lambda_margin: float = 0.20,
    margin_cap: float = 2.0,
) -> Dict[str, Any]:
    """Evaluate 6-channel val_128 metrics: KL, p50/p90/p99/max/frac_gt1, margin, flip%, skew_rkl, beta_top10, ctrl_clean_kl."""
    model.eval()
    ids = targets["input_ids"]
    idx_list = list(range(ids.shape[0])) if indices is None else list(indices)
    clean_ctrl = sorted({int(t) for t in ctrl_ids if int(t) >= 200000})
    ctrl_t = torch.tensor(clean_ctrl, dtype=torch.long, device=device) if clean_ctrl else None
    top10_all = targets.get("top10_logits")

    fkl_tok_map: Dict[int, np.ndarray] = {}
    srkl_map: Dict[int, float] = {}
    margin_map: Dict[int, float] = {}
    flip_map: Dict[int, float] = {}
    cov_t10_map: Dict[int, float] = {}
    var_t10_map: Dict[int, float] = {}
    ctrl_clean_sum = 0.0
    ctrl_clean_cnt = 0.0
    ctrl_bound_sum = 0.0
    ctrl_bound_cnt = 0.0

    for pos in range(0, len(idx_list), bs):
        batch_idx = idx_list[pos : pos + bs]
        x = ids[batch_idx].to(device, non_blocking=True)
        z = model(x)[:, :-1, :].float()
        t_idx = targets["top_idx"][batch_idx].to(device, dtype=torch.long, non_blocking=True)
        t_prob = targets["top_prob"][batch_idx].to(device, non_blocking=True).float()
        t_tail = targets["tail_prob"][batch_idx].to(device, non_blocking=True).float()
        t_top10 = top10_all[batch_idx].to(device, non_blocking=True) if top10_all is not None else None
        next_tok = x[:, 1:]

        lsm = F.log_softmax(z, dim=-1)
        q_top_lp = torch.gather(lsm, dim=-1, index=t_idx)
        q_top = torch.exp(q_top_lp)

        p_all = torch.cat([t_prob, t_tail.unsqueeze(-1)], dim=-1).clamp_min(1e-12)
        p_all = p_all / p_all.sum(dim=-1, keepdim=True)
        q_tail = (1.0 - q_top.sum(dim=-1)).clamp_min(1e-12)
        q_all = torch.cat([q_top, q_tail.unsqueeze(-1)], dim=-1).clamp_min(1e-12)
        q_all = q_all / q_all.sum(dim=-1, keepdim=True)

        log_p = torch.log(p_all)
        log_q = torch.log(q_all)
        m_r = (alpha_skew * q_all + (1.0 - alpha_skew) * p_all).clamp_min(1e-12)
        skew_rkl_tok = (q_all * (log_q - torch.log(m_r))).sum(dim=-1).clamp_min(0.0)

        s_top_sum = q_top.sum(dim=-1).clamp(0.0, 1.0 - 1e-7)
        s_tail_lp = torch.log((1.0 - s_top_sum).clamp_min(1e-7))
        log_q_fkl = torch.cat([q_top_lp, s_tail_lp.unsqueeze(-1)], dim=-1)
        fkl_tok = (p_all * (log_p - log_q_fkl)).sum(dim=-1).clamp_min(0.0)

        v1 = t_idx[..., 0]
        p1 = p_all[..., 0].clamp_min(1e-7)
        p2 = p_all[..., 1].clamp_min(1e-7)
        m_p = torch.log(p1 / p2).clamp(0.0, margin_cap)
        z_v1 = torch.gather(z, dim=-1, index=v1.unsqueeze(-1)).squeeze(-1)
        top2_v, top2_i = torch.topk(z, k=2, dim=-1)
        z_runner = torch.where(top2_i[..., 0] == v1, top2_v[..., 1], top2_v[..., 0])
        m_q = z_v1 - z_runner
        margin_tok = F.relu(m_p - m_q).square()
        flip_tok = (m_q <= 0.0).float()

        cov_tok, var_tok = _compute_beta_top10_cov_var(z, t_idx, t_prob, top10_logits=t_top10)
        cov_seq = cov_tok.sum(dim=-1)
        var_seq = var_tok.sum(dim=-1)

        exact_m, bound_m = _build_ctrl_boundary_mask(next_tok, t_idx, ctrl_t)
        if exact_m is not None and exact_m.any():
            em_f = exact_m.float()
            ctrl_clean_sum += float((fkl_tok * em_f).sum().item())
            ctrl_clean_cnt += float(em_f.sum().item())
        if bound_m is not None and bound_m.any():
            bm_f = bound_m.float()
            ctrl_bound_sum += float((fkl_tok * bm_f).sum().item())
            ctrl_bound_cnt += float(bm_f.sum().item())

        fkl_cpu = fkl_tok.cpu().numpy()
        for bi, orig_i in enumerate(batch_idx):
            fkl_tok_map[orig_i] = fkl_cpu[bi]
            srkl_map[orig_i] = float(skew_rkl_tok[bi].mean().item())
            margin_map[orig_i] = float(margin_tok[bi].mean().item())
            flip_map[orig_i] = 100.0 * float(flip_tok[bi].mean().item())
            cov_t10_map[orig_i] = float(cov_seq[bi].item())
            var_t10_map[orig_i] = float(var_seq[bi].item())

    def _agg_subset(sub_idxs: Sequence[int]) -> Dict[str, Any]:
        if not sub_idxs:
            return {
                "n_seqs": 0, "kl": None, "p50": None, "p90": None, "p99": None, "max": None,
                "frac_gt1": None, "margin": None, "flip_pct": None, "skew_rkl": None, "beta_top10": None,
            }
        arr = np.concatenate([fkl_tok_map[i] for i in sub_idxs])
        cov_s = sum(cov_t10_map[i] for i in sub_idxs)
        var_s = sum(var_t10_map[i] for i in sub_idxs)
        return {
            "n_seqs": len(sub_idxs),
            "kl": round(float(np.mean(arr)), 6),
            "p50": round(float(np.percentile(arr, 50)), 6),
            "p90": round(float(np.percentile(arr, 90)), 6),
            "p99": round(float(np.percentile(arr, 99)), 6),
            "max": round(float(np.max(arr)), 4),
            "frac_gt1": round(float((arr > 1.0).mean()), 6),
            "margin": round(float(np.mean([margin_map[i] for i in sub_idxs])), 6),
            "flip_pct": round(float(np.mean([flip_map[i] for i in sub_idxs])), 3),
            "skew_rkl": round(float(np.mean([srkl_map[i] for i in sub_idxs])), 6),
            "beta_top10": round(cov_s / var_s, 6) if var_s > 1e-12 else None,
        }

    overall = _agg_subset(idx_list)
    channels: Dict[str, Dict[str, Any]] = {}
    for ch_name, bounds in slices.items():
        a, b = int(bounds[0]), int(bounds[1])
        dom_idxs = [i for i in idx_list if a <= i < b]
        channels[ch_name] = _agg_subset(dom_idxs)

    ctrl_clean_kl = round(ctrl_clean_sum / ctrl_clean_cnt, 6) if ctrl_clean_cnt > 0 else None
    ctrl_boundary_kl = round(ctrl_bound_sum / ctrl_bound_cnt, 6) if ctrl_bound_cnt > 0 else None
    empty_ch = _agg_subset([])
    fw = channels.get("fineweb", empty_ch)
    st = channels.get("college_stem", empty_ch)
    hm = channels.get("harmony_math", empty_ch)
    hc = channels.get("harmony_code", empty_ch)
    hs = channels.get("harmony_sci_chat", empty_ch)

    composite = (
        round(float(overall["kl"]) + lambda_margin * float(overall["margin"]), 6)
        if (overall["kl"] is not None and overall["margin"] is not None)
        else None
    )
    return {
        "overall": overall,
        "channels": channels,
        "ctrl_clean_kl": ctrl_clean_kl,
        "ctrl_boundary_kl": ctrl_boundary_kl,
        "ctrl_tokens_eval": int(ctrl_clean_cnt),
        "ctrl_boundary_tokens_eval": int(ctrl_bound_cnt),
        "composite": composite,
        "fw_kl": fw["kl"],
        "fw_p50": fw["p50"],
        "fw_p90": fw["p90"],
        "fw_p99": fw["p99"],
        "fw_max": fw["max"],
        "fw_frac_gt1": fw["frac_gt1"],
        "fw_margin": fw["margin"],
        "beta_top10_fw": fw["beta_top10"],
        "stem_kl": st["kl"],
        "stem_p99": st["p99"],
        "beta_top10_stem": st["beta_top10"],
        "math_kl": hm["kl"],
        "code_kl": hc["kl"],
        "sci_kl": hs["kl"],
    }


@torch.no_grad()
def _eval_4domain(
    model: nn.Module,
    targets: Dict[str, torch.Tensor],
    slices: Dict[str, Sequence[int]],
    ctrl_ids: Sequence[int],
    device: torch.device,
    indices: Optional[Sequence[int]] = None,
    bs: int = 4,
    lambda_margin: float = 0.20,
    margin_cap: float = 2.0,
) -> Dict[str, Any]:
    model.eval()
    ids = targets["input_ids"]
    idx_list = list(range(ids.shape[0])) if indices is None else list(indices)
    ctrl_t = torch.tensor(list(ctrl_ids), dtype=torch.long, device=device) if ctrl_ids else None

    kl_map: Dict[int, float] = {}
    m_map: Dict[int, float] = {}
    fl_map: Dict[int, float] = {}
    ctrl_kl_sum = 0.0
    ctrl_tok_cnt = 0.0

    for pos in range(0, len(idx_list), bs):
        batch_idx = idx_list[pos : pos + bs]
        x = ids[batch_idx].to(device, non_blocking=True)
        logits = model(x)[:, :-1, :]
        t_idx = targets["top_idx"][batch_idx].to(device, dtype=torch.long, non_blocking=True)
        t_prob = targets["top_prob"][batch_idx].to(device, non_blocking=True)
        t_tail = targets["tail_prob"][batch_idx].to(device, non_blocking=True)
        next_tok = x[:, 1:]
        cm_batch = torch.isin(next_tok, ctrl_t) if ctrl_t is not None else None

        for bi, orig_i in enumerate(batch_idx):
            cm_i = cm_batch[bi : bi + 1] if cm_batch is not None else None
            _, kl_v, m_v, fl_v, ckl_v = _weighted_mopkl_loss_and_metrics(
                logits[bi : bi + 1],
                t_idx[bi : bi + 1],
                t_prob[bi : bi + 1],
                t_tail[bi : bi + 1],
                ctrl_mask=cm_i,
                ctrl_weight=1.0,
                lambda_margin=lambda_margin,
                margin_cap=margin_cap,
            )
            kl_map[orig_i] = float(kl_v.item())
            m_map[orig_i] = float(m_v.item())
            fl_map[orig_i] = 100.0 * float(fl_v.item())
            if cm_i is not None:
                c_cnt = float(cm_i.sum().item())
                if c_cnt > 0:
                    ctrl_kl_sum += float(ckl_v.item()) * c_cnt
                    ctrl_tok_cnt += c_cnt

    def _agg(vmap: Dict[int, float], digits: int) -> Dict[str, float]:
        vals = [vmap[i] for i in idx_list]
        d = {"overall": round(float(np.mean(vals)), digits)}
        for k, (a, b) in slices.items():
            dv = [vmap[i] for i in idx_list if a <= i < b]
            if dv:
                d[k] = round(float(np.mean(dv)), digits)
        return d

    kl_d = _agg(kl_map, 6)
    kl_d["jinja_ctrl"] = round(ctrl_kl_sum / max(ctrl_tok_cnt, 1.0), 6) if ctrl_tok_cnt > 0 else 0.0
    m_d = _agg(m_map, 6)
    fl_d = _agg(fl_map, 3)
    comp = round(kl_d["overall"] + lambda_margin * m_d["overall"], 6)
    return {
        "kl": kl_d,
        "margin": m_d,
        "flip_pct": fl_d,
        "composite": comp,
        "ctrl_tokens_eval": int(ctrl_tok_cnt),
    }


# ---------------------------------------------------------------------------
# 1. GATE 0: Surgical 3-Way Diagnostic (Unsloth vs Stage 3 vs Stage 4 on MATH-64 + Jinja Ctrl KL)
# ---------------------------------------------------------------------------

def cmd_gate0(args: argparse.Namespace) -> None:
    t0 = time.time()
    out_dir = Path(args.out)
    cache_dir = Path(args.cache)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    benches = _load_eval_benchmarks(cache_dir)
    n_math = int(args.n_math)
    math_sub = benches["math500"][:n_math]

    arms = [
        ("unsloth", Path(args.unsloth_gguf)),
        ("stage3", Path(args.stage3_gguf)),
        ("stage4", Path(args.stage4_gguf)),
    ]
    math_res: Dict[str, Dict[str, Any]] = {}
    sample_jinja_seqs: List[List[int]] = []
    ctrl_ids: List[int] = []

    for idx, (label, path) in enumerate(arms):
        port = 18940 + idx
        srv, log_path = _start_llama_server(path, port=port, ctx_size=2048, parallel=32, reasoning_effort="low")
        try:
            r = _eval_math_subset(port, math_sub, max_tokens=1024, concurrency=32)
            # On Unsloth arm, also capture 12 native Jinja MATH token streams in parallel for exact control-token KL probe!
            if label == "unsloth":
                bos_id = _get_bos_id(port)
                p_strs = [
                    _apply_template_server(
                        port,
                        f"Solve the following math problem step by step and put your final answer in \\boxed{{}}.\n\n{row['problem']}",
                        reasoning_effort="low",
                    )
                    for row in math_sub[:12]
                ]
                with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
                    cap_res = list(
                        ex.map(
                            lambda ps: _complete_tokens_one(port, ps, n_predict=700, temperature=0.0, top_p=1.0, top_k=1, bos_id=bos_id),
                            p_strs,
                        )
                    )
                for idx_c, (pt, gt, _cnt) in enumerate(cap_res):
                    if not ctrl_ids:
                        ctrl_ids = _discover_ctrl_token_ids(port, p_strs[idx_c], gt, gguf_path=path)
                        print(f"[gate0] BOS={bos_id} | Jinja prompt prefix={p_strs[idx_c][:140]!r}", flush=True)
                        print(f"[gate0] Discovered Jinja control token IDs ({len(ctrl_ids)}): {ctrl_ids[:30]}", flush=True)
                    seq = (pt + gt)[:1024]
                    if len(seq) >= 64:
                        if len(seq) < 1024:
                            seq = seq + [seq[-1]] * (1024 - len(seq))
                        sample_jinja_seqs.append(seq)
        except Exception:
            _stop_llama_server(srv, log_path, dump_tail=True)
            raise
        else:
            _stop_llama_server(srv, log_path, dump_tail=False)

        math_res[label] = r
        print(
            f"[gate0:{label}] MATH-{n_math}: {r['ok']}/{r['n']} ({r['pct']:.2f}%) | "
            f"mean_tok={r['mean_tokens']} p90={r['p90_tokens']} trunc1024={r['n_truncated_1024']} "
            f"no_boxed={r['n_no_boxed']} tok/s={r['tok_per_s']} wall={r['wall_s']}s",
            flush=True,
        )

    # Paired forensic analysis: how many Stage 4 losses vs Unsloth were truncated?
    u_f, s3_f, s4_f = math_res["unsloth"]["flags"], math_res["stage3"]["flags"], math_res["stage4"]["flags"]
    u_t, s3_t, s4_t = math_res["unsloth"]["tokens_per_item"], math_res["stage3"]["tokens_per_item"], math_res["stage4"]["tokens_per_item"]
    s4_lost_vs_u = [i for i in range(n_math) if u_f[i] and not s4_f[i]]
    s4_won_vs_u = [i for i in range(n_math) if s4_f[i] and not u_f[i]]
    s4_lost_trunc = [i for i in s4_lost_vs_u if s4_t[i] >= 1020]
    s3_lost_vs_u = [i for i in range(n_math) if u_f[i] and not s3_f[i]]
    s3_won_vs_u = [i for i in range(n_math) if s3_f[i] and not u_f[i]]
    s3_lost_trunc = [i for i in s3_lost_vs_u if s3_t[i] >= 1020]

    # Measure exact BF16 Teacher KL on the 12 native Jinja sequences (overall + special control tokens!)
    bf16_path = _download_cached(BF16_REPO, BF16_FILE, cache_dir)
    ids_j = torch.tensor(sample_jinja_seqs, dtype=torch.long)
    topk = 128
    teacher = MuseGlimmerGGUFModel(bf16_path, device=device, trainable=False)
    n_j = ids_j.shape[0]
    top_idx = torch.empty((n_j, 1023, topk), dtype=torch.int32)
    top_prob = torch.empty((n_j, 1023, topk), dtype=torch.float16)
    tail_prob = torch.empty((n_j, 1023), dtype=torch.float16)
    with torch.no_grad():
        for i in range(0, n_j, 4):
            logits = teacher(ids_j[i : i + 4].to(device))[:, :-1, :]
            probs = F.softmax(logits.float(), dim=-1)
            tv, ti = torch.topk(probs, k=topk, dim=-1)
            top_idx[i : i + 4] = ti.to(torch.int32).cpu()
            top_prob[i : i + 4] = tv.to(torch.float16).cpu()
            tail_prob[i : i + 4] = (1.0 - tv.sum(dim=-1)).clamp_min(1e-7).to(torch.float16).cpu()
    del teacher
    gc.collect()
    torch.cuda.empty_cache()

    jinja_targets = {"input_ids": ids_j, "top_idx": top_idx, "top_prob": top_prob, "tail_prob": tail_prob}
    jinja_kl_res: Dict[str, Any] = {}
    for label, path in arms:
        m = MuseGlimmerGGUFModel(path, device=device, trainable=False)
        res_j = _eval_4domain(m, jinja_targets, {"jinja_math": [0, n_j]}, ctrl_ids, device=device, bs=4)
        jinja_kl_res[label] = res_j
        del m
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[gate0:{label}] JINJA_KL: overall={res_j['kl']['overall']:.6f} ctrl={res_j['kl']['jinja_ctrl']:.6f} flip={res_j['flip_pct']['overall']:.3f}%", flush=True)

    # Strip per-item arrays from summary printout cleanly while storing everything in JSON
    compact_math = {k: {mk: mv for mk, mv in v.items() if mk not in ("flags", "tokens_per_item", "texts")} for k, v in math_res.items()}
    forensics = {
        "s4_vs_unsloth": {"won": len(s4_won_vs_u), "lost": len(s4_lost_vs_u), "lost_truncated_1024": len(s4_lost_trunc)},
        "s3_vs_unsloth": {"won": len(s3_won_vs_u), "lost": len(s3_lost_vs_u), "lost_truncated_1024": len(s3_lost_trunc)},
        "s4_mean_tok_ratio_vs_u": round(math_res["stage4"]["mean_tokens"] / max(1.0, math_res["unsloth"]["mean_tokens"]), 4),
        "s3_mean_tok_ratio_vs_u": round(math_res["stage3"]["mean_tokens"] / max(1.0, math_res["unsloth"]["mean_tokens"]), 4),
        "s4_tok_s_ratio_vs_u": round(math_res["stage4"]["tok_per_s"] / max(1.0, math_res["unsloth"]["tok_per_s"]), 4),
        "s3_tok_s_ratio_vs_u": round(math_res["stage3"]["tok_per_s"] / max(1.0, math_res["unsloth"]["tok_per_s"]), 4),
        "s4_ctrl_kl_vs_u_pct": round(
            100.0 * (jinja_kl_res["stage4"]["kl"]["jinja_ctrl"] - jinja_kl_res["unsloth"]["kl"]["jinja_ctrl"])
            / max(1e-9, jinja_kl_res["unsloth"]["kl"]["jinja_ctrl"]),
            2,
        ),
        "s3_ctrl_kl_vs_u_pct": round(
            100.0 * (jinja_kl_res["stage3"]["kl"]["jinja_ctrl"] - jinja_kl_res["unsloth"]["kl"]["jinja_ctrl"])
            / max(1e-9, jinja_kl_res["unsloth"]["kl"]["jinja_ctrl"]),
            2,
        ),
    }

    summary = {
        "stage": "sprint_gate0",
        "n_math": n_math,
        "ctrl_ids": ctrl_ids,
        "math_summary": compact_math,
        "jinja_kl": jinja_kl_res,
        "forensics": forensics,
        "wall_s": round(time.time() - t0, 2),
    }
    (out_dir / "gate0_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[gate0] DONE in {summary['wall_s']}s | FORENSICS={json.dumps(forensics)}", flush=True)


# ---------------------------------------------------------------------------
# 2. JINJA-PREP: Native Jinja Self-Rollouts + 50% FineWeb + 4-Domain Teacher Targets
# ---------------------------------------------------------------------------

def cmd_jinja_prep(args: argparse.Namespace) -> None:
    t0 = time.time()
    out_dir = Path(args.out)
    cache_dir = Path(args.cache)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    bf16_path = _download_cached(BF16_REPO, BF16_FILE, cache_dir)
    unsloth_path = _download_cached(UNSLOTH_REPO, UNSLOTH_FILE, cache_dir)
    benches = _load_eval_benchmarks(cache_dir)
    forbidden = (
        {_norm_text(r["problem"]) for r in benches["math500"]}
        | {_norm_text(r["prompt"]) for r in benches["humaneval"]}
        | {_norm_text(r["question"]) for r in benches["mmlu_pro_stem"]}
        | {_norm_text(r["question"]) for r in benches["gsm8k"]}
        | {_norm_text(r["prompt"]) for r in benches["json200"]}
    )

    from datasets import load_dataset

    prompts_by_dom: Dict[str, List[str]] = {"code": [], "math": [], "science": [], "instruct": []}

    def _add(dom: str, cands: Sequence[str], target: int) -> None:
        for p in cands:
            if _norm_text(p) not in forbidden:
                prompts_by_dom[dom].append(p)
                if len(prompts_by_dom[dom]) >= target:
                    break

    ds_mbpp = load_dataset("google-research-datasets/mbpp", "full", split="train")
    _add("code", [f"Write a clean, correct Python function to solve this task. Include edge-case handling.\n\n{r.get('text') or r.get('prompt')}" for r in ds_mbpp], 96)

    ds_gsm = load_dataset("openai/gsm8k", "main", split="train")
    _add("math", [f"Solve the following math problem step by step and put your final answer in \\boxed{{}}.\n\n{r['question']}" for r in ds_gsm.select(range(500))], 104)

    ds_sciq = load_dataset("allenai/sciq", split="train")
    _add("science", [
        f"Solve this multiple-choice science question carefully. End your response with 'Answer: <LETTER>'.\n\n{r['question']}\n\nA) {r['correct_answer']}\nB) {r['distractor1']}\nC) {r['distractor2']}\nD) {r['distractor3']}"
        for r in ds_sciq.select(range(500))
    ], 72)

    ds_alp = load_dataset("yahma/alpaca-cleaned", split="train")
    _add("instruct", [
        (f"{r['instruction']}\n\nInput:\n{r['input']}" if r.get("input") else str(r["instruction"]))
        for r in ds_alp.select(range(500))
    ], 48)

    fw_p = cache_dir / "fineweb_edu_1500.json"
    if fw_p.exists():
        fw_texts = json.loads(fw_p.read_text())
    else:
        ds_fw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        fw_texts = [str(r["text"]) for _, r in zip(range(1500), ds_fw)]
        fw_p.write_text(json.dumps(fw_texts))

    seq_len = int(args.seq_len)
    all_jobs = [(dom, p) for dom in ("code", "math", "science", "instruct") for p in prompts_by_dom[dom]]
    print(f"[jinja-prep] Generating {len(all_jobs)} native --jinja reasoning_effort=low BF16 rollouts...", flush=True)

    t_roll = time.time()
    srv, log_path = _start_llama_server(bf16_path, port=18950, ctx_size=2048, parallel=32, reasoning_effort="low")
    dom_toks: Dict[str, List[int]] = {"code": [], "math": [], "science": [], "instruct": [], "fineweb": []}
    ctrl_ids: List[int] = []
    try:
        bos_id = _get_bos_id(18950)
        # Render exact native Jinja prompts first
        rendered = [(dom, _apply_template_server(18950, p, reasoning_effort="low")) for dom, p in all_jobs]

        def _run_one(item: Tuple[str, str]) -> Tuple[str, List[int], List[int]]:
            dom, p_str = item
            pt, gt, _ = _complete_tokens_one(18950, p_str, n_predict=640, temperature=0.6, top_p=0.95, top_k=64, bos_id=bos_id)
            return dom, pt, gt

        with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
            results_roll = list(ex.map(_run_one, rendered))

        all_obs_special: set[int] = set()
        for idx_r, (dom, pt, gt) in enumerate(results_roll):
            for t in pt:
                if t >= 200000:
                    all_obs_special.add(t)
            for t in gt:
                if t >= 200000:
                    all_obs_special.add(t)
            dom_toks[dom].extend(pt)
            dom_toks[dom].extend(gt)
        ctrl_ids = _discover_ctrl_token_ids(18950, rendered[0][1], results_roll[0][2], gguf_path=bf16_path, extra_toks=sorted(all_obs_special))
        print(f"[jinja-prep] BOS={bos_id} | Native Jinja sample prefix: {rendered[0][1][:180]!r}", flush=True)
        print(f"[jinja-prep] Discovered Harmony control token IDs ({len(ctrl_ids)}): {ctrl_ids[:40]}", flush=True)

        for txt in fw_texts[200:]:
            dom_toks["fineweb"].extend(_tokenize_server(18950, txt, add_special=True))
            if len(dom_toks["fineweb"]) > 420_000:
                break
    except Exception:
        _stop_llama_server(srv, log_path, dump_tail=True)
        raise
    else:
        _stop_llama_server(srv, log_path, dump_tail=False)

    print(
        f"[jinja-prep] Rollouts+tok done in {time.time()-t_roll:.1f}s: "
        + ", ".join(f"{k}={len(v)}" for k, v in dom_toks.items()),
        flush=True,
    )

    def _slice(toks: List[int], k: int, from_end: bool = False) -> List[List[int]]:
        n_av = len(toks) // seq_len
        chunks = [toks[i * seq_len : (i + 1) * seq_len] for i in range(n_av)]
        return chunks[-k:] if from_end else chunks[:k]

    # Strictly disjoint 64-seq 4-domain val (tail slices!)
    val_fw = _slice(dom_toks["fineweb"], 20, from_end=True)
    val_cd = _slice(dom_toks["code"], 16, from_end=True)
    val_ma = _slice(dom_toks["math"], 16, from_end=True)
    val_sc = _slice(dom_toks["science"] + dom_toks["instruct"], 12, from_end=True)
    val_seqs = val_fw + val_cd + val_ma + val_sc
    val_slices = {
        "fineweb": [0, len(val_fw)],
        "jinja_code": [len(val_fw), len(val_fw) + len(val_cd)],
        "jinja_math": [len(val_fw) + len(val_cd), len(val_fw) + len(val_cd) + len(val_ma)],
        "jinja_sci": [len(val_fw) + len(val_cd) + len(val_ma), len(val_seqs)],
    }

    # Strictly disjoint head slices for training (50% FineWeb + 50% native Jinja multi-domain!)
    fw_head = dom_toks["fineweb"][: max(0, len(dom_toks["fineweb"]) - len(val_fw) * seq_len)]
    cd_head = dom_toks["code"][: max(0, len(dom_toks["code"]) - len(val_cd) * seq_len)]
    ma_head = dom_toks["math"][: max(0, len(dom_toks["math"]) - len(val_ma) * seq_len)]
    sc_all = dom_toks["science"] + dom_toks["instruct"]
    sc_head = sc_all[: max(0, len(sc_all) - len(val_sc) * seq_len)]

    tr_cd = _slice(cd_head, 200)
    tr_ma = _slice(ma_head, 200)
    tr_sc = _slice(sc_head, 200)
    jinja_pool: List[List[int]] = []
    for i in range(max(len(tr_cd), len(tr_ma), len(tr_sc))):
        if i < len(tr_ma):
            jinja_pool.append(tr_ma[i])
        if i < len(tr_cd):
            jinja_pool.append(tr_cd[i])
        if i < len(tr_sc):
            jinja_pool.append(tr_sc[i])

    n_train = int(args.cal_seqs)
    tr_jinja = jinja_pool[: n_train // 2]
    tr_fw = _slice(fw_head, n_train - len(tr_jinja))
    train_seqs: List[List[int]] = []
    for i in range(max(len(tr_fw), len(tr_jinja))):
        if i < len(tr_fw):
            train_seqs.append(tr_fw[i])
        if i < len(tr_jinja):
            train_seqs.append(tr_jinja[i])
    train_seqs = train_seqs[:n_train]
    print(f"[jinja-prep] Built train_seqs={len(train_seqs)} (fw={len(tr_fw)}, jinja={len(tr_jinja)}) val_seqs={len(val_seqs)} slices={val_slices}", flush=True)

    # Extract BF16 Teacher Top-128+Tail targets
    t_teach = time.time()
    teacher = MuseGlimmerGGUFModel(bf16_path, device=device, trainable=False)
    topk = 128

    @torch.no_grad()
    def _extract(seqs: List[List[int]], bs: int = 6) -> Dict[str, torch.Tensor]:
        n = len(seqs)
        ids_all = torch.tensor(seqs, dtype=torch.long)
        t_idx = torch.empty((n, seq_len - 1, topk), dtype=torch.int32)
        t_prob = torch.empty((n, seq_len - 1, topk), dtype=torch.float16)
        t_tail = torch.empty((n, seq_len - 1), dtype=torch.float16)
        for i in range(0, n, bs):
            logits = teacher(ids_all[i : i + bs].to(device))[:, :-1, :]
            probs = F.softmax(logits.float(), dim=-1)
            tv, ti = torch.topk(probs, k=topk, dim=-1)
            t_idx[i : i + bs] = ti.to(torch.int32).cpu()
            t_prob[i : i + bs] = tv.to(torch.float16).cpu()
            t_tail[i : i + bs] = (1.0 - tv.sum(dim=-1)).clamp_min(1e-7).to(torch.float16).cpu()
        return {"input_ids": ids_all, "top_idx": t_idx, "top_prob": t_prob, "tail_prob": t_tail}

    train_t = _extract(train_seqs, bs=6)
    val_t = _extract(val_seqs, bs=6)
    del teacher
    gc.collect()
    torch.cuda.empty_cache()

    torch.save(train_t, out_dir / "teacher_train_jinja.pt")
    torch.save({"val": val_t, "slices": val_slices, "ctrl_ids": ctrl_ids}, out_dir / "teacher_val_jinja_64.pt")

    # Measure 3-way 5-channel Harmony+FineWeb diagnostic: Unsloth vs Stage 3 vs Stage 4!
    diag_arms: Dict[str, Any] = {}
    arm_paths = [
        ("unsloth", unsloth_path),
        ("stage3", Path("/results/nagi_apex_pareto_v1/stage3/Muse-Glimmer-1.5-30B-Nagi-Apex-Stage3.gguf")),
        ("stage4", Path("/results/nagi_apex_postrco_v1/Muse-Glimmer-1.5-30B-Nagi-Apex-IQ2_XS.gguf")),
    ]
    for alabel, apath in arm_paths:
        if not apath.exists():
            continue
        am = MuseGlimmerGGUFModel(apath, device=device, trainable=False)
        av = _eval_4domain(am, val_t, val_slices, ctrl_ids, device=device, bs=4)
        diag_arms[alabel] = av
        del am
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[jinja-prep] {alabel.upper()} 5-CHANNEL VAL64: {av}", flush=True)
    u_val = diag_arms["unsloth"]

    summary = {
        "stage": "jinja_prep",
        "bf16_path": str(bf16_path),
        "unsloth_path": str(unsloth_path),
        "train_seqs": len(train_seqs),
        "val_seqs": len(val_seqs),
        "val_slices": val_slices,
        "ctrl_ids": ctrl_ids,
        "unsloth_val_64": u_val,
        "three_way_val_64": diag_arms,
        "timings_s": {"rollouts": round(time.time() - t_roll, 2), "teacher": round(time.time() - t_teach, 2), "wall": round(time.time() - t0, 2)},
    }
    (out_dir / "jinja_prep_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[jinja-prep] DONE in {summary['timings_s']['wall']}s!", flush=True)


# ---------------------------------------------------------------------------
# 3. JINJA-POSTRCO: 4-Domain Pareto Post-RCO with 2.0x Special Control-Token Protection
# ---------------------------------------------------------------------------

def cmd_jinja_postrco(args: argparse.Namespace) -> None:
    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    out_dir = Path(args.out)
    prep_dir = Path(args.prep_dir)
    src_gguf = Path(args.src_gguf)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    prep_meta = json.loads((prep_dir / "jinja_prep_summary.json").read_text())
    train_t = torch.load(prep_dir / "teacher_train_jinja.pt", map_location="cpu", weights_only=True)
    vb = torch.load(prep_dir / "teacher_val_jinja_64.pt", map_location="cpu", weights_only=True)
    val_t, val_slices, ctrl_ids = vb["val"], vb["slices"], vb["ctrl_ids"]
    ctrl_t = torch.tensor(ctrl_ids, dtype=torch.long, device=device)

    lambda_margin = float(args.lambda_margin)
    margin_cap = float(args.margin_cap)
    ctrl_weight = float(args.ctrl_weight)
    rkl_weight = float(getattr(args, "rkl_weight", 0.0))
    freeze_output_norm = bool(getattr(args, "freeze_output_norm", False))

    model = MuseGlimmerGGUFModel(
        src_gguf, device=device, trainable=True, train_lmhead_subscales=True, bottleneck_mode=True, train_lattice_codes=False
    )
    model.gradient_checkpointing = True

    init_val = _eval_4domain(model, val_t, val_slices, ctrl_ids, device=device, bs=4, lambda_margin=lambda_margin, margin_cap=margin_cap)
    print(f"[jinja-postrco] INIT ({src_gguf.name}, rkl_w={rkl_weight}, freeze_out_norm={freeze_output_norm}) val64={init_val}", flush=True)

    scale_params, norm_params, iq_sub_mods = _partition_postrco_params(
        model, freeze_output_norm=freeze_output_norm
    )

    opt = torch.optim.AdamW(
        [{"params": scale_params, "lr": args.lr_scale, "weight_decay": 0.0},
         {"params": norm_params, "lr": args.lr_norm, "weight_decay": 0.0}],
        betas=(0.9, 0.98), eps=1e-6,
    )

    total_steps = int(args.steps)
    polish_steps = int(args.polish_steps)
    grad_accum = int(args.grad_accum)
    n_train = train_t["input_ids"].shape[0]
    rng = np.random.default_rng(2026)
    perm = rng.permutation(n_train)
    cursor = 0

    def _next_batch(k: int) -> List[int]:
        nonlocal cursor, perm
        out_i = []
        for _ in range(k):
            if cursor >= n_train:
                perm = rng.permutation(n_train)
                cursor = 0
            out_i.append(int(perm[cursor]))
            cursor += 1
        return out_i

    def _snap() -> Dict[str, torch.Tensor]:
        return {k: p.detach().cpu().clone() for k, p in model.named_parameters()}

    def _restore(sn: Dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            for k, p in model.named_parameters():
                if k in sn:
                    p.copy_(sn[k].to(device))

    fast_val_idxs = []
    for a, b in val_slices.values():
        fast_val_idxs.extend(list(range(a, min(b, a + 3))))

    def _polyak_sub_sweep(cur_step: int) -> int:
        if not iq_sub_mods:
            return 0
        t_sw = time.time()
        opt.zero_grad(set_to_none=True)
        g_acc: Dict[str, torch.Tensor] = {}
        handles = []
        for nm, mod in iq_sub_mods:
            mod.ls.requires_grad_(True)
            buf = torch.zeros_like(mod.ls, dtype=torch.bfloat16)
            g_acc[nm] = buf

            def _mk(b_t: torch.Tensor):
                def _hk(param: torch.Tensor) -> None:
                    if param.grad is not None:
                        b_t.add_(param.grad.to(torch.bfloat16))
                        param.grad = None
                return _hk

            handles.append(mod.ls.register_post_accumulate_grad_hook(_mk(buf)))

        sw_idxs = _next_batch(int(args.sweep_seqs))
        n_chunks = max(1, (len(sw_idxs) + 1) // 2)
        loss_sw = 0.0
        for si in range(0, len(sw_idxs), 2):
            bi = sw_idxs[si : si + 2]
            x = train_t["input_ids"][bi].to(device)
            logits = model(x)[:, :-1, :]
            t_idx_b = train_t["top_idx"][bi].to(device, dtype=torch.long)
            _, cm = _build_ctrl_boundary_mask(x[:, 1:], t_idx_b, ctrl_t)
            tot, _, _, _, _ = _weighted_mopkl_loss_and_metrics(
                logits,
                t_idx_b,
                train_t["top_prob"][bi].to(device),
                train_t["tail_prob"][bi].to(device),
                ctrl_mask=cm, ctrl_weight=ctrl_weight, lambda_margin=lambda_margin, margin_cap=margin_cap, rkl_weight=rkl_weight,
            )
            (tot / n_chunks).backward()
            loss_sw += float(tot.item()) / n_chunks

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
        torch.cuda.empty_cache()

        vb_d = _eval_4domain(model, val_t, val_slices, ctrl_ids, device=device, indices=fast_val_idxs, bs=4, lambda_margin=lambda_margin, margin_cap=margin_cap)
        model.train()
        for mult in (1.0, 0.33, 0.10):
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
            va_d = _eval_4domain(model, val_t, val_slices, ctrl_ids, device=device, indices=fast_val_idxs, bs=4, lambda_margin=lambda_margin, margin_cap=margin_cap)
            model.train()
            if (
                va_d["composite"] < vb_d["composite"]
                and va_d["kl"]["fineweb"] <= vb_d["kl"]["fineweb"] + 0.00015
                and va_d["kl"]["jinja_ctrl"] <= vb_d["kl"]["jinja_ctrl"] + 0.0005
            ):
                print(
                    f"[polyak-sub] step={cur_step} ACCEPTED flips={fl_try} alpha={alpha_try:.3f} "
                    f"comp {vb_d['composite']:.6f}->{va_d['composite']:.6f} ctrl {vb_d['kl']['jinja_ctrl']:.5f}->{va_d['kl']['jinja_ctrl']:.5f} ({time.time()-t_sw:.1f}s)",
                    flush=True,
                )
                return fl_try
            for mod, rb in rbs:
                rollback_subscale_flips(mod, rb)
            print(f"[polyak-sub] step={cur_step} backtrack alpha={alpha_try:.3f} flips={fl_try}", flush=True)
        return 0

    best_score = init_val["composite"]
    best_fw = init_val["kl"]["fineweb"]
    best_ctrl = init_val["kl"]["jinja_ctrl"]
    best_step = 0
    best_snap = _snap()
    history = [{"step": 0, "val64": init_val}]
    total_sub_flips = 0
    sweep_steps = {30, 60} if total_steps >= 60 else set()

    model.train()
    for step in range(1, total_steps + polish_steps + 1):
        in_polish = step > total_steps
        if not in_polish:
            lr_mult = step / 8.0 if step <= 8 else 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (step - 8) / max(1, total_steps - 8)))
        else:
            lr_mult = 0.15 * 0.5 * (1.0 + math.cos(math.pi * (step - total_steps) / max(1, polish_steps)))
        opt.param_groups[0]["lr"] = args.lr_scale * lr_mult
        opt.param_groups[1]["lr"] = args.lr_norm * lr_mult
        opt.zero_grad(set_to_none=True)

        kl_acc = 0.0
        step_idxs = _next_batch(grad_accum)
        n_mb = max(1, (len(step_idxs) + 1) // 2)
        for bi_s in range(0, len(step_idxs), 2):
            bi = step_idxs[bi_s : bi_s + 2]
            x = train_t["input_ids"][bi].to(device)
            logits = model(x)[:, :-1, :]
            t_idx_b = train_t["top_idx"][bi].to(device, dtype=torch.long)
            _, cm = _build_ctrl_boundary_mask(x[:, 1:], t_idx_b, ctrl_t)
            tot, kl_v, _, _, _ = _weighted_mopkl_loss_and_metrics(
                logits,
                t_idx_b,
                train_t["top_prob"][bi].to(device),
                train_t["tail_prob"][bi].to(device),
                ctrl_mask=cm, ctrl_weight=ctrl_weight, lambda_margin=lambda_margin, margin_cap=margin_cap, rkl_weight=rkl_weight,
            )
            (tot / n_mb).backward()
            kl_acc += float(kl_v.item()) / n_mb

        torch.nn.utils.clip_grad_norm_(scale_params + norm_params, max_norm=1.0)
        opt.step()
        with torch.no_grad():
            for mod in model.gguf_linear_map.values():
                mod.d_mult.clamp_(0.5, 2.0)
                if hasattr(mod, "dmin_mult"):
                    mod.dmin_mult.clamp_(0.5, 2.0)

        if step in sweep_steps:
            total_sub_flips += _polyak_sub_sweep(step)

        if step % 20 == 0 or step == total_steps + polish_steps:
            vm = _eval_4domain(model, val_t, val_slices, ctrl_ids, device=device, bs=4, lambda_margin=lambda_margin, margin_cap=margin_cap)
            model.train()
            history.append({"step": step, "train_kl": round(kl_acc, 6), "val64": vm, "cum_sub_flips": total_sub_flips})
            print(f"[jinja-postrco] step={step}/{total_steps+polish_steps} train_kl={kl_acc:.5f} val64={vm}", flush=True)
            fw_ok = vm["kl"]["fineweb"] <= init_val["kl"]["fineweb"] + 0.00015 and vm["kl"]["fineweb"] <= best_fw + 0.00035
            ctrl_ok = vm["kl"]["jinja_ctrl"] <= init_val["kl"]["jinja_ctrl"] + 0.0005 and vm["kl"]["jinja_ctrl"] <= best_ctrl + 0.0015
            margin_ok = vm["margin"]["overall"] <= init_val["margin"]["overall"] + 0.002
            if vm["composite"] < best_score and fw_ok and ctrl_ok and margin_ok:
                best_score = vm["composite"]
                best_fw = min(best_fw, vm["kl"]["fineweb"])
                best_ctrl = min(best_ctrl, vm["kl"]["jinja_ctrl"])
                best_step = step
                best_snap = _snap()
            if vm["kl"]["overall"] > max(1.5 * init_val["kl"]["overall"], init_val["kl"]["overall"] + 0.03):
                raise RuntimeError(f"Fail-fast divergence at step {step}: {vm}")

    _restore(best_snap)
    final_val = _eval_4domain(model, val_t, val_slices, ctrl_ids, device=device, bs=4, lambda_margin=lambda_margin, margin_cap=margin_cap)
    dst_gguf = out_dir / (args.dst_name or "Muse-Glimmer-1.5-30B-Nagi-Apex-IQ2_XS.gguf")
    patched = model.export_patched_tensors()
    p_stats = patch_gguf_inplace(src_gguf, dst_gguf, patched)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    verify_res = _verify_pytorch_vs_llamacpp(dst_gguf, device=device, port=18952)
    smoke = _smoke_test_llama_server(dst_gguf, port=18953)

    # Immediate MATH-64 canary check (50s!) to confirm zero length/truncation inflation BEFORE 4-shard eval!
    benches = _load_eval_benchmarks(Path(args.cache))
    srv, log_path = _start_llama_server(dst_gguf, port=18954, ctx_size=2048, parallel=32, reasoning_effort="low")
    try:
        m64 = _eval_math_subset(18954, benches["math500"][:64], max_tokens=1024, concurrency=32)
    except Exception:
        _stop_llama_server(srv, log_path, dump_tail=True)
        raise
    else:
        _stop_llama_server(srv, log_path, dump_tail=False)
    m64_compact = {k: v for k, v in m64.items() if k not in ("flags", "tokens_per_item")}
    print(f"[jinja-postrco] LIVE MATH-64 CANARY: {m64_compact}", flush=True)

    u_val = prep_meta["unsloth_val_64"]
    strict_4dom = all(final_val["kl"][k] < u_val["kl"][k] for k in ("fineweb", "jinja_code", "jinja_math", "jinja_sci", "jinja_ctrl")) and (
        final_val["flip_pct"]["overall"] < u_val["flip_pct"]["overall"]
    )
    summary = {
        "stage": "jinja_post_rco",
        "dst_gguf": str(dst_gguf),
        "best_step": best_step,
        "total_sub_flips": total_sub_flips,
        "init_val64": init_val,
        "final_val64": final_val,
        "unsloth_val64": u_val,
        "strict_pareto_all_domains_and_ctrl": strict_4dom,
        "math64_canary": m64_compact,
        "patch_stats": p_stats,
        "verify_logits": verify_res,
        "smoke": smoke,
        "history": history,
        "wall_s": round(time.time() - t0, 2),
    }
    (out_dir / "jinja_postrco_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[jinja-postrco] DONE in {summary['wall_s']}s | strict_4dom={strict_4dom} | MATH-64={m64_compact['pct']}% (trunc={m64_compact['n_truncated_1024']}, mean_tok={m64_compact['mean_tokens']})", flush=True)


# ---------------------------------------------------------------------------
# 4. EVAL-SHARD: 4x Parallel Stock llama-server Greedy Evaluator (~4.3 min wall!)
# ---------------------------------------------------------------------------

def cmd_eval_shard(args: argparse.Namespace) -> None:
    t0 = time.time()
    out_dir = Path(args.out)
    cache_dir = Path(args.cache)
    out_dir.mkdir(parents=True, exist_ok=True)
    gguf_path = Path(args.gguf)
    shard = str(args.shard)
    benches = _load_eval_benchmarks(cache_dir)

    par = int(getattr(args, "parallel", 32) or 32)
    port = 18960
    srv, log_path = _start_llama_server(gguf_path, port=port, ctx_size=2048, parallel=par, reasoning_effort=args.reasoning_effort)
    res: Dict[str, Any] = {
        "shard": shard,
        "gguf": gguf_path.name,
        "bytes": gguf_path.stat().st_size,
        "gib": round(gguf_path.stat().st_size / (1024**3), 4),
        "parallel": par,
    }
    all_texts: List[str] = []
    all_nt: List[int] = []
    try:
        if shard in ("math_a", "math_b", "math_tail", "math500"):
            rows = (
                benches["math500"][:250] if shard == "math_a"
                else (benches["math500"][250:500] if shard == "math_b"
                      else (benches["math500"][128:500] if shard == "math_tail" else benches["math500"]))
            )
            ts = time.time()
            prompts = [f"Solve the following math problem step by step and put your final answer in \\boxed{{}}.\n\n{r['problem']}" for r in rows]
            cs, rs, nts = [], [], []
            chunk = 250
            for ci in range(0, len(prompts), chunk):
                c_b, r_b, nt_b = _chat_batch(port, prompts[ci : ci + chunk], max_tokens=1024, concurrency=par, temperature=0.0)
                cs.extend(c_b)
                rs.extend(r_b)
                nts.extend(nt_b)
                if len(prompts) > chunk and ci == 0:
                    ok_h = sum(1 for c, r, row in zip(cs, rs, rows[: len(cs)]) if (extract_math_boxed(c) or extract_math_boxed(r)) == extract_math_boxed(f"\\boxed{{{row['answer']}}}"))
                    tr_h = sum(1 for nt in nts if nt >= 1020)
                    (out_dir / f"shard_{shard}_partial.json").write_text(json.dumps({
                        "task": shard, "done": len(cs), "ok": ok_h, "pct": round(100.0 * ok_h / len(cs), 2),
                        "n_truncated": tr_h, "mean_tokens": round(float(np.mean(nts)), 2), "elapsed_s": round(time.time() - ts, 2),
                    }, indent=2))
                    print(f"[eval-shard:{shard}] halfway {ok_h}/{len(cs)} ({100.0*ok_h/len(cs):.2f}%) trunc={tr_h} mean_tok={np.mean(nts):.2f} in {time.time()-ts:.1f}s", flush=True)
            ok = sum(1 for c, r, row in zip(cs, rs, rows) if (extract_math_boxed(c) or extract_math_boxed(r)) == extract_math_boxed(f"\\boxed{{{row['answer']}}}"))
            n_trunc = sum(1 for nt in nts if nt >= 1020)
            res.update({
                "task": shard, "ok": ok, "total": len(rows), "pct": round(100.0 * ok / len(rows), 2),
                "n_truncated": n_trunc, "mean_tokens": round(float(np.mean(nts)), 2), "task_s": round(time.time() - ts, 2),
            })
            all_texts.extend(cs)
            all_nt.extend(nts)
            print(f"[eval-shard:{shard}] {ok}/{len(rows)} ({res['pct']}%) trunc={n_trunc} mean_tok={res['mean_tokens']} in {res['task_s']}s", flush=True)

        elif shard in ("he_json", "he_mmlu_json"):
            ts = time.time()
            he_rows = benches["humaneval"]
            he_p = [f"Complete the following Python function. Return only valid Python code inside a ```python``` block.\n\n```python\n{r['prompt']}\n```" for r in he_rows]
            hc, _, hnt = _chat_batch(port, he_p, max_tokens=768, concurrency=par, temperature=0.0)
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                he_flags = list(ex.map(lambda a: _grade_humaneval_one(*a), [(r["prompt"], c, r["test"], r["entry_point"]) for r, c in zip(he_rows, hc)]))
            he_ok = sum(1 for f in he_flags if f)
            he_s = round(time.time() - ts, 2)
            res.update({"humaneval_ok": he_ok, "humaneval_total": len(he_rows), "humaneval_pct": round(100.0 * he_ok / len(he_rows), 2), "humaneval_s": he_s})
            all_texts.extend(hc)
            all_nt.extend(hnt)
            (out_dir / f"shard_{shard}_partial.json").write_text(json.dumps(res, indent=2))
            print(f"[eval-shard:{shard}] HumanEval={he_ok}/{len(he_rows)} ({res['humaneval_pct']}%, {he_s}s)", flush=True)

            if shard == "he_mmlu_json":
                tsm = time.time()
                letters = "ABCDEFGHIJ"
                mp_rows = benches["mmlu_pro_stem"]
                mp_p = []
                for r in mp_rows:
                    opts = "\n".join(f"{letters[i]}) {opt}" for i, opt in enumerate(r["options"][:10]))
                    mp_p.append(f"Solve this multiple-choice STEM question carefully. End your response with 'Answer: <LETTER>'.\n\n{r['question']}\n\n{opts}")
                spc, spr, spnt = _chat_batch(port, mp_p, max_tokens=768, concurrency=par, temperature=0.0)
                mp_ok = sum(1 for c, r, row in zip(spc, spr, mp_rows) if (_extract_mc_letter(c) or _extract_mc_letter(r)) == str(row["answer"]).strip().upper())
                mp_trunc = sum(1 for nt in spnt if nt >= 764)
                res.update({
                    "mmlu_pro_stem_ok": mp_ok, "mmlu_pro_stem_total": len(mp_rows),
                    "mmlu_pro_stem_pct": round(100.0 * mp_ok / len(mp_rows), 2),
                    "mmlu_truncated": mp_trunc, "mmlu_s": round(time.time() - tsm, 2),
                })
                all_texts.extend(spc)
                all_nt.extend(spnt)
                (out_dir / f"shard_{shard}_partial.json").write_text(json.dumps(res, indent=2))
                print(f"[eval-shard:{shard}] MMLU-Pro STEM={mp_ok}/{len(mp_rows)} ({res['mmlu_pro_stem_pct']}%, trunc={mp_trunc}, {res['mmlu_s']}s)", flush=True)

            ts2 = time.time()
            j_rows = benches["json200"]
            jc, _, jnt = _chat_batch(port, [r["prompt"] for r in j_rows], max_tokens=512, concurrency=par, temperature=0.0)
            jres = evaluate_json_schema_compliance(jc, [r["schema"] for r in j_rows])
            j_s = round(time.time() - ts2, 2)
            all_texts.extend(jc)
            all_nt.extend(jnt)
            res.update({
                "strict_json_pct": round(100.0 * jres["strict_pass_rate"], 2),
                "fenced_json_pct": round(100.0 * jres["fenced_pass_rate"], 2),
                "json200_s": j_s,
                "mean_tokens": round(float(np.mean(all_nt)), 2),
            })
            print(f"[eval-shard:{shard}] StrictJSON={res['strict_json_pct']}% ({j_s}s)", flush=True)

        elif shard == "mmlu":
            ts = time.time()
            letters = "ABCDEFGHIJ"
            mp_rows = benches["mmlu_pro_stem"]
            mp_p = []
            for r in mp_rows:
                opts = "\n".join(f"{letters[i]}) {opt}" for i, opt in enumerate(r["options"][:10]))
                mp_p.append(f"Solve this multiple-choice STEM question carefully. End your response with 'Answer: <LETTER>'.\n\n{r['question']}\n\n{opts}")
            spc, spr, spnt = _chat_batch(port, mp_p, max_tokens=768, concurrency=par, temperature=0.0)
            mp_ok = sum(1 for c, r, row in zip(spc, spr, mp_rows) if (_extract_mc_letter(c) or _extract_mc_letter(r)) == str(row["answer"]).strip().upper())
            n_trunc = sum(1 for nt in spnt if nt >= 764)
            res.update({
                "mmlu_pro_stem_ok": mp_ok, "mmlu_pro_stem_total": len(mp_rows), "mmlu_pro_stem_pct": round(100.0 * mp_ok / len(mp_rows), 2),
                "n_truncated": n_trunc, "mean_tokens": round(float(np.mean(spnt)), 2), "mmlu_s": round(time.time() - ts, 2),
            })
            all_texts.extend(spc)
            all_nt.extend(spnt)
            print(f"[eval-shard:mmlu] MMLU-Pro STEM={mp_ok}/{len(mp_rows)} ({res['mmlu_pro_stem_pct']}%) trunc={n_trunc} in {res['mmlu_s']}s", flush=True)
        else:
            raise ValueError(f"Unknown shard: {shard}")

        tok_seqs = [_tokenize_server(port, t, add_special=False) for t in all_texts]
        health = analyze_generation_health(tok_seqs)
        res["loop_rate_pct"] = round(100.0 * float(health.get("infinite_loop_rate", 0.0)), 3)
        res["n_items"] = len(all_texts)
        res["tot_tokens"] = int(sum(all_nt))
    except Exception:
        _stop_llama_server(srv, log_path, dump_tail=True)
        raise
    else:
        _stop_llama_server(srv, log_path, dump_tail=False)

    res["wall_s"] = round(time.time() - t0, 2)
    (out_dir / f"shard_{shard}.json").write_text(json.dumps(res, indent=2))
    print(f"[eval-shard:{shard}] COMPLETE in {res['wall_s']}s!", flush=True)


# ---------------------------------------------------------------------------
# 5. PROBE-XXS: Fast Method-1 Diagnostic on Unsloth UD-IQ2_XXS (10.00 GiB) + Law #10 Norm Audit
# ---------------------------------------------------------------------------

def cmd_probe_xxs(args: argparse.Namespace) -> None:
    """Download Unsloth UD-IQ2_XXS (10.00 GiB), audit qtype map, measure 5-channel Harmony val_64 + MATH-128,
    and physically measure Boundary Law #10 output_norm ratio between Unsloth UD-IQ2_XS and E15 Harmony Post-RCO.
    """
    t0 = time.time()
    out_dir = Path(args.out)
    cache_dir = Path(args.cache)
    prep_dir = Path(args.prep_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    xxs_file = "Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf"
    xxs_path = _download_cached(UNSLOTH_REPO, xxs_file, cache_dir)
    xs_path = _download_cached(UNSLOTH_REPO, UNSLOTH_FILE, cache_dir)

    # 1. Exact GGUF tensor qtype map & size audit for UD-IQ2_XXS
    from nagi_quant.post_rco_codecs import TYPE_NAMES, read_tensor_raw
    _, tindex = read_gguf_index(xxs_path)
    qtype_counts: Dict[str, int] = {}
    qtype_bytes: Dict[str, int] = {}
    kv_qtypes: Dict[str, int] = {}
    special_qtypes: Dict[str, str] = {}
    for name, info in tindex.items():
        qname = TYPE_NAMES.get(info.qtype_id, f"T{info.qtype_id}")
        qtype_counts[qname] = qtype_counts.get(qname, 0) + 1
        qtype_bytes[qname] = qtype_bytes.get(qname, 0) + int(info.n_bytes)
        if name.endswith(("attn_k.weight", "attn_v.weight")):
            kv_qtypes[qname] = kv_qtypes.get(qname, 0) + 1
        if name in ("token_embd.weight", "output.weight", "blk.0.attn_q.weight", "blk.0.ffn_down.weight", "blk.51.ffn_down.weight"):
            special_qtypes[name] = qname

    # 2. Physical Law #10 audit: compare output_norm & RMSNorm L2 norms of Unsloth UD-IQ2_XS vs E15 Harmony Post-RCO
    norm_audit: Dict[str, Any] = {}
    e15_path = Path(args.e15_gguf)
    if e15_path.exists() and xs_path.exists():
        _, idx_u = read_gguf_index(xs_path)
        _, idx_e = read_gguf_index(e15_path)
        with open(xs_path, "rb") as fu, open(e15_path, "rb") as fe:
            nu = read_tensor_raw(fu, idx_u["output_norm.weight"]).view(np.float32)
            ne = read_tensor_raw(fe, idx_e["output_norm.weight"]).view(np.float32)
            out_ratio = float(np.linalg.norm(ne) / max(1e-12, np.linalg.norm(nu)))
            out_mean_ratio = float(np.mean(ne) / max(1e-12, np.mean(nu)))
            layer_ratios: List[float] = []
            for name in idx_u:
                if name.endswith("norm.weight") and name != "output_norm.weight" and name in idx_e:
                    ru = read_tensor_raw(fu, idx_u[name]).view(np.float32)
                    re = read_tensor_raw(fe, idx_e[name]).view(np.float32)
                    layer_ratios.append(float(np.linalg.norm(re) / max(1e-12, np.linalg.norm(ru))))
            norm_audit = {
                "output_norm_l2_ratio_e15_vs_unsloth": round(out_ratio, 6),
                "output_norm_mean_ratio_e15_vs_unsloth": round(out_mean_ratio, 6),
                "layer_norm_l2_ratio_min": round(min(layer_ratios), 6) if layer_ratios else None,
                "layer_norm_l2_ratio_median": round(float(np.median(layer_ratios)), 6) if layer_ratios else None,
                "layer_norm_l2_ratio_max": round(max(layer_ratios), 6) if layer_ratios else None,
            }
            print(f"[probe-xxs] LAW #10 NORM AUDIT: {norm_audit}", flush=True)

    # 3. 5-Channel Harmony val_64 evaluation on cached sprint_jinja_prep_v2 targets (~20s!)
    vb = torch.load(prep_dir / "teacher_val_jinja_64.pt", map_location="cpu", weights_only=True)
    val_t, val_slices, ctrl_ids = vb["val"], vb["slices"], vb["ctrl_ids"]
    prep_meta = json.loads((prep_dir / "jinja_prep_summary.json").read_text())
    xs_val64 = prep_meta["unsloth_val_64"]

    xxs_model = MuseGlimmerGGUFModel(xxs_path, device=device, trainable=False)
    xxs_val64 = _eval_4domain(xxs_model, val_t, val_slices, ctrl_ids, device=device, bs=4)
    del xxs_model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[probe-xxs] UD-IQ2_XXS 5-CHANNEL VAL64: {xxs_val64}", flush=True)
    print(f"[probe-xxs] UD-IQ2_XS  5-CHANNEL VAL64: {xs_val64}", flush=True)

    # 4. Live greedy MATH-128 (reporting both MATH-64 apples-to-apples vs UD-IQ2_XS 51/64 AND full MATH-128!)
    benches = _load_eval_benchmarks(cache_dir)
    n_math = int(args.n_math)
    math_rows = benches["math500"][:n_math]
    srv, log_path = _start_llama_server(xxs_path, port=18970, ctx_size=2048, parallel=32, reasoning_effort="low")
    try:
        m_full = _eval_math_subset(18970, math_rows, max_tokens=1024, concurrency=32)
    except Exception:
        _stop_llama_server(srv, log_path, dump_tail=True)
        raise
    else:
        _stop_llama_server(srv, log_path, dump_tail=False)

    flags_64 = m_full["flags"][:64]
    toks_64 = m_full["tokens_per_item"][:64]
    ok_64 = sum(1 for f in flags_64 if f)
    trunc_64 = sum(1 for t in toks_64 if t >= 1020)
    m64_slice = {
        "n": len(flags_64),
        "ok": ok_64,
        "pct": round(100.0 * ok_64 / max(1, len(flags_64)), 2),
        "mean_tokens": round(float(np.mean(toks_64)), 2) if toks_64 else 0.0,
        "p90_tokens": round(float(np.percentile(toks_64, 90)), 1) if toks_64 else 0.0,
        "n_truncated_1024": trunc_64,
    }
    mfull_compact = {k: v for k, v in m_full.items() if k not in ("flags", "tokens_per_item")}
    print(f"[probe-xxs] UD-IQ2_XXS MATH-64:  {m64_slice}", flush=True)
    print(f"[probe-xxs] UD-IQ2_XXS MATH-{n_math}: {mfull_compact}", flush=True)

    kl_ratio = round(xxs_val64["kl"]["overall"] / max(1e-9, xs_val64["kl"]["overall"]), 4)
    summary = {
        "stage": "probe_xxs",
        "xxs_file": xxs_file,
        "xxs_bytes": xxs_path.stat().st_size,
        "xxs_gib": round(xxs_path.stat().st_size / (1024**3), 4),
        "qtype_counts": qtype_counts,
        "qtype_gib": {k: round(v / (1024**3), 4) for k, v in qtype_bytes.items()},
        "kv_qtypes": kv_qtypes,
        "special_qtypes": special_qtypes,
        "law10_norm_audit": norm_audit,
        "xxs_val64": xxs_val64,
        "xs_val64": xs_val64,
        "xxs_vs_xs_harmony_kl_ratio": kl_ratio,
        "math64": m64_slice,
        "math_full": mfull_compact,
        "wall_s": round(time.time() - t0, 2),
    }
    (out_dir / "probe_xxs_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[probe-xxs] DONE in {summary['wall_s']}s | KL_ratio={kl_ratio}x | MATH-64={m64_slice['pct']}% | MATH-{n_math}={mfull_compact['pct']}%", flush=True)


def cmd_eval_xxs_gate(args: argparse.Namespace) -> None:
    """Fast unified gate: 5-channel Harmony val_64 + MATH-128 + JSON-200 + HumanEval (164) at parallel=64."""
    t0 = time.time()
    out_dir = Path(args.out)
    cache_dir = Path(args.cache)
    prep_dir = Path(args.prep_dir)
    gguf_path = Path(args.gguf)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    # 1. 5-channel Harmony val_64 (~25s)
    vb = torch.load(prep_dir / "teacher_val_jinja_64.pt", map_location="cpu", weights_only=True)
    val_t, val_slices, ctrl_ids = vb["val"], vb["slices"], vb["ctrl_ids"]
    model = MuseGlimmerGGUFModel(gguf_path, device=device, trainable=False)
    val64 = _eval_4domain(model, val_t, val_slices, ctrl_ids, device=device, bs=4)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    val64_s = round(time.time() - t0, 2)
    res: Dict[str, Any] = {
        "stage": "eval_xxs_gate",
        "gguf": gguf_path.name,
        "bytes": gguf_path.stat().st_size,
        "gib": round(gguf_path.stat().st_size / (1024**3), 4),
        "val64": val64,
        "val64_s": val64_s,
    }
    (out_dir / "gate_summary.json").write_text(json.dumps(res, indent=2))
    print(
        f"[eval-xxs-gate] 5-CH VAL64 ({val64_s}s): overall_kl={val64['kl']['overall']:.6f} "
        f"fw={val64['kl']['fineweb']:.6f} code={val64['kl']['jinja_code']:.6f} "
        f"math={val64['kl']['jinja_math']:.6f} sci={val64['kl']['jinja_sci']:.6f} "
        f"ctrl={val64['kl']['jinja_ctrl']:.6f} margin={val64['margin']['overall']:.6f} "
        f"flip={val64['flip_pct']['overall']:.3f}%",
        flush=True,
    )

    # 2. Live stock llama-server greedy eval at parallel=64: MATH-128 + JSON-200 + HumanEval(164)
    benches = _load_eval_benchmarks(cache_dir)
    par = int(args.parallel)
    n_math = int(args.n_math)
    port = 18972
    srv, log_path = _start_llama_server(gguf_path, port=port, ctx_size=2048, parallel=par, reasoning_effort="low")
    all_texts: List[str] = []
    all_nt: List[int] = []
    try:
        # 2a. MATH-128
        m_full = _eval_math_subset(port, benches["math500"][:n_math], max_tokens=1024, concurrency=par)
        flags_64 = m_full["flags"][:64]
        toks_64 = m_full["tokens_per_item"][:64]
        res["math64"] = {
            "n": len(flags_64),
            "ok": sum(1 for f in flags_64 if f),
            "pct": round(100.0 * sum(1 for f in flags_64 if f) / max(1, len(flags_64)), 2),
            "mean_tokens": round(float(np.mean(toks_64)), 2),
            "p90_tokens": round(float(np.percentile(toks_64, 90)), 1),
            "n_truncated_1024": sum(1 for t in toks_64 if t >= 1020),
        }
        res["math128"] = {k: v for k, v in m_full.items() if k not in ("flags", "tokens_per_item")}
        res["math128_flags"] = m_full["flags"]
        all_nt.extend(m_full["tokens_per_item"])
        (out_dir / "gate_summary.json").write_text(json.dumps(res, indent=2))
        print(
            f"[eval-xxs-gate] MATH-{n_math}: {res['math128']['ok']}/{n_math} ({res['math128']['pct']}%) "
            f"trunc={res['math128']['n_truncated_1024']} mean_tok={res['math128']['mean_tokens']} "
            f"in {res['math128']['wall_s']}s | MATH-64={res['math64']['ok']}/64 ({res['math64']['pct']}%)",
            flush=True,
        )

        # 2b. JSON-200
        tsj = time.time()
        j_rows = benches["json200"]
        jc, _, jnt = _chat_batch(port, [r["prompt"] for r in j_rows], max_tokens=512, concurrency=par, temperature=0.0)
        jres = evaluate_json_schema_compliance(jc, [r["schema"] for r in j_rows])
        all_texts.extend(jc)
        all_nt.extend(jnt)
        res["strict_json_pct"] = round(100.0 * jres["strict_pass_rate"], 2)
        res["fenced_json_pct"] = round(100.0 * jres["fenced_pass_rate"], 2)
        res["json200_s"] = round(time.time() - tsj, 2)
        (out_dir / "gate_summary.json").write_text(json.dumps(res, indent=2))
        print(f"[eval-xxs-gate] JSON-200: strict={res['strict_json_pct']}% fenced={res['fenced_json_pct']}% ({res['json200_s']}s)", flush=True)

        # 2c. HumanEval (164)
        tsh = time.time()
        he_rows = benches["humaneval"]
        he_p = [f"Complete the following Python function. Return only valid Python code inside a ```python``` block.\n\n```python\n{r['prompt']}\n```" for r in he_rows]
        hc, _, hnt = _chat_batch(port, he_p, max_tokens=768, concurrency=par, temperature=0.0)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            he_flags = list(ex.map(lambda a: _grade_humaneval_one(*a), [(r["prompt"], c, r["test"], r["entry_point"]) for r, c in zip(he_rows, hc)]))
        he_ok = sum(1 for f in he_flags if f)
        all_texts.extend(hc)
        all_nt.extend(hnt)
        res["humaneval_ok"] = he_ok
        res["humaneval_total"] = len(he_rows)
        res["humaneval_pct"] = round(100.0 * he_ok / len(he_rows), 2)
        res["humaneval_s"] = round(time.time() - tsh, 2)
        print(f"[eval-xxs-gate] HumanEval: {he_ok}/{len(he_rows)} ({res['humaneval_pct']}%, {res['humaneval_s']}s)", flush=True)

        tok_seqs = [_tokenize_server(port, t, add_special=False) for t in all_texts]
        health = analyze_generation_health(tok_seqs)
        res["loop_rate_pct"] = round(100.0 * float(health.get("infinite_loop_rate", 0.0)), 3)
    except Exception:
        _stop_llama_server(srv, log_path, dump_tail=True)
        raise
    else:
        _stop_llama_server(srv, log_path, dump_tail=False)

    res["wall_s"] = round(time.time() - t0, 2)
    (out_dir / "gate_summary.json").write_text(json.dumps(res, indent=2))
    print(f"[eval-xxs-gate] COMPLETE in {res['wall_s']}s | loop={res['loop_rate_pct']}%", flush=True)


def _load_mmlu_pro_stem_ext300(cache_dir: Path, base_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Deterministically sample 300 additional STEM questions from TIGER-Lab/MMLU-Pro strictly disjoint from base_rows."""
    bdir = cache_dir / "benchmarks"
    bdir.mkdir(parents=True, exist_ok=True)
    ext_p = bdir / "mmlu_pro_stem_ext300.json"
    if ext_p.exists():
        return json.loads(ext_p.read_text())
    from datasets import load_dataset

    seen = {_norm_text(str(r["question"])) for r in base_rows}
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    stem_cats = {"physics", "math", "chemistry", "computer science", "engineering", "biology"}
    rem = [
        r for r in ds
        if str(r.get("category", "")).lower() in stem_cats and _norm_text(str(r["question"])) not in seen
    ]
    step = max(1, len(rem) // 300)
    picked = rem[::step][:300]
    rows = [
        {"question": str(r["question"]), "options": list(r["options"]), "answer": str(r["answer"]), "category": str(r["category"])}
        for r in picked
    ]
    tmp = ext_p.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(rows))
    tmp.replace(ext_p)
    return rows


def _parse_index_ranges(spec: str, total_len: int) -> List[int]:
    """Parse comma-separated inclusive-start/exclusive-end slice specs like '128:250,378:500'."""
    indices: List[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            a_s, b_s = part.split(":", 1)
            a = int(a_s) if a_s.strip() else 0
            b = int(b_s) if b_s.strip() else total_len
            indices.extend(range(max(0, a), min(total_len, b)))
        else:
            idx = int(part)
            if 0 <= idx < total_len:
                indices.append(idx)
    return indices


def _eval_math_streaming(
    port: int,
    rows: Sequence[Dict[str, Any]],
    indices: Sequence[int],
    max_tokens: int,
    concurrency: int,
    tag: str,
    on_checkpoint,
) -> Dict[str, Any]:
    """Evaluate MATH rows through ONE continuous concurrency queue (ZERO batch barriers!) with incremental checkpoints."""
    t0 = time.time()
    n = len(rows)
    prompts = [
        f"Solve the following math problem step by step and put your final answer in \\boxed{{}}.\n\n{r['problem']}"
        for r in rows
    ]
    flags: List[Optional[bool]] = [None] * n
    nts: List[Optional[int]] = [None] * n
    texts: List[str] = [""] * n
    no_boxed_flags: List[bool] = [False] * n
    done = 0

    from nagi_quant.run_post_rco import _chat_one

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = {ex.submit(_chat_one, port, p, max_tokens, 0.0, 1.0, 1): i for i, p in enumerate(prompts)}
        for fut in concurrent.futures.as_completed(futs):
            i = futs[fut]
            c, r, nt = fut.result()
            pred = extract_math_boxed(c) or extract_math_boxed(r)
            gold = extract_math_boxed(f"\\boxed{{{rows[i]['answer']}}}")
            flags[i] = bool(pred == gold)
            nts[i] = int(nt)
            texts[i] = f"{r}\n{c}" if r else c
            no_boxed_flags[i] = not bool(pred)
            done += 1
            if done % 32 == 0 or done == n:
                done_flags = [f for f in flags if f is not None]
                done_nts = [t for t in nts if t is not None]
                ok_c = sum(1 for f in done_flags if f)
                dt = round(time.time() - t0, 2)
                snap = {
                    "done": done,
                    "total": n,
                    "ok": ok_c,
                    "pct": round(100.0 * ok_c / max(1, done), 2),
                    "max_tokens": max_tokens,
                    "mean_tokens": round(float(np.mean(done_nts)), 2),
                    "p90_tokens": round(float(np.percentile(done_nts, 90)), 1),
                    "p95_tokens": round(float(np.percentile(done_nts, 95)), 1),
                    "n_truncated_max": sum(1 for t in done_nts if t >= max_tokens - 4),
                    "n_truncated_1024": sum(1 for t in done_nts if t >= 1020),
                    "n_no_boxed": sum(1 for k, f in enumerate(flags) if f is not None and no_boxed_flags[k]),
                    "wall_s": dt,
                    "tok_per_s": round(sum(done_nts) / max(1e-3, dt), 1),
                }
                on_checkpoint(snap, list(indices), list(flags), list(nts))
                print(
                    f"[{tag}] MATH streaming {done}/{n} (max_tok={max_tokens}): {ok_c}/{done} ({snap['pct']}%) "
                    f"trunc_max={snap['n_truncated_max']} mean_tok={snap['mean_tokens']} p90={snap['p90_tokens']} "
                    f"tok/s={snap['tok_per_s']} in {dt}s",
                    flush=True,
                )

    final_flags = [bool(f) for f in flags]
    final_nts = [int(t or 0) for t in nts]
    dt = round(time.time() - t0, 2)
    ok_tot = sum(1 for f in final_flags if f)
    return {
        "n": n,
        "ok": ok_tot,
        "pct": round(100.0 * ok_tot / max(1, n), 2),
        "max_tokens": max_tokens,
        "wall_s": dt,
        "mean_tokens": round(float(np.mean(final_nts)), 2) if final_nts else 0.0,
        "p90_tokens": round(float(np.percentile(final_nts, 90)), 1) if final_nts else 0.0,
        "p95_tokens": round(float(np.percentile(final_nts, 95)), 1) if final_nts else 0.0,
        "tot_tokens": int(sum(final_nts)),
        "tok_per_s": round(sum(final_nts) / max(1e-3, dt), 1),
        "n_truncated_max": sum(1 for t in final_nts if t >= max_tokens - 4),
        "n_truncated_1024": sum(1 for t in final_nts if t >= 1020),
        "n_no_boxed": sum(1 for b in no_boxed_flags if b),
        "indices": list(indices),
        "flags": final_flags,
        "tokens_per_item": final_nts,
        "texts": texts,
    }


def _run_model_live_suite(
    gguf_path: Path,
    benches: Dict[str, Any],
    port: int,
    par: int,
    run_math: int,
    save_cb,
    tag: str,
    tasks: str = "math,he,mmlu,json",
    math_max_tokens: int = 2048,
    mmlu_max_tokens: int = 1024,
    ctx_size: int = 0,
    math_start: int = 0,
    math_end: int = 0,
    math_ranges: str = "",
    cache_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run greedy live llama-server suite (selectable subset of math,he,mmlu,mmlu_ext300,json + loop rate)."""
    t0 = time.time()
    task_set = {x.strip().lower() for x in tasks.split(",") if x.strip()}
    if math_ranges:
        math_indices = _parse_index_ranges(math_ranges, len(benches["math500"]))
    else:
        eff_math_end = math_end if math_end > math_start else run_math
        math_indices = list(range(math_start, min(len(benches["math500"]), eff_math_end)))
    eff_ctx = ctx_size if ctx_size > 0 else max(
        2048,
        (math_max_tokens + 1024) if ("math" in task_set and math_indices) else 2048,
        (mmlu_max_tokens + 1024) if ("mmlu" in task_set or "mmlu_ext300" in task_set) else 2048,
    )
    rec: Dict[str, Any] = {
        "gguf": gguf_path.name,
        "bytes": gguf_path.stat().st_size,
        "gib": round(gguf_path.stat().st_size / (1024**3), 4),
        "parallel": par,
        "ctx_size": eff_ctx,
        "math_max_tokens": math_max_tokens,
        "mmlu_max_tokens": mmlu_max_tokens,
        "math_ranges": math_ranges or f"{math_start}:{math_end if math_end > math_start else run_math}",
        "math_n_target": len(math_indices),
        "tasks": sorted(task_set),
    }
    all_texts: List[str] = []
    all_nt: List[int] = []
    srv, log_path = _start_llama_server(gguf_path, port=port, ctx_size=eff_ctx, parallel=par, reasoning_effort="low")
    try:
        if "math" in task_set and math_indices:
            math_slice = [benches["math500"][idx] for idx in math_indices]

            def _on_cp(snap: Dict[str, Any], idxs: List[int], flg: List[Optional[bool]], toks: List[Optional[int]]) -> None:
                rec["math_progress"] = snap
                rec["math_indices"] = idxs
                rec["math_flags_partial"] = flg
                rec["math_tokens_partial"] = toks
                save_cb(rec)

            m_res = _eval_math_streaming(
                port, math_slice, math_indices, max_tokens=math_max_tokens, concurrency=par, tag=tag, on_checkpoint=_on_cp
            )
            all_texts.extend(m_res.pop("texts"))
            m_flags = m_res.pop("flags")
            m_toks = m_res.pop("tokens_per_item")
            m_idxs = m_res.pop("indices")
            rec["math128"] = m_res
            rec["math_full"] = m_res
            rec["math_indices"] = m_idxs
            rec["math128_flags"] = m_flags
            rec["math_tokens_per_item"] = m_toks
            all_nt.extend(m_toks)
            save_cb(rec)
            print(
                f"[{tag}] MATH ({rec['math_ranges']}) FINAL (max_tok={math_max_tokens}): {m_res['ok']}/{m_res['n']} ({m_res['pct']}%) "
                f"trunc_max={m_res['n_truncated_max']} mean_tok={m_res['mean_tokens']} "
                f"p90={m_res['p90_tokens']} tok/s={m_res['tok_per_s']} in {m_res['wall_s']}s",
                flush=True,
            )

        if "he" in task_set:
            tsh = time.time()
            he_rows = benches["humaneval"]
            he_p = [f"Complete the following Python function. Return only valid Python code inside a ```python``` block.\n\n```python\n{r['prompt']}\n```" for r in he_rows]
            hc, _, hnt = _chat_batch(port, he_p, max_tokens=768, concurrency=par, temperature=0.0)
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                he_flags = list(ex.map(lambda a: _grade_humaneval_one(*a), [(r["prompt"], c, r["test"], r["entry_point"]) for r, c in zip(he_rows, hc)]))
            he_ok = sum(1 for f in he_flags if f)
            he_trunc = sum(1 for nt in hnt if nt >= 764)
            all_texts.extend(hc)
            all_nt.extend(hnt)
            rec.update({
                "humaneval_ok": he_ok,
                "humaneval_total": len(he_rows),
                "humaneval_pct": round(100.0 * he_ok / len(he_rows), 2),
                "humaneval_truncated": he_trunc,
                "humaneval_mean_tokens": round(float(np.mean(hnt)), 2),
                "humaneval_s": round(time.time() - tsh, 2),
                "humaneval_flags": he_flags,
            })
            save_cb(rec)
            print(f"[{tag}] HumanEval: {he_ok}/{len(he_rows)} ({rec['humaneval_pct']}%, trunc={he_trunc}, {rec['humaneval_s']}s)", flush=True)

        if "mmlu" in task_set:
            tsm = time.time()
            letters = "ABCDEFGHIJ"
            mp_rows = benches["mmlu_pro_stem"]
            mp_p = []
            for r in mp_rows:
                opts = "\n".join(f"{letters[i]}) {opt}" for i, opt in enumerate(r["options"][:10]))
                mp_p.append(f"Solve this multiple-choice STEM question carefully. End your response with 'Answer: <LETTER>'.\n\n{r['question']}\n\n{opts}")
            spc, spr, spnt = _chat_batch(port, mp_p, max_tokens=mmlu_max_tokens, concurrency=par, temperature=0.0)
            mp_flags = [(_extract_mc_letter(c) or _extract_mc_letter(r)) == str(row["answer"]).strip().upper() for c, r, row in zip(spc, spr, mp_rows)]
            mp_ok = sum(1 for f in mp_flags if f)
            mp_trunc = sum(1 for nt in spnt if nt >= mmlu_max_tokens - 4)
            all_texts.extend(spc)
            all_nt.extend(spnt)
            rec.update({
                "mmlu_pro_stem_ok": mp_ok,
                "mmlu_pro_stem_total": len(mp_rows),
                "mmlu_pro_stem_pct": round(100.0 * mp_ok / len(mp_rows), 2),
                "mmlu_max_tokens": mmlu_max_tokens,
                "mmlu_mean_tokens": round(float(np.mean(spnt)), 2),
                "mmlu_p90_tokens": round(float(np.percentile(spnt, 90)), 1),
                "mmlu_truncated": mp_trunc,
                "mmlu_s": round(time.time() - tsm, 2),
                "mmlu_flags": mp_flags,
            })
            save_cb(rec)
            print(
                f"[{tag}] MMLU-Pro STEM (max_tok={mmlu_max_tokens}): {mp_ok}/{len(mp_rows)} "
                f"({rec['mmlu_pro_stem_pct']}%, trunc={mp_trunc}, mean_tok={rec['mmlu_mean_tokens']}, {rec['mmlu_s']}s)",
                flush=True,
            )

        if "mmlu_ext300" in task_set:
            tsm3 = time.time()
            letters = "ABCDEFGHIJ"
            assert cache_dir is not None, "cache_dir required for mmlu_ext300"
            mp3_rows = _load_mmlu_pro_stem_ext300(cache_dir, benches["mmlu_pro_stem"])
            mp3_p = []
            for r in mp3_rows:
                opts = "\n".join(f"{letters[i]}) {opt}" for i, opt in enumerate(r["options"][:10]))
                mp3_p.append(f"Solve this multiple-choice STEM question carefully. End your response with 'Answer: <LETTER>'.\n\n{r['question']}\n\n{opts}")
            spc3, spr3, spnt3 = _chat_batch(port, mp3_p, max_tokens=mmlu_max_tokens, concurrency=par, temperature=0.0)
            mp3_flags = [(_extract_mc_letter(c) or _extract_mc_letter(r)) == str(row["answer"]).strip().upper() for c, r, row in zip(spc3, spr3, mp3_rows)]
            mp3_ok = sum(1 for f in mp3_flags if f)
            mp3_trunc = sum(1 for nt in spnt3 if nt >= mmlu_max_tokens - 4)
            all_texts.extend(spc3)
            all_nt.extend(spnt3)
            rec.update({
                "mmlu_ext300_ok": mp3_ok,
                "mmlu_ext300_total": len(mp3_rows),
                "mmlu_ext300_pct": round(100.0 * mp3_ok / max(1, len(mp3_rows)), 2),
                "mmlu_ext300_max_tokens": mmlu_max_tokens,
                "mmlu_ext300_mean_tokens": round(float(np.mean(spnt3)), 2),
                "mmlu_ext300_p90_tokens": round(float(np.percentile(spnt3, 90)), 1),
                "mmlu_ext300_truncated": mp3_trunc,
                "mmlu_ext300_s": round(time.time() - tsm3, 2),
                "mmlu_ext300_flags": mp3_flags,
            })
            save_cb(rec)
            print(
                f"[{tag}] MMLU-Pro STEM ext300 (max_tok={mmlu_max_tokens}): {mp3_ok}/{len(mp3_rows)} "
                f"({rec['mmlu_ext300_pct']}%, trunc={mp3_trunc}, mean_tok={rec['mmlu_ext300_mean_tokens']}, {rec['mmlu_ext300_s']}s)",
                flush=True,
            )

        if "json" in task_set:
            tsj = time.time()
            j_rows = benches["json200"]
            jc, _, jnt = _chat_batch(port, [r["prompt"] for r in j_rows], max_tokens=512, concurrency=par, temperature=0.0)
            jres = evaluate_json_schema_compliance(jc, [r["schema"] for r in j_rows])
            all_texts.extend(jc)
            all_nt.extend(jnt)
            rec.update({
                "strict_json_pct": round(100.0 * jres["strict_pass_rate"], 2),
                "fenced_json_pct": round(100.0 * jres["fenced_pass_rate"], 2),
                "json200_s": round(time.time() - tsj, 2),
            })

        if all_texts:
            tok_seqs = [_tokenize_server(port, t, add_special=False) for t in all_texts]
            health = analyze_generation_health(tok_seqs)
            rec["loop_rate_pct"] = round(100.0 * float(health.get("infinite_loop_rate", 0.0)), 3)
        rec["wall_s"] = round(time.time() - t0, 2)
        save_cb(rec)
        print(f"[{tag}] DONE tasks={sorted(task_set)} strict_json={rec.get('strict_json_pct')} loop={rec.get('loop_rate_pct')} (total {rec['wall_s']}s)", flush=True)
    except Exception:
        _stop_llama_server(srv, log_path, dump_tail=True)
        raise
    else:
        _stop_llama_server(srv, log_path, dump_tail=False)
    return rec


def cmd_eval_xxs_paired(args: argparse.Namespace) -> None:
    """Single-container live benchmark for Nagi-IQ2_XXS and optional Unsloth UD-IQ2_XXS."""
    t0 = time.time()
    out_dir = Path(args.out)
    cache_dir = Path(args.cache)
    out_dir.mkdir(parents=True, exist_ok=True)
    benches = _load_eval_benchmarks(cache_dir)
    par = int(args.parallel)
    summary: Dict[str, Any] = {"stage": "eval_xxs_paired", "parallel": par}

    def _flush(key: str):
        def _cb(rec: Dict[str, Any]) -> None:
            summary[key] = rec
            summary["elapsed_s"] = round(time.time() - t0, 2)
            (out_dir / "paired_summary.json").write_text(json.dumps(summary, indent=2))
        return _cb

    _run_model_live_suite(
        Path(args.nagi_gguf), benches, port=18974, par=par,
        run_math=int(args.n_math), save_cb=_flush("nagi_xxs"), tag="NAGI-XXS", tasks=str(args.tasks),
        math_max_tokens=int(args.math_max_tokens), mmlu_max_tokens=int(args.mmlu_max_tokens), ctx_size=int(args.ctx_size),
        math_start=int(args.math_start), math_end=int(args.math_end), math_ranges=str(args.math_ranges), cache_dir=cache_dir,
    )
    if args.unsloth_gguf:
        _run_model_live_suite(
            Path(args.unsloth_gguf), benches, port=18976, par=par,
            run_math=int(args.unsloth_math), save_cb=_flush("unsloth_xxs"), tag="UNSLOTH-XXS",
            tasks=str(args.unsloth_tasks or args.tasks),
            math_max_tokens=int(args.math_max_tokens), mmlu_max_tokens=int(args.mmlu_max_tokens), ctx_size=int(args.ctx_size),
            math_start=int(args.math_start), math_end=int(args.math_end), math_ranges=str(args.math_ranges), cache_dir=cache_dir,
        )
    summary["wall_s"] = round(time.time() - t0, 2)
    (out_dir / "paired_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[eval-xxs-paired] COMPLETE in {summary['wall_s']}s!", flush=True)


# ---------------------------------------------------------------------------
# 6. PREP-CDQ-1M: High-Rank 768-Seq (786K tok) Diverse + Greedy temp=0.0 Harmony Corpus
# ---------------------------------------------------------------------------

def cmd_prep_cdq_1m(args: argparse.Namespace) -> None:
    """Build 768-seq (786K tok) full-rank zero-contamination calibration corpus for Pillar XI Nagi-CDQ:
      - 55% (422 seqs): FineWeb-Edu diverse encyclopedic/web prose
      - 20% (154 seqs): Clean multi-domain Code + Olympiad Math (train split) + GSM8K-train + SciQ-train + Alpaca
      - 25% (192 seqs): STRICT GREEDY (temp=0.0) Native --jinja Harmony BF16 self-rollouts (reasoning_effort=low)
    Reuses exact sprint_jinja_prep_v2 val_64 (filtering out any matching 32-token prefix) for 100% apples-to-apples
    5-channel Harmony val_64 evaluation with 0s teacher extraction waste!
    """
    t0 = time.time()
    out_dir = Path(args.out)
    cache_dir = Path(args.cache)
    reuse_val_dir = Path(args.reuse_val_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bf16_path = _download_cached(BF16_REPO, BF16_FILE, cache_dir)
    benches = _load_eval_benchmarks(cache_dir)
    forbidden = (
        {_norm_text(r["problem"]) for r in benches["math500"]}
        | {_norm_text(r["prompt"]) for r in benches["humaneval"]}
        | {_norm_text(r["question"]) for r in benches["mmlu_pro_stem"]}
        | {_norm_text(r["question"]) for r in benches["gsm8k"]}
        | {_norm_text(r["prompt"]) for r in benches["json200"]}
    )

    # Load exact apples-to-apples val_64 bundle from sprint_jinja_prep_v2 and record its 32-tok prefixes for zero leakage!
    vb = torch.load(reuse_val_dir / "teacher_val_jinja_64.pt", map_location="cpu", weights_only=True)
    reuse_meta = json.loads((reuse_val_dir / "jinja_prep_summary.json").read_text())
    val_ids_t = vb["val"]["input_ids"]
    val_prefixes = {tuple(val_ids_t[i, :32].tolist()) for i in range(val_ids_t.shape[0])}
    shutil.copy2(reuse_val_dir / "teacher_val_jinja_64.pt", out_dir / "teacher_val_jinja_64.pt")

    from datasets import load_dataset

    # 1. Greedy Harmony prompts (Code + Competition Math-train + GSM8K-train + SciQ-train + Instruct + JSON)
    harm_prompts: List[Tuple[str, str]] = []

    def _add_h(dom: str, cands: Sequence[str], target: int) -> None:
        n = 0
        for p in cands:
            if _norm_text(p) not in forbidden:
                harm_prompts.append((dom, p))
                n += 1
                if n >= target:
                    break

    ds_mbpp = load_dataset("google-research-datasets/mbpp", "full", split="train")
    mbpp_all = [f"Write a clean, correct Python function to solve this task. Include edge-case handling.\n\n{r.get('text') or r.get('prompt')}" for r in ds_mbpp]
    _add_h("code", mbpp_all, 64)

    ds_gsm = load_dataset("openai/gsm8k", "main", split="train")
    gsm_all = [f"Solve the following math problem step by step and put your final answer in \\boxed{{}}.\n\n{r['question']}" for r in ds_gsm.select(range(1000))]
    _add_h("math", gsm_all[:300], 56)

    # Add Olympiad competition math (strictly train split, filtered against MATH-500!)
    math_train_texts: List[str] = []
    try:
        ds_m = load_dataset("EleutherAI/hendrycks_math", "algebra", split="train")
        ds_m2 = load_dataset("EleutherAI/hendrycks_math", "number_theory", split="train")
        m_rows = list(ds_m.select(range(min(300, len(ds_m))))) + list(ds_m2.select(range(min(200, len(ds_m2)))))
        m_cands = []
        for r in m_rows:
            prob = str(r.get("problem", ""))
            sol = str(r.get("solution", ""))
            if _norm_text(prob) not in forbidden and len(prob) > 20:
                m_cands.append(f"Solve the following math problem step by step and put your final answer in \\boxed{{}}.\n\n{prob}")
                if len(sol) > 20:
                    math_train_texts.append(f"Problem:\n{prob}\n\nSolution:\n{sol}\n")
        _add_h("math", m_cands, 48)
    except Exception as ex:
        print(f"[prep-cdq-1m] Hendrycks MATH optional skip ({ex}), expanding GSM8K-train", flush=True)
        _add_h("math", gsm_all[300:600], 48)

    ds_sciq = load_dataset("allenai/sciq", split="train")
    sciq_rows = list(ds_sciq.select(range(1000)))
    _add_h("science", [
        f"Solve this multiple-choice science question carefully. End your response with 'Answer: <LETTER>'.\n\n{r['question']}\n\nA) {r['correct_answer']}\nB) {r['distractor1']}\nC) {r['distractor2']}\nD) {r['distractor3']}"
        for r in sciq_rows[:300]
    ], 56)

    ds_alp = load_dataset("yahma/alpaca-cleaned", split="train")
    alp_rows = list(ds_alp.select(range(1000)))
    _add_h("instruct", [
        (f"{r['instruction']}\n\nInput:\n{r['input']}" if r.get("input") else str(r["instruction"]))
        for r in alp_rows[:300]
    ], 48)

    # 2. Broad FineWeb-Edu corpus (2,800 docs cached -> ~422+ clean 1024-tok sequences!)
    fw_p = cache_dir / "fineweb_edu_2800.json"
    if fw_p.exists():
        fw_texts = json.loads(fw_p.read_text())
    else:
        ds_fw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        fw_texts = [str(r["text"]) for _, r in zip(range(2800), ds_fw)]
        fw_p.write_text(json.dumps(fw_texts))

    # 3. Clean multi-domain STEM/Code prose (20% slice: Python code solutions + Olympiad math solutions + Science explanations + Instruct)
    stem_texts: List[str] = []
    for r in ds_mbpp:
        code_s = str(r.get("code") or "")
        txt_s = str(r.get("text") or r.get("prompt") or "")
        if _norm_text(txt_s) not in forbidden and len(code_s) > 30:
            stem_texts.append(f"# {txt_s}\n{code_s}\n")
    stem_texts.extend(math_train_texts[:300])
    for r in ds_gsm.select(range(300, 900)):
        if _norm_text(r["question"]) not in forbidden:
            stem_texts.append(f"Question: {r['question']}\nAnswer: {r['answer']}\n")
    for r in sciq_rows[300:800]:
        if _norm_text(r["question"]) not in forbidden and r.get("support"):
            stem_texts.append(f"{r['support']}\nQ: {r['question']}\nA: {r['correct_answer']}\n")
    for r in alp_rows[300:700]:
        out_s = str(r.get("output") or "")
        if len(out_s) > 40:
            stem_texts.append(f"{r['instruction']}\n{out_s}\n")

    # 4. Run STRICT GREEDY (temperature=0.0, top_k=1, top_p=1.0) native --jinja Harmony BF16 self-rollouts!
    seq_len = int(args.seq_len)
    n_cal = int(args.cal_seqs)
    n_fw_tgt = int(round(n_cal * 0.55))
    n_stem_tgt = int(round(n_cal * 0.20))
    n_hm_tgt = n_cal - n_fw_tgt - n_stem_tgt

    print(
        f"[prep-cdq-1m] Generating {len(harm_prompts)} STRICT GREEDY (temp=0.0) Harmony rollouts + "
        f"tokenizing FineWeb ({n_fw_tgt}) & STEM/Code ({n_stem_tgt}) -> total {n_cal}x{seq_len}...",
        flush=True,
    )
    t_roll = time.time()
    srv, log_path = _start_llama_server(bf16_path, port=18952, ctx_size=2048, parallel=32, reasoning_effort="low")
    harm_toks: List[int] = []
    fw_toks: List[int] = []
    stem_toks: List[int] = []
    try:
        bos_id = _get_bos_id(18952)
        rendered = [(dom, _apply_template_server(18952, p, reasoning_effort="low")) for dom, p in harm_prompts]

        def _run_greedy(item: Tuple[str, str]) -> Tuple[str, List[int], List[int]]:
            dom, p_str = item
            # STRICT GREEDY temp=0.0 matches inference bit-for-bit -> ZERO temp=0.6 verbosity bias!
            pt, gt, _ = _complete_tokens_one(18952, p_str, n_predict=640, temperature=0.0, top_p=1.0, top_k=1, bos_id=bos_id)
            return dom, pt, gt

        with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
            roll_out = list(ex.map(_run_greedy, rendered))
        gen_lens = [len(gt) for _, _, gt in roll_out]
        for _, pt, gt in roll_out:
            harm_toks.extend(pt)
            harm_toks.extend(gt)
        print(
            f"[prep-cdq-1m] Greedy Harmony rollouts done in {time.time()-t_roll:.1f}s | "
            f"mean_gen_tok={np.mean(gen_lens):.1f} p90={np.percentile(gen_lens, 90):.1f} tot_tok={len(harm_toks)}",
            flush=True,
        )

        # Tokenize FineWeb (skip first 40 docs used by val_64 if any, plus prefix dedup!)
        for txt in fw_texts:
            toks = _tokenize_special(18952, txt, add_special=True, parse_special=False)
            fw_toks.extend(toks)
            if len(fw_toks) >= (n_fw_tgt + 40) * seq_len:
                break

        for txt in stem_texts:
            toks = _tokenize_special(18952, txt, add_special=True, parse_special=False)
            stem_toks.extend(toks)
            if len(stem_toks) >= (n_stem_tgt + 20) * seq_len:
                break
    except Exception:
        _stop_llama_server(srv, log_path, dump_tail=True)
        raise
    else:
        _stop_llama_server(srv, log_path, dump_tail=False)

    def _slice_clean(toks: List[int], target_k: int) -> List[List[int]]:
        out_s: List[List[int]] = []
        for i in range(len(toks) // seq_len):
            ch = toks[i * seq_len : (i + 1) * seq_len]
            if tuple(ch[:32]) in val_prefixes:
                continue
            out_s.append(ch)
            if len(out_s) >= target_k:
                break
        return out_s

    s_fw = _slice_clean(fw_toks, n_fw_tgt)
    s_stem = _slice_clean(stem_toks, n_stem_tgt)
    s_hm = _slice_clean(harm_toks, n_hm_tgt)
    # Top up with extra FineWeb if any slice slightly short
    shortfall = n_cal - (len(s_fw) + len(s_stem) + len(s_hm))
    if shortfall > 0:
        extra_fw = _slice_clean(fw_toks[len(s_fw) * seq_len :], shortfall)
        s_fw.extend(extra_fw)

    all_seqs = s_fw + s_stem + s_hm
    ids_t = torch.tensor(all_seqs, dtype=torch.long)
    n_with_ctrl = int((ids_t >= 200007).any(dim=1).sum().item())
    ctrl_tok_cnt = int((ids_t >= 200007).sum().item())
    torch.save({"input_ids": ids_t}, out_dir / "teacher_train_jinja.pt")

    summary = {
        "stage": "prep_cdq_1m",
        "bf16_path": str(bf16_path),
        "unsloth_path": reuse_meta["unsloth_path"],
        "train_seqs": int(ids_t.shape[0]),
        "seq_len": seq_len,
        "total_tokens": int(ids_t.numel()),
        "composition": {"fineweb": len(s_fw), "stem_code_prose": len(s_stem), "greedy_harmony_jinja": len(s_hm)},
        "n_seqs_with_harmony_ctrl": n_with_ctrl,
        "total_harmony_ctrl_tokens": ctrl_tok_cnt,
        "greedy_rollout_mean_gen_tok": round(float(np.mean(gen_lens)), 2),
        "val_seqs": int(val_ids_t.shape[0]),
        "val_slices": vb["slices"],
        "ctrl_ids": list(vb["ctrl_ids"]),
        "unsloth_val_64": reuse_meta["unsloth_val_64"],
        "wall_s": round(time.time() - t0, 2),
    }
    (out_dir / "jinja_prep_summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"[prep-cdq-1m] COMPLETE in {summary['wall_s']}s | seqs={summary['train_seqs']} ({summary['total_tokens']:,} tok) "
        f"comp={summary['composition']} ctrl_toks={ctrl_tok_cnt:,}",
        flush=True,
    )


def cmd_probe_e18a(args: argparse.Namespace) -> None:
    """E18a Read-Only Forensic X-Ray on L40S (layer-by-layer streaming, peak VRAM ~14 GB, ~3 min, ~$0.15):
      1. Streams BF16, Unsloth UD-IQ2_XXS, and Nagi E17 through all 52 layers on val_64 (65,536 tokens).
      2. Logs per-layer (il=0..51) FineWeb vs Harmony hidden-state relative L2 error & ffn_down norm ratios.
      3. Runs exact 4-Way Cross-Swap on val_64: (U_body,U_head), (N_body,N_head), (N_body,U_head), (U_body,N_head).
      4. Measures exact empirical logit slope beta_all, beta_top10, var_ratio, margin ratio, Fisher Var_P(dz),
         and FineWeb [0..12] vs [12..20] oracle-overfit split.
      5. Sweeps T12d zero-byte output_norm.weight scalar gamma in [0.96..1.12] across all 5 channels.
    """
    from nagi_quant.post_rco_codecs import dequantize_blocks_torch, read_tensor_raw
    from nagi_quant.run_apex import _apply_rope_norm, _rms_norm

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    out_dir = Path(args.out)
    prep_dir = Path(args.prep_dir)
    bf16_path = Path(args.bf16_gguf)
    unsloth_path = Path(args.unsloth_gguf)
    nagi_path = Path(args.nagi_gguf)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    vb = torch.load(prep_dir / "teacher_val_jinja_64.pt", map_location="cpu", weights_only=True)
    val_t, val_slices, ctrl_ids = vb["val"], vb["slices"], list(vb["ctrl_ids"])
    ids = val_t["input_ids"]  # (64, 1024)
    n_val, seq_len = ids.shape
    fw_a, fw_b = int(val_slices["fineweb"][0]), int(val_slices["fineweb"][1])

    kv, bf16_tidx = read_gguf_index(bf16_path)
    _, u_tidx = read_gguf_index(unsloth_path)
    _, n_tidx = read_gguf_index(nagi_path)

    arch = str(kv.get("general.architecture", "muse-glimmer"))
    n_layer = int(kv.get(f"{arch}.block_count", 52))
    n_head = int(kv.get(f"{arch}.attention.head_count", 32))
    n_head_kv = int(kv.get(f"{arch}.attention.head_count_kv", 2))
    head_dim = int(kv.get(f"{arch}.attention.key_length", 128))
    rms_eps = float(kv.get(f"{arch}.attention.layer_norm_rms_epsilon", 1e-5))
    post_norm_eps = 1e-8
    logit_scale = float(kv.get(f"{arch}.logit_scale", 0.19611613513818404))
    softcap = float(kv.get(f"{arch}.final_logit_softcapping", 20.0))
    rope_theta = float(kv.get(f"{arch}.rope.freq_base_swa", kv.get(f"{arch}.rope.freq_base", 500000.0)))
    kq_scale = 1.0 / math.sqrt(float(head_dim))

    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    pos = torch.arange(seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(pos, inv_freq)
    cos_rope = freqs.cos()[None, None, :, :]
    sin_rope = freqs.sin()[None, None, :, :]

    f_bf = open(bf16_path, "rb")
    f_u = open(unsloth_path, "rb")
    f_n = open(nagi_path, "rb")

    def _load_bf(nm: str) -> torch.Tensor:
        info = bf16_tidx[nm]
        raw = read_tensor_raw(f_bf, info)
        out_f, in_f = int(info.dims_gguf[1]), int(info.dims_gguf[0])
        return torch.from_numpy(raw.view(np.uint16).copy()).view(torch.bfloat16).reshape(out_f, in_f).to(device)

    def _load_q(fh: Any, tidx: Any, nm: str) -> torch.Tensor:
        info = tidx[nm]
        raw = read_tensor_raw(fh, info)
        out_f, in_f = int(info.dims_gguf[1]), int(info.dims_gguf[0])
        return dequantize_blocks_torch(raw, info.qtype_id, device=device, out_dtype=torch.bfloat16).reshape(out_f, in_f)

    def _load_f32(fh: Any, tidx: Any, nm: str) -> torch.Tensor:
        info = tidx[nm]
        raw = read_tensor_raw(fh, info)
        return torch.from_numpy(raw.view(np.float32).copy()).to(device)

    def _rel_err(xq: torch.Tensor, xb: torch.Tensor, s0: int, s1: int) -> float:
        diff2 = (xq[s0:s1].float() - xb[s0:s1].float()).square().sum().item()
        base2 = xb[s0:s1].float().square().sum().item()
        return round(math.sqrt(diff2 / max(base2, 1e-12)), 6)

    def _run_layer(
        x: torch.Tensor,
        fh: Any,
        tidx: Any,
        is_bf: bool,
        il: int,
        is_swa: bool,
        bs: int = 8,
    ) -> Tuple[torch.Tensor, float, float]:
        p = f"blk.{il}"
        ld = (lambda nm: _load_bf(nm)) if is_bf else (lambda nm: _load_q(fh, tidx, nm))
        anorm = _load_f32(fh, tidx, f"{p}.attn_norm.weight")
        qnorm = _load_f32(fh, tidx, f"{p}.attn_q_norm.weight")
        knorm = _load_f32(fh, tidx, f"{p}.attn_k_norm.weight")
        panorm = _load_f32(fh, tidx, f"{p}.post_attention_norm.weight")
        wq, wk, wv, wg, wo = (ld(f"{p}.{s}.weight") for s in ("attn_q", "attn_k", "attn_v", "attn_gate", "attn_output"))
        for s in range(0, n_val, bs):
            s1 = min(n_val, s + bs)
            ai = _rms_norm(x[s:s1], anorm, rms_eps)
            b_c, t_c, _ = ai.shape
            q = _rms_norm(F.linear(ai, wq).view(b_c, t_c, n_head, head_dim), qnorm, rms_eps).transpose(1, 2)
            k = _rms_norm(F.linear(ai, wk).view(b_c, t_c, n_head_kv, head_dim), knorm, rms_eps).transpose(1, 2)
            v = F.linear(ai, wv).view(b_c, t_c, n_head_kv, head_dim).transpose(1, 2)
            if is_swa:
                q = _apply_rope_norm(q, cos_rope, sin_rope)
                k = _apply_rope_norm(k, cos_rope, sin_rope)
            ao = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=kq_scale, enable_gqa=True)
            ao = ao.transpose(1, 2).contiguous().view(b_c, t_c, n_head * head_dim)
            gate = torch.sigmoid(F.linear(ai, wg).float()).to(ao.dtype)
            x[s:s1].add_(_rms_norm(F.linear(ao * gate, wo), panorm, post_norm_eps))
        del wq, wk, wv, wg, wo, anorm, qnorm, knorm, panorm

        fnorm = _load_f32(fh, tidx, f"{p}.ffn_norm.weight")
        pfnorm = _load_f32(fh, tidx, f"{p}.post_ffw_norm.weight")
        fg, fu, fd = (ld(f"{p}.{s}.weight") for s in ("ffn_gate", "ffn_up", "ffn_down"))
        fw_fd_sq, hm_fd_sq = 0.0, 0.0
        for s in range(0, n_val, bs):
            s1 = min(n_val, s + bs)
            hi = _rms_norm(x[s:s1], fnorm, rms_eps)
            mid = F.silu(F.linear(hi, fg)) * F.linear(hi, fu)
            raw_fd = F.linear(mid, fd)
            if s < fw_b:
                k_fw = min(s1, fw_b) - s
                fw_fd_sq += float(raw_fd[:k_fw].float().square().mean().item()) * k_fw
                if k_fw < (s1 - s):
                    hm_fd_sq += float(raw_fd[k_fw:].float().square().mean().item()) * (s1 - s - k_fw)
            else:
                hm_fd_sq += float(raw_fd.float().square().mean().item()) * (s1 - s)
            x[s:s1].add_(_rms_norm(raw_fd, pfnorm, post_norm_eps))
        del fg, fu, fd, fnorm, pfnorm
        return x, math.sqrt(fw_fd_sq / max(1, fw_b - fw_a)), math.sqrt(hm_fd_sq / max(1, n_val - fw_b))

    with torch.no_grad():
        skip_bf16 = bool(getattr(args, "skip_bf16", False))
        ids_gpu = ids.to(device)
        if not skip_bf16:
            eb = _load_bf("token_embd.weight")
            X_bf = _rms_norm(F.embedding(ids_gpu, eb), None, rms_eps)
            del eb
        else:
            X_bf = None
        eu = _load_q(f_u, u_tidx, "token_embd.weight")
        X_u = _rms_norm(F.embedding(ids_gpu, eu), None, rms_eps)
        del eu
        en = _load_q(f_n, n_tidx, "token_embd.weight")
        X_n = _rms_norm(F.embedding(ids_gpu, en), None, rms_eps)
        del en
        torch.cuda.empty_cache()

        layer_trace: List[Dict[str, Any]] = []
        for il in range(n_layer):
            is_swa = (il % 4 != 3)
            if not skip_bf16:
                X_bf, bf_fd_fw, bf_fd_hm = _run_layer(X_bf, f_bf, bf16_tidx, True, il, is_swa)
            X_u, u_fd_fw, u_fd_hm = _run_layer(X_u, f_u, u_tidx, False, il, is_swa)
            X_n, n_fd_fw, n_fd_hm = _run_layer(X_n, f_n, n_tidx, False, il, is_swa)
            if not skip_bf16:
                rec = {
                    "il": il,
                    "u_fw_rel": _rel_err(X_u, X_bf, fw_a, fw_b),
                    "n_fw_rel": _rel_err(X_n, X_bf, fw_a, fw_b),
                    "u_hm_rel": _rel_err(X_u, X_bf, fw_b, n_val),
                    "n_hm_rel": _rel_err(X_n, X_bf, fw_b, n_val),
                    "n_fd_norm_ratio_fw": round(n_fd_fw / max(bf_fd_fw, 1e-12), 4),
                    "u_fd_norm_ratio_fw": round(u_fd_fw / max(bf_fd_fw, 1e-12), 4),
                    "n_fd_norm_ratio_hm": round(n_fd_hm / max(bf_fd_hm, 1e-12), 4),
                }
                layer_trace.append(rec)
                if il % 8 == 0 or il in (18, 19, n_layer - 1):
                    print(
                        f"[e18a] L{il:02d}: FW_err N={rec['n_fw_rel']:.4f} vs U={rec['u_fw_rel']:.4f} | "
                        f"HM_err N={rec['n_hm_rel']:.4f} vs U={rec['u_hm_rel']:.4f} | fd_norm_fw N={rec['n_fd_norm_ratio_fw']:.3f}",
                        flush=True,
                    )
            elif il % 16 == 0 or il == n_layer - 1:
                print(f"[e18a-fast] streamed L{il:02d} ({time.time()-t0:.1f}s)", flush=True)

        # Final output_norm states
        norm_u = _load_f32(f_u, u_tidx, "output_norm.weight")
        norm_n = _load_f32(f_n, n_tidx, "output_norm.weight")
        H_u = _rms_norm(X_u, norm_u, rms_eps)
        H_n = _rms_norm(X_n, norm_n, rms_eps)
        if not skip_bf16:
            norm_bf = _load_f32(f_bf, bf16_tidx, "output_norm.weight")
            H_bf = _rms_norm(X_bf, norm_bf, rms_eps)
            del X_bf
        else:
            H_bf = None
        norm_n_vs_u = float(norm_n.norm().item() / max(1e-12, norm_u.norm().item()))
        del X_u, X_n
        torch.cuda.empty_cache()

        ctrl_t = torch.tensor(ctrl_ids, dtype=torch.long, device=device)

        def _eval_head_pair(H_in: torch.Tensor, W_head: torch.Tensor, scale: float = 1.0) -> Tuple[Dict[str, Any], List[float]]:
            kl_list: List[float] = []
            m_list: List[float] = []
            fl_list: List[float] = []
            ctrl_kl_sum, ctrl_tok_cnt = 0.0, 0.0
            for pos_i in range(0, n_val, 4):
                e_i = min(n_val, pos_i + 4)
                logits = F.linear(H_in[pos_i:e_i], W_head)[:, :-1, :].float() * (logit_scale * scale)
                if softcap > 0.0:
                    logits = softcap * torch.tanh(logits / softcap)
                t_idx = val_t["top_idx"][pos_i:e_i].to(device, dtype=torch.long)
                t_prob = val_t["top_prob"][pos_i:e_i].to(device)
                t_tail = val_t["tail_prob"][pos_i:e_i].to(device)
                next_tok = ids_gpu[pos_i:e_i, 1:]
                cm_b = torch.isin(next_tok, ctrl_t)
                for bi in range(e_i - pos_i):
                    cm_i = cm_b[bi : bi + 1]
                    _, kl_v, m_v, fl_v, ckl_v = _weighted_mopkl_loss_and_metrics(
                        logits[bi : bi + 1], t_idx[bi : bi + 1], t_prob[bi : bi + 1], t_tail[bi : bi + 1],
                        ctrl_mask=cm_i, ctrl_weight=1.0, lambda_margin=0.20, margin_cap=2.0,
                    )
                    kl_list.append(float(kl_v.item()))
                    m_list.append(float(m_v.item()))
                    fl_list.append(100.0 * float(fl_v.item()))
                    c_cnt = float(cm_i.sum().item())
                    if c_cnt > 0:
                        ctrl_kl_sum += float(ckl_v.item()) * c_cnt
                        ctrl_tok_cnt += c_cnt

            def _agg(vals: List[float], digits: int) -> Dict[str, float]:
                d = {"overall": round(float(np.mean(vals)), digits)}
                for k, (a, b) in val_slices.items():
                    d[k] = round(float(np.mean(vals[a:b])), digits)
                return d

            kl_d = _agg(kl_list, 6)
            kl_d["jinja_ctrl"] = round(ctrl_kl_sum / max(ctrl_tok_cnt, 1.0), 6)
            m_d = _agg(m_list, 6)
            fl_d = _agg(fl_list, 3)
            return {
                "kl": kl_d,
                "margin": m_d,
                "flip_pct": fl_d,
                "fw_0_12_kl": round(float(np.mean(kl_list[fw_a : fw_a + 12])), 6),
                "fw_12_20_kl": round(float(np.mean(kl_list[fw_a + 12 : fw_b])), 6),
                "fw_per_seq_kl": [round(float(v), 6) for v in kl_list[fw_a:fw_b]],
            }, kl_list

        # 4-Way Cross-Swap
        W_u = _load_q(f_u, u_tidx, "output.weight")
        uu_res, _ = _eval_head_pair(H_u, W_u)
        nu_res, _ = _eval_head_pair(H_n, W_u)
        del W_u
        torch.cuda.empty_cache()

        W_n = _load_q(f_n, n_tidx, "output.weight")
        nn_res, _ = _eval_head_pair(H_n, W_n)
        un_res, _ = _eval_head_pair(H_u, W_n)

        # T12d output_norm scalar sweep on (N_body, N_head)
        t12d_sweep: List[Dict[str, Any]] = []
        for g_val in (0.94, 0.96, 0.98, 0.99, 1.00, 1.01, 1.02, 1.03, 1.04, 1.05, 1.06, 1.08, 1.10, 1.12):
            r_g, _ = _eval_head_pair(H_n, W_n, scale=g_val)
            t12d_sweep.append({
                "gamma": g_val,
                "overall_kl": r_g["kl"]["overall"],
                "fineweb_kl": r_g["kl"]["fineweb"],
                "jinja_math_kl": r_g["kl"]["jinja_math"],
                "jinja_code_kl": r_g["kl"]["jinja_code"],
                "jinja_sci_kl": r_g["kl"]["jinja_sci"],
                "jinja_ctrl_kl": r_g["kl"]["jinja_ctrl"],
                "fineweb_margin": r_g["margin"]["fineweb"],
                "overall_margin": r_g["margin"]["overall"],
            })
            print(
                f"[e18a T12d] gamma={g_val:.2f}: overall={r_g['kl']['overall']:.6f} FW={r_g['kl']['fineweb']:.6f} "
                f"Math={r_g['kl']['jinja_math']:.6f} Ctrl={r_g['kl']['jinja_ctrl']:.6f} FW_marg={r_g['margin']['fineweb']:.6f}",
                flush=True,
            )

        # Exact Logit Contraction & Fisher-KL Audit (using saved BF16 top-K teacher probs when skip_bf16=True!)
        fw_list = list(range(fw_a, fw_b))
        hm_list = list(range(fw_b, min(n_val, fw_b + 20)))
        W_u = _load_q(f_u, u_tidx, "output.weight")
        if not skip_bf16:
            W_bf = _load_bf("output.weight")
            def _logit_forensics(H_q: torch.Tensor, W_q: torch.Tensor, idxs: Sequence[int]) -> Dict[str, float]:
                cov_all = var_b_all = var_q_all = mse_num = mse_den = 0.0
                cov_t10 = var_b_t10 = fisher_kl_sum = 0.0
                mp_sum = mq_sum = tok_cnt = 0.0
                for s_i in range(0, len(idxs), 2):
                    sl = list(idxs[s_i : s_i + 2])
                    zb = F.linear(H_bf[sl], W_bf)[:, :-1, :].float() * logit_scale
                    zq = F.linear(H_q[sl], W_q)[:, :-1, :].float() * logit_scale
                    if softcap > 0.0:
                        zb = softcap * torch.tanh(zb / softcap)
                        zq = softcap * torch.tanh(zq / softcap)
                    mse_num += float((zq - zb).square().sum().item())
                    mse_den += float(zb.square().sum().item())
                    zb_c = zb - zb.mean(dim=-1, keepdim=True)
                    zq_c = zq - zq.mean(dim=-1, keepdim=True)
                    cov_all += float((zq_c * zb_c).sum().item())
                    var_b_all += float(zb_c.square().sum().item())
                    var_q_all += float(zq_c.square().sum().item())
                    topv, topi = torch.topk(zb, k=10, dim=-1)
                    zqt = torch.gather(zq, dim=-1, index=topi)
                    topv_c = topv - topv.mean(dim=-1, keepdim=True)
                    zqt_c = zqt - zqt.mean(dim=-1, keepdim=True)
                    cov_t10 += float((zqt_c * topv_c).sum().item())
                    var_b_t10 += float(topv_c.square().sum().item())
                    p_full = F.softmax(zb, dim=-1)
                    dz = zq - zb
                    mean_dz = (p_full * dz).sum(dim=-1, keepdim=True)
                    var_p_dz = (p_full * (dz - mean_dz).square()).sum(dim=-1)
                    fisher_kl_sum += float((0.5 * var_p_dz).sum().item())
                    mp = topv[..., 0] - topv[..., 1]
                    mq = zqt[..., 0] - zqt[..., 1]
                    mp_sum += float(mp.sum().item())
                    mq_sum += float(mq.sum().item())
                    tok_cnt += float(mp.numel())
                return {
                    "rel_l2_mse": round(mse_num / max(mse_den, 1e-12), 6),
                    "beta_all": round(cov_all / max(var_b_all, 1e-12), 6),
                    "var_ratio_all": round(var_q_all / max(var_b_all, 1e-12), 6),
                    "beta_top10": round(cov_t10 / max(var_b_t10, 1e-12), 6),
                    "margin_ratio_q_over_p": round(mq_sum / max(mp_sum, 1e-12), 6),
                    "fisher_half_var_p_dz": round(fisher_kl_sum / max(tok_cnt, 1.0), 6),
                }
            w_bf_n = float(W_bf.float().norm().item())
            w_n_ratio = float(W_n.float().norm().item()) / max(w_bf_n, 1e-12)
            w_u_ratio = float(W_u.float().norm().item()) / max(w_bf_n, 1e-12)
            h_bf_fw = float(H_bf[fw_a:fw_b].float().norm().item())
            h_bf_hm = float(H_bf[fw_b:n_val].float().norm().item())
            forensics = {
                "nagi_fw": _logit_forensics(H_n, W_n, fw_list),
                "unsloth_fw": _logit_forensics(H_u, W_u, fw_list),
                "nagi_hm": _logit_forensics(H_n, W_n, hm_list),
                "unsloth_hm": _logit_forensics(H_u, W_u, hm_list),
                "output_norm_l2_ratio_nagi_vs_unsloth": round(norm_n_vs_u, 6),
                "output_weight_l2_ratio_nagi_vs_bf16": round(w_n_ratio, 6),
                "output_weight_l2_ratio_unsloth_vs_bf16": round(w_u_ratio, 6),
                "final_H_l2_ratio_fw_nagi_vs_bf16": round(float(H_n[fw_a:fw_b].float().norm().item()) / max(h_bf_fw, 1e-12), 6),
                "final_H_l2_ratio_fw_unsloth_vs_bf16": round(float(H_u[fw_a:fw_b].float().norm().item()) / max(h_bf_fw, 1e-12), 6),
                "final_H_l2_ratio_hm_nagi_vs_bf16": round(float(H_n[fw_b:n_val].float().norm().item()) / max(h_bf_hm, 1e-12), 6),
                "final_H_l2_ratio_hm_unsloth_vs_bf16": round(float(H_u[fw_b:n_val].float().norm().item()) / max(h_bf_hm, 1e-12), 6),
            }
            del W_bf
        else:
            def _topk_forensics(H_q: torch.Tensor, W_q: torch.Tensor, idxs: Sequence[int]) -> Dict[str, float]:
                cov_t10 = var_b_t10 = var_q_t10 = fisher_kl_sum = 0.0
                mp_sum = mq_sum = tok_cnt = 0.0
                kl_toks_all: List[np.ndarray] = []
                for s_i in range(0, len(idxs), 4):
                    sl = list(idxs[s_i : s_i + 4])
                    zq = F.linear(H_q[sl], W_q)[:, :-1, :].float() * logit_scale
                    if softcap > 0.0:
                        zq = softcap * torch.tanh(zq / softcap)
                    lsm = F.log_softmax(zq, dim=-1)
                    t_idx = val_t["top_idx"][sl].to(device, dtype=torch.long)
                    tp = val_t["top_prob"][sl].to(device).float().clamp_min(1e-7)
                    tl = val_t["tail_prob"][sl].to(device).float().clamp_min(1e-7)
                    lp_q = torch.gather(lsm, dim=-1, index=t_idx)
                    lp_b = torch.log(tp)
                    # Top-10 slope (log-prob difference = exact logit difference!)
                    b10 = lp_b[..., :10] - lp_b[..., :10].mean(dim=-1, keepdim=True)
                    q10 = lp_q[..., :10] - lp_q[..., :10].mean(dim=-1, keepdim=True)
                    cov_t10 += float((q10 * b10).sum().item())
                    var_b_t10 += float(b10.square().sum().item())
                    var_q_t10 += float(q10.square().sum().item())
                    # Exact Fisher 0.5 * Var_P(dz) over Top-K
                    dz = lp_q - lp_b
                    w_p = tp / tp.sum(dim=-1, keepdim=True).clamp_min(1e-7)
                    mdz = (w_p * dz).sum(dim=-1, keepdim=True)
                    fisher_kl_sum += float((0.5 * (w_p * (dz - mdz).square()).sum(dim=-1)).sum().item())
                    mp = lp_b[..., 0] - lp_b[..., 1]
                    mq = lp_q[..., 0] - lp_q[..., 1]
                    mp_sum += float(mp.sum().item())
                    mq_sum += float(mq.sum().item())
                    tok_cnt += float(mp.numel())
                    s_top = torch.exp(lp_q).sum(dim=-1).clamp(0.0, 1.0 - 1e-7)
                    fkl = (tp * (lp_b - lp_q)).sum(dim=-1) + tl * (torch.log(tl) - torch.log((1.0 - s_top).clamp_min(1e-7)))
                    kl_toks_all.append(fkl.reshape(-1).cpu().numpy())
                arr = np.concatenate(kl_toks_all)
                return {
                    "beta_top10": round(cov_t10 / max(var_b_t10, 1e-12), 6),
                    "var_ratio_top10": round(var_q_t10 / max(var_b_t10, 1e-12), 6),
                    "margin_ratio_q_over_p": round(mq_sum / max(mp_sum, 1e-12), 6),
                    "fisher_half_var_p_dz": round(fisher_kl_sum / max(tok_cnt, 1.0), 6),
                    "tok_kl_p50": round(float(np.percentile(arr, 50)), 6),
                    "tok_kl_p90": round(float(np.percentile(arr, 90)), 6),
                    "tok_kl_p99": round(float(np.percentile(arr, 99)), 6),
                    "tok_kl_max": round(float(np.max(arr)), 4),
                    "frac_tok_kl_gt_1": round(float((arr > 1.0).mean()), 5),
                }
            forensics = {
                "nagi_fw": _topk_forensics(H_n, W_n, fw_list),
                "unsloth_fw": _topk_forensics(H_u, W_u, fw_list),
                "nagi_body_unsloth_head_fw": _topk_forensics(H_n, W_u, fw_list),
                "unsloth_body_nagi_head_fw": _topk_forensics(H_u, W_n, fw_list),
                "nagi_hm": _topk_forensics(H_n, W_n, hm_list),
                "unsloth_hm": _topk_forensics(H_u, W_u, hm_list),
                "output_norm_l2_ratio_nagi_vs_unsloth": round(norm_n_vs_u, 6),
            }
        del W_u, W_n

    f_bf.close()
    f_u.close()
    f_n.close()

    # Attribution math for FineWeb KL delta (nn - uu):
    #   head_only = un - uu, body_only = nu - uu
    d_total_fw = nn_res["kl"]["fineweb"] - uu_res["kl"]["fineweb"]
    d_body_fw = nu_res["kl"]["fineweb"] - uu_res["kl"]["fineweb"]
    d_head_fw = un_res["kl"]["fineweb"] - uu_res["kl"]["fineweb"]
    summary = {
        "stage": "probe_e18a",
        "wall_s": round(time.time() - t0, 2),
        "cross_swap": {
            "U_body_U_head": uu_res,
            "N_body_N_head": nn_res,
            "N_body_U_head": nu_res,
            "U_body_N_head": un_res,
        },
        "fineweb_attribution": {
            "delta_total_nn_minus_uu": round(d_total_fw, 6),
            "delta_body_only_nu_minus_uu": round(d_body_fw, 6),
            "delta_head_only_un_minus_uu": round(d_head_fw, 6),
            "delta_interaction": round(d_total_fw - d_body_fw - d_head_fw, 6),
        },
        "logit_forensics": forensics,
        "t12d_sweep": t12d_sweep,
        "layer_trace": layer_trace,
    }
    (out_dir / "e18a_diagnostic.json").write_text(json.dumps(summary, indent=2))
    print(f"[e18a] COMPLETE in {summary['wall_s']}s | FW_attr={summary['fineweb_attribution']}", flush=True)
    print(f"[e18a] FORENSICS: {json.dumps(forensics, indent=2)}", flush=True)


# ---------------------------------------------------------------------------
# 7. POOLED-EVAL-V2: Single-Pool 1,064-Prompt Longest-First Eval + Dual Grading
# ---------------------------------------------------------------------------

def _start_llama_server_v2(
    gguf_path: Path,
    port: int,
    ctx_size: int = 3072,
    parallel: int = 96,
    threads_http: int = 16,
    reasoning_effort: str = "low",
    ngl: int = 99,
) -> Tuple[subprocess.Popen, Path]:
    srv_bin = _find_bin("llama-server")
    log_path = Path(tempfile.gettempdir()) / f"llama_server_{port}.log"
    cmd = [
        srv_bin,
        "-m", str(gguf_path),
        "-ngl", str(ngl),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--ctx-size", str(ctx_size * parallel),
        "--parallel", str(parallel),
        "--threads-http", str(threads_http),
        "--jinja",
        "--chat-template-kwargs", json.dumps({"reasoning_effort": reasoning_effort}),
        "-fa", "on",
    ]
    log_f = open(log_path, "wb")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
    proc._log_file = log_f  # type: ignore[attr-defined]
    try:
        _wait_server(port, timeout_s=300)
    except Exception:
        _stop_llama_server(proc, log_path, dump_tail=True)
        raise
    return proc, log_path


def _chat_one_full(
    port: int,
    user_msg: str,
    max_tokens: int,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 1,
    seed: Optional[int] = None,
) -> Tuple[str, str, int, int]:
    """Run /v1/chat/completions and return (content, reasoning_content, prompt_tokens, completion_tokens)."""
    payload_dict: Dict[str, Any] = {
        "messages": [{"role": "user", "content": user_msg}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "cache_prompt": False,
    }
    if seed is not None:
        payload_dict["seed"] = int(seed)
    payload = json.dumps(payload_dict).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=2400) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    usage = data.get("usage") or {}
    return (
        str(msg.get("content") or ""),
        str(msg.get("reasoning_content") or ""),
        int(usage.get("prompt_tokens", 0)),
        int(usage.get("completion_tokens", 0)),
    )


def _sort_pooled_eval_jobs(
    base_jobs: Sequence[Tuple[str, int, str, int]],
) -> List[Tuple[str, int, str, int]]:
    """Sort prompts longest-first WITHIN every task (preserving task order; MMLU engineering [170..199] first)."""
    task_order: List[str] = []
    by_task: Dict[str, List[Tuple[str, int, str, int]]] = {}
    for item in base_jobs:
        tk = item[0]
        if tk not in by_task:
            task_order.append(tk)
            by_task[tk] = []
        by_task[tk].append(item)

    ordered: List[Tuple[str, int, str, int]] = []
    for tk in task_order:
        items = by_task[tk]
        if tk == "mmlu":
            items.sort(key=lambda x: (0 if (170 <= int(x[1]) <= 199) else 1, -len(x[2]), int(x[1])))
        else:
            items.sort(key=lambda x: (-len(x[2]), int(x[1])))
        ordered.extend(items)
    return ordered


def cmd_pooled_eval_v2(args: argparse.Namespace) -> None:
    """Single-pool 1,064-prompt longest-first (MATH-500 -> MMLU-200 -> HE-164 -> JSON-200) evaluator.

    - FP16 KV cache untouched; single llama-server with --ctx-size --parallel --threads-http.
    - Incremental JSONL checkpointing every 4 completions OR >= 15s with fsync + SIGTERM flush (0 lost gens).
    - Longest-first prompt sorting within every task (MMLU engineering [170..199] first).
    - 3-channel loop audit (16-gram, short-motif spiral, arithmetic spiral) + dual-column grading.
    """
    t0 = time.time()
    out_dir = Path(args.out)
    cache_dir = Path(args.cache)
    gguf_path = Path(args.gguf)
    out_dir.mkdir(parents=True, exist_ok=True)

    benches = _load_eval_benchmarks(cache_dir)
    par = int(args.parallel)
    threads_http = int(args.threads_http)
    ctx_size = int(args.ctx_size)
    reasoning_effort = str(args.reasoning_effort)
    port = int(args.port)
    n_samples = max(1, int(getattr(args, "n_samples", 1)))
    seed_start = max(0, int(getattr(args, "seed_start", 0)))
    skip_json = bool(getattr(args, "skip_json", False))
    temperature = float(getattr(args, "temperature", 0.0))
    top_p = float(getattr(args, "top_p", 1.0))
    top_k = int(getattr(args, "top_k", 1 if temperature == 0.0 else 40))
    seed_base = int(getattr(args, "seed_base", 42))
    selected_tasks = [t.strip().lower() for t in str(getattr(args, "tasks", "math,mmlu,he,json")).split(",") if t.strip()]
    if skip_json:
        selected_tasks = [t for t in selected_tasks if t != "json"]

    # Build selected prompts ordered longest-first WITHIN every task
    letters = "ABCDEFGHIJ"
    uni_max = getattr(args, "max_tokens", None)
    task_max_tokens = {
        "math": int(uni_max if uni_max is not None else getattr(args, "math_max_tokens", 8192)),
        "mmlu": int(uni_max if uni_max is not None else getattr(args, "mmlu_max_tokens", 8192)),
        "he": int(uni_max if uni_max is not None else getattr(args, "he_max_tokens", 8192)),
        "json": int(uni_max if uni_max is not None else getattr(args, "json_max_tokens", 8192)),
    }
    base_jobs: List[Tuple[str, int, str, int]] = []
    math_start = max(0, int(getattr(args, "math_start", 0)))
    math_end = int(getattr(args, "math_end", 0))
    if "math" in selected_tasks:
        for idx, r in enumerate(benches["math500"]):
            if idx < math_start or (math_end > 0 and idx >= math_end):
                continue
            base_jobs.append((
                "math", idx,
                f"Solve the following math problem step by step and put your final answer in \\boxed{{}}.\n\n{r['problem']}",
                task_max_tokens["math"],
            ))
    if "mmlu" in selected_tasks:
        for idx, r in enumerate(benches["mmlu_pro_stem"]):
            opts = "\n".join(f"{letters[i]}) {opt}" for i, opt in enumerate(r["options"][:10]))
            base_jobs.append((
                "mmlu", idx,
                f"Solve this multiple-choice STEM question carefully. End your response with 'Answer: <LETTER>'.\n\n{r['question']}\n\n{opts}",
                task_max_tokens["mmlu"],
            ))
    if "he" in selected_tasks:
        for idx, r in enumerate(benches["humaneval"]):
            base_jobs.append((
                "he", idx,
                f"Complete the following Python function. Return only valid Python code inside a ```python``` block.\n\n```python\n{r['prompt']}\n```",
                task_max_tokens["he"],
            ))
    if "json" in selected_tasks:
        for idx, r in enumerate(benches["json200"]):
            base_jobs.append(("json", idx, str(r["prompt"]), task_max_tokens["json"]))

    base_jobs = _sort_pooled_eval_jobs(base_jobs)

    sample_ids = list(range(seed_start, seed_start + n_samples))
    jobs: List[Tuple[str, int, int, str, int]] = []
    for task, idx, prompt, max_tok in base_jobs:
        if task == "json":
            jobs.append((task, idx, 0, prompt, max_tok))
        else:
            for sid in sample_ids:
                jobs.append((task, idx, sid, prompt, max_tok))

    n_total = len(jobs)
    ckpt_path = out_dir / "pooled_ckpt.jsonl"
    completed: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
    if ckpt_path.exists():
        with open(ckpt_path, "r", encoding="utf-8") as cf:
            for line in cf:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    completed[(str(rec["task"]), int(rec["idx"]), int(rec.get("sample_id", 0)))] = rec
                except Exception:
                    continue
        print(f"[pooled-eval-v2] Resumed {len(completed)}/{n_total} items from {ckpt_path.name}", flush=True)

    pending = [j for j in jobs if (j[0], j[1], j[2]) not in completed]
    print(
        f"[pooled-eval-v2] Launching llama-server ({gguf_path.name}, par={par}, threads_http={threads_http}, "
        f"ctx_per_slot={ctx_size}, max_tok={task_max_tokens}, n_samples={n_samples}, seed_start={seed_start}, "
        f"skip_json={skip_json}, temp={temperature}, pending={len(pending)}/{n_total})...",
        flush=True,
    )

    flush_every = 4
    flush_interval_s = 15.0
    buf_lock = threading.Lock()
    stop_flag: List[bool] = [False]
    pending_buf: List[Dict[str, Any]] = []
    last_flush_ts = time.monotonic()

    def _flush_buf() -> int:
        nonlocal last_flush_ts
        with buf_lock:
            if not pending_buf:
                last_flush_ts = time.monotonic()
                return 0
            to_write = list(pending_buf)
            pending_buf.clear()
        with open(ckpt_path, "a", encoding="utf-8") as cf:
            for item in to_write:
                cf.write(json.dumps(item, ensure_ascii=False) + "\n")
            cf.flush()
            os.fsync(cf.fileno())
        with buf_lock:
            last_flush_ts = time.monotonic()
        return len(to_write)

    prev_sigterm: Any = None
    registered_sigterm = False
    if threading.current_thread() is threading.main_thread():
        def _on_sigterm(_signum: int, _frame: Any) -> None:
            stop_flag[0] = True

        prev_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)
        registered_sigterm = True

    t_gen0 = time.time()
    srv, log_path = _start_llama_server_v2(
        gguf_path, port=port, ctx_size=ctx_size, parallel=par,
        threads_http=threads_http, reasoning_effort=reasoning_effort, ngl=99,
    )
    server_err = False
    sigterm_aborted = False
    try:
        done_cnt = len(completed)
        last_log_cnt = done_cnt

        if pending:
            def _run_one(item: Tuple[str, int, int, str, int]) -> Dict[str, Any]:
                task, idx, sid, prompt, max_tok = item
                req_seed = (seed_base + sid * 10007 + idx) if (n_samples > 1 or seed_start > 0 or temperature > 0.0) else None
                c, r, pt, ct = _chat_one_full(
                    port, prompt, max_tokens=max_tok,
                    temperature=temperature, top_p=top_p, top_k=top_k, seed=req_seed,
                )
                return {
                    "task": task,
                    "idx": idx,
                    "sample_id": sid,
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "reasoning_content": r,
                    "content": c,
                }

            ex = concurrent.futures.ThreadPoolExecutor(max_workers=par)
            try:
                # Submit in strict longest-first order so tail drain overlaps!
                active_futs = {ex.submit(_run_one, j) for j in pending}
                while active_futs:
                    if stop_flag[0]:
                        sigterm_aborted = True
                        for rem_f in active_futs:
                            rem_f.cancel()
                        break
                    done_futs, active_futs = concurrent.futures.wait(
                        active_futs, timeout=1.0, return_when=concurrent.futures.FIRST_COMPLETED
                    )
                    first_fatal_exc: Optional[BaseException] = None
                    saw_abort_err = False
                    for fut in done_futs:
                        try:
                            rec = fut.result()
                        except Exception as exc:
                            srv_dead = callable(getattr(srv, "poll", None)) and (srv.poll() is not None)
                            is_sock_err = isinstance(
                                exc,
                                (
                                    ConnectionError,
                                    OSError,
                                    urllib.error.URLError,
                                    http.client.HTTPException,
                                ),
                            )
                            if stop_flag[0] or srv_dead:
                                saw_abort_err = True
                                continue
                            if is_sock_err and stop_flag[0]:
                                saw_abort_err = True
                                continue
                            if first_fatal_exc is None:
                                first_fatal_exc = exc
                            continue
                        completed[(rec["task"], rec["idx"], rec["sample_id"])] = rec
                        with buf_lock:
                            pending_buf.append(rec)
                        done_cnt += 1
                    srv_dead_now = callable(getattr(srv, "poll", None)) and (srv.poll() is not None)
                    if stop_flag[0] or saw_abort_err or srv_dead_now:
                        sigterm_aborted = True
                        for rem_f in active_futs:
                            if rem_f.done():
                                try:
                                    rec = rem_f.result()
                                except Exception:
                                    continue
                                completed[(rec["task"], rec["idx"], rec["sample_id"])] = rec
                                with buf_lock:
                                    pending_buf.append(rec)
                                done_cnt += 1
                            else:
                                rem_f.cancel()
                        break
                    if first_fatal_exc is not None:
                        _flush_buf()
                        raise first_fatal_exc
                    now_m = time.monotonic()
                    with buf_lock:
                        need_flush = bool(pending_buf) and (
                            len(pending_buf) >= flush_every
                            or (now_m - last_flush_ts) >= flush_interval_s
                            or done_cnt == n_total
                        )
                    if need_flush:
                        _flush_buf()
                        if (done_cnt - last_log_cnt) >= 32 or done_cnt == n_total:
                            last_log_cnt = done_cnt
                            dt = max(1e-3, time.time() - t_gen0)
                            tot_ct = sum(v["completion_tokens"] for v in completed.values())
                            print(
                                f"[pooled-eval-v2] {done_cnt}/{n_total} done ({100.0*done_cnt/n_total:.1f}%) "
                                f"tot_comp_tok={tot_ct:,} tok/s={tot_ct/dt:.1f} elapsed={dt:.1f}s",
                                flush=True,
                            )
            finally:
                _flush_buf()
                ex.shutdown(wait=(not sigterm_aborted), cancel_futures=True)

        if sigterm_aborted:
            print(
                f"[pooled-eval-v2] SIGTERM received: flushed {len(completed)}/{n_total} completed items cleanly to {ckpt_path.name}",
                flush=True,
            )
            sys.exit(143)

        gen_wall_s = round(time.time() - t_gen0, 2)

        # Canonical order matching jobs list
        ordered_recs = [completed[(t, i, s)] for t, i, s, _, _ in jobs]

        # Parallel /tokenize 3-channel loop detection across ALL items (legacy content-only & full reasoning+content)
        t_tok0 = time.time()
        legacy_texts = [r["content"] for r in ordered_recs]
        full_texts = [
            f"{r['reasoning_content']}\n{r['content']}" if r["reasoning_content"] else r["content"]
            for r in ordered_recs
        ]
        comp_tok_list = [int(r["completion_tokens"]) for r in ordered_recs]
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            toks_legacy = list(ex.map(lambda s: _tokenize_server(port, s, add_special=False), legacy_texts))
            toks_full = list(ex.map(lambda s: _tokenize_server(port, s, add_special=False), full_texts))
        health_legacy = analyze_generation_health(
            toks_legacy, texts=legacy_texts, completion_tokens_list=[len(t) for t in toks_legacy],
        )
        health_full = analyze_generation_health(
            toks_full, texts=full_texts, completion_tokens_list=comp_tok_list,
        )
        loop_rate_legacy_pct = round(100.0 * float(health_legacy.get("infinite_loop_rate", 0.0)), 3)
        loop_rate_full_pct = round(100.0 * float(health_full.get("infinite_loop_rate", 0.0)), 3)
        loop_reasons_full = dict(health_full.get("loop_reasons", {}))
        flagged_loops: List[Dict[str, Any]] = []
        for rec, rs in zip(ordered_recs, health_full.get("per_item_reasons", [])):
            if rs:
                flagged_loops.append({
                    "task": rec["task"],
                    "idx": rec["idx"],
                    "sample_id": rec.get("sample_id", 0),
                    "completion_tokens": int(rec["completion_tokens"]),
                    "loop_reason": str(rs),
                })
        print(
            f"[pooled-eval-v2] Parallel /tokenize 3-channel loop audit done in {time.time()-t_tok0:.1f}s | "
            f"legacy={loop_rate_legacy_pct}% full={loop_rate_full_pct}% reasons={loop_reasons_full} "
            f"flagged={[(x['task'], x['idx'], x['sample_id'], x['loop_reason']) for x in flagged_loops]}",
            flush=True,
        )
    except Exception:
        server_err = True
        raise
    finally:
        _flush_buf()
        _stop_llama_server(srv, log_path, dump_tail=server_err)
        if registered_sigterm:
            signal.signal(signal.SIGTERM, prev_sigterm)

    # Archive exact raw responses in gzipped JSONL
    raw_gz_path = out_dir / "raw_responses.jsonl.gz"
    with gzip.open(raw_gz_path, "wt", encoding="utf-8") as gf:
        for rec in ordered_recs:
            gf.write(json.dumps({
                "task": rec["task"],
                "idx": rec["idx"],
                "sample_id": rec.get("sample_id", 0),
                "prompt_tokens": rec["prompt_tokens"],
                "completion_tokens": rec["completion_tokens"],
                "reasoning_content": rec["reasoning_content"],
                "content": rec["content"],
            }, ensure_ascii=False) + "\n")

    from collections import Counter
    from nagi_quant.eval_harness import canonicalize_math_latex

    # Dual grading on the EXACT same outputs (sample_id=0 for legacy_comparable; avg@K & maj@K when n_samples > 1)
    math_ok = math_v2_ok = 0
    math_pct = math_v2_pct = math_avg_k_pct = math_maj_k_pct = 0.0
    math_flags: List[bool] = []
    math_v2_flags: List[bool] = []
    math_maj_flags: List[bool] = []
    if "math" in selected_tasks:
        math_rows = [
            (idx, row) for idx, row in enumerate(benches["math500"])
            if idx >= math_start and (math_end <= 0 or idx < math_end)
        ]
        n_m = len(math_rows)
        per_sample_ok = [0] * n_samples
        for idx, row in math_rows:
            gold_raw = str(row["answer"])
            gold_box = extract_math_boxed(f"\\boxed{{{gold_raw}}}")
            preds_k: List[str] = []
            for sid in sample_ids:
                rec = completed[("math", idx, sid)]
                pred = extract_math_boxed(rec["content"]) or extract_math_boxed(rec["reasoning_content"])
                ok_l = bool(pred == gold_box)
                ok_v2 = ok_l or math_answers_equiv_v2(pred, gold_raw)
                if sid == seed_start:
                    math_flags.append(ok_l)
                    math_v2_flags.append(ok_v2)
                if ok_v2:
                    per_sample_ok[sid - seed_start] += 1
                if pred:
                    preds_k.append(pred)
            if preds_k:
                canon_cnt = Counter(canonicalize_math_latex(p) for p in preds_k)
                top_c = canon_cnt.most_common(1)[0][0]
                rep = next(p for p in preds_k if canonicalize_math_latex(p) == top_c)
                math_maj_flags.append(math_answers_equiv_v2(rep, gold_raw))
            else:
                math_maj_flags.append(False)
        math_ok = sum(1 for f in math_flags if f)
        math_v2_ok = sum(1 for f in math_v2_flags if f)
        math_pct = round(100.0 * math_ok / max(1, n_m), 2)
        math_v2_pct = round(100.0 * math_v2_ok / max(1, n_m), 2)
        math_avg_k_pct = round(100.0 * (sum(per_sample_ok) / n_samples) / max(1, n_m), 2)
        math_maj_k_pct = round(100.0 * sum(1 for f in math_maj_flags if f) / max(1, n_m), 2)

    mmlu_leg_ok = mmlu_v2_ok = 0
    mmlu_leg_pct = mmlu_v2_pct = mmlu_avg_k_pct = mmlu_maj_k_pct = 0.0
    mmlu_leg_flags: List[bool] = []
    mmlu_v2_flags: List[bool] = []
    mmlu_maj_flags: List[bool] = []
    mmlu_flips: List[Dict[str, Any]] = []
    if "mmlu" in selected_tasks:
        n_mm = len(benches["mmlu_pro_stem"])
        per_sample_mm = [0] * n_samples
        for idx, row in enumerate(benches["mmlu_pro_stem"]):
            gold = str(row["answer"]).strip().upper()
            preds_k_mm: List[str] = []
            for sid in sample_ids:
                rec = completed[("mmlu", idx, sid)]
                c, r = rec["content"], rec["reasoning_content"]
                p_leg = _extract_mc_letter(c) or _extract_mc_letter(r)
                p_v2 = _extract_mc_letter_v2(c) or _extract_mc_letter_v2(r)
                ok_leg = bool(p_leg == gold)
                ok_v2 = bool(p_v2 == gold)
                if sid == seed_start:
                    mmlu_leg_flags.append(ok_leg)
                    mmlu_v2_flags.append(ok_v2)
                    if p_leg != p_v2 or ok_leg != ok_v2:
                        mmlu_flips.append({
                            "idx": idx,
                            "gold": gold,
                            "legacy_pred": p_leg,
                            "v2_pred": p_v2,
                            "legacy_ok": ok_leg,
                            "v2_ok": ok_v2,
                            "content_tail": c[-160:],
                        })
                if ok_v2:
                    per_sample_mm[sid - seed_start] += 1
                if p_v2:
                    preds_k_mm.append(p_v2)
            if preds_k_mm:
                maj_letter = Counter(preds_k_mm).most_common(1)[0][0]
                mmlu_maj_flags.append(maj_letter == gold)
            else:
                mmlu_maj_flags.append(False)
        mmlu_leg_ok = sum(1 for f in mmlu_leg_flags if f)
        mmlu_v2_ok = sum(1 for f in mmlu_v2_flags if f)
        mmlu_leg_pct = round(100.0 * mmlu_leg_ok / max(1, n_mm), 2)
        mmlu_v2_pct = round(100.0 * mmlu_v2_ok / max(1, n_mm), 2)
        mmlu_avg_k_pct = round(100.0 * (sum(per_sample_mm) / n_samples) / max(1, n_mm), 2)
        mmlu_maj_k_pct = round(100.0 * sum(1 for f in mmlu_maj_flags if f) / max(1, n_mm), 2)

    he_ok = 0
    he_pct = he_avg_k_pct = 0.0
    he_flags: List[bool] = []
    if "he" in selected_tasks:
        he_all_jobs = [
            (row["prompt"], completed[("he", idx, sid)]["content"], row["test"], row["entry_point"])
            for idx, row in enumerate(benches["humaneval"])
            for sid in sample_ids
        ]
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            he_all_flags = list(ex.map(lambda a: _grade_humaneval_one(*a), he_all_jobs))
        he_flags = [he_all_flags[i * n_samples] for i in range(len(benches["humaneval"]))]
        he_ok = sum(1 for f in he_flags if f)
        he_pct = round(100.0 * he_ok / max(1, len(he_flags)), 2)
        he_avg_k_pct = round(100.0 * sum(1 for f in he_all_flags if f) / max(1, len(he_all_flags)), 2)

    strict_json_pct = fenced_json_pct = 0.0
    if "json" in selected_tasks:
        json_recs_0 = [completed[("json", i, 0)] for i in range(len(benches["json200"]))]
        jres = evaluate_json_schema_compliance(
            [rec["content"] for rec in json_recs_0],
            [row["schema"] for row in benches["json200"]],
        )
        strict_json_pct = round(100.0 * float(jres["strict_pass_rate"]), 2)
        fenced_json_pct = round(100.0 * float(jres["fenced_pass_rate"]), 2)

    # Per-task token & truncation telemetry
    per_task_stats: Dict[str, Any] = {}
    total_crossed_2048 = 0
    for tk in selected_tasks:
        recs_t = [r for r in ordered_recs if r["task"] == tk]
        cts = [int(r["completion_tokens"]) for r in recs_t]
        pts = [int(r["prompt_tokens"]) for r in recs_t]
        mx = task_max_tokens[tk]
        n_trunc = sum(1 for c in cts if c >= mx - 4)
        n_cross = sum(1 for p, c in zip(pts, cts) if (p + c) > 2048)
        total_crossed_2048 += n_cross
        per_task_stats[tk] = {
            "n": len(recs_t),
            "max_tokens": mx,
            "n_truncated": n_trunc,
            "n_crossed_2048_ctx": n_cross,
            "mean_prompt_tokens": round(float(np.mean(pts)), 2) if pts else 0.0,
            "mean_tokens": round(float(np.mean(cts)), 2) if cts else 0.0,
            "p50_tokens": round(float(np.percentile(cts, 50)), 1) if cts else 0.0,
            "p90_tokens": round(float(np.percentile(cts, 90)), 1) if cts else 0.0,
            "p99_tokens": round(float(np.percentile(cts, 99)), 1) if cts else 0.0,
        }

    tot_comp_toks = sum(int(r["completion_tokens"]) for r in ordered_recs)
    active_3 = [x for tk, x in (("mmlu", mmlu_leg_pct), ("math", math_pct), ("he", he_pct)) if tk in selected_tasks]
    active_3_v2 = [x for tk, x in (("mmlu", mmlu_v2_pct), ("math", math_v2_pct), ("he", he_pct)) if tk in selected_tasks]
    macro_legacy = round(sum(active_3) / max(1, len(active_3)), 2)
    macro_v2 = round(sum(active_3_v2) / max(1, len(active_3_v2)), 2)

    summary = {
        "stage": "pooled_eval_v2",
        "gguf": gguf_path.name,
        "bytes": gguf_path.stat().st_size,
        "gib": round(gguf_path.stat().st_size / (1024**3), 4),
        "parallel": par,
        "threads_http": threads_http,
        "ctx_size": ctx_size,
        "task_max_tokens": task_max_tokens,
        "tasks": selected_tasks,
        "n_samples": n_samples,
        "seed_start": seed_start,
        "sample_ids": sample_ids,
        "skip_json": skip_json,
        "temperature": temperature,
        "top_p": top_p,
        "reasoning_effort": reasoning_effort,
        "n_total": n_total,
        "tot_completion_tokens": tot_comp_toks,
        "gen_wall_s": gen_wall_s,
        "tok_per_s": round(tot_comp_toks / max(1e-3, gen_wall_s), 1),
        "raw_responses_path": str(raw_gz_path),
        "legacy_comparable": {
            "math500_ok": math_ok,
            "math500_pct": math_pct,
            "mmlu_pro_stem_ok": mmlu_leg_ok,
            "mmlu_pro_stem_pct": mmlu_leg_pct,
            "humaneval_ok": he_ok,
            "humaneval_pct": he_pct,
            "strict_json_pct": strict_json_pct,
            "fenced_json_pct": fenced_json_pct,
            "loop_rate_legacy_pct": loop_rate_legacy_pct,
            "macro_3bench_pct": macro_legacy,
        },
        "strict_audit_v2": {
            "math500_v2_ok": math_v2_ok,
            "math500_v2_pct": math_v2_pct,
            "math500_legacy_vs_v2_delta_ok": math_v2_ok - math_ok,
            "math500_avg_k_pct": math_avg_k_pct,
            "math500_maj_k_pct": math_maj_k_pct,
            "mmlu_pro_stem_v2_ok": mmlu_v2_ok,
            "mmlu_pro_stem_v2_pct": mmlu_v2_pct,
            "mmlu_pro_stem_avg_k_pct": mmlu_avg_k_pct,
            "mmlu_pro_stem_maj_k_pct": mmlu_maj_k_pct,
            "mmlu_legacy_vs_v2_delta_ok": mmlu_v2_ok - mmlu_leg_ok,
            "mmlu_legacy_vs_v2_flips": mmlu_flips,
            "humaneval_ok": he_ok,
            "humaneval_pct": he_pct,
            "humaneval_avg_k_pct": he_avg_k_pct,
            "strict_json_pct": strict_json_pct,
            "fenced_json_pct": fenced_json_pct,
            "loop_rate_full_pct": loop_rate_full_pct,
            "loop_reasons_full": loop_reasons_full,
            "flagged_loops": flagged_loops,
            "n_crossed_2048_ctx": total_crossed_2048,
            "per_task_stats": per_task_stats,
            "macro_3bench_v2_pct": macro_v2,
        },
        "flags": {
            "math_flags": math_flags,
            "math_v2_flags": math_v2_flags,
            "math_maj_flags": math_maj_flags,
            "mmlu_legacy_flags": mmlu_leg_flags,
            "mmlu_v2_flags": mmlu_v2_flags,
            "mmlu_maj_flags": mmlu_maj_flags,
            "humaneval_flags": he_flags,
        },
        "wall_s": round(time.time() - t0, 2),
    }
    (out_dir / "pooled_eval_v2_summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"[pooled-eval-v2] COMPLETE in {summary['wall_s']}s (gen={gen_wall_s}s, {summary['tok_per_s']} tok/s) | "
        f"LEGACY macro={macro_legacy}% (MATH={math_pct}%, MMLU={mmlu_leg_pct}%, HE={he_pct}%, JSON={strict_json_pct}%, loop={loop_rate_legacy_pct}%) | "
        f"V2 macro={macro_v2}% (MATH_v2={math_v2_pct}% [avg@{n_samples}={math_avg_k_pct}% maj@{n_samples}={math_maj_k_pct}%], "
        f"MMLU_v2={mmlu_v2_pct}% [avg@{n_samples}={mmlu_avg_k_pct}% maj@{n_samples}={mmlu_maj_k_pct}%], HE={he_pct}%, full_loop={loop_rate_full_pct}%)",
        flush=True,
    )


# ---------------------------------------------------------------------------
# 8. E19 STAGE 1 (PREP-V3-CPU / PREP-V3-GPU) & STAGE 3 (E19-TAIL-OPKL)
# ---------------------------------------------------------------------------

E19_DOMAIN_IDS = {
    "fineweb": 0,
    "college_stem": 1,
    "harmony_math": 2,
    "harmony_code": 3,
    "harmony_sci_chat": 4,
}
E19_DOMAIN_NAMES = {v: k for k, v in E19_DOMAIN_IDS.items()}


def _build_disjoint_train_json_prompts(
    n_cases: int = 120,
    template_ids: Optional[Sequence[int]] = None,
) -> List[str]:
    """Generate synthetic strict-JSON training prompts strictly disjoint from eval json200 schema families."""
    prompts: List[str] = []
    templates = [
        lambda i: (
            f"Produce a single strict JSON document with no surrounding prose or code fences describing lab specimen "
            f"LAB-{3000 + i}: assay={['spectroscopy', 'titration', 'chromatography', 'calorimetry'][i % 4]}, "
            f"temperature_k={round(273.15 + (i % 45) * 1.5, 2)}, replicates={(i % 5) + 1}, "
            f"validated={'true' if i % 2 == 0 else 'false'}, operator_code='OP-{10 + (i % 89)}'."
        ),
        lambda i: (
            f"Output strictly valid JSON (no markdown) for atmospheric telemetry packet TEL-{4000 + i} containing "
            f"station_id='STN-{i % 19:02d}', pressure_hpa={round(980.0 + (i % 40) * 1.25, 2)}, "
            f"humidity_pct={25 + (i * 7) % 70}, sensors=['baro', 'hygro', 'anemo'], alert={'true' if i % 5 == 0 else 'false'}."
        ),
        lambda i: (
            f"Format the following library catalog record as a strict JSON object with no fences: "
            f"catalog_id='CAT-{5000 + i}', discipline={['physics', 'chemistry', 'biology', 'engineering'][i % 4]}, "
            f"edition={(i % 6) + 1}, pages={180 + (i % 12) * 35}, open_access={'true' if i % 3 != 0 else 'false'}."
        ),
        lambda i: (
            f"Return strictly valid raw JSON (no explanations) for computational run EXP-{6000 + i}: "
            f"solver={['rk4', 'verlet', 'crank_nicolson', 'gmres'][i % 4]}, grid_points={64 * ((i % 8) + 1)}, "
            f"dt_sec={round(0.001 * ((i % 9) + 1), 4)}, converged={'true' if i % 4 != 0 else 'false'}."
        ),
        lambda i: (
            f"Emit ONLY a raw JSON object representing chemical reagent batch CHM-{7000 + i} with fields "
            f"formula={['NaCl', 'KMnO4', 'H2SO4', 'CaCO3', 'NH4NO3'][i % 5]}, molarity_mol_l={round(0.1 * ((i % 15) + 1), 2)}, "
            f"volume_ml={50 * ((i % 10) + 1)}, hazard_class={(i % 4) + 1}, sealed={'true' if i % 2 == 1 else 'false'}."
        ),
        lambda i: (
            f"Serialize orbital tracking observation ORB-{8000 + i} into a single strict JSON object with keys "
            f"satellite='SAT-{i % 24:02d}', altitude_km={round(410.0 + (i % 30) * 12.5, 1)}, "
            f"inclination_deg={round(28.5 + (i % 15) * 3.2, 2)}, sunlit={'true' if i % 2 == 0 else 'false'}."
        ),
    ]
    active_ids = list(range(len(templates))) if template_ids is None else [int(t) for t in template_ids]
    for i in range(n_cases):
        tid = active_ids[i % len(active_ids)]
        prompts.append(templates[tid](i))
    return prompts


def _map_stem_subject(raw_cat: str) -> Optional[str]:
    c = str(raw_cat or "").strip().lower()
    if not c:
        return None
    if (
        any(bad in c for bad in ("economic", "business", "philosoph", "psycholog", "history", "health", "ethic"))
        or re.search(r"\b(law|other)\b", c) is not None
    ):
        return None
    if any(k in c for k in ("physic", "astro", "quantum", "mechanic", "optic", "thermo")):
        return "physics"
    if any(k in c for k in ("chem", "organic", "inorganic", "biochem")):
        return "chemistry"
    if any(k in c for k in ("bio", "genet", "neuro", "ecolog", "cell", "anatomy", "medicin", "microbio")):
        return "biology"
    if any(k in c for k in ("math", "statist", "algebra", "calcul", "geometr", "probab")):
        return "math"
    if (
        any(k in c for k in ("engineer", "computer science", "computer", "electric", "circuit", "signal", "material", "robotics", "civil", "aerospace", "software"))
        or re.search(r"\bcs\b", c) is not None
    ):
        return "engineering"
    return None


def cmd_prep_v3_cpu(args: argparse.Namespace) -> None:
    """E19 Stage 1a (100% CPU, 0 GPU): Download, dedup vs ALL eval suites (incl. 12,032 MMLU-Pro),
    carve disjoint val_128 + train pools, and save prep_v3_cpu.json + cpu_summary.json.
    """
    t0 = time.time()
    out_dir = Path(args.out)
    cache_dir = Path(args.cache)
    out_dir.mkdir(parents=True, exist_ok=True)

    from datasets import load_dataset

    # 1. Build complete forbidden eval index: MATH-500 + ALL 12,032 MMLU-Pro + HumanEval + JSON-200 + GSM8K
    benches = _load_eval_benchmarks(cache_dir)
    mmlu_all_p = cache_dir / "benchmarks" / "mmlu_pro_all_test_questions.json"
    if mmlu_all_p.exists():
        mmlu_all_qs: List[str] = json.loads(mmlu_all_p.read_text())
    else:
        ds_mp_all = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
        mmlu_all_qs = [str(r["question"]) for r in ds_mp_all if r.get("question")]
        mmlu_all_p.parent.mkdir(parents=True, exist_ok=True)
        mmlu_all_p.write_text(json.dumps(mmlu_all_qs))

    forbidden_texts: List[str] = []
    forbidden_texts.extend(str(r["problem"]) for r in benches["math500"])
    forbidden_texts.extend(mmlu_all_qs)
    forbidden_texts.extend(str(r["prompt"]) for r in benches["humaneval"])
    forbidden_texts.extend(str(r["prompt"]) for r in benches["json200"])
    forbidden_texts.extend(str(r["question"]) for r in benches["gsm8k"])

    forbidden_idx = TextDedupIndex(forbidden_texts, min_match_chars=48)
    print(
        f"[prep-v3-cpu] Built forbidden index: MATH-500={len(benches['math500'])}, "
        f"MMLU-Pro-ALL={len(mmlu_all_qs)}, HumanEval={len(benches['humaneval'])}, "
        f"JSON-200={len(benches['json200'])}, GSM8K={len(benches['gsm8k'])} "
        f"(exact={len(forbidden_idx.exact)}, anchors={len(forbidden_idx.anchors)})",
        flush=True,
    )

    source_counts: Dict[str, Dict[str, int]] = {}
    seen_norm: set[str] = set()

    def _is_fresh(txt: str) -> bool:
        nt = _norm_text(txt)
        if not nt or nt in seen_norm:
            return False
        if forbidden_idx.is_contaminated(txt):
            return False
        seen_norm.add(nt)
        return True

    # 2. FineWeb-Edu (sample-10BT, streaming, int_score>=3, len>=800, skip first 3000 docs!)
    fw_clean: List[str] = []
    fw_drop = 0
    fw_seen_raw = 0
    fw_target_docs = int(getattr(args, "fw_docs", 1600))
    fw_skip = int(getattr(args, "fw_skip", 3000))
    try:
        ds_fw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        fw_chars = 0
        for raw_i, r in enumerate(ds_fw):
            fw_seen_raw = raw_i + 1
            if raw_i < fw_skip:
                continue
            sc = r.get("int_score", 0)
            try:
                sc_i = int(sc) if sc is not None else 0
            except Exception:
                sc_i = 0
            txt = str(r.get("text") or "")
            if sc_i < 3 or len(txt) < 800:
                continue
            if not _is_fresh(txt):
                fw_drop += 1
                continue
            fw_clean.append(txt)
            fw_chars += len(txt)
            if len(fw_clean) >= fw_target_docs and fw_chars >= 4_600_000:
                break
            if raw_i >= fw_skip + 40_000:
                break
        source_counts["fineweb_edu"] = {"raw_scanned": fw_seen_raw, "kept": len(fw_clean), "dropped_dedup": fw_drop, "chars": fw_chars}
        print(f"[prep-v3-cpu] FineWeb-Edu: {source_counts['fineweb_edu']}", flush=True)
    except Exception as exc:
        source_counts["fineweb_edu"] = {"error": str(exc), "kept": len(fw_clean)}
        print(f"[prep-v3-cpu] WARNING FineWeb-Edu failed: {exc}", flush=True)

    # Carve val_128 FineWeb docs from TAIL (>=96 docs & >=360K chars -> guarantees >=48 packed 1024-tok seqs)
    val_fw_docs: List[str] = []
    val_fw_chars = 0
    while fw_clean and (len(val_fw_docs) < 96 or val_fw_chars < 360_000) and len(fw_clean) > 600:
        d = fw_clean.pop()
        val_fw_docs.append(d)
        val_fw_chars += len(d)
    train_fw_docs_raw = fw_clean

    # 3. College/Grad STEM Prose (WebInstruct-verified, MegaScience textbook_reasoning, camel-ai, finemath-4plus)
    _MATH_WRAP = "Solve the following math problem step by step and put your final answer in \\boxed{}.\n\n"
    _MBPP_WRAP = "Write a clean, correct Python function to solve this task. Include edge-case handling.\n\n"
    stem_buckets: Dict[str, List[str]] = {"physics": [], "chemistry": [], "engineering": [], "biology": [], "math": []}
    hm_math_pool: List[Tuple[str, str]] = []
    hm_code_pool: List[Tuple[str, str]] = []
    harmony_sci_pool: List[Tuple[str, str]] = []

    # 3a. TIGER-Lab/WebInstruct-verified (difficulty in {'University', 'PhD'}, STEM categories)
    # Route math -> hm_math_pool and non-math STEM -> harmony_sci_pool without gating on len(answer) >= 120
    try:
        ds_wi = load_dataset("TIGER-Lab/WebInstruct-verified", split="train", streaming=True)
        wi_prose = wi_math = wi_sci = wi_drop = 0
        for i_r, r in enumerate(ds_wi):
            if i_r >= 60_000:
                break
            diff = str(r.get("difficulty") or "").strip().lower()
            if diff not in {"university", "phd", "graduate", "college"}:
                continue
            subj = _map_stem_subject(str(r.get("category") or r.get("subject") or ""))
            if subj is None:
                continue
            q = str(r.get("question") or "").strip()
            a = str(r.get("answer") or r.get("solution") or r.get("response") or "").strip()
            if len(q) < 25:
                continue
            if not _is_fresh(q):
                wi_drop += 1
                continue
            if len(a) >= 120 and len(stem_buckets[subj]) < 260:
                stem_buckets[subj].append(f"Question:\n{q}\n\nSolution:\n{a}\n")
                wi_prose += 1
            elif len(q) <= 1500:
                if subj == "math" and wi_math < 220:
                    hm_math_pool.append((q, _MATH_WRAP))
                    wi_math += 1
                elif subj in ("physics", "chemistry", "biology", "engineering") and wi_sci < 260:
                    harmony_sci_pool.append((q, ""))
                    wi_sci += 1
            if wi_math >= 220 and wi_sci >= 260:
                break
        source_counts["webinstruct_verified"] = {
            "prose": wi_prose, "math_prompts": wi_math, "sci_prompts": wi_sci, "dropped_dedup": wi_drop,
        }
        print(f"[prep-v3-cpu] WebInstruct-verified: {source_counts['webinstruct_verified']}", flush=True)
    except Exception as exc:
        source_counts["webinstruct_verified"] = {"error": str(exc)}
        print(f"[prep-v3-cpu] WARNING WebInstruct-verified failed: {exc}", flush=True)

    # 3b. MegaScience/MegaScience (source == 'textbook_reasoning', STEM subjects, EXCLUDING exam sources!)
    try:
        ds_ms = load_dataset("MegaScience/MegaScience", split="train", streaming=True)
        ms_kept = ms_drop = 0
        for i_r, r in enumerate(ds_ms):
            if i_r >= 80_000:
                break
            src = str(r.get("source") or "").strip().lower()
            if src != "textbook_reasoning" or any(bad in src for bad in ("exam", "mmlu", "test", "bench")):
                continue
            subj = _map_stem_subject(str(r.get("subject") or r.get("category") or ""))
            if subj is None:
                continue
            q = str(r.get("question") or "").strip()
            a = str(r.get("answer") or r.get("solution") or r.get("reference_answer") or "").strip()
            if len(q) < 25 or len(a) < 100:
                continue
            if not _is_fresh(q):
                ms_drop += 1
                continue
            if len(stem_buckets[subj]) < 420:
                stem_buckets[subj].append(f"Problem:\n{q}\n\nTextbook Reasoning:\n{a}\n")
                ms_kept += 1
            if all(len(stem_buckets[k]) >= 340 for k in ("physics", "chemistry", "engineering", "biology")):
                break
        source_counts["megascience"] = {"kept": ms_kept, "dropped_dedup": ms_drop}
        print(f"[prep-v3-cpu] MegaScience: {source_counts['megascience']}", flush=True)
    except Exception as exc:
        source_counts["megascience"] = {"error": str(exc)}
        print(f"[prep-v3-cpu] WARNING MegaScience failed: {exc}", flush=True)

    # 3c. camel-ai/{physics, chemistry, biology}
    for subj, repo in (("physics", "camel-ai/physics"), ("chemistry", "camel-ai/chemistry"), ("biology", "camel-ai/biology")):
        try:
            ds_c = load_dataset(repo, split="train", streaming=True)
            c_prose = c_pr = c_drop = 0
            for i_r, r in enumerate(ds_c):
                if i_r >= 2500:
                    break
                q = str(r.get("message_1") or r.get("question") or "").strip()
                a = str(r.get("message_2") or r.get("answer") or "").strip()
                if len(q) < 20:
                    continue
                if not _is_fresh(q):
                    c_drop += 1
                    continue
                if len(a) >= 150 and c_prose < 220:
                    stem_buckets[subj].append(f"Question:\n{q}\n\nExplanation:\n{a}\n")
                    c_prose += 1
                elif len(q) <= 1400 and c_pr < 60:
                    harmony_sci_pool.append((q, ""))
                    c_pr += 1
                if c_prose >= 220 and c_pr >= 60:
                    break
            source_counts[f"camel_{subj}"] = {"prose": c_prose, "prompts": c_pr, "dropped_dedup": c_drop}
            print(f"[prep-v3-cpu] {repo}: {source_counts[f'camel_{subj}']}", flush=True)
        except Exception as exc:
            source_counts[f"camel_{subj}"] = {"error": str(exc)}
            print(f"[prep-v3-cpu] WARNING {repo} failed: {exc}", flush=True)

    # 3d. HuggingFaceTB/finemath (finemath-4plus)
    finemath_docs: List[str] = []
    try:
        ds_fm = load_dataset("HuggingFaceTB/finemath", name="finemath-4plus", split="train", streaming=True)
        fm_drop = 0
        fm_chars = 0
        for i_r, r in enumerate(ds_fm):
            if i_r >= 6000:
                break
            txt = str(r.get("text") or "").strip()
            if len(txt) < 800:
                continue
            if not _is_fresh(txt):
                fm_drop += 1
                continue
            finemath_docs.append(txt)
            fm_chars += len(txt)
            if len(finemath_docs) >= 450 and fm_chars >= 1_400_000:
                break
        source_counts["finemath_4plus"] = {"kept": len(finemath_docs), "dropped_dedup": fm_drop, "chars": fm_chars}
        print(f"[prep-v3-cpu] finemath-4plus: {source_counts['finemath_4plus']}", flush=True)
    except Exception as exc:
        source_counts["finemath_4plus"] = {"error": str(exc)}
        print(f"[prep-v3-cpu] WARNING finemath-4plus failed: {exc}", flush=True)

    # Carve disjoint val_128 STEM FIRST: 8 seqs each Phys/Chem/Eng/Bio (>=24 docs & >=65K chars per subject)
    val_stem_docs: Dict[str, List[str]] = {"physics": [], "chemistry": [], "engineering": [], "biology": []}
    for subj in ("physics", "chemistry", "engineering", "biology"):
        pool = stem_buckets[subj]
        ch_sum = 0
        taken = 0
        while taken < len(pool) and (taken < 28 or ch_sum < 68_000) and (len(pool) - taken > 10 or ch_sum < 42_000):
            val_stem_docs[subj].append(pool[taken])
            ch_sum += len(pool[taken])
            taken += 1
        stem_buckets[subj] = pool[taken:]
        # Fallback if engineering bucket was sparse on HF mirrors: pull dedicated math/engineering docs from finemath tail
        if ch_sum < 42_000 and finemath_docs:
            while finemath_docs and ch_sum < 60_000:
                d = finemath_docs.pop()
                val_stem_docs[subj].append(d)
                ch_sum += len(d)

    train_stem_docs_raw: List[str] = []
    # Interleave remaining STEM subjects + finemath-4plus
    rem_lists = [stem_buckets[k] for k in ("physics", "chemistry", "engineering", "biology", "math")] + [finemath_docs]
    max_len = max((len(x) for x in rem_lists), default=0)
    for i in range(max_len):
        for lst in rem_lists:
            if i < len(lst):
                train_stem_docs_raw.append(lst[i])

    # 4. Harmony Rollout Prompts (>=600 train + >=80 val per sub-domain across Math / Code / Sci-Chat-JSON)
    hm_sci_pool: List[Tuple[str, str]] = list(harmony_sci_pool)

    # 4a. Harmony Math: WebInstruct(math) + AI-MO/NuminaMath-CoT + EleutherAI/hendrycks_math (ALL 7 train subjects)
    try:
        ds_nm = load_dataset("AI-MO/NuminaMath-CoT", split="train", streaming=True)
        nm_kept = nm_drop = 0
        for i_r, r in enumerate(ds_nm):
            if i_r >= 14_000:
                break
            src = str(r.get("source") or "").lower()
            if any(bad in src for bad in ("math_500", "test", "eval")):
                continue
            prob = str(r.get("problem") or "").strip()
            if not (25 <= len(prob) <= 1800):
                continue
            if not _is_fresh(prob):
                nm_drop += 1
                continue
            hm_math_pool.append((prob, _MATH_WRAP))
            nm_kept += 1
            if nm_kept >= 380:
                break
        source_counts["numinamath_cot"] = {"kept": nm_kept, "dropped_dedup": nm_drop}
        print(f"[prep-v3-cpu] NuminaMath-CoT: {source_counts['numinamath_cot']}", flush=True)
    except Exception as exc:
        source_counts["numinamath_cot"] = {"error": str(exc)}
        print(f"[prep-v3-cpu] WARNING NuminaMath-CoT failed: {exc}", flush=True)

    hm_subjects = (
        "algebra", "counting_and_probability", "geometry", "intermediate_algebra",
        "number_theory", "prealgebra", "precalculus",
    )
    hm_k = hm_d = 0
    for sub_name in hm_subjects:
        try:
            ds_hm = load_dataset("EleutherAI/hendrycks_math", sub_name, split="train")
            sub_k = 0
            for r in ds_hm:
                prob = str(r.get("problem") or "").strip()
                if not (20 <= len(prob) <= 1800):
                    continue
                if not _is_fresh(prob):
                    hm_d += 1
                    continue
                hm_math_pool.append((prob, _MATH_WRAP))
                sub_k += 1
                hm_k += 1
                if sub_k >= 48:
                    break
        except Exception as exc:
            print(f"[prep-v3-cpu] WARNING hendrycks_math/{sub_name} failed: {exc}", flush=True)
    source_counts["hendrycks_math_7sub"] = {"kept": hm_k, "dropped_dedup": hm_d}
    print(f"[prep-v3-cpu] Hendrycks MATH 7 subjects: {source_counts['hendrycks_math_7sub']}", flush=True)

    # 4b. Harmony Code: CodeFeedback-Filtered-Instruction + Magicoder-OSS-Instruct-75K + mbpp train
    try:
        ds_cf = load_dataset("m-a-p/CodeFeedback-Filtered-Instruction", split="train", streaming=True)
        cf_k = cf_d = 0
        for i_r, r in enumerate(ds_cf):
            if i_r >= 10_000:
                break
            q = str(r.get("query") or r.get("instruction") or "").strip()
            if not (35 <= len(q) <= 1600):
                continue
            if not _is_fresh(q):
                cf_d += 1
                continue
            hm_code_pool.append((q, ""))
            cf_k += 1
            if cf_k >= 320:
                break
        source_counts["codefeedback"] = {"kept": cf_k, "dropped_dedup": cf_d}
        print(f"[prep-v3-cpu] CodeFeedback: {source_counts['codefeedback']}", flush=True)
    except Exception as exc:
        source_counts["codefeedback"] = {"error": str(exc)}
        print(f"[prep-v3-cpu] WARNING CodeFeedback failed: {exc}", flush=True)

    try:
        ds_mc = load_dataset("ise-uiuc/Magicoder-OSS-Instruct-75K", split="train", streaming=True)
        mc_k = mc_d = 0
        for i_r, r in enumerate(ds_mc):
            if i_r >= 10_000:
                break
            q = str(r.get("problem") or r.get("instruction") or "").strip()
            if not (35 <= len(q) <= 1600):
                continue
            if not _is_fresh(q):
                mc_d += 1
                continue
            hm_code_pool.append((q, ""))
            mc_k += 1
            if mc_k >= 320:
                break
        source_counts["magicoder"] = {"kept": mc_k, "dropped_dedup": mc_d}
        print(f"[prep-v3-cpu] Magicoder: {source_counts['magicoder']}", flush=True)
    except Exception as exc:
        source_counts["magicoder"] = {"error": str(exc)}
        print(f"[prep-v3-cpu] WARNING Magicoder failed: {exc}", flush=True)

    try:
        ds_mbpp = load_dataset("google-research-datasets/mbpp", "full", split="train")
        mb_k = mb_d = 0
        for r in ds_mbpp:
            txt = str(r.get("text") or r.get("prompt") or "").strip()
            if len(txt) < 20:
                continue
            if not _is_fresh(txt):
                mb_d += 1
                continue
            hm_code_pool.append((txt, _MBPP_WRAP))
            mb_k += 1
            if mb_k >= 220:
                break
        source_counts["mbpp_train"] = {"kept": mb_k, "dropped_dedup": mb_d}
        print(f"[prep-v3-cpu] MBPP train: {source_counts['mbpp_train']}", flush=True)
    except Exception as exc:
        source_counts["mbpp_train"] = {"error": str(exc)}
        print(f"[prep-v3-cpu] WARNING MBPP train failed: {exc}", flush=True)

    # 4c. Harmony Sci/Chat/JSON: yahma/alpaca-cleaned + Nemotron-Post-Training-Dataset-v1 (stem only, >=20 chars) + disjoint synthetic strict-JSON
    try:
        ds_alp = load_dataset("yahma/alpaca-cleaned", split="train", streaming=True)
        ak = ad = 0
        for i_r, r in enumerate(ds_alp):
            if i_r >= 10_000:
                break
            instr = str(r.get("instruction") or "").strip()
            inp = str(r.get("input") or "").strip()
            u_txt = f"{instr}\n\n{inp}" if inp else instr
            if not (20 <= len(u_txt) <= 1600):
                continue
            if not _is_fresh(u_txt):
                ad += 1
                continue
            hm_sci_pool.append((u_txt, ""))
            ak += 1
            if ak >= 240:
                break
        source_counts["alpaca_cleaned"] = {"kept": ak, "dropped_dedup": ad}
        print(f"[prep-v3-cpu] yahma/alpaca-cleaned: {source_counts['alpaca_cleaned']}", flush=True)
    except Exception as exc:
        source_counts["alpaca_cleaned"] = {"error": str(exc)}
        print(f"[prep-v3-cpu] WARNING yahma/alpaca-cleaned failed: {exc}", flush=True)

    try:
        ds_nem = load_dataset("nvidia/Nemotron-Post-Training-Dataset-v1", split="stem", streaming=True)
        nk = nd = 0
        for i_r, r in enumerate(ds_nem):
            if i_r >= 6000:
                break
            msgs = r.get("messages") or r.get("input") or []
            u_txt = ""
            if isinstance(msgs, list):
                for m in msgs:
                    if isinstance(m, dict) and str(m.get("role", "")).lower() == "user":
                        u_txt = str(m.get("content") or "").strip()
                        break
            elif isinstance(msgs, str):
                u_txt = msgs.strip()
            if len(u_txt.strip()) < 20 or len(u_txt) > 1600:
                continue
            if not _is_fresh(u_txt):
                nd += 1
                continue
            hm_sci_pool.append((u_txt, ""))
            nk += 1
            if nk >= 180:
                break
        source_counts["nemotron_stem"] = {"kept": nk, "dropped_dedup": nd}
        print(f"[prep-v3-cpu] Nemotron/stem: {source_counts['nemotron_stem']}", flush=True)
    except Exception as exc:
        source_counts["nemotron_stem"] = {"error": str(exc)}
        print(f"[prep-v3-cpu] WARNING Nemotron/stem failed: {exc}", flush=True)

    # Synthetic strict-JSON uses strictly disjoint template families between val_128 (0,1,2) and train (3,4,5)!
    syn_json_val = [(p, "") for p in _build_disjoint_train_json_prompts(18, template_ids=(0, 1, 2)) if _is_fresh(p)]
    syn_json_tr = [(p, "") for p in _build_disjoint_train_json_prompts(162, template_ids=(3, 4, 5)) if _is_fresh(p)]
    source_counts["synthetic_json_disjoint"] = {"kept_val": len(syn_json_val), "kept_train": len(syn_json_tr)}

    # Carve disjoint val_128 Harmony prompts on RAW bodies (so shared instruction wrappers NEVER cause false-positive dedup!)
    def _carve_val_pairs(pool: List[Tuple[str, str]], n_val_p: int, n_tr_cap: int) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
        if len(pool) <= n_val_p:
            mid = max(1, len(pool) // 3)
            return pool[:mid], pool[mid:]
        step = max(1, len(pool) // n_val_p)
        val_idxs = set(range(0, len(pool), step)[:n_val_p])
        val_out = [pool[i] for i in range(len(pool)) if i in val_idxs]
        tr_out = [pool[i] for i in range(len(pool)) if i not in val_idxs][:n_tr_cap]
        return val_out, tr_out

    val_hm_math_p, tr_hm_math_p = _carve_val_pairs(hm_math_pool, 84, 650)
    val_hm_code_p, tr_hm_code_p = _carve_val_pairs(hm_code_pool, 84, 650)
    val_hm_sci_p, tr_hm_sci_p = _carve_val_pairs(hm_sci_pool, 72, 550)
    val_hm_sci_p = val_hm_sci_p + syn_json_val
    tr_hm_sci_p = (tr_hm_sci_p + syn_json_tr)[:650]

    # 5. Strict pre-rollout 48-char dedup of ALL train RAW bodies vs BOTH forbidden eval index AND val_128 RAW bodies!
    val128_raw_bodies: List[str] = list(val_fw_docs)
    for lst in val_stem_docs.values():
        val128_raw_bodies.extend(lst)
    val128_raw_bodies.extend(body for body, _ in val_hm_math_p)
    val128_raw_bodies.extend(body for body, _ in val_hm_code_p)
    val128_raw_bodies.extend(body for body, _ in val_hm_sci_p)
    val128_idx = TextDedupIndex(val128_raw_bodies, min_match_chars=48)

    def _filter_clean(items: Sequence[str]) -> Tuple[List[str], int]:
        kept: List[str] = []
        dropped = 0
        for s in items:
            if forbidden_idx.is_contaminated(s) or val128_idx.is_contaminated(s):
                dropped += 1
            else:
                kept.append(s)
        return kept, dropped

    def _filter_clean_pairs(pairs: Sequence[Tuple[str, str]]) -> Tuple[List[str], int]:
        kept: List[str] = []
        dropped = 0
        for body, prefix in pairs:
            if forbidden_idx.is_contaminated(body) or val128_idx.is_contaminated(body):
                dropped += 1
            else:
                kept.append(f"{prefix}{body}")
        return kept, dropped

    train_fw_docs, drop_fw_v = _filter_clean(train_fw_docs_raw)
    train_stem_docs, drop_stem_v = _filter_clean(train_stem_docs_raw)
    tr_hm_math, drop_mm_v = _filter_clean_pairs(tr_hm_math_p)
    tr_hm_code, drop_mc_v = _filter_clean_pairs(tr_hm_code_p)
    tr_hm_sci, drop_ms_v = _filter_clean_pairs(tr_hm_sci_p)
    val_hm_math = [f"{prefix}{body}" for body, prefix in val_hm_math_p]
    val_hm_code = [f"{prefix}{body}" for body, prefix in val_hm_code_p]
    val_hm_sci = [f"{prefix}{body}" for body, prefix in val_hm_sci_p]

    # Assert zero val_128 contamination against forbidden eval sets (checked on RAW bodies!)
    val_leaks = sum(1 for s in val128_raw_bodies if forbidden_idx.is_contaminated(s))
    assert val_leaks == 0, f"val_128 had {val_leaks} contaminated items against forbidden eval sets!"

    # Fail-closed minimum-yield assertions BEFORE writing prep_v3_cpu.json
    assert len(val_fw_docs) >= 60, f"Fail-closed yield: len(val_fw_docs)={len(val_fw_docs)} < 60"
    assert len(train_fw_docs) >= 800, f"Fail-closed yield: len(train_fw_docs)={len(train_fw_docs)} < 800"
    for _subj in ("physics", "chemistry", "engineering", "biology"):
        assert len(val_stem_docs[_subj]) >= 12, (
            f"Fail-closed yield: len(val_stem_docs[{_subj!r}])={len(val_stem_docs[_subj])} < 12"
        )
    assert len(val_hm_math) >= 60, f"Fail-closed yield: len(val_hm_math)={len(val_hm_math)} < 60"
    assert len(val_hm_code) >= 60, f"Fail-closed yield: len(val_hm_code)={len(val_hm_code)} < 60"
    assert len(val_hm_sci) >= 60, f"Fail-closed yield: len(val_hm_sci)={len(val_hm_sci)} < 60"
    assert len(tr_hm_math) >= 300, f"Fail-closed yield: len(tr_hm_math)={len(tr_hm_math)} < 300"
    assert len(tr_hm_code) >= 300, f"Fail-closed yield: len(tr_hm_code)={len(tr_hm_code)} < 300"
    assert len(tr_hm_sci) >= 300, f"Fail-closed yield: len(tr_hm_sci)={len(tr_hm_sci)} < 300"

    payload = {
        "val_fineweb_docs": val_fw_docs,
        "train_fineweb_docs": train_fw_docs,
        "val_stem_docs": val_stem_docs,
        "train_stem_docs": train_stem_docs,
        "val_harmony_prompts": {
            "harmony_math": val_hm_math,
            "harmony_code": val_hm_code,
            "harmony_sci_chat": val_hm_sci,
        },
        "train_harmony_prompts": {
            "harmony_math": tr_hm_math,
            "harmony_code": tr_hm_code,
            "harmony_sci_chat": tr_hm_sci,
        },
        "eval_forbidden_texts": forbidden_texts,
    }
    (out_dir / "prep_v3_cpu.json").write_text(json.dumps(payload), encoding="utf-8")

    summary = {
        "stage": "prep_v3_cpu",
        "forbidden_counts": {
            "math500": len(benches["math500"]),
            "mmlu_pro_all": len(mmlu_all_qs),
            "humaneval": len(benches["humaneval"]),
            "json200": len(benches["json200"]),
            "gsm8k": len(benches["gsm8k"]),
            "total": len(forbidden_texts),
        },
        "source_counts": source_counts,
        "val_pool_counts": {
            "fineweb_docs": len(val_fw_docs),
            "stem_docs": {k: len(v) for k, v in val_stem_docs.items()},
            "harmony_prompts": {
                "harmony_math": len(val_hm_math),
                "harmony_code": len(val_hm_code),
                "harmony_sci_chat": len(val_hm_sci),
            },
        },
        "train_pool_counts": {
            "fineweb_docs": len(train_fw_docs),
            "stem_docs": len(train_stem_docs),
            "harmony_prompts": {
                "harmony_math": len(tr_hm_math),
                "harmony_code": len(tr_hm_code),
                "harmony_sci_chat": len(tr_hm_sci),
                "total": len(tr_hm_math) + len(tr_hm_code) + len(tr_hm_sci),
            },
        },
        "dropped_vs_val128_or_eval": {
            "fineweb": drop_fw_v,
            "stem": drop_stem_v,
            "harmony_math": drop_mm_v,
            "harmony_code": drop_mc_v,
            "harmony_sci_chat": drop_ms_v,
        },
        "val128_eval_leaks": val_leaks,
        "wall_s": round(time.time() - t0, 2),
    }
    (out_dir / "cpu_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[prep-v3-cpu] COMPLETE in {summary['wall_s']}s | "
        f"train(fw={len(train_fw_docs)}, stem={len(train_stem_docs)}, hm={summary['train_pool_counts']['harmony_prompts']['total']}) | "
        f"val(fw={len(val_fw_docs)}, stem={sum(len(v) for v in val_stem_docs.values())}, hm={len(val_hm_math)+len(val_hm_code)+len(val_hm_sci)})",
        flush=True,
    )


def cmd_prep_v3_gpu(args: argparse.Namespace) -> None:
    """E19 Stage 1b (H200-2c-24G): Greedy Harmony rollouts, parallel /tokenize, strict post-tokenization
    zero-leak filtering vs val_128 + full eval suites, BF16 Top-128+Tail target extraction, and Unsloth baseline.
    """
    from nagi_quant.run_apex import _read_gguf_tokenizer_tokens, filter_leaked_train_seqs

    t0 = time.time()
    out_dir = Path(args.out)
    cpu_dir = Path(args.cpu_dir) if getattr(args, "cpu_dir", "") else out_dir
    cache_dir = Path(args.cache)
    val64_dir = Path(args.val64_dir) if getattr(args, "val64_dir", "") else Path("/results/sprint_jinja_prep_v2")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    cpu_path = cpu_dir / "prep_v3_cpu.json"
    assert cpu_path.exists(), f"Missing CPU prep payload: {cpu_path}"
    cpu_data = json.loads(cpu_path.read_text(encoding="utf-8"))

    bf16_path = _download_cached(BF16_REPO, BF16_FILE, cache_dir)
    xxs_file = "Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf"
    unsloth_xxs_path = _download_cached(UNSLOTH_REPO, xxs_file, cache_dir)

    seq_len = int(args.seq_len)
    n_train = int(args.cal_seqs)
    par = int(getattr(args, "parallel", 64))
    port = int(getattr(args, "port", 18958))

    # 1. Boot BF16 llama-server (--jinja reasoning_effort=low, par=64, ctx=2048)
    t_roll = time.time()
    srv, log_path = _start_llama_server_v2(
        bf16_path, port=port, ctx_size=2048, parallel=par, threads_http=16, reasoning_effort="low", ngl=99,
    )
    val_fw_toks: List[int] = []
    tr_fw_toks: List[int] = []
    val_stem_toks: Dict[str, List[int]] = {k: [] for k in ("physics", "chemistry", "engineering", "biology")}
    tr_stem_toks: List[int] = []
    val_hm_toks: Dict[str, List[int]] = {k: [] for k in ("harmony_math", "harmony_code", "harmony_sci_chat")}
    tr_hm_toks: Dict[str, List[int]] = {k: [] for k in ("harmony_math", "harmony_code", "harmony_sci_chat")}
    eval_tok_seqs: List[List[int]] = []
    obs_ctrl: set[int] = set()
    gen_lens: List[int] = []
    try:
        bos_id = _get_bos_id(port)
        if bos_id is not None and bos_id >= 200000:
            obs_ctrl.add(int(bos_id))

        # 1a. Greedy Harmony rollouts (val + train) with temp=0.0, top_k=1, n_predict=768
        roll_jobs: List[Tuple[str, str, str]] = []
        for dom in ("harmony_math", "harmony_code", "harmony_sci_chat"):
            for p in cpu_data["val_harmony_prompts"].get(dom, []):
                roll_jobs.append(("val", dom, p))
            for p in cpu_data["train_harmony_prompts"].get(dom, []):
                roll_jobs.append(("train", dom, p))

        print(f"[prep-v3-gpu] Rendering & rolling out {len(roll_jobs)} greedy Harmony prompts (par={par}, n_predict=768)...", flush=True)

        def _render_and_roll(item: Tuple[str, str, str]) -> Tuple[str, str, List[int], List[int]]:
            split_k, dom, user_msg = item
            p_str = _apply_template_server(port, user_msg, reasoning_effort="low")
            pt, gt, _ = _complete_tokens_one(
                port, p_str, n_predict=768, temperature=0.0, top_p=1.0, top_k=1, bos_id=bos_id
            )
            return split_k, dom, pt, gt

        with concurrent.futures.ThreadPoolExecutor(max_workers=par) as ex:
            roll_res = list(ex.map(_render_and_roll, roll_jobs))

        sample_prompt_str = ""
        sample_gen_toks: List[int] = []
        for split_k, dom, pt, gt in roll_res:
            gen_lens.append(len(gt))
            for t in pt:
                if t >= 200000:
                    obs_ctrl.add(int(t))
            for t in gt:
                if t >= 200000:
                    obs_ctrl.add(int(t))
            if not sample_gen_toks and gt:
                sample_gen_toks = gt
            target_d = val_hm_toks if split_k == "val" else tr_hm_toks
            target_d[dom].extend(pt)
            target_d[dom].extend(gt)

        if roll_jobs:
            sample_prompt_str = _apply_template_server(port, roll_jobs[0][2], reasoning_effort="low")
        raw_ctrl = _discover_ctrl_token_ids(port, sample_prompt_str, sample_gen_toks, extra_toks=sorted(obs_ctrl))
        ctrl_ids = sorted({int(t) for t in raw_ctrl if int(t) >= 200000})
        assert ctrl_ids and all(t >= 200000 for t in ctrl_ids), f"Invalid ctrl_ids: {ctrl_ids}"
        print(
            f"[prep-v3-gpu] Rollouts done in {time.time()-t_roll:.1f}s | mean_gen={np.mean(gen_lens):.1f} "
            f"p90={np.percentile(gen_lens, 90):.1f} | locked ctrl_ids ({len(ctrl_ids)}, all >=200000): {ctrl_ids}",
            flush=True,
        )

        # 1b. Persistent keep-alive HTTP/1.1 parallel /tokenize for prose corpora + forbidden eval suites
        tok_client = _KeepAliveClient(port=port, timeout=120.0)
        try:
            def _tok_batch(texts: Sequence[str], parse_special: bool = False) -> List[List[int]]:
                if not texts:
                    return []
                with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
                    return list(ex.map(lambda s: tok_client.tokenize(s, add_special=True, parse_special=parse_special), texts))

            for toks in _tok_batch(cpu_data["val_fineweb_docs"]):
                val_fw_toks.extend(toks)
            for toks in _tok_batch(cpu_data["train_fineweb_docs"]):
                tr_fw_toks.extend(toks)
            for subj in ("physics", "chemistry", "engineering", "biology"):
                for toks in _tok_batch(cpu_data["val_stem_docs"].get(subj, [])):
                    val_stem_toks[subj].extend(toks)
            for toks in _tok_batch(cpu_data["train_stem_docs"]):
                tr_stem_toks.extend(toks)

            eval_texts = cpu_data.get("eval_forbidden_texts") or []
            print(f"[prep-v3-gpu] Tokenizing {len(eval_texts)} forbidden eval items via persistent keep-alive connections...", flush=True)
            eval_tok_seqs = [
                toks for toks in _tok_batch(eval_texts) if len(toks) >= 12
            ]
        finally:
            tok_client.close_all()
    except Exception:
        _stop_llama_server(srv, log_path, dump_tail=True)
        raise
    else:
        _stop_llama_server(srv, log_path, dump_tail=False)

    roll_s = round(time.time() - t_roll, 2)
    del cpu_data
    gc.collect()

    def _chunk_stream(toks: Sequence[int], max_k: Optional[int] = None) -> List[List[int]]:
        n_av = len(toks) // seq_len
        if max_k is not None:
            n_av = min(n_av, max_k)
        return [list(toks[i * seq_len : (i + 1) * seq_len]) for i in range(n_av)]

    # 2. Strict post-tokenization leak filter on ALL val_128 candidates (incl. BF16 completions!) vs eval_tok_seqs BEFORE slicing 48/32/16/16/16
    tokenizer_tokens = _read_gguf_tokenizer_tokens(bf16_path)
    val_cand_seqs: List[List[int]] = []
    val_cand_tags: List[Tuple[str, str]] = []
    for s in _chunk_stream(val_fw_toks):
        val_cand_seqs.append(s)
        val_cand_tags.append(("fineweb", ""))
    for subj in ("physics", "chemistry", "engineering", "biology"):
        for s in _chunk_stream(val_stem_toks[subj]):
            val_cand_seqs.append(s)
            val_cand_tags.append(("college_stem", subj))
    for dom in ("harmony_math", "harmony_code", "harmony_sci_chat"):
        for s in _chunk_stream(val_hm_toks[dom]):
            val_cand_seqs.append(s)
            val_cand_tags.append((dom, ""))

    clean_val_rel, leak_val_vs_eval, info_val_vs_eval = filter_leaked_train_seqs(
        val_cand_seqs, eval_tok_seqs, ngram=12, min_non_ctrl_hits=1,
        ctrl_threshold=200000, tokenizer_tokens=tokenizer_tokens, min_text_match_chars=48,
        boilerplate_k=8, boilerplate_min_df=20,
    )
    clean_val_fw: List[List[int]] = []
    clean_val_stem: Dict[str, List[List[int]]] = {k: [] for k in ("physics", "chemistry", "engineering", "biology")}
    clean_val_hm: Dict[str, List[List[int]]] = {k: [] for k in ("harmony_math", "harmony_code", "harmony_sci_chat")}
    for rel_i in clean_val_rel:
        dom_k, sub_k = val_cand_tags[rel_i]
        if dom_k == "fineweb":
            clean_val_fw.append(val_cand_seqs[rel_i])
        elif dom_k == "college_stem":
            clean_val_stem[sub_k].append(val_cand_seqs[rel_i])
        else:
            clean_val_hm[dom_k].append(val_cand_seqs[rel_i])
    del val_cand_seqs, val_cand_tags
    print(
        f"[prep-v3-gpu] val_128 post-tok zero-leak filter vs eval_suites: dropped={len(leak_val_vs_eval)} | "
        f"clean(fw={len(clean_val_fw)}, stem={ {k: len(v) for k, v in clean_val_stem.items()} }, "
        f"hm={ {k: len(v) for k, v in clean_val_hm.items()} })",
        flush=True,
    )

    # Pack exact val_128: 48 FW, 32 STEM (8 each Phys/Chem/Eng/Bio), 16 HM Math, 16 HM Code, 16 HM Sci/Chat
    v_fw = clean_val_fw[:48]
    v_stem_by_s: Dict[str, List[List[int]]] = {}
    v_stem_extra: List[List[int]] = []
    v_stem: List[List[int]] = []
    for subj in ("physics", "chemistry", "engineering", "biology"):
        ch = clean_val_stem[subj]
        v_stem_by_s[subj] = ch[:8]
        v_stem.extend(ch[:8])
        v_stem_extra.extend(ch[8:])
    if len(v_stem) < 32 and v_stem_extra:
        v_stem.extend(v_stem_extra[: 32 - len(v_stem)])
    v_hm_math = clean_val_hm["harmony_math"][:16]
    v_hm_code = clean_val_hm["harmony_code"][:16]
    v_hm_sci = clean_val_hm["harmony_sci_chat"][:16]

    val_seqs: List[List[int]] = []
    val_doms: List[int] = []
    val_slices: Dict[str, List[int]] = {}
    for dom_name, seqs_d in (
        ("fineweb", v_fw),
        ("college_stem", v_stem),
        ("harmony_math", v_hm_math),
        ("harmony_code", v_hm_code),
        ("harmony_sci_chat", v_hm_sci),
    ):
        a = len(val_seqs)
        val_seqs.extend(seqs_d)
        val_doms.extend([E19_DOMAIN_IDS[dom_name]] * len(seqs_d))
        val_slices[dom_name] = [a, len(val_seqs)]

    expected_val_counts = {
        "fineweb": 48,
        "college_stem": 32,
        "harmony_math": 16,
        "harmony_code": 16,
        "harmony_sci_chat": 16,
    }
    actual_val_counts = {k: int(b - a) for k, (a, b) in val_slices.items()}
    assert len(val_seqs) == 128 and actual_val_counts == expected_val_counts, (
        f"Fail-closed val_128 count mismatch: total={len(val_seqs)} actual={actual_val_counts} expected={expected_val_counts}"
    )

    # 3. Strict post-tokenization zero-leak filter on candidate train sequences vs val_128, val_64, AND eval suites!
    legacy_val64_seqs: List[List[int]] = []
    val64_bundle: Optional[Dict[str, Any]] = None
    val64_pt = val64_dir / "teacher_val_jinja_64.pt"
    if val64_pt.exists():
        val64_bundle = torch.load(val64_pt, map_location="cpu", weights_only=True)
        legacy_val64_seqs = val64_bundle["val"]["input_ids"].tolist()

    cand_by_dom: Dict[str, List[List[int]]] = {
        "fineweb": _chunk_stream(tr_fw_toks),
        "college_stem": _chunk_stream(tr_stem_toks),
        "harmony_math": _chunk_stream(tr_hm_toks["harmony_math"]),
        "harmony_code": _chunk_stream(tr_hm_toks["harmony_code"]),
        "harmony_sci_chat": _chunk_stream(tr_hm_toks["harmony_sci_chat"]),
    }
    all_cand_seqs: List[List[int]] = []
    all_cand_doms: List[str] = []
    for dname in ("fineweb", "college_stem", "harmony_math", "harmony_code", "harmony_sci_chat"):
        for s in cand_by_dom[dname]:
            all_cand_seqs.append(s)
            all_cand_doms.append(dname)

    val_ref_seqs = val_seqs + legacy_val64_seqs
    clean_vs_val_idxs, leak_vs_val, info_vs_val = filter_leaked_train_seqs(
        all_cand_seqs, val_ref_seqs, ngram=12, min_non_ctrl_hits=1,
        ctrl_threshold=200000, tokenizer_tokens=tokenizer_tokens, min_text_match_chars=48,
        boilerplate_k=8, boilerplate_min_df=4,
    )
    surv_seqs = [all_cand_seqs[i] for i in clean_vs_val_idxs]
    surv_doms = [all_cand_doms[i] for i in clean_vs_val_idxs]

    clean_vs_eval_rel, leak_vs_eval, info_vs_eval = filter_leaked_train_seqs(
        surv_seqs, eval_tok_seqs, ngram=12, min_non_ctrl_hits=1,
        ctrl_threshold=200000, tokenizer_tokens=tokenizer_tokens, min_text_match_chars=48,
        boilerplate_k=8, boilerplate_min_df=20,
    )
    clean_by_dom: Dict[str, List[List[int]]] = {k: [] for k in E19_DOMAIN_IDS}
    for rel_i in clean_vs_eval_rel:
        clean_by_dom[surv_doms[rel_i]].append(surv_seqs[rel_i])
    del eval_tok_seqs, surv_seqs, all_cand_seqs
    gc.collect()

    print(
        f"[prep-v3-gpu] Post-tok zero-leak filter: dropped_vs_val={len(leak_vs_val)} dropped_vs_eval={len(leak_vs_eval)} | "
        + ", ".join(f"{k}={len(v)}" for k, v in clean_by_dom.items()),
        flush=True,
    )

    # 4. Pack exact n_train (default 1536: 45% FW=691, 20% STEM=307, 35% Harmony=538)
    n_fw_tgt = int(round(n_train * 0.45))
    n_stem_tgt = int(round(n_train * 0.20))
    n_hm_tgt = n_train - n_fw_tgt - n_stem_tgt
    hm_base = n_hm_tgt // 3
    hm_rem = n_hm_tgt - 3 * hm_base
    hm_tgts = {
        "harmony_math": hm_base + (1 if hm_rem > 0 else 0),
        "harmony_code": hm_base + (1 if hm_rem > 1 else 0),
        "harmony_sci_chat": hm_base,
    }

    picked_by_dom: Dict[str, List[List[int]]] = {
        "fineweb": clean_by_dom["fineweb"][:n_fw_tgt],
        "college_stem": clean_by_dom["college_stem"][:n_stem_tgt],
        "harmony_math": clean_by_dom["harmony_math"][: hm_tgts["harmony_math"]],
        "harmony_code": clean_by_dom["harmony_code"][: hm_tgts["harmony_code"]],
        "harmony_sci_chat": clean_by_dom["harmony_sci_chat"][: hm_tgts["harmony_sci_chat"]],
    }
    # Top up any shortfall from remaining clean Harmony/STEM/FW pools so total reaches n_train
    used_counts = {k: len(v) for k, v in picked_by_dom.items()}
    shortfall = n_train - sum(used_counts.values())
    if shortfall > 0:
        for donor_k in ("harmony_math", "harmony_code", "harmony_sci_chat", "college_stem", "fineweb"):
            rem = clean_by_dom[donor_k][used_counts[donor_k] :]
            if not rem:
                continue
            take = rem[:shortfall]
            picked_by_dom[donor_k].extend(take)
            used_counts[donor_k] += len(take)
            shortfall -= len(take)
            if shortfall <= 0:
                break

    train_seqs: List[List[int]] = []
    train_doms: List[int] = []
    for dname in ("fineweb", "college_stem", "harmony_math", "harmony_code", "harmony_sci_chat"):
        seqs_d = picked_by_dom[dname]
        train_seqs.extend(seqs_d)
        train_doms.extend([E19_DOMAIN_IDS[dname]] * len(seqs_d))

    assert len(train_seqs) == n_train, (
        f"Fail-closed train_seqs shortfall: got {len(train_seqs)}, required {n_train} "
        f"(clean_by_dom={ {k: len(v) for k, v in clean_by_dom.items()} })"
    )

    # 5. Extract BF16 Teacher Top-128+Tail + exact centered top10_logits targets for ALL train + val_128 (bs=8 on H200)
    t_teach = time.time()
    teacher = MuseGlimmerGGUFModel(bf16_path, device=device, trainable=False)
    topk = 128
    k10 = min(10, topk)

    @torch.no_grad()
    def _extract(seqs: List[List[int]], doms: List[int], bs: int = 8) -> Dict[str, torch.Tensor]:
        n = len(seqs)
        ids_all = torch.tensor(seqs, dtype=torch.long)
        dom_all = torch.tensor(doms, dtype=torch.long)
        t_idx = torch.empty((n, seq_len - 1, topk), dtype=torch.int32)
        t_prob = torch.empty((n, seq_len - 1, topk), dtype=torch.float16)
        t_tail = torch.empty((n, seq_len - 1), dtype=torch.float16)
        t_top10_logits = torch.empty((n, seq_len - 1, k10), dtype=torch.float16)
        for i in range(0, n, bs):
            z_teacher = teacher(ids_all[i : i + bs].to(device))[:, :-1, :]
            probs = F.softmax(z_teacher.float(), dim=-1)
            tv, ti = torch.topk(probs, k=topk, dim=-1)
            z_t10 = z_teacher.gather(-1, ti[..., :k10]).float()
            top10_c = (z_t10 - z_t10.mean(dim=-1, keepdim=True)).to(torch.float16)
            t_idx[i : i + bs] = ti.to(torch.int32).cpu()
            t_prob[i : i + bs] = tv.to(torch.float16).cpu()
            t_tail[i : i + bs] = (1.0 - tv.sum(dim=-1)).clamp_min(1e-7).to(torch.float16).cpu()
            t_top10_logits[i : i + bs] = top10_c.cpu()
        return {
            "input_ids": ids_all,
            "domain_ids": dom_all,
            "top_idx": t_idx,
            "top_prob": t_prob,
            "tail_prob": t_tail,
            "top10_logits": t_top10_logits,
        }

    train_t = _extract(train_seqs, train_doms, bs=8)
    torch.save(train_t, out_dir / "teacher_train_v3.pt")
    n_train_final = int(train_t["input_ids"].shape[0])
    del train_t
    gc.collect()

    val_t = _extract(val_seqs, val_doms, bs=8)
    torch.save(
        {"val": val_t, "slices": val_slices, "ctrl_ids": ctrl_ids, "domain_names": E19_DOMAIN_NAMES},
        out_dir / "teacher_val_128.pt",
    )
    del teacher
    gc.collect()
    torch.cuda.empty_cache()
    teach_s = round(time.time() - t_teach, 2)
    print(f"[prep-v3-gpu] Extracted BF16 Top-128+top10_logits targets: train={n_train_final} val_128={len(val_seqs)} in {teach_s}s", flush=True)

    # 6. Evaluate Unsloth UD-IQ2_XXS baseline on BOTH val_128 (6 channels) AND legacy val_64
    t_eval = time.time()
    u_model = MuseGlimmerGGUFModel(unsloth_xxs_path, device=device, trainable=False)
    u_val128 = _eval_val128(u_model, val_t, val_slices, ctrl_ids, device=device, bs=4)
    print(f"[prep-v3-gpu] UNSLOTH UD-IQ2_XXS VAL_128: {json.dumps(u_val128)}", flush=True)

    u_val64: Optional[Dict[str, Any]] = None
    if val64_bundle is not None:
        u_val64 = _eval_4domain(
            u_model, val64_bundle["val"], val64_bundle["slices"], val64_bundle["ctrl_ids"], device=device, bs=4
        )
        print(f"[prep-v3-gpu] UNSLOTH UD-IQ2_XXS VAL_64: {json.dumps(u_val64)}", flush=True)
    del u_model
    gc.collect()
    torch.cuda.empty_cache()

    comp_counts = {k: len(v) for k, v in picked_by_dom.items()}
    summary = {
        "stage": "prep_v3_gpu",
        "bf16_path": str(bf16_path),
        "unsloth_xxs_path": str(unsloth_xxs_path),
        "seq_len": seq_len,
        "train_seqs": n_train_final,
        "val_seqs": len(val_seqs),
        "val_slices": val_slices,
        "val_stem_subject_seqs": {k: len(v) for k, v in v_stem_by_s.items()},
        "composition": comp_counts,
        "train_composition": comp_counts,
        "domain_ids": E19_DOMAIN_IDS,
        "ctrl_ids": ctrl_ids,
        "leak_audit": {
            "val128_vs_eval_suites": info_val_vs_eval,
            "vs_val": info_vs_val,
            "vs_eval_suites": info_vs_eval,
        },
        "greedy_rollout_mean_gen_tok": round(float(np.mean(gen_lens)), 2) if gen_lens else 0.0,
        "unsloth_val_128": u_val128,
        "unsloth_val_64": u_val64,
        "timings_s": {
            "rollouts_and_tok": roll_s,
            "teacher_extract": teach_s,
            "unsloth_eval": round(time.time() - t_eval, 2),
            "wall": round(time.time() - t0, 2),
        },
    }
    summary_json = json.dumps(summary, indent=2)
    (out_dir / "prep_v3_summary.json").write_text(summary_json, encoding="utf-8")
    (out_dir / "v3_prep_summary.json").write_text(summary_json, encoding="utf-8")
    print(f"[prep-v3-gpu] COMPLETE in {summary['timings_s']['wall']}s!", flush=True)


def _run_e19_smoke_check(
    gguf_path: Path,
    cache_dir: Path,
    port: int = 18957,
    parallel: int = 64,
    max_tokens: int = 4096,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 40,
) -> Dict[str, Any]:
    """Fast ~60s MATH-32 + MMLU-32 (T=0.6, top_p=0.95, max_tok=4096) live loop & truncation smoke check."""
    t0 = time.time()
    benches = _load_eval_benchmarks(cache_dir)
    math_rows = benches["math500"][:32]
    mmlu_rows = benches["mmlu_pro_stem"][:32]
    letters = "ABCDEFGHIJ"

    jobs: List[Tuple[str, int, str]] = []
    for i, r in enumerate(math_rows):
        jobs.append((
            "math", i,
            f"Solve the following math problem step by step and put your final answer in \\boxed{{}}.\n\n{r['problem']}",
        ))
    for i, r in enumerate(mmlu_rows):
        opts = "\n".join(f"{letters[j]}) {opt}" for j, opt in enumerate(r["options"][:10]))
        jobs.append((
            "mmlu", i,
            f"Solve this multiple-choice STEM question carefully. End your response with 'Answer: <LETTER>'.\n\n{r['question']}\n\n{opts}",
        ))

    srv, log_path = _start_llama_server_v2(
        gguf_path, port=port, ctx_size=max_tokens + 1024, parallel=min(parallel, len(jobs)),
        threads_http=16, reasoning_effort="low", ngl=99,
    )
    try:
        def _run_one(item: Tuple[str, int, str]) -> Tuple[str, int, str, str, int]:
            tk, idx, prompt = item
            c, r, _, ct = _chat_one_full(
                port, prompt, max_tokens=max_tokens, temperature=temperature,
                top_p=top_p, top_k=top_k, seed=42 + idx + (1000 if tk == "mmlu" else 0),
            )
            return tk, idx, c, r, ct

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(parallel, len(jobs))) as ex:
            outs = list(ex.map(_run_one, jobs))

        full_texts = [f"{r}\n{c}" if r else c for _, _, c, r, _ in outs]
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            tok_seqs = list(ex.map(lambda s: _tokenize_server(port, s, add_special=False), full_texts))
    except Exception:
        _stop_llama_server(srv, log_path, dump_tail=True)
        raise
    else:
        _stop_llama_server(srv, log_path, dump_tail=False)

    smoke_loops = sum(
        1 for t in tok_seqs if float(analyze_generation_health([t]).get("infinite_loop_rate", 0.0)) > 0.0
    )
    cts = [ct for _, _, _, _, ct in outs]
    smoke_truncs = sum(1 for ct in cts if ct >= max_tokens - 4)

    math_ok = mmlu_ok = 0
    for tk, idx, c, r, _ in outs:
        if tk == "math":
            pred = extract_math_boxed(c) or extract_math_boxed(r)
            gold = str(math_rows[idx]["answer"])
            if pred == extract_math_boxed(f"\\boxed{{{gold}}}") or math_answers_equiv_v2(pred, gold):
                math_ok += 1
        else:
            pred_l = _extract_mc_letter_v2(c) or _extract_mc_letter_v2(r)
            if pred_l == str(mmlu_rows[idx]["answer"]).strip().upper():
                mmlu_ok += 1

    return {
        "n_math": len(math_rows),
        "math32_ok": math_ok,
        "math32_pct": round(100.0 * math_ok / max(1, len(math_rows)), 2),
        "n_mmlu": len(mmlu_rows),
        "mmlu32_ok": mmlu_ok,
        "mmlu32_pct": round(100.0 * mmlu_ok / max(1, len(mmlu_rows)), 2),
        "smoke_loops": int(smoke_loops),
        "smoke_truncs": int(smoke_truncs),
        "mean_tokens": round(float(np.mean(cts)), 2) if cts else 0.0,
        "p90_tokens": round(float(np.percentile(cts, 90)), 1) if cts else 0.0,
        "max_tokens_seen": int(max(cts)) if cts else 0,
        "wall_s": round(time.time() - t0, 2),
    }


def cmd_e19_tail_opkl(args: argparse.Namespace) -> None:
    """E19 Stage 3: Anti-Law-10 End-to-End Tail-Aware OPKL Distillation + 2 val_128-backtracked Polyak
    4-bit sub-scale sweeps + byte-exact GGUF export (file_type=19) + verify_logits + live smoke + G1..G8 kill gates.
    """
    from nagi_quant.post_rco_codecs import read_tensor_raw

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    out_dir = Path(args.out)
    prep_dir = Path(args.prep_dir)
    src_gguf = Path(args.src_gguf)
    cache_dir = Path(args.cache)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    prep_meta = json.loads((prep_dir / "prep_v3_summary.json").read_text(encoding="utf-8"))
    u_val128 = prep_meta["unsloth_val_128"]
    u_val64 = prep_meta.get("unsloth_val_64")
    train_t = torch.load(prep_dir / "teacher_train_v3.pt", map_location="cpu", weights_only=True)
    vb = torch.load(prep_dir / "teacher_val_128.pt", map_location="cpu", weights_only=True)
    val_t, val_slices = vb["val"], vb["slices"]
    ctrl_ids = sorted({int(t) for t in vb["ctrl_ids"] if int(t) >= 200000})
    ctrl_t = torch.tensor(ctrl_ids, dtype=torch.long, device=device)

    val64_bundle: Optional[Dict[str, Any]] = None
    val64_dir = Path(args.val64_dir) if getattr(args, "val64_dir", "") else Path("/results/sprint_jinja_prep_v2")
    if (val64_dir / "teacher_val_jinja_64.pt").exists():
        val64_bundle = torch.load(val64_dir / "teacher_val_jinja_64.pt", map_location="cpu", weights_only=True)

    alpha_skew = float(args.alpha_skew)
    rkl_weight = float(args.rkl_weight)
    tau0 = float(args.tau0)
    huber_delta = float(args.huber_delta)
    beta_tail = float(args.beta_tail)
    lambda_margin = float(args.lambda_margin)
    margin_cap = float(args.margin_cap)
    lambda_beta = float(args.lambda_beta)
    ctrl_weight = float(args.ctrl_weight)
    total_steps = int(args.steps)
    grad_accum = int(args.grad_accum)
    micro_bs = int(args.micro_bs)
    eval_every = max(1, int(args.eval_every))
    sweep_seqs = int(args.sweep_seqs)

    # Reference output_norm L2 norm (Unsloth UD-IQ2_XXS if available, else src_gguf)
    ref_norm_path = Path(args.unsloth_gguf) if getattr(args, "unsloth_gguf", "") else Path(prep_meta.get("unsloth_xxs_path", ""))
    if not ref_norm_path.exists():
        ref_norm_path = src_gguf
    _, ref_tidx = read_gguf_index(ref_norm_path)
    with open(ref_norm_path, "rb") as fr:
        ref_out_norm = read_tensor_raw(fr, ref_tidx["output_norm.weight"]).view(np.float32).copy()
    ref_out_norm_l2 = float(np.linalg.norm(ref_out_norm))

    model = MuseGlimmerGGUFModel(
        src_gguf, device=device, trainable=True, train_lmhead_subscales=True, bottleneck_mode=True, train_lattice_codes=False,
    )
    model.gradient_checkpointing = True

    # Law #10 Hard Freeze: freeze output_norm.weight AND output.weight (d_mult + sc + Polyak ls exclusion!)
    scale_params, norm_params, iq_sub_mods = _partition_postrco_params(model, freeze_output_norm=True)
    assert not model.gguf_norm_map["output_norm.weight"].requires_grad, "Law #10 violation: output_norm not frozen!"
    assert not model.gguf_linear_map["output.weight"].d_mult.requires_grad, "Law #10 violation: output.weight d_mult not frozen!"
    if hasattr(model.gguf_linear_map["output.weight"], "sc"):
        assert not model.gguf_linear_map["output.weight"].sc.requires_grad, "Law #10 violation: output.weight sc not frozen!"
    assert all(nm != "output.weight" for nm, _ in iq_sub_mods), "Bug B8 violation: output.weight in Polyak iq_sub_mods!"
    init_out_norm_l2 = float(model.gguf_norm_map["output_norm.weight"].detach().float().norm().item())
    out_norm_ratio = init_out_norm_l2 / max(ref_out_norm_l2, 1e-12)
    has_train_top10 = "top10_logits" in train_t and train_t["top10_logits"] is not None
    print(
        f"[e19-tail-opkl] Model={src_gguf.name} trainable scales={len(scale_params)} norms={len(norm_params)} "
        f"polyak_iq_sub={len(iq_sub_mods)} out_norm_ratio={out_norm_ratio:.6f} top10_logits={has_train_top10}",
        flush=True,
    )

    def _fmt(v: Any, spec: str = ".6f") -> str:
        return format(float(v), spec) if v is not None else "N/A"

    init_val128 = _eval_val128(
        model, val_t, val_slices, ctrl_ids, device=device, bs=4,
        alpha_skew=alpha_skew, lambda_margin=lambda_margin, margin_cap=margin_cap,
    )
    init_gates = evaluate_e19_kill_gates(
        init_val128, u_val128, file_bytes=src_gguf.stat().st_size, output_norm_ratio=out_norm_ratio,
    )
    init_g1_g7 = sum(1 for k in ("G1", "G2", "G3", "G4", "G5", "G6", "G7") if init_gates["gates"][k]["passed"])
    print(
        f"[e19-tail-opkl] INIT val_128: comp={_fmt(init_val128['composite'])} fw_kl={_fmt(init_val128['fw_kl'])} "
        f"fw_p99={_fmt(init_val128['fw_p99'], '.5f')} stem_kl={_fmt(init_val128['stem_kl'])} "
        f"ctrl_clean={_fmt(init_val128['ctrl_clean_kl'])} beta_fw={_fmt(init_val128['beta_top10_fw'], '.5f')} "
        f"G1-G7={init_g1_g7}/7 failed={init_gates['failed_gates']}",
        flush=True,
    )

    opt = torch.optim.AdamW(
        [
            {"params": scale_params, "lr": args.lr_scale, "weight_decay": 0.0},
            {"params": norm_params, "lr": args.lr_norm, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.98),
        eps=1e-6,
    )

    n_train = int(train_t["input_ids"].shape[0])
    rng = np.random.default_rng(202619)
    perm = rng.permutation(n_train)
    cursor = 0

    def _next_batch(k: int) -> List[int]:
        nonlocal cursor, perm
        out_i: List[int] = []
        for _ in range(k):
            if cursor >= n_train:
                perm = rng.permutation(n_train)
                cursor = 0
            out_i.append(int(perm[cursor]))
            cursor += 1
        return out_i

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

    # Deterministic stratified 32-seq subset of val_128 (12 FW + 8 STEM + 4 Math + 4 Code + 4 Sci)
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

    def _polyak_val128_sweep(cur_step: int) -> Tuple[int, Optional[Dict[str, Any]]]:
        if not iq_sub_mods:
            return 0, None
        t_sw = time.time()
        opt.zero_grad(set_to_none=True)
        g_acc: Dict[str, torch.Tensor] = {}
        handles = []
        for nm, mod in iq_sub_mods:
            mod.ls.requires_grad_(True)
            buf = torch.zeros_like(mod.ls, dtype=torch.bfloat16)
            g_acc[nm] = buf

            def _mk(b_t: torch.Tensor):
                def _hk(param: torch.Tensor) -> None:
                    if param.grad is not None:
                        b_t.add_(param.grad.to(torch.bfloat16))
                        param.grad = None
                return _hk

            handles.append(mod.ls.register_post_accumulate_grad_hook(_mk(buf)))

        sw_idxs = _next_batch(sweep_seqs)
        n_chunks = max(1, (len(sw_idxs) + micro_bs - 1) // micro_bs)
        loss_sw = 0.0
        for si in range(0, len(sw_idxs), micro_bs):
            bi = sw_idxs[si : si + micro_bs]
            x = train_t["input_ids"][bi].to(device)
            logits = model(x)[:, :-1, :]
            t_idx_b = train_t["top_idx"][bi].to(device, dtype=torch.long)
            top10_b = train_t["top10_logits"][bi].to(device) if has_train_top10 else None
            _, cm = _build_ctrl_boundary_mask(x[:, 1:], t_idx_b, ctrl_t)
            tot, _, _, _, _, _, _ = _weighted_tail_opkl_loss_and_metrics(
                logits, t_idx_b,
                train_t["top_prob"][bi].to(device), train_t["tail_prob"][bi].to(device),
                ctrl_mask=cm, alpha_skew=alpha_skew, rkl_weight=rkl_weight,
                tau0=tau0, huber_delta=huber_delta, beta_tail=beta_tail,
                lambda_margin=lambda_margin, margin_cap=margin_cap,
                lambda_beta=lambda_beta, ctrl_weight=ctrl_weight,
                top10_logits=top10_b,
            )
            (tot / n_chunks).backward()
            loss_sw += float(tot.item()) / n_chunks
            del x, logits, t_idx_b, top10_b, cm, tot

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
        torch.cuda.empty_cache()

        # Baseline full val_128 (returned on rejection so caller skips redundant full re-eval!) + 32-seq screening baseline
        vb_d = _eval_val128(
            model, val_t, val_slices, ctrl_ids, device=device, bs=4,
            alpha_skew=alpha_skew, lambda_margin=lambda_margin, margin_cap=margin_cap,
        )
        vb_32 = _eval_val128(
            model, val_t, val_slices, ctrl_ids, device=device, indices=val32_idxs, bs=4,
            alpha_skew=alpha_skew, lambda_margin=lambda_margin, margin_cap=margin_cap,
        )
        model.train()

        best_trial: Optional[Tuple[float, float, float, int]] = None  # (comp_32, alpha_try, thr, fl_try)
        for mult in (1.0, 0.33, 0.10):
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
                alpha_skew=alpha_skew, lambda_margin=lambda_margin, margin_cap=margin_cap,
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
                f"[e19-polyak] step={cur_step} screen32 alpha={alpha_try:.3f} flips={fl_try} "
                f"comp32={_fmt(va_32['composite'])} (base={_fmt(vb_32['composite'])})",
                flush=True,
            )

        if best_trial is None:
            print(f"[e19-polyak] step={cur_step} REJECTED all trials on val32 ({time.time()-t_sw:.1f}s)", flush=True)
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
            alpha_skew=alpha_skew, lambda_margin=lambda_margin, margin_cap=margin_cap,
        )
        model.train()
        strict_ok = bool(
            va_d["composite"] is not None and vb_d["composite"] is not None
            and va_d["composite"] < vb_d["composite"]
            and va_d["fw_kl"] is not None and va_d["fw_kl"] <= u_val128["fw_kl"]
            and va_d["fw_p99"] is not None and va_d["fw_p99"] <= u_val128["fw_p99"]
            and va_d["fw_max"] is not None and va_d["fw_max"] <= u_val128["fw_max"]
            and va_d["fw_margin"] is not None and va_d["fw_margin"] <= u_val128["fw_margin"]
            and va_d["beta_top10_fw"] is not None and 0.992 <= va_d["beta_top10_fw"] <= 1.018
            and va_d["beta_top10_stem"] is not None and 0.992 <= va_d["beta_top10_stem"] <= 1.018
        )
        if strict_ok:
            print(
                f"[e19-polyak] step={cur_step} ACCEPTED flips={fl_best} alpha={alpha_best:.3f} "
                f"comp {_fmt(vb_d['composite'])}->{_fmt(va_d['composite'])} "
                f"fw_kl {_fmt(vb_d['fw_kl'])}->{_fmt(va_d['fw_kl'])} "
                f"fw_p99 {_fmt(vb_d['fw_p99'], '.5f')}->{_fmt(va_d['fw_p99'], '.5f')} "
                f"beta_fw={_fmt(va_d['beta_top10_fw'], '.5f')} ({time.time()-t_sw:.1f}s)",
                flush=True,
            )
            return fl_best, va_d

        for mod, rb in rbs_best:
            rollback_subscale_flips(mod, rb)
        print(
            f"[e19-polyak] step={cur_step} REJECTED on full val_128 alpha={alpha_best:.3f} flips={fl_best} "
            f"comp={_fmt(va_d['composite'])} fw_kl={_fmt(va_d['fw_kl'])} fw_p99={_fmt(va_d['fw_p99'], '.5f')} "
            f"fw_max={_fmt(va_d['fw_max'], '.4f')} fw_margin={_fmt(va_d['fw_margin'])} "
            f"beta_fw={_fmt(va_d['beta_top10_fw'], '.5f')} beta_stem={_fmt(va_d['beta_top10_stem'], '.5f')} ({time.time()-t_sw:.1f}s)",
            flush=True,
        )
        return 0, vb_d

    best_key = _rank_key(init_val128, init_gates)
    best_step = 0
    best_snap = _snap()
    history: List[Dict[str, Any]] = [{"step": 0, "val128": init_val128, "gates_passed": init_g1_g7}]
    total_sub_flips = 0
    sweep_steps = {total_steps // 2, total_steps} if total_steps >= 4 else set()
    warmup_steps = min(8, max(1, total_steps // 12))
    seqs_per_step = grad_accum * micro_bs

    model.train()
    for step in range(1, total_steps + 1):
        if step <= warmup_steps:
            lr_mult = step / float(warmup_steps)
        else:
            prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            lr_mult = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = args.lr_scale * lr_mult
        opt.param_groups[1]["lr"] = args.lr_norm * lr_mult
        opt.zero_grad(set_to_none=True)

        step_idxs = _next_batch(seqs_per_step)
        n_mb = max(1, (len(step_idxs) + micro_bs - 1) // micro_bs)
        fkl_acc = srkl_acc = marg_acc = beta_acc = p99_acc = gt1_acc = 0.0
        for mb_s in range(0, len(step_idxs), micro_bs):
            bi = step_idxs[mb_s : mb_s + micro_bs]
            x = train_t["input_ids"][bi].to(device)
            logits = model(x)[:, :-1, :]
            t_idx_b = train_t["top_idx"][bi].to(device, dtype=torch.long)
            top10_b = train_t["top10_logits"][bi].to(device) if has_train_top10 else None
            _, cm = _build_ctrl_boundary_mask(x[:, 1:], t_idx_b, ctrl_t)
            tot, fkl_v, srkl_v, marg_v, beta_v, p99_v, gt1_v = _weighted_tail_opkl_loss_and_metrics(
                logits, t_idx_b,
                train_t["top_prob"][bi].to(device), train_t["tail_prob"][bi].to(device),
                ctrl_mask=cm, alpha_skew=alpha_skew, rkl_weight=rkl_weight,
                tau0=tau0, huber_delta=huber_delta, beta_tail=beta_tail,
                lambda_margin=lambda_margin, margin_cap=margin_cap,
                lambda_beta=lambda_beta, ctrl_weight=ctrl_weight,
                top10_logits=top10_b,
            )
            (tot / n_mb).backward()
            fkl_acc += float(fkl_v.item()) / n_mb
            srkl_acc += float(srkl_v.item()) / n_mb
            marg_acc += float(marg_v.item()) / n_mb
            beta_acc += float(beta_v.item()) / n_mb
            p99_acc += float(p99_v.item()) / n_mb
            gt1_acc += float(gt1_v.item()) / n_mb
            del x, logits, t_idx_b, top10_b, cm, tot, fkl_v, srkl_v, marg_v, beta_v, p99_v, gt1_v

        # Step-1 Non-Zero Gradient Gate (AGENTS.md Section 2) + Law #10 Zero-Grad Freeze Assertion
        if step == 1:
            assert model.gguf_norm_map["output_norm.weight"].grad is None, "Frozen output_norm received grad!"
            assert model.gguf_linear_map["output.weight"].d_mult.grad is None, "Frozen output.weight received grad!"
            if hasattr(model.gguf_linear_map["output.weight"], "sc"):
                assert model.gguf_linear_map["output.weight"].sc.grad is None, "Frozen output.weight.sc received grad!"
            g_first = model.gguf_linear_map["blk.0.ffn_down.weight"].d_mult.grad
            g_last = model.gguf_linear_map[f"blk.{model.n_layer - 1}.ffn_down.weight"].d_mult.grad
            assert g_first is not None and torch.isfinite(g_first).all() and float(g_first.abs().sum()) > 0.0
            assert g_last is not None and torch.isfinite(g_last).all() and float(g_last.abs().sum()) > 0.0
            print(
                f"[e19-tail-opkl] Step-1 Grad Gate PASS: blk.0={float(g_first.abs().sum()):.4f} "
                f"blk.{model.n_layer-1}={float(g_last.abs().sum()):.4f} | frozen head grad=None",
                flush=True,
            )
            del g_first, g_last

        torch.nn.utils.clip_grad_norm_(scale_params + norm_params, max_norm=float(args.grad_clip))
        opt.step()
        with torch.no_grad():
            for nm, mod in model.gguf_linear_map.items():
                if nm == "output.weight":
                    continue
                mod.d_mult.clamp_(0.5, 2.0)
                if hasattr(mod, "dmin_mult"):
                    mod.dmin_mult.clamp_(0.5, 2.0)
            mod = None  # release loop reference to last linear module

        vm_after_sweep: Optional[Dict[str, Any]] = None
        if step in sweep_steps:
            nfl, vm_after_sweep = _polyak_val128_sweep(step)
            total_sub_flips += nfl

        if step % eval_every == 0 or step == total_steps or vm_after_sweep is not None:
            vm = vm_after_sweep if vm_after_sweep is not None else _eval_val128(
                model, val_t, val_slices, ctrl_ids, device=device, bs=4,
                alpha_skew=alpha_skew, lambda_margin=lambda_margin, margin_cap=margin_cap,
            )
            model.train()
            g_cur = evaluate_e19_kill_gates(
                vm, u_val128, file_bytes=src_gguf.stat().st_size, output_norm_ratio=out_norm_ratio,
            )
            g1_g7_cur = sum(1 for k in ("G1", "G2", "G3", "G4", "G5", "G6", "G7") if g_cur["gates"][k]["passed"])
            history.append({
                "step": step,
                "train_fkl": round(fkl_acc, 6),
                "train_skew_rkl": round(srkl_acc, 6),
                "train_margin": round(marg_acc, 6),
                "train_beta_top10": round(beta_acc, 5),
                "train_p99": round(p99_acc, 5),
                "train_frac_gt1": round(gt1_acc, 5),
                "cum_sub_flips": total_sub_flips,
                "gates_passed": g1_g7_cur,
                "failed_gates": g_cur["failed_gates"],
                "val128": vm,
            })
            print(
                f"[e19-tail-opkl] step={step}/{total_steps} tr_fkl={fkl_acc:.5f} tr_beta={beta_acc:.4f} | "
                f"val128 comp={_fmt(vm['composite'])} fw={_fmt(vm['fw_kl'])} p99={_fmt(vm['fw_p99'], '.5f')} "
                f"stem={_fmt(vm['stem_kl'])} ctrl={_fmt(vm['ctrl_clean_kl'])} beta_fw={_fmt(vm['beta_top10_fw'], '.5f')} "
                f"G1-G7={g1_g7_cur}/7 failed={g_cur['failed_gates']}",
                flush=True,
            )
            rk = _rank_key(vm, g_cur)
            if (
                rk > best_key
                and vm["fw_kl"] is not None
                and vm["fw_kl"] <= max(float(init_val128["fw_kl"]), float(u_val128["fw_kl"])) + 0.001
            ):
                best_key = rk
                best_step = step
                best_snap = _snap()
            if (
                vm["overall"]["kl"] is None
                or vm["overall"]["kl"] > max(1.5 * float(init_val128["overall"]["kl"]), float(init_val128["overall"]["kl"]) + 0.03)
            ):
                raise RuntimeError(f"Fail-fast divergence at step {step}: {vm['overall']}")

    _restore(best_snap)
    final_val128 = _eval_val128(
        model, val_t, val_slices, ctrl_ids, device=device, bs=4,
        alpha_skew=alpha_skew, lambda_margin=lambda_margin, margin_cap=margin_cap,
    )
    final_val64: Optional[Dict[str, Any]] = None
    if val64_bundle is not None:
        final_val64 = _eval_4domain(
            model, val64_bundle["val"], val64_bundle["slices"], val64_bundle["ctrl_ids"], device=device, bs=4,
            lambda_margin=lambda_margin, margin_cap=margin_cap,
        )

    # Free ALL training state, teacher caches, optimizer states & closures BEFORE streaming GGUF export!
    del best_snap, train_t, val_t, vb, val64_bundle, opt, scale_params, norm_params, ctrl_t
    del _snap, _restore, _polyak_val128_sweep
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    dst_gguf = out_dir / (args.dst_name or "Muse-Glimmer-1.5-30B-Nagi-E19-IQ2_XXS.gguf")
    p_stats = stream_export_patched_gguf(model, src_gguf, dst_gguf)
    old_ft = _patch_gguf_file_type_inplace(dst_gguf, file_type=19)
    p_stats["file_type_patched"] = {"old": old_ft, "new": 19}

    # Verify exact output_norm L2 ratio directly from exported dst_gguf
    _, dst_tidx = read_gguf_index(dst_gguf)
    with open(dst_gguf, "rb") as fd:
        dst_out_norm = read_tensor_raw(fd, dst_tidx["output_norm.weight"]).view(np.float32).copy()
    final_out_norm_ratio = float(np.linalg.norm(dst_out_norm)) / max(ref_out_norm_l2, 1e-12)
    dst_bytes = int(dst_gguf.stat().st_size)

    # Free ALL remaining GPU/model references BEFORE _verify_pytorch_vs_llamacpp (< 100 MB VRAM allocated!)
    del model, iq_sub_mods
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        alloc_mb = torch.cuda.memory_allocated(device) / (1024**2)
        print(f"[e19-tail-opkl] Post-export GPU memory_allocated={alloc_mb:.2f} MB", flush=True)
        assert alloc_mb < 100.0, f"GPU VRAM leak before _verify_pytorch_vs_llamacpp: {alloc_mb:.2f} MB >= 100 MB"

    # Step verify_logits 3/3 + 60s MATH-32 + MMLU-32 smoke loop check
    verify_res = _verify_pytorch_vs_llamacpp(dst_gguf, device=device, port=18956)
    verify_ok = bool(verify_res.get("ok") and verify_res.get("matches") == verify_res.get("total"))
    max_lp_diff = float(verify_res.get("max_lp_diff", 999.0))
    smoke_skipped = bool(getattr(args, "skip_smoke", False))
    if smoke_skipped:
        smoke_res: Dict[str, Any] = {"skipped": True, "smoke_loops": None, "smoke_truncs": None}
    else:
        smoke_res = _run_e19_smoke_check(dst_gguf, cache_dir=cache_dir, port=18957, parallel=64)
        print(f"[e19-tail-opkl] LIVE SMOKE (MATH-32+MMLU-32): {smoke_res}", flush=True)

    kill_gates = evaluate_e19_kill_gates(
        cand_val128=final_val128,
        unsloth_val128=u_val128,
        cand_val64=final_val64,
        unsloth_val64=u_val64,
        file_bytes=dst_bytes,
        verify_ok=verify_ok,
        max_lp_diff=max_lp_diff,
        smoke_loops=None if smoke_skipped else int(smoke_res.get("smoke_loops", -1)),
        smoke_truncs=None if smoke_skipped else int(smoke_res.get("smoke_truncs", -1)),
        smoke_skipped=smoke_skipped,
        output_norm_ratio=final_out_norm_ratio,
    )

    summary = {
        "stage": "e19_tail_opkl",
        "src_gguf": str(src_gguf),
        "dst_gguf": str(dst_gguf),
        "dst_bytes": dst_bytes,
        "dst_gib": round(dst_bytes / (1024**3), 5),
        "best_step": best_step,
        "total_sub_flips": total_sub_flips,
        "output_norm_ratio": round(final_out_norm_ratio, 6),
        "hyperparams": {
            "steps": total_steps, "grad_accum": grad_accum, "micro_bs": micro_bs,
            "lr_scale": args.lr_scale, "lr_norm": args.lr_norm, "grad_clip": args.grad_clip,
            "alpha_skew": alpha_skew, "rkl_weight": rkl_weight, "tau0": tau0,
            "huber_delta": huber_delta, "beta_tail": beta_tail,
            "lambda_margin": lambda_margin, "margin_cap": margin_cap,
            "lambda_beta": lambda_beta, "ctrl_weight": ctrl_weight,
        },
        "init_val128": init_val128,
        "final_val128": final_val128,
        "unsloth_val128": u_val128,
        "final_val64": final_val64,
        "unsloth_val64": u_val64,
        "patch_stats": p_stats,
        "verify_logits": verify_res,
        "smoke": smoke_res,
        "kill_gates_passed": bool(kill_gates["all_passed"]),
        "kill_gates": kill_gates,
        "history": history,
        "wall_s": round(time.time() - t0, 2),
    }
    (out_dir / "e19_tail_opkl_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[e19-tail-opkl] COMPLETE in {summary['wall_s']}s | best_step={best_step} | "
        f"bytes={dst_bytes} ({summary['dst_gib']} GiB) | "
        f"KILL_GATES={kill_gates['n_passed']}/8 all_passed={kill_gates['all_passed']} failed={kill_gates['failed_gates']}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Nagi-Apex Wall-Clock Sprint Engine (Pillar 8)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p0 = sub.add_parser("gate0")
    p0.add_argument("--out", required=True)
    p0.add_argument("--cache", default="/results/cache")
    p0.add_argument("--unsloth-gguf", required=True)
    p0.add_argument("--stage3-gguf", required=True)
    p0.add_argument("--stage4-gguf", required=True)
    p0.add_argument("--n-math", type=int, default=64)
    p0.set_defaults(func=cmd_gate0)

    p1 = sub.add_parser("jinja-prep")
    p1.add_argument("--out", required=True)
    p1.add_argument("--cache", default="/results/cache")
    p1.add_argument("--cal-seqs", type=int, default=512)
    p1.add_argument("--seq-len", type=int, default=1024)
    p1.set_defaults(func=cmd_jinja_prep)

    p2 = sub.add_parser("jinja-postrco")
    p2.add_argument("--out", required=True)
    p2.add_argument("--prep-dir", required=True)
    p2.add_argument("--cache", default="/results/cache")
    p2.add_argument("--src-gguf", required=True)
    p2.add_argument("--dst-name", default="Muse-Glimmer-1.5-30B-Nagi-Apex-IQ2_XS.gguf")
    p2.add_argument("--steps", type=int, default=80)
    p2.add_argument("--polish-steps", type=int, default=16)
    p2.add_argument("--grad-accum", type=int, default=4)
    p2.add_argument("--lr-scale", type=float, default=2.5e-4)
    p2.add_argument("--lr-norm", type=float, default=7e-5)
    p2.add_argument("--lambda-margin", type=float, default=0.20)
    p2.add_argument("--margin-cap", type=float, default=2.0)
    p2.add_argument("--ctrl-weight", type=float, default=2.0)
    p2.add_argument("--rkl-weight", type=float, default=0.0)
    p2.add_argument("--freeze-output-norm", action="store_true")
    p2.add_argument("--sweep-seqs", type=int, default=16)
    p2.set_defaults(func=cmd_jinja_postrco)

    p3 = sub.add_parser("eval-shard")
    p3.add_argument("--out", required=True)
    p3.add_argument("--cache", default="/results/cache")
    p3.add_argument("--gguf", required=True)
    p3.add_argument("--shard", required=True, choices=["math_a", "math_b", "math_tail", "math500", "he_json", "he_mmlu_json", "mmlu"])
    p3.add_argument("--parallel", type=int, default=64)
    p3.add_argument("--reasoning-effort", default="low")
    p3.set_defaults(func=cmd_eval_shard)

    p4 = sub.add_parser("probe-xxs")
    p4.add_argument("--out", required=True)
    p4.add_argument("--cache", default="/results/cache")
    p4.add_argument("--prep-dir", default="/results/sprint_jinja_prep_v2")
    p4.add_argument("--e15-gguf", default="/results/sprint_jinja_postrco_v1/Muse-Glimmer-1.5-30B-Nagi-Apex-IQ2_XS.gguf")
    p4.add_argument("--n-math", type=int, default=128)
    p4.set_defaults(func=cmd_probe_xxs)

    p5 = sub.add_parser("eval-xxs-gate")
    p5.add_argument("--out", required=True)
    p5.add_argument("--cache", default="/results/cache")
    p5.add_argument("--prep-dir", default="/results/sprint_jinja_prep_v2")
    p5.add_argument("--gguf", required=True)
    p5.add_argument("--n-math", type=int, default=128)
    p5.add_argument("--parallel", type=int, default=64)
    p5.set_defaults(func=cmd_eval_xxs_gate)

    p6 = sub.add_parser("eval-xxs-paired")
    p6.add_argument("--out", required=True)
    p6.add_argument("--cache", default="/results/cache")
    p6.add_argument("--nagi-gguf", required=True)
    p6.add_argument("--unsloth-gguf", default="")
    p6.add_argument("--n-math", type=int, default=128)
    p6.add_argument("--unsloth-math", type=int, default=0)
    p6.add_argument("--tasks", default="math,he,mmlu,json")
    p6.add_argument("--unsloth-tasks", default="")
    p6.add_argument("--parallel", type=int, default=32)
    p6.add_argument("--math-max-tokens", type=int, default=2048)
    p6.add_argument("--mmlu-max-tokens", type=int, default=1024)
    p6.add_argument("--ctx-size", type=int, default=0)
    p6.add_argument("--math-start", type=int, default=0)
    p6.add_argument("--math-end", type=int, default=0)
    p6.add_argument("--math-ranges", default="")
    p6.set_defaults(func=cmd_eval_xxs_paired)

    p7 = sub.add_parser("prep-cdq-1m")
    p7.add_argument("--out", required=True)
    p7.add_argument("--cache", default="/results/cache")
    p7.add_argument("--reuse-val-dir", default="/results/sprint_jinja_prep_v2")
    p7.add_argument("--cal-seqs", type=int, default=768)
    p7.add_argument("--seq-len", type=int, default=1024)
    p7.set_defaults(func=cmd_prep_cdq_1m)

    p8 = sub.add_parser("probe-e18a")
    p8.add_argument("--out", required=True)
    p8.add_argument("--prep-dir", default="/results/prep_cdq_1m_v2")
    p8.add_argument("--bf16-gguf", default="/results/cache/glimmer_ggufs/Muse-Glimmer-1.5-30B-BF16.gguf")
    p8.add_argument("--unsloth-gguf", default="/results/cache/glimmer_ggufs/Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf")
    p8.add_argument("--nagi-gguf", default="/results/compile_cdq_xxs_v5/Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS.gguf")
    p8.add_argument("--skip-bf16", action="store_true")
    p8.set_defaults(func=cmd_probe_e18a)

    p9 = sub.add_parser("pooled-eval-v2")
    p9.add_argument("--out", required=True)
    p9.add_argument("--cache", default="/results/cache")
    p9.add_argument("--gguf", required=True)
    p9.add_argument("--parallel", type=int, default=96)
    p9.add_argument("--threads-http", type=int, default=16)
    p9.add_argument("--ctx-size", type=int, default=10240)
    p9.add_argument("--max-tokens", type=int, default=None, help="Uniform max_tokens override for all tasks")
    p9.add_argument("--math-max-tokens", type=int, default=8192)
    p9.add_argument("--mmlu-max-tokens", type=int, default=8192)
    p9.add_argument("--he-max-tokens", type=int, default=8192)
    p9.add_argument("--json-max-tokens", type=int, default=8192)
    p9.add_argument("--tasks", default="math,mmlu,he,json")
    p9.add_argument("--math-start", type=int, default=0)
    p9.add_argument("--math-end", type=int, default=0)
    p9.add_argument("--n-samples", type=int, default=1)
    p9.add_argument("--seed-start", type=int, default=0)
    p9.add_argument("--skip-json", action="store_true")
    p9.add_argument("--temperature", type=float, default=0.0)
    p9.add_argument("--top-p", type=float, default=1.0)
    p9.add_argument("--top-k", type=int, default=1)
    p9.add_argument("--seed-base", type=int, default=42)
    p9.add_argument("--reasoning-effort", default="low")
    p9.add_argument("--port", type=int, default=18980)
    p9.set_defaults(func=cmd_pooled_eval_v2)

    p10 = sub.add_parser("prep-v3-cpu")
    p10.add_argument("--out", required=True)
    p10.add_argument("--cache", default="/results/cache")
    p10.add_argument("--fw-docs", type=int, default=1600)
    p10.add_argument("--fw-skip", type=int, default=3000)
    p10.set_defaults(func=cmd_prep_v3_cpu)

    p11 = sub.add_parser("prep-v3-gpu")
    p11.add_argument("--out", required=True)
    p11.add_argument("--cpu-dir", required=True)
    p11.add_argument("--cache", default="/results/cache")
    p11.add_argument("--val64-dir", default="/results/sprint_jinja_prep_v2")
    p11.add_argument("--cal-seqs", type=int, default=1536)
    p11.add_argument("--seq-len", type=int, default=1024)
    p11.add_argument("--parallel", type=int, default=64)
    p11.add_argument("--port", type=int, default=18958)
    p11.set_defaults(func=cmd_prep_v3_gpu)

    p12 = sub.add_parser("e19-tail-opkl")
    p12.add_argument("--out", required=True)
    p12.add_argument("--prep-dir", required=True)
    p12.add_argument("--src-gguf", "--stage2-gguf", dest="src_gguf", required=True)
    p12.add_argument("--dst-name", default="Muse-Glimmer-1.5-30B-Nagi-E19-IQ2_XXS.gguf")
    p12.add_argument("--cache", default="/results/cache")
    p12.add_argument("--val64-dir", default="/results/sprint_jinja_prep_v2")
    p12.add_argument("--unsloth-gguf", default="")
    p12.add_argument("--steps", type=int, default=92)
    p12.add_argument("--grad-accum", type=int, default=8)
    p12.add_argument("--micro-bs", type=int, default=2)
    p12.add_argument("--lr-scale", type=float, default=1.5e-4)
    p12.add_argument("--lr-norm", type=float, default=4.0e-5)
    p12.add_argument("--grad-clip", type=float, default=1.0)
    p12.add_argument("--alpha-skew", type=float, default=0.10)
    p12.add_argument("--rkl-weight", type=float, default=0.35)
    p12.add_argument("--tau0", type=float, default=0.25)
    p12.add_argument("--huber-delta", type=float, default=1.0)
    p12.add_argument("--beta-tail", type=float, default=0.50)
    p12.add_argument("--lambda-margin", type=float, default=0.20)
    p12.add_argument("--margin-cap", type=float, default=2.0)
    p12.add_argument("--lambda-beta", type=float, default=0.50)
    p12.add_argument("--ctrl-weight", type=float, default=2.5)
    p12.add_argument("--eval-every", type=int, default=23)
    p12.add_argument("--sweep-seqs", type=int, default=32)
    p12.add_argument("--skip-smoke", action="store_true")
    p12.set_defaults(func=cmd_e19_tail_opkl)

    def _dispatch_e20_tail_opkl(a: argparse.Namespace) -> None:
        from nagi_quant.e20_core import cmd_e20_tail_opkl
        cmd_e20_tail_opkl(a)

    def _dispatch_e20_canary(a: argparse.Namespace) -> None:
        from nagi_quant.e20_pipeline import cmd_e20_canary
        cmd_e20_canary(a)

    def _dispatch_e20_onpolicy_prep(a: argparse.Namespace) -> None:
        from nagi_quant.e20_pipeline import cmd_e20_onpolicy_prep
        cmd_e20_onpolicy_prep(a)

    def _dispatch_e21_longcot_prep(a: argparse.Namespace) -> None:
        from nagi_quant.e20_pipeline import cmd_e21_longcot_prep
        cmd_e21_longcot_prep(a)

    def _dispatch_e21_ood_gate(a: argparse.Namespace) -> None:
        from nagi_quant.e20_pipeline import cmd_e21_ood_gate
        cmd_e21_ood_gate(a)

    from nagi_quant.e20_core import register_e20_tail_opkl_parser

    p13 = register_e20_tail_opkl_parser(sub)
    p13.set_defaults(func=_dispatch_e20_tail_opkl)

    p14 = sub.add_parser("e20-canary")
    p14.add_argument("--out", "--out-dir", dest="out", required=True)
    p14.add_argument("--cache", default="/results/cache")
    p14.add_argument("--s1a-gguf", default="/results/e19_stage23_v1/stage2_s1a/Muse-Glimmer-1.5-30B-Nagi-E19-S1a.gguf")
    p14.add_argument("--e19-gguf", default="/results/e19_stage23_v1/Muse-Glimmer-1.5-30B-Nagi-E19-IQ2_XXS.gguf")
    p14.add_argument("--norm-scale", type=float, default=1.015)
    p14.add_argument("--max-tokens", type=int, default=2560)
    p14.add_argument("--ctx-size", type=int, default=3584)
    p14.add_argument("--parallel", type=int, default=32)
    p14.add_argument("--temperature", type=float, default=0.6)
    p14.add_argument("--top-p", type=float, default=0.95)
    p14.add_argument("--top-k", type=int, default=40)
    p14.add_argument("--seed-base", type=int, default=202620)
    p14.add_argument("--port", type=int, default=18960)
    p14.add_argument("--work-s", type=int, default=600)
    p14.add_argument("--skip-step0b", action="store_true")
    p14.set_defaults(func=_dispatch_e20_canary)

    p15 = sub.add_parser("e20-onpolicy-prep")
    p15.add_argument("--out", "--out-dir", dest="out", required=True)
    p15.add_argument("--prep-dir", default="/results/e19_prep_v3_gpu")
    p15.add_argument("--cpu-dir", default="")
    p15.add_argument("--student-gguf", required=True)
    p15.add_argument("--bf16-gguf", default="")
    p15.add_argument("--cache", default="/results/cache")
    p15.add_argument("--target-seqs", type=int, default=384)
    p15.add_argument("--raw-prompts", type=int, default=520)
    p15.add_argument("--seq-len", type=int, default=1024)
    p15.add_argument("--n-predict", type=int, default=1024)
    p15.add_argument("--parallel", type=int, default=64)
    p15.add_argument("--temperature", type=float, default=0.6)
    p15.add_argument("--top-p", type=float, default=0.95)
    p15.add_argument("--top-k", type=int, default=40)
    p15.add_argument("--max-trunc-frac", type=float, default=0.20)
    p15.add_argument("--min-gen-tokens", type=int, default=128)
    p15.add_argument("--port", type=int, default=18962)
    p15.add_argument("--work-s", type=int, default=600)
    p15.set_defaults(func=_dispatch_e20_onpolicy_prep)

    p16 = sub.add_parser("e21-longcot-prep")
    p16.add_argument("--gguf", required=True)
    p16.add_argument("--bf16-dir", default="/results/cache/glimmer_ggufs")
    p16.add_argument("--prep-dir", default="/results/e19_prep_v3_gpu")
    p16.add_argument("--out-dir", "--out", dest="out_dir", required=True)
    p16.add_argument("--cache", default="/results/cache")
    p16.add_argument("--val64-dir", default="/results/sprint_jinja_prep_v2")
    p16.add_argument("--n-train", type=int, default=192)
    p16.add_argument("--n-val", type=int, default=64)
    p16.add_argument("--seq-len", type=int, default=2048)
    p16.add_argument("--min-gen-tok", type=int, default=700)
    p16.add_argument("--temperature", type=float, default=0.2)
    p16.add_argument("--top-p", type=float, default=0.95)
    p16.add_argument("--top-k", type=int, default=40)
    p16.add_argument("--parallel", type=int, default=64)
    p16.add_argument("--port", type=int, default=18966)
    p16.add_argument("--reasoning-effort", default="low")
    p16.add_argument("--ood-suite", default="")
    p16.add_argument("--work-s", type=int, default=1620)
    p16.add_argument("--unsloth-gguf", default="")
    p16.set_defaults(func=_dispatch_e21_longcot_prep)

    p17 = sub.add_parser("e21-ood-gate")
    p17.add_argument("--gguf", required=True)
    p17.add_argument("--prep-dir", default="/results/e19_prep_v3_gpu")
    p17.add_argument("--val-long-dir", default="")
    p17.add_argument("--out-dir", "--out", dest="out_dir", required=True)
    p17.add_argument("--cache", default="/results/cache")
    p17.add_argument("--val64-dir", default="/results/sprint_jinja_prep_v2")
    p17.add_argument("--unsloth-ood-summary", default="")
    p17.add_argument("--s3-summary", default="")
    p17.add_argument("--suite-cache", default="/results/e21_ood_suite_v1/suite.json")
    p17.add_argument("--longcot-prompts", default="")
    p17.add_argument("--bf16-dir", default="")
    p17.add_argument("--skip-val-eval", action="store_true")
    p17.add_argument("--beta-upper", type=float, default=0.994)
    p17.add_argument("--parallel", type=int, default=48)
    p17.add_argument("--max-tokens", type=int, default=4096)
    p17.add_argument("--seed-base", type=int, default=202621)
    p17.add_argument("--port", type=int, default=18968)
    p17.add_argument("--work-s", type=int, default=1050)
    p17.set_defaults(func=_dispatch_e21_ood_gate)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
