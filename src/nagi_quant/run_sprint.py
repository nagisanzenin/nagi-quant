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
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
        if len(ids) == 1:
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
    # Mask v1 to find exact runner-up logit across full vocab
    z_masked = z.scatter(-1, v1.unsqueeze(-1), -1e9)
    z_runner = z_masked.max(dim=-1).values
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

    scale_params: List[nn.Parameter] = []
    norm_params: List[nn.Parameter] = []
    for nm, p in model.gguf_norm_map.items():
        if freeze_output_norm and nm == "output_norm.weight":
            p.requires_grad_(False)
            continue
        norm_params.append(p)
    iq_sub_mods: List[Tuple[str, nn.Module]] = []
    for nm, mod in model.gguf_linear_map.items():
        if freeze_output_norm and nm == "output.weight":
            mod.d_mult.requires_grad_(False)
        else:
            scale_params.append(mod.d_mult)
        if hasattr(mod, "dmin_mult"):
            scale_params.append(mod.dmin_mult)
        if hasattr(mod, "ls"):
            mod.ls.requires_grad_(False)
            iq_sub_mods.append((nm, mod))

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


def cmd_pooled_eval_v2(args: argparse.Namespace) -> None:
    """Single-pool 1,064-prompt longest-first (MATH-500 -> MMLU-200 -> HE-164 -> JSON-200) greedy evaluator.

    - FP16 KV cache untouched; single llama-server with --ctx-size 3072 --parallel 96 --threads-http 16.
    - Incremental JSONL checkpointing every 32 completions (fault-resumable) + raw_responses.jsonl.gz archive.
    - Parallel /tokenize loop audit (content-only legacy + full reasoning+content) and dual-column grading
      (`legacy_comparable` vs `strict_audit_v2`) saved to `pooled_eval_v2_summary.json`.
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
    temperature = float(getattr(args, "temperature", 0.0))
    top_p = float(getattr(args, "top_p", 1.0))
    top_k = int(getattr(args, "top_k", 1 if temperature == 0.0 else 40))
    seed_base = int(getattr(args, "seed_base", 42))
    selected_tasks = [t.strip().lower() for t in str(getattr(args, "tasks", "math,mmlu,he,json")).split(",") if t.strip()]

    # Build selected prompts ordered longest-first: MATH-500 -> MMLU-200 -> HE-164 -> JSON-200
    letters = "ABCDEFGHIJ"
    uni_max = getattr(args, "max_tokens", None)
    task_max_tokens = {
        "math": int(uni_max if uni_max is not None else getattr(args, "math_max_tokens", 8192)),
        "mmlu": int(uni_max if uni_max is not None else getattr(args, "mmlu_max_tokens", 8192)),
        "he": int(uni_max if uni_max is not None else getattr(args, "he_max_tokens", 8192)),
        "json": int(uni_max if uni_max is not None else getattr(args, "json_max_tokens", 8192)),
    }
    base_jobs: List[Tuple[str, int, str, int]] = []
    if "math" in selected_tasks:
        for idx, r in enumerate(benches["math500"]):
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

    jobs: List[Tuple[str, int, int, str, int]] = []
    for task, idx, prompt, max_tok in base_jobs:
        k_task = 1 if task == "json" else n_samples
        for sid in range(k_task):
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
        f"ctx_per_slot={ctx_size}, max_tok={task_max_tokens}, n_samples={n_samples}, temp={temperature}, "
        f"pending={len(pending)}/{n_total})...",
        flush=True,
    )

    t_gen0 = time.time()
    srv, log_path = _start_llama_server_v2(
        gguf_path, port=port, ctx_size=ctx_size, parallel=par,
        threads_http=threads_http, reasoning_effort=reasoning_effort, ngl=99,
    )
    try:
        pending_buf: List[Dict[str, Any]] = []
        done_cnt = len(completed)

        def _flush_buf() -> None:
            if not pending_buf:
                return
            with open(ckpt_path, "a", encoding="utf-8") as cf:
                for item in pending_buf:
                    cf.write(json.dumps(item, ensure_ascii=False) + "\n")
                cf.flush()
            pending_buf.clear()

        if pending:
            def _run_one(item: Tuple[str, int, int, str, int]) -> Dict[str, Any]:
                task, idx, sid, prompt, max_tok = item
                req_seed = (seed_base + sid * 10007 + idx) if (n_samples > 1 or temperature > 0.0) else None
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

            with concurrent.futures.ThreadPoolExecutor(max_workers=par) as ex:
                # Submit in strict longest-first order so tail drain overlaps!
                futs = [ex.submit(_run_one, j) for j in pending]
                for fut in concurrent.futures.as_completed(futs):
                    rec = fut.result()
                    completed[(rec["task"], rec["idx"], rec["sample_id"])] = rec
                    pending_buf.append(rec)
                    done_cnt += 1
                    if len(pending_buf) >= 32 or done_cnt == n_total:
                        _flush_buf()
                        dt = max(1e-3, time.time() - t_gen0)
                        tot_ct = sum(v["completion_tokens"] for v in completed.values())
                        print(
                            f"[pooled-eval-v2] {done_cnt}/{n_total} done ({100.0*done_cnt/n_total:.1f}%) "
                            f"tot_comp_tok={tot_ct:,} tok/s={tot_ct/dt:.1f} elapsed={dt:.1f}s",
                            flush=True,
                        )
        gen_wall_s = round(time.time() - t_gen0, 2)

        # Canonical order matching jobs list
        ordered_recs = [completed[(t, i, s)] for t, i, s, _, _ in jobs]

        # Parallel /tokenize loop detection across ALL items (both legacy content-only & full reasoning+content)
        t_tok0 = time.time()
        legacy_texts = [r["content"] for r in ordered_recs]
        full_texts = [
            f"{r['reasoning_content']}\n{r['content']}" if r["reasoning_content"] else r["content"]
            for r in ordered_recs
        ]
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            toks_legacy = list(ex.map(lambda s: _tokenize_server(port, s, add_special=False), legacy_texts))
            toks_full = list(ex.map(lambda s: _tokenize_server(port, s, add_special=False), full_texts))
        health_legacy = analyze_generation_health(toks_legacy)
        health_full = analyze_generation_health(toks_full)
        loop_rate_legacy_pct = round(100.0 * float(health_legacy.get("infinite_loop_rate", 0.0)), 3)
        loop_rate_full_pct = round(100.0 * float(health_full.get("infinite_loop_rate", 0.0)), 3)
        print(
            f"[pooled-eval-v2] Parallel /tokenize loop audit done in {time.time()-t_tok0:.1f}s | "
            f"legacy={loop_rate_legacy_pct}% full={loop_rate_full_pct}%",
            flush=True,
        )
    except Exception:
        _stop_llama_server(srv, log_path, dump_tail=True)
        raise
    else:
        _stop_llama_server(srv, log_path, dump_tail=False)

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
        n_m = len(benches["math500"])
        per_sample_ok = [0] * n_samples
        for idx, row in enumerate(benches["math500"]):
            gold_raw = str(row["answer"])
            gold_box = extract_math_boxed(f"\\boxed{{{gold_raw}}}")
            preds_k: List[str] = []
            for sid in range(n_samples):
                rec = completed[("math", idx, sid)]
                pred = extract_math_boxed(rec["content"]) or extract_math_boxed(rec["reasoning_content"])
                ok_l = bool(pred == gold_box)
                ok_v2 = ok_l or math_answers_equiv_v2(pred, gold_raw)
                if sid == 0:
                    math_flags.append(ok_l)
                    math_v2_flags.append(ok_v2)
                if ok_v2:
                    per_sample_ok[sid] += 1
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
            for sid in range(n_samples):
                rec = completed[("mmlu", idx, sid)]
                c, r = rec["content"], rec["reasoning_content"]
                p_leg = _extract_mc_letter(c) or _extract_mc_letter(r)
                p_v2 = _extract_mc_letter_v2(c) or _extract_mc_letter_v2(r)
                ok_leg = bool(p_leg == gold)
                ok_v2 = bool(p_v2 == gold)
                if sid == 0:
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
                    per_sample_mm[sid] += 1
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
            for sid in range(n_samples)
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
    p9.add_argument("--n-samples", type=int, default=1)
    p9.add_argument("--temperature", type=float, default=0.0)
    p9.add_argument("--top-p", type=float, default=1.0)
    p9.add_argument("--top-k", type=int, default=1)
    p9.add_argument("--seed-base", type=int, default=42)
    p9.add_argument("--reasoning-effort", default="low")
    p9.add_argument("--port", type=int, default=18980)
    p9.set_defaults(func=cmd_pooled_eval_v2)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
