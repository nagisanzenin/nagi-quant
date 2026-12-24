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
import json
import math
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
    _grade_humaneval_one,
    _load_eval_benchmarks,
    _mopkl_loss_and_metrics,
    _norm_text,
    _start_llama_server,
    _stop_llama_server,
    _tokenize_server,
    _verify_pytorch_vs_llamacpp,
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
    if p_toks:
        found.add(int(p_toks[0]))
        found.add(int(p_toks[-1]))
    if sample_gen_toks:
        found.add(int(sample_gen_toks[-1]))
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
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute M-OPKL with optional extra weight on special control tokens (`<thought>`, `</thought>`, `<|im_end|>`)."""
    lsm = F.log_softmax(student_logits.float(), dim=-1)  # (B, T, V)
    top_lp = torch.gather(lsm, dim=-1, index=top_idx)  # (B, T, K)
    tp = top_prob.float()
    tl = tail_prob.float().clamp_min(1e-7)
    s_top_sum = torch.exp(top_lp).sum(dim=-1).clamp(0.0, 1.0 - 1e-7)
    s_tail_lp = torch.log((1.0 - s_top_sum).clamp_min(1e-7))

    kl_tok = (tp * (torch.log(tp.clamp_min(1e-7)) - top_lp)).sum(dim=-1) + tl * (torch.log(tl) - s_tail_lp)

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
        loss_kl = (kl_tok * w).sum() / w.sum().clamp_min(1.0)
        loss_m = (margin_tok * w).sum() / w.sum().clamp_min(1.0)
        ctrl_kl = (kl_tok * cm).sum() / cm.sum().clamp_min(1.0)
    else:
        loss_kl = kl_tok.mean()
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
    compact_math = {k: {mk: mv for mk, mv in v.items() if mk not in ("flags", "tokens_per_item")} for k, v in math_res.items()}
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

    model = MuseGlimmerGGUFModel(
        src_gguf, device=device, trainable=True, train_lmhead_subscales=True, bottleneck_mode=True, train_lattice_codes=False
    )
    model.gradient_checkpointing = True

    init_val = _eval_4domain(model, val_t, val_slices, ctrl_ids, device=device, bs=4, lambda_margin=lambda_margin, margin_cap=margin_cap)
    print(f"[jinja-postrco] INIT ({src_gguf.name}) val64={init_val}", flush=True)

    scale_params: List[nn.Parameter] = []
    norm_params: List[nn.Parameter] = list(model.gguf_norm_map.values())
    iq_sub_mods: List[Tuple[str, nn.Module]] = []
    for nm, mod in model.gguf_linear_map.items():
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
                ctrl_mask=cm, ctrl_weight=ctrl_weight, lambda_margin=lambda_margin, margin_cap=margin_cap,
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
                ctrl_mask=cm, ctrl_weight=ctrl_weight, lambda_margin=lambda_margin, margin_cap=margin_cap,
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

    par = 32
    port = 18960
    srv, log_path = _start_llama_server(gguf_path, port=port, ctx_size=2048, parallel=par, reasoning_effort=args.reasoning_effort)
    res: Dict[str, Any] = {
        "shard": shard,
        "gguf": gguf_path.name,
        "bytes": gguf_path.stat().st_size,
        "gib": round(gguf_path.stat().st_size / (1024**3), 4),
    }
    all_texts: List[str] = []
    all_nt: List[int] = []
    try:
        if shard in ("math_a", "math_b", "math500"):
            rows = (
                benches["math500"][:250] if shard == "math_a"
                else (benches["math500"][250:500] if shard == "math_b" else benches["math500"])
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
    p2.add_argument("--sweep-seqs", type=int, default=16)
    p2.set_defaults(func=cmd_jinja_postrco)

    p3 = sub.add_parser("eval-shard")
    p3.add_argument("--out", required=True)
    p3.add_argument("--cache", default="/results/cache")
    p3.add_argument("--gguf", required=True)
    p3.add_argument("--shard", required=True, choices=["math_a", "math_b", "math500", "he_json", "he_mmlu_json", "mmlu"])
    p3.add_argument("--reasoning-effort", default="low")
    p3.set_defaults(func=cmd_eval_shard)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
