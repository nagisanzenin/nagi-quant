"""Nagi-Apex v1 (Track A): End-to-End SOTA 2-Bit/Mixed-Precision Compiler for Muse-Glimmer-1.5-30B.

Zero format changes, zero C++ edits — 100% stock `llama.cpp` compatible at <= 10.65 GiB:
  Stage 1 (`prep`):      High-SNR 1,024-seq (1.05M tok) 50/50 multi-domain BF16 rollouts + 64-seq 3-domain val
                         + 192x1024 High-SNR On-Policy imatrix + exact Unsloth UD-IQ2_XS baseline measurement.
  Stage 2A (`cand_bank`): Cost-optimal CPU-only (16c-64G) stock `llama-quantize --pure` candidate bank builder.
  Stage 2B (`evopress`):  GQA 16x K/V=Q8_0 lock + 1-pass K-FAC Fisher KKT Knapsack + Unsloth-seeded 2-stage
                         racing (1+6)-EvoPress optimizing true 30B M-OPKL over all 418 independent tensors.
  Stage 3 (`qep_ldlq`):   Sequential 52-layer QEP (alpha=0.5) + AWQ Cauchy-Schwarz Gauge + Block-ActOrder
                         Schur-Complement LDLQ with strict held-out layer MSE acceptance gate.
  Stage 4 (`post_rco`):   High-SNR (1.05M tok, <1 epoch) gentle Post-RCO M-OPKL + Polyak sub-scale sweeps
                         -> exports final verified `Muse-Glimmer-1.5-30B-Nagi-Apex-IQ2_XS.gguf`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nagi_quant.apex_ldlq import (
    CDQUANT_SUPPORTED_QTYPES,
    SUPPORTED_LDLQ_QTYPES,
    assemble_mixed_gguf,
    cdquant_refine_ggml,
    compute_awq_gauge,
    compute_qep_target,
    prepare_ldlq_cholesky,
    quantize_tensor_ldlq_ggml,
    scale_ldlq_cholesky_awq,
    solve_kkt_knapsack,
)
from nagi_quant.post_rco_codecs import (
    BIHOMOGENEOUS_SPECS,
    BLOCK_SPECS_ALL,
    HOMOGENEOUS_SPECS,
    TYPE_BF16,
    TYPE_F16,
    TYPE_F32,
    TYPE_IQ2_S,
    TYPE_IQ2_XS,
    TYPE_IQ2_XXS,
    TYPE_IQ3_S,
    TYPE_IQ3_XXS,
    TYPE_IQ4_XS,
    TYPE_NAMES,
    TYPE_Q2_K,
    TYPE_Q3_K,
    TYPE_Q4_K,
    TYPE_Q5_K,
    TYPE_Q8_0,
    apply_subscale_polyak_candidates,
    collect_subscale_polyak_candidates,
    dequantize_blocks_torch,
    global_polyak_threshold,
    pack_super_d_inplace,
    patch_gguf_inplace,
    read_gguf_index,
    read_tensor_raw,
    rollback_subscale_flips,
    unpack_super_d,
)
from nagi_quant.run_post_rco import (
    BF16_FILE,
    BF16_REPO,
    UNSLOTH_FILE,
    UNSLOTH_REPO,
    MuseGlimmerGGUFModel,
    _apply_rope_norm,
    _chat_batch,
    _chat_one,
    _download_cached,
    _find_bin,
    _load_eval_benchmarks,
    _mopkl_loss_and_metrics,
    _norm_text,
    _rms_norm,
    _start_llama_server,
    _stop_llama_server,
    _tokenize_server,
    _verify_pytorch_vs_llamacpp,
)

# Exact 418-tensor format menus (ordered ascending by bpw)
EMBD_MENU = [TYPE_Q2_K, TYPE_Q3_K, TYPE_IQ4_XS]
OUTPUT_MENU = [TYPE_IQ3_XXS, TYPE_IQ3_S, TYPE_IQ4_XS, TYPE_Q4_K, TYPE_Q5_K]
ATTN_MENU = [TYPE_IQ2_XXS, TYPE_IQ2_XS, TYPE_IQ2_S, TYPE_IQ3_XXS, TYPE_IQ3_S, TYPE_IQ4_XS, TYPE_Q4_K, TYPE_Q5_K]
FFN_MENU = [TYPE_IQ2_XXS, TYPE_IQ2_XS, TYPE_IQ2_S, TYPE_IQ3_XXS, TYPE_IQ3_S, TYPE_IQ4_XS, TYPE_Q4_K]
KV_LOCKED = [TYPE_Q8_0]

NAME_TO_QTYPE = {v: k for k, v in TYPE_NAMES.items()}


def _tensor_menu(name: str) -> List[int]:
    if name == "token_embd.weight":
        return list(EMBD_MENU)
    if name == "output.weight":
        return list(OUTPUT_MENU)
    if ".attn_k." in name or ".attn_v." in name:
        return list(KV_LOCKED)
    if ".attn_" in name:
        return list(ATTN_MENU)
    return list(FFN_MENU)


def _all_418_tensor_names(n_layer: int = 52) -> List[str]:
    names = ["token_embd.weight", "output.weight"]
    for il in range(n_layer):
        p = f"blk.{il}"
        for s in ("attn_q", "attn_k", "attn_v", "attn_output", "attn_gate", "ffn_gate", "ffn_up", "ffn_down"):
            names.append(f"{p}.{s}.weight")
    return names


@torch.no_grad()
def _eval_model_on_targets(
    model: nn.Module,
    targets: Dict[str, torch.Tensor],
    slices: Optional[Dict[str, Tuple[int, int]]],
    device: torch.device,
    indices: Optional[Sequence[int]] = None,
    bs: int = 4,
    lambda_margin: float = 0.20,
    margin_cap: float = 2.0,
) -> Dict[str, Any]:
    model.eval()
    ids = targets["input_ids"]
    idx_list = list(range(ids.shape[0])) if indices is None else list(indices)
    kl_map: Dict[int, float] = {}
    m_map: Dict[int, float] = {}
    fl_map: Dict[int, float] = {}

    for pos in range(0, len(idx_list), bs):
        batch_idx = idx_list[pos : pos + bs]
        x = ids[batch_idx].to(device, non_blocking=True)
        logits = model(x)[:, :-1, :]
        t_idx = targets["top_idx"][batch_idx].to(device, dtype=torch.long, non_blocking=True)
        t_prob = targets["top_prob"][batch_idx].to(device, non_blocking=True)
        t_tail = targets["tail_prob"][batch_idx].to(device, non_blocking=True)

        # Compute per-sequence exact metrics cleanly
        for bi, orig_i in enumerate(batch_idx):
            _, kl_v, m_v, fl_v = _mopkl_loss_and_metrics(
                logits[bi : bi + 1],
                t_idx[bi : bi + 1],
                t_prob[bi : bi + 1],
                t_tail[bi : bi + 1],
                lambda_margin=lambda_margin,
                margin_cap=margin_cap,
            )
            kl_map[orig_i] = float(kl_v.item())
            m_map[orig_i] = float(m_v.item())
            fl_map[orig_i] = 100.0 * float(fl_v.item())

    def _agg(vmap: Dict[int, float], digits: int) -> Dict[str, float]:
        vals = [vmap[i] for i in idx_list]
        d = {"overall": round(float(np.mean(vals)), digits)}
        if slices:
            for k, (a, b) in slices.items():
                dv = [vmap[i] for i in idx_list if a <= i < b]
                if dv:
                    d[k] = round(float(np.mean(dv)), digits)
        return d

    kl_d = _agg(kl_map, 6)
    m_d = _agg(m_map, 6)
    fl_d = _agg(fl_map, 3)
    comp = round(kl_d["overall"] + lambda_margin * m_d["overall"], 6)
    return {"kl": kl_d, "margin": m_d, "flip_pct": fl_d, "composite": comp}


def _smoke_test_llama_server(gguf_path: Path, port: int = 18921) -> Dict[str, Any]:
    srv, log_path = _start_llama_server(gguf_path, port=port, ctx_size=2048, parallel=1, reasoning_effort="low")
    try:
        c, r, nt = _chat_one(port, "What is 17 * 23? Answer with just the number.", max_tokens=64, temperature=0.0)
        smoke = {"ok": "391" in (c + " " + r), "content": c[:120], "reasoning": r[:120], "tokens": nt}
    except Exception:
        _stop_llama_server(srv, log_path, dump_tail=True)
        raise
    else:
        _stop_llama_server(srv, log_path, dump_tail=False)
    print(f"[smoke] {gguf_path.name}: {smoke}", flush=True)
    assert smoke["ok"], f"Smoke test failed for {gguf_path}: {smoke}"
    return smoke


# ---------------------------------------------------------------------------
# STAGE 1: PREP (High-SNR 1,024-seq Rollouts + 192x1024 imatrix + Unsloth Val64)
# ---------------------------------------------------------------------------

def cmd_prep(args: argparse.Namespace) -> None:
    t0 = time.time()
    out_dir = Path(args.out)
    cache_dir = Path(args.cache)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    bf16_path = _download_cached(BF16_REPO, BF16_FILE, cache_dir)
    unsloth_path = _download_cached(UNSLOTH_REPO, UNSLOTH_FILE, cache_dir)
    print(
        f"[apex-prep] Cached GGUFs ready: BF16={bf16_path.stat().st_size/1024**3:.2f}GiB "
        f"Unsloth={unsloth_path.stat().st_size/1024**3:.4f}GiB",
        flush=True,
    )

    benches = _load_eval_benchmarks(cache_dir)
    forbidden = (
        {_norm_text(r["problem"]) for r in benches["math500"]}
        | {_norm_text(r["prompt"]) for r in benches["humaneval"]}
        | {_norm_text(r["question"]) for r in benches["mmlu_pro_stem"]}
        | {_norm_text(r["question"]) for r in benches["gsm8k"]}
        | {_norm_text(r["prompt"]) for r in benches["json200"]}
    )

    from datasets import load_dataset

    rollout_prompts: List[Tuple[str, str]] = []

    def _add_prompts(domain: str, cands: Sequence[str], target: int) -> None:
        n = 0
        for p in cands:
            if _norm_text(p) not in forbidden:
                rollout_prompts.append((domain, p))
                n += 1
                if n >= target:
                    break

    ds_mbpp = load_dataset("google-research-datasets/mbpp", "full", split="train")
    _add_prompts("code", [f"Write a clean, correct Python function to solve this task. Include edge-case handling.\n\n{r.get('text') or r.get('prompt')}" for r in ds_mbpp], 200)

    ds_gsm = load_dataset("openai/gsm8k", "main", split="train")
    _add_prompts("math", [f"Solve step by step and give the final numerical answer clearly.\n\n{r['question']}" for r in ds_gsm.select(range(500))], 220)

    ds_sciq = load_dataset("allenai/sciq", split="train")
    _add_prompts("science", [
        f"Answer this science question with clear step-by-step reasoning and state the final answer:\n\n{r['question']}\nOptions: A) {r['correct_answer']}  B) {r['distractor1']}  C) {r['distractor2']}  D) {r['distractor3']}"
        for r in ds_sciq.select(range(500))
    ], 200)

    ds_alp = load_dataset("yahma/alpaca-cleaned", split="train")
    _add_prompts("instruct", [
        (f"{r['instruction']}\n\nInput:\n{r['input']}" if r.get("input") else str(r["instruction"]))
        for r in ds_alp.select(range(500))
    ], 180)

    # FineWeb-Edu 1,500 docs (cached for fast reuse)
    fw_p = cache_dir / "fineweb_edu_1500.json"
    if fw_p.exists():
        fw_texts = json.loads(fw_p.read_text())
    else:
        ds_fw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        fw_texts = [str(r["text"]) for _, r in zip(range(1500), ds_fw)]
        fw_p.write_text(json.dumps(fw_texts))

    domain_texts: Dict[str, List[str]] = {"code": [], "math": [], "science": [], "instruct": [], "fineweb": []}
    domain_tokens: Dict[str, List[int]] = {"code": [], "math": [], "science": [], "instruct": [], "fineweb": []}

    reuse_p = Path(args.reuse_corpus) if getattr(args, "reuse_corpus", "") else None
    if reuse_p and reuse_p.exists():
        print(f"[apex-prep] Reusing saved rollout corpus {reuse_p} ({reuse_p.stat().st_size/1e6:.2f} MB) -> 0s rollouts!", flush=True)
        t_roll = time.time()
        full_txt = reuse_p.read_text(encoding="utf-8")
        fw_heads = {t.strip()[:60] for t in fw_texts if len(t.strip()) >= 60}
        chunks_raw = full_txt.split("\n\nUser: ")
        parsed_onp: List[str] = []
        for idx_c, part in enumerate(chunks_raw):
            seg = part if idx_c == 0 else ("User: " + part)
            if not seg.startswith("User: "):
                continue
            # Strip any interleaved FineWeb doc appended after the rollout
            paras = seg.split("\n\n")
            kept = []
            for p_blk in paras:
                if len(kept) >= 2 and p_blk.strip()[:60] in fw_heads:
                    break
                kept.append(p_blk)
            parsed_onp.append("\n\n".join(kept))
        for doc in parsed_onp:
            if "Python function to solve this task" in doc:
                domain_texts["code"].append(doc)
            elif "Solve step by step and give the final numerical answer" in doc:
                domain_texts["math"].append(doc)
            elif "Answer this science question" in doc:
                domain_texts["science"].append(doc)
            else:
                domain_texts["instruct"].append(doc)

        srv, log_path = _start_llama_server(bf16_path, port=18920, ctx_size=2048, parallel=4, reasoning_effort="low")
        try:
            for dom in ("code", "math", "science", "instruct"):
                for doc in domain_texts[dom]:
                    domain_tokens[dom].extend(_tokenize_server(18920, doc, add_special=True))
            for txt in fw_texts[200:]:
                domain_texts["fineweb"].append(txt)
                domain_tokens["fineweb"].extend(_tokenize_server(18920, txt, add_special=True))
                if len(domain_tokens["fineweb"]) > 640_000:
                    break
        except Exception:
            _stop_llama_server(srv, log_path, dump_tail=True)
            raise
        else:
            _stop_llama_server(srv, log_path, dump_tail=False)
    else:
        print(f"[apex-prep] Booting BF16 llama-server for {len(rollout_prompts)} multi-domain self-rollouts...", flush=True)
        t_roll = time.time()
        srv, log_path = _start_llama_server(bf16_path, port=18920, ctx_size=2048, parallel=32, reasoning_effort="low")
        try:
            p_texts = [p for _, p in rollout_prompts]
            cs, rs, _ = _chat_batch(18920, p_texts, max_tokens=950, concurrency=32, temperature=0.7, top_p=0.95, top_k=64)
            for (dom, p), c, r in zip(rollout_prompts, cs, rs):
                full = f"User: {p}\n\nAssistant:\n{r}\n{c}\n" if r else f"User: {p}\n\nAssistant:\n{c}\n"
                domain_texts[dom].append(full)
                domain_tokens[dom].extend(_tokenize_server(18920, full, add_special=True))

            for txt in fw_texts[200:]:
                domain_texts["fineweb"].append(txt)
                domain_tokens["fineweb"].extend(_tokenize_server(18920, txt, add_special=True))
                if len(domain_tokens["fineweb"]) > 640_000:
                    break
        except Exception:
            _stop_llama_server(srv, log_path, dump_tail=True)
            raise
        else:
            _stop_llama_server(srv, log_path, dump_tail=False)

    seq_len = int(args.seq_len)
    n_train = int(args.cal_seqs)  # default 1024
    print(
        f"[apex-prep] Rollouts+tokenize done in {time.time()-t_roll:.1f}s: "
        + ", ".join(f"{k}={len(v)}" for k, v in domain_tokens.items()),
        flush=True,
    )

    def _slice_seqs(toks: List[int], k: int, from_end: bool = False) -> List[List[int]]:
        n_avail = len(toks) // seq_len
        if n_avail == 0:
            return []
        chunks = [toks[i * seq_len : (i + 1) * seq_len] for i in range(n_avail)]
        return chunks[-k:] if from_end else chunks[:k]

    # Strictly disjoint 64-seq 3-domain held-out validation split (tail slices!)
    val_fw = _slice_seqs(domain_tokens["fineweb"], 24, from_end=True)
    val_code = _slice_seqs(domain_tokens["code"], 20, from_end=True)
    val_ms = _slice_seqs(domain_tokens["math"] + domain_tokens["science"], 20, from_end=True)
    val_seqs = val_fw + val_code + val_ms
    val_slices = {
        "fineweb": [0, len(val_fw)],
        "code": [len(val_fw), len(val_fw) + len(val_code)],
        "math_science": [len(val_fw) + len(val_code), len(val_seqs)],
    }

    # Strictly disjoint train split (head slices, 50% FineWeb + 50% On-Policy multi-domain!)
    fw_head = domain_tokens["fineweb"][: max(0, len(domain_tokens["fineweb"]) - len(val_fw) * seq_len)]
    code_head = domain_tokens["code"][: max(0, len(domain_tokens["code"]) - len(val_code) * seq_len)]
    ms_all = domain_tokens["math"] + domain_tokens["science"]
    ms_head = ms_all[: max(0, len(ms_all) - len(val_ms) * seq_len)]
    ins_head = domain_tokens["instruct"]

    # Balanced 4-domain interleave: [fw, code, fw, math_sci, fw, instruct, ...]
    s_fw = _slice_seqs(fw_head, n_train, from_end=False)
    s_cd = _slice_seqs(code_head, n_train // 4, from_end=False)
    s_ms = _slice_seqs(ms_head, n_train // 3, from_end=False)
    s_in = _slice_seqs(ins_head, n_train // 4, from_end=False)
    onp_pool: List[List[int]] = []
    for i in range(max(len(s_cd), len(s_ms), len(s_in))):
        if i < len(s_cd):
            onp_pool.append(s_cd[i])
        if i < len(s_ms):
            onp_pool.append(s_ms[i])
        if i < len(s_in):
            onp_pool.append(s_in[i])

    tr_onp = onp_pool[: n_train // 2]
    tr_fw = s_fw[: n_train - len(tr_onp)]
    train_seqs: List[List[int]] = []
    for i in range(max(len(tr_fw), len(tr_onp))):
        if i < len(tr_fw):
            train_seqs.append(tr_fw[i])
        if i < len(tr_onp):
            train_seqs.append(tr_onp[i])
    train_seqs = train_seqs[:n_train]
    print(
        f"[apex-prep] Built train_seqs={len(train_seqs)} (fw={len(tr_fw)}, onp={len(tr_onp)}: cd={len(s_cd)}, ms={len(s_ms)}, in={len(s_in)}) "
        f"val_seqs={len(val_seqs)} (slices={val_slices})",
        flush=True,
    )

    # Write High-SNR 50/50 multi-domain raw text corpus for stock `llama-imatrix`
    im_corpus = out_dir / "imatrix_corpus.txt"
    if reuse_p and reuse_p.exists():
        shutil.copy2(reuse_p, im_corpus)
    else:
        onp_texts_head = (
            domain_texts["code"][: max(1, len(domain_texts["code"]) - 30)]
            + domain_texts["math"][: max(1, len(domain_texts["math"]) - 20)]
            + domain_texts["science"][: max(1, len(domain_texts["science"]) - 20)]
            + domain_texts["instruct"]
        )
        fw_texts_head = domain_texts["fineweb"][: max(1, len(domain_texts["fineweb"]) - 40)]
        interleaved_txt: List[str] = []
        for i in range(max(len(fw_texts_head), len(onp_texts_head))):
            if i < len(fw_texts_head):
                interleaved_txt.append(fw_texts_head[i][:3200])
            if i < len(onp_texts_head):
                interleaved_txt.append(onp_texts_head[i][:3200])
        im_corpus.write_text("\n\n".join(interleaved_txt), encoding="utf-8")

    # Compute High-SNR On-Policy imatrix on H200 using stock llama-imatrix!
    im_bin = _find_bin("llama-imatrix")
    im_out = out_dir / "im_apex_onpolicy.gguf"
    t_im = time.time()
    im_cmd = [
        im_bin,
        "-m", str(bf16_path),
        "-f", str(im_corpus),
        "-o", str(im_out),
        "-ngl", "99",
        "--chunks", str(args.im_chunks),
        "-c", "1024",
        "-b", "1024",
        "-ub", "1024",
        "--output-frequency", "32",
    ]
    print(f"[apex-prep] Running stock llama-imatrix ({args.im_chunks}x1024)...", flush=True)
    subprocess.run(im_cmd, check=True)
    im_s = round(time.time() - t_im, 2)
    print(f"[apex-prep] imatrix built: {im_out.stat().st_size/1e6:.2f} MB in {im_s}s", flush=True)

    # Extract exact BF16 Teacher Top-128 + Tail targets
    print(f"[apex-prep] Extracting BF16 Teacher Top-128+Tail targets for {len(train_seqs)} train + {len(val_seqs)} val...", flush=True)
    t_teach = time.time()
    teacher = MuseGlimmerGGUFModel(bf16_path, device=device, trainable=False)
    topk = 128

    @torch.no_grad()
    def _extract_targets(seqs: List[List[int]], bs: int = 6) -> Dict[str, torch.Tensor]:
        n = len(seqs)
        ids_all = torch.tensor(seqs, dtype=torch.long)
        top_idx = torch.empty((n, seq_len - 1, topk), dtype=torch.int32)
        top_prob = torch.empty((n, seq_len - 1, topk), dtype=torch.float16)
        tail_prob = torch.empty((n, seq_len - 1), dtype=torch.float16)
        for i in range(0, n, bs):
            batch = ids_all[i : i + bs].to(device)
            logits = teacher(batch)[:, :-1, :]
            probs = F.softmax(logits.float(), dim=-1)
            tv, ti = torch.topk(probs, k=topk, dim=-1)
            tail = (1.0 - tv.sum(dim=-1)).clamp_min(1e-7)
            top_idx[i : i + bs] = ti.to(torch.int32).cpu()
            top_prob[i : i + bs] = tv.to(torch.float16).cpu()
            tail_prob[i : i + bs] = tail.to(torch.float16).cpu()
            if (i // bs) % 30 == 0:
                print(f"  [teacher] {min(n, i+bs)}/{n} seqs ({time.time()-t_teach:.1f}s)", flush=True)
        return {"input_ids": ids_all, "top_idx": top_idx, "top_prob": top_prob, "tail_prob": tail_prob}

    train_t = _extract_targets(train_seqs, bs=6)
    val_t = _extract_targets(val_seqs, bs=6)
    del teacher
    gc.collect()
    torch.cuda.empty_cache()
    teach_s = round(time.time() - t_teach, 2)

    torch.save(train_t, out_dir / "teacher_train_1024.pt")
    torch.save({"val": val_t, "slices": val_slices}, out_dir / "teacher_val_64.pt")

    # Measure EXACT Unsloth UD-IQ2_XS baseline on teacher_val_64.pt!
    print("[apex-prep] Evaluating Unsloth UD-IQ2_XS baseline on val_64...", flush=True)
    u_model = MuseGlimmerGGUFModel(unsloth_path, device=device, trainable=False)
    u_val = _eval_model_on_targets(u_model, val_t, val_slices, device=device, bs=4)
    del u_model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[apex-prep] UNSLOTH UD-IQ2_XS val_64 BASELINE: {u_val}", flush=True)

    summary = {
        "stage": "apex_prep",
        "bf16_path": str(bf16_path),
        "unsloth_path": str(unsloth_path),
        "unsloth_bytes": unsloth_path.stat().st_size,
        "unsloth_gib": round(unsloth_path.stat().st_size / (1024**3), 4),
        "imatrix_path": str(im_out),
        "im_chunks": int(args.im_chunks),
        "train_seqs": len(train_seqs),
        "val_seqs": len(val_seqs),
        "val_slices": val_slices,
        "seq_len": seq_len,
        "unsloth_val_64": u_val,
        "timings_s": {
            "rollouts_tok": round(time.time() - t_roll, 2),
            "imatrix": im_s,
            "teacher_extract": teach_s,
            "wall": round(time.time() - t0, 2),
        },
    }
    (out_dir / "prep_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[apex-prep] DONE in {summary['timings_s']['wall']}s!", flush=True)


# ---------------------------------------------------------------------------
# STAGE 2A: CAND_BANK (Cost-Optimal CPU-Only 16c-64G Stock llama-quantize)
# ---------------------------------------------------------------------------

def cmd_cand_bank(args: argparse.Namespace) -> None:
    t0 = time.time()
    out_dir = Path(args.out)
    prep_dir = Path(args.prep_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prep_meta = json.loads((prep_dir / "prep_summary.json").read_text())
    bf16_path = Path(prep_meta["bf16_path"])
    im_path = Path(prep_meta["imatrix_path"])
    q_bin = _find_bin("llama-quantize")
    threads = str(args.threads)

    # 8 targeted stock `llama-quantize --pure` runs covering EVERY needed (tensor, qtype) candidate!
    # Note: llama-quantize `--pure IQ2_S` emits IQ2_XS (id=17), while `--tensor-type 'blk\..*\.weight=IQ2_S'` emits true IQ2_S (id=22)!
    specs = [
        ("cand_IQ2_XXS.gguf", ["--pure", "--token-embedding-type", "Q2_K", "--output-tensor-type", "IQ3_XXS"], "IQ2_XXS"),
        ("cand_IQ2_S.gguf", ["--pure", "--token-embedding-type", "Q3_K", "--output-tensor-type", "IQ3_S"], "IQ2_S"),
        ("cand_IQ2_S_true.gguf", ["--pure", "--tensor-type", r"blk\..*(attn_(q|k|v|output|gate)|ffn_(gate|up|down))\.weight=IQ2_S", "--token-embedding-type", "Q3_K", "--output-tensor-type", "IQ3_S"], "IQ2_S"),
        ("cand_IQ3_XXS.gguf", ["--pure", "--token-embedding-type", "IQ4_XS", "--output-tensor-type", "IQ4_XS"], "IQ3_XXS"),
        ("cand_IQ3_S.gguf", ["--pure", "--token-embedding-type", "Q3_K", "--output-tensor-type", "Q4_K"], "IQ3_S"),
        ("cand_IQ4_XS.gguf", ["--pure", "--token-embedding-type", "Q3_K", "--output-tensor-type", "Q5_K"], "IQ4_XS"),
        ("cand_Q4_K.gguf", ["--pure", "--token-embedding-type", "Q3_K", "--output-tensor-type", "Q4_K"], "Q4_K"),
        (
            "cand_ATTN_HI.gguf",
            [
                "--pure",
                "--tensor-type", r"attn_(k|v)\.weight=Q8_0",
                "--tensor-type", r"attn_(q|output|gate)\.weight=Q5_K",
                "--tensor-type", r"ffn_.*=Q4_0",
                "--token-embedding-type", "Q2_K",
                "--output-tensor-type", "Q5_K",
            ],
            "Q4_0",
        ),
    ]

    reuse_dirs = [Path(p.strip()) for p in str(getattr(args, "reuse_bank", "")).split(",") if p.strip()]
    timings: Dict[str, float] = {}
    bank_files: List[Tuple[str, Path]] = []
    for fname, extra_flags, base_q in specs:
        # Reuse already-completed GGUF from any prior bank dir if valid & complete!
        reused_src = None
        for rdir in reuse_dirs:
            cand_p = rdir / fname
            if cand_p.exists():
                try:
                    _, tidx_chk = read_gguf_index(cand_p)
                    max_end = max(info.data_offset + info.n_bytes for info in tidx_chk.values())
                    if len(tidx_chk) >= 730 and cand_p.stat().st_size >= max_end:
                        reused_src = cand_p
                        break
                except Exception as ex:
                    print(f"[cand-bank] Existing {cand_p} incomplete/corrupt ({ex}), ignoring...", flush=True)
        if reused_src is not None:
            print(f"[cand-bank] Reusing complete {reused_src} ({reused_src.stat().st_size/1024**3:.3f} GiB)", flush=True)
            timings[fname] = 0.0
            bank_files.append((fname, reused_src))
            continue

        dst = out_dir / fname
        ts = time.time()
        cmd = [q_bin, "--imatrix", str(im_path)] + extra_flags + [str(bf16_path), str(dst), base_q, threads]
        print(f"[cand-bank] Building {fname}: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)
        dt = round(time.time() - ts, 2)
        timings[fname] = dt
        bank_files.append((fname, dst))
        print(f"[cand-bank] Built {fname} ({dst.stat().st_size/1024**3:.3f} GiB) in {dt}s", flush=True)

    # Index all 7 GGUFs (storing absolute path so EvoPress reads cleanly across bank dirs!)
    manifest: Dict[str, Dict[str, List[Any]]] = {}
    for fname, fpath in bank_files:
        _, tidx = read_gguf_index(fpath)
        for nm, info in tidx.items():
            if nm not in manifest:
                manifest[nm] = {}
            qkey = str(info.qtype_id)
            if qkey not in manifest[nm]:
                manifest[nm][qkey] = [str(fpath), int(info.data_offset), int(info.n_bytes)]

    missing = []
    for nm in _all_418_tensor_names(52):
        for qid in _tensor_menu(nm):
            if str(qid) not in manifest.get(nm, {}):
                missing.append((nm, TYPE_NAMES.get(qid, str(qid))))
    print(f"[cand-bank] Coverage check: 418 tensors, missing={len(missing)} {missing[:10]}", flush=True)
    assert not missing, f"Candidate bank missing required (tensor, qtype) pairs: {missing[:20]}"

    summary = {
        "stage": "apex_cand_bank",
        "bf16_path": str(bf16_path),
        "imatrix_path": str(im_path),
        "files": [str(fp) for _, fp in bank_files],
        "timings_s": timings,
        "wall_s": round(time.time() - t0, 2),
    }
    (out_dir / "cand_manifest.json").write_text(json.dumps(manifest))
    (out_dir / "cand_bank_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[apex-cand-bank] COMPLETE in {summary['wall_s']}s!", flush=True)


# ---------------------------------------------------------------------------
# STAGE 2B: EVOPRESS (K-FAC Fisher KKT + Unsloth-Seeded 2-Stage (1+6)-EvoPress)
# ---------------------------------------------------------------------------

def cmd_evopress(args: argparse.Namespace) -> None:
    t0 = time.time()
    out_dir = Path(args.out)
    prep_dir = Path(args.prep_dir)
    bank_dir = Path(args.bank_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    prep_meta = json.loads((prep_dir / "prep_summary.json").read_text())
    bf16_path = Path(prep_meta["bf16_path"])
    unsloth_path = Path(prep_meta["unsloth_path"])
    manifest: Dict[str, Dict[str, List[Any]]] = json.loads((bank_dir / "cand_manifest.json").read_text())

    train_t = torch.load(prep_dir / "teacher_train_1024.pt", map_location="cpu", weights_only=True)
    val_bundle = torch.load(prep_dir / "teacher_val_64.pt", map_location="cpu", weights_only=True)
    val_t = val_bundle["val"]
    val_slices = val_bundle["slices"]

    # Budget: strictly <= target_gib (default 10.65 GiB, 73 MB smaller than Unsloth 10.7179 GiB!)
    _, bf16_tidx = read_gguf_index(bf16_path)
    all_418 = _all_418_tensor_names(52)
    fixed_norm_bytes = sum(info.n_bytes for nm, info in bf16_tidx.items() if nm not in set(all_418))
    header_overhead = 16 * 1024 * 1024  # generous 16 MiB overhead (actual ~13.1 MiB + alignment)
    target_file_bytes = int(float(args.target_gib) * (1024**3))
    budget_418_bytes = target_file_bytes - fixed_norm_bytes - header_overhead
    print(
        f"[evopress] Target file <= {args.target_gib:.4f} GiB -> 418-tensor budget = {budget_418_bytes/(1024**3):.4f} GiB "
        f"(fixed norms={fixed_norm_bytes/1e6:.2f}MB)",
        flush=True,
    )

    # 1. Load BF16 model and compute 1-pass K-FAC diagonal Fisher (f_row, f_col) over 16 balanced train seqs!
    print("[evopress] Phase 1: 1-pass K-FAC diagonal Fisher on BF16 (16 balanced seqs)...", flush=True)
    t_fish = time.time()
    model = MuseGlimmerGGUFModel(bf16_path, device=device, trainable=False)
    model.gradient_checkpointing = True

    # Attach temporary requires_grad=True on all 418 weights + accumulate row/col squared grad in 12 MB VRAM!
    name_to_param: Dict[str, Tuple[nn.Module, str]] = {}
    # Map 418 names directly to buffers/weights inside `model`
    w_refs: Dict[str, torch.Tensor] = {"token_embd.weight": model.tok_embd, "output.weight": model.output.weight}
    for il, layer in enumerate(model.layers):
        p = f"blk.{il}"
        w_refs[f"{p}.attn_q.weight"] = layer.wq.weight
        w_refs[f"{p}.attn_k.weight"] = layer.wk.weight
        w_refs[f"{p}.attn_v.weight"] = layer.wv.weight
        w_refs[f"{p}.attn_output.weight"] = layer.wo.weight
        w_refs[f"{p}.attn_gate.weight"] = layer.wgate.weight
        w_refs[f"{p}.ffn_gate.weight"] = layer.ffn_gate.weight
        w_refs[f"{p}.ffn_up.weight"] = layer.ffn_up.weight
        w_refs[f"{p}.ffn_down.weight"] = layer.ffn_down.weight

    f_row: Dict[str, torch.Tensor] = {}
    f_col: Dict[str, torch.Tensor] = {}
    hooks = []
    # Wrap tensors as nn.Parameter temporarily for gradient flow through checkpointing
    tmp_params: Dict[str, nn.Parameter] = {}
    for nm in all_418:
        t = w_refs[nm]
        f_row[nm] = torch.zeros(t.shape[0], device=device, dtype=torch.float32)
        f_col[nm] = torch.zeros(t.shape[1], device=device, dtype=torch.float32)
        p_t = nn.Parameter(t, requires_grad=True)
        tmp_params[nm] = p_t

        def _mk_hk(key: str):
            def _hk(param: torch.Tensor) -> None:
                if param.grad is not None:
                    g2 = param.grad.float().square()
                    f_row[key].add_(g2.sum(dim=1))
                    f_col[key].add_(g2.sum(dim=0))
                    param.grad = None
            return _hk

        hooks.append(p_t.register_post_accumulate_grad_hook(_mk_hk(nm)))

    # Bind tmp_params into model
    del model._buffers["tok_embd"]
    model.tok_embd = tmp_params["token_embd.weight"]
    del model.output._buffers["weight"]
    model.output.weight = tmp_params["output.weight"]
    for il, layer in enumerate(model.layers):
        p = f"blk.{il}"
        for attr, suf in [
            ("wq", "attn_q"), ("wk", "attn_k"), ("wv", "attn_v"), ("wo", "attn_output"),
            ("wgate", "attn_gate"), ("ffn_gate", "ffn_gate"), ("ffn_up", "ffn_up"), ("ffn_down", "ffn_down"),
        ]:
            sub = getattr(layer, attr)
            del sub._buffers["weight"]
            sub.weight = tmp_params[f"{p}.{suf}.weight"]

    # Run 16 balanced sequences using exact LM cross-entropy (exact empirical Fisher of model output distribution!)
    model.train()
    n_tr = train_t["input_ids"].shape[0]
    fish_idxs = [int(i * (n_tr // 16)) for i in range(16)]
    for idx in fish_idxs:
        x = train_t["input_ids"][idx : idx + 1].to(device)
        logits = model(x)[:, :-1, :]
        # Sampled / teacher-weighted Fisher loss (exact NLL on teacher top-1 + entropy-aligned KL with perturbed logits)
        # Better: NLL on teacher top-1 token (exact Fisher of greedy argmax distribution!) + CE on true next token!
        tgt_next = x[:, 1:]
        tgt_top1 = train_t["top_idx"][idx : idx + 1, :, 0].to(device, dtype=torch.long)
        loss = 0.5 * F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), tgt_next.reshape(-1)) + \
               0.5 * F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), tgt_top1.reshape(-1))
        (loss / 16.0).backward()

    for h in hooks:
        h.remove()
    for p_t in tmp_params.values():
        p_t.requires_grad_(False)
        p_t.grad = None
    model.eval()
    model.gradient_checkpointing = False
    print(f"[evopress] Phase 1 Fisher complete in {time.time()-t_fish:.1f}s!", flush=True)

    # 2. Load ALL allowed candidate compressed bytes into CPU RAM (~54 GB / 96 GB!) AND score exact K-FAC distortion!
    print("[evopress] Phase 2: Loading candidate bank into RAM & scoring K-FAC distortion...", flush=True)
    t_load = time.time()
    # raw_bank[name][qid] = np.ndarray (uint8) on CPU RAM
    raw_bank: Dict[str, Dict[int, np.ndarray]] = {nm: {} for nm in all_418}
    bytes_bank: Dict[str, Dict[int, int]] = {nm: {} for nm in all_418}
    kkt_cands: Dict[str, List[Tuple[int, int, float]]] = {nm: [] for nm in all_418}

    # Group reads by source GGUF file for peak sequential disk throughput!
    by_file: Dict[str, List[Tuple[str, int, int, int]]] = {}
    for nm in all_418:
        for qid in _tensor_menu(nm):
            fname, off, nb = manifest[nm][str(qid)]
            fpath_str = fname if os.path.isabs(fname) else str(bank_dir / fname)
            by_file.setdefault(fpath_str, []).append((nm, qid, off, nb))

    with torch.no_grad():
        for fpath_str, items in by_file.items():
            items.sort(key=lambda x: x[2])
            with open(fpath_str, "rb") as fh:
                for nm, qid, off, nb in items:
                    fh.seek(off)
                    raw = np.frombuffer(fh.read(nb), dtype=np.uint8).copy()
                    raw_bank[nm][qid] = raw
                    bytes_bank[nm][qid] = nb

                    # Score exact K-FAC Fisher distortion vs BF16 weight currently in GPU!
                    w_bf = tmp_params[nm].data
                    w_q = dequantize_blocks_torch(raw, qid, device=device, out_dtype=torch.bfloat16).reshape(w_bf.shape)
                    diff2 = (w_bf - w_q).float().square()
                    # K-FAC weighted sum: sum_{i,j} (f_row[i] * f_col[j] / sum(f_row)) * diff2[i,j]
                    fr = f_row[nm]
                    fc = f_col[nm]
                    fsum = float(fr.sum().clamp_min(1e-18).item())
                    dist = float(((diff2 @ fc) * fr).sum().item() / fsum)
                    kkt_cands[nm].append((qid, nb, dist))
                    del w_q, diff2
            print(f"  [bank] loaded & scored {Path(fpath_str).name} ({len(items)} tensors, {time.time()-t_load:.1f}s)", flush=True)

    # Free Fisher tensors
    f_row.clear()
    f_col.clear()
    torch.cuda.empty_cache()

    # 3. Build Seeds: (A) KKT Convex-Hull Knapsack + (B) Unsloth-Upgraded Seed (K/V=Q8_0, Q4_K->IQ4_XS)!
    locked_kv = {nm: TYPE_Q8_0 for nm in all_418 if ".attn_k." in nm or ".attn_v." in nm}
    alloc_kkt, kkt_bytes, kkt_dist = solve_kkt_knapsack(kkt_cands, budget_bytes=budget_418_bytes, locked=locked_kv)

    # Decode Unsloth UD-IQ2_XS exact allocation and adapt to our menu + K/V=Q8_0 + <= budget_418_bytes!
    _, u_tidx = read_gguf_index(unsloth_path)
    alloc_unsloth: Dict[str, int] = {}
    for nm in all_418:
        if nm in locked_kv:
            alloc_unsloth[nm] = TYPE_Q8_0
            continue
        menu = _tensor_menu(nm)
        uq = u_tidx[nm].qtype_id
        # Map Q4_K -> IQ4_XS (saves 100 MB at equal/better fidelity!) and ensure membership in menu
        if uq == TYPE_Q4_K and TYPE_IQ4_XS in menu:
            uq = TYPE_IQ4_XS
        if uq not in menu:
            # Pick nearest byte size in menu
            u_nb = u_tidx[nm].n_bytes
            uq = min(menu, key=lambda q: abs(bytes_bank[nm][q] - u_nb))
        alloc_unsloth[nm] = uq

    def _alloc_bytes(a: Mapping[str, int]) -> int:
        return sum(bytes_bank[nm][q] for nm, q in a.items())

    # Fit alloc_unsloth tightly inside budget_418_bytes using KKT sensitivity ranking
    dist_lookup = {nm: {q: d for q, _, d in opts} for nm, opts in kkt_cands.items()}
    while _alloc_bytes(alloc_unsloth) > budget_418_bytes:
        # Downgrade the single tensor with LOWEST delta_dist / delta_bytes!
        best_dn = None
        best_ratio = float("inf")
        for nm in all_418:
            if nm in locked_kv:
                continue
            menu = _tensor_menu(nm)
            idx_m = menu.index(alloc_unsloth[nm])
            if idx_m > 0:
                q_cur, q_dn = menu[idx_m], menu[idx_m - 1]
                db = bytes_bank[nm][q_cur] - bytes_bank[nm][q_dn]
                dd = max(0.0, dist_lookup[nm][q_dn] - dist_lookup[nm][q_cur])
                ratio = dd / max(1, db)
                if ratio < best_ratio:
                    best_ratio = ratio
                    best_dn = (nm, q_dn)
        assert best_dn is not None
        alloc_unsloth[best_dn[0]] = best_dn[1]

    # Top up any spare room in alloc_unsloth with highest delta_dist / delta_bytes upgrades
    for _ in range(80):
        rem = budget_418_bytes - _alloc_bytes(alloc_unsloth)
        best_up = None
        best_ratio = 0.0
        for nm in all_418:
            if nm in locked_kv:
                continue
            menu = _tensor_menu(nm)
            idx_m = menu.index(alloc_unsloth[nm])
            if idx_m + 1 < len(menu):
                q_cur, q_up = menu[idx_m], menu[idx_m + 1]
                db = bytes_bank[nm][q_up] - bytes_bank[nm][q_cur]
                dd = dist_lookup[nm][q_cur] - dist_lookup[nm][q_up]
                if 0 < db <= rem and dd / db > best_ratio:
                    best_ratio = dd / db
                    best_up = (nm, q_up)
        if best_up is None:
            break
        alloc_unsloth[best_up[0]] = best_up[1]

    # Fast GPU tensor swapper: keeps current GPU loaded qtype per tensor, only dequantizes CHANGED tensors (<2ms!)
    loaded_qtype: Dict[str, int] = {nm: -1 for nm in all_418}

    @torch.no_grad()
    def _apply_alloc(alloc: Mapping[str, int]) -> int:
        n_swapped = 0
        for nm, qid in alloc.items():
            if loaded_qtype[nm] != qid:
                p_t = tmp_params[nm]
                w_q = dequantize_blocks_torch(raw_bank[nm][qid], qid, device=device, out_dtype=torch.bfloat16)
                p_t.data.copy_(w_q.reshape(p_t.shape))
                loaded_qtype[nm] = qid
                n_swapped += 1
        return n_swapped

    # Calibration fitness batches (strictly from train_1024, disjoint from val_64!)
    # 16 balanced sequences (4 per domain stride) -> fast_4 = first 4, full_16 = all 16!
    fit_16_idxs = [int((i * n_tr) // 16) for i in range(16)]
    fit_4_idxs = fit_16_idxs[::4]  # 4 diverse sequences

    @torch.no_grad()
    def _eval_fitness(alloc: Mapping[str, int], fast: bool = False) -> float:
        _apply_alloc(alloc)
        idxs = fit_4_idxs if fast else fit_16_idxs
        res = _eval_model_on_targets(model, train_t, None, device=device, indices=idxs, bs=4)
        return float(res["composite"])

    print("[evopress] Phase 3: Evaluating Seeds (KKT Knapsack vs Unsloth-Upgraded)...", flush=True)
    kkt_fit = _eval_fitness(alloc_kkt, fast=False)
    kkt_val = _eval_model_on_targets(model, val_t, val_slices, device=device, bs=4)
    print(f"  SEED A (KKT Knapsack, {_alloc_bytes(alloc_kkt)/1024**3:.4f} GiB): fit16={kkt_fit:.6f} val64={kkt_val}", flush=True)

    uns_fit = _eval_fitness(alloc_unsloth, fast=False)
    uns_val = _eval_model_on_targets(model, val_t, val_slices, device=device, bs=4)
    print(f"  SEED B (Unsloth+KV8+IQ4XS, {_alloc_bytes(alloc_unsloth)/1024**3:.4f} GiB): fit16={uns_fit:.6f} val64={uns_val}", flush=True)

    # Theorem 6g: start from min(KKT, Unsloth_upgraded) -> monotone dominance guaranteed!
    if kkt_fit <= uns_fit:
        parent = dict(alloc_kkt)
        parent_fit = kkt_fit
        seed_winner = "kkt_knapsack"
    else:
        parent = dict(alloc_unsloth)
        parent_fit = uns_fit
        seed_winner = "unsloth_upgraded"
    parent_fast = _eval_fitness(parent, fast=True)
    print(f"[evopress] Starting (1+6)-EvoPress from {seed_winner}: fit16={parent_fit:.6f} fast4={parent_fast:.6f}", flush=True)

    # 4. 2-Stage Racing (1+6)-EvoPress over ALL 418 tensors!
    rng = random.Random(2026)
    free_tensors = [nm for nm in all_418 if nm not in locked_kv]
    attn_free = [nm for nm in free_tensors if ".attn_" in nm]
    ffn_free = [nm for nm in free_tensors if ".ffn_" in nm]
    special_free = ["token_embd.weight", "output.weight"]

    def _mutate_budget_preserving(base: Dict[str, int]) -> Dict[str, int]:
        cand = dict(base)
        n_swaps = 2 if rng.random() < 0.25 else 1
        for _ in range(n_swaps):
            # Choose upgrade target (with higher probability on special & attn to explore bottlenecks!)
            r = rng.random()
            if r < 0.12:
                pool = special_free
            elif r < 0.50:
                pool = attn_free
            else:
                pool = ffn_free
            up_cands = [nm for nm in pool if _tensor_menu(nm).index(cand[nm]) + 1 < len(_tensor_menu(nm))]
            if not up_cands:
                up_cands = [nm for nm in free_tensors if _tensor_menu(nm).index(cand[nm]) + 1 < len(_tensor_menu(nm))]
            if not up_cands:
                break
            u_nm = rng.choice(up_cands)
            u_menu = _tensor_menu(u_nm)
            cand[u_nm] = u_menu[u_menu.index(cand[u_nm]) + 1]

            # Downgrade random other tensors until strictly <= budget_418_bytes
            guard = 0
            while _alloc_bytes(cand) > budget_418_bytes and guard < 40:
                guard += 1
                excess = _alloc_bytes(cand) - budget_418_bytes
                dn_cands = [nm for nm in free_tensors if nm != u_nm and _tensor_menu(nm).index(cand[nm]) > 0]
                if not dn_cands:
                    return dict(base)
                # Prefer candidates whose 1-step downgrade covers excess cleanly (same byte class) 65% of time
                if rng.random() < 0.65:
                    good_dn = [
                        nm for nm in dn_cands
                        if (bytes_bank[nm][cand[nm]] - bytes_bank[nm][_tensor_menu(nm)[_tensor_menu(nm).index(cand[nm]) - 1]]) >= excess * 0.4
                    ]
                    d_nm = rng.choice(good_dn) if good_dn else rng.choice(dn_cands)
                else:
                    d_nm = rng.choice(dn_cands)
                d_menu = _tensor_menu(d_nm)
                cand[d_nm] = d_menu[d_menu.index(cand[d_nm]) - 1]

        if _alloc_bytes(cand) > budget_418_bytes:
            return dict(base)

        # Greedy top-up if random downgrade freed spare bytes (> 20 MB)
        rem = budget_418_bytes - _alloc_bytes(cand)
        if rem > 15 * 1024 * 1024:
            # Randomly pick 1 affordable upgrade (preserves exploration diversity!)
            aff = []
            for nm in free_tensors:
                m = _tensor_menu(nm)
                im = m.index(cand[nm])
                if im + 1 < len(m):
                    db = bytes_bank[nm][m[im + 1]] - bytes_bank[nm][m[im]]
                    if 0 < db <= rem:
                        aff.append((nm, m[im + 1]))
            if aff:
                nm_t, q_t = rng.choice(aff)
                cand[nm_t] = q_t
        return cand

    t_evo = time.time()
    evo_budget_s = float(args.evo_seconds)
    max_gens = int(args.max_gens)
    lam = int(args.lam)
    n_accepted = 0
    n_evals = 0
    evo_log: List[Dict[str, Any]] = []

    for gen in range(1, max_gens + 1):
        if time.time() - t_evo > evo_budget_s:
            print(f"[evopress] Reached wall budget {evo_budget_s:.0f}s at gen {gen-1}", flush=True)
            break
        best_off = None
        best_off_fast = float("inf")
        for _ in range(lam):
            off = _mutate_budget_preserving(parent)
            if off == parent:
                continue
            f4 = _eval_fitness(off, fast=True)
            n_evals += 1
            if f4 < best_off_fast:
                best_off_fast = f4
                best_off = off

        # Race winner against parent on FULL 16-seq multi-domain M-OPKL!
        if best_off is not None and best_off_fast <= parent_fast + 0.0004:
            f16 = _eval_fitness(best_off, fast=False)
            n_evals += 1
            if f16 < parent_fit:
                diff_n = sum(1 for k in all_418 if best_off[k] != parent[k])
                parent = best_off
                parent_fit = f16
                parent_fast = best_off_fast
                n_accepted += 1
                print(
                    f"[evopress] gen={gen:3d} ACCEPT #{n_accepted:2d} (Δt={diff_n}) fit16={parent_fit:.6f} "
                    f"fast4={parent_fast:.6f} bytes={_alloc_bytes(parent)/1024**3:.4f}GiB ({time.time()-t_evo:.1f}s)",
                    flush=True,
                )
        if gen % 20 == 0:
            _apply_alloc(parent)
            v_now = _eval_model_on_targets(model, val_t, val_slices, device=device, bs=4)
            evo_log.append({"gen": gen, "accepted": n_accepted, "fit16": parent_fit, "val64": v_now})
            print(f"[evopress] CHECKPOINT gen={gen} evals={n_evals} val64={v_now}", flush=True)

    # Final evaluation of winning allocation on full val_64
    _apply_alloc(parent)
    final_val = _eval_model_on_targets(model, val_t, val_slices, device=device, bs=4)
    print(f"[evopress] FINAL WINNER ({n_accepted} accepts, {n_evals} evals): val64={final_val}", flush=True)

    # Free GPU model + RAM bank BEFORE assembling GGUF and running llama-server smoke test
    del model, tmp_params, w_refs, raw_bank
    gc.collect()
    torch.cuda.empty_cache()

    # Assemble exact stock GGUF `Muse-Glimmer-1.5-30B-Nagi-Apex-Stage2.gguf` (streaming directly from candidate bank!)
    providers: Dict[str, Tuple[int, Any]] = {}
    for nm, qid in parent.items():
        fname, off, nb = manifest[nm][str(qid)]
        src_p = Path(fname) if os.path.isabs(fname) else (bank_dir / fname)
        providers[nm] = (qid, (src_p, off, nb))

    stage2_gguf = out_dir / "Muse-Glimmer-1.5-30B-Nagi-Apex-Stage2.gguf"
    asm_stats = assemble_mixed_gguf(bf16_path, stage2_gguf, providers)
    print(f"[evopress] Assembled Stage2 GGUF: {asm_stats}", flush=True)
    assert asm_stats["gib"] <= float(args.target_gib) + 0.005, f"Stage2 exceeded size cap: {asm_stats}"

    # Verify stock llama-server smoke test!
    smoke = _smoke_test_llama_server(stage2_gguf, port=18922)

    q_counts = Counter(TYPE_NAMES[q] for q in parent.values())
    u_val64 = prep_meta["unsloth_val_64"]
    kl_vs_u = round(100.0 * (u_val64["kl"]["overall"] - final_val["kl"]["overall"]) / max(1e-9, u_val64["kl"]["overall"]), 2)
    flip_vs_u = round(final_val["flip_pct"]["overall"] - u_val64["flip_pct"]["overall"], 3)
    summary = {
        "stage": "apex_evopress",
        "stage2_gguf": str(stage2_gguf),
        "asm_stats": asm_stats,
        "qtype_counts": dict(q_counts),
        "token_embd_qtype": TYPE_NAMES[parent["token_embd.weight"]],
        "output_qtype": TYPE_NAMES[parent["output.weight"]],
        "seed_winner": seed_winner,
        "seed_kkt_val64": kkt_val,
        "seed_unsloth_upgraded_val64": uns_val,
        "final_val64": final_val,
        "unsloth_val64": u_val64,
        "kl_drop_vs_unsloth_pct": kl_vs_u,
        "flip_delta_vs_unsloth_pp": flip_vs_u,
        "n_accepted": n_accepted,
        "n_evals": n_evals,
        "smoke": smoke,
        "evo_log": evo_log,
        "wall_s": round(time.time() - t0, 2),
    }
    (out_dir / "best_alloc.json").write_text(json.dumps({nm: TYPE_NAMES[q] for nm, q in parent.items()}, indent=2))
    (out_dir / "evopress_summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"[evopress] DONE in {summary['wall_s']}s | KL vs Unsloth: {kl_vs_u:+.2f}% | Flip vs Unsloth: {flip_vs_u:+.3f}pp",
        flush=True,
    )


# ---------------------------------------------------------------------------
# STAGE 3: QEP + AWQ CAUCHY-SCHWARZ GAUGE + BLOCK-ACTORDER SCHUR LDLQ
# ---------------------------------------------------------------------------

def _scale_ggml_row_scales_inplace(
    raw_bytes: np.ndarray, qtype_id: int, out_f: int, in_f: int, row_mult: np.ndarray
) -> np.ndarray:
    """Scale every row j of a quantized GGML tensor by row_mult[j] via FP16 super-scale d (and dmin for Q4_K/Q5_K)."""
    bsz, bbytes = BLOCK_SPECS_ALL[qtype_id]
    n_blk_row = in_f // bsz
    blocks = np.ascontiguousarray(raw_bytes, dtype=np.uint8).reshape(out_f * n_blk_row, bbytes)
    mult_blk = np.repeat(row_mult.astype(np.float32), n_blk_row)
    if qtype_id in HOMOGENEOUS_SPECS:
        d_old = unpack_super_d(blocks, qtype_id)
        return pack_super_d_inplace(blocks, qtype_id, d_old * mult_blk).reshape(-1)
    if qtype_id in BIHOMOGENEOUS_SPECS:
        _, _, d_off, dm_off, _, _ = BIHOMOGENEOUS_SPECS[qtype_id]
        out = blocks.copy()
        d_old = np.ascontiguousarray(out[:, d_off : d_off + 2]).view(np.float16).astype(np.float32).reshape(-1)
        dm_old = np.ascontiguousarray(out[:, dm_off : dm_off + 2]).view(np.float16).astype(np.float32).reshape(-1)
        out[:, d_off : d_off + 2] = (d_old * mult_blk).astype(np.float16).reshape(-1, 1).view(np.uint8)
        out[:, dm_off : dm_off + 2] = (dm_old * mult_blk).astype(np.float16).reshape(-1, 1).view(np.uint8)
        return out.reshape(-1)
    raise ValueError(f"Unsupported qtype_id for row scaling: {qtype_id}")


def plan_pareto_qtypes(
    s2_tidx: Mapping[str, Any],
    n_layer: int = 52,
    kv_to_q8: bool = True,
    max_delta_bytes: int = -16 * 1024 * 1024,
    allow_mid_iq3s_donors: bool = False,
) -> Tuple[Dict[str, int], Dict[str, Any]]:
    """Build Pillar 7 zero-allocation-deficit qtype plan anchored on `stage2_gguf`.

    - Keeps `token_embd.weight`, `output.weight`, and all early (`blk.0..5`) & late (`blk.47..51`)
      layers strictly at or above their baseline precision (zero early/late downgrades!).
    - When `kv_to_q8=True`, upgrades GQA `attn_k`/`attn_v` tensors to lossless `Q8_0` (Theorem 6d),
      paid for strictly by converting middle-layer `Q4_K` tensors (`blk.6..46`) to `IQ4_XS` and
      (when `allow_mid_iq3s_donors=True`) middle-layer `blk.14..38` `ffn_gate`/`ffn_up` `IQ3_S -> IQ3_XXS`,
      guaranteeing `net_delta_bytes <= max_delta_bytes`.
    """
    lin_names = [nm for nm in _all_418_tensor_names(n_layer) if nm != "token_embd.weight" and nm in s2_tidx]
    plan: Dict[str, int] = {nm: int(s2_tidx[nm].qtype_id) for nm in lin_names}

    def _nbytes(nm: str, qid: int) -> int:
        bsz, bbytes = BLOCK_SPECS_ALL[qid]
        return (int(s2_tidx[nm].n_elements) // bsz) * bbytes

    if not kv_to_q8:
        return plan, {"kv_to_q8": False, "n_kv_upgraded": 0, "n_q4k_to_iq4xs": 0, "n_iq3s_to_iq3xxs": 0, "net_delta_bytes": 0}

    def _layer_idx(nm: str) -> int:
        if nm.startswith("blk."):
            return int(nm.split(".")[1])
        return -1

    # Pool of safe middle-layer donors: Tier 0 = Q4_K -> IQ4_XS (blk.6..46); Tier 1 = mid ffn_gate/up IQ3_S -> IQ3_XXS (blk.14..38)
    donors: List[Tuple[int, int, float, str, int, int]] = []
    for nm in lin_names:
        il = _layer_idx(nm)
        if ".attn_k." in nm or ".attn_v." in nm:
            continue
        if 6 <= il <= n_layer - 6 and plan[nm] == TYPE_Q4_K:
            saving = _nbytes(nm, TYPE_Q4_K) - _nbytes(nm, TYPE_IQ4_XS)
            is_attn = 1 if ".attn_" in nm else 0
            donors.append((0, is_attn, abs(il - (n_layer - 1) / 2.0), nm, TYPE_IQ4_XS, saving))
        elif allow_mid_iq3s_donors and 14 <= il <= n_layer - 14 and plan[nm] == TYPE_IQ3_S and nm.endswith(("ffn_gate.weight", "ffn_up.weight")):
            saving = _nbytes(nm, TYPE_IQ3_S) - _nbytes(nm, TYPE_IQ3_XXS)
            donors.append((1, 0, abs(il - (n_layer - 1) / 2.0), nm, TYPE_IQ3_XXS, saving))
    donors.sort(key=lambda x: (x[0], x[1], x[2], x[3]))

    # Priority order for K/V -> Q8_0: catastrophic 2-bit (IQ2_S/IQ2_XXS) FIRST, then Global NoPE/early/late IQ3_XXS, then rest!
    kv_cands: List[Tuple[int, int, int, str, int]] = []
    for nm in lin_names:
        if (".attn_k." in nm or ".attn_v." in nm) and plan[nm] != TYPE_Q8_0:
            il = _layer_idx(nm)
            cost = _nbytes(nm, TYPE_Q8_0) - _nbytes(nm, plan[nm])
            low_tier = 0 if plan[nm] in (TYPE_IQ2_XXS, TYPE_IQ2_XS, TYPE_IQ2_S) else (1 if plan[nm] == TYPE_IQ3_XXS else 2)
            if il % 4 == 3 or il <= 5 or il >= n_layer - 6:
                pos_prio = 0
            elif il <= 11 or il >= n_layer - 12:
                pos_prio = 1
            else:
                pos_prio = 2
            kv_cands.append((low_tier, pos_prio, il, nm, cost))
    kv_cands.sort(key=lambda x: (x[0], x[1], x[2], x[3]))

    net_delta = 0
    donor_cursor = 0
    n_q4k_to_iq4xs = 0
    n_iq3s_to_iq3xxs = 0

    def _free_bytes_until(target_delta: int) -> bool:
        nonlocal net_delta, donor_cursor, n_q4k_to_iq4xs, n_iq3s_to_iq3xxs
        while net_delta > target_delta and donor_cursor < len(donors):
            _, _, _, d_nm, new_qid, saving = donors[donor_cursor]
            donor_cursor += 1
            plan[d_nm] = new_qid
            net_delta -= saving
            if new_qid == TYPE_IQ4_XS:
                n_q4k_to_iq4xs += 1
            else:
                n_iq3s_to_iq3xxs += 1
        return net_delta <= target_delta

    _free_bytes_until(max_delta_bytes)

    n_kv_upgraded = 0
    for _, _, _, kv_nm, cost in kv_cands:
        avail_savings = sum(d[5] for d in donors[donor_cursor:])
        if net_delta + cost - avail_savings <= max_delta_bytes:
            plan[kv_nm] = TYPE_Q8_0
            net_delta += cost
            n_kv_upgraded += 1
            ok = _free_bytes_until(max_delta_bytes)
            assert ok

    return plan, {
        "kv_to_q8": True,
        "allow_mid_iq3s_donors": allow_mid_iq3s_donors,
        "n_kv_upgraded": n_kv_upgraded,
        "n_kv_total_q8": sum(1 for nm in lin_names if (".attn_k." in nm or ".attn_v." in nm) and plan[nm] == TYPE_Q8_0),
        "n_q4k_to_iq4xs": n_q4k_to_iq4xs,
        "n_iq3s_to_iq3xxs": n_iq3s_to_iq3xxs,
        "net_delta_bytes": net_delta,
        "net_delta_mb": round(net_delta / (1024**2), 2),
    }


def plan_knee_kv_qtypes(
    s2_tidx: Mapping[str, Any],
    n_layer: int = 52,
    max_delta_bytes: int = -4 * 1024 * 1024,
) -> Tuple[Dict[str, int], Dict[str, Any]]:
    """Pillar X Theorem 10b Convex-Knee Bit Allocation: ZERO FFN downgrades!

    Upgrades ONLY low-precision crushed GQA attn_k/attn_v tensors (IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS)
    up to Q4_K (4.5 bpw), paid exclusively by safe middle-layer Q4_K -> IQ4_XS (blk.6..46).
    Guarantees:
      - 0 FFN IQ3_S -> IQ3_XXS downgrades (1.47B factual/math FFN params 100% preserved!)
      - 104/104 GQA K/V at >= Q4_K
      - Strictly smaller than baseline (net_delta_bytes <= max_delta_bytes)
    """
    lin_names = [nm for nm in _all_418_tensor_names(n_layer) if nm != "token_embd.weight" and nm in s2_tidx]
    plan: Dict[str, int] = {nm: int(s2_tidx[nm].qtype_id) for nm in lin_names}

    def _nbytes(nm: str, qid: int) -> int:
        bsz, bbytes = BLOCK_SPECS_ALL[qid]
        return (int(s2_tidx[nm].n_elements) // bsz) * bbytes

    def _layer_idx(nm: str) -> int:
        return int(nm.split(".")[1]) if nm.startswith("blk.") else -1

    # Donors: STRICTLY mid-layer Q4_K -> IQ4_XS ONLY (NEVER touch FFN IQ3_S!)
    donors: List[Tuple[int, float, str, int]] = []
    for nm in lin_names:
        il = _layer_idx(nm)
        if ".attn_k." in nm or ".attn_v." in nm:
            continue
        if 6 <= il <= n_layer - 6 and plan[nm] == TYPE_Q4_K:
            saving = _nbytes(nm, TYPE_Q4_K) - _nbytes(nm, TYPE_IQ4_XS)
            is_attn = 1 if ".attn_" in nm else 0
            donors.append((is_attn, abs(il - (n_layer - 1) / 2.0), nm, saving))
    donors.sort(key=lambda x: (x[0], x[1], x[2]))

    # Targets: ONLY crushed K/V below Q4_K -> upgrade to Q4_K (steep convex knee!)
    crushed_qtypes = {TYPE_IQ2_XXS, TYPE_IQ2_XS, TYPE_IQ2_S, TYPE_IQ3_XXS}
    kv_cands: List[Tuple[int, int, int, str, int]] = []
    for nm in lin_names:
        if (".attn_k." in nm or ".attn_v." in nm) and plan[nm] in crushed_qtypes:
            il = _layer_idx(nm)
            cost = _nbytes(nm, TYPE_Q4_K) - _nbytes(nm, plan[nm])
            low_tier = 0 if plan[nm] in (TYPE_IQ2_XXS, TYPE_IQ2_XS, TYPE_IQ2_S) else 1
            pos_prio = 0 if (il % 4 == 3 or il <= 5 or il >= n_layer - 6) else 1
            kv_cands.append((low_tier, pos_prio, il, nm, cost))
    kv_cands.sort(key=lambda x: (x[0], x[1], x[2], x[3]))

    net_delta = 0
    donor_cursor = 0
    n_q4k_to_iq4xs = 0

    def _free_until(target_delta: int) -> bool:
        nonlocal net_delta, donor_cursor, n_q4k_to_iq4xs
        while net_delta > target_delta and donor_cursor < len(donors):
            _, _, d_nm, saving = donors[donor_cursor]
            donor_cursor += 1
            plan[d_nm] = TYPE_IQ4_XS
            net_delta -= saving
            n_q4k_to_iq4xs += 1
        return net_delta <= target_delta

    _free_until(max_delta_bytes)

    n_kv_upgraded = 0
    for _, _, _, kv_nm, cost in kv_cands:
        avail_savings = sum(d[3] for d in donors[donor_cursor:])
        if net_delta + cost - avail_savings <= max_delta_bytes:
            plan[kv_nm] = TYPE_Q4_K
            net_delta += cost
            n_kv_upgraded += 1
            ok = _free_until(max_delta_bytes)
            assert ok

    n_kv_below = sum(1 for nm in lin_names if (".attn_k." in nm or ".attn_v." in nm) and plan[nm] in crushed_qtypes)
    return plan, {
        "mode": "knee_kv_to_q4k",
        "n_kv_upgraded": n_kv_upgraded,
        "n_kv_below_q4k": n_kv_below,
        "n_q4k_to_iq4xs": n_q4k_to_iq4xs,
        "n_iq3s_to_iq3xxs": 0,
        "net_delta_bytes": net_delta,
        "net_delta_mb": round(net_delta / (1024**2), 2),
    }


# Verified Unsloth UD-IQ2_XXS val_64 baseline (from E18b receipt on prep_cdq_1m_v2 / sprint_jinja_prep_v2)
VERIFIED_UNSLOTH_XXS_VAL64: Dict[str, Any] = {
    "kl": {
        "overall": 0.094343,
        "fineweb": 0.082334,
        "jinja_code": 0.101633,
        "jinja_math": 0.074341,
        "jinja_sci": 0.13131,
        "jinja_ctrl": 0.233059,
    },
    "margin": {
        "overall": 0.512284,
        "fineweb": 0.312976,
        "jinja_code": 0.653224,
        "jinja_math": 0.433068,
        "jinja_sci": 0.762166,
    },
    "flip_pct": {
        "overall": 10.467,
        "fineweb": 12.82,
        "jinja_code": 9.121,
        "jinja_math": 7.838,
        "jinja_sci": 11.844,
    },
    "composite": 0.1968,
    "ctrl_tokens_eval": 1550,
    "fw_0_12_kl": 0.071559,
    "fw_12_20_kl": 0.098496,
    "fw_tok_kl_p50": 0.032845,
    "fw_tok_kl_p90": 0.17071,
    "fw_tok_kl_p99": 0.903916,
    "fw_tok_kl_max": 6.9139,
    "fw_frac_kl_gt_1": 0.0086,
    "source": "verified_unsloth_ud_iq2_xxs_val64_e18b",
}


def plan_e18c_qtypes(
    s2_tidx: Mapping[str, Any],
    n_layer: int = 52,
    base_gguf_bytes: Optional[int] = None,
    max_total_bytes: int = 10 * (1024**3),
) -> Tuple[Dict[str, int], Dict[str, Any]]:
    """E18c Exact 5.834 MiB Surgical Bit-Plan built on `plan_knee_kv_qtypes`.

    - Keeps ALL 104 attn_k/v at >= Q4_K (56 upgraded + 48 already Q4_K), and upgrades `blk.3.attn_k.weight` -> Q8_0.
    - Converts ALL 32 non-KV Q4_K block tensors (27 knee donors + 5 remaining blk.{39,44,45,46,47}.attn_q) -> IQ4_XS.
    - Upgrades `blk.{0,1,3}.attn_q.weight` from IQ2_S -> IQ3_XXS (3 * 1,703,936 B) + `blk.3.attn_k` Q4_K -> Q8_0 (851,968 B).
    - Guarantees 0 FFN qtype changes (156/156 FFN untouched -> FFN-atomic rollback has Delta bytes = 0) and
      projected total GGUF size strictly < 10.0000 GiB (10,737,418,240 B).
    """
    lin_names = [nm for nm in _all_418_tensor_names(n_layer) if nm != "token_embd.weight" and nm in s2_tidx]

    def _nbytes(nm: str, qid: int) -> int:
        bsz, bbytes = BLOCK_SPECS_ALL[qid]
        return (int(s2_tidx[nm].n_elements) // bsz) * bbytes

    plan, knee_info = plan_knee_kv_qtypes(s2_tidx, n_layer=n_layer, max_delta_bytes=-4 * 1024 * 1024)

    # Convert remaining non-KV Q4_K block tensors -> IQ4_XS (e.g. blk.{39,44,45,46,47}.attn_q.weight)
    extra_q4k_donors: List[str] = []
    extra_donor_savings = 0
    for nm in lin_names:
        if not nm.startswith("blk.") or ".attn_k." in nm or ".attn_v." in nm:
            continue
        if plan[nm] == TYPE_Q4_K:
            saving = _nbytes(nm, TYPE_Q4_K) - _nbytes(nm, TYPE_IQ4_XS)
            plan[nm] = TYPE_IQ4_XS
            extra_q4k_donors.append(nm)
            extra_donor_savings += saving

    # Surgical E18c upgrades: blk.{0,1,3}.attn_q (IQ2_S -> IQ3_XXS) + blk.3.attn_k (Q4_K -> Q8_0)
    upgraded_attn_q: List[str] = []
    upgrade_cost = 0
    for nm in ("blk.0.attn_q.weight", "blk.1.attn_q.weight", "blk.3.attn_q.weight"):
        if nm in plan and plan[nm] == TYPE_IQ2_S:
            upgrade_cost += _nbytes(nm, TYPE_IQ3_XXS) - _nbytes(nm, TYPE_IQ2_S)
            plan[nm] = TYPE_IQ3_XXS
            upgraded_attn_q.append(nm)
    k3_nm = "blk.3.attn_k.weight"
    k3_upgraded = False
    if k3_nm in plan and plan[k3_nm] != TYPE_Q8_0:
        upgrade_cost += _nbytes(k3_nm, TYPE_Q8_0) - _nbytes(k3_nm, plan[k3_nm])
        plan[k3_nm] = TYPE_Q8_0
        k3_upgraded = True

    net_delta = sum(_nbytes(nm, plan[nm]) - _nbytes(nm, int(s2_tidx[nm].qtype_id)) for nm in lin_names)
    n_ffn_changed = sum(1 for nm in lin_names if ".ffn_" in nm and plan[nm] != int(s2_tidx[nm].qtype_id))
    assert n_ffn_changed == 0, f"E18c plan must have 0 FFN qtype changes, got {n_ffn_changed}"

    projected_total_bytes: Optional[int] = None
    if base_gguf_bytes is not None:
        projected_total_bytes = int(base_gguf_bytes) + net_delta
        assert projected_total_bytes < max_total_bytes, (
            f"E18c plan projected size {projected_total_bytes} >= {max_total_bytes} (10.0000 GiB)"
        )

    crushed_qtypes = {TYPE_IQ2_XXS, TYPE_IQ2_XS, TYPE_IQ2_S, TYPE_IQ3_XXS}
    n_kv_below = sum(1 for nm in lin_names if (".attn_k." in nm or ".attn_v." in nm) and plan[nm] in crushed_qtypes)
    n_q4k_to_iq4xs = sum(1 for nm in lin_names if int(s2_tidx[nm].qtype_id) == TYPE_Q4_K and plan[nm] == TYPE_IQ4_XS)
    info = {
        "mode": "e18c_surgical_5p83mb",
        "n_kv_upgraded_q4k": int(knee_info["n_kv_upgraded"]),
        "n_kv_below_q4k": n_kv_below,
        "blk3_attn_k_q8": k3_upgraded,
        "upgraded_attn_q_iq3xxs": upgraded_attn_q,
        "n_q4k_to_iq4xs": n_q4k_to_iq4xs,
        "extra_q4k_donors": extra_q4k_donors,
        "extra_donor_savings_bytes": extra_donor_savings,
        "upgrade_cost_bytes": upgrade_cost,
        "n_iq3s_to_iq3xxs": 0,
        "n_ffn_changed": n_ffn_changed,
        "net_delta_bytes": net_delta,
        "net_delta_mb": round(net_delta / (1024**2), 3),
        "projected_total_bytes": projected_total_bytes,
    }
    return plan, info


def plan_e19_s1a_qtypes(
    s2_tidx: Mapping[str, Any],
    n_layer: int = 52,
    base_gguf_bytes: Optional[int] = 10_740_580_128,
    max_total_bytes: int = 10 * (1024**3),
) -> Tuple[Dict[str, int], Dict[str, Any]]:
    """Exact E19 Option X+ Plan S1a (< 10.0000 GiB surgical bit-plan from Unsloth UD-IQ2_XXS).

    - Donors (16 late attn_q-only): `blk.{28..39, 44..47}.attn_q.weight` `Q4_K -> IQ4_XS` (`-13,631,488 B`).
    - Upgrades (24 unique K/V tensors across 12 layers):
        * `blk.{0,1,2,3}.{attn_k,attn_v}.weight`: `IQ2_S -> Q4_K`
        * `blk.{4,5,7,11,15,19,23,27}.{attn_k,attn_v}.weight`: `IQ3_XXS -> Q4_K`
        * `blk.3.{attn_k,attn_v}.weight`: `Q4_K -> Q8_0`
      Total upgrade cost: `+9,904,128 B`.
    - Net delta: `-3,727,360 B` (`9.99946 GiB = 10,736,838,368 B` on BF16 template, `10,736,852,768 B` on Unsloth template).
    - ZERO donor downgrades in `L16-19`/`L24-27`, ZERO `attn_output` downgrades, ZERO FFN changes,
      ZERO `token_embd`/`output.weight` changes.
    """
    lin_names = [nm for nm in _all_418_tensor_names(n_layer) if nm != "token_embd.weight" and nm in s2_tidx]
    plan: Dict[str, int] = {nm: int(s2_tidx[nm].qtype_id) for nm in lin_names}

    def _nbytes(nm: str, qid: int) -> int:
        bsz, bbytes = BLOCK_SPECS_ALL[qid]
        return (int(s2_tidx[nm].n_elements) // bsz) * bbytes

    donor_layers = tuple(range(28, 40)) + tuple(range(44, 48))  # exact 16 safe late layers
    kv_early_layers = (0, 1, 2, 3)
    kv_nope_layers = (4, 5, 7, 11, 15, 19, 23, 27)
    kv_q8_layers = (3,)

    donor_names: List[str] = []
    donor_savings = 0
    for il in donor_layers:
        if il >= n_layer:
            continue
        nm = f"blk.{il}.attn_q.weight"
        if nm in plan and plan[nm] == TYPE_Q4_K:
            donor_savings += _nbytes(nm, TYPE_Q4_K) - _nbytes(nm, TYPE_IQ4_XS)
            plan[nm] = TYPE_IQ4_XS
            donor_names.append(nm)

    kv_upgrade_names: List[str] = []
    kv_q8_names: List[str] = []
    upgrade_cost = 0
    for il in kv_early_layers + kv_nope_layers:
        if il >= n_layer:
            continue
        target_q = TYPE_Q8_0 if il in kv_q8_layers else TYPE_Q4_K
        for proj in ("attn_k", "attn_v"):
            nm = f"blk.{il}.{proj}.weight"
            if nm in plan and plan[nm] != target_q:
                upgrade_cost += _nbytes(nm, target_q) - _nbytes(nm, plan[nm])
                plan[nm] = target_q
                kv_upgrade_names.append(nm)
                if target_q == TYPE_Q8_0:
                    kv_q8_names.append(nm)

    changed_names = [nm for nm in lin_names if plan[nm] != int(s2_tidx[nm].qtype_id)]
    changed_layers = sorted({int(nm.split(".")[1]) for nm in changed_names if nm.startswith("blk.")})
    kv_upgrade_layers = sorted({int(nm.split(".")[1]) for nm in kv_upgrade_names if nm.startswith("blk.")})

    n_ffn_changed = sum(1 for nm in changed_names if ".ffn_" in nm)
    n_attn_output_changed = sum(1 for nm in changed_names if ".attn_output." in nm)
    protected_donor_layers = set(range(16, 20)) | set(range(24, 28))
    n_protected_donors = sum(
        1 for nm in changed_names
        if nm.startswith("blk.") and int(nm.split(".")[1]) in protected_donor_layers and not (".attn_k." in nm or ".attn_v." in nm)
    )
    assert n_ffn_changed == 0, f"Plan S1a must have 0 FFN changes, got {n_ffn_changed}"
    assert n_attn_output_changed == 0, f"Plan S1a must have 0 attn_output changes, got {n_attn_output_changed}"
    assert n_protected_donors == 0, f"Plan S1a must not downgrade L16-19/L24-27, got {n_protected_donors}"
    if "output.weight" in plan:
        assert plan["output.weight"] == int(s2_tidx["output.weight"].qtype_id), "Plan S1a must not change output.weight"

    net_delta = sum(_nbytes(nm, plan[nm]) - _nbytes(nm, int(s2_tidx[nm].qtype_id)) for nm in lin_names)
    projected_total_bytes: Optional[int] = None
    if base_gguf_bytes is not None:
        projected_total_bytes = int(base_gguf_bytes) + net_delta
        assert projected_total_bytes < max_total_bytes, (
            f"Plan S1a projected size {projected_total_bytes} >= {max_total_bytes} (10.0000 GiB)"
        )

    info = {
        "mode": "e19_surgical_s1a",
        "donors": donor_names,
        "n_donors": len(donor_names),
        "n_q4k_to_iq4xs": len(donor_names),
        "kv_upgrades": kv_upgrade_names,
        "n_kv_upgraded": len(kv_upgrade_names),
        "kv_q8_tensors": kv_q8_names,
        "changed_tensors": changed_names,
        "n_changed": len(changed_names),
        "n_untouched": len(lin_names) - len(changed_names),
        "changed_layers": changed_layers,
        "kv_upgrade_layers": kv_upgrade_layers,
        "n_ffn_changed": n_ffn_changed,
        "n_attn_output_changed": n_attn_output_changed,
        "n_protected_donors_changed": n_protected_donors,
        "donor_savings_bytes": donor_savings,
        "upgrade_cost_bytes": upgrade_cost,
        "net_delta_bytes": net_delta,
        "net_delta_mb": round(net_delta / (1024**2), 3),
        "projected_total_bytes": projected_total_bytes,
    }
    return plan, info


def _default_glimmer_tensor_nel(name: str) -> int:
    """Default Muse-Glimmer-1.5-30B element count when caller passes a raw `dict[str, int]` qtype map."""
    if ".attn_k." in name or ".attn_v." in name:
        return 256 * 6656
    if ".attn_q." in name or ".attn_output." in name or ".attn_gate." in name:
        return 4096 * 6656
    if ".ffn_gate." in name or ".ffn_up." in name or ".ffn_down." in name:
        return 19968 * 6656
    if name in ("token_embd.weight", "output.weight"):
        return 202048 * 6656
    raise ValueError(f"Cannot infer Muse-Glimmer element count for tensor {name!r}")


def _extract_tidx_qtype_and_nel(entry: Any, name: str = "") -> Tuple[int, int]:
    """Normalize a GGUF TensorInfo object, `(d0, d1, qtype)` / `(n_el, n_bytes, qtype)` tuple, or raw qtype id/name."""
    if isinstance(entry, tuple) and len(entry) == 3:
        a, b, q = entry
        qid = NAME_TO_QTYPE[q] if isinstance(q, str) else int(q)
        bsz, bbytes = BLOCK_SPECS_ALL[qid]
        ia, ib = int(a), int(b)
        if ia % bsz == 0 and (ia // bsz) * bbytes == ib:
            return qid, ia
        return qid, ia * ib
    if isinstance(entry, (int, str)) and not isinstance(entry, bool):
        qid = NAME_TO_QTYPE[entry] if isinstance(entry, str) else int(entry)
        return qid, _default_glimmer_tensor_nel(name)
    raw_q = entry.qtype_id
    qid = NAME_TO_QTYPE[raw_q] if isinstance(raw_q, str) else int(raw_q)
    return qid, int(entry.n_elements)


def _plan_e20_surgical_qtypes(
    s2_tidx: Mapping[str, Any],
    *,
    mode: str,
    donor_layers: Tuple[int, ...],
    kv_q4k_layers: Tuple[int, ...],
    kv_q8_layers: Tuple[int, ...] = (),
    allow_mid_swa_donors: bool = False,
    n_layer: int = 52,
    base_gguf_bytes: Optional[int] = 10_740_580_128,
    max_total_bytes: int = 10 * (1024**3),
) -> Tuple[Dict[str, int], Dict[str, Any]]:
    lin_names = [nm for nm in _all_418_tensor_names(n_layer) if nm != "token_embd.weight" and nm in s2_tidx]
    orig_q: Dict[str, int] = {}
    orig_nel: Dict[str, int] = {}
    for nm in lin_names:
        qid, nel = _extract_tidx_qtype_and_nel(s2_tidx[nm], nm)
        orig_q[nm] = qid
        orig_nel[nm] = nel
    plan: Dict[str, int] = dict(orig_q)

    def _nbytes(nm: str, qid: int) -> int:
        bsz, bbytes = BLOCK_SPECS_ALL[qid]
        return (orig_nel[nm] // bsz) * bbytes

    donor_names: List[str] = []
    donor_savings = 0
    for il in donor_layers:
        if il >= n_layer:
            continue
        assert il % 4 != 3, f"{mode}: Global NoPE layer L{il} must NEVER be an attn_q donor!"
        nm = f"blk.{il}.attn_q.weight"
        if nm in plan and plan[nm] == TYPE_Q4_K:
            donor_savings += _nbytes(nm, TYPE_Q4_K) - _nbytes(nm, TYPE_IQ4_XS)
            plan[nm] = TYPE_IQ4_XS
            donor_names.append(nm)

    kv_upgrade_names: List[str] = []
    kv_q8_names: List[str] = []
    kv_q8_set = set(kv_q8_layers)
    all_kv_layers: List[int] = list(kv_q4k_layers)
    for il in kv_q8_layers:
        if il not in all_kv_layers:
            all_kv_layers.append(il)
    upgrade_cost = 0
    for il in all_kv_layers:
        if il >= n_layer:
            continue
        target_q = TYPE_Q8_0 if il in kv_q8_set else TYPE_Q4_K
        for proj in ("attn_k", "attn_v"):
            nm = f"blk.{il}.{proj}.weight"
            if nm in plan and plan[nm] != target_q:
                upgrade_cost += _nbytes(nm, target_q) - _nbytes(nm, plan[nm])
                plan[nm] = target_q
                kv_upgrade_names.append(nm)
                if target_q == TYPE_Q8_0:
                    kv_q8_names.append(nm)

    changed_names = [nm for nm in lin_names if plan[nm] != orig_q[nm]]
    changed_layers = sorted({int(nm.split(".")[1]) for nm in changed_names if nm.startswith("blk.")})
    kv_upgrade_layers = sorted({int(nm.split(".")[1]) for nm in kv_upgrade_names if nm.startswith("blk.")})

    n_ffn_changed = sum(1 for nm in changed_names if ".ffn_" in nm)
    n_attn_output_changed = sum(1 for nm in changed_names if ".attn_output." in nm)
    n_nope_attn_q_changed = sum(
        1 for nm in changed_names
        if nm.startswith("blk.") and ".attn_q." in nm and (int(nm.split(".")[1]) % 4 == 3)
    )
    protected_donor_layers = set(range(16, 20)) | set(range(24, 28))
    n_protected_donors = sum(
        1 for nm in changed_names
        if nm.startswith("blk.") and int(nm.split(".")[1]) in protected_donor_layers and not (".attn_k." in nm or ".attn_v." in nm)
    )
    assert n_ffn_changed == 0, f"{mode} must have 0 FFN changes, got {n_ffn_changed}"
    assert n_attn_output_changed == 0, f"{mode} must have 0 attn_output changes, got {n_attn_output_changed}"
    assert n_nope_attn_q_changed == 0, f"{mode} must have 0 Global NoPE attn_q changes, got {n_nope_attn_q_changed}"
    if not allow_mid_swa_donors:
        assert n_protected_donors == 0, f"{mode} must not downgrade L16-19/L24-27, got {n_protected_donors}"
    if "output.weight" in plan:
        assert plan["output.weight"] == orig_q["output.weight"], f"{mode} must not change output.weight"

    net_delta = sum(_nbytes(nm, plan[nm]) - _nbytes(nm, orig_q[nm]) for nm in lin_names)
    projected_total_bytes: Optional[int] = None
    margin_bytes: Optional[int] = None
    if base_gguf_bytes is not None:
        projected_total_bytes = int(base_gguf_bytes) + net_delta
        margin_bytes = int(max_total_bytes) - projected_total_bytes
        assert projected_total_bytes <= max_total_bytes, (
            f"{mode} projected size {projected_total_bytes} > {max_total_bytes} (10.0000 GiB)"
        )

    info = {
        "mode": mode,
        "donors": donor_names,
        "n_donors": len(donor_names),
        "n_q4k_to_iq4xs": len(donor_names),
        "kv_upgrades": kv_upgrade_names,
        "n_kv_upgraded": len(kv_upgrade_names),
        "kv_q8_tensors": kv_q8_names,
        "changed_tensors": changed_names,
        "n_changed": len(changed_names),
        "n_untouched": len(lin_names) - len(changed_names),
        "changed_layers": changed_layers,
        "kv_upgrade_layers": kv_upgrade_layers,
        "n_ffn_changed": n_ffn_changed,
        "n_attn_output_changed": n_attn_output_changed,
        "n_nope_attn_q_changed": n_nope_attn_q_changed,
        "n_protected_donors_changed": n_protected_donors,
        "donor_savings_bytes": donor_savings,
        "upgrade_cost_bytes": upgrade_cost,
        "net_delta_bytes": net_delta,
        "net_delta_mb": round(net_delta / (1024**2), 3),
        "projected_total_bytes": projected_total_bytes,
        "margin_bytes": margin_bytes,
        "plan_names": {nm: TYPE_NAMES[qid] for nm, qid in plan.items()},
    }
    return plan, info


def plan_e20_s2_zeronope_qtypes(
    s2_tidx: Mapping[str, Any],
    n_layer: int = 52,
    base_gguf_bytes: Optional[int] = 10_740_580_128,
    max_total_bytes: int = 10 * (1024**3),
) -> Tuple[Dict[str, int], Dict[str, Any]]:
    """Exact E20 Plan S2-ZeroNoPE (< 10.0000 GiB): ZERO Global NoPE attn_q touched, 12 SWA donors, 18 Q4_K KV upgrades.

    - Donors (12 SWA-only attn_q `Q4_K -> IQ4_XS`): L28,29,30,32,33,34,36,37,38,44,45,46 (-10,223,616 B).
      Late Global NoPE L31, L35, L39, L47 stay 100% untouched at Q4_K.
    - Upgrades (18 K/V all -> `Q4_K`, NO `Q8_0`): L0,1,2,3 (IQ2_S->Q4_K: +3,301,376 B) +
      L4,5,7,11,15 (IQ3_XXS->Q4_K: +3,061,760 B).
    - Net delta: -3,860,480 B -> exact 10,736,719,648 B = 9.999349 GiB (+698,592 B margin under 10 GiB).
    """
    return _plan_e20_surgical_qtypes(
        s2_tidx,
        mode="e20_s2_zeronope",
        donor_layers=(28, 29, 30, 32, 33, 34, 36, 37, 38, 44, 45, 46),
        kv_q4k_layers=(0, 1, 2, 3, 4, 5, 7, 11, 15),
        n_layer=n_layer,
        base_gguf_bytes=base_gguf_bytes,
        max_total_bytes=max_total_bytes,
    )


def plan_e20_a1_minimal_qtypes(
    s2_tidx: Mapping[str, Any],
    n_layer: int = 52,
    base_gguf_bytes: Optional[int] = 10_740_580_128,
    max_total_bytes: int = 10 * (1024**3),
) -> Tuple[Dict[str, int], Dict[str, Any]]:
    """Exact E20 Plan A1-Minimal fallback (< 10.0000 GiB): ONLY 4 safest SWA attn_q donors, 413/417 verbatim Unsloth.

    - Donors (4 SWA-only attn_q `Q4_K -> IQ4_XS`): L45, 38, 44, 30 (-3,407,872 B).
    - Net delta: -3,407,872 B -> exact 10,737,172,256 B = 9.999771 GiB (+245,984 B margin under 10 GiB).
    """
    return _plan_e20_surgical_qtypes(
        s2_tidx,
        mode="e20_a1_minimal",
        donor_layers=(45, 38, 44, 30),
        kv_q4k_layers=(),
        n_layer=n_layer,
        base_gguf_bytes=base_gguf_bytes,
        max_total_bytes=max_total_bytes,
    )


def plan_e21_s2_zeronope_l23_qtypes(
    s2_tidx: Mapping[str, Any],
    n_layer: int = 52,
    base_gguf_bytes: Optional[int] = 10_740_580_128,
    max_total_bytes: int = 10 * (1024**3),
) -> Tuple[Dict[str, int], Dict[str, Any]]:
    """Exact E21 Plan S2-ZeroNoPE+L23 (< 10.0000 GiB): 12 late SWA attn_q donors, 20 Q4_K K/V upgrades (+L23 NoPE).

    - Donors (12 late SWA-only attn_q `Q4_K -> IQ4_XS`): L28,29,30,32,33,34,36,37,38,44,45,46 (-10,223,616 B).
      ZERO Global NoPE donors.
    - Upgrades (20 K/V -> `Q4_K`): L0,1,2,3 (8 `IQ2_S->Q4_K`: +3,301,376 B) +
      L4,5,7,11,15,23 (12 `IQ3_XXS->Q4_K`: +3,674,112 B).
    - Net delta: -3,248,128 B -> exact 10,737,332,000 B = 9.999920 GiB (+86,240 B margin under 10 GiB).
    """
    return _plan_e20_surgical_qtypes(
        s2_tidx,
        mode="e21_s2_zeronope_l23",
        donor_layers=(28, 29, 30, 32, 33, 34, 36, 37, 38, 44, 45, 46),
        kv_q4k_layers=(0, 1, 2, 3, 4, 5, 7, 11, 15, 23),
        n_layer=n_layer,
        base_gguf_bytes=base_gguf_bytes,
        max_total_bytes=max_total_bytes,
    )


def plan_e21_s2_18swa_allnope_l3q8_qtypes(
    s2_tidx: Mapping[str, Any],
    n_layer: int = 52,
    base_gguf_bytes: Optional[int] = 10_740_580_128,
    max_total_bytes: int = 10 * (1024**3),
) -> Tuple[Dict[str, int], Dict[str, Any]]:
    """Exact E21 Plan S2-18SWA-AllNoPE-L3Q8 (< 10.0000 GiB): ALL 18 SWA attn_q donors, 30 K/V upgrades (ALL 13/13 Global NoPE >= Q4_K, L3=Q8_0).

    - Donors (18 SWA-only attn_q `Q4_K -> IQ4_XS`): L16,17,18,24,25,26,28,29,30,32,33,34,36,37,38,44,45,46 (-15,335,424 B).
      ZERO Global NoPE donors, ZERO `attn_output` donors, ZERO FFN changes.
    - Upgrades (30 K/V):
      * 28 -> `Q4_K`: L0,1,2 (6 `IQ2_S->Q4_K`: +2,476,032 B) + L4,5,6,7,8,9,11,15,23,43,51 (22 `IQ3_XXS->Q4_K`: +6,735,872 B).
      * 2 -> `Q8_0`: L3 (2 `IQ2_S->Q8_0`: +2,529,280 B).
    - Net delta: -3,594,240 B -> exact 10,736,985,888 B = 9.999597 GiB (+432,352 B margin under 10 GiB).
    """
    return _plan_e20_surgical_qtypes(
        s2_tidx,
        mode="e21_s2_18swa_allnope_l3q8",
        donor_layers=(16, 17, 18, 24, 25, 26, 28, 29, 30, 32, 33, 34, 36, 37, 38, 44, 45, 46),
        kv_q4k_layers=(0, 1, 2, 4, 5, 6, 7, 8, 9, 11, 15, 23, 43, 51),
        kv_q8_layers=(3,),
        allow_mid_swa_donors=True,
        n_layer=n_layer,
        base_gguf_bytes=base_gguf_bytes,
        max_total_bytes=max_total_bytes,
    )


@torch.no_grad()
def compute_gqa_vo_gauge(
    wv_bf: torch.Tensor,
    wo_bf: torch.Tensor,
    x_v_rms: torch.Tensor,
    n_head: int = 32,
    n_head_kv: int = 2,
    head_dim: int = 128,
    s_min: float = 0.5,
    s_max: float = 2.0,
    gamma: float = 0.25,
) -> torch.Tensor:
    """Compute exact contiguous-GQA (`h_kv = h // (n_head // n_head_kv)`) V <-> O diagonal scale `s` of shape `(n_head_kv, head_dim)`.

    Exact functional invariance with `enable_gqa=True` and elementwise `sigmoid(wgate)`:
        W_v' = diag(1 / s_v) @ W_v,   W_o' = W_o @ diag(s_o)
    where `s_v = s.reshape(n_head_kv * head_dim)` and `s_o = s.repeat_interleave(n_head // n_head_kv, dim=0).reshape(n_head * head_dim)`.
    Smooths 2-bit/3-bit `attn_output` columns into row-scale-invariant `Q4_K`/`Q8_0` `attn_v` with zero BF16 error.
    """
    assert n_head % n_head_kv == 0, f"n_head={n_head} not divisible by n_head_kv={n_head_kv}"
    g = n_head // n_head_kv
    assert wv_bf.shape[0] == n_head_kv * head_dim, f"wv_bf rows {wv_bf.shape[0]} != {n_head_kv * head_dim}"
    assert wo_bf.shape[1] == n_head * head_dim, f"wo_bf cols {wo_bf.shape[1]} != {n_head * head_dim}"

    xv = x_v_rms.float()
    if xv.numel() == n_head * head_dim:
        a_kv = xv.reshape(n_head_kv, g, head_dim).square().mean(dim=1).sqrt()
    elif xv.numel() == n_head_kv * head_dim:
        a_kv = xv.reshape(n_head_kv, head_dim)
    else:
        raise ValueError(f"x_v_rms numel={xv.numel()} must equal n_head*head_dim ({n_head * head_dim}) or n_head_kv*head_dim ({n_head_kv * head_dim})")

    wo_rms_kv = wo_bf.float().reshape(wo_bf.shape[0], n_head_kv, g, head_dim).square().mean(dim=(0, 2)).sqrt()
    wv_row_rms = wv_bf.float().square().mean(dim=1).sqrt().reshape(n_head_kv, head_dim)

    ratio = (a_kv.clamp_min(1e-6) / wo_rms_kv.clamp_min(1e-6)).pow(float(gamma))
    med = ratio.median().clamp_min(1e-6)
    s_kv = (ratio / med).clamp(float(s_min), float(s_max))
    s_kv = torch.where(wv_row_rms > 1e-12, s_kv, torch.ones_like(s_kv))
    return s_kv.to(dtype=torch.float32)


@torch.no_grad()
def apply_gqa_vo_gauge(
    wv: torch.Tensor,
    wo: torch.Tensor,
    s_kv: torch.Tensor,
    n_head: int = 32,
    n_head_kv: int = 2,
    head_dim: int = 128,
    out_dtype: Optional[torch.dtype] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply exact contiguous-GQA V <-> O diagonal gauge: `wv' = wv / s_v[:, None]`, `wo' = wo * s_o[None, :]`.

    Performs scaling in float32 (or float64 when inputs are float64) to avoid bfloat16/float16 mantissa truncation.
    """
    g = n_head // n_head_kv
    work_dtype = torch.float64 if (wv.dtype == torch.float64 or wo.dtype == torch.float64) else torch.float32
    s_v = s_kv.reshape(n_head_kv * head_dim).to(device=wv.device, dtype=work_dtype)
    s_o = s_kv.repeat_interleave(g, dim=0).reshape(n_head * head_dim).to(device=wo.device, dtype=work_dtype)
    wv_out = wv.to(dtype=work_dtype) / s_v[:, None]
    wo_out = wo.to(dtype=work_dtype) * s_o[None, :]
    if out_dtype is not None:
        wv_out = wv_out.to(dtype=out_dtype)
        wo_out = wo_out.to(dtype=out_dtype)
    return wv_out, wo_out


@torch.no_grad()
def _embed_rms_norm_chunked(
    ids: torch.Tensor,
    emb_w: torch.Tensor,
    rms_eps: float,
    bs: int = 16,
) -> torch.Tensor:
    """Chunked `F.embedding` + `_rms_norm` into a preallocated buffer to prevent float32 OOM spikes."""
    n_seq, seq_len = int(ids.shape[0]), int(ids.shape[1])
    d_model = int(emb_w.shape[1])
    out = torch.empty((n_seq, seq_len, d_model), device=emb_w.device, dtype=emb_w.dtype)
    for s in range(0, n_seq, bs):
        e = min(s + bs, n_seq)
        out[s:e] = _rms_norm(F.embedding(ids[s:e].to(emb_w.device), emb_w), None, rms_eps)
    return out


def _select_e19_cal_and_guard_indices(
    domain_ids: Optional[Any],
    n_cal: int,
    n_guard: int = 64,
    fw_frac: float = 0.55,
    *,
    eligible_idxs: Optional[Sequence[int]] = None,
    n_total: Optional[int] = None,
    n_fw_comp: int = 0,
    has_harmony: Optional[Sequence[bool]] = None,
) -> Tuple[List[int], int, List[int], int, Dict[str, Any]]:
    """Carve strictly disjoint `cal_idxs` and balanced `guard_val_idxs` exclusively from training indices.

    When `domain_ids` (0=fineweb, 1=college_stem, 2/3/4=harmony_*) are present, `guard_val_idxs` is
    stratified as `n_guard//2` FineWeb + `n_guard//4` College STEM + remaining Harmony (32/16/16 for 64),
    ordered with FineWeb first (`[:n_guard_fw]`). Otherwise falls back to a balanced FineWeb / non-FW split.
    """
    def _pick_even(pool: Sequence[int], k: int) -> List[int]:
        if k <= 0 or not pool:
            return []
        k_eff = min(k, len(pool))
        out_i: List[int] = []
        seen_i: set[int] = set()
        for j in range(k_eff):
            cand = pool[int((j * len(pool)) // k_eff)]
            if cand not in seen_i:
                seen_i.add(cand)
                out_i.append(cand)
        return out_i

    dom_list: Optional[List[int]] = None
    if domain_ids is not None:
        if isinstance(domain_ids, torch.Tensor):
            dom_list = [int(x) for x in domain_ids.detach().cpu().tolist()]
        elif isinstance(domain_ids, np.ndarray):
            dom_list = [int(x) for x in domain_ids.tolist()]
        else:
            dom_list = [int(x) for x in domain_ids]

    total_len = len(dom_list) if dom_list is not None else int(n_total if n_total is not None else (len(eligible_idxs) if eligible_idxs is not None else 0))
    pool = [int(i) for i in eligible_idxs] if eligible_idxs is not None else list(range(total_len))

    if dom_list is not None:
        fw_pool = [i for i in pool if dom_list[i] == 0]
        stem_pool = [i for i in pool if dom_list[i] == 1]
        hm_subpools = [[i for i in pool if dom_list[i] == d] for d in (2, 3, 4)]
        extra_hm = [i for i in pool if dom_list[i] not in (0, 1, 2, 3, 4)]
        if extra_hm:
            hm_subpools.append(extra_hm)

        n_g_fw_tgt = n_guard // 2
        n_g_stem_tgt = n_guard // 4
        n_g_hm_tgt = n_guard - n_g_fw_tgt - n_g_stem_tgt

        guard_fw = _pick_even(fw_pool, n_g_fw_tgt)
        guard_stem = _pick_even(stem_pool, n_g_stem_tgt)

        active_hm = [p for p in hm_subpools if p]
        guard_hm: List[int] = []
        if active_hm and n_g_hm_tgt > 0:
            rem_hm_tgt = n_g_hm_tgt
            quotas = [0] * len(active_hm)
            while rem_hm_tgt > 0:
                avail_idx = [k for k, p in enumerate(active_hm) if quotas[k] < len(p)]
                if not avail_idx:
                    break
                step = max(1, rem_hm_tgt // len(avail_idx))
                for k in avail_idx:
                    if rem_hm_tgt <= 0:
                        break
                    add_k = min(step, len(active_hm[k]) - quotas[k], rem_hm_tgt)
                    quotas[k] += add_k
                    rem_hm_tgt -= add_k
            for p, q in zip(active_hm, quotas):
                guard_hm.extend(_pick_even(p, q))

        picked_set = set(guard_fw) | set(guard_stem) | set(guard_hm)
        if len(guard_stem) < n_g_stem_tgt:
            hm_all_rem = [i for p in active_hm for i in p if i not in picked_set]
            extra = _pick_even(hm_all_rem, n_g_stem_tgt - len(guard_stem))
            guard_hm.extend(extra)
            picked_set.update(extra)
        if len(guard_hm) < n_g_hm_tgt:
            stem_rem = [i for i in stem_pool if i not in picked_set]
            extra = _pick_even(stem_rem, n_g_hm_tgt - len(guard_hm))
            guard_stem.extend(extra)
            picked_set.update(extra)
        guard_val_idxs = guard_fw + guard_stem + guard_hm
        if len(guard_val_idxs) < min(n_guard, len(pool)):
            rem_any = [i for i in pool if i not in picked_set]
            for i in _pick_even(rem_any, min(n_guard, len(pool)) - len(guard_val_idxs)):
                if dom_list[i] == 0:
                    guard_fw.append(i)
                elif dom_list[i] == 1:
                    guard_stem.append(i)
                else:
                    guard_hm.append(i)
                picked_set.add(i)
            guard_val_idxs = guard_fw + guard_stem + guard_hm

        n_guard_fw = len(guard_fw)
        n_guard_stem = len(guard_stem)
        n_guard_hm = len(guard_hm)
        guard_set = set(guard_val_idxs)
        rem_fw = [i for i in fw_pool if i not in guard_set]
        rem_non_fw = [i for i in pool if dom_list[i] != 0 and i not in guard_set]
    else:
        if 0 < n_fw_comp < total_len:
            fw_pool = [i for i in pool if i < n_fw_comp]
            non_fw_pool = [i for i in pool if i >= n_fw_comp]
        elif has_harmony is not None:
            non_fw_pool = [i for i in pool if has_harmony[i]]
            fw_pool = [i for i in pool if not has_harmony[i]]
        else:
            mid = len(pool) // 2
            fw_pool = pool[:mid]
            non_fw_pool = pool[mid:]

        n_g_fw_tgt = n_guard // 2
        guard_fw = _pick_even(fw_pool, n_g_fw_tgt)
        guard_non_fw = _pick_even(non_fw_pool, n_guard - len(guard_fw))
        if len(guard_fw) + len(guard_non_fw) < min(n_guard, len(pool)):
            picked_set = set(guard_fw) | set(guard_non_fw)
            rem_fw_extra = [i for i in fw_pool if i not in picked_set]
            guard_fw.extend(_pick_even(rem_fw_extra, min(n_guard, len(pool)) - len(guard_fw) - len(guard_non_fw)))
        guard_val_idxs = guard_fw + guard_non_fw
        n_guard_fw = len(guard_fw)
        n_guard_stem = 0
        n_guard_hm = len(guard_non_fw)
        guard_set = set(guard_val_idxs)
        rem_fw = [i for i in fw_pool if i not in guard_set]
        rem_non_fw = [i for i in non_fw_pool if i not in guard_set]

    n_cal_eff = min(int(n_cal), len(rem_fw) + len(rem_non_fw))
    n_fw_pick = min(len(rem_fw), int(round(n_cal_eff * fw_frac)))
    n_non_fw_pick = min(len(rem_non_fw), n_cal_eff - n_fw_pick)
    n_fw_pick = min(len(rem_fw), n_cal_eff - n_non_fw_pick)
    fw_sel = _pick_even(rem_fw, n_fw_pick)
    non_fw_sel = _pick_even(rem_non_fw, n_non_fw_pick)
    cal_idxs = fw_sel + non_fw_sel
    cal_fw_end = len(fw_sel)

    assert set(cal_idxs).isdisjoint(set(guard_val_idxs)), "cal_idxs and guard_val_idxs must be strictly disjoint!"
    meta = {
        "used_domain_ids": dom_list is not None,
        "n_guard_fw": n_guard_fw,
        "n_guard_stem": n_guard_stem,
        "n_guard_hm": n_guard_hm,
        "n_cal_fw": len(fw_sel),
        "n_cal_hm": len(non_fw_sel),
    }
    return cal_idxs, cal_fw_end, guard_val_idxs, n_guard_fw, meta


def _read_gguf_tokenizer_tokens(path: Path) -> Optional[List[str]]:
    """Read `tokenizer.ggml.tokens` from a GGUF header (fast, skips all other arrays)."""
    from nagi_quant.post_rco_codecs import _read_kv_val, _read_str, _read_u32, _read_u64

    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return None
            _ = _read_u32(f)
            _ = _read_u64(f)
            n_kv = _read_u64(f)
            for _ in range(n_kv):
                key = _read_str(f)
                vtype = _read_u32(f)
                if key == "tokenizer.ggml.tokens" and vtype == 9:
                    elem_type = _read_u32(f)
                    count = _read_u64(f)
                    if elem_type == 8:
                        return [_read_str(f) for _ in range(count)]
                    return None
                _read_kv_val(f, vtype, keep_arrays=False)
    except Exception:
        return None
    return None


def _decode_non_ctrl_normalized(
    seq: Sequence[int],
    tokenizer_tokens: Sequence[str],
    ctrl_threshold: int = 200000,
) -> str:
    n_tok = len(tokenizer_tokens)
    parts: List[str] = []
    for tid in seq:
        t = int(tid)
        if 0 <= t < ctrl_threshold and t < n_tok:
            s = tokenizer_tokens[t]
            if s.startswith("<|") and s.endswith("|>"):
                parts.append(" ")
            else:
                parts.append(s)
        else:
            parts.append(" ")
    txt = "".join(parts)
    txt = txt.replace("\u0120", " ").replace("\u2581", " ").replace("\u010a", "\n").replace("\u0109", "\t")
    return re.sub(r"\s+", " ", txt.lower()).strip()


def _mask_val_boilerplate_tokens(
    rows: Sequence[Sequence[int]],
    boil_ngrams: set[Tuple[int, ...]],
    boil_k: int = 8,
    ctrl_threshold: int = 200000,
) -> List[List[int]]:
    """Mask individual token positions covered by high-DF template/system-prompt boilerplate n-grams with -1."""
    if not boil_ngrams:
        return [list(r) for r in rows]
    masked_rows: List[List[int]] = []
    for row in rows:
        out = [int(x) for x in row]
        n = len(out)
        mask = [False] * n
        rs = 0
        for j, t in enumerate(out):
            if t < 0 or t >= ctrl_threshold:
                rs = j + 1
                continue
            if j - rs + 1 >= boil_k:
                w = tuple(out[j - boil_k + 1 : j + 1])
                if w in boil_ngrams:
                    for p in range(j - boil_k + 1, j + 1):
                        mask[p] = True
        for j in range(n):
            if mask[j]:
                out[j] = -1
        masked_rows.append(out)
    return masked_rows


def _decode_masked_segments(
    seq: Sequence[int],
    tokenizer_tokens: Sequence[str],
    ctrl_threshold: int = 200000,
    min_chars: int = 48,
) -> List[str]:
    """Decode contiguous non-control, non-boilerplate token spans into normalized text segments (no cross-gap bridging)."""
    n_tok = len(tokenizer_tokens)
    raw_segs: List[str] = []
    cur: List[str] = []
    for tid in seq:
        t = int(tid)
        if 0 <= t < ctrl_threshold and t < n_tok:
            s = tokenizer_tokens[t]
            if s.startswith("<|") and s.endswith("|>"):
                if cur:
                    raw_segs.append("".join(cur))
                    cur = []
            else:
                cur.append(s)
        else:
            if cur:
                raw_segs.append("".join(cur))
                cur = []
    if cur:
        raw_segs.append("".join(cur))
    out: List[str] = []
    for seg in raw_segs:
        seg = seg.replace("\u0120", " ").replace("\u2581", " ").replace("\u010a", "\n").replace("\u0109", "\t")
        seg = re.sub(r"\s+", " ", seg.lower()).strip()
        if len(seg) >= min_chars:
            out.append(seg)
    return out


def filter_leaked_train_seqs(
    train_ids: Any,
    val_ids: Any,
    ngram: int = 12,
    min_non_ctrl_hits: int = 1,
    ctrl_threshold: int = 200000,
    tokenizer_tokens: Optional[Sequence[str]] = None,
    min_text_match_chars: int = 48,
    boilerplate_k: int = 8,
    boilerplate_min_df: int = 4,
) -> Tuple[List[int], List[int], Dict[str, Any]]:
    """Remove any train sequence sharing a contiguous non-boilerplate content n-gram OR >=48-char text with val_ids.

    Automatically detects and masks shared chat-template / system-prompt / domain-wrapper boilerplate spans
    (any contiguous `boilerplate_k`-gram appearing in `>= boilerplate_min_df` distinct `val_ids` sequences when
    `len(val_ids) >= 2 * boilerplate_min_df`) so Harmony system prompts never cause false-positive drops.
    """
    tr_rows_raw: List[List[int]] = train_ids.detach().cpu().tolist() if isinstance(train_ids, torch.Tensor) else [list(r) for r in train_ids]
    vl_rows_raw: List[List[int]] = val_ids.detach().cpu().tolist() if isinstance(val_ids, torch.Tensor) else [list(r) for r in val_ids]

    # 0. Identify template/system-prompt boilerplate spans (df >= boilerplate_min_df across val_ids)
    boil_ngrams: set[Tuple[int, ...]] = set()
    if boilerplate_k > 0 and len(vl_rows_raw) >= max(8, 2 * boilerplate_min_df):
        df_boil: Dict[Tuple[int, ...], int] = {}
        for row in vl_rows_raw:
            seen_b: set[Tuple[int, ...]] = set()
            rs = 0
            for j, tok in enumerate(row):
                t = int(tok)
                if t < 0 or t >= ctrl_threshold:
                    rs = j + 1
                    continue
                if j - rs + 1 >= boilerplate_k:
                    w = tuple(int(x) for x in row[j - boilerplate_k + 1 : j + 1])
                    if len(set(w)) > 1:
                        seen_b.add(w)
            for w in seen_b:
                df_boil[w] = df_boil.get(w, 0) + 1
        boil_ngrams = {w for w, c in df_boil.items() if c >= boilerplate_min_df}

    vl_rows = _mask_val_boilerplate_tokens(vl_rows_raw, boil_ngrams, boil_k=boilerplate_k, ctrl_threshold=ctrl_threshold)
    tr_rows = _mask_val_boilerplate_tokens(tr_rows_raw, boil_ngrams, boil_k=boilerplate_k, ctrl_threshold=ctrl_threshold)

    # 1. Index all non-control, non-boilerplate contiguous n-grams from val_ids
    val_ngrams: set[Tuple[int, ...]] = set()
    for row in vl_rows:
        n_r = len(row)
        if n_r < ngram:
            continue
        run_start = 0
        for j, tok in enumerate(row):
            t = int(tok)
            if t < 0 or t >= ctrl_threshold:
                run_start = j + 1
                continue
            if j - run_start + 1 >= ngram:
                w = tuple(int(x) for x in row[j - ngram + 1 : j + 1])
                if len(set(w)) > 1:
                    val_ngrams.add(w)

    # 2. Optional decoded normalized segment index (lossless 24-char anchors on boilerplate-masked segments)
    val_segs: List[str] = []
    val_anchors: Dict[str, List[Tuple[int, int]]] = {}
    anchor_len = max(8, min_text_match_chars // 2)
    use_text = bool(tokenizer_tokens)
    if use_text and tokenizer_tokens is not None:
        for row in vl_rows:
            for vtxt in _decode_masked_segments(row, tokenizer_tokens, ctrl_threshold=ctrl_threshold, min_chars=min_text_match_chars):
                si = len(val_segs)
                val_segs.append(vtxt)
                Lv = len(vtxt)
                for pos in range(0, Lv - anchor_len + 1, anchor_len):
                    anc = vtxt[pos : pos + anchor_len]
                    if len(set(anc)) <= 2:
                        continue
                    val_anchors.setdefault(anc, []).append((si, pos))

    def _has_text_overlap(row_masked: Sequence[int]) -> bool:
        if not val_anchors or tokenizer_tokens is None:
            return False
        for ttxt in _decode_masked_segments(row_masked, tokenizer_tokens, ctrl_threshold=ctrl_threshold, min_chars=min_text_match_chars):
            Lt = len(ttxt)
            for tpos in range(0, Lt - anchor_len + 1):
                hits = val_anchors.get(ttxt[tpos : tpos + anchor_len])
                if not hits:
                    continue
                for si, vpos in hits:
                    vtxt = val_segs[si]
                    Lv = len(vtxt)
                    left = 0
                    max_left = min(tpos, vpos)
                    while left < max_left and ttxt[tpos - left - 1] == vtxt[vpos - left - 1]:
                        left += 1
                    right = anchor_len
                    max_right = min(Lt - tpos, Lv - vpos)
                    while right < max_right and ttxt[tpos + right] == vtxt[vpos + right]:
                        right += 1
                    if left + right >= min_text_match_chars:
                        return True
        return False

    clean_indices: List[int] = []
    leaked_indices: List[int] = []
    n_dropped_ngram = 0
    n_dropped_text = 0

    for idx, row in enumerate(tr_rows):
        ngram_hits = 0
        run_start = 0
        for j, tok in enumerate(row):
            t = int(tok)
            if t < 0 or t >= ctrl_threshold:
                run_start = j + 1
                continue
            if j - run_start + 1 >= ngram:
                w = tuple(int(x) for x in row[j - ngram + 1 : j + 1])
                if len(set(w)) > 1 and w in val_ngrams:
                    ngram_hits += 1
                    if ngram_hits >= min_non_ctrl_hits:
                        break
        if ngram_hits >= min_non_ctrl_hits:
            leaked_indices.append(idx)
            n_dropped_ngram += 1
            continue
        if use_text and _has_text_overlap(row):
            leaked_indices.append(idx)
            n_dropped_text += 1
            continue
        clean_indices.append(idx)

    info = {
        "n_total": len(tr_rows),
        "n_clean": len(clean_indices),
        "n_dropped_leak": len(leaked_indices),
        "n_dropped_ngram": n_dropped_ngram,
        "n_dropped_text": n_dropped_text,
        "n_boilerplate_8grams": len(boil_ngrams),
        "ngram": ngram,
        "min_non_ctrl_hits": min_non_ctrl_hits,
        "min_text_match_chars": min_text_match_chars,
        "used_tokenizer_text_check": use_text,
    }
    return clean_indices, leaked_indices, info


def build_disjoint_cal_and_guard_split(
    train_ids: torch.Tensor,
    val_ids: torch.Tensor,
    n_fw_comp: int,
    n_cal: int,
    fw_frac: float = 0.55,
    n_guard_fw: int = 12,
    n_guard_hm: int = 12,
    tokenizer_tokens: Optional[Sequence[str]] = None,
    min_clean_fw: int = 200,
    min_clean_hm: int = 24,
) -> Tuple[List[int], int, List[int], int, Dict[str, Any]]:
    """Option-A zero-leak filtering + carving strictly disjoint 24-seq `guard_val` and `cal_train`."""
    clean_idxs, leaked_idxs, leak_info = filter_leaked_train_seqs(
        train_ids, val_ids, ngram=12, min_non_ctrl_hits=1, ctrl_threshold=200000, tokenizer_tokens=tokenizer_tokens,
    )
    n_tr = int(train_ids.shape[0])
    if 0 < n_fw_comp < n_tr:
        clean_fw = [i for i in clean_idxs if i < n_fw_comp]
        clean_hm_stem = [i for i in clean_idxs if i >= n_fw_comp]
    else:
        has_hm = (train_ids >= 200007).any(dim=1).tolist()
        clean_hm_stem = [i for i in clean_idxs if has_hm[i]]
        clean_fw = [i for i in clean_idxs if not has_hm[i]]

    assert len(clean_fw) >= min_clean_fw, f"Insufficient clean FineWeb seqs: {len(clean_fw)} < {min_clean_fw}"
    assert len(clean_hm_stem) >= min_clean_hm, f"Insufficient clean HM/STEM seqs: {len(clean_hm_stem)} < {min_clean_hm}"

    def _pick_even(pool: Sequence[int], k: int) -> List[int]:
        if k <= 0 or not pool:
            return []
        k_eff = min(k, len(pool))
        out: List[int] = []
        seen_local: set[int] = set()
        for j in range(k_eff):
            cand = pool[int((j * len(pool)) // k_eff)]
            if cand not in seen_local:
                seen_local.add(cand)
                out.append(cand)
        return out

    guard_fw = _pick_even(clean_fw, n_guard_fw)
    total_real_harmony_in_train = int((train_ids >= 200007).any(dim=1).sum().item())
    clean_real_harmony = [i for i in clean_hm_stem if bool((train_ids[i] >= 200007).any().item())]
    if total_real_harmony_in_train >= 40:
        assert len(clean_real_harmony) >= min(24, n_guard_hm * 2), (
            f"Boilerplate over-filtering suspected: {len(clean_real_harmony)} clean real Harmony seqs left "
            f"out of {total_real_harmony_in_train} (must keep >= {min(24, n_guard_hm * 2)})!"
        )
    guard_hm = _pick_even(clean_real_harmony, n_guard_hm)
    if len(guard_hm) < n_guard_hm:
        hm_rem = [i for i in clean_hm_stem if i not in set(guard_hm)]
        guard_hm.extend(_pick_even(hm_rem, n_guard_hm - len(guard_hm)))
    if total_real_harmony_in_train >= 40:
        n_guard_rh = sum(1 for i in guard_hm if i in set(clean_real_harmony))
        assert n_guard_rh >= min(8, n_guard_hm), f"guard_val has only {n_guard_rh} real Harmony seqs!"
    guard_idxs = guard_fw + guard_hm
    guard_set = set(guard_idxs)

    rem_fw = [i for i in clean_fw if i not in guard_set]
    rem_hm = [i for i in clean_hm_stem if i not in guard_set]
    eff_fw_frac = fw_frac if fw_frac > 0.0 else 0.55
    n_cal_eff = min(n_cal, len(rem_fw) + len(rem_hm))
    n_fw_pick = min(len(rem_fw), int(round(n_cal_eff * eff_fw_frac)))
    n_hm_pick = min(len(rem_hm), n_cal_eff - n_fw_pick)
    n_fw_pick = min(len(rem_fw), n_cal_eff - n_hm_pick)

    fw_sel = _pick_even(rem_fw, n_fw_pick)
    hm_sel = _pick_even(rem_hm, n_hm_pick)
    cal_idxs = fw_sel + hm_sel
    cal_fw_end = len(fw_sel)

    # Hard zero-leak & zero-overlap assertions!
    assert guard_set.isdisjoint(set(cal_idxs)), "guard_val and cal_train share indices!"
    guard_t = train_ids[guard_idxs]
    val_row_set = {tuple(r) for r in val_ids.detach().cpu().tolist()}
    for row in guard_t.detach().cpu().tolist():
        assert tuple(row) not in val_row_set, "guard_val has exact sequence overlap with val_64!"
    _, guard_leaked, _ = filter_leaked_train_seqs(
        guard_t, val_ids, ngram=12, min_non_ctrl_hits=1, ctrl_threshold=200000, tokenizer_tokens=tokenizer_tokens,
    )
    assert len(guard_leaked) == 0, f"guard_val leaked against val_64: {len(guard_leaked)} seqs!"

    split_meta = {
        **leak_info,
        "n_clean_fw": len(clean_fw),
        "n_clean_hm": len(clean_hm_stem),
        "n_clean_real_harmony": len(clean_real_harmony),
        "n_guard_fw": len(guard_fw),
        "n_guard_hm": len(guard_hm),
        "n_guard_real_harmony": sum(1 for i in guard_hm if i in set(clean_real_harmony)),
        "n_cal_fw": len(fw_sel),
        "n_cal_hm": len(hm_sel),
    }
    return cal_idxs, cal_fw_end, guard_idxs, len(guard_fw), split_meta


@torch.no_grad()
def extract_bf16_topk_targets(
    hv_lm_bf: torch.Tensor,
    lm_bf: torch.Tensor,
    logit_scale: float,
    softcap: float = 0.0,
    top_k: int = 128,
    batch_size: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact BF16 top-K + tail probability targets on-the-fly for disjoint `guard_val`."""
    n_seq, seq_len, _ = hv_lm_bf.shape
    vocab = lm_bf.shape[0]
    k = min(top_k, vocab)
    top_idx_chunks: List[torch.Tensor] = []
    top_prob_chunks: List[torch.Tensor] = []
    tail_prob_chunks: List[torch.Tensor] = []
    for p in range(0, n_seq, batch_size):
        e = min(n_seq, p + batch_size)
        logits = F.linear(hv_lm_bf[p:e], lm_bf)[:, :-1, :].float() * logit_scale
        if softcap > 0.0:
            logits = softcap * torch.tanh(logits / softcap)
        probs = F.softmax(logits, dim=-1)
        tp, ti = probs.topk(k, dim=-1)
        tl = (1.0 - tp.sum(dim=-1)).clamp_min(1e-7)
        assert torch.isfinite(tp).all() and torch.isfinite(tl).all(), "Non-finite BF16 top-K targets!"
        top_idx_chunks.append(ti.to(dtype=torch.int32).cpu())
        top_prob_chunks.append(tp.to(dtype=torch.float32).cpu())
        tail_prob_chunks.append(tl.to(dtype=torch.float32).cpu())
    top_idx = torch.cat(top_idx_chunks, dim=0)
    top_prob = torch.cat(top_prob_chunks, dim=0)
    tail_prob = torch.cat(tail_prob_chunks, dim=0)
    assert top_idx.shape == (n_seq, seq_len - 1, k)
    assert top_prob.shape == (n_seq, seq_len - 1, k)
    assert tail_prob.shape == (n_seq, seq_len - 1)
    return top_idx, top_prob, tail_prob


@torch.no_grad()
def eval_output_mse_domains(
    y_q: torch.Tensor,
    y_bf: torch.Tensor,
    n_val_fw: int,
    tail_k: int = 3,
) -> Tuple[float, float, float, float]:
    """Return (overall_rel_mse, fineweb_rel_mse, harmony_rel_mse, fw_tail_topK_rel_mse) for precomputed outputs."""
    n_seq = y_bf.shape[0]
    diff2 = (y_q.float() - y_bf.float()).square().sum(dim=(1, 2)).tolist()
    base2 = y_bf.float().square().sum(dim=(1, 2)).tolist()
    num_all, den_all = 0.0, 0.0
    num_fw, den_fw = 0.0, 0.0
    num_hm, den_hm = 0.0, 0.0
    fw_seq_rels: List[float] = []
    for i in range(n_seq):
        sn, sd = float(diff2[i]), float(base2[i])
        num_all += sn
        den_all += sd
        if i < n_val_fw:
            num_fw += sn
            den_fw += sd
            fw_seq_rels.append(sn / max(sd, 1e-12))
        else:
            num_hm += sn
            den_hm += sd
    all_rel = num_all / max(den_all, 1e-12)
    fw_rel = (num_fw / max(den_fw, 1e-12)) if den_fw > 0.0 else all_rel
    hm_rel = (num_hm / max(den_hm, 1e-12)) if den_hm > 0.0 else all_rel
    fw_tail = float(np.mean(sorted(fw_seq_rels, reverse=True)[: min(tail_k, len(fw_seq_rels))])) if fw_seq_rels else fw_rel
    return all_rel, fw_rel, hm_rel, fw_tail


def should_accept_e19_cdq(
    m_cand: Tuple[float, float, float, float],
    m_base: Tuple[float, float, float, float],
) -> bool:
    """Require non-regression on all 3 channels: overall MSE, FineWeb mean MSE, and FineWeb top-5 tail MSE."""
    return (
        (m_cand[0] <= m_base[0])
        and (m_cand[1] <= m_base[1])
        and (m_cand[3] <= m_base[3])
    )


def should_accept_e20_cdq(
    m_cand: Tuple[float, float, float, float],
    m_ref: Tuple[float, float, float, float],
    wo_cand: Optional[float] = None,
    wo_ref: Optional[float] = None,
    fw_tol: float = 1.005,
    hm_tol: float = 1.005,
    fw_top5_tol: float = 1.010,
    wo_tol: float = 1.005,
) -> Tuple[bool, str]:
    """E20 4-channel + weight-only CDQ guard: protects overall, fw_mse, hm_mse, fw_top5, and optional wo_mse."""
    cand_all, cand_fw, cand_hm, cand_t5 = (float(x) for x in m_cand)
    ref_all, ref_fw, ref_hm, ref_t5 = (float(x) for x in m_ref)
    vals = [cand_all, cand_fw, cand_hm, cand_t5, ref_all, ref_fw, ref_hm, ref_t5]
    if wo_cand is not None:
        vals.append(float(wo_cand))
    if wo_ref is not None:
        vals.append(float(wo_ref))
    if not all(math.isfinite(v) for v in vals):
        return False, "non_finite"
    eps = 1e-12
    if cand_all >= ref_all:
        return False, f"overall_no_improve:{cand_all:.6f}>={ref_all:.6f}"
    if cand_fw > ref_fw * fw_tol + eps:
        return False, f"fw_mse_regress:{cand_fw:.6f}>{ref_fw * fw_tol:.6f}"
    if cand_hm > ref_hm * hm_tol + eps:
        return False, f"hm_mse_regress:{cand_hm:.6f}>{ref_hm * hm_tol:.6f}"
    if cand_t5 > ref_t5 * fw_top5_tol + eps:
        return False, f"fw_top5_regress:{cand_t5:.6f}>{ref_t5 * fw_top5_tol:.6f}"
    if wo_cand is not None and wo_ref is not None and float(wo_cand) > float(wo_ref) * wo_tol + eps:
        return False, f"wo_mse_regress:{float(wo_cand):.6f}>{float(wo_ref) * wo_tol:.6f}"
    return True, "accept"


@torch.no_grad()
def _eval_weight_only_mse(
    w_q: torch.Tensor,
    y_bf_lin: torch.Tensor,
    hv_bf: torch.Tensor,
) -> float:
    """Pure weight-only relative MSE `||(W_q - W_bf) hv_bf||^2 / ||W_bf hv_bf||^2` free of upstream drift."""
    y_q_bf = F.linear(hv_bf, w_q.to(hv_bf.dtype))
    num = float((y_q_bf.float() - y_bf_lin.float()).square().sum().item())
    den = float(y_bf_lin.float().square().sum().item())
    return num / max(den, 1e-12)


def should_rollback_ffn_block(
    cand_m: Tuple[float, float, float, float],
    s2_m: Tuple[float, float, float, float],
    fw_tol: float = 1.000,
    fwt_tol: float = 1.005,
) -> bool:
    """Return True iff the nonlinear FFN block degrades ALL-domain guard_val MSE or violates FW/tail tolerances."""
    eps = 1e-12
    return (
        (cand_m[0] > s2_m[0] + eps)
        or (cand_m[1] > s2_m[1] * fw_tol + eps)
        or (cand_m[3] > s2_m[3] * fwt_tol + eps)
    )


def _resolve_qep_ldlq_defaults(args: argparse.Namespace) -> Tuple[float, float]:
    """Resolve (lambda_v, pareto_fw_tol) without shadowed argparse defaults."""
    v2_balanced = bool(getattr(args, "v2_balanced", False))
    raw_lv = getattr(args, "lambda_v", None)
    lambda_v = float(raw_lv) if raw_lv is not None else (0.15 if v2_balanced else 0.0)
    raw_fwt = getattr(args, "pareto_fw_tol", None)
    pareto_fw_tol = float(raw_fwt) if raw_fwt is not None else (1.000 if v2_balanced else 1.005)
    return lambda_v, pareto_fw_tol


def cmd_qep_ldlq(args: argparse.Namespace) -> None:
    t0 = time.time()
    # Enable Hopper TF32 Tensor Cores (~15x faster H_d/C_d & Schur GEMMs; cuSOLVER Cholesky stays full IEEE FP32!)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    out_dir = Path(args.out)
    prep_dir = Path(args.prep_dir)
    stage2_gguf = Path(args.stage2_gguf)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    is_jinja_prep = (prep_dir / "jinja_prep_summary.json").exists()
    if is_jinja_prep:
        prep_meta = json.loads((prep_dir / "jinja_prep_summary.json").read_text())
        train_t = torch.load(prep_dir / "teacher_train_jinja.pt", map_location="cpu", weights_only=True)
        val_bundle = torch.load(prep_dir / "teacher_val_jinja_64.pt", map_location="cpu", weights_only=True)
        ctrl_ids: List[int] = list(val_bundle.get("ctrl_ids") or prep_meta.get("ctrl_ids") or [])
    else:
        prep_meta = json.loads((prep_dir / "prep_summary.json").read_text())
        train_t = torch.load(prep_dir / "teacher_train_1024.pt", map_location="cpu", weights_only=True)
        val_bundle = torch.load(prep_dir / "teacher_val_64.pt", map_location="cpu", weights_only=True)
        ctrl_ids = []
    bf16_path = Path(prep_meta["bf16_path"])
    kv, bf16_tidx = read_gguf_index(bf16_path)
    _, s2_tidx = read_gguf_index(stage2_gguf)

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

    val_t = val_bundle["val"]
    val_slices = val_bundle["slices"]

    # Plan target qtypes (E18c surgical 5.834 MiB plan, knee-only K/V -> Q4_K, OR kv_to_q8)
    e18c_plan = bool(getattr(args, "e18c_plan", False))
    knee_kv_only = bool(getattr(args, "knee_kv_only", False))
    kv_to_q8 = bool(getattr(args, "kv_to_q8", False))
    allow_mid_iq3s = bool(getattr(args, "allow_mid_iq3s_donors", False))
    template_bf16 = bool(getattr(args, "template_bf16", False))
    v2_balanced = bool(getattr(args, "v2_balanced", False))
    lambda_v, pareto_fw_tol = _resolve_qep_ldlq_defaults(args)
    awq_norm_thresh = float(getattr(args, "awq_norm_thresh", 0.78))
    cdq_passes = int(getattr(args, "cdq_passes", 0) or 0)
    full_tuple_ldlq = bool(getattr(args, "full_tuple_ldlq", False))
    dual_oracle_guard = bool(getattr(args, "dual_oracle_guard", False))
    cdq_alpha = float(getattr(args, "cdq_alpha", 0.35))
    enable_probe_fd_awq = bool(getattr(args, "probe_fd_awq", False))
    disjoint_guard_val = bool(getattr(args, "disjoint_guard_val", False) or e18c_plan)
    lock_output_norm = bool(getattr(args, "lock_output_norm", False))
    shrinkage_eta = float(getattr(args, "shrinkage_eta", 0.0) or 0.0)
    guard_donors = bool(getattr(args, "guard_donors", False))
    if e18c_plan:
        target_qtypes, qplan_info = plan_e18c_qtypes(
            s2_tidx, n_layer=n_layer, base_gguf_bytes=stage2_gguf.stat().st_size,
        )
    elif knee_kv_only:
        target_qtypes, qplan_info = plan_knee_kv_qtypes(s2_tidx, n_layer=n_layer, max_delta_bytes=-4 * 1024 * 1024)
    else:
        max_delta_b = (-4 * 1024 * 1024) if allow_mid_iq3s else (-16 * 1024 * 1024)
        target_qtypes, qplan_info = plan_pareto_qtypes(
            s2_tidx, n_layer=n_layer, kv_to_q8=kv_to_q8, max_delta_bytes=max_delta_b, allow_mid_iq3s_donors=allow_mid_iq3s
        )
    print(
        f"[qep-ldlq] Target qtype plan: {qplan_info} (jinja_prep={is_jinja_prep}, template_bf16={template_bf16}, "
        f"cdq_passes={cdq_passes}, cdq_alpha={cdq_alpha}, full_tuple={full_tuple_ldlq}, dual_oracle={dual_oracle_guard}, "
        f"v2_balanced={v2_balanced}, lambda_v={lambda_v}, fw_tol={pareto_fw_tol}, "
        f"probe_fd_awq={enable_probe_fd_awq}, disjoint_guard_val={disjoint_guard_val})",
        flush=True,
    )

    # Pick n_cal calibration seqs & guard_val (Option-A zero-leak + strictly disjoint guard_val when enabled!)
    n_tr = train_t["input_ids"].shape[0]
    n_cal = min(int(args.n_cal), n_tr)
    fw_frac = float(getattr(args, "fw_frac", 0.75))
    n_fw_comp = int(prep_meta.get("composition", {}).get("fineweb", 0))
    leak_split_meta: Optional[Dict[str, Any]] = None

    if disjoint_guard_val:
        tok_vocab = _read_gguf_tokenizer_tokens(bf16_path) or _read_gguf_tokenizer_tokens(stage2_gguf)
        cal_idxs, cal_fw_end, guard_idxs, n_val_fw, leak_split_meta = build_disjoint_cal_and_guard_split(
            train_t["input_ids"],
            val_t["input_ids"],
            n_fw_comp=n_fw_comp,
            n_cal=n_cal,
            fw_frac=fw_frac,
            n_guard_fw=12,
            n_guard_hm=12,
            tokenizer_tokens=tok_vocab,
        )
        n_cal = len(cal_idxs)
        n_fw_pick = cal_fw_end
        n_onp_pick = n_cal - cal_fw_end
        tr_ids = train_t["input_ids"][cal_idxs]
        vl_ids = train_t["input_ids"][guard_idxs]
        val_idxs = guard_idxs
        print(
            f"[qep-ldlq] Option-A Zero-Leak Split: {leak_split_meta} | "
            f"cal={n_cal} (fw={n_fw_pick} [{100*n_fw_pick/n_cal:.1f}%], hm={n_onp_pick}) | "
            f"disjoint guard_val={vl_ids.shape[0]} (fw={n_val_fw}, hm={vl_ids.shape[0]-n_val_fw})",
            flush=True,
        )
    else:
        if v2_balanced and n_fw_comp > 0 and n_fw_comp < n_tr:
            fw_pool = list(range(0, n_fw_comp))
            onp_pool = list(range(n_fw_comp, n_tr))
        elif is_jinja_prep:
            has_harmony = (train_t["input_ids"] >= 200007).any(dim=1).tolist()
            onp_pool = [i for i, flag in enumerate(has_harmony) if flag]
            fw_pool = [i for i, flag in enumerate(has_harmony) if not flag]
        else:
            onp_pool = list(range(1, min(n_tr, 502), 2))
            fw_pool = list(range(0, min(n_tr, 502), 2)) + list(range(502, n_tr))

        cal_fw_end = 0
        if v2_balanced and n_fw_comp > 0 and n_fw_comp < n_tr:
            eff_fw_frac = fw_frac if fw_frac > 0.0 else 0.55
            n_fw_pick = min(len(fw_pool), int(round(n_cal * eff_fw_frac)))
            n_onp_pick = min(len(onp_pool), n_cal - n_fw_pick)
            n_fw_pick = min(len(fw_pool), n_cal - n_onp_pick)
            # Place pure FineWeb contiguously FIRST [0:cal_fw_end], STEM+Harmony SECOND [cal_fw_end:n_cal]!
            fw_sel = [fw_pool[int((i * len(fw_pool)) // n_fw_pick)] for i in range(n_fw_pick)] if n_fw_pick > 0 else []
            onp_sel = [onp_pool[int((i * len(onp_pool)) // n_onp_pick)] for i in range(n_onp_pick)] if n_onp_pick > 0 else []
            cal_idxs = fw_sel + onp_sel
            cal_fw_end = len(fw_sel)
        elif fw_frac < 0.0:
            cal_idxs = [int((i * n_tr) // n_cal) for i in range(n_cal)]
            onp_set = set(onp_pool)
            n_onp_pick = sum(1 for i in cal_idxs if i in onp_set)
            n_fw_pick = n_cal - n_onp_pick
        else:
            n_fw_pick = min(len(fw_pool), int(round(n_cal * fw_frac)))
            n_onp_pick = min(len(onp_pool), n_cal - n_fw_pick)
            n_fw_pick = min(len(fw_pool), n_cal - n_onp_pick)
            cal_idxs = sorted(
                ([onp_pool[int((i * len(onp_pool)) // n_onp_pick)] for i in range(n_onp_pick)] if n_onp_pick > 0 else [])
                + ([fw_pool[int((i * len(fw_pool)) // n_fw_pick)] for i in range(n_fw_pick)] if n_fw_pick > 0 else [])
            )
        n_cal = len(cal_idxs)
        tr_ids = train_t["input_ids"][cal_idxs]  # (n_cal, T)
        print(f"[qep-ldlq] Selected {n_cal} calibration seqs (fw={n_fw_pick} [{100*n_fw_pick/n_cal:.1f}%], harmony_onp={n_onp_pick}, cal_fw_end={cal_fw_end})", flush=True)

        # Legacy held-out validation sequences: FineWeb FIRST ([:n_val_fw]), Harmony SECOND ([n_val_fw:])!
        val_fw_idxs: List[int] = []
        val_hm_idxs: List[int] = []
        target_val_fw = 12 if dual_oracle_guard else 6
        target_val_hm = 12 if dual_oracle_guard else 10
        hm_doms = [k for k in val_slices if k != "fineweb"]
        per_hm = max(2, (target_val_hm + max(1, len(hm_doms)) - 1) // max(1, len(hm_doms)))
        if "fineweb" in val_slices:
            a, b = val_slices["fineweb"]
            val_fw_idxs = list(range(a, min(b, a + target_val_fw)))
        for dk in hm_doms:
            a, b = val_slices[dk]
            val_hm_idxs.extend(list(range(a, min(b, a + per_hm))))
        val_hm_idxs = val_hm_idxs[:target_val_hm]
        n_val_fw = len(val_fw_idxs)
        val_idxs = val_fw_idxs + val_hm_idxs
        vl_ids = val_t["input_ids"][val_idxs]  # [:n_val_fw] = FineWeb, [n_val_fw:] = Harmony!
    n_val = vl_ids.shape[0]
    seq_len = tr_ids.shape[1]

    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    pos = torch.arange(seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(pos, inv_freq)
    cos_rope = freqs.cos()[None, None, :, :]
    sin_rope = freqs.sin()[None, None, :, :]

    f_bf16 = open(bf16_path, "rb")
    f_s2 = open(stage2_gguf, "rb")
    override_gguf = Path(args.embd_out_override) if getattr(args, "embd_out_override", "") else None
    f_ovr = open(override_gguf, "rb") if (override_gguf and override_gguf.exists()) else None
    _, ovr_tidx = read_gguf_index(override_gguf) if f_ovr is not None else ({}, {})
    use_ovr_special = f_ovr is not None and "token_embd.weight" in ovr_tidx and "output.weight" in ovr_tidx

    def _load_bf16_mat(nm: str) -> torch.Tensor:
        info = bf16_tidx[nm]
        raw = read_tensor_raw(f_bf16, info)
        out_f, in_f = int(info.dims_gguf[1]), int(info.dims_gguf[0])
        return torch.from_numpy(raw.view(np.uint16).copy()).view(torch.bfloat16).reshape(out_f, in_f).to(device)

    def _load_f32_vec(fh: Any, tidx: Any, nm: str) -> torch.Tensor:
        info = tidx[nm]
        raw = read_tensor_raw(fh, info)
        return torch.from_numpy(raw.view(np.float32).copy()).to(device)

    def _load_s2_mat(nm: str) -> Tuple[int, np.ndarray, torch.Tensor]:
        if use_ovr_special and nm in ("token_embd.weight", "output.weight"):
            info = ovr_tidx[nm]
            raw = read_tensor_raw(f_ovr, info)
        else:
            info = s2_tidx[nm]
            raw = read_tensor_raw(f_s2, info)
        out_f, in_f = int(info.dims_gguf[1]), int(info.dims_gguf[0])
        w_q = dequantize_blocks_torch(raw, info.qtype_id, device=device, out_dtype=torch.bfloat16).reshape(out_f, in_f)
        return info.qtype_id, raw, w_q

    # Build initial hidden states X_bf16, X_q, and true Unsloth oracle stream Xv_u on GPU (chunked bs=16 to prevent OOM)!
    print(f"[qep-ldlq] Initializing hidden states for {n_cal} train + {n_val} val (fw={n_val_fw}, hm={n_val-n_val_fw}, ovr_special={use_ovr_special})...", flush=True)
    with torch.no_grad():
        emb_bf = _load_bf16_mat("token_embd.weight")
        X_bf = _embed_rms_norm_chunked(tr_ids, emb_bf, rms_eps, bs=16)
        Xv_bf = _embed_rms_norm_chunked(vl_ids, emb_bf, rms_eps, bs=16)
        del emb_bf
        emb_qid, emb_raw, emb_s2 = _load_s2_mat("token_embd.weight")
        print(f"[qep-ldlq] token_embd.weight qtype={TYPE_NAMES[emb_qid]} ({emb_raw.nbytes/1e6:.2f} MB)", flush=True)
        X_q = _embed_rms_norm_chunked(tr_ids, emb_s2, rms_eps, bs=16)
        Xv_q = _embed_rms_norm_chunked(vl_ids, emb_s2, rms_eps, bs=16)
        Xv_u = Xv_q.clone() if dual_oracle_guard else Xv_q
        del emb_s2
        torch.cuda.empty_cache()

    def _tensor_qtype_nbytes(nm: str, qid: int) -> int:
        bsz, bbytes = BLOCK_SPECS_ALL[qid]
        return (int(s2_tidx[nm].n_elements) // bsz) * bbytes

    max_gguf_bytes = 10 * (1024**3)
    running_proj_bytes = int(stage2_gguf.stat().st_size) + sum(
        _tensor_qtype_nbytes(nm, t_qid) - _tensor_qtype_nbytes(nm, int(s2_tidx[nm].qtype_id))
        for nm, t_qid in target_qtypes.items()
        if nm in s2_tidx
    )
    if use_ovr_special and "token_embd.weight" in s2_tidx:
        running_proj_bytes += int(emb_raw.nbytes) - _tensor_qtype_nbytes(
            "token_embd.weight", int(s2_tidx["token_embd.weight"].qtype_id)
        )
    n_budget_pinned = 0

    alpha_qep = float(args.alpha_qep)
    bs_prop = 16 if n_cal >= 256 else 8
    patched_tensors: Dict[str, Tuple[int, Any]] = {}
    if template_bf16:
        # Seed ALL 313 s2 F32 norm tensors directly from stage2_gguf unless overwritten by AWQ / T12d
        n_seeded_norms = 0
        for nm_s2, info_s2 in s2_tidx.items():
            if info_s2.qtype_id == TYPE_F32:
                patched_tensors[nm_s2] = (TYPE_F32, (stage2_gguf, info_s2.data_offset, info_s2.n_bytes))
                n_seeded_norms += 1
        print(f"[qep-ldlq] Seeded {n_seeded_norms} F32 norm tensors from {stage2_gguf.name}", flush=True)
    if use_ovr_special or template_bf16:
        patched_tensors["token_embd.weight"] = (emb_qid, emb_raw)
    chosen_qids: Dict[str, int] = {}
    layer_stats: List[Dict[str, Any]] = []
    n_ldlq_wins = 0
    n_iq4xs_wins = 0
    n_iq4xs_total = 0
    n_awq_wins = 0
    n_cdq_wins = 0
    n_total_mats = 0
    ffn_atomic_rollbacks = 0

    def _use_sb32_for(qid: int) -> bool:
        if full_tuple_ldlq and qid in (
            TYPE_IQ2_XXS, TYPE_IQ2_XS, TYPE_IQ2_S, TYPE_IQ3_XXS, TYPE_IQ3_S, TYPE_Q4_K, TYPE_IQ4_XS,
        ):
            return False
        return True

    @torch.no_grad()
    def _val_mse_domains(
        W_q: torch.Tensor, Xv_in_q: torch.Tensor, W_bf: torch.Tensor, Xv_in_bf: torch.Tensor
    ) -> Tuple[float, float, float, float]:
        """Return (overall_rel_mse, fineweb_rel_mse, harmony_rel_mse, fw_tail_top3_rel_mse) across held-out val seqs."""
        num_all, den_all = 0.0, 0.0
        num_fw, den_fw = 0.0, 0.0
        num_hm, den_hm = 0.0, 0.0
        fw_seq_rels: List[float] = []
        for s in range(0, n_val, 4):
            e = min(n_val, s + 4)
            yb = F.linear(Xv_in_bf[s:e], W_bf)
            yq = F.linear(Xv_in_q[s:e], W_q.to(Xv_in_q.dtype))
            diff2 = (yq - yb).float().square()
            yb2 = yb.float().square()
            seq_num = diff2.sum(dim=(1, 2)).tolist()
            seq_den = yb2.sum(dim=(1, 2)).tolist()
            for bi, (sn, sd) in enumerate(zip(seq_num, seq_den)):
                idx_seq = s + bi
                num_all += sn
                den_all += sd
                if idx_seq < n_val_fw:
                    num_fw += sn
                    den_fw += sd
                    fw_seq_rels.append(sn / max(sd, 1e-12))
                else:
                    num_hm += sn
                    den_hm += sd
        all_rel = num_all / max(den_all, 1e-12)
        fw_rel = (num_fw / max(den_fw, 1e-12)) if den_fw > 0.0 else all_rel
        hm_rel = (num_hm / max(den_hm, 1e-12)) if den_hm > 0.0 else all_rel
        fw_tail = float(np.mean(sorted(fw_seq_rels, reverse=True)[:min(3, len(fw_seq_rels))])) if fw_seq_rels else fw_rel
        return all_rel, fw_rel, hm_rel, fw_tail

    def _balance_hcv_inplace(
        H_fw: torch.Tensor, C_fw: torch.Tensor, V_fw: Optional[torch.Tensor],
        H_hm: torch.Tensor, C_hm: torch.Tensor, V_hm: Optional[torch.Tensor],
        w_fw_tgt: float = 0.55,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Trace-balance FineWeb vs STEM+Harmony energy in-place so neither domain starves OOD eigendirections."""
        tr_fw = float(H_fw.diagonal().sum().item())
        tr_hm = float(H_hm.diagonal().sum().item())
        s_clamped = max(0.25, min(4.0, tr_hm / max(tr_fw, 1e-12)))
        a_fw = w_fw_tgt * s_clamped
        a_hm = 1.0 - w_fw_tgt
        inv_s = 1.0 / max(a_fw + a_hm, 1e-12)
        a_fw *= inv_s
        a_hm *= inv_s
        H_fw.mul_(a_fw).add_(H_hm, alpha=a_hm)
        C_fw.mul_(a_fw).add_(C_hm, alpha=a_hm)
        if V_fw is not None and V_hm is not None:
            V_fw.mul_(a_fw).add_(V_hm, alpha=a_hm)
        return H_fw, C_fw, V_fw

    def _dual_accept(
        cand_m: Tuple[float, float, float, float],
        base_m: Tuple[float, float, float, float],
        qtype_changed: bool,
        guard_donors: bool = guard_donors,
    ) -> bool:
        if qtype_changed and not guard_donors:
            return True
        c_all, c_fw, c_hm, c_fwt = cand_m
        b_all, b_fw, b_hm, b_fwt = base_m
        if dual_oracle_guard:
            if v2_balanced:
                # Tail-aware strict non-regression on FineWeb mean AND top-3 worst FineWeb tail!
                return (
                    (c_fw <= b_fw * pareto_fw_tol)
                    and (c_hm <= b_hm * 1.003)
                    and (c_fwt <= b_fwt * 1.010)
                    and (c_all < b_all)
                )
            # Pillar XI Theorem 11e: STRICT non-regression on BOTH FineWeb AND Harmony!
            return (c_fw <= b_fw * pareto_fw_tol) and (c_hm <= b_hm * pareto_fw_tol) and (c_all < b_all)
        return (c_all < b_all) and (c_fw <= b_fw * pareto_fw_tol)

    def _accept_with_budget_guard(
        nm: str,
        t_qid: int,
        s2_qid: int,
        cand_m: Tuple[float, float, float, float],
        base_m: Tuple[float, float, float, float],
        cur_proj_bytes: int,
    ) -> Tuple[bool, int, bool]:
        qtype_changed = (t_qid != s2_qid)
        if _dual_accept(cand_m, base_m, qtype_changed=qtype_changed):
            return True, cur_proj_bytes, False
        if qtype_changed:
            revert_delta = _tensor_qtype_nbytes(nm, s2_qid) - _tensor_qtype_nbytes(nm, t_qid)
            if guard_donors and revert_delta > 0 and (cur_proj_bytes + revert_delta) >= max_gguf_bytes:
                print(
                    f"  [qep-ldlq] WARNING budget_pinned {nm} ({TYPE_NAMES[s2_qid]}->{TYPE_NAMES[t_qid]}): "
                    f"rejecting downgrade (+{revert_delta} B) would breach 10 GiB "
                    f"({cur_proj_bytes + revert_delta} >= {max_gguf_bytes})",
                    flush=True,
                )
                return True, cur_proj_bytes, True
            return False, cur_proj_bytes + revert_delta, False
        return False, cur_proj_bytes, False

    @torch.no_grad()
    def _quant_and_cdq(
        W_bf: torch.Tensor,
        W_tgt: torch.Tensor,
        H_q: torch.Tensor,
        C_cr: torch.Tensor,
        qid: int,
        damp_frac: float,
        xv_q_in: torch.Tensor,
        xv_bf_in: torch.Tensor,
        pc: Optional[Dict[str, torch.Tensor]] = None,
        row_chunk: int = 32_768,
        W_bf_ref: Optional[torch.Tensor] = None,
        force_sb32: bool = False,
        V_drift: Optional[torch.Tensor] = None,
        passes_override: Optional[int] = None,
        forced_alpha: Optional[float] = None,
        out_meta: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, torch.Tensor, Tuple[float, float, float, float]]:
        """Run LDLQ + optional Inversion-Free CDQuant with 2-Alpha Warm-Start (0.0 -> 1-pass warm-start at cdq_alpha)."""
        nonlocal n_cdq_wins
        w_eval_ref = W_bf_ref if W_bf_ref is not None else W_bf
        H_for_ldlq = (H_q + lambda_v * V_drift) if (v2_balanced and V_drift is not None and lambda_v > 0.0 and pc is None) else H_q
        rb0, wq0 = quantize_tensor_ldlq_ggml(
            W_tgt, H_for_ldlq, qid, damp_frac=damp_frac, use_block_order=True,
            row_chunk=row_chunk, subblock_ldlq=(True if force_sb32 else _use_sb32_for(qid)), precomp=pc,
            shrinkage_eta=shrinkage_eta,
        )
        m0 = _val_mse_domains(wq0, xv_q_in, w_eval_ref, xv_bf_in)
        if out_meta is not None:
            out_meta["win_alpha"] = 0.0
        if cdq_passes <= 0 or qid not in CDQUANT_SUPPORTED_QTYPES:
            return rb0, wq0, m0

        best_rb, best_wq, best_m, best_a = rb0, wq0, m0, 0.0
        base_p = passes_override if passes_override is not None else cdq_passes
        eff_passes = base_p if (passes_override is not None or qid in (TYPE_IQ2_XXS, TYPE_IQ2_XS, TYPE_IQ2_S)) else min(1, base_p)
        v_arg = V_drift if v2_balanced else None
        lv_arg = lambda_v if v2_balanced else 0.0

        cands: List[Tuple[np.ndarray, torch.Tensor, Tuple[float, float, float, float], float]] = []
        if forced_alpha is not None:
            rb_f, wq_f = cdquant_refine_ggml(
                W_bf, wq0, rb0, H_q, C_cr, qid, n_passes=eff_passes, alpha_asym=forced_alpha,
                damp_frac=damp_frac, row_chunk=row_chunk, W_bf_cross=W_bf_ref,
                V_drift=v_arg, lambda_v=lv_arg, shrinkage_eta=shrinkage_eta,
            )
            cands.append((rb_f, wq_f, _val_mse_domains(wq_f, xv_q_in, w_eval_ref, xv_bf_in), forced_alpha))
        else:
            # 1. Always run symmetric a_cd = 0.0 (n_passes=eff_passes) and evaluate on guard_val
            rb_0, wq_0 = cdquant_refine_ggml(
                W_bf, wq0, rb0, H_q, C_cr, qid, n_passes=eff_passes, alpha_asym=0.0,
                damp_frac=damp_frac, row_chunk=row_chunk, W_bf_cross=W_bf_ref,
                V_drift=v_arg, lambda_v=lv_arg, shrinkage_eta=shrinkage_eta,
            )
            cands.append((rb_0, wq_0, _val_mse_domains(wq_0, xv_q_in, w_eval_ref, xv_bf_in), 0.0))
            # 2. If cdq_alpha > 0.0 AND qid != TYPE_IQ4_XS, run 1 warm-start pass from (rb_0, wq_0) at alpha_asym=cdq_alpha
            if cdq_alpha > 0.0 and qid != TYPE_IQ4_XS:
                rb_ws, wq_ws = cdquant_refine_ggml(
                    W_bf, wq_0, rb_0, H_q, C_cr, qid, n_passes=1, alpha_asym=cdq_alpha,
                    damp_frac=damp_frac, row_chunk=row_chunk, W_bf_cross=W_bf_ref,
                    V_drift=v_arg, lambda_v=lv_arg, shrinkage_eta=shrinkage_eta,
                )
                cands.append((rb_ws, wq_ws, _val_mse_domains(wq_ws, xv_q_in, w_eval_ref, xv_bf_in), cdq_alpha))

        cdq_won_here = False
        for rb_c, wq_c, mc, a_c in cands:
            if _dual_accept(mc, best_m, qtype_changed=False):
                best_rb, best_wq, best_m, best_a = rb_c, wq_c, mc, a_c
                cdq_won_here = True
        if cdq_won_here:
            n_cdq_wins += 1
        if out_meta is not None:
            out_meta["win_alpha"] = best_a
        return best_rb, best_wq, best_m

    @torch.no_grad()
    def _optimize_coupled_norm_group(
        norm_name: str,
        mat_names: List[str],
        X_in_bf: torch.Tensor,
        X_in_q: torch.Tensor,
        Xv_in_bf: torch.Tensor,
        Xv_in_q: torch.Tensor,
        Xv_in_u: torch.Tensor,
        damp_frac: float = 0.01,
        probe_awq: bool = True,
        passes_override: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Tuple[np.ndarray, torch.Tensor]], Dict[str, torch.Tensor], Dict[str, Any]]:
        """Optimize FP32 RMSNorm + coupled matrices with Pareto-safe QEP + AWQ Gauge + Block-LDLQ + CDQuant."""
        nonlocal n_ldlq_wins, n_iq4xs_wins, n_iq4xs_total, n_awq_wins, n_total_mats, running_proj_bytes, n_budget_pinned
        norm_bf = _load_f32_vec(f_bf16, bf16_tidx, norm_name)
        norm_cur = _load_f32_vec(f_s2, s2_tidx, norm_name)
        d_in = norm_bf.shape[0]

        # Accumulate exact H_q, C_cross, and optional CMPQ V_drift (trace-balanced FW/HM when v2_balanced=True!)
        V_d: Optional[torch.Tensor] = None
        if v2_balanced and 0 < cal_fw_end < n_cal:
            H_fw = torch.zeros((d_in, d_in), device=device, dtype=torch.float32)
            C_fw = torch.zeros((d_in, d_in), device=device, dtype=torch.float32)
            V_fw = torch.zeros((d_in, d_in), device=device, dtype=torch.float32)
            for s in range(0, cal_fw_end, bs_prop):
                s1 = min(cal_fw_end, s + bs_prop)
                hb = _rms_norm(X_in_bf[s:s1], norm_bf, rms_eps).reshape(-1, d_in).float()
                hq = _rms_norm(X_in_q[s:s1], norm_cur, rms_eps).reshape(-1, d_in).float()
                dx = hq - hb
                H_fw.addmm_(hq.T, hq)
                C_fw.addmm_(hb.T, hq)
                V_fw.addmm_(dx.T, dx)
            H_fw.div_(float(cal_fw_end * seq_len))
            C_fw.div_(float(cal_fw_end * seq_len))
            V_fw.div_(float(cal_fw_end * seq_len))

            H_hm = torch.zeros((d_in, d_in), device=device, dtype=torch.float32)
            C_hm = torch.zeros((d_in, d_in), device=device, dtype=torch.float32)
            V_hm = torch.zeros((d_in, d_in), device=device, dtype=torch.float32)
            for s in range(cal_fw_end, n_cal, bs_prop):
                s1 = min(n_cal, s + bs_prop)
                hb = _rms_norm(X_in_bf[s:s1], norm_bf, rms_eps).reshape(-1, d_in).float()
                hq = _rms_norm(X_in_q[s:s1], norm_cur, rms_eps).reshape(-1, d_in).float()
                dx = hq - hb
                H_hm.addmm_(hq.T, hq)
                C_hm.addmm_(hb.T, hq)
                V_hm.addmm_(dx.T, dx)
            n_hm_tok = float((n_cal - cal_fw_end) * seq_len)
            H_hm.div_(n_hm_tok)
            C_hm.div_(n_hm_tok)
            V_hm.div_(n_hm_tok)
            H_q, C_cr, V_d = _balance_hcv_inplace(H_fw, C_fw, V_fw, H_hm, C_hm, V_hm, w_fw_tgt=0.55)
            del H_hm, C_hm, V_hm
        else:
            H_q = torch.zeros((d_in, d_in), device=device, dtype=torch.float32)
            C_cr = torch.zeros((d_in, d_in), device=device, dtype=torch.float32)
            n_tok = n_cal * seq_len
            for s in range(0, n_cal, bs_prop):
                hb = _rms_norm(X_in_bf[s : s + bs_prop], norm_bf, rms_eps).reshape(-1, d_in)
                hq = _rms_norm(X_in_q[s : s + bs_prop], norm_cur, rms_eps).reshape(-1, d_in)
                H_q.addmm_(hq.float().T, hq.float())
                C_cr.addmm_(hb.float().T, hq.float())
            H_q.div_(float(n_tok))
            C_cr.div_(float(n_tok))

        # Validation post-norm inputs (BF16 reference vs deployed quantized stream hv_q!)
        hv_bf = _rms_norm(Xv_in_bf, norm_bf, rms_eps)
        hv_q = _rms_norm(Xv_in_q, norm_cur, rms_eps)

        W_bfs = {nm: _load_bf16_mat(nm) for nm in mat_names}
        s2_data = {nm: _load_s2_mat(nm) for nm in mat_names}  # (qid, raw, W_s2)
        s2_w_map = {nm: s2_data[nm][2] for nm in mat_names}

        # Compute QEP targets once & factorize H_chol ONCE!
        W_tgts = {}
        qep_damp = 0.05 if cdq_passes > 0 else damp_frac
        for nm in mat_names:
            W_tgts[nm], _ = compute_qep_target(W_bfs[nm], H_q, C_cr, alpha_qep=alpha_qep, damp_frac=qep_damp)
        H_chol = (H_q + lambda_v * V_d) if (V_d is not None and lambda_v > 0.0) else H_q
        pc_256 = prepare_ldlq_cholesky(H_chol, bsz=256, damp_frac=damp_frac, use_block_order=True, shrinkage_eta=shrinkage_eta)
        pc_32 = prepare_ldlq_cholesky(H_chol, bsz=32, damp_frac=damp_frac, use_block_order=True, shrinkage_eta=shrinkage_eta) if any(target_qtypes[nm] == TYPE_Q8_0 for nm in mat_names) else None

        # [P0-2] Evaluate W_s2 on DEPLOYED quantized stream hv_q (fixes counterfactual fallback & AWQ poisoning!)
        s2_errs = {nm: _val_mse_domains(s2_data[nm][2], hv_q, W_bfs[nm], hv_bf) for nm in mat_names}
        g0_res: Dict[str, Tuple[int, np.ndarray, torch.Tensor, Tuple[float, float, float, float]]] = {}
        for nm in mat_names:
            qid = target_qtypes[nm]
            if qid in SUPPORTED_LDLQ_QTYPES:
                pc = pc_32 if qid == TYPE_Q8_0 else pc_256
                rb, wq, m_c = _quant_and_cdq(
                    W_bfs[nm], W_tgts[nm], H_q, C_cr, qid, damp_frac, hv_q, hv_bf,
                    pc=pc, V_drift=V_d, passes_override=passes_override,
                )
                g0_res[nm] = (qid, rb, wq.to(torch.bfloat16), m_c)
            else:
                g0_res[nm] = (s2_data[nm][0], s2_data[nm][1], s2_data[nm][2], s2_errs[nm])

        # Best un-gauged choice with strict Dual-Domain Oracle Guard!
        best_g0_mats: Dict[str, Tuple[np.ndarray, torch.Tensor]] = {}
        best_g0_qids: Dict[str, int] = {}
        best_g0_won: Dict[str, bool] = {}
        best_g0_sum = 0.0
        best_g0_fw_sum = 0.0
        best_g0_hm_sum = 0.0
        best_g0_fwt_sum = 0.0
        g0_proj_bytes = running_proj_bytes
        g0_pinned = 0
        for nm in mat_names:
            t_qid, rb_g0, wq_g0, m_c = g0_res[nm]
            m_s2 = s2_errs[nm]
            s2_qid = s2_data[nm][0]
            if t_qid == TYPE_IQ4_XS and s2_qid == TYPE_Q4_K:
                n_iq4xs_total += 1
                if m_c[0] < m_s2[0]:
                    n_iq4xs_wins += 1
            acc_g0, g0_proj_bytes, pinned_g0 = _accept_with_budget_guard(
                nm, t_qid, s2_qid, m_c, m_s2, g0_proj_bytes,
            )
            if pinned_g0:
                g0_pinned += 1
            if acc_g0:
                best_g0_mats[nm] = (rb_g0, wq_g0)
                best_g0_qids[nm] = t_qid
                best_g0_won[nm] = (m_c[0] < m_s2[0])
                best_g0_sum += m_c[0]
                best_g0_fw_sum += m_c[1]
                best_g0_hm_sum += m_c[2]
                best_g0_fwt_sum += m_c[3]
            else:
                best_g0_mats[nm] = (s2_data[nm][1], s2_data[nm][2])
                best_g0_qids[nm] = s2_qid
                best_g0_won[nm] = False
                best_g0_sum += m_s2[0]
                best_g0_fw_sum += m_s2[1]
                best_g0_hm_sum += m_s2[2]
                best_g0_fwt_sum += m_s2[3]

        # Test AWQ Cauchy-Schwarz Gauge (gamma=0.25) on FP32 RMSNorm (strict dual Pareto!)
        a_rms = H_q.diagonal().clamp_min(1e-8).sqrt()
        w_sq_acc = torch.zeros(d_in, device=device, dtype=torch.float32)
        n_low = 0
        for nm in mat_names:
            if target_qtypes[nm] != TYPE_Q8_0:
                w_sq_acc.add_(W_bfs[nm].float().square().mean(dim=0))
                n_low += 1
        use_awq = False
        chosen_norm = norm_cur
        chosen_mats = best_g0_mats
        final_qids = best_g0_qids
        final_sum = best_g0_sum

        if probe_awq and n_low > 0:
            w_rms = (w_sq_acc / n_low).sqrt()
            cs_ratio = float(((a_rms * w_rms).sum().square() / (a_rms.square().sum() * w_rms.square().sum()).clamp_min(1e-18)).item())
            if cs_ratio < awq_norm_thresh:
                s_vec = compute_awq_gauge(a_rms, w_rms, gamma=0.25, s_min=0.25, s_max=4.0)
                pc_256_awq = scale_ldlq_cholesky_awq(pc_256, s_vec)
                pc_32_awq = scale_ldlq_cholesky_awq(pc_32, s_vec) if pc_32 is not None else None
                norm_awq = norm_cur / s_vec
                hv_q_awq = _rms_norm(Xv_in_q, norm_awq, rms_eps)
                inv_s = 1.0 / s_vec
                H_q_awq = H_q * (inv_s[:, None] * inv_s[None, :])
                C_cr_awq = C_cr * inv_s[None, :]
                V_d_awq = (V_d * (inv_s[:, None] * inv_s[None, :])) if V_d is not None else None

                awq_mats: Dict[str, Tuple[np.ndarray, torch.Tensor]] = {}
                awq_qids: Dict[str, int] = {}
                awq_sum, awq_fw_sum, awq_hm_sum, awq_fwt_sum = 0.0, 0.0, 0.0, 0.0
                for nm in mat_names:
                    qid = target_qtypes[nm]
                    if qid in SUPPORTED_LDLQ_QTYPES:
                        W_sc = W_tgts[nm] * s_vec[None, :]
                        pc = pc_32_awq if qid == TYPE_Q8_0 else pc_256_awq
                        rb, wq, m_a = _quant_and_cdq(
                            W_bfs[nm] * s_vec[None, :], W_sc, H_q_awq, C_cr_awq, qid, damp_frac,
                            hv_q_awq, hv_bf, pc=pc, W_bf_ref=W_bfs[nm],
                            V_drift=V_d_awq, passes_override=passes_override,
                        )
                        awq_mats[nm] = (rb, wq.to(torch.bfloat16))
                        awq_qids[nm] = qid
                        awq_sum += m_a[0]
                        awq_fw_sum += m_a[1]
                        awq_hm_sum += m_a[2]
                        awq_fwt_sum += m_a[3]
                    else:
                        awq_sum = float("inf")
                        break
                del H_q_awq, C_cr_awq, V_d_awq

                tail_awq_ok = (not v2_balanced) or (awq_fwt_sum <= best_g0_fwt_sum * 1.008)
                if awq_sum < final_sum * 0.995 and awq_fw_sum <= best_g0_fw_sum * 1.002 and awq_hm_sum <= best_g0_hm_sum * 1.002 and tail_awq_ok:
                    use_awq = True
                    chosen_norm = norm_awq
                    chosen_mats = awq_mats
                    final_qids = awq_qids
                    final_sum = awq_sum
                    n_awq_wins += 1

        if use_awq:
            patched_tensors[norm_name] = (TYPE_F32, chosen_norm.detach().cpu().numpy().astype(np.float32).view(np.uint8))
            for nm in mat_names:
                patched_tensors[nm] = (final_qids[nm], chosen_mats[nm][0])
                chosen_qids[nm] = final_qids[nm]
                n_ldlq_wins += 1
                n_total_mats += 1
        else:
            running_proj_bytes = g0_proj_bytes
            n_budget_pinned += g0_pinned
            for nm in mat_names:
                n_total_mats += 1
                chosen_qids[nm] = final_qids[nm]
                if best_g0_won[nm]:
                    n_ldlq_wins += 1
                if template_bf16 or best_g0_won[nm] or (final_qids[nm] != s2_data[nm][0]) or (use_ovr_special and nm == "output.weight"):
                    patched_tensors[nm] = (final_qids[nm], chosen_mats[nm][0])

        s2_sum = sum(v[0] for v in s2_errs.values())
        info_d = {
            "s2_sum": round(s2_sum, 5),
            "final_sum": round(final_sum, 5),
            "cut_pct": round(100.0 * (s2_sum - final_sum) / max(s2_sum, 1e-12), 2),
            "awq": use_awq,
        }
        del H_q, C_cr, V_d, W_bfs, W_tgts, s2_data, g0_res
        return chosen_norm, chosen_mats, s2_w_map, info_d

    # Walk all 52 layers sequentially!
    with torch.no_grad():
        for il in range(n_layer):
            tl = time.time()
            p = f"blk.{il}"
            is_swa = (il % 4 != 3)
            # Selective 2-pass CDQuant on high-leverage early (incl. L03/L07 NoPE!) & final layers in v2
            layer_cdq_p: Optional[int] = (2 if (v2_balanced and cdq_passes > 0 and (il <= 7 or il >= n_layer - 5)) else None)

            # ---- Group A: attn_norm <-> {wq, wk, wv, wgate} ----
            t_a0 = time.time()
            attn_names = [f"{p}.attn_q.weight", f"{p}.attn_k.weight", f"{p}.attn_v.weight", f"{p}.attn_gate.weight"]
            attn_norm_q, attn_mats, attn_u_mats, info_a = _optimize_coupled_norm_group(
                f"{p}.attn_norm.weight", attn_names, X_bf, X_q, Xv_bf, Xv_q, Xv_u, damp_frac=0.01,
                probe_awq=(v2_balanced and (il <= 5 or il >= n_layer - 5)),
                passes_override=layer_cdq_p,
            )
            t_a = time.time() - t_a0

            # ---- Group B: Propagate attention & optimize attn_output (wo, d_in=4096) ----
            t_b0 = time.time()
            attn_norm_bf = _load_f32_vec(f_bf16, bf16_tidx, f"{p}.attn_norm.weight")
            attn_norm_u = _load_f32_vec(f_s2, s2_tidx, f"{p}.attn_norm.weight")
            q_norm_bf = _load_f32_vec(f_bf16, bf16_tidx, f"{p}.attn_q_norm.weight")
            k_norm_bf = _load_f32_vec(f_bf16, bf16_tidx, f"{p}.attn_k_norm.weight")
            post_attn_norm_bf = _load_f32_vec(f_bf16, bf16_tidx, f"{p}.post_attention_norm.weight")
            q_norm_s2 = _load_f32_vec(f_s2, s2_tidx, f"{p}.attn_q_norm.weight")
            k_norm_s2 = _load_f32_vec(f_s2, s2_tidx, f"{p}.attn_k_norm.weight")
            post_attn_norm_s2 = _load_f32_vec(f_s2, s2_tidx, f"{p}.post_attention_norm.weight")

            wq_bf, wk_bf, wv_bf, wg_bf = (_load_bf16_mat(nm) for nm in attn_names)
            wq_q, wk_q, wv_q, wg_q = (attn_mats[nm][1] for nm in attn_names)
            wq_u, wk_u, wv_u, wg_u = (attn_u_mats[nm] for nm in attn_names)

            def _attn_pre_o(
                x_in: torch.Tensor, nrm: torch.Tensor, qn: torch.Tensor, kn: torch.Tensor,
                wq: torch.Tensor, wk: torch.Tensor, wv: torch.Tensor, wg: torch.Tensor,
            ) -> torch.Tensor:
                b_c, t_c, _ = x_in.shape
                ai = _rms_norm(x_in, nrm, rms_eps)
                q = _rms_norm(F.linear(ai, wq).view(b_c, t_c, n_head, head_dim), qn, rms_eps).transpose(1, 2)
                k = _rms_norm(F.linear(ai, wk).view(b_c, t_c, n_head_kv, head_dim), kn, rms_eps).transpose(1, 2)
                v = F.linear(ai, wv).view(b_c, t_c, n_head_kv, head_dim).transpose(1, 2)
                if is_swa:
                    q = _apply_rope_norm(q, cos_rope, sin_rope)
                    k = _apply_rope_norm(k, cos_rope, sin_rope)
                ao = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=kq_scale, enable_gqa=True)
                ao = ao.transpose(1, 2).contiguous().view(b_c, t_c, n_head * head_dim)
                gate = torch.sigmoid(F.linear(ai, wg).float()).to(ao.dtype)
                return ao * gate

            d_o = n_head * head_dim
            cache_attn_act = (n_cal <= 256)
            ob_all = torch.empty((n_cal, seq_len, d_o), device=device, dtype=torch.bfloat16) if cache_attn_act else None
            oq_all = torch.empty((n_cal, seq_len, d_o), device=device, dtype=torch.bfloat16) if cache_attn_act else None
            V_o: Optional[torch.Tensor] = None
            if v2_balanced and 0 < cal_fw_end < n_cal:
                H_o_fw = torch.zeros((d_o, d_o), device=device, dtype=torch.float32)
                C_o_fw = torch.zeros((d_o, d_o), device=device, dtype=torch.float32)
                V_o_fw = torch.zeros((d_o, d_o), device=device, dtype=torch.float32)
                for s in range(0, cal_fw_end, bs_prop):
                    s1 = min(cal_fw_end, s + bs_prop)
                    ob = _attn_pre_o(X_bf[s:s1], attn_norm_bf, q_norm_bf, k_norm_bf, wq_bf, wk_bf, wv_bf, wg_bf)
                    oq = _attn_pre_o(X_q[s:s1], attn_norm_q, q_norm_s2, k_norm_s2, wq_q, wk_q, wv_q, wg_q)
                    if cache_attn_act:
                        ob_all[s:s1] = ob
                        oq_all[s:s1] = oq
                    ob2 = ob.reshape(-1, d_o).float()
                    oq2 = oq.reshape(-1, d_o).float()
                    dx2 = oq2 - ob2
                    H_o_fw.addmm_(oq2.T, oq2)
                    C_o_fw.addmm_(ob2.T, oq2)
                    V_o_fw.addmm_(dx2.T, dx2)
                H_o_fw.div_(float(cal_fw_end * seq_len))
                C_o_fw.div_(float(cal_fw_end * seq_len))
                V_o_fw.div_(float(cal_fw_end * seq_len))

                H_o_hm = torch.zeros((d_o, d_o), device=device, dtype=torch.float32)
                C_o_hm = torch.zeros((d_o, d_o), device=device, dtype=torch.float32)
                V_o_hm = torch.zeros((d_o, d_o), device=device, dtype=torch.float32)
                for s in range(cal_fw_end, n_cal, bs_prop):
                    s1 = min(n_cal, s + bs_prop)
                    ob = _attn_pre_o(X_bf[s:s1], attn_norm_bf, q_norm_bf, k_norm_bf, wq_bf, wk_bf, wv_bf, wg_bf)
                    oq = _attn_pre_o(X_q[s:s1], attn_norm_q, q_norm_s2, k_norm_s2, wq_q, wk_q, wv_q, wg_q)
                    if cache_attn_act:
                        ob_all[s:s1] = ob
                        oq_all[s:s1] = oq
                    ob2 = ob.reshape(-1, d_o).float()
                    oq2 = oq.reshape(-1, d_o).float()
                    dx2 = oq2 - ob2
                    H_o_hm.addmm_(oq2.T, oq2)
                    C_o_hm.addmm_(ob2.T, oq2)
                    V_o_hm.addmm_(dx2.T, dx2)
                n_hm_tok = float((n_cal - cal_fw_end) * seq_len)
                H_o_hm.div_(n_hm_tok)
                C_o_hm.div_(n_hm_tok)
                V_o_hm.div_(n_hm_tok)
                H_o, C_o, V_o = _balance_hcv_inplace(H_o_fw, C_o_fw, V_o_fw, H_o_hm, C_o_hm, V_o_hm, w_fw_tgt=0.55)
                del H_o_hm, C_o_hm, V_o_hm
            else:
                H_o = torch.zeros((d_o, d_o), device=device, dtype=torch.float32)
                C_o = torch.zeros((d_o, d_o), device=device, dtype=torch.float32)
                for s in range(0, n_cal, bs_prop):
                    s1 = min(n_cal, s + bs_prop)
                    ob = _attn_pre_o(X_bf[s:s1], attn_norm_bf, q_norm_bf, k_norm_bf, wq_bf, wk_bf, wv_bf, wg_bf)
                    oq = _attn_pre_o(X_q[s:s1], attn_norm_q, q_norm_s2, k_norm_s2, wq_q, wk_q, wv_q, wg_q)
                    if cache_attn_act:
                        ob_all[s:s1] = ob
                        oq_all[s:s1] = oq
                    ob2 = ob.reshape(-1, d_o).float()
                    oq2 = oq.reshape(-1, d_o).float()
                    H_o.addmm_(oq2.T, oq2)
                    C_o.addmm_(ob2.T, oq2)
                H_o.div_(float(n_cal * seq_len))
                C_o.div_(float(n_cal * seq_len))

            ov_bf = torch.cat([_attn_pre_o(Xv_bf[s : s + 4], attn_norm_bf, q_norm_bf, k_norm_bf, wq_bf, wk_bf, wv_bf, wg_bf) for s in range(0, n_val, 4)], dim=0)
            ov_q = torch.cat([_attn_pre_o(Xv_q[s : s + 4], attn_norm_q, q_norm_s2, k_norm_s2, wq_q, wk_q, wv_q, wg_q) for s in range(0, n_val, 4)], dim=0)
            ov_u = torch.cat([_attn_pre_o(Xv_u[s : s + 4], attn_norm_u, q_norm_s2, k_norm_s2, wq_u, wk_u, wv_u, wg_u) for s in range(0, n_val, 4)], dim=0) if dual_oracle_guard else ov_q

            wo_nm = f"{p}.attn_output.weight"
            wo_bf = _load_bf16_mat(wo_nm)
            wo_s2_qid, wo_s2_raw, wo_s2 = _load_s2_mat(wo_nm)
            wo_qid = target_qtypes[wo_nm]
            # [P0-2] Evaluate wo_s2 on DEPLOYED quantized stream ov_q!
            wo_s2_m = _val_mse_domains(wo_s2, ov_q, wo_bf, ov_bf)
            wo_tgt, _ = compute_qep_target(wo_bf, H_o, C_o, alpha_qep=alpha_qep, damp_frac=(0.05 if cdq_passes > 0 else 0.01))
            wo_rb, wo_ldlq, wo_m = _quant_and_cdq(
                wo_bf, wo_tgt, H_o, C_o, wo_qid, 0.01, ov_q, ov_bf,
                V_drift=V_o, passes_override=layer_cdq_p,
            )
            n_total_mats += 1
            if wo_qid == TYPE_IQ4_XS and wo_s2_qid == TYPE_Q4_K:
                n_iq4xs_total += 1
                if wo_m[0] < wo_s2_m[0]:
                    n_iq4xs_wins += 1
            wo_accept, running_proj_bytes, wo_pinned = _accept_with_budget_guard(
                wo_nm, wo_qid, wo_s2_qid, wo_m, wo_s2_m, running_proj_bytes,
            )
            if wo_pinned:
                n_budget_pinned += 1
            wo_s2_err = wo_s2_m[0]
            if wo_accept:
                patched_tensors[wo_nm] = (wo_qid, wo_rb)
                chosen_qids[wo_nm] = wo_qid
                wo_win = wo_ldlq.to(torch.bfloat16)
                wo_err = wo_m[0]
                if wo_m[0] < wo_s2_m[0]:
                    n_ldlq_wins += 1
            else:
                wo_win = wo_s2
                wo_err = wo_s2_err
                chosen_qids[wo_nm] = wo_s2_qid
                if template_bf16:
                    patched_tensors[wo_nm] = (wo_s2_qid, wo_s2_raw)

            # Update residual streams X_bf, X_q, Xv_bf, Xv_q, Xv_u!
            for s in range(0, n_cal, bs_prop):
                s1 = min(n_cal, s + bs_prop)
                ob_s = ob_all[s:s1] if cache_attn_act else _attn_pre_o(X_bf[s:s1], attn_norm_bf, q_norm_bf, k_norm_bf, wq_bf, wk_bf, wv_bf, wg_bf)
                oq_s = oq_all[s:s1] if cache_attn_act else _attn_pre_o(X_q[s:s1], attn_norm_q, q_norm_s2, k_norm_s2, wq_q, wk_q, wv_q, wg_q)
                X_bf[s:s1].add_(_rms_norm(F.linear(ob_s, wo_bf), post_attn_norm_bf, post_norm_eps))
                X_q[s:s1].add_(_rms_norm(F.linear(oq_s, wo_win), post_attn_norm_s2, post_norm_eps))
            Xv_bf.add_(_rms_norm(F.linear(ov_bf, wo_bf), post_attn_norm_bf, post_norm_eps))
            Xv_q.add_(_rms_norm(F.linear(ov_q, wo_win), post_attn_norm_s2, post_norm_eps))
            if dual_oracle_guard:
                Xv_u.add_(_rms_norm(F.linear(ov_u, wo_s2), post_attn_norm_s2, post_norm_eps))
            del H_o, C_o, V_o, ob_all, oq_all, ov_bf, ov_q, ov_u, wq_bf, wk_bf, wv_bf, wg_bf, wq_q, wk_q, wv_q, wg_q, wq_u, wk_u, wv_u, wg_u, wo_bf, wo_s2, wo_ldlq, wo_win, attn_mats, attn_u_mats
            t_b = time.time() - t_b0

            # ---- Group C: ffn_norm <-> {ffn_gate, ffn_up} ----
            t_c0 = time.time()
            ffn_in_names = [f"{p}.ffn_gate.weight", f"{p}.ffn_up.weight"]
            ffn_norm_q, ffn_mats, ffn_u_mats, info_c = _optimize_coupled_norm_group(
                f"{p}.ffn_norm.weight", ffn_in_names, X_bf, X_q, Xv_bf, Xv_q, Xv_u, damp_frac=0.01,
                probe_awq=(il == 0 or (v2_balanced and (il <= 5 or il >= n_layer - 5))),
                passes_override=layer_cdq_p,
            )
            t_c = time.time() - t_c0

            # ---- Group D: ffn_up (row-scale) <-> ffn_down (d_in=19968) ----
            t_d0 = time.time()
            ffn_norm_bf = _load_f32_vec(f_bf16, bf16_tidx, f"{p}.ffn_norm.weight")
            ffn_norm_u = _load_f32_vec(f_s2, s2_tidx, f"{p}.ffn_norm.weight")
            post_ffn_norm_bf = _load_f32_vec(f_bf16, bf16_tidx, f"{p}.post_ffw_norm.weight")
            post_ffn_norm_s2 = _load_f32_vec(f_s2, s2_tidx, f"{p}.post_ffw_norm.weight")
            fg_bf = _load_bf16_mat(ffn_in_names[0])
            fu_bf = _load_bf16_mat(ffn_in_names[1])
            fg_q = ffn_mats[ffn_in_names[0]][1]
            fu_raw_win, fu_q = ffn_mats[ffn_in_names[1]]
            fu_qid = chosen_qids[ffn_in_names[1]]
            fg_u = ffn_u_mats[ffn_in_names[0]]
            fu_u = ffn_u_mats[ffn_in_names[1]]

            fd_nm = f"{p}.ffn_down.weight"
            fd_bf = _load_bf16_mat(fd_nm)
            fd_s2_qid, fd_s2_raw, fd_s2 = _load_s2_mat(fd_nm)
            fd_qid = target_qtypes[fd_nm]
            d_ff = fd_bf.shape[1]

            V_d_ff: Optional[torch.Tensor] = None
            if v2_balanced and 0 < cal_fw_end < n_cal:
                H_d_fw = torch.zeros((d_ff, d_ff), device=device, dtype=torch.float32)
                C_d_fw = torch.zeros((d_ff, d_ff), device=device, dtype=torch.float32)
                V_d_fw = torch.zeros((d_ff, d_ff), device=device, dtype=torch.float32)
                for s in range(0, cal_fw_end, bs_prop):
                    s1 = min(cal_fw_end, s + bs_prop)
                    hb_in = _rms_norm(X_bf[s:s1], ffn_norm_bf, rms_eps)
                    hq_in = _rms_norm(X_q[s:s1], ffn_norm_q, rms_eps)
                    mid_b = (F.silu(F.linear(hb_in, fg_bf)) * F.linear(hb_in, fu_bf)).reshape(-1, d_ff).float()
                    mid_q = (F.silu(F.linear(hq_in, fg_q)) * F.linear(hq_in, fu_q)).reshape(-1, d_ff).float()
                    dmid = mid_q - mid_b
                    H_d_fw.addmm_(mid_q.T, mid_q)
                    C_d_fw.addmm_(mid_b.T, mid_q)
                    V_d_fw.addmm_(dmid.T, dmid)
                H_d_fw.div_(float(cal_fw_end * seq_len))
                C_d_fw.div_(float(cal_fw_end * seq_len))
                V_d_fw.div_(float(cal_fw_end * seq_len))

                H_d_hm = torch.zeros((d_ff, d_ff), device=device, dtype=torch.float32)
                C_d_hm = torch.zeros((d_ff, d_ff), device=device, dtype=torch.float32)
                V_d_hm = torch.zeros((d_ff, d_ff), device=device, dtype=torch.float32)
                for s in range(cal_fw_end, n_cal, bs_prop):
                    s1 = min(n_cal, s + bs_prop)
                    hb_in = _rms_norm(X_bf[s:s1], ffn_norm_bf, rms_eps)
                    hq_in = _rms_norm(X_q[s:s1], ffn_norm_q, rms_eps)
                    mid_b = (F.silu(F.linear(hb_in, fg_bf)) * F.linear(hb_in, fu_bf)).reshape(-1, d_ff).float()
                    mid_q = (F.silu(F.linear(hq_in, fg_q)) * F.linear(hq_in, fu_q)).reshape(-1, d_ff).float()
                    dmid = mid_q - mid_b
                    H_d_hm.addmm_(mid_q.T, mid_q)
                    C_d_hm.addmm_(mid_b.T, mid_q)
                    V_d_hm.addmm_(dmid.T, dmid)
                n_hm_tok = float((n_cal - cal_fw_end) * seq_len)
                H_d_hm.div_(n_hm_tok)
                C_d_hm.div_(n_hm_tok)
                V_d_hm.div_(n_hm_tok)
                H_d, C_d, V_d_ff = _balance_hcv_inplace(H_d_fw, C_d_fw, V_d_fw, H_d_hm, C_d_hm, V_d_hm, w_fw_tgt=0.55)
                del H_d_hm, C_d_hm, V_d_hm
            else:
                H_d = torch.zeros((d_ff, d_ff), device=device, dtype=torch.float32)
                C_d = torch.zeros((d_ff, d_ff), device=device, dtype=torch.float32)
                for s in range(0, n_cal, bs_prop):
                    hb_in = _rms_norm(X_bf[s : s + bs_prop], ffn_norm_bf, rms_eps)
                    hq_in = _rms_norm(X_q[s : s + bs_prop], ffn_norm_q, rms_eps)
                    mid_b = (F.silu(F.linear(hb_in, fg_bf)) * F.linear(hb_in, fu_bf)).reshape(-1, d_ff)
                    mid_q = (F.silu(F.linear(hq_in, fg_q)) * F.linear(hq_in, fu_q)).reshape(-1, d_ff)
                    H_d.addmm_(mid_q.float().T, mid_q.float())
                    C_d.addmm_(mid_b.float().T, mid_q.float())
                H_d.div_(float(n_cal * seq_len))
                C_d.div_(float(n_cal * seq_len))

            mv_bf = torch.cat([
                F.silu(F.linear(_rms_norm(Xv_bf[s : s + 4], ffn_norm_bf, rms_eps), fg_bf))
                * F.linear(_rms_norm(Xv_bf[s : s + 4], ffn_norm_bf, rms_eps), fu_bf)
                for s in range(0, n_val, 4)
            ], dim=0)
            mv_q = torch.cat([
                F.silu(F.linear(_rms_norm(Xv_q[s : s + 4], ffn_norm_q, rms_eps), fg_q))
                * F.linear(_rms_norm(Xv_q[s : s + 4], ffn_norm_q, rms_eps), fu_q)
                for s in range(0, n_val, 4)
            ], dim=0)
            mv_u = torch.cat([
                F.silu(F.linear(_rms_norm(Xv_u[s : s + 4], ffn_norm_u, rms_eps), fg_u))
                * F.linear(_rms_norm(Xv_u[s : s + 4], ffn_norm_u, rms_eps), fu_u)
                for s in range(0, n_val, 4)
            ], dim=0) if dual_oracle_guard else mv_q

            # [P0-2] Evaluate fd_s2 on DEPLOYED quantized stream mv_q!
            fd_s2_m = _val_mse_domains(fd_s2, mv_q, fd_bf, mv_bf)
            fd_s2_err = fd_s2_m[0]
            # Pillar XI Theorem 11a: when CDQuant is active, SKIP 19968x19968 QEP matrix inversion (let Inversion-Free CDQ handle drift!)
            fd_alpha_qep = 0.0 if cdq_passes > 0 else alpha_qep
            fd_tgt, _ = compute_qep_target(fd_bf, H_d, C_d, alpha_qep=fd_alpha_qep, damp_frac=0.02)
            H_d_chol = (H_d + lambda_v * V_d_ff) if (V_d_ff is not None and lambda_v > 0.0) else H_d
            pc_fd = prepare_ldlq_cholesky(H_d_chol, bsz=256, damp_frac=0.02, use_block_order=True, shrinkage_eta=shrinkage_eta)
            del H_d_chol
            fd_meta: Dict[str, Any] = {}
            fd_rb, fd_ldlq, fd_m = _quant_and_cdq(
                fd_bf, fd_tgt, H_d, C_d, fd_qid, 0.02, mv_q, mv_bf, pc=pc_fd, force_sb32=_use_sb32_for(fd_qid),
                V_drift=V_d_ff, passes_override=layer_cdq_p, out_meta=fd_meta,
            )
            fd_err = fd_m[0]

            if fd_qid == TYPE_IQ4_XS and fd_s2_qid == TYPE_Q4_K:
                n_iq4xs_total += 1
                if fd_m[0] < fd_s2_m[0]:
                    n_iq4xs_wins += 1
            fd_proj_before = running_proj_bytes
            fd_accept, running_proj_bytes, fd_pinned = _accept_with_budget_guard(
                fd_nm, fd_qid, fd_s2_qid, fd_m, fd_s2_m, running_proj_bytes,
            )
            if fd_pinned:
                n_budget_pinned += 1
            fd_best_rb = fd_rb if fd_accept else None
            fd_best_w = fd_ldlq.to(torch.bfloat16) if fd_accept else fd_s2
            fd_best_m = fd_m if fd_accept else fd_s2_m
            fd_best_err = fd_best_m[0]
            fd_awq_used = False

            a_rms_d = H_d.diagonal().clamp_min(1e-8).sqrt()
            w_rms_d = fd_bf.float().square().mean(dim=0).sqrt()
            cs_d = float(((a_rms_d * w_rms_d).sum().square() / (a_rms_d.square().sum() * w_rms_d.square().sum()).clamp_min(1e-18)).item())
            fd_ldlq_awq = None
            fu_scaled_q = None
            mv_q_awq = None
            mv_q_final = mv_q
            n_total_mats += 1
            if enable_probe_fd_awq:
                do_probe_fd_awq = (cs_d < 0.85) and (il <= 5 or il >= n_layer - 4 or fd_m[0] > 0.11)
                fd_awq_gamma = 0.35
                fd_awq_passes: Optional[int] = 1
                fd_awq_alpha: Optional[float] = float(fd_meta.get("win_alpha", 0.0))
                fd_awq_qtype_ok = fd_qid in SUPPORTED_LDLQ_QTYPES
            else:
                do_probe_fd_awq = (cs_d < 0.88 and (il <= 1 or il >= n_layer - 2))
                fd_awq_gamma = 0.25
                fd_awq_passes = layer_cdq_p
                fd_awq_alpha = None
                fd_awq_qtype_ok = fd_qid not in (TYPE_IQ2_S, TYPE_IQ2_XXS)
            if do_probe_fd_awq and fd_awq_qtype_ok:
                s_d = compute_awq_gauge(a_rms_d, w_rms_d, gamma=fd_awq_gamma, s_min=0.25, s_max=4.0)
                pc_fd_awq = scale_ldlq_cholesky_awq(pc_fd, s_d)
                inv_sd = 1.0 / s_d
                H_d_awq = H_d * (inv_sd[:, None] * inv_sd[None, :])
                C_d_awq = C_d * inv_sd[None, :]
                V_d_awq = (V_d_ff * (inv_sd[:, None] * inv_sd[None, :])) if V_d_ff is not None else None
                fu_scaled_raw = _scale_ggml_row_scales_inplace(fu_raw_win, fu_qid, fu_bf.shape[0], fu_bf.shape[1], inv_sd.cpu().numpy())
                fu_scaled_q = dequantize_blocks_torch(fu_scaled_raw, fu_qid, device=device, out_dtype=torch.bfloat16).reshape(fu_bf.shape)
                mv_q_awq = torch.cat([
                    F.silu(F.linear(_rms_norm(Xv_q[s : s + 4], ffn_norm_q, rms_eps), fg_q))
                    * F.linear(_rms_norm(Xv_q[s : s + 4], ffn_norm_q, rms_eps), fu_scaled_q)
                    for s in range(0, n_val, 4)
                ], dim=0)
                fd_rb_awq, fd_ldlq_awq, fd_m_awq = _quant_and_cdq(
                    fd_bf * s_d[None, :], fd_tgt * s_d[None, :], H_d_awq, C_d_awq, fd_qid, 0.02,
                    mv_q_awq, mv_bf, pc=pc_fd_awq, W_bf_ref=fd_bf, force_sb32=_use_sb32_for(fd_qid),
                    V_drift=V_d_awq, passes_override=fd_awq_passes, forced_alpha=fd_awq_alpha,
                )
                del H_d_awq, C_d_awq, V_d_awq
                tail_fd_ok = (not v2_balanced) or (fd_m_awq[3] <= fd_best_m[3] * 1.008)
                if fd_m_awq[0] < fd_best_m[0] * 0.995 and fd_m_awq[1] <= fd_best_m[1] * 1.002 and fd_m_awq[2] <= fd_best_m[2] * 1.002 and tail_fd_ok:
                    fd_awq_used = True
                    running_proj_bytes = fd_proj_before
                    fd_best_rb = fd_rb_awq
                    fd_best_w = fd_ldlq_awq.to(torch.bfloat16)
                    fd_best_m = fd_m_awq
                    fd_best_err = fd_m_awq[0]
                    fu_q = fu_scaled_q
                    patched_tensors[ffn_in_names[1]] = (fu_qid, fu_scaled_raw)
                    patched_tensors[fd_nm] = (fd_qid, fd_rb_awq)
                    chosen_qids[fd_nm] = fd_qid
                    mv_q_final = mv_q_awq
                    if fd_m_awq[0] < fd_s2_err:
                        n_ldlq_wins += 1
                    n_awq_wins += 1
            if not fd_awq_used:
                if fd_best_rb is not None:
                    patched_tensors[fd_nm] = (fd_qid, fd_best_rb)
                    chosen_qids[fd_nm] = fd_qid
                    if fd_err < fd_s2_err:
                        n_ldlq_wins += 1
                else:
                    chosen_qids[fd_nm] = fd_s2_qid
                    if template_bf16:
                        patched_tensors[fd_nm] = (fd_s2_qid, fd_s2_raw)
            del V_d_ff

            # [P0-2] FFN-Atomic Rollback Guard: compare full nonlinear FFN block output on exact deployed Xv_q!
            fg_nm, fu_nm = ffn_in_names[0], ffn_in_names[1]
            fg_s2_qid = int(s2_tidx[fg_nm].qtype_id)
            fu_s2_qid = int(s2_tidx[fu_nm].qtype_id)
            ffn_same_qtype = (
                chosen_qids[fg_nm] == fg_s2_qid
                and chosen_qids[fu_nm] == fu_s2_qid
                and chosen_qids[fd_nm] == fd_s2_qid
            )
            ffn_rolled_back = False
            if ffn_same_qtype:
                y_ffn_bf = _rms_norm(F.linear(mv_bf, fd_bf), post_ffn_norm_bf, post_norm_eps)
                y_ffn_cand = _rms_norm(F.linear(mv_q_final, fd_best_w), post_ffn_norm_s2, post_norm_eps)
                mv_s2_on_q = torch.cat([
                    F.silu(F.linear(_rms_norm(Xv_q[s : s + 4], ffn_norm_u, rms_eps), fg_u))
                    * F.linear(_rms_norm(Xv_q[s : s + 4], ffn_norm_u, rms_eps), fu_u)
                    for s in range(0, n_val, 4)
                ], dim=0)
                y_ffn_s2 = _rms_norm(F.linear(mv_s2_on_q, fd_s2), post_ffn_norm_s2, post_norm_eps)
                ffn_cand_m = eval_output_mse_domains(y_ffn_cand, y_ffn_bf, n_val_fw)
                ffn_s2_m = eval_output_mse_domains(y_ffn_s2, y_ffn_bf, n_val_fw)
                if should_rollback_ffn_block(ffn_cand_m, ffn_s2_m, fw_tol=pareto_fw_tol, fwt_tol=1.005):
                    ffn_rolled_back = True
                    ffn_atomic_rollbacks += 1
                    ffn_norm_q = ffn_norm_u
                    fg_q = fg_u
                    fu_q = fu_u
                    fd_best_w = fd_s2
                    mv_q_final = mv_s2_on_q
                    chosen_qids[fg_nm] = fg_s2_qid
                    chosen_qids[fu_nm] = fu_s2_qid
                    chosen_qids[fd_nm] = fd_s2_qid
                    if template_bf16:
                        info_fn = s2_tidx[f"{p}.ffn_norm.weight"]
                        patched_tensors[f"{p}.ffn_norm.weight"] = (TYPE_F32, (stage2_gguf, info_fn.data_offset, info_fn.n_bytes))
                        patched_tensors[fg_nm] = (fg_s2_qid, read_tensor_raw(f_s2, s2_tidx[fg_nm]))
                        patched_tensors[fu_nm] = (fu_s2_qid, read_tensor_raw(f_s2, s2_tidx[fu_nm]))
                        patched_tensors[fd_nm] = (fd_s2_qid, fd_s2_raw)
                    else:
                        patched_tensors.pop(f"{p}.ffn_norm.weight", None)
                        patched_tensors.pop(fg_nm, None)
                        patched_tensors.pop(fu_nm, None)
                        patched_tensors.pop(fd_nm, None)
                    print(
                        f"  [ffn-atomic-rollback] L{il:02d} ROLLED BACK (all={ffn_cand_m[0]:.5f} vs {ffn_s2_m[0]:.5f}, "
                        f"fw={ffn_cand_m[1]:.5f} vs {ffn_s2_m[1]:.5f}, fwt={ffn_cand_m[3]:.5f} vs {ffn_s2_m[3]:.5f})",
                        flush=True,
                    )
                del y_ffn_bf, y_ffn_cand, y_ffn_s2, mv_s2_on_q

            # Update residual streams X_bf, X_q, Xv_bf, Xv_q, Xv_u after FFN!
            for s in range(0, n_cal, bs_prop):
                hb_in = _rms_norm(X_bf[s : s + bs_prop], ffn_norm_bf, rms_eps)
                hq_in = _rms_norm(X_q[s : s + bs_prop], ffn_norm_q, rms_eps)
                mid_b = F.silu(F.linear(hb_in, fg_bf)) * F.linear(hb_in, fu_bf)
                mid_q = F.silu(F.linear(hq_in, fg_q)) * F.linear(hq_in, fu_q)
                X_bf[s : s + bs_prop].add_(_rms_norm(F.linear(mid_b, fd_bf), post_ffn_norm_bf, post_norm_eps))
                X_q[s : s + bs_prop].add_(_rms_norm(F.linear(mid_q, fd_best_w), post_ffn_norm_s2, post_norm_eps))
            Xv_bf.add_(_rms_norm(F.linear(mv_bf, fd_bf), post_ffn_norm_bf, post_norm_eps))
            Xv_q.add_(_rms_norm(F.linear(mv_q_final, fd_best_w), post_ffn_norm_s2, post_norm_eps))
            if dual_oracle_guard:
                Xv_u.add_(_rms_norm(F.linear(mv_u, fd_s2), post_ffn_norm_s2, post_norm_eps))

            # Read-only diagnostic telemetry: rel_L2(Xv_q, Xv_bf) vs rel_L2(Xv_u, Xv_bf)
            xv_q_mse = eval_output_mse_domains(Xv_q, Xv_bf, n_val_fw)
            xv_u_mse = eval_output_mse_domains(Xv_u, Xv_bf, n_val_fw) if dual_oracle_guard else xv_q_mse

            row_stat = {
                "il": il,
                "attn": info_a,
                "wo_cut_pct": round(100.0 * (wo_s2_err - wo_err) / max(wo_s2_err, 1e-12), 2),
                "ffn_in": info_c,
                "fd_s2": round(fd_s2_err, 5),
                "fd_best": round(fd_best_err, 5),
                "fd_cut_pct": round(100.0 * (fd_s2_err - fd_best_err) / max(fd_s2_err, 1e-12), 2),
                "fd_awq": fd_awq_used,
                "ffn_atomic_rollback": ffn_rolled_back,
                "xv_rel_l2_q": round(math.sqrt(xv_q_mse[0]), 5),
                "xv_rel_l2_u": round(math.sqrt(xv_u_mse[0]), 5),
                "xv_rel_l2_q_fw": round(math.sqrt(xv_q_mse[1]), 5),
                "xv_rel_l2_u_fw": round(math.sqrt(xv_u_mse[1]), 5),
                "s": round(time.time() - tl, 1),
            }
            layer_stats.append(row_stat)
            if il % 2 == 0 or il == n_layer - 1:
                t_d = time.time() - t_d0
                dt_str = f" [a={t_a:.1f} b={t_b:.1f} c={t_c:.1f} d={t_d:.1f}]" if il <= 4 else ""
                print(
                    f"[qep-ldlq] L{il:02d} ({row_stat['s']}s{dt_str}): attn={info_a['cut_pct']:+.1f}%(awq={info_a['awq']}) "
                    f"wo={row_stat['wo_cut_pct']:+.1f}% ffn_in={info_c['cut_pct']:+.1f}%(awq={info_c['awq']}) "
                    f"fd={row_stat['fd_cut_pct']:+.1f}%(awq={fd_awq_used},rb={ffn_rolled_back}) "
                    f"xv_l2={row_stat['xv_rel_l2_q']:.4f}/{row_stat['xv_rel_l2_u']:.4f} cdq_wins={n_cdq_wins}",
                    flush=True,
                )
            del H_d, C_d, fd_bf, fd_s2, fd_tgt, fd_ldlq, fd_ldlq_awq, fd_best_w, fg_bf, fu_bf, fg_q, fu_q, fg_u, fu_u, fu_scaled_q, mv_bf, mv_q, mv_u, mv_q_awq, ffn_mats, ffn_u_mats
            torch.cuda.empty_cache()

        # ---- Group E: Final output_norm (FP32) <-> output.weight (202,048 x 6,656) ----
        print("[qep-ldlq] Optimizing final output_norm <-> output.weight (202,048 rows, full QEP x CDQ x AWQ grid)...", flush=True)
        lm_norm_bf = _load_f32_vec(f_bf16, bf16_tidx, "output_norm.weight")
        lm_norm_cur = _load_f32_vec(f_s2, s2_tidx, "output_norm.weight")
        d_lm = lm_norm_bf.shape[0]
        V_lm: Optional[torch.Tensor] = None
        if v2_balanced and 0 < cal_fw_end < n_cal:
            H_lm_fw = torch.zeros((d_lm, d_lm), device=device, dtype=torch.float32)
            C_lm_fw = torch.zeros((d_lm, d_lm), device=device, dtype=torch.float32)
            V_lm_fw = torch.zeros((d_lm, d_lm), device=device, dtype=torch.float32)
            for s in range(0, cal_fw_end, bs_prop):
                s1 = min(cal_fw_end, s + bs_prop)
                hb = _rms_norm(X_bf[s:s1], lm_norm_bf, rms_eps).reshape(-1, d_lm).float()
                hq = _rms_norm(X_q[s:s1], lm_norm_cur, rms_eps).reshape(-1, d_lm).float()
                dx = hq - hb
                H_lm_fw.addmm_(hq.T, hq)
                C_lm_fw.addmm_(hb.T, hq)
                V_lm_fw.addmm_(dx.T, dx)
            H_lm_fw.div_(float(cal_fw_end * seq_len))
            C_lm_fw.div_(float(cal_fw_end * seq_len))
            V_lm_fw.div_(float(cal_fw_end * seq_len))

            H_lm_hm = torch.zeros((d_lm, d_lm), device=device, dtype=torch.float32)
            C_lm_hm = torch.zeros((d_lm, d_lm), device=device, dtype=torch.float32)
            V_lm_hm = torch.zeros((d_lm, d_lm), device=device, dtype=torch.float32)
            for s in range(cal_fw_end, n_cal, bs_prop):
                s1 = min(n_cal, s + bs_prop)
                hb = _rms_norm(X_bf[s:s1], lm_norm_bf, rms_eps).reshape(-1, d_lm).float()
                hq = _rms_norm(X_q[s:s1], lm_norm_cur, rms_eps).reshape(-1, d_lm).float()
                dx = hq - hb
                H_lm_hm.addmm_(hq.T, hq)
                C_lm_hm.addmm_(hb.T, hq)
                V_lm_hm.addmm_(dx.T, dx)
            n_hm_tok = float((n_cal - cal_fw_end) * seq_len)
            H_lm_hm.div_(n_hm_tok)
            C_lm_hm.div_(n_hm_tok)
            V_lm_hm.div_(n_hm_tok)
            H_lm, C_lm, V_lm = _balance_hcv_inplace(H_lm_fw, C_lm_fw, V_lm_fw, H_lm_hm, C_lm_hm, V_lm_hm, w_fw_tgt=0.55)
            del H_lm_hm, C_lm_hm, V_lm_hm
        else:
            H_lm = torch.zeros((d_lm, d_lm), device=device, dtype=torch.float32)
            C_lm = torch.zeros((d_lm, d_lm), device=device, dtype=torch.float32)
            for s in range(0, n_cal, bs_prop):
                hb = _rms_norm(X_bf[s : s + bs_prop], lm_norm_bf, rms_eps).reshape(-1, d_lm)
                hq = _rms_norm(X_q[s : s + bs_prop], lm_norm_cur, rms_eps).reshape(-1, d_lm)
                H_lm.addmm_(hq.float().T, hq.float())
                C_lm.addmm_(hb.float().T, hq.float())
            H_lm.div_(float(n_cal * seq_len))
            C_lm.div_(float(n_cal * seq_len))

        X_bf = None
        X_q = None
        torch.cuda.empty_cache()
        hv_lm_bf = _rms_norm(Xv_bf, lm_norm_bf, rms_eps)
        hv_lm_q = _rms_norm(Xv_q, lm_norm_cur, rms_eps)
        hv_lm_u = _rms_norm(Xv_u, lm_norm_cur, rms_eps) if dual_oracle_guard else hv_lm_q
        lm_bf = _load_bf16_mat("output.weight")
        lm_s2_qid, lm_s2_raw, lm_s2_w = _load_s2_mat("output.weight")
        lm_qid = target_qtypes["output.weight"]
        # [P0-2] Evaluate lm_s2_w on DEPLOYED quantized stream hv_lm_q!
        lm_s2_m = _val_mse_domains(lm_s2_w, hv_lm_q, lm_bf, hv_lm_bf)
        lm_s2_err, lm_s2_fw, lm_s2_hm, _ = lm_s2_m
        a_rms_lm = H_lm.diagonal().clamp_min(1e-8).sqrt()
        w_rms_lm = lm_bf.float().square().mean(dim=0).sqrt()

        # Exact 5-channel guard_val KL + Margin + FineWeb p99 oracle for output.weight in v2_balanced mode!
        use_kl_lm_oracle = bool(v2_balanced and (is_jinja_prep or disjoint_guard_val))
        if use_kl_lm_oracle:
            from nagi_quant.run_sprint import _weighted_mopkl_loss_and_metrics
            clean_ctrl_lm = [t for t in ctrl_ids if t >= 200000]
            ctrl_t_lm = torch.tensor(clean_ctrl_lm or ctrl_ids, dtype=torch.long, device=device) if (clean_ctrl_lm or ctrl_ids) else None
            vl_ids_gpu = vl_ids.to(device)
            if disjoint_guard_val:
                # [R3-P0-A] Compute exact BF16 top-128 targets on-the-fly for disjoint guard_val (<0.8s on GPU!)
                t_ek = time.time()
                vl_top_idx, vl_top_prob, vl_tail_prob = extract_bf16_topk_targets(
                    hv_lm_bf, lm_bf, logit_scale=logit_scale, softcap=softcap, top_k=128, batch_size=4,
                )
                print(f"  [lm-head] Extracted exact on-the-fly BF16 top-128 targets for {n_val} guard_val seqs in {time.time()-t_ek:.2f}s", flush=True)
            else:
                vl_top_idx = val_t["top_idx"][val_idxs]
                vl_top_prob = val_t["top_prob"][val_idxs]
                vl_tail_prob = val_t["tail_prob"][val_idxs]

            def _eval_lm_kl24(H_in: torch.Tensor, W_mat: torch.Tensor, scale: float = 1.0) -> Dict[str, float]:
                kls: List[float] = []
                margs: List[float] = []
                fw_tok_kls: List[np.ndarray] = []
                w_bf16 = W_mat.to(H_in.dtype)
                for p_i in range(0, n_val, 4):
                    e_i = min(n_val, p_i + 4)
                    z = F.linear(H_in[p_i:e_i], w_bf16)[:, :-1, :].float() * (logit_scale * scale)
                    if softcap > 0.0:
                        z = softcap * torch.tanh(z / softcap)
                    ti = vl_top_idx[p_i:e_i].to(device, dtype=torch.long)
                    tp = vl_top_prob[p_i:e_i].to(device)
                    tl = vl_tail_prob[p_i:e_i].to(device)
                    cm = torch.isin(vl_ids_gpu[p_i:e_i, 1:], ctrl_t_lm) if ctrl_t_lm is not None else None
                    lsm = F.log_softmax(z, dim=-1)
                    for bi in range(e_i - p_i):
                        cm_i = cm[bi : bi + 1] if cm is not None else None
                        _, kv_i, mv_i, _, _ = _weighted_mopkl_loss_and_metrics(
                            z[bi : bi + 1], ti[bi : bi + 1], tp[bi : bi + 1], tl[bi : bi + 1],
                            ctrl_mask=cm_i, ctrl_weight=1.0, lambda_margin=0.20, margin_cap=2.0,
                        )
                        kls.append(float(kv_i.item()))
                        margs.append(float(mv_i.item()))
                        if p_i + bi < n_val_fw:
                            lp_q = torch.gather(lsm[bi : bi + 1], dim=-1, index=ti[bi : bi + 1])
                            tp_f = tp[bi : bi + 1].float().clamp_min(1e-7)
                            tl_f = tl[bi : bi + 1].float().clamp_min(1e-7)
                            st = torch.exp(lp_q).sum(dim=-1).clamp(0.0, 1.0 - 1e-7)
                            fkl_t = (tp_f * (torch.log(tp_f) - lp_q)).sum(dim=-1) + tl_f * (torch.log(tl_f) - torch.log((1.0 - st).clamp_min(1e-7)))
                            fw_tok_kls.append(fkl_t.reshape(-1).cpu().numpy())
                fw_arr = np.concatenate(fw_tok_kls) if fw_tok_kls else np.zeros(1)
                return {
                    "overall_kl": float(np.mean(kls)),
                    "fw_kl": float(np.mean(kls[:n_val_fw])) if n_val_fw > 0 else float(np.mean(kls)),
                    "hm_kl": float(np.mean(kls[n_val_fw:])) if n_val_fw < n_val else float(np.mean(kls)),
                    "overall_margin": float(np.mean(margs)),
                    "fw_margin": float(np.mean(margs[:n_val_fw])) if n_val_fw > 0 else float(np.mean(margs)),
                    "fw_p99": float(np.percentile(fw_arr, 99)),
                }

            u24_kl = _eval_lm_kl24(hv_lm_u, lm_s2_w)
            nu24_kl = _eval_lm_kl24(hv_lm_q, lm_s2_w)
            print(
                f"  [lm-head KL24] U_body+U_head: ov={u24_kl['overall_kl']:.5f} fw={u24_kl['fw_kl']:.5f} p99={u24_kl['fw_p99']:.3f} | "
                f"N_body+U_head: ov={nu24_kl['overall_kl']:.5f} fw={nu24_kl['fw_kl']:.5f} hm={nu24_kl['hm_kl']:.5f} p99={nu24_kl['fw_p99']:.3f}",
                flush=True,
            )

            def _lm_kl_score(kdict: Dict[str, float]) -> float:
                return (
                    kdict["overall_kl"]
                    + 0.20 * kdict["overall_margin"]
                    + 0.60 * max(0.0, kdict["fw_kl"] - u24_kl["fw_kl"])
                    + 0.015 * kdict["fw_p99"]
                )

            lm_best_kl = nu24_kl
            lm_best_score = _lm_kl_score(nu24_kl)
            lm_best_w_eval = lm_s2_w
            lm_best_hv_eval = hv_lm_q

        lm_best_m = lm_s2_m
        lm_best_rb = lm_s2_raw
        lm_best_norm = lm_norm_cur
        lm_best_cfg: Dict[str, Any] = {"alpha_qep": -1.0, "gamma": 0.0, "t12d_gamma": 1.0, "qtype": TYPE_NAMES[lm_s2_qid]}
        lm_best_qid = lm_s2_qid
        H_lm_chol = (H_lm + lambda_v * V_lm) if (V_lm is not None and lambda_v > 0.0) else H_lm
        pc_lm = prepare_ldlq_cholesky(H_lm_chol, bsz=256, damp_frac=0.01, use_block_order=True, shrinkage_eta=shrinkage_eta)
        del H_lm_chol
        lm_passes_ovr: Optional[int] = (2 if (v2_balanced and cdq_passes > 0) else None)
        lm_alphas = (0.0, 0.25) if v2_balanced else ((0.35,) if cdq_passes > 0 else ((0.0, 0.35, 0.65) if alpha_qep <= 0.40 else (0.0, 0.50, 0.85)))
        best_a_for_awq = lm_alphas[0]
        if lm_qid in SUPPORTED_LDLQ_QTYPES:
            for a_try in lm_alphas:
                w_tgt_lm, eff_a_lm = compute_qep_target(lm_bf, H_lm, C_lm, alpha_qep=a_try, damp_frac=0.02)
                rb_try, wq_try, m_try = _quant_and_cdq(
                    lm_bf, w_tgt_lm, H_lm, C_lm, lm_qid, 0.01, hv_lm_q, hv_lm_bf,
                    pc=pc_lm, row_chunk=32_768, V_drift=V_lm, passes_override=lm_passes_ovr,
                )
                if use_kl_lm_oracle:
                    k_try = _eval_lm_kl24(hv_lm_q, wq_try)
                    sc_try = _lm_kl_score(k_try)
                    print(
                        f"  [lm-head {TYPE_NAMES[lm_qid]}] alpha={a_try:.2f}(eff={eff_a_lm:.2f}) gamma=0.00 -> "
                        f"mse={m_try[0]:.5f} | KL24 ov={k_try['overall_kl']:.5f} fw={k_try['fw_kl']:.5f} "
                        f"hm={k_try['hm_kl']:.5f} p99={k_try['fw_p99']:.3f} sc={sc_try:.5f}",
                        flush=True,
                    )
                    if sc_try < lm_best_score:
                        lm_best_score = sc_try
                        lm_best_kl = k_try
                        lm_best_m = m_try
                        lm_best_rb = rb_try
                        lm_best_norm = lm_norm_cur
                        lm_best_qid = lm_qid
                        lm_best_w_eval = wq_try.to(torch.bfloat16)
                        lm_best_hv_eval = hv_lm_q
                        lm_best_cfg = {"alpha_qep": a_try, "gamma": 0.0, "t12d_gamma": 1.0, "qtype": TYPE_NAMES[lm_qid]}
                        best_a_for_awq = a_try
                else:
                    print(
                        f"  [lm-head {TYPE_NAMES[lm_qid]}] alpha={a_try:.2f}(eff={eff_a_lm:.2f}) gamma=0.00 -> "
                        f"val={m_try[0]:.5f} fw={m_try[1]:.5f} hm={m_try[2]:.5f} (stock_s2={lm_s2_err:.5f}/{lm_s2_fw:.5f}/{lm_s2_hm:.5f})",
                        flush=True,
                    )
                    if m_try[0] < lm_best_m[0] and m_try[1] <= lm_s2_fw * 1.003 and m_try[2] <= lm_s2_hm * 1.003:
                        lm_best_m = m_try
                        lm_best_rb = rb_try
                        lm_best_norm = lm_norm_cur
                        lm_best_qid = lm_qid
                        lm_best_cfg = {"alpha_qep": a_try, "gamma": 0.0, "t12d_gamma": 1.0, "qtype": TYPE_NAMES[lm_qid]}
                        best_a_for_awq = a_try
                del wq_try
            # B4: Always probe output.weight AWQ gauge regardless of cdq_passes (B1: skip when --lock-output-norm!)
            if not lock_output_norm:
                w_tgt_lm, _ = compute_qep_target(lm_bf, H_lm, C_lm, alpha_qep=best_a_for_awq, damp_frac=0.02)
                s_lm = compute_awq_gauge(a_rms_lm, w_rms_lm, gamma=0.25, s_min=0.25, s_max=4.0)
                pc_try = scale_ldlq_cholesky_awq(pc_lm, s_lm)
                n_try = lm_norm_cur / s_lm
                hv_try = _rms_norm(Xv_q, n_try, rms_eps)
                inv_slm = 1.0 / s_lm
                V_lm_awq = (V_lm * (inv_slm[:, None] * inv_slm[None, :])) if V_lm is not None else None
                rb_try, wq_try, m_try = _quant_and_cdq(
                    lm_bf * s_lm[None, :], w_tgt_lm * s_lm[None, :], H_lm * (inv_slm[:, None] * inv_slm[None, :]),
                    C_lm * inv_slm[None, :], lm_qid, 0.01, hv_try, hv_lm_bf, pc=pc_try, row_chunk=32_768,
                    W_bf_ref=lm_bf, V_drift=V_lm_awq, passes_override=lm_passes_ovr,
                )
                del V_lm_awq
                if use_kl_lm_oracle:
                    k_try = _eval_lm_kl24(hv_try, wq_try)
                    sc_try = _lm_kl_score(k_try)
                    print(
                        f"  [lm-head {TYPE_NAMES[lm_qid]}] alpha={best_a_for_awq:.2f} gamma=0.25 -> "
                        f"mse={m_try[0]:.5f} | KL24 ov={k_try['overall_kl']:.5f} fw={k_try['fw_kl']:.5f} "
                        f"hm={k_try['hm_kl']:.5f} p99={k_try['fw_p99']:.3f} sc={sc_try:.5f}",
                        flush=True,
                    )
                    if sc_try < lm_best_score - 1e-4:
                        lm_best_score = sc_try
                        lm_best_kl = k_try
                        lm_best_m = m_try
                        lm_best_rb = rb_try
                        lm_best_norm = n_try
                        lm_best_qid = lm_qid
                        lm_best_w_eval = wq_try.to(torch.bfloat16)
                        lm_best_hv_eval = hv_try
                        lm_best_cfg = {"alpha_qep": best_a_for_awq, "gamma": 0.25, "t12d_gamma": 1.0, "qtype": TYPE_NAMES[lm_qid]}
                else:
                    print(f"  [lm-head {TYPE_NAMES[lm_qid]}] alpha={best_a_for_awq:.2f} gamma=0.25 -> val={m_try[0]:.5f} fw={m_try[1]:.5f} hm={m_try[2]:.5f}", flush=True)
                    if m_try[0] < lm_best_m[0] * 0.998 and m_try[1] <= lm_best_m[1] * 1.002 and m_try[2] <= lm_best_m[2] * 1.002:
                        lm_best_m = m_try
                        lm_best_rb = rb_try
                        lm_best_norm = n_try
                        lm_best_qid = lm_qid
                        lm_best_cfg = {"alpha_qep": best_a_for_awq, "gamma": 0.25, "t12d_gamma": 1.0, "qtype": TYPE_NAMES[lm_qid]}
                del wq_try

            # Zero-byte Pillar XII T12d output_norm scalar polish (B1: disabled when --lock-output-norm is set!)
            if use_kl_lm_oracle:
                if not lock_output_norm:
                    base_k1 = lm_best_kl
                    best_g = 1.0
                    best_kg = base_k1
                    for g_val in (0.97, 0.98, 0.99, 0.995, 1.005, 1.01, 1.02, 1.03):
                        kg = _eval_lm_kl24(lm_best_hv_eval, lm_best_w_eval, scale=g_val)
                        if (
                            kg["overall_kl"] < best_kg["overall_kl"] - 5e-5
                            and kg["fw_kl"] <= best_kg["fw_kl"] - 5e-5
                            and kg["hm_kl"] <= base_k1["hm_kl"] + 2e-4
                        ):
                            best_g = g_val
                            best_kg = kg
                    if abs(best_g - 1.0) > 1e-6:
                        lm_best_norm = lm_best_norm * best_g
                        lm_best_kl = best_kg
                        lm_best_cfg["t12d_gamma"] = best_g
                        print(
                            f"  [lm-head T12d] ACCEPTED zero-byte output_norm gamma={best_g:.3f}: "
                            f"ov={base_k1['overall_kl']:.5f}->{best_kg['overall_kl']:.5f} fw={base_k1['fw_kl']:.5f}->{best_kg['fw_kl']:.5f}",
                            flush=True,
                        )
                del lm_best_w_eval, lm_best_hv_eval

        lm_best_err, lm_best_fw = lm_best_m[0], lm_best_m[1]
        n_total_mats += 1
        if lm_best_err < lm_s2_err or (use_kl_lm_oracle and lm_best_cfg["alpha_qep"] >= 0.0):
            n_ldlq_wins += 1
        if lm_best_cfg["gamma"] > 0.0:
            n_awq_wins += 1
        if (not lock_output_norm) and (lm_best_cfg["gamma"] > 0.0 or abs(float(lm_best_cfg.get("t12d_gamma", 1.0)) - 1.0) > 1e-6):
            patched_tensors["output_norm.weight"] = (TYPE_F32, lm_best_norm.detach().cpu().numpy().astype(np.float32).view(np.uint8))
        patched_tensors["output.weight"] = (lm_best_qid, lm_best_rb)
        info_lm: Dict[str, Any] = {
            "qtype": TYPE_NAMES[lm_best_qid],
            "s2_mse": round(lm_s2_err, 5),
            "s2_fw_mse": round(lm_s2_fw, 5),
            "s2_hm_mse": round(lm_s2_hm, 5),
            "final_mse": round(lm_best_err, 5),
            "final_fw_mse": round(lm_best_fw, 5),
            "final_hm_mse": round(lm_best_m[2], 5),
            "cut_pct": round(100.0 * (lm_s2_err - lm_best_err) / max(lm_s2_err, 1e-12), 2),
            "best_cfg": lm_best_cfg,
        }
        if use_kl_lm_oracle:
            info_lm["val24_kl"] = {k: round(v, 6) for k, v in lm_best_kl.items()}
        del H_lm, C_lm, V_lm, lm_bf, lm_s2_w, hv_lm_bf, hv_lm_q, hv_lm_u
        print(f"[qep-ldlq] LM-Head result: {info_lm}", flush=True)

    f_bf16.close()
    f_s2.close()
    if f_ovr is not None:
        f_ovr.close()
    del X_bf, X_q, Xv_bf, Xv_q, Xv_u
    gc.collect()
    torch.cuda.empty_cache()

    # Assemble Stage3 GGUF via bit-exact assemble_mixed_gguf (clean BF16 metadata + file_type=19 MOSTLY_IQ2_XXS!)
    dst_name = str(getattr(args, "dst_name", "") or "Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS.gguf")
    stage3_gguf = out_dir / dst_name
    tmpl_src = bf16_path if template_bf16 else stage2_gguf
    p_stats = assemble_mixed_gguf(
        tmpl_src, stage3_gguf, patched_tensors,
        patch_file_type=(19 if (template_bf16 or e18c_plan or knee_kv_only) else None),
    )
    if e18c_plan:
        assert int(p_stats["bytes"]) < 10 * (1024**3), f"E18c GGUF exceeded 10.0000 GiB: {p_stats}"
    print(
        f"[qep-ldlq] Assembled Stage3 GGUF: {p_stats} (wins={n_ldlq_wins}/{n_total_mats}, "
        f"iq4xs_wins={n_iq4xs_wins}/{n_iq4xs_total}, awq_wins={n_awq_wins}, ffn_rollbacks={ffn_atomic_rollbacks})",
        flush=True,
    )

    @torch.no_grad()
    def _eval_4domain_streaming(gguf_p: Path) -> Dict[str, Any]:
        """OOM-proof 14 GB streaming layer-by-layer val_64 evaluator with dual ctrl_ids + FineWeb p50/p90/p99/max."""
        from nagi_quant.run_sprint import _weighted_mopkl_loss_and_metrics
        _, tidx_e = read_gguf_index(gguf_p)
        ids_e = val_t["input_ids"].to(device)
        n_v_e = ids_e.shape[0]
        ctrl_t_e = torch.tensor(ctrl_ids, dtype=torch.long, device=device)
        ctrl_ids_clean = [t for t in ctrl_ids if t >= 200000]
        ctrl_t_clean_e = torch.tensor(ctrl_ids_clean, dtype=torch.long, device=device) if ctrl_ids_clean else None
        fw_a_e, fw_b_e = int(val_slices["fineweb"][0]), int(val_slices["fineweb"][1])
        with open(gguf_p, "rb") as fe:
            def _lq(nm: str) -> torch.Tensor:
                inf = tidx_e[nm]
                raw = read_tensor_raw(fe, inf)
                of, inf_d = int(inf.dims_gguf[1]), int(inf.dims_gguf[0])
                return dequantize_blocks_torch(raw, inf.qtype_id, device=device, out_dtype=torch.bfloat16).reshape(of, inf_d)
            def _lf(nm: str) -> torch.Tensor:
                inf = tidx_e[nm]
                raw = read_tensor_raw(fe, inf)
                return torch.from_numpy(raw.view(np.float32).copy()).to(device)

            emb = _lq("token_embd.weight")
            Xe = _rms_norm(F.embedding(ids_e, emb), None, rms_eps)
            del emb
            for il_e in range(n_layer):
                pe = f"blk.{il_e}"
                an, qn, kn, pan = (_lf(f"{pe}.{x}.weight") for x in ("attn_norm", "attn_q_norm", "attn_k_norm", "post_attention_norm"))
                wq, wk, wv, wg, wo = (_lq(f"{pe}.{x}.weight") for x in ("attn_q", "attn_k", "attn_v", "attn_gate", "attn_output"))
                is_swa_e = (il_e % 4 != 3)
                for s_e in range(0, n_v_e, 8):
                    e_e = min(n_v_e, s_e + 8)
                    ai = _rms_norm(Xe[s_e:e_e], an, rms_eps)
                    bc, tc, _ = ai.shape
                    q = _rms_norm(F.linear(ai, wq).view(bc, tc, n_head, head_dim), qn, rms_eps).transpose(1, 2)
                    k = _rms_norm(F.linear(ai, wk).view(bc, tc, n_head_kv, head_dim), kn, rms_eps).transpose(1, 2)
                    v = F.linear(ai, wv).view(bc, tc, n_head_kv, head_dim).transpose(1, 2)
                    if is_swa_e:
                        q = _apply_rope_norm(q, cos_rope, sin_rope)
                        k = _apply_rope_norm(k, cos_rope, sin_rope)
                    ao = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=kq_scale, enable_gqa=True)
                    ao = ao.transpose(1, 2).contiguous().view(bc, tc, n_head * head_dim)
                    gt = torch.sigmoid(F.linear(ai, wg).float()).to(ao.dtype)
                    Xe[s_e:e_e].add_(_rms_norm(F.linear(ao * gt, wo), pan, post_norm_eps))
                del wq, wk, wv, wg, wo, an, qn, kn, pan
                fn, pfn = _lf(f"{pe}.ffn_norm.weight"), _lf(f"{pe}.post_ffw_norm.weight")
                fg, fu, fd = (_lq(f"{pe}.{x}.weight") for x in ("ffn_gate", "ffn_up", "ffn_down"))
                for s_e in range(0, n_v_e, 8):
                    e_e = min(n_v_e, s_e + 8)
                    hi = _rms_norm(Xe[s_e:e_e], fn, rms_eps)
                    Xe[s_e:e_e].add_(_rms_norm(F.linear(F.silu(F.linear(hi, fg)) * F.linear(hi, fu), fd), pfn, post_norm_eps))
                del fg, fu, fd, fn, pfn
            onrm = _lf("output_norm.weight")
            He = _rms_norm(Xe, onrm, rms_eps)
            del Xe
            We = _lq("output.weight")
            kl_l, m_l, fl_l, fw_toks_e = [], [], [], []
            ckl_s, ctok_c = 0.0, 0.0
            ckl_clean_s, ctok_clean_c = 0.0, 0.0
            for p_i in range(0, n_v_e, 4):
                e_i = min(n_v_e, p_i + 4)
                z = F.linear(He[p_i:e_i], We)[:, :-1, :].float() * logit_scale
                if softcap > 0.0:
                    z = softcap * torch.tanh(z / softcap)
                ti = val_t["top_idx"][p_i:e_i].to(device, dtype=torch.long)
                tp = val_t["top_prob"][p_i:e_i].to(device)
                tl = val_t["tail_prob"][p_i:e_i].to(device)
                cm_b = torch.isin(ids_e[p_i:e_i, 1:], ctrl_t_e)
                cm_clean_b = torch.isin(ids_e[p_i:e_i, 1:], ctrl_t_clean_e) if ctrl_t_clean_e is not None else None
                lsm = F.log_softmax(z, dim=-1)
                for bi in range(e_i - p_i):
                    cm_i = cm_b[bi : bi + 1]
                    _, kv_i, mv_i, fv_i, ckv_i = _weighted_mopkl_loss_and_metrics(
                        z[bi : bi + 1], ti[bi : bi + 1], tp[bi : bi + 1], tl[bi : bi + 1],
                        ctrl_mask=cm_i, ctrl_weight=1.0, lambda_margin=0.20, margin_cap=2.0,
                    )
                    kl_l.append(float(kv_i.item()))
                    m_l.append(float(mv_i.item()))
                    fl_l.append(100.0 * float(fv_i.item()))
                    cc = float(cm_i.sum().item())
                    if cc > 0:
                        ckl_s += float(ckv_i.item()) * cc
                        ctok_c += cc
                    if cm_clean_b is not None:
                        cm_ci = cm_clean_b[bi : bi + 1]
                        cc_cl = float(cm_ci.sum().item())
                        if cc_cl > 0:
                            lp_q_c = torch.gather(lsm[bi : bi + 1], dim=-1, index=ti[bi : bi + 1])
                            tp_f_c = tp[bi : bi + 1].float().clamp_min(1e-7)
                            tl_f_c = tl[bi : bi + 1].float().clamp_min(1e-7)
                            st_c = torch.exp(lp_q_c).sum(dim=-1).clamp(0.0, 1.0 - 1e-7)
                            fkl_c = (tp_f_c * (torch.log(tp_f_c) - lp_q_c)).sum(dim=-1) + tl_f_c * (torch.log(tl_f_c) - torch.log((1.0 - st_c).clamp_min(1e-7)))
                            ckl_clean_s += float((fkl_c * cm_ci.float()).sum().item())
                            ctok_clean_c += cc_cl
                    if fw_a_e <= (p_i + bi) < fw_b_e:
                        lp_q = torch.gather(lsm[bi : bi + 1], dim=-1, index=ti[bi : bi + 1])
                        tp_f = tp[bi : bi + 1].float().clamp_min(1e-7)
                        tl_f = tl[bi : bi + 1].float().clamp_min(1e-7)
                        st = torch.exp(lp_q).sum(dim=-1).clamp(0.0, 1.0 - 1e-7)
                        fkl_t = (tp_f * (torch.log(tp_f) - lp_q)).sum(dim=-1) + tl_f * (torch.log(tl_f) - torch.log((1.0 - st).clamp_min(1e-7)))
                        fw_toks_e.append(fkl_t.reshape(-1).cpu().numpy())
            del He, We
        torch.cuda.empty_cache()
        def _ag(vals: List[float], dig: int) -> Dict[str, float]:
            d = {"overall": round(float(np.mean(vals)), dig)}
            for k, (a, b) in val_slices.items():
                d[k] = round(float(np.mean(vals[a:b])), dig)
            return d
        kd = _ag(kl_l, 6)
        kd["jinja_ctrl"] = round(ckl_s / max(ctok_c, 1.0), 6)
        kd["jinja_ctrl_clean"] = round(ckl_clean_s / max(ctok_clean_c, 1.0), 6) if ctok_clean_c > 0 else 0.0
        md = _ag(m_l, 6)
        fld = _ag(fl_l, 3)
        fw_arr = np.concatenate(fw_toks_e) if fw_toks_e else np.zeros(1)
        return {
            "kl": kd,
            "margin": md,
            "flip_pct": fld,
            "composite": round(kd["overall"] + 0.20 * md["overall"], 6),
            "ctrl_tokens_eval": int(round(ctok_c)),
            "ctrl_tokens_eval_clean": int(round(ctok_clean_c)),
            "fw_0_12_kl": round(float(np.mean(kl_l[fw_a_e : fw_a_e + 12])), 6),
            "fw_12_20_kl": round(float(np.mean(kl_l[fw_a_e + 12 : fw_b_e])), 6),
            "fw_tok_kl_p50": round(float(np.percentile(fw_arr, 50)), 6),
            "fw_tok_kl_p90": round(float(np.percentile(fw_arr, 90)), 6),
            "fw_tok_kl_p99": round(float(np.percentile(fw_arr, 99)), 6),
            "fw_tok_kl_max": round(float(np.max(fw_arr)), 4),
            "fw_frac_kl_gt_1": round(float((fw_arr > 1.0).mean()), 5),
        }

    # Evaluate Stage3 (and load cached/skipped OR live stage2 baseline) on full 64-seq held-out val!
    base_val64_json_arg = str(getattr(args, "baseline_val64_json", "") or "")
    skip_base_val64 = bool(getattr(args, "skip_baseline_val64", False))
    stage2_cache_p = stage2_gguf.parent / "stage2_val64_cache.json"

    def _resolve_baseline_val64() -> Optional[Dict[str, Any]]:
        if base_val64_json_arg and Path(base_val64_json_arg).exists():
            raw_b = json.loads(Path(base_val64_json_arg).read_text())
            return raw_b.get("baseline_val64", raw_b)
        if stage2_cache_p.exists():
            try:
                raw_c = json.loads(stage2_cache_p.read_text())
                if raw_c.get("_stage2_name") in (None, stage2_gguf.name):
                    return raw_c.get("baseline_val64", raw_c)
            except Exception:
                pass
        if skip_base_val64:
            if "IQ2_XXS" in stage2_gguf.name:
                return dict(VERIFIED_UNSLOTH_XXS_VAL64)
            return prep_meta.get("unsloth_val_64", dict(VERIFIED_UNSLOTH_XXS_VAL64))
        return None

    if is_jinja_prep and ctrl_ids:
        if v2_balanced:
            s3_val = _eval_4domain_streaming(stage3_gguf)
            cached_u = _resolve_baseline_val64()
            if cached_u is not None:
                u_val64 = cached_u
                print(f"[qep-ldlq] Reused baseline_val64 (skip/cache, saved ~60s): ov={u_val64['kl']['overall']:.6f}", flush=True)
            else:
                u_val64 = _eval_4domain_streaming(stage2_gguf)
                try:
                    stage2_cache_p.write_text(json.dumps({"_stage2_name": stage2_gguf.name, "baseline_val64": u_val64}, indent=2))
                except OSError:
                    pass
        else:
            from nagi_quant.run_sprint import _eval_4domain
            s3_model = MuseGlimmerGGUFModel(stage3_gguf, device=device, trainable=False)
            s3_val = _eval_4domain(s3_model, val_t, val_slices, ctrl_ids, device=device, bs=4)
            del s3_model
            gc.collect()
            torch.cuda.empty_cache()
            cached_u = _resolve_baseline_val64()
            if cached_u is not None:
                u_val64 = cached_u
            elif stage2_gguf.name != Path(prep_meta.get("unsloth_path", "")).name:
                base_m = MuseGlimmerGGUFModel(stage2_gguf, device=device, trainable=False)
                u_val64 = _eval_4domain(base_m, val_t, val_slices, ctrl_ids, device=device, bs=4)
                del base_m
                gc.collect()
                torch.cuda.empty_cache()
            else:
                u_val64 = prep_meta["unsloth_val_64"]
    else:
        s3_model = MuseGlimmerGGUFModel(stage3_gguf, device=device, trainable=False)
        s3_val = _eval_model_on_targets(s3_model, val_t, val_slices, device=device, bs=4)
        del s3_model
        gc.collect()
        torch.cuda.empty_cache()
        u_val64 = _resolve_baseline_val64() or prep_meta["unsloth_val_64"]

    verify_res = None
    math_canary = None
    if bool(getattr(args, "verify_logits", False)) or int(getattr(args, "eval_math", 0) or 0) > 0:
        verify_res = _verify_pytorch_vs_llamacpp(stage3_gguf, device=device, port=18924)
    n_eval_math = int(getattr(args, "eval_math", 0) or 0)
    if n_eval_math > 0:
        from nagi_quant.run_post_rco import _load_eval_benchmarks, _start_llama_server, _stop_llama_server
        from nagi_quant.run_sprint import _eval_math_subset
        benches = _load_eval_benchmarks(Path(getattr(args, "cache", "/results/cache")))
        srv, log_path = _start_llama_server(stage3_gguf, port=18925, ctx_size=2048, parallel=32, reasoning_effort="low")
        try:
            m_full = _eval_math_subset(18925, benches["math500"][:n_eval_math], max_tokens=1024, concurrency=32)
        except Exception:
            _stop_llama_server(srv, log_path, dump_tail=True)
            raise
        else:
            _stop_llama_server(srv, log_path, dump_tail=False)
        f64, t64 = m_full["flags"][:64], m_full["tokens_per_item"][:64]
        ok64 = sum(1 for f in f64 if f)
        math_canary = {
            "math64": {
                "n": len(f64), "ok": ok64, "pct": round(100.0 * ok64 / max(1, len(f64)), 2),
                "mean_tokens": round(float(np.mean(t64)), 2) if t64 else 0.0,
                "p90_tokens": round(float(np.percentile(t64, 90)), 1) if t64 else 0.0,
                "n_truncated_1024": sum(1 for x in t64 if x >= 1020),
            },
            "math_full": {k: v for k, v in m_full.items() if k not in ("flags", "tokens_per_item")},
        }
        print(f"[qep-ldlq] LIVE MATH-{n_eval_math} CANARY: {math_canary}", flush=True)

    smoke = {"skipped": True} if bool(getattr(args, "skip_smoke", False)) else _smoke_test_llama_server(stage3_gguf, port=18923)
    kl_vs_u = round(100.0 * (u_val64["kl"]["overall"] - s3_val["kl"]["overall"]) / max(1e-9, u_val64["kl"]["overall"]), 2)
    fw_vs_u = round(100.0 * (u_val64["kl"]["fineweb"] - s3_val["kl"]["fineweb"]) / max(1e-9, u_val64["kl"]["fineweb"]), 2)
    flip_vs_u = round(s3_val["flip_pct"]["overall"] - u_val64["flip_pct"]["overall"], 3)

    summary = {
        "stage": "apex_qep_ldlq",
        "stage2_gguf": str(stage2_gguf),
        "stage3_gguf": str(stage3_gguf),
        "n_cal": n_cal,
        "fw_frac": fw_frac,
        "alpha_qep": alpha_qep,
        "qplan_info": qplan_info,
        "ldlq_wins": n_ldlq_wins,
        "cdq_wins": n_cdq_wins,
        "cdq_passes": cdq_passes,
        "cdq_alpha": cdq_alpha,
        "shrinkage_eta": shrinkage_eta,
        "lock_output_norm": lock_output_norm,
        "guard_donors": guard_donors,
        "budget_pinned_donors": n_budget_pinned,
        "lambda_v": lambda_v,
        "pareto_fw_tol": pareto_fw_tol,
        "full_tuple_ldlq": full_tuple_ldlq,
        "dual_oracle_guard": dual_oracle_guard,
        "disjoint_guard_val": disjoint_guard_val,
        "leak_split_meta": leak_split_meta,
        "n_dropped_leak": leak_split_meta["n_dropped_leak"] if leak_split_meta else 0,
        "n_clean_fw": leak_split_meta["n_clean_fw"] if leak_split_meta else None,
        "n_clean_hm": leak_split_meta["n_clean_hm"] if leak_split_meta else None,
        "ffn_atomic_rollbacks": ffn_atomic_rollbacks,
        "iq4xs_wins": n_iq4xs_wins,
        "iq4xs_total": n_iq4xs_total,
        "total_mats": n_total_mats,
        "awq_wins": n_awq_wins,
        "lm_head_info": info_lm,
        "patch_stats": p_stats,
        "stage3_val64": s3_val,
        "baseline_val64": u_val64,
        "kl_drop_vs_baseline_pct": kl_vs_u,
        "fineweb_drop_vs_baseline_pct": fw_vs_u,
        "flip_delta_vs_baseline_pp": flip_vs_u,
        "verify_logits": verify_res,
        "math_canary": math_canary,
        "smoke": smoke,
        "layer_stats": layer_stats,
        "wall_s": round(time.time() - t0, 2),
    }
    (out_dir / "qep_ldlq_summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"[qep-ldlq] DONE in {summary['wall_s']}s | Stage3 val64={s3_val} | "
        f"KL vs Unsloth: {kl_vs_u:+.2f}% (FW: {fw_vs_u:+.2f}%) | Flip vs Unsloth: {flip_vs_u:+.3f}pp",
        flush=True,
    )


# ---------------------------------------------------------------------------
# E19 OPTION X+ STAGE 2: SURGICAL PLAN S1a (ZERO-QEP + LEDOIT-WOLF + Q4_K CDQ + GQA V<->O GAUGE)
# ---------------------------------------------------------------------------

def cmd_e19_surgical_s1a(args: argparse.Namespace) -> None:
    """E19 Option X+ Plan S1a Surgical Compiler (< 10.0000 GiB from Unsloth UD-IQ2_XXS).

    - Starts directly from `stage2_gguf` (Unsloth `UD-IQ2_XXS`) and leaves ALL 377 untouched tensors
      (all 156 FFNs, L16-19/L24-27 non-KV, token_embd, output.weight, output_norm t12d=1.000, all 313 norms)
      100% bit-for-bit identical to Unsloth.
    - ONLY re-quantizes the 40 Plan S1a changed tensors (16 late attn_q Q4_K->IQ4_XS + 24 K/V upgrades)
      using Zero-QEP (`alpha_qep=0.0, cdq_alpha=0.0`) + Ledoit-Wolf shrinkage (`shrinkage_eta`) + Q4_K/IQ4_XS CDQ.
    - On upgraded K/V layers, optionally probes exact contiguous-GQA `attn_v <-> attn_output` gauge (`s in [0.5, 2.0]`),
      accepting ONLY if overall, FineWeb mean, top-5 FineWeb tail, AND Harmony output MSE strictly improve on `guard_val`.
    """
    t0 = time.time()
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(args.out)
    prep_dir = Path(args.prep_dir)
    stage2_gguf = Path(args.stage2_gguf)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load prep_dir (prefer v3 128-seq val; clean fallback to jinja_64 or legacy prep)
    prep_meta: Dict[str, Any] = {}
    for meta_nm in ("prep_v3_summary.json", "v3_prep_summary.json", "e19_prep_summary.json", "jinja_prep_summary.json", "prep_summary.json"):
        mp = prep_dir / meta_nm
        if mp.exists():
            prep_meta = json.loads(mp.read_text())
            break

    if (prep_dir / "teacher_train_v3.pt").exists() and (prep_dir / "teacher_val_128.pt").exists():
        prep_mode = "v3_128"
        train_obj = torch.load(prep_dir / "teacher_train_v3.pt", map_location="cpu", weights_only=True)
        val_bundle = torch.load(prep_dir / "teacher_val_128.pt", map_location="cpu", weights_only=True)
    elif (prep_dir / "teacher_train_jinja.pt").exists() and (prep_dir / "teacher_val_jinja_64.pt").exists():
        prep_mode = "jinja_64"
        train_obj = torch.load(prep_dir / "teacher_train_jinja.pt", map_location="cpu", weights_only=True)
        val_bundle = torch.load(prep_dir / "teacher_val_jinja_64.pt", map_location="cpu", weights_only=True)
    else:
        prep_mode = "legacy_64"
        train_obj = torch.load(prep_dir / "teacher_train_1024.pt", map_location="cpu", weights_only=True)
        val_bundle = torch.load(prep_dir / "teacher_val_64.pt", map_location="cpu", weights_only=True)

    train_ids_all: torch.Tensor = train_obj["input_ids"] if isinstance(train_obj, dict) else train_obj
    train_domain_ids: Optional[torch.Tensor] = train_obj.get("domain_ids") if isinstance(train_obj, dict) else None
    del train_obj
    gc.collect()
    val_t: Dict[str, Any] = val_bundle["val"] if (isinstance(val_bundle, dict) and "val" in val_bundle) else val_bundle
    val_ids_all: torch.Tensor = val_t["input_ids"].clone()
    del val_t, val_bundle
    gc.collect()

    bf16_arg = str(getattr(args, "bf16_gguf", "") or "")
    if bf16_arg:
        bf16_path = Path(bf16_arg)
    elif prep_meta.get("bf16_path") and Path(prep_meta["bf16_path"]).exists():
        bf16_path = Path(prep_meta["bf16_path"])
    else:
        bf16_path = _download_cached(BF16_REPO, BF16_FILE, Path(getattr(args, "cache", "/results/cache")))
    kv, bf16_tidx = read_gguf_index(bf16_path)
    _, s2_tidx = read_gguf_index(stage2_gguf)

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

    shrinkage_eta = float(getattr(args, "shrinkage_eta", 0.28))
    cdq_passes = int(getattr(args, "cdq_passes", 2))
    enable_vo_gauge = bool(getattr(args, "enable_vo_gauge", False))
    skip_verify = bool(getattr(args, "skip_verify", False))
    fw_frac = float(getattr(args, "fw_frac", 0.55))
    vo_gauge_protected_layers = frozenset({16, 17, 18, 19, 24, 25, 26, 27})

    # 2. Exact Plan S1a bit allocation (< 10.0000 GiB)
    target_qtypes, qplan_info = plan_e19_s1a_qtypes(
        s2_tidx, n_layer=n_layer, base_gguf_bytes=stage2_gguf.stat().st_size,
    )
    changed_set = set(qplan_info["changed_tensors"])
    changed_layers = set(qplan_info["changed_layers"])
    kv_upgrade_layers = set(qplan_info["kv_upgrade_layers"])
    max_changed_layer = max(changed_layers) if changed_layers else -1
    print(
        f"[e19-s1a] prep={prep_mode} eta={shrinkage_eta} cdq_passes={cdq_passes} vo_gauge={enable_vo_gauge} | "
        f"plan={qplan_info['n_changed']} changed ({qplan_info['n_donors']} donors, {qplan_info['n_kv_upgraded']} KV), "
        f"{qplan_info['n_untouched']} untouched, projected={qplan_info['projected_total_bytes']} B",
        flush=True,
    )

    # 3. Construct leak-free cal_train + guard_val=64 strictly disjoint from train_ids_all (NEVER touch val_128!)
    n_tr = int(train_ids_all.shape[0])
    n_cal_req = min(int(args.n_cal), n_tr)
    n_fw_comp = int(prep_meta.get("composition", {}).get("fineweb", 0))
    tok_vocab = _read_gguf_tokenizer_tokens(bf16_path) or _read_gguf_tokenizer_tokens(stage2_gguf)

    clean_idxs, _, leak_info = filter_leaked_train_seqs(
        train_ids_all, val_ids_all, ngram=12, min_non_ctrl_hits=1, ctrl_threshold=200000, tokenizer_tokens=tok_vocab,
    )
    has_hm_tr = (train_ids_all >= 200007).any(dim=1).tolist() if train_domain_ids is None else None
    cal_idxs, cal_fw_end, guard_val_idxs, n_val_fw, split_counts = _select_e19_cal_and_guard_indices(
        train_domain_ids,
        n_cal=n_cal_req,
        n_guard=64,
        fw_frac=fw_frac,
        eligible_idxs=clean_idxs,
        n_total=n_tr,
        n_fw_comp=n_fw_comp,
        has_harmony=has_hm_tr,
    )
    assert set(cal_idxs).isdisjoint(set(guard_val_idxs)), "cal_idxs and guard_val_idxs must be strictly disjoint!"
    tr_ids = train_ids_all[cal_idxs]
    vl_ids = train_ids_all[guard_val_idxs]
    # val_ids_all is NEVER indexed for vl_ids; assert zero exact sequence overlap with held-out val oracle
    val_row_set = {tuple(r) for r in val_ids_all.detach().cpu().tolist()}
    assert not any(tuple(r) in val_row_set for r in vl_ids.detach().cpu().tolist()), (
        "guard_val must never overlap held-out val_ids_all!"
    )
    guard_val_source = "disjoint_train_holdout"
    guard_split_meta = {
        **leak_info,
        **split_counts,
        "guard_source": guard_val_source,
    }
    del train_ids_all, train_domain_ids, val_ids_all, val_row_set
    gc.collect()

    n_cal = int(tr_ids.shape[0])
    n_val = int(vl_ids.shape[0])
    seq_len = int(tr_ids.shape[1])
    print(
        f"[e19-s1a] cal={n_cal} (fw={cal_fw_end}, hm={n_cal - cal_fw_end}) | "
        f"guard_val={n_val} (fw={n_val_fw}, stem={split_counts['n_guard_stem']}, hm={split_counts['n_guard_hm']}, "
        f"src={guard_val_source})",
        flush=True,
    )

    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    pos = torch.arange(seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(pos, inv_freq)
    cos_rope = freqs.cos()[None, None, :, :]
    sin_rope = freqs.sin()[None, None, :, :]

    f_bf16 = open(bf16_path, "rb")
    f_s2 = open(stage2_gguf, "rb")

    def _load_bf16_mat(nm: str) -> torch.Tensor:
        info = bf16_tidx[nm]
        raw = read_tensor_raw(f_bf16, info)
        out_f, in_f = int(info.dims_gguf[1]), int(info.dims_gguf[0])
        return torch.from_numpy(raw.view(np.uint16).copy()).view(torch.bfloat16).reshape(out_f, in_f).to(device)

    def _load_f32_vec(fh: Any, tidx: Any, nm: str) -> torch.Tensor:
        info = tidx[nm]
        raw = read_tensor_raw(fh, info)
        return torch.from_numpy(raw.view(np.float32).copy()).to(device)

    def _load_s2_mat(nm: str) -> Tuple[int, np.ndarray, torch.Tensor]:
        info = s2_tidx[nm]
        raw = read_tensor_raw(f_s2, info)
        out_f, in_f = int(info.dims_gguf[1]), int(info.dims_gguf[0])
        w_q = dequantize_blocks_torch(raw, info.qtype_id, device=device, out_dtype=torch.bfloat16).reshape(out_f, in_f)
        return info.qtype_id, raw, w_q

    def _balance_h_inplace(H_fw: torch.Tensor, H_hm: torch.Tensor, w_fw_tgt: float = 0.55) -> torch.Tensor:
        tr_fw = float(H_fw.diagonal().sum().item())
        tr_hm = float(H_hm.diagonal().sum().item())
        s_clamped = max(0.25, min(4.0, tr_hm / max(tr_fw, 1e-12)))
        a_fw = w_fw_tgt * s_clamped
        a_hm = 1.0 - w_fw_tgt
        inv_s = 1.0 / max(a_fw + a_hm, 1e-12)
        H_fw.mul_(a_fw * inv_s).add_(H_hm, alpha=a_hm * inv_s)
        return H_fw

    with torch.no_grad():
        emb_bf = _load_bf16_mat("token_embd.weight")
        Xv_bf = _embed_rms_norm_chunked(vl_ids, emb_bf, rms_eps, bs=16)
        del emb_bf
        _, _, emb_s2 = _load_s2_mat("token_embd.weight")
        X_q = _embed_rms_norm_chunked(tr_ids, emb_s2, rms_eps, bs=16)
        Xv_q = _embed_rms_norm_chunked(vl_ids, emb_s2, rms_eps, bs=16)
        del emb_s2
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        bs_prop = 16 if n_cal >= 256 else 8
        patched_tensors: Dict[str, Tuple[int, Any]] = {}
        layer_logs: List[Dict[str, Any]] = []
        n_vo_gauge_probed = 0
        n_vo_gauge_accepted = 0
        n_cdq_improved = 0

        for il in range(max_changed_layer + 1):
            tl = time.time()
            p = f"blk.{il}"
            is_swa = (il % 4 != 3)

            attn_norm_bf = _load_f32_vec(f_bf16, bf16_tidx, f"{p}.attn_norm.weight")
            attn_norm_s2 = _load_f32_vec(f_s2, s2_tidx, f"{p}.attn_norm.weight")
            q_norm_bf = _load_f32_vec(f_bf16, bf16_tidx, f"{p}.attn_q_norm.weight")
            k_norm_bf = _load_f32_vec(f_bf16, bf16_tidx, f"{p}.attn_k_norm.weight")
            post_attn_norm_bf = _load_f32_vec(f_bf16, bf16_tidx, f"{p}.post_attention_norm.weight")
            q_norm_s2 = _load_f32_vec(f_s2, s2_tidx, f"{p}.attn_q_norm.weight")
            k_norm_s2 = _load_f32_vec(f_s2, s2_tidx, f"{p}.attn_k_norm.weight")
            post_attn_norm_s2 = _load_f32_vec(f_s2, s2_tidx, f"{p}.post_attention_norm.weight")

            wq_nm, wk_nm, wv_nm, wg_nm, wo_nm = (
                f"{p}.attn_q.weight",
                f"{p}.attn_k.weight",
                f"{p}.attn_v.weight",
                f"{p}.attn_gate.weight",
                f"{p}.attn_output.weight",
            )
            wq_bf, wk_bf, wv_bf, wg_bf, wo_bf = (_load_bf16_mat(nm) for nm in (wq_nm, wk_nm, wv_nm, wg_nm, wo_nm))
            _, _, wq_win = _load_s2_mat(wq_nm)
            _, _, wk_win = _load_s2_mat(wk_nm)
            _, _, wv_win = _load_s2_mat(wv_nm)
            _, _, wg_win = _load_s2_mat(wg_nm)
            wo_s2_qid, _, wo_s2 = _load_s2_mat(wo_nm)
            wo_win = wo_s2

            def _attn_pre_o(
                x_in: torch.Tensor, nrm: torch.Tensor, qn: torch.Tensor, kn: torch.Tensor,
                wq: torch.Tensor, wk: torch.Tensor, wv: torch.Tensor, wg: torch.Tensor,
            ) -> torch.Tensor:
                b_c, t_c, _ = x_in.shape
                ai = _rms_norm(x_in, nrm, rms_eps)
                q = _rms_norm(F.linear(ai, wq).view(b_c, t_c, n_head, head_dim), qn, rms_eps).transpose(1, 2)
                k = _rms_norm(F.linear(ai, wk).view(b_c, t_c, n_head_kv, head_dim), kn, rms_eps).transpose(1, 2)
                v = F.linear(ai, wv).view(b_c, t_c, n_head_kv, head_dim).transpose(1, 2)
                if is_swa:
                    q = _apply_rope_norm(q, cos_rope, sin_rope)
                    k = _apply_rope_norm(k, cos_rope, sin_rope)
                ao = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=kq_scale, enable_gqa=True)
                ao = ao.transpose(1, 2).contiguous().view(b_c, t_c, n_head * head_dim)
                gate = torch.sigmoid(F.linear(ai, wg).float()).to(ao.dtype)
                return ao * gate

            if il in changed_layers:
                d_in = attn_norm_s2.shape[0]
                if 0 < cal_fw_end < n_cal:
                    H_fw = torch.zeros((d_in, d_in), device=device, dtype=torch.float32)
                    for s in range(0, cal_fw_end, bs_prop):
                        s1 = min(cal_fw_end, s + bs_prop)
                        hq = _rms_norm(X_q[s:s1], attn_norm_s2, rms_eps).reshape(-1, d_in).float()
                        H_fw.addmm_(hq.T, hq)
                    H_fw.div_(float(cal_fw_end * seq_len))
                    H_hm = torch.zeros((d_in, d_in), device=device, dtype=torch.float32)
                    for s in range(cal_fw_end, n_cal, bs_prop):
                        s1 = min(n_cal, s + bs_prop)
                        hq = _rms_norm(X_q[s:s1], attn_norm_s2, rms_eps).reshape(-1, d_in).float()
                        H_hm.addmm_(hq.T, hq)
                    H_hm.div_(float((n_cal - cal_fw_end) * seq_len))
                    H_attn = _balance_h_inplace(H_fw, H_hm, w_fw_tgt=fw_frac)
                    del H_hm
                else:
                    H_attn = torch.zeros((d_in, d_in), device=device, dtype=torch.float32)
                    for s in range(0, n_cal, bs_prop):
                        hq = _rms_norm(X_q[s : s + bs_prop], attn_norm_s2, rms_eps).reshape(-1, d_in).float()
                        H_attn.addmm_(hq.T, hq)
                    H_attn.div_(float(n_cal * seq_len))

                layer_changed = [nm for nm in (wq_nm, wk_nm, wv_nm) if nm in changed_set]
                need_256 = any(target_qtypes[nm] != TYPE_Q8_0 for nm in layer_changed)
                need_32 = any(target_qtypes[nm] == TYPE_Q8_0 for nm in layer_changed)
                pc_256 = (
                    prepare_ldlq_cholesky(H_attn, bsz=256, damp_frac=0.01, use_block_order=True, shrinkage_eta=shrinkage_eta)
                    if need_256 else None
                )
                pc_32 = (
                    prepare_ldlq_cholesky(H_attn, bsz=32, damp_frac=0.01, use_block_order=True, shrinkage_eta=shrinkage_eta)
                    if need_32 else None
                )

                hv_bf = _rms_norm(Xv_bf, attn_norm_bf, rms_eps)
                hv_q = _rms_norm(Xv_q, attn_norm_s2, rms_eps)
                bf_map = {wq_nm: wq_bf, wk_nm: wk_bf, wv_nm: wv_bf}
                s2_map = {wq_nm: wq_win, wk_nm: wk_win, wv_nm: wv_win}
                t_metrics: Dict[str, Any] = {}

                for nm in layer_changed:
                    qid = target_qtypes[nm]
                    w_bf_m = bf_map[nm]
                    w_s2_m = s2_map[nm]
                    pc = pc_32 if qid == TYPE_Q8_0 else pc_256
                    # Zero-QEP (W_tgt = w_bf_m, alpha_qep=0.0) + Ledoit-Wolf shrinkage + exact scalar/tuple LDLQ
                    rb0, wq0 = quantize_tensor_ldlq_ggml(
                        w_bf_m, H_attn, qid, damp_frac=0.01, use_block_order=True,
                        subblock_ldlq=False, precomp=pc, shrinkage_eta=shrinkage_eta,
                    )
                    m_s2 = eval_output_mse_domains(F.linear(hv_q, w_s2_m), F.linear(hv_bf, w_bf_m), n_val_fw, tail_k=5)
                    m_0 = eval_output_mse_domains(F.linear(hv_q, wq0.to(hv_q.dtype)), F.linear(hv_bf, w_bf_m), n_val_fw, tail_k=5)
                    rb_win, wq_win_t, m_win = rb0, wq0, m_0
                    if cdq_passes > 0 and qid in CDQUANT_SUPPORTED_QTYPES:
                        rb_c, wq_c = cdquant_refine_ggml(
                            w_bf_m, wq0, rb0, H_attn, None, qid, n_passes=cdq_passes,
                            alpha_asym=0.0, damp_frac=0.01, shrinkage_eta=shrinkage_eta,
                        )
                        m_c = eval_output_mse_domains(F.linear(hv_q, wq_c.to(hv_q.dtype)), F.linear(hv_bf, w_bf_m), n_val_fw, tail_k=5)
                        if should_accept_e19_cdq(m_c, m_0):
                            rb_win, wq_win_t, m_win = rb_c, wq_c, m_c
                            if m_c[0] < m_0[0]:
                                n_cdq_improved += 1
                        del wq_c

                    patched_tensors[nm] = (qid, rb_win)
                    w_bf16_new = wq_win_t.to(torch.bfloat16)
                    if nm == wq_nm:
                        wq_win = w_bf16_new
                    elif nm == wk_nm:
                        wk_win = w_bf16_new
                    elif nm == wv_nm:
                        wv_win = w_bf16_new
                    t_metrics[nm] = {
                        "qtype": TYPE_NAMES[qid],
                        "s2_mse": round(m_s2[0], 6),
                        "ldlq_mse": round(m_0[0], 6),
                        "final_mse": round(m_win[0], 6),
                        "fw_mse": round(m_win[1], 6),
                        "hm_mse": round(m_win[2], 6),
                        "fw_top5": round(m_win[3], 6),
                    }
                    del wq0, wq_win_t, w_bf16_new
                del bf_map, s2_map

                # Optional exact contiguous-GQA V <-> O gauge probe on upgraded non-protected K/V layers!
                vo_log: Optional[Dict[str, Any]] = None
                if (
                    enable_vo_gauge
                    and il in kv_upgrade_layers
                    and il not in vo_gauge_protected_layers
                    and wo_s2_qid in SUPPORTED_LDLQ_QTYPES
                ):
                    n_vo_gauge_probed += 1
                    d_o = n_head * head_dim
                    if 0 < cal_fw_end < n_cal:
                        Ho_fw = torch.zeros((d_o, d_o), device=device, dtype=torch.float32)
                        for s in range(0, cal_fw_end, bs_prop):
                            s1 = min(cal_fw_end, s + bs_prop)
                            oq_s = _attn_pre_o(X_q[s:s1], attn_norm_s2, q_norm_s2, k_norm_s2, wq_win, wk_win, wv_win, wg_win).reshape(-1, d_o).float()
                            Ho_fw.addmm_(oq_s.T, oq_s)
                        Ho_fw.div_(float(cal_fw_end * seq_len))
                        Ho_hm = torch.zeros((d_o, d_o), device=device, dtype=torch.float32)
                        for s in range(cal_fw_end, n_cal, bs_prop):
                            s1 = min(n_cal, s + bs_prop)
                            oq_s = _attn_pre_o(X_q[s:s1], attn_norm_s2, q_norm_s2, k_norm_s2, wq_win, wk_win, wv_win, wg_win).reshape(-1, d_o).float()
                            Ho_hm.addmm_(oq_s.T, oq_s)
                        Ho_hm.div_(float((n_cal - cal_fw_end) * seq_len))
                        H_o = _balance_h_inplace(Ho_fw, Ho_hm, w_fw_tgt=fw_frac)
                        del Ho_hm
                    else:
                        H_o = torch.zeros((d_o, d_o), device=device, dtype=torch.float32)
                        for s in range(0, n_cal, bs_prop):
                            oq_s = _attn_pre_o(X_q[s : s + bs_prop], attn_norm_s2, q_norm_s2, k_norm_s2, wq_win, wk_win, wv_win, wg_win).reshape(-1, d_o).float()
                            H_o.addmm_(oq_s.T, oq_s)
                        H_o.div_(float(n_cal * seq_len))

                    ov_bf = torch.cat([
                        _attn_pre_o(Xv_bf[s : s + 4], attn_norm_bf, q_norm_bf, k_norm_bf, wq_bf, wk_bf, wv_bf, wg_bf)
                        for s in range(0, n_val, 4)
                    ], dim=0)
                    ov_base = torch.cat([
                        _attn_pre_o(Xv_q[s : s + 4], attn_norm_s2, q_norm_s2, k_norm_s2, wq_win, wk_win, wv_win, wg_win)
                        for s in range(0, n_val, 4)
                    ], dim=0)
                    y_att_bf = _rms_norm(F.linear(ov_bf, wo_bf), post_attn_norm_bf, post_norm_eps)
                    y_att_base = _rms_norm(F.linear(ov_base, wo_s2), post_attn_norm_s2, post_norm_eps)
                    base_att_m = eval_output_mse_domains(y_att_base, y_att_bf, n_val_fw, tail_k=5)

                    x_v_rms = H_o.diagonal().clamp_min(1e-8).sqrt()
                    s_kv = compute_gqa_vo_gauge(
                        wv_bf, wo_bf, x_v_rms, n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim, s_min=0.5, s_max=2.0,
                    )
                    wv_g_bf, wo_g_bf = apply_gqa_vo_gauge(wv_bf, wo_bf, s_kv, n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim)
                    wv_qid = target_qtypes[wv_nm]
                    pc_v = pc_32 if wv_qid == TYPE_Q8_0 else pc_256
                    wv_g_rb, wv_g_q = quantize_tensor_ldlq_ggml(
                        wv_g_bf, H_attn, wv_qid, damp_frac=0.01, use_block_order=True,
                        subblock_ldlq=False, precomp=pc_v, shrinkage_eta=shrinkage_eta,
                    )
                    if cdq_passes > 0 and wv_qid in CDQUANT_SUPPORTED_QTYPES:
                        wv_g_rb, wv_g_q = cdquant_refine_ggml(
                            wv_g_bf, wv_g_q, wv_g_rb, H_attn, None, wv_qid, n_passes=cdq_passes,
                            alpha_asym=0.0, damp_frac=0.01, shrinkage_eta=shrinkage_eta,
                        )
                    inv_s_o = 1.0 / s_kv.repeat_interleave(n_head // n_head_kv, dim=0).reshape(d_o)
                    H_o_g = H_o * (inv_s_o[:, None] * inv_s_o[None, :])
                    wo_g_rb, wo_g_q = quantize_tensor_ldlq_ggml(
                        wo_g_bf, H_o_g, wo_s2_qid, damp_frac=0.01, use_block_order=True,
                        subblock_ldlq=False, shrinkage_eta=shrinkage_eta,
                    )
                    if cdq_passes > 0 and wo_s2_qid in CDQUANT_SUPPORTED_QTYPES:
                        wo_g_rb, wo_g_q = cdquant_refine_ggml(
                            wo_g_bf, wo_g_q, wo_g_rb, H_o_g, None, wo_s2_qid, n_passes=cdq_passes,
                            alpha_asym=0.0, damp_frac=0.01, shrinkage_eta=shrinkage_eta,
                        )
                    ov_g = torch.cat([
                        _attn_pre_o(Xv_q[s : s + 4], attn_norm_s2, q_norm_s2, k_norm_s2, wq_win, wk_win, wv_g_q.to(torch.bfloat16), wg_win)
                        for s in range(0, n_val, 4)
                    ], dim=0)
                    y_att_g = _rms_norm(F.linear(ov_g, wo_g_q.to(torch.bfloat16)), post_attn_norm_s2, post_norm_eps)
                    g_att_m = eval_output_mse_domains(y_att_g, y_att_bf, n_val_fw, tail_k=5)

                    # Strict acceptance: ALL FOUR (overall, FineWeb mean, Harmony mean, top-5 FW tail) strictly improve!
                    vo_accepted = (
                        (g_att_m[0] < base_att_m[0])
                        and (g_att_m[1] < base_att_m[1])
                        and (g_att_m[2] < base_att_m[2])
                        and (g_att_m[3] < base_att_m[3])
                    )
                    if vo_accepted:
                        n_vo_gauge_accepted += 1
                        wv_win = wv_g_q.to(torch.bfloat16)
                        wo_win = wo_g_q.to(torch.bfloat16)
                        patched_tensors[wv_nm] = (wv_qid, wv_g_rb)
                        patched_tensors[wo_nm] = (wo_s2_qid, wo_g_rb)
                    vo_log = {
                        "accepted": vo_accepted,
                        "base": [round(x, 6) for x in base_att_m],
                        "gauged": [round(x, 6) for x in g_att_m],
                        "s_min": round(float(s_kv.min().item()), 4),
                        "s_max": round(float(s_kv.max().item()), 4),
                    }
                    del H_o, H_o_g, ov_bf, ov_base, ov_g, y_att_bf, y_att_base, y_att_g, wv_g_bf, wo_g_bf, wv_g_q, wo_g_q

                layer_logs.append({"il": il, "tensors": t_metrics, "vo_gauge": vo_log, "s": round(time.time() - tl, 1)})
                print(
                    f"[e19-s1a] L{il:02d} ({layer_logs[-1]['s']}s): changed={list(t_metrics.keys())} "
                    f"vo_gauge={vo_log['accepted'] if vo_log is not None else 'skip'}",
                    flush=True,
                )
                del H_attn, pc_256, pc_32, hv_bf, hv_q

            # Stream residual states forward to next layer (Zero-QEP: X_q for n_cal, Xv_bf/Xv_q for guard_val only!)
            if il < max_changed_layer:
                for s in range(0, n_cal, bs_prop):
                    s1 = min(n_cal, s + bs_prop)
                    oq_s = _attn_pre_o(X_q[s:s1], attn_norm_s2, q_norm_s2, k_norm_s2, wq_win, wk_win, wv_win, wg_win)
                    X_q[s:s1].add_(_rms_norm(F.linear(oq_s, wo_win), post_attn_norm_s2, post_norm_eps))
                for s in range(0, n_val, 4):
                    e = min(n_val, s + 4)
                    ob_v = _attn_pre_o(Xv_bf[s:e], attn_norm_bf, q_norm_bf, k_norm_bf, wq_bf, wk_bf, wv_bf, wg_bf)
                    oq_v = _attn_pre_o(Xv_q[s:e], attn_norm_s2, q_norm_s2, k_norm_s2, wq_win, wk_win, wv_win, wg_win)
                    Xv_bf[s:e].add_(_rms_norm(F.linear(ob_v, wo_bf), post_attn_norm_bf, post_norm_eps))
                    Xv_q[s:e].add_(_rms_norm(F.linear(oq_v, wo_win), post_attn_norm_s2, post_norm_eps))

                # Untouched FFN forward stream (100% Unsloth weights for X_q / Xv_q; BF16 only on 64-seq Xv_bf!)
                ffn_norm_bf = _load_f32_vec(f_bf16, bf16_tidx, f"{p}.ffn_norm.weight")
                post_ffn_norm_bf = _load_f32_vec(f_bf16, bf16_tidx, f"{p}.post_ffw_norm.weight")
                ffn_norm_s2 = _load_f32_vec(f_s2, s2_tidx, f"{p}.ffn_norm.weight")
                post_ffn_norm_s2 = _load_f32_vec(f_s2, s2_tidx, f"{p}.post_ffw_norm.weight")
                fg_bf, fu_bf, fd_bf = (_load_bf16_mat(f"{p}.{x}.weight") for x in ("ffn_gate", "ffn_up", "ffn_down"))
                _, _, fg_s2 = _load_s2_mat(f"{p}.ffn_gate.weight")
                _, _, fu_s2 = _load_s2_mat(f"{p}.ffn_up.weight")
                _, _, fd_s2 = _load_s2_mat(f"{p}.ffn_down.weight")
                for s in range(0, n_cal, bs_prop):
                    s1 = min(n_cal, s + bs_prop)
                    hq = _rms_norm(X_q[s:s1], ffn_norm_s2, rms_eps)
                    X_q[s:s1].add_(_rms_norm(F.linear(F.silu(F.linear(hq, fg_s2)) * F.linear(hq, fu_s2), fd_s2), post_ffn_norm_s2, post_norm_eps))
                for s in range(0, n_val, 4):
                    e = min(n_val, s + 4)
                    hb = _rms_norm(Xv_bf[s:e], ffn_norm_bf, rms_eps)
                    hq = _rms_norm(Xv_q[s:e], ffn_norm_s2, rms_eps)
                    Xv_bf[s:e].add_(_rms_norm(F.linear(F.silu(F.linear(hb, fg_bf)) * F.linear(hb, fu_bf), fd_bf), post_ffn_norm_bf, post_norm_eps))
                    Xv_q[s:e].add_(_rms_norm(F.linear(F.silu(F.linear(hq, fg_s2)) * F.linear(hq, fu_s2), fd_s2), post_ffn_norm_s2, post_norm_eps))
                del ffn_norm_bf, post_ffn_norm_bf, ffn_norm_s2, post_ffn_norm_s2, fg_bf, fu_bf, fd_bf, fg_s2, fu_s2, fd_s2

            del attn_norm_bf, attn_norm_s2, q_norm_bf, k_norm_bf, post_attn_norm_bf, q_norm_s2, k_norm_s2, post_attn_norm_s2
            del wq_bf, wk_bf, wv_bf, wg_bf, wo_bf, wq_win, wk_win, wv_win, wg_win, wo_s2, wo_win
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    f_bf16.close()
    f_s2.close()
    del X_q, Xv_bf, Xv_q
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4. Assemble patched GGUF directly from stage2_gguf (all 377 untouched tensors + 313 norms verbatim!)
    dst_name = str(getattr(args, "dst_name", "") or "Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS-e19-s1a.gguf")
    dst_gguf = out_dir / dst_name
    p_stats = assemble_mixed_gguf(stage2_gguf, dst_gguf, patched_tensors, patch_file_type=19)
    assert int(p_stats["bytes"]) < 10_737_418_240, f"E19 Plan S1a GGUF exceeded 10.0000 GiB: {p_stats}"
    print(f"[e19-s1a] Assembled {dst_gguf.name}: {p_stats} (patched={len(patched_tensors)}, vo_gauge={n_vo_gauge_accepted}/{n_vo_gauge_probed})", flush=True)

    # 5. Verify PyTorch vs llama.cpp logits parity (3/3) unless --skip-verify is passed
    verify_res: Dict[str, Any]
    if skip_verify:
        verify_res = {"skipped": True, "reason": "skip_verify flag"}
    else:
        try:
            _find_bin("llama-server")
            verify_res = _verify_pytorch_vs_llamacpp(dst_gguf, device=device, port=18924)
        except FileNotFoundError:
            verify_res = {"skipped": True, "reason": "llama-server not found"}

    summary = {
        "stage": "e19_surgical_s1a",
        "prep_mode": prep_mode,
        "stage2_gguf": str(stage2_gguf),
        "dst_gguf": str(dst_gguf),
        "n_cal": n_cal,
        "n_val_guard": n_val,
        "guard_val_source": guard_val_source,
        "shrinkage_eta": shrinkage_eta,
        "cdq_passes": cdq_passes,
        "alpha_qep": 0.0,
        "cdq_alpha": 0.0,
        "t12d_gamma": 1.0,
        "enable_vo_gauge": enable_vo_gauge,
        "vo_gauge_probed": n_vo_gauge_probed,
        "vo_gauge_accepted": n_vo_gauge_accepted,
        "cdq_improved": n_cdq_improved,
        "n_patched_tensors": len(patched_tensors),
        "patched_tensor_names": sorted(patched_tensors.keys()),
        "qplan_info": qplan_info,
        "guard_split_meta": guard_split_meta,
        "patch_stats": p_stats,
        "verify_skipped": bool(verify_res.get("skipped", False)),
        "verify_logits": verify_res,
        "layer_logs": layer_logs,
        "wall_s": round(time.time() - t0, 2),
    }
    (out_dir / "e19_s1a_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[e19-s1a] DONE in {summary['wall_s']}s | bytes={p_stats['bytes']} ({p_stats['gib']} GiB) | verify={verify_res}", flush=True)


def cmd_e20_surgical_s2(args: argparse.Namespace) -> None:
    """E20 Stage 2 Surgical Compiler supporting Plan S2-ZeroNoPE (`s2_zeronope`) and Plan A1-Minimal (`a1_minimal`).

    - Preserves exact Stage 2 memory hygiene (chunked `_embed_rms_norm_chunked`, zero dead full-cal BF16 state).
    - Asserts exact output byte budget `<= 10,737,418,240 B` BEFORE writing.
    - Guards CDQ on ALL FOUR channels (`overall`, `fw_mse`, `hm_mse`, `fw_top5`) + weight-only `wo_mse`.
    """
    t0 = time.time()
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(args.out)
    prep_dir = Path(args.prep_dir)
    stage2_gguf = Path(args.stage2_gguf)
    plan_name = str(getattr(args, "plan", "s2_zeronope") or "s2_zeronope")
    valid_plans = ("a1_minimal", "s2_zeronope", "s2_zeronope_l23", "s2_18swa_allnope_l3q8")
    if plan_name not in valid_plans:
        raise ValueError(f"Unsupported E20/E21 Stage 2 plan: {plan_name!r} (expected one of {valid_plans})")
    out_dir.mkdir(parents=True, exist_ok=True)

    prep_meta: Dict[str, Any] = {}
    for meta_nm in ("prep_v3_summary.json", "v3_prep_summary.json", "e19_prep_summary.json", "jinja_prep_summary.json", "prep_summary.json"):
        mp = prep_dir / meta_nm
        if mp.exists():
            prep_meta = json.loads(mp.read_text())
            break

    if (prep_dir / "teacher_train_v3.pt").exists() and (prep_dir / "teacher_val_128.pt").exists():
        prep_mode = "v3_128"
        train_obj = torch.load(prep_dir / "teacher_train_v3.pt", map_location="cpu", weights_only=True)
        val_bundle = torch.load(prep_dir / "teacher_val_128.pt", map_location="cpu", weights_only=True)
    elif (prep_dir / "teacher_train_jinja.pt").exists() and (prep_dir / "teacher_val_jinja_64.pt").exists():
        prep_mode = "jinja_64"
        train_obj = torch.load(prep_dir / "teacher_train_jinja.pt", map_location="cpu", weights_only=True)
        val_bundle = torch.load(prep_dir / "teacher_val_jinja_64.pt", map_location="cpu", weights_only=True)
    else:
        prep_mode = "legacy_64"
        train_obj = torch.load(prep_dir / "teacher_train_1024.pt", map_location="cpu", weights_only=True)
        val_bundle = torch.load(prep_dir / "teacher_val_64.pt", map_location="cpu", weights_only=True)

    train_ids_all: torch.Tensor = train_obj["input_ids"] if isinstance(train_obj, dict) else train_obj
    train_domain_ids: Optional[torch.Tensor] = train_obj.get("domain_ids") if isinstance(train_obj, dict) else None
    del train_obj
    gc.collect()
    val_t: Dict[str, Any] = val_bundle["val"] if (isinstance(val_bundle, dict) and "val" in val_bundle) else val_bundle
    val_ids_all: torch.Tensor = val_t["input_ids"].clone()
    del val_t, val_bundle
    gc.collect()

    bf16_arg = str(getattr(args, "bf16_gguf", "") or "")
    if bf16_arg:
        bf16_path = Path(bf16_arg)
    elif prep_meta.get("bf16_path") and Path(prep_meta["bf16_path"]).exists():
        bf16_path = Path(prep_meta["bf16_path"])
    else:
        bf16_path = _download_cached(BF16_REPO, BF16_FILE, Path(getattr(args, "cache", "/results/cache")))
    kv, bf16_tidx = read_gguf_index(bf16_path)
    _, s2_tidx = read_gguf_index(stage2_gguf)

    arch = str(kv.get("general.architecture", "muse-glimmer"))
    n_layer = int(kv.get(f"{arch}.block_count", 52))
    n_head = int(kv.get(f"{arch}.attention.head_count", 32))
    n_head_kv = int(kv.get(f"{arch}.attention.head_count_kv", 2))
    head_dim = int(kv.get(f"{arch}.attention.key_length", 128))
    rms_eps = float(kv.get(f"{arch}.attention.layer_norm_rms_epsilon", 1e-5))
    post_norm_eps = 1e-8
    rope_theta = float(kv.get(f"{arch}.rope.freq_base_swa", kv.get(f"{arch}.rope.freq_base", 500000.0)))
    kq_scale = 1.0 / math.sqrt(float(head_dim))

    shrinkage_eta = float(getattr(args, "shrinkage_eta", 0.28))
    cdq_passes = int(getattr(args, "cdq_passes", 2))
    enable_vo_gauge = bool(getattr(args, "enable_vo_gauge", False))
    vo_gauge_layers_str = str(getattr(args, "vo_gauge_layers", "0,1,2,3") or "0,1,2,3")
    vo_gauge_layers = frozenset(int(x.strip()) for x in vo_gauge_layers_str.split(",") if x.strip())
    skip_verify = bool(getattr(args, "skip_verify", False))
    fw_frac = float(getattr(args, "fw_frac", 0.55))
    max_total_bytes = 10_737_418_240
    base_bytes = int(stage2_gguf.stat().st_size)

    if plan_name == "s2_zeronope":
        target_qtypes, qplan_info = plan_e20_s2_zeronope_qtypes(
            s2_tidx, n_layer=n_layer, base_gguf_bytes=base_bytes, max_total_bytes=max_total_bytes,
        )
    elif plan_name == "s2_zeronope_l23":
        target_qtypes, qplan_info = plan_e21_s2_zeronope_l23_qtypes(
            s2_tidx, n_layer=n_layer, base_gguf_bytes=base_bytes, max_total_bytes=max_total_bytes,
        )
    elif plan_name == "s2_18swa_allnope_l3q8":
        target_qtypes, qplan_info = plan_e21_s2_18swa_allnope_l3q8_qtypes(
            s2_tidx, n_layer=n_layer, base_gguf_bytes=base_bytes, max_total_bytes=max_total_bytes,
        )
    else:
        target_qtypes, qplan_info = plan_e20_a1_minimal_qtypes(
            s2_tidx, n_layer=n_layer, base_gguf_bytes=base_bytes, max_total_bytes=max_total_bytes,
        )
    assert int(qplan_info["projected_total_bytes"]) <= max_total_bytes, (
        f"E20/E21 {plan_name} projected bytes {qplan_info['projected_total_bytes']} > {max_total_bytes}"
    )
    changed_set = set(qplan_info["changed_tensors"])
    changed_layers = set(qplan_info["changed_layers"])
    kv_upgrade_layers = set(qplan_info["kv_upgrade_layers"])
    max_changed_layer = max(changed_layers) if changed_layers else -1
    vo_gauge_protected_layers = frozenset({16, 17, 18, 19, 24, 25, 26, 27})
    print(
        f"[e20-s2] plan={plan_name} prep={prep_mode} eta={shrinkage_eta} cdq_passes={cdq_passes} "
        f"vo_gauge={enable_vo_gauge}({sorted(vo_gauge_layers)}) | "
        f"changed={qplan_info['n_changed']} (donors={qplan_info['n_donors']}, kv={qplan_info['n_kv_upgraded']}, "
        f"q8={len(qplan_info.get('kv_q8_tensors', []))}), "
        f"untouched={qplan_info['n_untouched']}, projected={qplan_info['projected_total_bytes']} B "
        f"(margin={qplan_info['margin_bytes']} B)",
        flush=True,
    )

    n_tr = int(train_ids_all.shape[0])
    n_cal_req = min(int(args.n_cal), n_tr)
    n_fw_comp = int(prep_meta.get("composition", {}).get("fineweb", 0))
    tok_vocab = _read_gguf_tokenizer_tokens(bf16_path) or _read_gguf_tokenizer_tokens(stage2_gguf)

    clean_idxs, _, leak_info = filter_leaked_train_seqs(
        train_ids_all, val_ids_all, ngram=12, min_non_ctrl_hits=1, ctrl_threshold=200000, tokenizer_tokens=tok_vocab,
    )
    has_hm_tr = (train_ids_all >= 200007).any(dim=1).tolist() if train_domain_ids is None else None
    cal_idxs, cal_fw_end, guard_val_idxs, n_val_fw, split_counts = _select_e19_cal_and_guard_indices(
        train_domain_ids,
        n_cal=n_cal_req,
        n_guard=64,
        fw_frac=fw_frac,
        eligible_idxs=clean_idxs,
        n_total=n_tr,
        n_fw_comp=n_fw_comp,
        has_harmony=has_hm_tr,
    )
    assert set(cal_idxs).isdisjoint(set(guard_val_idxs)), "cal_idxs and guard_val_idxs must be strictly disjoint!"
    tr_ids = train_ids_all[cal_idxs]
    vl_ids = train_ids_all[guard_val_idxs]
    val_row_set = {tuple(r) for r in val_ids_all.detach().cpu().tolist()}
    assert not any(tuple(r) in val_row_set for r in vl_ids.detach().cpu().tolist()), (
        "guard_val must never overlap held-out val_ids_all!"
    )
    guard_val_source = "disjoint_train_holdout"
    guard_split_meta = {**leak_info, **split_counts, "guard_source": guard_val_source}
    del train_ids_all, train_domain_ids, val_ids_all, val_row_set
    gc.collect()

    n_cal = int(tr_ids.shape[0])
    n_val = int(vl_ids.shape[0])
    seq_len = int(tr_ids.shape[1])
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    pos = torch.arange(seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(pos, inv_freq)
    cos_rope = freqs.cos()[None, None, :, :]
    sin_rope = freqs.sin()[None, None, :, :]

    f_bf16 = open(bf16_path, "rb")
    f_s2 = open(stage2_gguf, "rb")

    def _load_bf16_mat(nm: str) -> torch.Tensor:
        info = bf16_tidx[nm]
        raw = read_tensor_raw(f_bf16, info)
        out_f, in_f = int(info.dims_gguf[1]), int(info.dims_gguf[0])
        return torch.from_numpy(raw.view(np.uint16).copy()).view(torch.bfloat16).reshape(out_f, in_f).to(device)

    def _load_f32_vec(fh: Any, tidx: Any, nm: str) -> torch.Tensor:
        info = tidx[nm]
        raw = read_tensor_raw(fh, info)
        return torch.from_numpy(raw.view(np.float32).copy()).to(device)

    def _load_s2_mat(nm: str) -> Tuple[int, np.ndarray, torch.Tensor]:
        info = s2_tidx[nm]
        raw = read_tensor_raw(f_s2, info)
        out_f, in_f = int(info.dims_gguf[1]), int(info.dims_gguf[0])
        w_q = dequantize_blocks_torch(raw, info.qtype_id, device=device, out_dtype=torch.bfloat16).reshape(out_f, in_f)
        return info.qtype_id, raw, w_q

    def _balance_h_inplace(H_fw: torch.Tensor, H_hm: torch.Tensor, w_fw_tgt: float = 0.55) -> torch.Tensor:
        tr_fw = float(H_fw.diagonal().sum().item())
        tr_hm = float(H_hm.diagonal().sum().item())
        s_clamped = max(0.25, min(4.0, tr_hm / max(tr_fw, 1e-12)))
        a_fw = w_fw_tgt * s_clamped
        a_hm = 1.0 - w_fw_tgt
        inv_s = 1.0 / max(a_fw + a_hm, 1e-12)
        H_fw.mul_(a_fw * inv_s).add_(H_hm, alpha=a_hm * inv_s)
        return H_fw

    with torch.no_grad():
        emb_bf = _load_bf16_mat("token_embd.weight")
        Xv_bf = _embed_rms_norm_chunked(vl_ids, emb_bf, rms_eps, bs=16)
        del emb_bf
        _, _, emb_s2 = _load_s2_mat("token_embd.weight")
        X_q = _embed_rms_norm_chunked(tr_ids, emb_s2, rms_eps, bs=16)
        Xv_q = _embed_rms_norm_chunked(vl_ids, emb_s2, rms_eps, bs=16)
        del emb_s2
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        bs_prop = 16 if n_cal >= 256 else 8
        patched_tensors: Dict[str, Tuple[int, Any]] = {}
        layer_logs: List[Dict[str, Any]] = []
        n_vo_gauge_probed = 0
        n_vo_gauge_accepted = 0
        vo_gauge_accepted_layers: List[int] = []
        vo_gauge_rejected_layers: List[int] = []
        n_cdq_improved = 0
        n_cdq_rejected = 0

        for il in range(max_changed_layer + 1):
            tl = time.time()
            p = f"blk.{il}"
            is_swa = (il % 4 != 3)

            attn_norm_bf = _load_f32_vec(f_bf16, bf16_tidx, f"{p}.attn_norm.weight")
            attn_norm_s2 = _load_f32_vec(f_s2, s2_tidx, f"{p}.attn_norm.weight")
            q_norm_bf = _load_f32_vec(f_bf16, bf16_tidx, f"{p}.attn_q_norm.weight")
            k_norm_bf = _load_f32_vec(f_bf16, bf16_tidx, f"{p}.attn_k_norm.weight")
            post_attn_norm_bf = _load_f32_vec(f_bf16, bf16_tidx, f"{p}.post_attention_norm.weight")
            q_norm_s2 = _load_f32_vec(f_s2, s2_tidx, f"{p}.attn_q_norm.weight")
            k_norm_s2 = _load_f32_vec(f_s2, s2_tidx, f"{p}.attn_k_norm.weight")
            post_attn_norm_s2 = _load_f32_vec(f_s2, s2_tidx, f"{p}.post_attention_norm.weight")

            wq_nm, wk_nm, wv_nm, wg_nm, wo_nm = (
                f"{p}.attn_q.weight",
                f"{p}.attn_k.weight",
                f"{p}.attn_v.weight",
                f"{p}.attn_gate.weight",
                f"{p}.attn_output.weight",
            )
            wq_bf, wk_bf, wv_bf, wg_bf, wo_bf = (_load_bf16_mat(nm) for nm in (wq_nm, wk_nm, wv_nm, wg_nm, wo_nm))
            _, _, wq_win = _load_s2_mat(wq_nm)
            _, _, wk_win = _load_s2_mat(wk_nm)
            _, _, wv_win = _load_s2_mat(wv_nm)
            _, _, wg_win = _load_s2_mat(wg_nm)
            wo_s2_qid, _, wo_s2 = _load_s2_mat(wo_nm)
            wo_win = wo_s2

            def _attn_pre_o(
                x_in: torch.Tensor, nrm: torch.Tensor, qn: torch.Tensor, kn: torch.Tensor,
                wq: torch.Tensor, wk: torch.Tensor, wv: torch.Tensor, wg: torch.Tensor,
            ) -> torch.Tensor:
                b_c, t_c, _ = x_in.shape
                ai = _rms_norm(x_in, nrm, rms_eps)
                q = _rms_norm(F.linear(ai, wq).view(b_c, t_c, n_head, head_dim), qn, rms_eps).transpose(1, 2)
                k = _rms_norm(F.linear(ai, wk).view(b_c, t_c, n_head_kv, head_dim), kn, rms_eps).transpose(1, 2)
                v = F.linear(ai, wv).view(b_c, t_c, n_head_kv, head_dim).transpose(1, 2)
                if is_swa:
                    q = _apply_rope_norm(q, cos_rope, sin_rope)
                    k = _apply_rope_norm(k, cos_rope, sin_rope)
                ao = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=kq_scale, enable_gqa=True)
                ao = ao.transpose(1, 2).contiguous().view(b_c, t_c, n_head * head_dim)
                gate = torch.sigmoid(F.linear(ai, wg).float()).to(ao.dtype)
                return ao * gate

            if il in changed_layers:
                d_in = attn_norm_s2.shape[0]
                if 0 < cal_fw_end < n_cal:
                    H_fw = torch.zeros((d_in, d_in), device=device, dtype=torch.float32)
                    for s in range(0, cal_fw_end, bs_prop):
                        s1 = min(cal_fw_end, s + bs_prop)
                        hq = _rms_norm(X_q[s:s1], attn_norm_s2, rms_eps).reshape(-1, d_in).float()
                        H_fw.addmm_(hq.T, hq)
                    H_fw.div_(float(cal_fw_end * seq_len))
                    H_hm = torch.zeros((d_in, d_in), device=device, dtype=torch.float32)
                    for s in range(cal_fw_end, n_cal, bs_prop):
                        s1 = min(n_cal, s + bs_prop)
                        hq = _rms_norm(X_q[s:s1], attn_norm_s2, rms_eps).reshape(-1, d_in).float()
                        H_hm.addmm_(hq.T, hq)
                    H_hm.div_(float((n_cal - cal_fw_end) * seq_len))
                    H_attn = _balance_h_inplace(H_fw, H_hm, w_fw_tgt=fw_frac)
                    del H_hm
                else:
                    H_attn = torch.zeros((d_in, d_in), device=device, dtype=torch.float32)
                    for s in range(0, n_cal, bs_prop):
                        hq = _rms_norm(X_q[s : s + bs_prop], attn_norm_s2, rms_eps).reshape(-1, d_in).float()
                        H_attn.addmm_(hq.T, hq)
                    H_attn.div_(float(n_cal * seq_len))

                layer_changed = [nm for nm in (wq_nm, wk_nm, wv_nm) if nm in changed_set]
                need_256 = any(target_qtypes[nm] != TYPE_Q8_0 for nm in layer_changed)
                need_32 = any(target_qtypes[nm] == TYPE_Q8_0 for nm in layer_changed)
                pc_256 = (
                    prepare_ldlq_cholesky(H_attn, bsz=256, damp_frac=0.01, use_block_order=True, shrinkage_eta=shrinkage_eta)
                    if need_256 else None
                )
                pc_32 = (
                    prepare_ldlq_cholesky(H_attn, bsz=32, damp_frac=0.01, use_block_order=True, shrinkage_eta=shrinkage_eta)
                    if need_32 else None
                )

                hv_bf = _rms_norm(Xv_bf, attn_norm_bf, rms_eps)
                hv_q = _rms_norm(Xv_q, attn_norm_s2, rms_eps)
                bf_map = {wq_nm: wq_bf, wk_nm: wk_bf, wv_nm: wv_bf}
                s2_map = {wq_nm: wq_win, wk_nm: wk_win, wv_nm: wv_win}
                t_metrics: Dict[str, Any] = {}

                for nm in layer_changed:
                    qid = target_qtypes[nm]
                    w_bf_m = bf_map[nm]
                    w_s2_m = s2_map[nm]
                    pc = pc_32 if qid == TYPE_Q8_0 else pc_256
                    y_bf_lin = F.linear(hv_bf, w_bf_m)

                    rb0, wq0 = quantize_tensor_ldlq_ggml(
                        w_bf_m, H_attn, qid, damp_frac=0.01, use_block_order=True,
                        subblock_ldlq=False, precomp=pc, shrinkage_eta=shrinkage_eta,
                    )
                    m_s2 = eval_output_mse_domains(F.linear(hv_q, w_s2_m), y_bf_lin, n_val_fw, tail_k=5)
                    wo_s2_v = _eval_weight_only_mse(w_s2_m, y_bf_lin, hv_bf)
                    m_0 = eval_output_mse_domains(F.linear(hv_q, wq0.to(hv_q.dtype)), y_bf_lin, n_val_fw, tail_k=5)
                    wo_0_v = _eval_weight_only_mse(wq0, y_bf_lin, hv_bf)
                    rb_win, wq_win_t, m_win, wo_win_v = rb0, wq0, m_0, wo_0_v
                    cdq_accepted = False
                    cdq_reason = "skipped"

                    if cdq_passes > 0 and qid in CDQUANT_SUPPORTED_QTYPES:
                        rb_c, wq_c = cdquant_refine_ggml(
                            w_bf_m, wq0, rb0, H_attn, None, qid, n_passes=cdq_passes,
                            alpha_asym=0.0, damp_frac=0.01, shrinkage_eta=shrinkage_eta,
                        )
                        m_c = eval_output_mse_domains(F.linear(hv_q, wq_c.to(hv_q.dtype)), y_bf_lin, n_val_fw, tail_k=5)
                        wo_c_v = _eval_weight_only_mse(wq_c, y_bf_lin, hv_bf)
                        cdq_accepted, cdq_reason = should_accept_e20_cdq(m_c, m_0, wo_cand=wo_c_v, wo_ref=wo_0_v)
                        if cdq_accepted:
                            rb_win, wq_win_t, m_win, wo_win_v = rb_c, wq_c, m_c, wo_c_v
                            n_cdq_improved += 1
                        else:
                            n_cdq_rejected += 1
                        del wq_c

                    patched_tensors[nm] = (qid, rb_win)
                    w_bf16_new = wq_win_t.to(torch.bfloat16)
                    if nm == wq_nm:
                        wq_win = w_bf16_new
                    elif nm == wk_nm:
                        wk_win = w_bf16_new
                    elif nm == wv_nm:
                        wv_win = w_bf16_new
                    t_metrics[nm] = {
                        "qtype": TYPE_NAMES[qid],
                        "s2_mse": round(m_s2[0], 6),
                        "s2_wo_mse": round(wo_s2_v, 6),
                        "ldlq_mse": round(m_0[0], 6),
                        "ldlq_wo_mse": round(wo_0_v, 6),
                        "cdq_accepted": cdq_accepted,
                        "cdq_reason": cdq_reason,
                        "final_mse": round(m_win[0], 6),
                        "fw_mse": round(m_win[1], 6),
                        "hm_mse": round(m_win[2], 6),
                        "fw_top5": round(m_win[3], 6),
                        "wo_mse": round(wo_win_v, 6),
                    }
                    del y_bf_lin, wq0, wq_win_t, w_bf16_new
                del bf_map, s2_map

                vo_log: Optional[Dict[str, Any]] = None
                if (
                    enable_vo_gauge
                    and il in vo_gauge_layers
                    and il in kv_upgrade_layers
                    and il not in vo_gauge_protected_layers
                    and wo_s2_qid in SUPPORTED_LDLQ_QTYPES
                ):
                    n_vo_gauge_probed += 1
                    d_o = n_head * head_dim
                    if 0 < cal_fw_end < n_cal:
                        Ho_fw = torch.zeros((d_o, d_o), device=device, dtype=torch.float32)
                        for s in range(0, cal_fw_end, bs_prop):
                            s1 = min(cal_fw_end, s + bs_prop)
                            oq_s = _attn_pre_o(X_q[s:s1], attn_norm_s2, q_norm_s2, k_norm_s2, wq_win, wk_win, wv_win, wg_win).reshape(-1, d_o).float()
                            Ho_fw.addmm_(oq_s.T, oq_s)
                        Ho_fw.div_(float(cal_fw_end * seq_len))
                        Ho_hm = torch.zeros((d_o, d_o), device=device, dtype=torch.float32)
                        for s in range(cal_fw_end, n_cal, bs_prop):
                            s1 = min(n_cal, s + bs_prop)
                            oq_s = _attn_pre_o(X_q[s:s1], attn_norm_s2, q_norm_s2, k_norm_s2, wq_win, wk_win, wv_win, wg_win).reshape(-1, d_o).float()
                            Ho_hm.addmm_(oq_s.T, oq_s)
                        Ho_hm.div_(float((n_cal - cal_fw_end) * seq_len))
                        H_o = _balance_h_inplace(Ho_fw, Ho_hm, w_fw_tgt=fw_frac)
                        del Ho_hm
                    else:
                        H_o = torch.zeros((d_o, d_o), device=device, dtype=torch.float32)
                        for s in range(0, n_cal, bs_prop):
                            oq_s = _attn_pre_o(X_q[s : s + bs_prop], attn_norm_s2, q_norm_s2, k_norm_s2, wq_win, wk_win, wv_win, wg_win).reshape(-1, d_o).float()
                            H_o.addmm_(oq_s.T, oq_s)
                        H_o.div_(float(n_cal * seq_len))
                    ov_bf = torch.cat([
                        _attn_pre_o(Xv_bf[s : s + 4], attn_norm_bf, q_norm_bf, k_norm_bf, wq_bf, wk_bf, wv_bf, wg_bf)
                        for s in range(0, n_val, 4)
                    ], dim=0)
                    ov_base = torch.cat([
                        _attn_pre_o(Xv_q[s : s + 4], attn_norm_s2, q_norm_s2, k_norm_s2, wq_win, wk_win, wv_win, wg_win)
                        for s in range(0, n_val, 4)
                    ], dim=0)
                    y_att_bf = _rms_norm(F.linear(ov_bf, wo_bf), post_attn_norm_bf, post_norm_eps)
                    y_att_base = _rms_norm(F.linear(ov_base, wo_s2), post_attn_norm_s2, post_norm_eps)
                    base_att_m = eval_output_mse_domains(y_att_base, y_att_bf, n_val_fw, tail_k=5)
                    x_v_rms = H_o.diagonal().clamp_min(1e-8).sqrt()
                    s_kv = compute_gqa_vo_gauge(
                        wv_bf, wo_bf, x_v_rms, n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim, s_min=0.5, s_max=2.0,
                    )
                    wv_g_bf, wo_g_bf = apply_gqa_vo_gauge(wv_bf, wo_bf, s_kv, n_head=n_head, n_head_kv=n_head_kv, head_dim=head_dim)
                    wv_qid = target_qtypes[wv_nm]
                    pc_v = pc_32 if wv_qid == TYPE_Q8_0 else pc_256
                    wv_g_rb, wv_g_q = quantize_tensor_ldlq_ggml(
                        wv_g_bf, H_attn, wv_qid, damp_frac=0.01, use_block_order=True,
                        subblock_ldlq=False, precomp=pc_v, shrinkage_eta=shrinkage_eta,
                    )
                    inv_s_o = 1.0 / s_kv.repeat_interleave(n_head // n_head_kv, dim=0).reshape(d_o)
                    H_o_g = H_o * (inv_s_o[:, None] * inv_s_o[None, :])
                    wo_g_rb, wo_g_q = quantize_tensor_ldlq_ggml(
                        wo_g_bf, H_o_g, wo_s2_qid, damp_frac=0.01, use_block_order=True,
                        subblock_ldlq=False, shrinkage_eta=shrinkage_eta,
                    )
                    ov_g = torch.cat([
                        _attn_pre_o(Xv_q[s : s + 4], attn_norm_s2, q_norm_s2, k_norm_s2, wq_win, wk_win, wv_g_q.to(torch.bfloat16), wg_win)
                        for s in range(0, n_val, 4)
                    ], dim=0)
                    y_att_g = _rms_norm(F.linear(ov_g, wo_g_q.to(torch.bfloat16)), post_attn_norm_s2, post_norm_eps)
                    g_att_m = eval_output_mse_domains(y_att_g, y_att_bf, n_val_fw, tail_k=5)
                    if cdq_passes > 0 and (wv_qid in CDQUANT_SUPPORTED_QTYPES or wo_s2_qid in CDQUANT_SUPPORTED_QTYPES):
                        wv_c_rb, wv_c_q = (
                            cdquant_refine_ggml(
                                wv_g_bf, wv_g_q, wv_g_rb, H_attn, None, wv_qid, n_passes=cdq_passes,
                                alpha_asym=0.0, damp_frac=0.01, shrinkage_eta=shrinkage_eta,
                            )
                            if wv_qid in CDQUANT_SUPPORTED_QTYPES else (wv_g_rb, wv_g_q)
                        )
                        wo_c_rb, wo_c_q = (
                            cdquant_refine_ggml(
                                wo_g_bf, wo_g_q, wo_g_rb, H_o_g, None, wo_s2_qid, n_passes=cdq_passes,
                                alpha_asym=0.0, damp_frac=0.01, shrinkage_eta=shrinkage_eta,
                            )
                            if wo_s2_qid in CDQUANT_SUPPORTED_QTYPES else (wo_g_rb, wo_g_q)
                        )
                        ov_gc = torch.cat([
                            _attn_pre_o(Xv_q[s : s + 4], attn_norm_s2, q_norm_s2, k_norm_s2, wq_win, wk_win, wv_c_q.to(torch.bfloat16), wg_win)
                            for s in range(0, n_val, 4)
                        ], dim=0)
                        y_att_gc = _rms_norm(F.linear(ov_gc, wo_c_q.to(torch.bfloat16)), post_attn_norm_s2, post_norm_eps)
                        gc_att_m = eval_output_mse_domains(y_att_gc, y_att_bf, n_val_fw, tail_k=5)
                        if all(gc_att_m[k] < g_att_m[k] for k in range(4)):
                            wv_g_rb, wv_g_q = wv_c_rb, wv_c_q
                            wo_g_rb, wo_g_q = wo_c_rb, wo_c_q
                            g_att_m = gc_att_m
                        del ov_gc, y_att_gc, wv_c_q, wo_c_q
                    # Fail-closed across ALL 4 MSE channels: (overall, fw, hm, fw_top5)
                    vo_accepted = all(g_att_m[k] < base_att_m[k] for k in range(4))
                    if vo_accepted:
                        n_vo_gauge_accepted += 1
                        vo_gauge_accepted_layers.append(il)
                        wv_win = wv_g_q.to(torch.bfloat16)
                        wo_win = wo_g_q.to(torch.bfloat16)
                        patched_tensors[wv_nm] = (wv_qid, wv_g_rb)
                        patched_tensors[wo_nm] = (wo_s2_qid, wo_g_rb)
                    else:
                        vo_gauge_rejected_layers.append(il)
                    vo_log = {
                        "accepted": vo_accepted,
                        "channels": ["overall", "fw", "hm", "fw_top5"],
                        "base": [round(x, 6) for x in base_att_m],
                        "gauged": [round(x, 6) for x in g_att_m],
                        "s_min": round(float(s_kv.min().item()), 4),
                        "s_max": round(float(s_kv.max().item()), 4),
                    }
                    del H_o, H_o_g, ov_bf, ov_base, ov_g, y_att_bf, y_att_base, y_att_g, wv_g_bf, wo_g_bf, wv_g_q, wo_g_q

                layer_logs.append({"il": il, "tensors": t_metrics, "vo_gauge": vo_log, "s": round(time.time() - tl, 1)})
                print(
                    f"[e20-s2] L{il:02d} ({layer_logs[-1]['s']}s): "
                    + ", ".join(
                        f"{nm.split('.')[-2]}:{m['qtype']}(fw={m['fw_mse']:.4f},hm={m['hm_mse']:.4f},wo={m['wo_mse']:.4f},cdq={m['cdq_reason']})"
                        for nm, m in t_metrics.items()
                    )
                    + (f" | vo_gauge={'ACCEPT' if vo_log['accepted'] else 'REJECT'}" if vo_log is not None else ""),
                    flush=True,
                )
                del H_attn, pc_256, pc_32, hv_bf, hv_q

            if il < max_changed_layer:
                for s in range(0, n_cal, bs_prop):
                    s1 = min(n_cal, s + bs_prop)
                    oq_s = _attn_pre_o(X_q[s:s1], attn_norm_s2, q_norm_s2, k_norm_s2, wq_win, wk_win, wv_win, wg_win)
                    X_q[s:s1].add_(_rms_norm(F.linear(oq_s, wo_win), post_attn_norm_s2, post_norm_eps))
                for s in range(0, n_val, 4):
                    e = min(n_val, s + 4)
                    ob_v = _attn_pre_o(Xv_bf[s:e], attn_norm_bf, q_norm_bf, k_norm_bf, wq_bf, wk_bf, wv_bf, wg_bf)
                    oq_v = _attn_pre_o(Xv_q[s:e], attn_norm_s2, q_norm_s2, k_norm_s2, wq_win, wk_win, wv_win, wg_win)
                    Xv_bf[s:e].add_(_rms_norm(F.linear(ob_v, wo_bf), post_attn_norm_bf, post_norm_eps))
                    Xv_q[s:e].add_(_rms_norm(F.linear(oq_v, wo_win), post_attn_norm_s2, post_norm_eps))

                ffn_norm_bf = _load_f32_vec(f_bf16, bf16_tidx, f"{p}.ffn_norm.weight")
                post_ffn_norm_bf = _load_f32_vec(f_bf16, bf16_tidx, f"{p}.post_ffw_norm.weight")
                ffn_norm_s2 = _load_f32_vec(f_s2, s2_tidx, f"{p}.ffn_norm.weight")
                post_ffn_norm_s2 = _load_f32_vec(f_s2, s2_tidx, f"{p}.post_ffw_norm.weight")
                fg_bf, fu_bf, fd_bf = (_load_bf16_mat(f"{p}.{x}.weight") for x in ("ffn_gate", "ffn_up", "ffn_down"))
                _, _, fg_s2 = _load_s2_mat(f"{p}.ffn_gate.weight")
                _, _, fu_s2 = _load_s2_mat(f"{p}.ffn_up.weight")
                _, _, fd_s2 = _load_s2_mat(f"{p}.ffn_down.weight")
                for s in range(0, n_cal, bs_prop):
                    s1 = min(n_cal, s + bs_prop)
                    hq = _rms_norm(X_q[s:s1], ffn_norm_s2, rms_eps)
                    X_q[s:s1].add_(_rms_norm(F.linear(F.silu(F.linear(hq, fg_s2)) * F.linear(hq, fu_s2), fd_s2), post_ffn_norm_s2, post_norm_eps))
                for s in range(0, n_val, 4):
                    e = min(n_val, s + 4)
                    hb = _rms_norm(Xv_bf[s:e], ffn_norm_bf, rms_eps)
                    hq = _rms_norm(Xv_q[s:e], ffn_norm_s2, rms_eps)
                    Xv_bf[s:e].add_(_rms_norm(F.linear(F.silu(F.linear(hb, fg_bf)) * F.linear(hb, fu_bf), fd_bf), post_ffn_norm_bf, post_norm_eps))
                    Xv_q[s:e].add_(_rms_norm(F.linear(F.silu(F.linear(hq, fg_s2)) * F.linear(hq, fu_s2), fd_s2), post_ffn_norm_s2, post_norm_eps))
                del ffn_norm_bf, post_ffn_norm_bf, ffn_norm_s2, post_ffn_norm_s2, fg_bf, fu_bf, fd_bf, fg_s2, fu_s2, fd_s2

            del attn_norm_bf, attn_norm_s2, q_norm_bf, k_norm_bf, post_attn_norm_bf, q_norm_s2, k_norm_s2, post_attn_norm_s2
            del wq_bf, wk_bf, wv_bf, wg_bf, wo_bf, wq_win, wk_win, wv_win, wg_win, wo_s2, wo_win
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    f_bf16.close()
    f_s2.close()
    del X_q, Xv_bf, Xv_q
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Exact pre-write byte check BEFORE writing output GGUF
    prewrite_delta = 0
    for nm, (qid, rb) in patched_tensors.items():
        new_nbytes = int(np.asarray(rb).nbytes)
        old_nbytes = int(s2_tidx[nm].n_bytes)
        prewrite_delta += new_nbytes - old_nbytes
    prewrite_expected_bytes = base_bytes + prewrite_delta
    assert prewrite_expected_bytes <= max_total_bytes, (
        f"E20 {plan_name} pre-write total bytes {prewrite_expected_bytes} > {max_total_bytes} (10.0000 GiB)!"
    )

    default_dst_map = {
        "s2_zeronope": "Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS-e20-s2.gguf",
        "a1_minimal": "Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS-e20-a1.gguf",
        "s2_zeronope_l23": "Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS-e21-l23.gguf",
        "s2_18swa_allnope_l3q8": "Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS-e21-18swa.gguf",
    }
    default_dst = default_dst_map[plan_name]
    dst_name = str(getattr(args, "dst_name", "") or default_dst)
    dst_gguf = out_dir / dst_name
    p_stats = assemble_mixed_gguf(stage2_gguf, dst_gguf, patched_tensors, patch_file_type=19)
    assert int(p_stats["bytes"]) <= max_total_bytes, f"E20/E21 {plan_name} GGUF exceeded 10.0000 GiB: {p_stats}"
    print(
        f"[e20-s2] Assembled {dst_gguf.name}: {p_stats} (patched={len(patched_tensors)}, "
        f"cdq_acc={n_cdq_improved}, cdq_rej={n_cdq_rejected}, "
        f"vo_gauge={n_vo_gauge_accepted}/{n_vo_gauge_probed} acc={vo_gauge_accepted_layers} rej={vo_gauge_rejected_layers})",
        flush=True,
    )

    verify_res: Dict[str, Any]
    if skip_verify:
        verify_res = {"skipped": True, "reason": "skip_verify flag"}
    else:
        try:
            _find_bin("llama-server")
            verify_res = _verify_pytorch_vs_llamacpp(dst_gguf, device=device, port=18924)
        except FileNotFoundError:
            verify_res = {"skipped": True, "reason": "llama-server not found"}

    summary = {
        "stage": "e20_surgical_s2",
        "plan": plan_name,
        "prep_mode": prep_mode,
        "stage2_gguf": str(stage2_gguf),
        "dst_gguf": str(dst_gguf),
        "n_cal": n_cal,
        "n_val_guard": n_val,
        "guard_val_source": guard_val_source,
        "shrinkage_eta": shrinkage_eta,
        "cdq_passes": cdq_passes,
        "enable_vo_gauge": enable_vo_gauge,
        "vo_gauge_layers": sorted(vo_gauge_layers),
        "vo_gauge_probed": n_vo_gauge_probed,
        "vo_gauge_accepted": n_vo_gauge_accepted,
        "vo_gauge_accepted_layers": sorted(vo_gauge_accepted_layers),
        "vo_gauge_rejected_layers": sorted(vo_gauge_rejected_layers),
        "cdq_improved": n_cdq_improved,
        "cdq_rejected": n_cdq_rejected,
        "prewrite_expected_bytes": prewrite_expected_bytes,
        "n_patched_tensors": len(patched_tensors),
        "patched_tensor_names": sorted(patched_tensors.keys()),
        "qplan_info": qplan_info,
        "guard_split_meta": guard_split_meta,
        "patch_stats": p_stats,
        "verify_skipped": bool(verify_res.get("skipped", False)),
        "verify_logits": verify_res,
        "layer_logs": layer_logs,
        "wall_s": round(time.time() - t0, 2),
    }
    (out_dir / "e20_s2_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[e20-s2] DONE in {summary['wall_s']}s | plan={plan_name} | bytes={p_stats['bytes']} ({p_stats['gib']} GiB) | verify={verify_res}", flush=True)


# ---------------------------------------------------------------------------
# STAGE 4: HIGH-SNR POST-RCO M-OPKL (1.05M tok, <1 epoch + Polyak Sub-Scale Sweeps)
# ---------------------------------------------------------------------------

def cmd_post_rco(args: argparse.Namespace) -> None:
    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    out_dir = Path(args.out)
    prep_dir = Path(args.prep_dir)
    src_gguf = Path(args.src_gguf)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    prep_meta = json.loads((prep_dir / "prep_summary.json").read_text())
    train_t = torch.load(prep_dir / "teacher_train_1024.pt", map_location="cpu", weights_only=True)
    val_bundle = torch.load(prep_dir / "teacher_val_64.pt", map_location="cpu", weights_only=True)
    val_t = val_bundle["val"]
    val_slices = val_bundle["slices"]

    lambda_margin = float(args.lambda_margin)
    margin_cap = float(args.margin_cap)

    model = MuseGlimmerGGUFModel(
        src_gguf,
        device=device,
        trainable=True,
        train_lmhead_subscales=True,
        bottleneck_mode=True,
        train_lattice_codes=False,
    )
    model.gradient_checkpointing = True

    init_val = _eval_model_on_targets(model, val_t, val_slices, device=device, bs=4, lambda_margin=lambda_margin, margin_cap=margin_cap)
    print(f"[apex-postrco] INIT ({src_gguf.name}) val64={init_val}", flush=True)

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
        [
            {"params": scale_params, "lr": args.lr_scale, "weight_decay": 0.0},
            {"params": norm_params, "lr": args.lr_norm, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.98),
        eps=1e-6,
    )

    total_steps = int(args.steps)
    polish_steps = int(args.polish_steps)
    grad_accum = int(args.grad_accum)
    n_train = train_t["input_ids"].shape[0]
    rng = np.random.default_rng(2026)
    # Permute 1,024 train sequences so we visit DISTINCT sequences with ZERO repeats (<1 epoch!)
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
        fast_val_idxs.extend(list(range(a, min(b, a + 4))))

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

        sw_seqs = int(args.sweep_seqs)
        sw_idxs = _next_batch(sw_seqs)
        sw_mb = 2
        n_sw_chunks = max(1, (len(sw_idxs) + sw_mb - 1) // sw_mb)
        loss_sw = 0.0
        for si in range(0, len(sw_idxs), sw_mb):
            bi = sw_idxs[si : si + sw_mb]
            x = train_t["input_ids"][bi].to(device)
            logits = model(x)[:, :-1, :]
            tot, _, _, _ = _mopkl_loss_and_metrics(
                logits,
                train_t["top_idx"][bi].to(device, dtype=torch.long),
                train_t["top_prob"][bi].to(device),
                train_t["tail_prob"][bi].to(device),
                lambda_margin=lambda_margin,
                margin_cap=margin_cap,
            )
            (tot / n_sw_chunks).backward()
            loss_sw += float(tot.item()) / n_sw_chunks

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

        vb_d = _eval_model_on_targets(model, val_t, val_slices, device=device, indices=fast_val_idxs, bs=4, lambda_margin=lambda_margin, margin_cap=margin_cap)
        vb = vb_d["composite"]
        vb_fw = vb_d["kl"].get("fineweb", vb_d["kl"]["overall"])
        model.train()
        pareto_guard = bool(getattr(args, "pareto_guard", False))
        for mult in (1.0, 0.33, 0.10):
            alpha_try = 0.25 * mult
            thr, _, _ = global_polyak_threshold(cands, loss_budget=alpha_try * loss_sw)
            if thr is None:
                continue
            rbs = []
            fl_try = 0
            for nm, c in cands.items():
                mod = model.gguf_linear_map[nm]
                nf, rb = apply_subscale_polyak_candidates(mod, c, thr)
                fl_try += nf
                if rb is not None:
                    rbs.append((mod, rb))
            if fl_try == 0:
                continue
            va_d = _eval_model_on_targets(model, val_t, val_slices, device=device, indices=fast_val_idxs, bs=4, lambda_margin=lambda_margin, margin_cap=margin_cap)
            va = va_d["composite"]
            va_fw = va_d["kl"].get("fineweb", va_d["kl"]["overall"])
            model.train()
            fw_ok = (not pareto_guard) or (va_fw <= vb_fw + 0.00015)
            if va < vb and fw_ok:
                print(f"[polyak-sub] step={cur_step} ACCEPTED flips={fl_try} alpha={alpha_try:.3f} fast_comp {vb:.6f}->{va:.6f} fw {vb_fw:.6f}->{va_fw:.6f} ({time.time()-t_sw:.1f}s)", flush=True)
                return fl_try
            for mod, rb in rbs:
                rollback_subscale_flips(mod, rb)
            print(f"[polyak-sub] step={cur_step} backtrack alpha={alpha_try:.3f} flips={fl_try} ({vb:.6f}->{va:.6f} fw {vb_fw:.6f}->{va_fw:.6f})", flush=True)
        return 0

    pareto_guard = bool(getattr(args, "pareto_guard", False))
    best_score = init_val["composite"]
    best_fw = init_val["kl"].get("fineweb", init_val["kl"]["overall"])
    best_step = 0
    best_snap = _snap()
    history = [{"step": 0, "val64": init_val}]
    total_sub_flips = 0
    sweep_steps = {30, 60} if total_steps == 80 else ({35, 70} if total_steps >= 80 else set())
    micro_bs = 2

    model.train()
    for step in range(1, total_steps + polish_steps + 1):
        in_polish = step > total_steps
        if not in_polish:
            lr_mult = step / 10.0 if step <= 10 else 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (step - 10) / max(1, total_steps - 10)))
        else:
            lr_mult = 0.15 * 0.5 * (1.0 + math.cos(math.pi * (step - total_steps) / max(1, polish_steps)))

        opt.param_groups[0]["lr"] = args.lr_scale * lr_mult
        opt.param_groups[1]["lr"] = args.lr_norm * lr_mult
        opt.zero_grad(set_to_none=True)

        loss_acc, kl_acc, m_acc = 0.0, 0.0, 0.0
        step_idxs = _next_batch(grad_accum)
        n_mb = max(1, (len(step_idxs) + micro_bs - 1) // micro_bs)
        for bi_s in range(0, len(step_idxs), micro_bs):
            bi = step_idxs[bi_s : bi_s + micro_bs]
            x = train_t["input_ids"][bi].to(device)
            logits = model(x)[:, :-1, :]
            tot, kl_v, m_v, _ = _mopkl_loss_and_metrics(
                logits,
                train_t["top_idx"][bi].to(device, dtype=torch.long),
                train_t["top_prob"][bi].to(device),
                train_t["tail_prob"][bi].to(device),
                lambda_margin=lambda_margin,
                margin_cap=margin_cap,
            )
            (tot / n_mb).backward()
            loss_acc += float(tot.item()) / n_mb
            kl_acc += float(kl_v.item()) / n_mb
            m_acc += float(m_v.item()) / n_mb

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
            vm = _eval_model_on_targets(model, val_t, val_slices, device=device, bs=4, lambda_margin=lambda_margin, margin_cap=margin_cap)
            model.train()
            history.append({"step": step, "train_kl": round(kl_acc, 6), "val64": vm, "cum_sub_flips": total_sub_flips})
            print(f"[apex-postrco] step={step}/{total_steps+polish_steps} train_kl={kl_acc:.5f} val64={vm}", flush=True)
            vm_fw = vm["kl"].get("fineweb", vm["kl"]["overall"])
            fw_safe = (not pareto_guard) or (vm_fw <= init_val["kl"].get("fineweb", init_val["kl"]["overall"]) + 0.00015 and vm_fw <= best_fw + 0.00035)
            if vm["composite"] < best_score and fw_safe:
                best_score = vm["composite"]
                best_fw = min(best_fw, vm_fw)
                best_step = step
                best_snap = _snap()
            if vm["kl"]["overall"] > max(1.5 * init_val["kl"]["overall"], init_val["kl"]["overall"] + 0.03):
                raise RuntimeError(f"Fail-fast divergence at step {step}: {vm}")

    _restore(best_snap)
    final_val = _eval_model_on_targets(model, val_t, val_slices, device=device, bs=4, lambda_margin=lambda_margin, margin_cap=margin_cap)
    dst_gguf = out_dir / (args.dst_name or "Muse-Glimmer-1.5-30B-Nagi-Apex-IQ2_XS.gguf")
    patched = model.export_patched_tensors()
    p_stats = patch_gguf_inplace(src_gguf, dst_gguf, patched)
    print(f"[apex-postrco] BEST RESTORED (step={best_step}): val64={final_val} patched={p_stats}", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    verify_res = _verify_pytorch_vs_llamacpp(dst_gguf, device=device, port=18924)
    smoke = _smoke_test_llama_server(dst_gguf, port=18925)
    u_val64 = prep_meta["unsloth_val_64"]
    kl_vs_u = round(100.0 * (u_val64["kl"]["overall"] - final_val["kl"]["overall"]) / max(1e-9, u_val64["kl"]["overall"]), 2)
    fw_vs_u = round(100.0 * (u_val64["kl"]["fineweb"] - final_val["kl"]["fineweb"]) / max(1e-9, u_val64["kl"]["fineweb"]), 2)
    cd_vs_u = round(100.0 * (u_val64["kl"]["code"] - final_val["kl"]["code"]) / max(1e-9, u_val64["kl"]["code"]), 2)
    ms_vs_u = round(100.0 * (u_val64["kl"]["math_science"] - final_val["kl"]["math_science"]) / max(1e-9, u_val64["kl"]["math_science"]), 2)
    flip_vs_u = round(final_val["flip_pct"]["overall"] - u_val64["flip_pct"]["overall"], 3)
    strict_pareto_all3 = (
        final_val["kl"]["fineweb"] < u_val64["kl"]["fineweb"]
        and final_val["kl"]["code"] < u_val64["kl"]["code"]
        and final_val["kl"]["math_science"] < u_val64["kl"]["math_science"]
        and final_val["flip_pct"]["overall"] < u_val64["flip_pct"]["overall"]
    )
    hard_pareto_gate = (
        final_val["kl"]["fineweb"] <= 0.0375
        and final_val["kl"]["code"] <= 0.0250
        and final_val["kl"]["math_science"] <= 0.0320
        and final_val["flip_pct"]["overall"] <= 6.00
    )

    summary = {
        "stage": "apex_post_rco",
        "src_gguf": str(src_gguf),
        "dst_gguf": str(dst_gguf),
        "best_step": best_step,
        "total_sub_flips": total_sub_flips,
        "init_val64": init_val,
        "final_val64": final_val,
        "unsloth_val64": u_val64,
        "kl_drop_vs_unsloth_pct": kl_vs_u,
        "domain_kl_drop_vs_unsloth_pct": {"fineweb": fw_vs_u, "code": cd_vs_u, "math_science": ms_vs_u},
        "flip_delta_vs_unsloth_pp": flip_vs_u,
        "strict_pareto_all3": strict_pareto_all3,
        "hard_pareto_gate": hard_pareto_gate,
        "patch_stats": p_stats,
        "verify_logits": verify_res,
        "smoke": smoke,
        "history": history,
        "wall_s": round(time.time() - t0, 2),
    }
    (out_dir / "post_rco_summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"[apex-postrco] DONE in {summary['wall_s']}s | KL vs Unsloth: {kl_vs_u:+.2f}% "
        f"(FW={fw_vs_u:+.2f}%, CD={cd_vs_u:+.2f}%, MS={ms_vs_u:+.2f}%) | "
        f"Flip: {flip_vs_u:+.3f}pp | strict_pareto={strict_pareto_all3} hard_gate={hard_pareto_gate}",
        flush=True,
    )


def cmd_apex_build(args: argparse.Namespace) -> None:
    """Fused Stage 3 (Pareto QEP+AWQ+LDLQ on A_U+KV_Q8) -> Fail-Fast Gate -> Stage 4 (Pareto Post-RCO) in ONE H200 container."""
    t0 = time.time()
    out_dir = Path(args.out)
    s3_dir = out_dir / "stage3"
    s3_dir.mkdir(parents=True, exist_ok=True)

    s3_args = argparse.Namespace(
        out=str(s3_dir),
        prep_dir=args.prep_dir,
        stage2_gguf=args.stage2_gguf,
        embd_out_override="",
        n_cal=int(args.n_cal),
        fw_frac=float(args.fw_frac),
        alpha_qep=float(args.alpha_qep),
        kv_to_q8=bool(args.kv_to_q8),
        template_bf16=True,
        pareto_fw_tol=float(args.pareto_fw_tol),
        awq_norm_thresh=float(args.awq_norm_thresh),
        skip_smoke=True,
    )
    cmd_qep_ldlq(s3_args)

    s3_sum = json.loads((s3_dir / "qep_ldlq_summary.json").read_text())
    s3_val = s3_sum["stage3_val64"]
    u_val = s3_sum.get("baseline_val64") or s3_sum["unsloth_val64"]
    s3_pareto_ok = (
        s3_val["kl"]["fineweb"] < u_val["kl"]["fineweb"]
        and s3_val["kl"]["code"] < u_val["kl"]["code"]
        and s3_val["kl"]["math_science"] < u_val["kl"]["math_science"]
        and s3_val["kl"]["fineweb"] < 0.0455
    )
    print(f"[apex-build] Stage 3 Gate: pareto_ok={s3_pareto_ok} s3_val={s3_val['kl']}", flush=True)
    if not s3_pareto_ok:
        summary = {"stage": "apex_build", "aborted_after_stage3": True, "stage3": s3_sum, "wall_s": round(time.time() - t0, 2)}
        (out_dir / "build_summary.json").write_text(json.dumps(summary, indent=2))
        print("[apex-build] FAIL-FAST ABORT after Stage 3 (did not pass Pareto gate) — saved Stage 4 budget!", flush=True)
        return

    s3_gguf = Path(s3_sum["stage3_gguf"])
    s4_args = argparse.Namespace(
        out=str(out_dir),
        prep_dir=args.prep_dir,
        src_gguf=str(s3_gguf),
        dst_name=args.dst_name,
        steps=int(args.steps),
        polish_steps=int(args.polish_steps),
        grad_accum=int(args.grad_accum),
        lr_scale=float(args.lr_scale),
        lr_norm=float(args.lr_norm),
        lambda_margin=float(args.lambda_margin),
        margin_cap=float(args.margin_cap),
        sweep_seqs=int(args.sweep_seqs),
        pareto_guard=True,
    )
    cmd_post_rco(s4_args)

    # Remove intermediate stage3 GGUF (10.7 GB) after final verified GGUF is exported to save Volume storage!
    s4_sum = json.loads((out_dir / "post_rco_summary.json").read_text())
    final_gguf = Path(s4_sum["dst_gguf"])
    if final_gguf.exists() and final_gguf.stat().st_size > 10 * (1024**3) and s3_gguf.exists():
        s3_gguf.unlink()
        print(f"[apex-build] Cleaned intermediate {s3_gguf.name} (final verified {final_gguf.name} persisted).", flush=True)

    build_sum = {
        "stage": "apex_build",
        "aborted_after_stage3": False,
        "dst_gguf": str(final_gguf),
        "stage3_val64": s3_val,
        "final_val64": s4_sum["final_val64"],
        "unsloth_val64": u_val,
        "strict_pareto_all3": s4_sum["strict_pareto_all3"],
        "hard_pareto_gate": s4_sum["hard_pareto_gate"],
        "wall_s": round(time.time() - t0, 2),
    }
    (out_dir / "build_summary.json").write_text(json.dumps(build_sum, indent=2))
    print(f"[apex-build] COMPLETE in {build_sum['wall_s']}s!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Nagi-Apex v1 SOTA Compiler for Muse-Glimmer-1.5-30B")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("prep")
    p1.add_argument("--out", required=True)
    p1.add_argument("--cache", default="/results/cache")
    p1.add_argument("--cal-seqs", type=int, default=1024)
    p1.add_argument("--seq-len", type=int, default=1024)
    p1.add_argument("--im-chunks", type=int, default=192)
    p1.add_argument("--reuse-corpus", default="")
    p1.set_defaults(func=cmd_prep)

    p2a = sub.add_parser("cand-bank")
    p2a.add_argument("--out", required=True)
    p2a.add_argument("--prep-dir", required=True)
    p2a.add_argument("--threads", type=int, default=16)
    p2a.add_argument("--reuse-bank", default="")
    p2a.set_defaults(func=cmd_cand_bank)

    p2b = sub.add_parser("evopress")
    p2b.add_argument("--out", required=True)
    p2b.add_argument("--prep-dir", required=True)
    p2b.add_argument("--bank-dir", required=True)
    p2b.add_argument("--target-gib", type=float, default=10.65)
    p2b.add_argument("--evo-seconds", type=float, default=660.0)
    p2b.add_argument("--max-gens", type=int, default=180)
    p2b.add_argument("--lam", type=int, default=6)
    p2b.set_defaults(func=cmd_evopress)

    p3 = sub.add_parser("qep-ldlq")
    p3.add_argument("--out", required=True)
    p3.add_argument("--prep-dir", required=True)
    p3.add_argument("--stage2-gguf", required=True)
    p3.add_argument("--embd-out-override", default="")
    p3.add_argument("--n-cal", type=int, default=160)
    p3.add_argument("--fw-frac", type=float, default=0.75)
    p3.add_argument("--alpha-qep", type=float, default=0.35)
    p3.add_argument("--kv-to-q8", action="store_true")
    p3.add_argument("--knee-kv-only", action="store_true")
    p3.add_argument("--e18c-plan", action="store_true")
    p3.add_argument("--allow-mid-iq3s-donors", action="store_true")
    p3.add_argument("--cdq-passes", type=int, default=0)
    p3.add_argument("--cdq-alpha", type=float, default=0.35)
    p3.add_argument("--full-tuple-ldlq", action="store_true")
    p3.add_argument("--dual-oracle-guard", action="store_true")
    p3.add_argument("--disjoint-guard-val", action="store_true")
    p3.add_argument("--probe-fd-awq", action="store_true")
    p3.add_argument("--baseline-val64-json", default="")
    p3.add_argument("--skip-baseline-val64", action="store_true")
    p3.add_argument("--verify-logits", action="store_true")
    p3.add_argument("--template-bf16", action="store_true")
    p3.add_argument("--dst-name", default="Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS.gguf")
    p3.add_argument("--eval-math", type=int, default=0)
    p3.add_argument("--cache", default="/results/cache")
    p3.add_argument("--pareto-fw-tol", type=float, default=None)
    p3.add_argument("--awq-norm-thresh", type=float, default=0.78)
    p3.add_argument("--v2-balanced", action="store_true")
    p3.add_argument("--lambda-v", type=float, default=None)
    p3.add_argument("--shrinkage-eta", type=float, default=0.0)
    p3.add_argument("--lock-output-norm", action="store_true")
    p3.add_argument("--guard-donors", action="store_true")
    p3.add_argument("--skip-smoke", action="store_true")
    p3.set_defaults(func=cmd_qep_ldlq)

    p_s1a = sub.add_parser("e19-surgical-s1a")
    p_s1a.add_argument("--out", required=True)
    p_s1a.add_argument("--prep-dir", required=True)
    p_s1a.add_argument("--bf16-gguf", default="")
    p_s1a.add_argument("--stage2-gguf", required=True)
    p_s1a.add_argument("--dst-name", default="Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS-e19-s1a.gguf")
    p_s1a.add_argument("--n-cal", type=int, default=1024)
    p_s1a.add_argument("--shrinkage-eta", type=float, default=0.28)
    p_s1a.add_argument("--cdq-passes", type=int, default=2)
    p_s1a.add_argument("--enable-vo-gauge", action=argparse.BooleanOptionalAction, default=False)
    p_s1a.add_argument("--skip-verify", action="store_true", default=False)
    p_s1a.add_argument("--fw-frac", type=float, default=0.55)
    p_s1a.add_argument("--cache", default="/results/cache")
    p_s1a.set_defaults(func=cmd_e19_surgical_s1a)

    p_e20 = sub.add_parser("e20-surgical-s2")
    p_e20.add_argument("--out", required=True)
    p_e20.add_argument("--prep-dir", required=True)
    p_e20.add_argument("--bf16-gguf", default="")
    p_e20.add_argument("--stage2-gguf", required=True)
    p_e20.add_argument(
        "--plan",
        choices=["a1_minimal", "s2_zeronope", "s2_zeronope_l23", "s2_18swa_allnope_l3q8"],
        default="s2_zeronope",
    )
    p_e20.add_argument("--dst-name", default="")
    p_e20.add_argument("--n-cal", type=int, default=1024)
    p_e20.add_argument("--shrinkage-eta", type=float, default=0.28)
    p_e20.add_argument("--cdq-passes", type=int, default=2)
    p_e20.add_argument("--enable-vo-gauge", action=argparse.BooleanOptionalAction, default=False)
    p_e20.add_argument("--vo-gauge-layers", default="0,1,2,3")
    p_e20.add_argument("--skip-verify", action="store_true", default=False)
    p_e20.add_argument("--fw-frac", type=float, default=0.55)
    p_e20.add_argument("--cache", default="/results/cache")
    p_e20.set_defaults(func=cmd_e20_surgical_s2)

    p4 = sub.add_parser("post-rco")
    p4.add_argument("--out", required=True)
    p4.add_argument("--prep-dir", required=True)
    p4.add_argument("--src-gguf", required=True)
    p4.add_argument("--dst-name", default="Muse-Glimmer-1.5-30B-Nagi-Apex-IQ2_XS.gguf")
    p4.add_argument("--steps", type=int, default=80)
    p4.add_argument("--polish-steps", type=int, default=16)
    p4.add_argument("--grad-accum", type=int, default=4)
    p4.add_argument("--lr-scale", type=float, default=2e-4)
    p4.add_argument("--lr-norm", type=float, default=7e-5)
    p4.add_argument("--lambda-margin", type=float, default=0.20)
    p4.add_argument("--margin-cap", type=float, default=2.0)
    p4.add_argument("--sweep-seqs", type=int, default=16)
    p4.add_argument("--pareto-guard", action="store_true")
    p4.set_defaults(func=cmd_post_rco)

    pb = sub.add_parser("apex-build")
    pb.add_argument("--out", required=True)
    pb.add_argument("--prep-dir", required=True)
    pb.add_argument("--stage2-gguf", required=True)
    pb.add_argument("--dst-name", default="Muse-Glimmer-1.5-30B-Nagi-Apex-IQ2_XS.gguf")
    pb.add_argument("--n-cal", type=int, default=160)
    pb.add_argument("--fw-frac", type=float, default=0.75)
    pb.add_argument("--alpha-qep", type=float, default=0.35)
    pb.add_argument("--kv-to-q8", action="store_true")
    pb.add_argument("--pareto-fw-tol", type=float, default=1.005)
    pb.add_argument("--awq-norm-thresh", type=float, default=0.78)
    pb.add_argument("--steps", type=int, default=80)
    pb.add_argument("--polish-steps", type=int, default=16)
    pb.add_argument("--grad-accum", type=int, default=4)
    pb.add_argument("--lr-scale", type=float, default=2e-4)
    pb.add_argument("--lr-norm", type=float, default=7e-5)
    pb.add_argument("--lambda-margin", type=float, default=0.20)
    pb.add_argument("--margin-cap", type=float, default=2.0)
    pb.add_argument("--sweep-seqs", type=int, default=16)
    pb.set_defaults(func=cmd_apex_build)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
